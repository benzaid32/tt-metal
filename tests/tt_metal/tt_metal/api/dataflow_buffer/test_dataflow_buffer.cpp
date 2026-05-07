// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/host_api.hpp>
#include <tt-metalium/experimental/metal2_host_api/program.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "device_fixture.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/hw/inc/internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"
#include <tt-metalium/experimental/dataflow_buffer/dataflow_buffer.hpp>
#include "impl/program/program_impl.hpp"
#include "impl/kernels/kernel.hpp"

namespace tt::tt_metal {

enum class DFBPorCType : uint8_t { DM, TENSIX };

class DFBImplicitSyncParamFixture : public MeshDeviceFixture, public ::testing::WithParamInterface<bool> {};

static std::string ImplicitSyncParamName(const ::testing::TestParamInfo<bool>& info) {
    return info.param ? "ImplicitSyncTrue" : "ImplicitSyncFalse";
}

void execute_program_and_verify(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    Program& program,
    const std::shared_ptr<distributed::MeshBuffer>& in_buffer,
    const std::shared_ptr<distributed::MeshBuffer>& out_buffer,
    distributed::MeshCoordinate& zero_coord,
    std::vector<uint32_t>& input,
    bool verify_output = true) {
    distributed::WriteShard(mesh_device->mesh_command_queue(), in_buffer, input, zero_coord, true);

    if (mesh_device->get_devices()[0]->arch() == ARCH::QUASAR) {
        // TODO #38042: Need to wait for data to be written, the barrier needs to be uplifted for Quasar
        std::this_thread::sleep_for(std::chrono::milliseconds(500));

        std::vector<uint32_t> rdback_dram;
        distributed::ReadShard(mesh_device->mesh_command_queue(), rdback_dram, in_buffer, zero_coord, true);

        tt_driver_atomics::mfence();

        EXPECT_EQ(rdback_dram, input);
    }

    // Execute using slow dispatch (DFBs not yet supported in MeshWorkload path)
    IDevice* device = mesh_device->get_devices()[0];
    detail::LaunchProgram(device, program, true /*wait_until_cores_done*/);

    std::vector<uint32_t> output;
    distributed::ReadShard(mesh_device->mesh_command_queue(), output, out_buffer, zero_coord, true);

    if (verify_output) {
        if (input != output) {
            log_info(tt::LogTest, "Printing input");
            for (auto i : input) {
                std::cout << i << " ";
            }
            std::cout << std::endl;
            log_info(tt::LogTest, "Printing output");
            for (auto i : output) {
                std::cout << i << " ";
            }
        }
        EXPECT_EQ(input, output);
    }
}

// Shared state for both Quasar and legacy single-DFB programs: DRAM buffers,
// per-core chunk-offset map, the input vector, and a snapshot of the
// DataflowBufferConfig fields needed to build the program / pre-fill / verify.
// The snapshot makes the per-arch builders independent of the legacy
// experimental::dfb::DataflowBufferConfig type.
struct SingleDfbContext {
    std::shared_ptr<distributed::MeshBuffer> in_buffer;
    std::shared_ptr<distributed::MeshBuffer> out_buffer;
    // Map iteration order matches per-core chunk indexing (core_idx).
    std::map<CoreCoord, uint32_t> core_to_chunk_offset;
    std::vector<uint32_t> input;

    // Snapshot of dfb_config fields.
    uint32_t entry_size = 0;
    uint32_t num_entries = 0;
    uint32_t num_producers = 0;
    uint32_t num_consumers = 0;
    bool enable_implicit_sync = false;
    tt::DataFormat data_format = tt::DataFormat::Float16_b;

    // Derived.
    uint32_t entries_per_core = 0;
    uint32_t num_entries_per_producer = 0;
    uint32_t num_entries_per_consumer = 0;
    uint32_t words_per_core = 0;
    bool is_all = false;
};

static SingleDfbContext make_single_dfb_context(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const experimental::dfb::DataflowBufferConfig& dfb_config,
    const CoreRangeSet& core_range_set,
    std::optional<uint32_t> num_entries_in_buffer) {
    SingleDfbContext ctx;

    ctx.entry_size = dfb_config.entry_size;
    ctx.num_entries = dfb_config.num_entries;
    ctx.num_producers = dfb_config.num_producers;
    ctx.num_consumers = dfb_config.num_consumers;
    ctx.enable_implicit_sync = dfb_config.enable_implicit_sync;
    ctx.data_format = dfb_config.data_format;

    const uint32_t num_cores = core_range_set.num_cores();
    ctx.entries_per_core = num_entries_in_buffer.has_value() ? num_entries_in_buffer.value() : ctx.num_entries;
    // page_size = entry_size makes every entry independently addressable by page_id.
    const uint32_t total_buffer_size = num_cores * ctx.entries_per_core * ctx.entry_size;
    distributed::DeviceLocalBufferConfig local_buffer_config{
        .page_size = ctx.entry_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = total_buffer_size};
    ctx.in_buffer = distributed::MeshBuffer::create(buffer_config, local_buffer_config, mesh_device.get());
    ctx.out_buffer = distributed::MeshBuffer::create(buffer_config, local_buffer_config, mesh_device.get());

    log_info(tt::LogTest, "In Buffer:  [address: {} B, size: {} B]", ctx.in_buffer->address(), ctx.in_buffer->size());
    log_info(tt::LogTest, "Out Buffer: [address: {} B, size: {} B]", ctx.out_buffer->address(), ctx.out_buffer->size());

    ctx.is_all = (dfb_config.cap == dfb::AccessPattern::ALL);
    ctx.num_entries_per_producer = ctx.entries_per_core / ctx.num_producers;
    ctx.num_entries_per_consumer = ctx.is_all ? ctx.entries_per_core : ctx.entries_per_core / ctx.num_consumers;
    ctx.words_per_core = ctx.entries_per_core * ctx.entry_size / sizeof(uint32_t);

    uint32_t core_idx = 0;
    for (const CoreRange& cr : core_range_set.ranges()) {
        for (auto y = cr.start_coord.y; y <= cr.end_coord.y; y++) {
            for (auto x = cr.start_coord.x; x <= cr.end_coord.x; x++) {
                ctx.core_to_chunk_offset[CoreCoord(x, y)] = core_idx++ * ctx.entries_per_core;
            }
        }
    }

    ctx.input = tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 100, total_buffer_size / sizeof(uint32_t));

    return ctx;
}

// Tensix → DM: pre-fill each core's DFB L1 with its input chunk so the Tensix
// producer kernel can read from L1 while the DM consumer drains to DRAM.
// Single-DFB tests place the DFB at the L1 base allocator address.
static void prefill_tensix_producer_l1(IDevice* device, const SingleDfbContext& ctx) {
    const uint32_t dfb_l1_addr = static_cast<uint32_t>(device->allocator()->get_base_allocator_addr(HalMemType::L1));
    for (const auto& [core, co] : ctx.core_to_chunk_offset) {
        std::vector<uint32_t> slice(
            ctx.input.begin() + co * ctx.entry_size / sizeof(uint32_t),
            ctx.input.begin() + co * ctx.entry_size / sizeof(uint32_t) + ctx.words_per_core);
        detail::WriteToDeviceL1(device, core, dfb_l1_addr, slice);
    }
}

// DM → Tensix: verify each core's DFB L1 against its expected input chunk.
static void verify_tensix_consumer_l1(IDevice* device, const SingleDfbContext& ctx) {
    const uint32_t dfb_l1_addr = static_cast<uint32_t>(device->allocator()->get_base_allocator_addr(HalMemType::L1));
    const uint32_t total_size = ctx.num_entries * ctx.entry_size;
    for (const auto& [core, co] : ctx.core_to_chunk_offset) {
        std::vector<uint32_t> l1_data;
        detail::ReadFromDeviceL1(device, core, dfb_l1_addr, total_size, l1_data);
        std::vector<uint32_t> expected(
            ctx.input.begin() + co * ctx.entry_size / sizeof(uint32_t),
            ctx.input.begin() + co * ctx.entry_size / sizeof(uint32_t) + ctx.words_per_core);
        if (expected != l1_data) {
            std::cout << "expected: ";
            for (const auto& e : expected) {
                std::cout << e << " ";
            }
            std::cout << std::endl;
            std::cout << "l1_data: ";
            for (const auto& l : l1_data) {
                std::cout << l << " ";
            }
            std::cout << std::endl;
        }
        EXPECT_EQ(expected, l1_data) << "DFB L1 mismatch on core (" << core.x << "," << core.y << ")";
    }
}

static Program build_single_dfb_program_quasar(
    distributed::MeshDevice& mesh_device,
    DFBPorCType producer_type,
    DFBPorCType consumer_type,
    const CoreRangeSet& core_range_set,
    const SingleDfbContext& ctx) {
    constexpr const char* DFB_NAME = "dfb";
    constexpr const char* PRODUCER = "producer";
    constexpr const char* CONSUMER = "consumer";

    const auto consumer_pattern = ctx.is_all ? experimental::metal2_host_api::DFBAccessPattern::ALL
                                             : experimental::metal2_host_api::DFBAccessPattern::STRIDED;

    // enable_implicit_sync: true  -> default disable_implicit_sync = false (implicit sync ON)
    //                              + program-level _unsafe_disable_dm0_dm1_reservation_for_bob = true
    // enable_implicit_sync: false -> disable_implicit_sync = true
    experimental::metal2_host_api::DataflowBufferSpec dfb_spec{
        .unique_id = DFB_NAME,
        .entry_size = ctx.entry_size,
        .num_entries = ctx.num_entries,
        .data_format_metadata = ctx.data_format,
        .disable_implicit_sync = !ctx.enable_implicit_sync,
    };

    experimental::metal2_host_api::KernelSpec producer_spec;
    if (producer_type == DFBPorCType::DM) {
        producer_spec = experimental::metal2_host_api::KernelSpec{
            .unique_id = PRODUCER,
            .source =
                experimental::metal2_host_api::KernelSpec::SourceFilePath{
                    "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer.cpp"},
            .num_threads = static_cast<uint8_t>(ctx.num_producers),
            .dfb_bindings = {{
                .dfb_spec_name = DFB_NAME,
                .local_accessor_name = "out",
                .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::PRODUCER,
                .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
            }},
            .compile_time_arg_bindings =
                {
                    {"num_entries_per_producer", ctx.num_entries_per_producer},
                    {"implicit_sync", static_cast<uint32_t>(ctx.enable_implicit_sync ? 1u : 0u)},
                    {"consume_all", static_cast<uint32_t>(ctx.is_all ? 1u : 0u)},
                    {"num_producers", ctx.num_producers},
                },
            // Per-node varargs: [src_addr, chunk_offset]
            .runtime_arguments_schema = {.num_runtime_varargs = 2},
            .config_spec =
                experimental::metal2_host_api::DataMovementConfiguration{
                    .gen2_data_movement_config =
                        experimental::metal2_host_api::DataMovementConfiguration::Gen2DataMovementConfig{}},
        };
    } else {
        producer_spec = experimental::metal2_host_api::KernelSpec{
            .unique_id = PRODUCER,
            .source =
                experimental::metal2_host_api::KernelSpec::SourceFilePath{
                    "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_producer.cpp"},
            .num_threads = static_cast<uint8_t>(ctx.num_producers),
            .dfb_bindings = {{
                .dfb_spec_name = DFB_NAME,
                .local_accessor_name = "out",
                .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::PRODUCER,
                .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
            }},
            .compile_time_arg_bindings = {{"num_entries_per_producer", ctx.num_entries_per_producer}},
            .config_spec = experimental::metal2_host_api::ComputeConfiguration{},
        };
    }

    experimental::metal2_host_api::KernelSpec consumer_spec;
    if (consumer_type == DFBPorCType::DM) {
        consumer_spec = experimental::metal2_host_api::KernelSpec{
            .unique_id = CONSUMER,
            .source =
                experimental::metal2_host_api::KernelSpec::SourceFilePath{
                    "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer.cpp"},
            .num_threads = static_cast<uint8_t>(ctx.num_consumers),
            .dfb_bindings = {{
                .dfb_spec_name = DFB_NAME,
                .local_accessor_name = "in",
                .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::CONSUMER,
                .access_pattern = consumer_pattern,
            }},
            .compile_time_arg_bindings =
                {
                    {"num_entries_per_consumer", ctx.num_entries_per_consumer},
                    {"blocked_consumer", static_cast<uint32_t>(ctx.is_all ? 1u : 0u)},
                    {"implicit_sync", static_cast<uint32_t>(ctx.enable_implicit_sync ? 1u : 0u)},
                    {"num_consumers", ctx.num_consumers},
                },
            // Per-node varargs: [dst_addr, chunk_offset]
            .runtime_arguments_schema = {.num_runtime_varargs = 2},
            .config_spec =
                experimental::metal2_host_api::DataMovementConfiguration{
                    .gen2_data_movement_config =
                        experimental::metal2_host_api::DataMovementConfiguration::Gen2DataMovementConfig{}},
        };
    } else {
        consumer_spec = experimental::metal2_host_api::KernelSpec{
            .unique_id = CONSUMER,
            .source =
                experimental::metal2_host_api::KernelSpec::SourceFilePath{
                    "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_consumer.cpp"},
            .num_threads = static_cast<uint8_t>(ctx.num_consumers),
            .dfb_bindings = {{
                .dfb_spec_name = DFB_NAME,
                .local_accessor_name = "in",
                .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::CONSUMER,
                .access_pattern = consumer_pattern,
            }},
            .compile_time_arg_bindings = {{"num_entries_per_consumer", ctx.num_entries_per_consumer}},
            .config_spec = experimental::metal2_host_api::ComputeConfiguration{},
        };
    }

    experimental::metal2_host_api::WorkUnitSpec wu{
        .unique_id = "main",
        .kernels = {PRODUCER, CONSUMER},
        .target_nodes = core_range_set,
    };

    experimental::metal2_host_api::ProgramSpec spec{
        .program_id = "single_dfb",
        .kernels = {producer_spec, consumer_spec},
        .dataflow_buffers = {dfb_spec},
        .work_units = {wu},
        // Implicit-sync DFBs need DM0/DM1 setup; lift the reservation only when needed.
        ._unsafe_disable_dm0_dm1_reservation_for_bob = ctx.enable_implicit_sync,
    };

    Program program = experimental::metal2_host_api::MakeProgramFromSpec(mesh_device, spec);

    // Per-node runtime varargs: [addr, chunk_offset] for each DM kernel.
    using NodeVarargs = experimental::metal2_host_api::ProgramRunParams::KernelRunParams::NodeVarargs;
    auto build_dm_varargs = [&](uint32_t addr) {
        std::vector<NodeVarargs> result;
        result.reserve(ctx.core_to_chunk_offset.size());
        for (const auto& [core, chunk_offset] : ctx.core_to_chunk_offset) {
            result.push_back(
                NodeVarargs{experimental::metal2_host_api::NodeCoord{core.x, core.y}, {addr, chunk_offset}});
        }
        return result;
    };

    experimental::metal2_host_api::ProgramRunParams run_params;
    {
        experimental::metal2_host_api::ProgramRunParams::KernelRunParams producer_params{.kernel_spec_name = PRODUCER};
        if (producer_type == DFBPorCType::DM) {
            producer_params.runtime_varargs = build_dm_varargs(static_cast<uint32_t>(ctx.in_buffer->address()));
        }
        experimental::metal2_host_api::ProgramRunParams::KernelRunParams consumer_params{.kernel_spec_name = CONSUMER};
        if (consumer_type == DFBPorCType::DM) {
            consumer_params.runtime_varargs = build_dm_varargs(static_cast<uint32_t>(ctx.out_buffer->address()));
        }
        run_params.kernel_run_params = {producer_params, consumer_params};
    }
    experimental::metal2_host_api::SetProgramRunParameters(program, run_params);

    return program;
}

// Build a WH/BH (legacy) single-DFB program with runtime args set.
static Program build_single_dfb_program_legacy(
    const experimental::dfb::DataflowBufferConfig& dfb_config,
    DFBPorCType producer_type,
    DFBPorCType consumer_type,
    const CoreRangeSet& core_range_set,
    const SingleDfbContext& ctx) {
    Program program = CreateProgram();

    std::vector<uint32_t> producer_cta = {
        (uint32_t)ctx.in_buffer->address(),
        ctx.num_entries_per_producer,
        (uint32_t)dfb_config.enable_implicit_sync,
        (uint32_t)ctx.is_all};
    tt::tt_metal::TensorAccessorArgs(ctx.in_buffer).append_to(producer_cta);

    KernelHandle producer_kernel;
    if (producer_type == DFBPorCType::DM) {
        producer_kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer.cpp",
            core_range_set,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .compile_args = producer_cta});
    } else {
        producer_kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_producer.cpp",
            core_range_set,
            ComputeConfig{.compile_args = producer_cta});
    }

    std::vector<uint32_t> consumer_cta = {
        (uint32_t)ctx.out_buffer->address(),
        ctx.num_entries_per_consumer,
        (uint32_t)ctx.is_all,
        (uint32_t)dfb_config.enable_implicit_sync};
    tt::tt_metal::TensorAccessorArgs(ctx.out_buffer).append_to(consumer_cta);

    KernelHandle consumer_kernel;
    if (consumer_type == DFBPorCType::DM) {
        consumer_kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer.cpp",
            core_range_set,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .compile_args = consumer_cta});
    } else {
        consumer_kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_consumer.cpp",
            core_range_set,
            ComputeConfig{.compile_args = consumer_cta});
    }

    auto logical_dfb_id = experimental::dfb::CreateDataflowBuffer(program, core_range_set, dfb_config);
    experimental::dfb::BindDataflowBufferToProducerConsumerKernels(
        program, logical_dfb_id, producer_kernel, consumer_kernel);

    auto dfb = program.impl().get_dataflow_buffer(logical_dfb_id);
    const uint32_t producer_mask = dfb->config.producer_risc_mask;
    const uint32_t consumer_mask = dfb->config.consumer_risc_mask;

    for (const auto& [core, chunk_offset] : ctx.core_to_chunk_offset) {
        SetRuntimeArgs(program, producer_kernel, core, {producer_mask, chunk_offset});
        SetRuntimeArgs(program, consumer_kernel, core, {consumer_mask, (uint32_t)logical_dfb_id, chunk_offset});
    }

    return program;
}

// Runs a single DFB program on one or more cores and verifies output == input.
// Dispatches to the Metal 2.0 (Quasar) or legacy (WH/BH) implementation based
// on the target arch.
//
// When core_range_set contains N > 1 cores the global DRAM buffers are sized
// N x entries_per_core x entry_size and each core receives a unique
// chunk_offset (= core_idx * entries_per_core) so it accesses a disjoint
// slice of the buffer.  Multi-core use requires DM producer and consumer.
void run_single_dfb_program(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::dfb::DataflowBufferConfig& dfb_config,
    DFBPorCType producer_type,
    DFBPorCType consumer_type,
    const CoreRangeSet& core_range_set = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0))),
    std::optional<uint32_t> num_entries_in_buffer = std::nullopt) {
    TT_FATAL(
        !(producer_type == DFBPorCType::TENSIX && consumer_type == DFBPorCType::TENSIX),
        "Both producer and consumer cannot be Tensix. At least one must be a DM kernel for NOC transfers.");
    TT_FATAL(
        core_range_set.num_cores() == 1 || (producer_type == DFBPorCType::DM && consumer_type == DFBPorCType::DM),
        "Multi-core DFB programs only support DM producer and consumer.");

    const bool is_quasar = (mesh_device->get_devices()[0]->arch() == ARCH::QUASAR);
    if (!is_quasar) {
        // WH/BH DM: one BRISC (RISCV_0) as producer and one NCRISC (RISCV_1) as consumer.
        // Configs with num_producers > 1 or num_consumers > 1 require multi-threaded DM
        // which is not available on WH/BH.
        if (dfb_config.num_producers > 1 || dfb_config.num_consumers > 1) {
            GTEST_SKIP() << "WH/BH DFB supports only 1 DM producer (BRISC) and 1 DM consumer (NCRISC)";
        }
        // read_in / write_out are Quasar-only; the device-side kernel would fail to compile
        // if enable_implicit_sync=true is propagated as a compile-time arg.
        dfb_config.enable_implicit_sync = false;
    }

    SingleDfbContext ctx = make_single_dfb_context(mesh_device, dfb_config, core_range_set, num_entries_in_buffer);

    Program program =
        is_quasar ? build_single_dfb_program_quasar(*mesh_device, producer_type, consumer_type, core_range_set, ctx)
                  : build_single_dfb_program_legacy(dfb_config, producer_type, consumer_type, core_range_set, ctx);

    IDevice* device = mesh_device->get_devices()[0];

    if (producer_type == DFBPorCType::TENSIX) {
        prefill_tensix_producer_l1(device, ctx);
    }

    // Launch program; verify out_buffer only for DM → DM paths (Tensix consumer
    // does not write to DRAM, so out_buffer verification is skipped there).
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    execute_program_and_verify(
        mesh_device,
        program,
        ctx.in_buffer,
        ctx.out_buffer,
        zero_coord,
        ctx.input,
        /*verify_output=*/(consumer_type == DFBPorCType::DM));

    if (consumer_type == DFBPorCType::TENSIX) {
        verify_tensix_consumer_l1(device, ctx);
    }
}

// Quasar-only: a 3-kernel pipeline (DM producer -> Tensix compute -> DM consumer)
// connected by two DFBs (DM->Tensix input DFB, Tensix->DM output DFB).
void run_in_dfb_out_dfb_program(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    experimental::dfb::DataflowBufferConfig& dm2tensix_config,
    experimental::dfb::DataflowBufferConfig& tensix2dm_config) {
    TT_FATAL(mesh_device->get_devices()[0]->arch() == ARCH::QUASAR, "run_in_dfb_out_dfb_program is Quasar-only");
    TT_FATAL(
        dm2tensix_config.num_entries == tensix2dm_config.num_entries,
        "Num entries must be the same for in and out DFBs");
    TT_FATAL(
        dm2tensix_config.entry_size == tensix2dm_config.entry_size, "Entry size must be the same for in and out DFBs");

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    const uint32_t buffer_size = dm2tensix_config.entry_size * dm2tensix_config.num_entries;
    distributed::DeviceLocalBufferConfig local_buffer_config{.page_size = buffer_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
    auto in_buffer = distributed::MeshBuffer::create(buffer_config, local_buffer_config, mesh_device.get());
    auto out_buffer = distributed::MeshBuffer::create(buffer_config, local_buffer_config, mesh_device.get());

    log_info(tt::LogTest, "In Buffer: [address: {} B, size: {} B]", in_buffer->address(), in_buffer->size());
    log_info(tt::LogTest, "Out Buffer: [address: {} B, size: {} B]", out_buffer->address(), out_buffer->size());

    constexpr const char* IN_DFB = "in_dfb";
    constexpr const char* OUT_DFB = "out_dfb";
    constexpr const char* PRODUCER = "producer";
    constexpr const char* COMPUTE = "compute";
    constexpr const char* CONSUMER = "consumer";

    const uint32_t num_entries_per_producer = dm2tensix_config.num_entries / dm2tensix_config.num_producers;
    const bool in_is_all = (dm2tensix_config.cap == dfb::AccessPattern::ALL);
    const bool out_is_all = (tensix2dm_config.cap == dfb::AccessPattern::ALL);
    const uint32_t num_entries_per_unpacker = dm2tensix_config.num_entries / dm2tensix_config.num_consumers;
    const uint32_t num_entries_per_packer = tensix2dm_config.num_entries / tensix2dm_config.num_producers;
    TT_FATAL(
        num_entries_per_unpacker == num_entries_per_packer, "Num entries per unpacker and packer must be the same");
    const uint32_t num_entries_per_consumer =
        out_is_all ? tensix2dm_config.num_entries : tensix2dm_config.num_entries / tensix2dm_config.num_consumers;

    experimental::metal2_host_api::DataflowBufferSpec in_dfb_spec{
        .unique_id = IN_DFB,
        .entry_size = dm2tensix_config.entry_size,
        .num_entries = dm2tensix_config.num_entries,
        .data_format_metadata = dm2tensix_config.data_format,
        .disable_implicit_sync = true,
    };
    experimental::metal2_host_api::DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = tensix2dm_config.entry_size,
        .num_entries = tensix2dm_config.num_entries,
        .data_format_metadata = tensix2dm_config.data_format,
        .disable_implicit_sync = true,
    };

    experimental::metal2_host_api::KernelSpec producer_spec{
        .unique_id = PRODUCER,
        .source =
            experimental::metal2_host_api::KernelSpec::SourceFilePath{
                "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer.cpp"},
        .num_threads = static_cast<uint8_t>(dm2tensix_config.num_producers),
        .dfb_bindings = {{
            .dfb_spec_name = IN_DFB,
            .local_accessor_name = "out",
            .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::PRODUCER,
            .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
        }},
        .compile_time_arg_bindings =
            {
                {"num_entries_per_producer", num_entries_per_producer},
                {"implicit_sync", 0u},
                {"consume_all", static_cast<uint32_t>(in_is_all ? 1u : 0u)},
                {"num_producers", dm2tensix_config.num_producers},
            },
        // Per-node varargs: [src_addr, chunk_offset]
        .runtime_arguments_schema = {.num_runtime_varargs = 2},
        .config_spec =
            experimental::metal2_host_api::DataMovementConfiguration{
                .gen2_data_movement_config =
                    experimental::metal2_host_api::DataMovementConfiguration::Gen2DataMovementConfig{}},
    };

    experimental::metal2_host_api::KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =
            experimental::metal2_host_api::KernelSpec::SourceFilePath{
                "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6.cpp"},
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = IN_DFB,
                 .local_accessor_name = "in",
                 .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::CONSUMER,
                 .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .local_accessor_name = "out",
                 .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::PRODUCER,
                 .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
             }},
        .compile_time_arg_bindings = {{"num_entries", num_entries_per_unpacker}},
        .config_spec = experimental::metal2_host_api::ComputeConfiguration{},
    };

    experimental::metal2_host_api::KernelSpec consumer_spec{
        .unique_id = CONSUMER,
        .source =
            experimental::metal2_host_api::KernelSpec::SourceFilePath{
                "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer.cpp"},
        .num_threads = static_cast<uint8_t>(tensix2dm_config.num_consumers),
        .dfb_bindings = {{
            .dfb_spec_name = OUT_DFB,
            .local_accessor_name = "in",
            .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::CONSUMER,
            .access_pattern = out_is_all ? experimental::metal2_host_api::DFBAccessPattern::ALL
                                         : experimental::metal2_host_api::DFBAccessPattern::STRIDED,
        }},
        .compile_time_arg_bindings =
            {
                {"num_entries_per_consumer", num_entries_per_consumer},
                {"blocked_consumer", static_cast<uint32_t>(out_is_all ? 1u : 0u)},
                {"implicit_sync", 0u},
                {"num_consumers", tensix2dm_config.num_consumers},
            },
        // Per-node varargs: [dst_addr, chunk_offset]
        .runtime_arguments_schema = {.num_runtime_varargs = 2},
        .config_spec =
            experimental::metal2_host_api::DataMovementConfiguration{
                .gen2_data_movement_config =
                    experimental::metal2_host_api::DataMovementConfiguration::Gen2DataMovementConfig{}},
    };

    CoreCoord logical_core(0, 0);
    experimental::metal2_host_api::WorkUnitSpec wu{
        .unique_id = "main",
        .kernels = {PRODUCER, COMPUTE, CONSUMER},
        .target_nodes = logical_core,
    };

    experimental::metal2_host_api::ProgramSpec spec{
        .program_id = "in_dfb_out_dfb",
        .kernels = {producer_spec, compute_spec, consumer_spec},
        .dataflow_buffers = {in_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };

    Program program = experimental::metal2_host_api::MakeProgramFromSpec(*mesh_device, spec);

    using NodeVarargs = experimental::metal2_host_api::ProgramRunParams::KernelRunParams::NodeVarargs;
    experimental::metal2_host_api::ProgramRunParams run_params;
    run_params.kernel_run_params = {
        experimental::metal2_host_api::ProgramRunParams::KernelRunParams{
            .kernel_spec_name = PRODUCER,
            .runtime_varargs = {NodeVarargs{
                experimental::metal2_host_api::NodeCoord{logical_core.x, logical_core.y},
                {static_cast<uint32_t>(in_buffer->address()), 0u}}},
        },
        experimental::metal2_host_api::ProgramRunParams::KernelRunParams{
            .kernel_spec_name = COMPUTE,
        },
        experimental::metal2_host_api::ProgramRunParams::KernelRunParams{
            .kernel_spec_name = CONSUMER,
            .runtime_varargs = {NodeVarargs{
                experimental::metal2_host_api::NodeCoord{logical_core.x, logical_core.y},
                {static_cast<uint32_t>(out_buffer->address()), 0u}}},
        },
    };
    experimental::metal2_host_api::SetProgramRunParameters(program, run_params);

    auto input = tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 100, buffer_size / sizeof(uint32_t));
    execute_program_and_verify(mesh_device, program, in_buffer, out_buffer, zero_coord, input);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB1Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR and GetParam()) {
        GTEST_SKIP();
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    uint32_t num_entries_in_buffer = 18;
    CoreRangeSet core_range_set(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM, core_range_set, num_entries_in_buffer);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB1Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR and GetParam()) {
        GTEST_SKIP();
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB1Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR and GetParam()) {
        GTEST_SKIP();
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

// TEST_F(MeshDeviceFixture, DMTensixDMTest2xDFB1Sx1S) {
//     if (devices_.at(0)->arch() != ARCH::QUASAR) {
//         GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
//     }
//     experimental::dfb::DataflowBufferConfig dm2tensix_config{
//         .entry_size = 1024,
//         .num_entries = 16,
//         .num_producers = 1,
//         .pap = dfb::AccessPattern::STRIDED,
//         .num_consumers = 1,
//         .cap = dfb::AccessPattern::STRIDED,
//         .enable_implicit_sync = false};

//     experimental::dfb::DataflowBufferConfig tensix2dm_config{
//         .entry_size = 1024,
//         .num_entries = 16,
//         .num_producers = 1,
//         .pap = dfb::AccessPattern::STRIDED,
//         .num_consumers = 1,
//             .cap = dfb::AccessPattern::STRIDED,
//         .enable_implicit_sync = false};

//     run_in_dfb_out_dfb_program(this->devices_.at(0), dm2tensix_config, tensix2dm_config);
// }

// TEST_F(MeshDeviceFixture, DMTensixDMTest1xDFB2Sx1S1xDFB1Sx2S) {
//     if (devices_.at(0)->arch() != ARCH::QUASAR) {
//         GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
//     }
//     experimental::dfb::DataflowBufferConfig dm2tensix_config{
//         .entry_size = 1024,
//         .num_entries = 16,
//         .num_producers = 2,
//         .pap = dfb::AccessPattern::STRIDED,
//         .num_consumers = 1,
//         .cap = dfb::AccessPattern::STRIDED,
//         .enable_implicit_sync = false};

//     experimental::dfb::DataflowBufferConfig tensix2dm_config{
//         .entry_size = 1024,
//         .num_entries = 16,
//         .num_producers = 1,
//         .pap = dfb::AccessPattern::STRIDED,
//         .num_consumers = 2,
//         .cap = dfb::AccessPattern::STRIDED,
//         .enable_implicit_sync = false};

//     run_in_dfb_out_dfb_program(this->devices_.at(0), dm2tensix_config, tensix2dm_config);
// }

// TEST_F(MeshDeviceFixture, DMTensixDMTest1xDFB4Sx1S1xDFB1Sx4S) {
//     if (devices_.at(0)->arch() != ARCH::QUASAR) {
//         GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
//     }
//     experimental::dfb::DataflowBufferConfig dm2tensix_config{
//         .entry_size = 1024,
//         .num_entries = 16,
//         .num_producers = 4,
//         .pap = dfb::AccessPattern::STRIDED,
//         .num_consumers = 1,
//         .cap = dfb::AccessPattern::STRIDED,
//         .enable_implicit_sync = false};

//     experimental::dfb::DataflowBufferConfig tensix2dm_config{
//         .entry_size = 1024,
//         .num_entries = 16,
//         .num_producers = 1,
//         .pap = dfb::AccessPattern::STRIDED,
//         .num_consumers = 4,
//         .cap = dfb::AccessPattern::STRIDED,
//         .enable_implicit_sync = false};

//     run_in_dfb_out_dfb_program(this->devices_.at(0), dm2tensix_config, tensix2dm_config);
// }

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB1Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB1Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB1Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB4Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB4Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB4Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB4Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    uint32_t num_entries_in_buffer = 29;
    CoreRangeSet core_range_set(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM, core_range_set, num_entries_in_buffer);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB4Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB4Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB2Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 2,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    uint32_t num_entries_in_buffer = 21;
    CoreRangeSet core_range_set(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM, core_range_set, num_entries_in_buffer);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB2Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 2,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB2Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 2,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB4Sx2S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 2,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB4Sx2S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 2,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB4Sx2S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 2,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

// AccessPattern::ALL

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB1Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB1Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB1Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB4Sx1B) { // mismatching
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB4Sx1B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB4Sx1B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB4Sx4B) { // mismatching
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB4Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB4Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB4Sx2B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 2,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB4Sx2B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 2,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB4Sx2B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 4,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 2,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTest1xDFB2Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 2,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, DMTensixTest1xDFB2Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 2,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::TENSIX);
}

TEST_P(DFBImplicitSyncParamFixture, TensixDMTest1xDFB2Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 2,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::TENSIX, DFBPorCType::DM);
}

TEST_P(DFBImplicitSyncParamFixture, MultiCoreDMTest2Core_1Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 1,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    CoreRangeSet core_range_set(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0)));
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM, core_range_set);
}

TEST_P(DFBImplicitSyncParamFixture, MultiCoreDMTest2Core_2Sx2S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 2,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 2,
        .cap = dfb::AccessPattern::STRIDED,
        .enable_implicit_sync = GetParam()};

    CoreRangeSet core_range_set(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0)));
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM, core_range_set);
}

TEST_P(DFBImplicitSyncParamFixture, MultiCoreDMTest2Core_1Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping DFB test for WH/BH until DFB is backported";
    }
    experimental::dfb::DataflowBufferConfig config{
        .entry_size = 1024,
        .num_entries = 16,
        .num_producers = 1,
        .pap = dfb::AccessPattern::STRIDED,
        .num_consumers = 4,
        .cap = dfb::AccessPattern::ALL,
        .enable_implicit_sync = GetParam()};

    CoreRangeSet core_range_set(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0)));
    run_single_dfb_program(this->devices_.at(0), config, DFBPorCType::DM, DFBPorCType::DM, core_range_set);
}

INSTANTIATE_TEST_SUITE_P(
    ImplicitSync,
    DFBImplicitSyncParamFixture,
    ::testing::Bool(),
    ImplicitSyncParamName);

// Runs an intra-tensix DFB program on one core.
static void run_intra_tensix_dfb_program(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    uint32_t entry_size,
    uint32_t num_entries,
    uint32_t num_threads) {
    IDevice* device = mesh_device->get_devices()[0];

    CoreCoord logical_core(0, 0);
    CoreRangeSet core_range_set(CoreRange(logical_core, logical_core));

    const uint32_t words_per_entry = entry_size / sizeof(uint32_t);

    TT_FATAL(
        num_entries % num_threads == 0,
        "num_entries ({}) must be divisible by num_threads ({}) for intra-tensix block partitioning",
        num_entries, num_threads);
    const uint32_t entries_per_neo = num_entries / num_threads;

    constexpr const char* DFB_NAME = "dfb";
    constexpr const char* COMPUTE_KERNEL = "compute";

    // Legacy enable_implicit_sync = false -> disable_implicit_sync = true.
    // (Self-looped INTRA DFBs require implicit sync OFF at the lower DFB layer.)
    experimental::metal2_host_api::DataflowBufferSpec dfb_spec{
        .unique_id = DFB_NAME,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .disable_implicit_sync = true,
    };

    // The compute kernel self-loops the DFB: packer TRISC2 and unpacker TRISC0
    // on each Neo share the Tensix-only TC allocated for that Neo. The INTRA
    // self-loop scope is the default, but we set it explicitly to make the
    // contract visible at the call site (matches the legacy TensixScope::INTRA).
    experimental::metal2_host_api::KernelSpec compute_spec{
        .unique_id = COMPUTE_KERNEL,
        .source =
            experimental::metal2_host_api::KernelSpec::SourceFilePath{
                "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_intra.cpp"},
        .num_threads = static_cast<uint8_t>(num_threads),
        .dfb_bindings =
            {{
                 .dfb_spec_name = DFB_NAME,
                 .local_accessor_name = "out",
                 .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::PRODUCER,
                 .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = DFB_NAME,
                 .local_accessor_name = "in",
                 .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::CONSUMER,
                 .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
             }},
        .compile_time_arg_bindings =
            {
                {"entries_per_neo", entries_per_neo},
                {"words_per_entry", words_per_entry},
            },
        .config_spec = experimental::metal2_host_api::ComputeConfiguration{},
        .dfb_compute_self_loop_scopes = {{
            .dfb_spec_name = DFB_NAME,
            .scope = experimental::metal2_host_api::KernelSpec::DFBComputeSelfLoopScope::Scope::INTRA,
        }},
    };

    experimental::metal2_host_api::WorkUnitSpec wu{
        .unique_id = "main",
        .kernels = {COMPUTE_KERNEL},
        .target_nodes = core_range_set,
    };

    experimental::metal2_host_api::ProgramSpec spec{
        .program_id = "intra_tensix_dfb",
        .kernels = {compute_spec},
        .dataflow_buffers = {dfb_spec},
        .work_units = {wu},
    };

    Program program = experimental::metal2_host_api::MakeProgramFromSpec(*mesh_device, spec);

    const uint32_t total_size = num_entries * entry_size;
    auto input = tt::test_utils::generate_uniform_random_vector<uint32_t>(
        0, 100, total_size / sizeof(uint32_t));

    const uint32_t dfb_l1_addr =
        static_cast<uint32_t>(device->allocator()->get_base_allocator_addr(HalMemType::L1));

    detail::WriteToDeviceL1(device, logical_core, dfb_l1_addr, input);

    detail::LaunchProgram(device, program, true /*wait_until_cores_done*/);

    // Packer increments each word by 1, then unpacker increments it by 1 → +2 per word.
    // This holds for every Neo's ring independently, so the entire L1 region is input + 2.
    std::vector<uint32_t> expected(input.size());
    for (size_t i = 0; i < input.size(); i++) {
        expected[i] = input[i] + 2;
    }

    std::vector<uint32_t> l1_data;
    detail::ReadFromDeviceL1(device, logical_core, dfb_l1_addr, total_size, l1_data);
    EXPECT_EQ(expected, l1_data) << "Intra-tensix DFB L1 mismatch";
}

TEST_F(MeshDeviceFixture, TensixIntraTest1xDFB1Sx1S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping intra-tensix DFB test for WH/BH until DFB is backported";
    }
    run_intra_tensix_dfb_program(this->devices_.at(0), /*entry_size=*/1024, /*num_entries=*/16, /*num_threads=*/1);
}

TEST_F(MeshDeviceFixture, TensixIntraTest1xDFB4Sx4S) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping intra-tensix DFB test for WH/BH until DFB is backported";
    }
    run_intra_tensix_dfb_program(this->devices_.at(0), /*entry_size=*/1024, /*num_entries=*/16, /*num_threads=*/4);
}

TEST_F(MeshDeviceFixture, TensixIntraAndRemapperTest_4Neo_DM1Sx4B) {
    if (devices_.at(0)->arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Skipping combined intra-tensix + remapper DFB test for WH/BH until DFB is backported";
    }

    auto& mesh_device = this->devices_.at(0);
    IDevice* device = mesh_device->get_devices()[0];
    CoreCoord logical_core(0, 0);
    CoreRangeSet core_range_set(CoreRange(logical_core, logical_core));

    constexpr uint32_t entry_size  = 1024;
    constexpr uint32_t num_entries = 16;
    constexpr uint32_t num_neos    = 4;
    const uint32_t words_per_entry = entry_size / sizeof(uint32_t);
    const uint32_t entries_per_neo = num_entries / num_neos;  // = 4

    constexpr const char* REMAPPER_DFB = "remapper_dfb";
    constexpr const char* INTRA_DFB = "intra_dfb";
    constexpr const char* DM_PRODUCER = "dm_producer";
    constexpr const char* COMPUTE = "compute";

    // dfb(0): DM->Tensix, 1Sx4B with remapper, legacy enable_implicit_sync = true ->
    // disable_implicit_sync = false (default). Program-level
    // _unsafe_disable_dm0_dm1_reservation_for_bob = true is required because of this DFB.
    experimental::metal2_host_api::DataflowBufferSpec remapper_dfb_spec{
        .unique_id = REMAPPER_DFB,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // dfb(1): intra-tensix, 4 packer->unpacker pairs, hidden TCs.
    // Legacy enable_implicit_sync = false -> disable_implicit_sync = true.
    // (Self-looped INTRA DFBs require implicit sync OFF at the lower DFB layer.)
    experimental::metal2_host_api::DataflowBufferSpec intra_dfb_spec{
        .unique_id = INTRA_DFB,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .disable_implicit_sync = true,
    };

    const uint32_t buf_size = num_entries * entry_size;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    distributed::DeviceLocalBufferConfig local_cfg{.page_size = entry_size, .buffer_type = BufferType::DRAM};
    auto in_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = buf_size}, local_cfg, mesh_device.get());

    // DM producer (1 thread, implicit sync enabled): reads DRAM in_buffer -> dfb(0) via NOC.
    // Quasar branch of dfb_producer.cpp uses named CTAs and runtime varargs [src_addr, chunk_offset].
    experimental::metal2_host_api::KernelSpec dm_producer_spec{
        .unique_id = DM_PRODUCER,
        .source =
            experimental::metal2_host_api::KernelSpec::SourceFilePath{
                "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer.cpp"},
        .num_threads = 1,
        .dfb_bindings = {{
            .dfb_spec_name = REMAPPER_DFB,
            .local_accessor_name = "out",
            .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::PRODUCER,
            .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
        }},
        .compile_time_arg_bindings =
            {
                {"num_entries_per_producer", num_entries},  // 1 producer owns all entries
                {"implicit_sync", 1u},
                {"consume_all", 0u},  // producer is always STRIDED
                {"num_producers", 1u},
            },
        // Per-node varargs: [src_addr, chunk_offset]
        .runtime_arguments_schema = {.num_runtime_varargs = 2},
        .config_spec =
            experimental::metal2_host_api::DataMovementConfiguration{
                .gen2_data_movement_config =
                    experimental::metal2_host_api::DataMovementConfiguration::Gen2DataMovementConfig{}},
    };

    // Combined compute kernel (4 Neo clusters): consumes dfb(0) (remapper, ALL pattern)
    // and self-loops dfb(1) (intra-tensix, STRIDED).
    //   CTA[0] = num_entries      - ALL consumer loop count (each UNPACK sees all 16 entries)
    //   CTA[1] = entries_per_neo  - intra-tensix loop count per Neo (= 4)
    //   CTA[2] = words_per_entry  - words per dfb(1) entry for in-place increment
    // dfb_compute_self_loop_scopes is set ONLY for the intra DFB; the remapper DFB has
    // a separate producer kernel and does not self-loop.
    experimental::metal2_host_api::KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =
            experimental::metal2_host_api::KernelSpec::SourceFilePath{
                "tests/tt_metal/tt_metal/test_kernels/compute/dfb_intra_and_consume_all.cpp"},
        .num_threads = static_cast<uint8_t>(num_neos),
        .dfb_bindings =
            {{
                 .dfb_spec_name = REMAPPER_DFB,
                 .local_accessor_name = "remapper_in",
                 .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::CONSUMER,
                 .access_pattern = experimental::metal2_host_api::DFBAccessPattern::ALL,
             },
             {
                 .dfb_spec_name = INTRA_DFB,
                 .local_accessor_name = "intra_out",
                 .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::PRODUCER,
                 .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = INTRA_DFB,
                 .local_accessor_name = "intra_in",
                 .endpoint_type = experimental::metal2_host_api::KernelSpec::DFBEndpointType::CONSUMER,
                 .access_pattern = experimental::metal2_host_api::DFBAccessPattern::STRIDED,
             }},
        .compile_time_arg_bindings =
            {
                {"num_entries_consumer", num_entries},
                {"entries_per_neo", entries_per_neo},
                {"words_per_entry", words_per_entry},
            },
        .config_spec = experimental::metal2_host_api::ComputeConfiguration{},
        .dfb_compute_self_loop_scopes = {{
            .dfb_spec_name = INTRA_DFB,
            .scope = experimental::metal2_host_api::KernelSpec::DFBComputeSelfLoopScope::Scope::INTRA,
        }},
    };

    experimental::metal2_host_api::WorkUnitSpec wu{
        .unique_id = "main",
        .kernels = {DM_PRODUCER, COMPUTE},
        .target_nodes = core_range_set,
    };

    // DFB order in dataflow_buffers determines logical DFB IDs used by the kernel
    // (dfb_intra_and_consume_all.cpp uses positional access: dfb_consumer(0)=remapper,
    // dfb_intra(1)=intra). Keep remapper first to match.
    experimental::metal2_host_api::ProgramSpec spec{
        .program_id = "intra_and_remapper_dfb",
        .kernels = {dm_producer_spec, compute_spec},
        .dataflow_buffers = {remapper_dfb_spec, intra_dfb_spec},
        .work_units = {wu},
        // Implicit-sync remapper DFB requires DM0/DM1 setup; lift the reservation.
        ._unsafe_disable_dm0_dm1_reservation_for_bob = true,
    };

    Program program = experimental::metal2_host_api::MakeProgramFromSpec(*mesh_device, spec);

    // Per-node runtime varargs for DM producer: [src_addr, chunk_offset].
    using NodeVarargs = experimental::metal2_host_api::ProgramRunParams::KernelRunParams::NodeVarargs;
    experimental::metal2_host_api::ProgramRunParams run_params;
    run_params.kernel_run_params = {
        experimental::metal2_host_api::ProgramRunParams::KernelRunParams{
            .kernel_spec_name = DM_PRODUCER,
            .runtime_varargs = {NodeVarargs{
                experimental::metal2_host_api::NodeCoord{logical_core.x, logical_core.y},
                {static_cast<uint32_t>(in_buffer->address()), 0u}}},
        },
        experimental::metal2_host_api::ProgramRunParams::KernelRunParams{
            .kernel_spec_name = COMPUTE,
        },
    };
    experimental::metal2_host_api::SetProgramRunParameters(program, run_params);

    // L1 layout follows DFB creation order in dataflow_buffers:
    //   [l1_base + 0              ] -> dfb(0) remapper ring  (num_entries * entry_size bytes)
    //   [l1_base + remapper_size  ] -> dfb(1) intra ring     (num_entries * entry_size bytes)
    const uint32_t l1_base           = static_cast<uint32_t>(device->allocator()->get_base_allocator_addr(HalMemType::L1));
    const uint32_t remapper_ring_size = num_entries * entry_size;
    const uint32_t intra_l1_addr     = l1_base + remapper_ring_size;

    // Pre-fill dfb(1)'s intra-tensix ring; kernel adds +2 per word.
    auto input_intra = tt::test_utils::generate_uniform_random_vector<uint32_t>(
        0, 100, num_entries * words_per_entry);
    detail::WriteToDeviceL1(device, logical_core, intra_l1_addr, input_intra);

    // Fill DRAM in_buffer; DM NOC-reads this into dfb(0)'s ring.
    auto input_remapper = tt::test_utils::generate_uniform_random_vector<uint32_t>(
        0, 100, num_entries * words_per_entry);
    distributed::WriteShard(this->devices_.at(0)->mesh_command_queue(), in_buffer, input_remapper, zero_coord, true);

    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    detail::LaunchProgram(device, program, true /*wait_until_cores_done*/);

    // Verify dfb(1): packer +1, unpacker +1 -> net +2 per word.
    {
        std::vector<uint32_t> expected(input_intra.size());
        for (size_t i = 0; i < input_intra.size(); i++) {
            expected[i] = input_intra[i] + 2;
        }
        std::vector<uint32_t> l1_data;
        detail::ReadFromDeviceL1(device, logical_core, intra_l1_addr, num_entries * entry_size, l1_data);
        EXPECT_EQ(expected, l1_data) << "Intra-tensix DFB L1 mismatch";
    }

    // Verify dfb(0): DM NOC-wrote input_remapper into L1; Tensix consumed but did not overwrite.
    {
        std::vector<uint32_t> l1_data;
        detail::ReadFromDeviceL1(device, logical_core, l1_base, num_entries * entry_size, l1_data);
        EXPECT_EQ(input_remapper, l1_data) << "DM->Tensix strided x all DFB L1 mismatch";
    }
}

}  // end namespace tt::tt_metal
