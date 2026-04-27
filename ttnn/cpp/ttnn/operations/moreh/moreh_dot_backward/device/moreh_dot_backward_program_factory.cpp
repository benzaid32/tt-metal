// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_dot_backward_device_operation.hpp"
#include <tt-metalium/tensor_accessor_args.hpp>
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"

namespace ttnn::operations::moreh::moreh_dot_backward {

tt::tt_metal::ProgramDescriptor MorehDotBackwardOperation::SingleCore::create_descriptor(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& output_grad = tensor_args.output_grad;
    const auto& input = tensor_args.input;
    const auto& other = tensor_args.other;
    const auto& input_grad = tensor_return_value.at(0);
    const auto& other_grad = tensor_return_value.at(1);

    CoreCoord core = {0, 0};
    CoreRangeSet core_range = CoreRangeSet(CoreRange(core, core));

    tt::DataFormat cb_data_format = datatype_to_dataformat_converter(output_grad.dtype());
    uint32_t single_tile_size = tile_size(cb_data_format);

    auto* src0_buffer = output_grad.buffer();
    auto* src1_buffer = input.buffer();
    auto* src2_buffer = other.buffer();

    uint32_t num_tiles = input.physical_volume() / tt::constants::TILE_HW;

    const uint32_t in0_t = 2;
    const uint32_t in1_t = 2;
    const uint32_t in2_t = 2;
    const uint32_t out0_t = 2;
    const uint32_t out1_t = 2;

    ProgramDescriptor desc;

    // ---- Circular buffers ----
    auto make_cb = [&](uint8_t cb_idx, uint32_t num_tiles) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = num_tiles * single_tile_size,
            .core_ranges = core_range,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_idx,
                .data_format = cb_data_format,
                .page_size = single_tile_size,
            }}},
        });
    };
    make_cb(static_cast<uint8_t>(CBIndex::c_0), in0_t);
    make_cb(static_cast<uint8_t>(CBIndex::c_1), in1_t);
    make_cb(static_cast<uint8_t>(CBIndex::c_2), in2_t);
    make_cb(static_cast<uint8_t>(CBIndex::c_16), out0_t);
    make_cb(static_cast<uint8_t>(CBIndex::c_17), out1_t);

    bool has_input_grad = input_grad.has_value();
    bool has_other_grad = other_grad.has_value();

    // ---- Reader kernel ----
    KernelDescriptor::CompileTimeArgs reader_compile_time_args = {};
    TensorAccessorArgs(src0_buffer).append_to(reader_compile_time_args);
    TensorAccessorArgs(src1_buffer).append_to(reader_compile_time_args);
    TensorAccessorArgs(src2_buffer).append_to(reader_compile_time_args);

    uint32_t dst0_address = 0;
    uint32_t dst1_address = 0;

    if (has_input_grad) {
        const auto& input_grad_tensor = input_grad.value();
        auto* dst0_buffer = input_grad_tensor.buffer();
        TT_ASSERT(dst0_buffer != nullptr, "input_grad buffer should be allocated on device!");
        dst0_address = dst0_buffer->address();
    }

    if (has_other_grad) {
        const auto& other_grad_tensor = other_grad.value();
        auto* dst1_buffer = other_grad_tensor.buffer();
        TT_ASSERT(dst1_buffer != nullptr, "other_grad buffer should be allocated on device!");
        dst1_address = dst1_buffer->address();
    }

    // ---- Writer kernel ----
    KernelDescriptor::CompileTimeArgs writer_compile_time_args = {
        static_cast<uint32_t>(CBIndex::c_16),
        static_cast<uint32_t>(CBIndex::c_17),
    };
    TensorAccessorArgs(has_input_grad ? input_grad.value().buffer() : nullptr).append_to(writer_compile_time_args);
    TensorAccessorArgs(has_other_grad ? other_grad.value().buffer() : nullptr).append_to(writer_compile_time_args);

    KernelDescriptor reader_desc;
    reader_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/moreh/moreh_dot_backward/device/kernels/reader_moreh_dot_backward.cpp";
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = core_range;
    reader_desc.compile_time_args = std::move(reader_compile_time_args);
    reader_desc.config = ReaderConfigDescriptor{};
    reader_desc.runtime_args.emplace_back(
        core,
        KernelDescriptor::CoreRuntimeArgs{
            static_cast<uint32_t>(has_input_grad),
            static_cast<uint32_t>(has_other_grad),
            src0_buffer->address(),
            src1_buffer->address(),
            src2_buffer->address(),
            num_tiles,
            0});

    KernelDescriptor writer_desc;
    writer_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/moreh/moreh_dot_backward/device/kernels/writer_moreh_dot_backward.cpp";
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = core_range;
    writer_desc.compile_time_args = std::move(writer_compile_time_args);
    writer_desc.config = WriterConfigDescriptor{};
    writer_desc.runtime_args.emplace_back(
        core,
        KernelDescriptor::CoreRuntimeArgs{
            static_cast<uint32_t>(has_input_grad),
            static_cast<uint32_t>(has_other_grad),
            dst0_address,
            dst1_address,
            num_tiles,
            0});

    // ---- Compute kernel ----
    KernelDescriptor compute_desc;
    compute_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/moreh/moreh_dot_backward/device/kernels/moreh_dot_backward.cpp";
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = core_range;
    compute_desc.compile_time_args = {};
    compute_desc.config = ComputeConfigDescriptor{};
    compute_desc.runtime_args.emplace_back(
        core,
        KernelDescriptor::CoreRuntimeArgs{
            static_cast<uint32_t>(has_input_grad), static_cast<uint32_t>(has_other_grad), num_tiles});

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));

    return desc;
}

}  // namespace ttnn::operations::moreh::moreh_dot_backward
