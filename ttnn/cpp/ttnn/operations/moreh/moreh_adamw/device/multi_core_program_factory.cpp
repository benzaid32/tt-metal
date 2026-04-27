// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <optional>

#include "moreh_adamw_device_operation.hpp"
#include <tt-metalium/work_split.hpp>
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include <tt-metalium/tensor_accessor_args.hpp>

namespace ttnn::operations::moreh::moreh_adamw {

tt::tt_metal::ProgramDescriptor MorehAdamWDeviceOperation::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const Tensor& param_in = tensor_args.param_in;
    const Tensor& grad = tensor_args.grad;
    const Tensor& exp_avg_in = tensor_args.exp_avg_in;
    const Tensor& exp_avg_sq_in = tensor_args.exp_avg_sq_in;

    float lr = operation_attributes.lr;
    float beta1 = operation_attributes.beta1;
    float beta2 = operation_attributes.beta2;
    float eps = operation_attributes.eps;
    float weight_decay = operation_attributes.weight_decay;
    uint32_t step = operation_attributes.step;
    bool amsgrad = operation_attributes.amsgrad;

    uint32_t num_units = param_in.physical_volume() / tt::constants::TILE_HW;

    const std::optional<Tensor>& max_exp_avg_sq_in = tensor_args.max_exp_avg_sq_in;

    // It's guarantee that param_out, exp_avg_out, exp_avg_sq_out are created.
    const Tensor& param_out = tensor_return_value.at(0).value();
    const Tensor& exp_avg_out = tensor_return_value.at(1).value();
    const Tensor& exp_avg_sq_out = tensor_return_value.at(2).value();
    const std::optional<Tensor>& max_exp_avg_sq_out =
        amsgrad ? std::optional<const Tensor>{tensor_return_value.at(3)} : std::nullopt;

    DeviceComputeKernelConfig compute_kernel_config = operation_attributes.compute_kernel_config;

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    tt_metal::IDevice* device = param_in.device();
    auto grid = device->compute_with_storage_grid_size();
    const auto num_cores_y = grid.y;

    auto [num_cores, all_cores, core_group_1, core_group_2, num_units_per_core_group_1, num_units_per_core_group_2] =
        tt_metal::split_work_to_cores(grid, num_units);

    auto arch = param_in.device()->arch();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(arch, compute_kernel_config);

    ////////////////////////////////////////////////////////////////////////////
    //                         CircularBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    auto data_format = tt_metal::datatype_to_dataformat_converter(param_in.dtype());
    auto intermed_cb_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : data_format;

    ProgramDescriptor desc;

    auto add_cb = [&](CBIndex cb_id, uint32_t num_tiles, tt::DataFormat fmt) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = num_tiles * tile_size(fmt),
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_id),
                .data_format = fmt,
                .page_size = tile_size(fmt),
            }}},
        });
    };

    add_cb(CBIndex::c_0, 1, data_format);         // param_in
    add_cb(CBIndex::c_1, 1, data_format);         // grad
    add_cb(CBIndex::c_2, 1, data_format);         // exp_avg_in
    add_cb(CBIndex::c_3, 1, data_format);         // exp_avg_sq_in
    add_cb(CBIndex::c_4, 1, data_format);         // max_exp_avg_sq_in (optional)
    add_cb(CBIndex::c_5, 5, intermed_cb_format);  // lr, beta1, beta2, eps, weight_decay
    add_cb(CBIndex::c_6, 1, intermed_cb_format);  // 1.0f

    add_cb(CBIndex::c_24, 1, intermed_cb_format);  // tmp_grad
    add_cb(CBIndex::c_25, 1, intermed_cb_format);  // tmp_exp_avg
    add_cb(CBIndex::c_26, 1, intermed_cb_format);  // tmp_exp_avg_sq
    add_cb(CBIndex::c_27, 1, intermed_cb_format);  // tmp_max_exp_avg_sq
    add_cb(CBIndex::c_28, 1, intermed_cb_format);  // beta1_exponent
    add_cb(CBIndex::c_29, 1, intermed_cb_format);  // beta2_exponent
    add_cb(CBIndex::c_30, 1, intermed_cb_format);  // tmp1
    add_cb(CBIndex::c_31, 1, intermed_cb_format);  // tmp2

    add_cb(CBIndex::c_16, 1, data_format);  // param_out
    add_cb(CBIndex::c_17, 1, data_format);  // exp_avg_out
    add_cb(CBIndex::c_18, 1, data_format);  // exp_avg_sq_out
    add_cb(CBIndex::c_19, 1, data_format);  // max_exp_avg_sq_out (optional)

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    KernelDescriptor::CompileTimeArgs reader_compile_time_args = {};
    TensorAccessorArgs(*param_in.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(*grad.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(*exp_avg_in.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(*exp_avg_sq_in.buffer()).append_to(reader_compile_time_args);
    if (max_exp_avg_sq_in.has_value()) {
        TensorAccessorArgs(*max_exp_avg_sq_in.value().buffer()).append_to(reader_compile_time_args);
    }

    KernelDescriptor::CompileTimeArgs writer_compile_time_args = {};
    TensorAccessorArgs(*param_out.buffer()).append_to(writer_compile_time_args);
    TensorAccessorArgs(*exp_avg_out.buffer()).append_to(writer_compile_time_args);
    TensorAccessorArgs(*exp_avg_sq_out.buffer()).append_to(writer_compile_time_args);
    if (max_exp_avg_sq_out.has_value()) {
        TensorAccessorArgs(*max_exp_avg_sq_out.value().buffer()).append_to(writer_compile_time_args);
    }

    const auto* const reader_kernel_file =
        "ttnn/cpp/ttnn/operations/moreh/moreh_adamw/device/kernels/"
        "reader_moreh_adamw.cpp";
    const auto* const writer_kernel_file =
        "ttnn/cpp/ttnn/operations/moreh/moreh_adamw/device/kernels/"
        "writer_moreh_adamw.cpp";

    KernelDescriptor::Defines data_movement_defines{};
    KernelDescriptor::Defines compute_defines{};
    if (amsgrad) {
        data_movement_defines.emplace_back("AMSGRAD", "1");
        compute_defines.emplace_back("AMSGRAD", "1");
    }
    if (fp32_dest_acc_en) {
        data_movement_defines.emplace_back("FP32_DEST_ACC_EN", "1");
        compute_defines.emplace_back("FP32_DEST_ACC_EN", "1");
    }

    KernelDescriptor reader_desc;
    reader_desc.kernel_source = reader_kernel_file;
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = all_cores;
    reader_desc.compile_time_args = std::move(reader_compile_time_args);
    reader_desc.defines = data_movement_defines;
    reader_desc.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = writer_kernel_file;
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = all_cores;
    writer_desc.compile_time_args = std::move(writer_compile_time_args);
    writer_desc.defines = data_movement_defines;
    writer_desc.config = WriterConfigDescriptor{};

    const auto* const compute_kernel_file = "ttnn/cpp/ttnn/operations/moreh/moreh_adamw/device/kernels/moreh_adamw.cpp";

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);

    KernelDescriptor compute_desc_1;
    compute_desc_1.kernel_source = compute_kernel_file;
    compute_desc_1.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc_1.core_ranges = core_group_1;
    compute_desc_1.compile_time_args = {num_units_per_core_group_1};
    compute_desc_1.defines = compute_defines;
    compute_desc_1.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = unpack_to_dest_mode,
        .math_approx_mode = math_approx_mode,
    };

    KernelDescriptor compute_desc_2;
    bool has_core_group_2 = !core_group_2.ranges().empty();
    if (has_core_group_2) {
        compute_desc_2.kernel_source = compute_kernel_file;
        compute_desc_2.source_type = KernelDescriptor::SourceType::FILE_PATH;
        compute_desc_2.core_ranges = core_group_2;
        compute_desc_2.compile_time_args = {num_units_per_core_group_2};
        compute_desc_2.defines = compute_defines;
        compute_desc_2.config = ComputeConfigDescriptor{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest_mode = unpack_to_dest_mode,
            .math_approx_mode = math_approx_mode,
        };
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t param_in_addr = param_in.buffer()->address();
    const uint32_t grad_addr = grad.buffer()->address();
    const uint32_t exp_avg_in_addr = exp_avg_in.buffer()->address();
    const uint32_t exp_avg_sq_in_addr = exp_avg_sq_in.buffer()->address();
    const uint32_t max_exp_avg_sq_in_addr =
        max_exp_avg_sq_in.has_value() ? max_exp_avg_sq_in.value().buffer()->address() : 0;

    const uint32_t param_out_addr = param_out.buffer()->address();
    const uint32_t exp_avg_out_addr = exp_avg_out.buffer()->address();
    const uint32_t exp_avg_sq_out_addr = exp_avg_sq_out.buffer()->address();
    const uint32_t max_exp_avg_sq_out_addr =
        max_exp_avg_sq_out.has_value() ? max_exp_avg_sq_out.value().buffer()->address() : 0;
    float beta1_exponent = std::pow(beta1, static_cast<float>(step));
    float beta2_exponent = std::pow(beta2, static_cast<float>(step));

    const uint32_t u_lr = std::bit_cast<uint32_t>(lr);
    const uint32_t u_beta1 = std::bit_cast<uint32_t>(beta1);
    const uint32_t u_beta2 = std::bit_cast<uint32_t>(beta2);
    const uint32_t u_eps = std::bit_cast<uint32_t>(eps);
    const uint32_t u_weight_decay = std::bit_cast<uint32_t>(weight_decay);
    const uint32_t u_beta1_exponent = std::bit_cast<uint32_t>(beta1_exponent);
    const uint32_t u_beta2_exponent = std::bit_cast<uint32_t>(beta2_exponent);

    for (uint32_t i = 0, tile_offset = 0; i < num_cores; ++i) {
        CoreCoord core = {i / num_cores_y, i % num_cores_y};

        uint32_t num_tiles_per_core = 0;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_units_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_units_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges.");
        }

        reader_desc.runtime_args.emplace_back(
            core,
            KernelDescriptor::CoreRuntimeArgs{
                param_in_addr,
                grad_addr,
                exp_avg_in_addr,
                exp_avg_sq_in_addr,
                max_exp_avg_sq_in_addr,
                u_lr,
                u_beta1,
                u_beta2,
                u_eps,
                u_weight_decay,
                u_beta1_exponent,
                u_beta2_exponent,
                step,
                static_cast<uint32_t>(amsgrad),
                num_tiles_per_core,
                tile_offset});

        writer_desc.runtime_args.emplace_back(
            core,
            KernelDescriptor::CoreRuntimeArgs{
                param_out_addr,
                exp_avg_out_addr,
                exp_avg_sq_out_addr,
                max_exp_avg_sq_out_addr,
                num_tiles_per_core,
                tile_offset});

        // compute
        if (core_group_1.contains(core)) {
            compute_desc_1.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{step});
        } else if (core_group_2.contains(core)) {
            compute_desc_2.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{step});
        } else {
            TT_THROW("Core not in specified core ranges.");
        }

        tile_offset += num_tiles_per_core;
    }

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc_1));
    if (has_core_group_2) {
        desc.kernels.push_back(std::move(compute_desc_2));
    }

    return desc;
}

}  // namespace ttnn::operations::moreh::moreh_adamw
