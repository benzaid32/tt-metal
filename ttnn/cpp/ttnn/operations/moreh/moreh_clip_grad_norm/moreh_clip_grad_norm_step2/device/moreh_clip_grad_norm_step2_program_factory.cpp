// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <vector>

#include "moreh_clip_grad_norm_step2_device_operation.hpp"
#include <tt-metalium/work_split.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include <tt-metalium/tensor_accessor_args.hpp>

namespace ttnn::operations::moreh::moreh_clip_grad_norm_step2 {

std::tuple<uint32_t, float, bool> get_p_decimal_p_is_negative(float ord) {
    auto p = std::floor(ord);
    auto fractional_part = ord - p;
    const bool p_is_negative = p < 0.0f;
    uint32_t integer_part = static_cast<uint32_t>(std::abs(p));
    return std::make_tuple(integer_part, fractional_part, p_is_negative);
}

tt::tt_metal::ProgramDescriptor MorehClipGradNormStep2Operation::ProgramFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& total_norm) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& tmp_pow_sum = tensor_args.tmp_pow_sum;
    auto norm_type = operation_attributes.norm_type;

    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto num_tiles = tmp_pow_sum.physical_volume() / tt::constants::TILE_HW;

    auto [p, decimal, p_is_negative] = get_p_decimal_p_is_negative(1.0f / norm_type);

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    CoreCoord single_core = {0, 0};
    CoreRangeSet single_core_range = CoreRangeSet(CoreRange(single_core, single_core));

    ////////////////////////////////////////////////////////////////////////////
    //                         CircularBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t in0_t = 1;  // input(==tmp_pow_sum)
    const uint32_t in1_t = 1;  // decimal

    // x^p * exp(log(x) * decimal)
    const uint32_t out0_t = 1;  // output(==total_norm)

    const uint32_t im0_t = 1;  // Sum[tmp_pow_sum](==x)
    const uint32_t im1_t = 1;  // x^p
    const uint32_t im2_t = 1;  // log(x)
    const uint32_t im3_t = 1;  // exp(log(x) * decimal)

    const auto cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(total_norm.dtype());

    ProgramDescriptor desc;

    auto add_cb = [&](uint8_t buffer_index, uint32_t num_tiles_for_cb) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = num_tiles_for_cb * tile_size(cb_data_format),
            .core_ranges = single_core_range,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = buffer_index,
                .data_format = cb_data_format,
                .page_size = tile_size(cb_data_format),
            }}},
        });
    };

    add_cb(static_cast<uint8_t>(CBIndex::c_0), in0_t);    // input(==tmp_pow_sum)
    add_cb(static_cast<uint8_t>(CBIndex::c_1), in1_t);    // decimal
    add_cb(static_cast<uint8_t>(CBIndex::c_16), out0_t);  // output(==total_norm)
    add_cb(static_cast<uint8_t>(CBIndex::c_24), im0_t);   // Sum[tmp_pow_sum](==x)
    add_cb(static_cast<uint8_t>(CBIndex::c_25), im1_t);   // x^p
    add_cb(static_cast<uint8_t>(CBIndex::c_26), im2_t);   // log(x)
    add_cb(static_cast<uint8_t>(CBIndex::c_27), im3_t);   // exp(log(x) * decimal)

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    const auto* const reader_kernel_file =
        "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
        "reader_moreh_clip_grad_norm_step2.cpp";
    const auto* const writer_kernel_file =
        "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
        "writer_moreh_clip_grad_norm_step2.cpp";

    KernelDescriptor::CompileTimeArgs reader_ct_args;
    TensorAccessorArgs(*tmp_pow_sum.buffer()).append_to(reader_ct_args);

    KernelDescriptor reader_desc;
    reader_desc.kernel_source = reader_kernel_file;
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = single_core_range;
    reader_desc.compile_time_args = std::move(reader_ct_args);
    reader_desc.config = ReaderConfigDescriptor{};

    KernelDescriptor::CompileTimeArgs writer_ct_args;
    TensorAccessorArgs(*total_norm.buffer()).append_to(writer_ct_args);

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = writer_kernel_file;
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = single_core_range;
    writer_desc.compile_time_args = std::move(writer_ct_args);
    writer_desc.config = WriterConfigDescriptor{};

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    const auto* const compute_kernel_file =
        "ttnn/cpp/ttnn/operations/moreh/moreh_clip_grad_norm/moreh_clip_grad_norm_step2/device/kernels/"
        "moreh_clip_grad_norm_step2_kernel.cpp";

    KernelDescriptor compute_desc;
    compute_desc.kernel_source = compute_kernel_file;
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = single_core_range;
    compute_desc.config = ComputeConfigDescriptor{};

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    const auto input_addr = tmp_pow_sum.buffer()->address();
    const auto output_addr = total_norm.buffer()->address();

    // reader
    reader_desc.runtime_args.emplace_back(
        single_core,
        KernelDescriptor::CoreRuntimeArgs{
            input_addr, static_cast<uint32_t>(num_tiles), std::bit_cast<uint32_t>(decimal)});

    // writer
    writer_desc.runtime_args.emplace_back(single_core, KernelDescriptor::CoreRuntimeArgs{output_addr});

    // compute
    compute_desc.runtime_args.emplace_back(
        single_core,
        KernelDescriptor::CoreRuntimeArgs{static_cast<uint32_t>(num_tiles), p, static_cast<uint32_t>(p_is_negative)});

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));

    return desc;
}

}  // namespace ttnn::operations::moreh::moreh_clip_grad_norm_step2
