// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reduce_op_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/reduction/generic/device/common.hpp"

namespace ttnn::prim {

ReduceDeviceOperation::program_factory_t ReduceDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::tt_metal;
    if (operation_attributes.row_major_w_dense_path) {
        return ReduceMultiCoreWRmProgramFactory{};
    }
    auto parallelization_strategy = get_parallelization_strategy(tensor_args, operation_attributes.dim);

    switch (parallelization_strategy) {
        case ReduceOpParallelizationStrategy::MULTI_CORE_H:
            return ReduceDeviceOperation::ReduceMultiCoreHProgramFactory{};
        case ReduceOpParallelizationStrategy::MULTI_CORE_W:
            return ReduceDeviceOperation::ReduceMultiCoreWProgramFactory{};
        case ReduceOpParallelizationStrategy::MULTI_CORE_HW:
        case ReduceOpParallelizationStrategy::SINGLE_CORE_HW:
            return ReduceDeviceOperation::ReduceSingleCoreHwProgramFactory{};
        default: TT_THROW("Unsupported parallelization strategy");
    }
}

void ReduceDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    TT_FATAL(
        tensor_args.storage_type() == StorageType::DEVICE,
        "Operands to reduce need to be on device! Got storage type: {}",
        tensor_args.storage_type());
    TT_FATAL(tensor_args.buffer() != nullptr, "Operands to reduce need to be allocated in buffers on device!");
    // Dense RM path is only selected on the host for ttnn.mean-style dispatch (AVG over W on 4D BF16/FLOAT32,
    // interleaved I/O). It is lowered to PoolType::SUM + scaler before launch; see reduce_op.cpp.
    if (operation_attributes.row_major_w_dense_path) {
        TT_FATAL(
            operation_attributes.dim == tt::tt_metal::ReduceOpDim::W,
            "row_major_w_dense_path only supports W-dim reduce, got dim {}",
            operation_attributes.dim);
        TT_FATAL(tensor_args.layout() == Layout::ROW_MAJOR, "row_major_w_dense_path requires ROW_MAJOR input");
        TT_FATAL(
            tensor_args.logical_shape().rank() == 4,
            "row_major_w_dense_path requires 4D input, got rank {}",
            tensor_args.logical_shape().rank());
        TT_FATAL(!operation_attributes.negate, "row_major_w_dense_path does not support negate (min-reduce) yet");
        TT_FATAL(
            tensor_args.dtype() == DataType::BFLOAT16 || tensor_args.dtype() == DataType::FLOAT32,
            "row_major_w_dense_path only supports BFLOAT16 and FLOAT32, got {}",
            tensor_args.dtype());
        TT_FATAL(
            operation_attributes.math_op == tt::tt_metal::ReduceOpMath::SUM,
            "row_major_w_dense_path expects SUM math_op (mean is lowered from AVG before device launch)");
        TT_FATAL(
            !tensor_args.memory_config().is_sharded() && !operation_attributes.output_mem_config.is_sharded(),
            "row_major_w_dense_path requires interleaved input and output memory configs");
    } else {
        TT_FATAL((tensor_args.layout() == Layout::TILE), "Inputs to reduce must be tilized");
        TT_FATAL(
            tensor_args.dtype() == DataType::BFLOAT16 || tensor_args.dtype() == DataType::FLOAT32 ||
                tensor_args.dtype() == DataType::BFLOAT8_B || tensor_args.dtype() == DataType::UINT32,
            "Only FLOAT32, BFLOAT16, BFLOAT8_B, and UINT32 are supported for generic reduction - got {}",
            tensor_args.dtype());
    }
    validate_reduce_sharded_buffer_types(tensor_args.memory_config(), operation_attributes.output_mem_config, "reduce");
}

ReduceDeviceOperation::spec_return_value_t ReduceDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto output_shape = tensor_args.logical_shape();
    switch (operation_attributes.dim) {
        case tt::tt_metal::ReduceOpDim::H: output_shape[2] = 1; break;
        case tt::tt_metal::ReduceOpDim::W: output_shape[3] = 1; break;
        case tt::tt_metal::ReduceOpDim::HW:
            output_shape[2] = 1;
            output_shape[3] = 1;
            break;
    }

    if (operation_attributes.row_major_w_dense_path) {
        return build_reduce_output_row_major_tensor_spec(
            output_shape, operation_attributes.output_dtype, operation_attributes.output_mem_config);
    }
    return build_reduce_output_tensor_spec(
        output_shape,
        operation_attributes.output_dtype,
        operation_attributes.output_mem_config,
        tensor_args.memory_config(),
        operation_attributes.dim);
}

ReduceDeviceOperation::tensor_return_value_t ReduceDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.device());
}

ttsl::hash::hash_t ReduceDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto program_factory = select_program_factory(operation_attributes, tensor_args);

    return tt::tt_metal::operation::hash_operation<ReduceDeviceOperation>(
        operation_attributes.math_op,
        operation_attributes.dim,
        operation_attributes.scaler,
        operation_attributes.output_mem_config,
        operation_attributes.output_dtype,
        operation_attributes.compute_kernel_config,
        operation_attributes.sub_core_grids,
        operation_attributes.negate,
        operation_attributes.post_mul_scaler,
        operation_attributes.row_major_w_dense_path,
        program_factory.index(),
        tensor_args.dtype(),
        tensor_args.memory_config(),
        tensor_args.padded_shape(),
        tensor_args.tensor_spec().tile());
}

ttnn::Tensor reduce(
    const Tensor& input_tensor,
    tt::tt_metal::ReduceOpMath reduce_math,
    tt::tt_metal::ReduceOpDim reduce_dim,
    float scaler,
    const MemoryConfig& output_mem_config,
    const std::optional<DataType>& output_dtype,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool negate,
    float post_mul_scaler,
    bool row_major_w_dense_path) {
    return ttnn::device_operation::launch<ReduceDeviceOperation>(
        ReduceParams{
            reduce_math,
            reduce_dim,
            scaler,
            output_mem_config,
            output_dtype.value_or(input_tensor.dtype()),
            compute_kernel_config,
            sub_core_grids,
            negate,
            post_mul_scaler,
            row_major_w_dense_path},
        input_tensor);
}

}  // namespace ttnn::prim
