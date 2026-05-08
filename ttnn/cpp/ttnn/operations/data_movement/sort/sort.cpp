// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sort.hpp"
#include "device/sort_device_operation.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/reduction/reduction_common/reduction_common.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"

namespace ttnn::operations::data_movement {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

uint32_t next_power_of_two(uint32_t n) {
    if (n <= 1) {
        return 1;
    }

    // If n is already a power of two, return it
    if ((n & (n - 1)) == 0) {
        return n;
    }

    // Otherwise, compute the next power of two
    uint32_t power = 1;
    while (power < n) {
        power <<= 1;
    }
    return power;
}

Tensor pre_sort_transform_tensor(
    const Tensor& input_tensor,
    const int8_t dim,
    const bool is_dim_last_idx,
    const bool is_rank_le_4d,
    const bool descending) {
    if (input_tensor.logical_shape() == ttnn::Shape{1}) {
        // Early exit for scalar tensors, return the same tensor
        // Scalar tensors do not require sorting.
        return input_tensor;
    }
    // If dim is not last dimension transpose it
    const Tensor transposed_tensor = reduction_common::perform_transpose(input_tensor, is_dim_last_idx, dim, -1);

    // If input is not rank 4 transform it to 4D
    const Tensor transformed_tensor = reduction_common::transform_to_4d_tensor(transposed_tensor, is_rank_le_4d);

    // Fill implicit tile padding with the appropriate value
    Tensor padded_tensor = ttnn::fill_implicit_tile_padding(
        transformed_tensor,
        descending ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity());

    // Check for need of manual padding - Bitonic sort works on dataset that are the size of power of two - add manual
    // padding if needed
    const auto current_padded_shape = padded_tensor.padded_shape();
    const auto last_dim = current_padded_shape[-1];
    auto padded_last_dim = next_power_of_two(last_dim);
    if ((padded_last_dim == last_dim) && (last_dim > tt::constants::TILE_WIDTH)) {
        // If the last dimension is already a power of two and is multiple of 64, no padding is needed
        return padded_tensor;
    }
    if (padded_last_dim == tt::constants::TILE_WIDTH) {
        // Bitonic sort works on tiles that are the size of power of two - need at least 2 tiles
        padded_last_dim = tt::constants::TILE_WIDTH * 2;
    }

    // Apply manual padding to the last dimension
    const auto& padded_logical_shape = padded_tensor.logical_shape();
    const Tensor padded_output_tensor = ttnn::pad(
        padded_tensor,
        tt::tt_metal::Array4D(
            {padded_logical_shape[0], padded_logical_shape[1], padded_logical_shape[2], padded_last_dim}),
        tt::tt_metal::Array4D({0, 0, 0, 0}),
        descending ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity(),
        /*use_multicore=*/true);

    return padded_output_tensor;
}

std::vector<Tensor> post_sort_transform_tensor(
    const Tensor& input_tensor,
    std::vector<Tensor>& result,
    const int8_t dim,
    const bool is_dim_last_idx,
    const Shape& original_lshape,
    const MemoryConfig& input_memory_config) {
    // Reverse the pre-sort transformations
    const auto& input_shape = input_tensor.logical_shape();
    const auto orig_rank = input_shape.rank();

    // Check if manual padding was applied for the last dimension
    const auto output_logical_shape = result[0].logical_shape();

    // If manual padding was applied to last dimension, slice the output tensors to original size
    if (output_logical_shape[-1] != original_lshape[dim < 0 ? orig_rank + dim : dim]) {
        const ttnn::SmallVector<uint32_t> step = {1, 1, 1, 1};
        const ttnn::SmallVector<uint32_t> start_index = {0, 0, 0, 0};
        const ttnn::SmallVector<uint32_t> end_index = {
            output_logical_shape[-4],
            output_logical_shape[-3],
            output_logical_shape[-2],
            original_lshape[dim < 0 ? orig_rank + dim : dim]};
        result[0] = ttnn::slice(result[0], start_index, end_index, step, input_memory_config);
        result[1] = ttnn::slice(result[1], start_index, end_index, step, input_memory_config);
    }
    // Reshape back to original rank if needed
    if (orig_rank < 4 && orig_rank > 1) {
        result[0] = ttnn::squeeze_from_4D(result[0], orig_rank);
        result[1] = ttnn::squeeze_from_4D(result[1], orig_rank);
    } else if (orig_rank == 1) {
        const ttnn::SmallVector<uint32_t> result_shape(input_shape.cbegin(), input_shape.cend());
        result[0] = ttnn::reshape(result[0], ttnn::Shape{result_shape});
        result[1] = ttnn::reshape(result[1], ttnn::Shape{result_shape});
    } else if (orig_rank > 4) {
        // The 4D `result` tensor came from squeeze_from_ND_to_4D applied to the
        // *transposed* high-rank tensor (the sort dim was moved to the last
        // position by `perform_transpose`).  To invert correctly we must reshape
        // back to the transposed N-D shape — NOT the original — so that the
        // subsequent `transpose` swaps it back to the user's layout.
        //
        // Targeting the transposed shape keeps the last dim unchanged, which
        // triggers ttnn::reshape's `this_is_view` fast path (pure metadata via
        // ttnn::experimental::view) and entirely bypasses the device reshape
        // kernel.  This is essential for UINT16 indices, which the device
        // reshape kernel rejects, and avoids the cost of a dtype round-trip.
        ttnn::SmallVector<uint32_t> reshape_target(input_shape.cbegin(), input_shape.cend());
        if (!is_dim_last_idx) {
            const int normalized = dim < 0 ? orig_rank + dim : dim;
            std::swap(reshape_target[normalized], reshape_target[orig_rank - 1]);
        }
        result[0] = ttnn::reshape(result[0], ttnn::Shape{reshape_target});
        result[1] = ttnn::reshape(result[1], ttnn::Shape{reshape_target});
    }

    // Transpose back to original dimension order if needed
    if (!is_dim_last_idx) {
        result[0] = ttnn::transpose(result[0], dim, -1, input_tensor.memory_config());
        result[1] = ttnn::transpose(result[1], dim, -1, input_tensor.memory_config());
    }

    TT_FATAL(
        result[0].logical_shape() == original_lshape,
        "Output tensor transformation did not create correct output shape! Got: {}, expected: {}",
        result[0].logical_shape(),
        original_lshape);

    return result;
}

bool validate_optional_output_tensors_for_early_exit(
    const std::optional<std::tuple<Tensor, Tensor>>& optional_output_tensors, const Shape& original_lshape) {
    if (!optional_output_tensors.has_value()) {
        return false;
    }

    auto output_tensor_0 = std::get<0>(optional_output_tensors.value());
    auto output_tensor_1 = std::get<1>(optional_output_tensors.value());

    return output_tensor_0.logical_shape() == original_lshape && output_tensor_1.logical_shape() == original_lshape;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

}  // namespace ttnn::operations::data_movement

namespace ttnn {

std::vector<Tensor> sort(
    const Tensor& input_tensor,
    const int8_t dim,
    const bool descending,
    const bool stable,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<std::tuple<Tensor&, Tensor&>> optional_output_tensors) {
    const ttnn::Shape& original_lshape = input_tensor.logical_shape();
    const auto rank = input_tensor.logical_shape().rank();

    // Check for early exit for scalar or empty tensors tensors
    if ((original_lshape == ttnn::Shape{}) || (original_lshape == ttnn::Shape{1})) {
        auto indices = ttnn::zeros_like(input_tensor, DataType::UINT16);
        if (operations::data_movement::CMAKE_UNIQUE_NAMESPACE::validate_optional_output_tensors_for_early_exit(
                optional_output_tensors, original_lshape)) {
            std::get<0>(*optional_output_tensors) = input_tensor;
            std::get<1>(*optional_output_tensors) = indices;
            return {std::get<0>(optional_output_tensors.value()), std::get<1>(optional_output_tensors.value())};
        }
        return {input_tensor, indices};
    }

    const int8_t normalized_dim = dim < 0 ? rank + dim : dim;
    if (original_lshape[normalized_dim] == 1) {
        auto indices = ttnn::zeros_like(input_tensor, DataType::UINT16);
        if (operations::data_movement::CMAKE_UNIQUE_NAMESPACE::validate_optional_output_tensors_for_early_exit(
                optional_output_tensors, original_lshape)) {
            std::get<0>(*optional_output_tensors) = input_tensor;
            std::get<1>(*optional_output_tensors) = indices;
            return {std::get<0>(optional_output_tensors.value()), std::get<1>(optional_output_tensors.value())};
        }
        return {input_tensor, indices};
    }

    const bool is_dim_last_idx = (dim == -1 || dim == rank - 1);
    const bool is_rank_le_4d = rank <= 4;

    // Universal input support: the device op requires TILE layout and interleaved
    // (non-sharded) memory.  Convert at the composite layer and restore after.
    //
    // The user-visible output layout/memcfg is determined by, in priority order:
    //   1. preallocated output tensors (`out=`) — they dictate where results land.
    //   2. explicit `memory_config` arg (when no preallocated outputs) for memcfg;
    //      layout follows the input tensor.
    //   3. input tensor's layout/memcfg (default).
    Layout user_output_layout = input_tensor.layout();
    MemoryConfig user_values_mem_cfg = input_tensor.memory_config();
    MemoryConfig user_indices_mem_cfg = input_tensor.memory_config();
    if (optional_output_tensors.has_value()) {
        const Tensor& user_values = std::get<0>(*optional_output_tensors);
        const Tensor& user_indices = std::get<1>(*optional_output_tensors);
        user_output_layout = user_values.layout();
        user_values_mem_cfg = user_values.memory_config();
        user_indices_mem_cfg = user_indices.memory_config();
    } else if (memory_config.has_value()) {
        user_values_mem_cfg = memory_config.value();
        user_indices_mem_cfg = memory_config.value();
    }

    // Helper: convert any tensor (interleaved/sharded × TILE/ROW_MAJOR) into
    // TILE + interleaved DRAM, the canonical format the device op accepts.
    // Going (sharded → interleaved) FIRST, then (ROW_MAJOR → TILE) is the most
    // robust order: layout-conversion of a sharded tensor is not universally
    // supported, but de-sharding always is.
    auto to_tile_interleaved = [](const Tensor& t) -> Tensor {
        Tensor result = t;
        if (result.memory_config().is_sharded()) {
            result = ttnn::to_memory_config(result, ttnn::DRAM_MEMORY_CONFIG);
        }
        if (result.layout() != Layout::TILE) {
            result = ttnn::to_layout(result, Layout::TILE);
        }
        return result;
    };

    Tensor working_tensor = to_tile_interleaved(input_tensor);

    // The sort device op writes to interleaved memory; if either the values or
    // indices output is sharded, run sort in DRAM and reshard at the end.
    const bool needs_post_reshard = user_values_mem_cfg.is_sharded() || user_indices_mem_cfg.is_sharded();
    const MemoryConfig sort_mem_cfg = needs_post_reshard ? ttnn::DRAM_MEMORY_CONFIG : user_values_mem_cfg;

    Tensor padded_input_tensor = operations::data_movement::CMAKE_UNIQUE_NAMESPACE::pre_sort_transform_tensor(
        working_tensor, dim, is_dim_last_idx, is_rank_le_4d, descending);

    // Convert any preallocated outputs to TILE/interleaved as well, so the
    // device op writes into a buffer it can address.  We restore the user-
    // visible layout/memcfg after the sort completes.
    std::vector<std::optional<Tensor>> output_tensors;
    if (optional_output_tensors.has_value()) {
        Tensor user_values = std::get<0>(*optional_output_tensors);
        Tensor user_indices = std::get<1>(*optional_output_tensors);
        Tensor working_values = to_tile_interleaved(user_values);
        Tensor working_indices = to_tile_interleaved(user_indices);
        output_tensors = std::vector<std::optional<Tensor>>{
            operations::data_movement::CMAKE_UNIQUE_NAMESPACE::pre_sort_transform_tensor(
                working_values, dim, is_dim_last_idx, is_rank_le_4d, descending),
            operations::data_movement::CMAKE_UNIQUE_NAMESPACE::pre_sort_transform_tensor(
                working_indices, dim, is_dim_last_idx, is_rank_le_4d, descending),
        };
    } else {
        output_tensors = std::vector<std::optional<Tensor>>{
            std::nullopt,  // Placeholder for values tensor
            std::nullopt   // Placeholder for indices tensor
        };
    }

    auto sorted_tensors = ttnn::prim::sort(padded_input_tensor, dim, descending, stable, sort_mem_cfg, output_tensors);

    auto post_transform_output_tensors = operations::data_movement::CMAKE_UNIQUE_NAMESPACE::post_sort_transform_tensor(
        working_tensor, sorted_tensors, dim, is_dim_last_idx, original_lshape, sort_mem_cfg);

    // Restore the user-visible layout and memory config.  Order matters:
    //   1. layout first (TILE → ROW_MAJOR is straightforward in interleaved memory),
    //   2. memory config next (interleaved → sharded is the well-tested path).
    // The opposite order can fail when the target is ROW_MAJOR sharded because
    // sharded TILE → ROW_MAJOR is not always supported.
    Tensor& values_t = post_transform_output_tensors[0];
    Tensor& indices_t = post_transform_output_tensors[1];

    if (values_t.layout() != user_output_layout) {
        values_t = ttnn::to_layout(values_t, user_output_layout);
    }
    if (indices_t.layout() != user_output_layout) {
        indices_t = ttnn::to_layout(indices_t, user_output_layout);
    }
    if (values_t.memory_config() != user_values_mem_cfg) {
        values_t = ttnn::to_memory_config(values_t, user_values_mem_cfg);
    }
    if (indices_t.memory_config() != user_indices_mem_cfg) {
        indices_t = ttnn::to_memory_config(indices_t, user_indices_mem_cfg);
    }

    // For preallocated outputs, replace the user's tensor handle if the buffer
    // changed (which it almost always does once layout/memcfg/dtype shifted).
    if (optional_output_tensors.has_value()) {
        if (std::get<0>(optional_output_tensors.value()).buffer() != post_transform_output_tensors.at(0).buffer()) {
            std::get<0>(optional_output_tensors.value()) = post_transform_output_tensors.at(0);
        }
        if (std::get<1>(optional_output_tensors.value()).buffer() != post_transform_output_tensors.at(1).buffer()) {
            std::get<1>(optional_output_tensors.value()) = post_transform_output_tensors.at(1);
        }
    }

    return post_transform_output_tensors;
}

}  // namespace ttnn
