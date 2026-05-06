// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "experimental/dataflow_buffer.h"
#include "experimental/noc.h"
#include "experimental/tensor.h"
#include "api/debug/dprint.h"
#ifdef ARCH_QUASAR
#include "experimental/kernel_args.h"
#include "api/kernel_thread_globals.h"
#endif

void kernel_main() {
#ifdef ARCH_QUASAR
    // Quasar: dst_addr is a runtime vararg. Tensor layout (interleaved over DRAM) is
    // expressed inline via make_interleaved_dspec to avoid needing positional CTAs
    // (Metal 2.0 KernelSpec only supports named compile_time_arg_bindings).
    constexpr uint32_t num_entries_per_consumer = get_arg(args::num_entries_per_consumer);
    constexpr uint32_t blocked_consumer = get_arg(args::blocked_consumer);
    constexpr uint32_t implicit_sync = get_arg(args::implicit_sync);

    const uint32_t dst_addr_base = get_vararg(0);
    const uint32_t chunk_offset = get_vararg(1);
    constexpr uint32_t num_consumers = get_arg(args::num_consumers);
    const uint32_t consumer_idx = get_my_thread_id();

    experimental::DataflowBuffer dfb(dfb::in);
    experimental::Noc noc;
#else
    const uint32_t dst_addr_base = get_compile_time_arg_val(0);
    const uint32_t num_entries_per_consumer = get_compile_time_arg_val(1);
    const uint32_t blocked_consumer = get_compile_time_arg_val(2);
    constexpr uint32_t implicit_sync = get_compile_time_arg_val(3);
    constexpr auto dst_args = TensorAccessorArgs<4>();

    uint32_t consumer_mask = get_arg_val<uint32_t>(0);
    uint32_t logical_dfb_id = get_arg_val<uint32_t>(1);
    // Base page offset for this core's slice of the global buffer.
    // Single-core callers pass 0; multi-core callers pass core_idx * entries_per_core.
    const uint32_t chunk_offset = get_arg_val<uint32_t>(2);
    const uint32_t num_consumers = static_cast<uint32_t>(__builtin_popcount(consumer_mask));

    experimental::DataflowBuffer dfb(logical_dfb_id);
    experimental::Noc noc;

    uint32_t consumer_idx = 0;
#endif

    // DPRINT << "consumer_idx: " << consumer_idx << " num_entries_per_consumer: " << num_entries_per_consumer <<
    // ENDL(); DEVICE_PRINT("consumer_idx: {} num_entries_per_consumer: {}\n", consumer_idx, num_entries_per_consumer);

    uint32_t entry_size = dfb.get_entry_size();
#ifdef ARCH_QUASAR
    const auto tensor_accessor =
        TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), dst_addr_base, entry_size);
#else
    const auto tensor_accessor = TensorAccessor(dst_args, dst_addr_base);
#endif

    for (uint32_t tile_id = 0; tile_id < num_entries_per_consumer; tile_id++) {
        uint32_t page_id = 0;
        if constexpr (blocked_consumer) {
            page_id = chunk_offset + tile_id;
        } else {
            page_id = chunk_offset + tile_id * num_consumers + consumer_idx;
        }
        // DPRINT << "consumer tile id " << tile_id << " page id " << page_id << ENDL();
        // DEVICE_PRINT("consumer tile id {} page id {}\n", tile_id, page_id);
        if constexpr (implicit_sync) {
#ifdef ARCH_QUASAR
            noc.async_write<experimental::Noc::TxnIdMode::ENABLED>(dfb, tensor_accessor, {}, {.page_id = page_id});
#endif
        } else {
            dfb.wait_front(1);
            noc.async_write(dfb, tensor_accessor, entry_size, {}, {.page_id = page_id});
            noc.async_write_barrier();
            dfb.pop_front(1);
        }
    }
    dfb.finish();
    // DPRINT << "CBW" << ENDL();
    // DEVICE_PRINT("CBW\n");
    dfb.write_barrier(noc);
    // DPRINT << "CBWD" << ENDL();
    // DEVICE_PRINT("CBWD\n");
}
