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
    // Quasar: src_addr is a runtime vararg. Tensor layout (interleaved over DRAM) is
    // expressed inline via make_interleaved_dspec to avoid needing positional CTAs
    // (Metal 2.0 KernelSpec only supports named compile_time_arg_bindings).
    constexpr uint32_t num_entries_per_producer = get_arg(args::num_entries_per_producer);
    constexpr uint32_t implicit_sync = get_arg(args::implicit_sync);
    constexpr uint32_t consume_all = get_arg(args::consume_all);

    const uint32_t src_addr_base = get_vararg(0);
    const uint32_t chunk_offset = get_vararg(1);
    constexpr uint32_t num_producers = get_arg(args::num_producers);
    const uint32_t producer_idx = get_my_thread_id();

    experimental::DataflowBuffer dfb(dfb::out);
    experimental::Noc noc;
#else
    const uint32_t src_addr_base = get_compile_time_arg_val(0);
    const uint32_t num_entries_per_producer = get_compile_time_arg_val(1);
    constexpr uint32_t implicit_sync = get_compile_time_arg_val(2);
    // ALL consumer does contiguous reads (TC0 fully exhausted before TC1, etc.), so the DFB
    // uses a contiguous layout per producer. Producer i must write pages [i*N .. i*N+(N-1)]
    // so that each consumer TC sees a contiguous, in-order slice.
    // STRIDED consumer reads in round-robin (TC0, TC1, ..., TC0, ...), so the DFB uses an
    // interleaved layout and producer i writes pages [i, i+P, i+2P, ...].
    constexpr uint32_t consume_all = get_compile_time_arg_val(3);
    constexpr auto src_args = TensorAccessorArgs<4>();

    uint32_t producer_mask = get_arg_val<uint32_t>(0);
    // Base page offset for this core's slice of the global buffer.
    // Single-core callers pass 0; multi-core callers pass core_idx * entries_per_core.
    const uint32_t chunk_offset = get_arg_val<uint32_t>(1);
    const uint32_t num_producers = static_cast<uint32_t>(__builtin_popcount(producer_mask));

    experimental::DataflowBuffer dfb(0);
    experimental::Noc noc;

    uint32_t producer_idx = 0;
#endif

    uint32_t entry_size = dfb.get_entry_size();
#ifdef ARCH_QUASAR
    const auto tensor_accessor =
        TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), src_addr_base, entry_size);
#else
    const auto tensor_accessor = TensorAccessor(src_args, src_addr_base);
#endif

    for (uint32_t tile_id = 0; tile_id < num_entries_per_producer; tile_id++) {
        const uint32_t page_id = consume_all ? chunk_offset + producer_idx * num_entries_per_producer + tile_id
                                                  : chunk_offset + tile_id * num_producers + producer_idx;
        // DPRINT << "producer tile id " << tile_id << " page id " << page_id << ENDL();
        // DEVICE_PRINT("producer tile id {} page id {}\n", tile_id, page_id);
        if constexpr (implicit_sync) {
#ifdef ARCH_QUASAR
            noc.async_read<experimental::Noc::TxnIdMode::ENABLED>(tensor_accessor, dfb, {.page_id = page_id}, {});
#endif
        } else {
            dfb.reserve_back(1);
            noc.async_read(tensor_accessor, dfb, entry_size, {.page_id = page_id}, {});
            noc.async_read_barrier();
            dfb.push_back(1);
        }
    }
    // DPRINT << "PFW" << ENDL();
    // DEVICE_PRINT("PFW\n");
    dfb.finish();
    // DPRINT << "PFD" << ENDL();
    // DEVICE_PRINT("PFD\n");
}
