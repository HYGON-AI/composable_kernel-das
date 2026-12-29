// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/group_gemm/pipeline/lds_swizzle_addr.hpp"
#include <cstdint>

namespace ck_tile {

// Vectorized 16B (dwordx4) global store across kPasses rows, using raw buffer_store_dwordx4
// when full tile bounds and 32-bit span permit, and falling back to bounds-checked pointer stores.
template <typename ODataType, int kPasses, int kRowsPerPass, int kChunkRows, int kWaveN, bool kBoundsCheck, typename Vec8>
CK_TILE_DEVICE void vectorized_store_chunk_16b(const Vec8 (&values)[kPasses],
                                                      ODataType* d_ptr,
                                                      int ldd,
                                                      int rows,
                                                      int cols,
                                                      int row_base,
                                                      int col_base,
                                                      int lane_row,
                                                      int lane_col,
                                                      bool use_buffer)
{
    const uint64_t span =
        (uint64_t(kChunkRows - 1) * uint64_t(ldd) + uint64_t(kWaveN)) * sizeof(ODataType);
    if(use_buffer && rows - row_base >= kChunkRows && cols - col_base >= kWaveN &&
       span <= 0xffffffffULL)
    {
        auto* base            = d_ptr + long_index_t(row_base) * ldd + col_base;
        const auto resource   = make_wave_buffer_resource(base, static_cast<uint32_t>(span));
        const uint32_t offset = (lane_row * uint32_t(ldd) + lane_col) * sizeof(ODataType);
        const uint32_t step   = kRowsPerPass * uint32_t(ldd) * sizeof(ODataType);
#pragma unroll
        for(int pass = 0; pass < kPasses; ++pass)
        {
            const auto data = bit_cast<int32x4_t>(values[pass]);
            asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen"
                         :: "v"(data), "v"(offset), "s"(resource), "s"(pass * step)
                         : "memory");
        }
    }
    else
    {
        static_for<0, kPasses, 1>{}([&](auto pass) {
            const int row = row_base + pass.value * kRowsPerPass + lane_row;
            if(!kBoundsCheck || row < rows)
                *reinterpret_cast<Vec8*>(d_ptr + long_index_t(row) * ldd + col_base + lane_col) =
                    values[pass.value];
        });
    }
}

} // namespace ck_tile
