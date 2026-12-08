// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"
#include <cstdint>

namespace ck_tile {

// Shared LDS bank-conflict-free swizzle offset for 16-row microtiles with 8-byte vectors.
CK_TILE_HOST_DEVICE constexpr int lds_bank_swizzle_16x_offset(int row,
                                                              int col,
                                                              int lds_row_bytes,
                                                              int lds_vector_bytes,
                                                              int elem_bytes)
{
    const int vector       = col / 4;
    const int permuted_row = (row & 15) ^ ((vector & 6) << 1);
    return (row / 16) * (16 * lds_row_bytes) + vector * (16 * lds_vector_bytes) +
           permuted_row * lds_vector_bytes + (col & 3) * elem_bytes;
}

// Compute safe 32-bit byte span for raw buffer instructions; returns 0 if out of 32-bit range.
CK_TILE_HOST_DEVICE constexpr uint32_t compute_raw_buffer_span_bytes(int rows,
                                                                     int stride_elems,
                                                                     int width_elems,
                                                                     int elem_bytes)
{
    if(rows <= 0 || stride_elems <= 0 || width_elems <= 0)
        return 0;
    const uint64_t span =
        (static_cast<uint64_t>(rows - 1) * static_cast<uint64_t>(stride_elems) +
         static_cast<uint64_t>(width_elems)) *
        static_cast<uint64_t>(elem_bytes);
    return span <= 0xffffffffULL ? static_cast<uint32_t>(span) : 0U;
}

} // namespace ck_tile
