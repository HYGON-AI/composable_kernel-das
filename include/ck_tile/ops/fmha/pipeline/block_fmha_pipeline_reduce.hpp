// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2024, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

// Modified by Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

// The FP32 MMAC uses the basic C layout even on gfx938. The 16-bit
// LitLts MMAC instead maps a row to a contiguous group of 16 lanes.
template <typename Q = void>
inline constexpr bool fmha_use_lit_lts =
#if defined(__gfx938__) || defined(__gfx946__)
    !std::is_same_v<Q, float>;
#else
    false;
#endif

template <typename Q = void, typename Tile, typename ReduceOp>
CK_TILE_HOST_DEVICE void fmha_reduce_sync_16lane(Tile& tile, ReduceOp reduce_op)
{
    auto& buf = tile.get_thread_buffer();
    static_for<0, Tile::get_thread_buffer_size(), 1>{}([&](auto i) {
        auto v = buf[i];
        if constexpr(fmha_use_lit_lts<Q>)
        {
            for(int delta = 8; delta > 0; delta >>= 1)
                v = reduce_op(v, __shfl_xor(v, delta, 16));
        }
        else
        {
            v = reduce_op(v, __shfl_xor(v, 16, 64));
            v = reduce_op(v, __shfl_xor(v, 32, 64));
        }
        buf(i) = v;
    });
}

} // namespace ck_tile
