// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/wasp_tile_scheduler.hpp"

namespace ck_tile {

// The caller launches one x workgroup per N tile, so width is positive.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr unsigned grouped_gemm_wasp_full_grid_column(unsigned x, unsigned y, unsigned width)
{
    return (width & (width - 1)) == 0 ? x ^ ((2 * y) & (width - 1)) : x;
}

constexpr bool grouped_gemm_wasp_tail_tuned(int groups, GroupedGemmWaspShape shape)
{
    return groups == 4 &&
           ((shape.m == 16384 && shape.n == 1536 && shape.k == 2048) ||
            (shape.m == 8192 && shape.n == 3072 && shape.k == 4096));
}

constexpr bool grouped_gemm_wasp_short_n_fast(int groups, GroupedGemmWaspShape shape)
{
    return groups == 4 && shape.m == 2048 && shape.n == 2048 && shape.k == 768;
}

constexpr bool grouped_gemm_wasp_full_n_fast(int groups, GroupedGemmWaspShape shape)
{
    return grouped_gemm_wasp_short_n_fast(groups, shape) ||
           ((groups == 4 || groups == 8) && shape.m == 16384 && shape.n == 1536 && shape.k == 2048);
}

// Q0 share of the four next-stage B loads, measured with the exact-grid
// traversal below. Both consumer groups issue the remaining loads in Q2.
constexpr int grouped_gemm_wasp_early_b_loads(int groups, GroupedGemmWaspShape shape)
{
    if(groups == 8 && shape.m == 4096 && shape.n == 4096)
    {
        if(shape.k == 6656 || shape.k == 7680)
            return 2;
        if(shape.k == 8192)
            return 1;
    }
    if(shape.k == 7168)
    {
        if(shape.n == 4096 &&
           ((shape.m == 2048 && groups == 8) ||
            (shape.m == 8192 && (groups == 12 || groups == 16 || groups == 24 || groups == 32)) ||
            (shape.m == 16384 && (groups == 8 || groups == 12))))
            return 1;
        if(shape.n == 6144 &&
           ((shape.m == 4096 && (groups == 12 || groups == 24)) ||
            (shape.m == 8192 && groups == 12)))
            return 1;
    }
    if(groups == 64 && shape.m == 2048 && shape.n == 4096 && shape.k == 8192)
        return 1;
    return 0;
}

// gfx936 BF16 NT prefill uses 256x256 output tiles. The shorter axis varies
// fastest (N on ties). Snake traversals alternate the slow-axis direction
// between adjacent packets in the same strip.
constexpr GroupedGemmWaspTraversal
make_grouped_gemm_wasp_traversal(int groups, GroupedGemmWaspShape shape)
{
    const auto [m, n, k] = shape;
    if(groups <= 0 || m < 2048 || n <= 0 || k <= 0)
        return {};

    const int mt = 1 + (m - 1) / 256;
    const int nt = 1 + (n - 1) / 256;
    if(nt <= 12)
        return mt < nt ? GroupedGemmWaspTraversal{mt, 1, true, false}
                       : GroupedGemmWaspTraversal{1, nt, false, false};

    // For long K and 13–16 N tiles, the measured N-fast packet depends on
    // the aspect ratio and, at intermediate heights, the B prefetch schedule.
    if(nt <= 16 && k >= 6144)
    {
        if(mt >= 4 * nt)
            return {16, 10, false, true};
        if(mt >= 2 * nt && grouped_gemm_wasp_early_b_loads(groups, shape) == 0)
            return {mt < 32 ? mt : 32, 8, false, true};
    }
    return {8, 8, mt < nt, true};
}

} // namespace ck_tile
