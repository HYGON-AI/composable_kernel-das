// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_uniform.hpp"

namespace ck_tile {

template <int kNTilesPerWave, int kAReadRegs = 2, int kBReadRegs = kNTilesPerWave / 2>
struct V7NnScheduleAddr
{
    v7u::buffer_rsrc_t a_rsrc, b_rsrc;
    uint32_t a_vaddr, b_vaddr;
    uint64_t b_pair;
    uint64_t a_pair;
    uint32_t a_rd;
    uint32_t a_rb[kAReadRegs];
    uint32_t b_rb[kBReadRegs];
    uint32_t m0_a_base, m0_b_base;
    int b_stride_bytes;
    int a_stride_bytes;
    int n_stages;
    int wid;
};

template <int kMmacPerStage, int kNTilesPerWave, typename AccTile, typename AOpBank, typename BOpBank>
CK_TILE_DEVICE void
v7_nn_mmac_tile(AccTile& acc, const AOpBank& a_bank, const BOpBank& b_bank, int bank)
{
    acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
    v7u::set_prio<3>();
#pragma unroll
    for(index_t i = 1; i < kMmacPerStage; ++i)
    {
        const index_t m = i / kNTilesPerWave;
        const index_t n = i % kNTilesPerWave;
        acc.v[i]        = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
    }
    v7u::set_prio<1>();
}

template <int kMTilesPerWave, int kNTilesPerWave, typename AccTile, typename AOpBank, typename BOpBank>
CK_TILE_DEVICE void
v7_nn_mmac_half(AccTile& acc, const AOpBank& a_bank, const BOpBank& b_bank, int bank, int half)
{
    v7u::set_prio<3>();
#pragma unroll
    for(index_t m = 0; m < kMTilesPerWave; ++m)
    {
#pragma unroll
        for(index_t n = 0; n < kNTilesPerWave; ++n)
        {
            const index_t tile = m * kNTilesPerWave + n;
            acc.v[tile]        = v7u::mmac_bf16(a_bank[bank][half * kMTilesPerWave + m],
                                         b_bank[bank][half * kNTilesPerWave + n],
                                         acc.v[tile]);
        }
    }
    v7u::set_prio<1>();
}

} // namespace ck_tile
