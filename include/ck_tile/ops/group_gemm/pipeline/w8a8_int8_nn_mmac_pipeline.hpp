// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_policy.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_problem.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// NN-only block pipeline: coalesced global vectors -> A LDS / transposed B LDS
// -> packed MMAC operands. Four waves cover a 64x64 output tile.
template <class Problem>
struct Int8NNMmacPipeline
{
    using Tile = typename Problem::Tile;
    using OutDataType = typename Problem::OutDataType;
    static constexpr int BM = Tile::kM, BN = Tile::kN, BK = Tile::kK;
    static constexpr int WM = Tile::kWM, WN = Tile::kWN;
    static constexpr int Threads = Tile::Threads;
    static constexpr int RM = Tile::RM, RN = Tile::RN;
    static constexpr int LdsPadding = Int8NNNativeMmac::ABytesPerLane;
    static constexpr int Pitch = BK + LdsPadding;
    static constexpr int CopyBytes = sizeof(unsigned);
    static_assert(BK % Tile::kWarpK == 0 && Threads == 256);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    template <class ArgumentArray>
    CK_TILE_DEVICE void operator()(ArgumentArray args) const
    {
        __shared__ __align__(16) signed char as[BM * Pitch];
        __shared__ __align__(16) signed char bs[BN * Pitch];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % Tile::WaveSize, wave = tid / Tile::WaveSize;
        const int mb = static_cast<int>(blockIdx.y) * BM, nb = static_cast<int>(blockIdx.x) * BN;
        const int wm = wave / WN, wn = wave % WN, kl = (lane / Tile::kWarpM) * Int8NNNativeMmac::ABytesPerLane;
        V4 acc[RM][RN]{};
        for (int kb = 0; kb < d.k; kb += BK)
        {
            for (int l = tid * CopyBytes; l < BM * BK; l += Threads * CopyBytes)
            {
                const int row = l / BK, kk = l % BK;
                unsigned v = 0;
                if (mb + row < d.m && kb + kk + CopyBytes - 1 < d.k)
                    v = *reinterpret_cast<const unsigned*>(
                        d.a + static_cast<long long>(mb + row) * d.sa + kb + kk);
                *reinterpret_cast<unsigned*>(as + row * Pitch + kk) = v;
            }
            for (int l = tid * CopyBytes; l < BK * BN; l += Threads * CopyBytes)
            {
                const int kk = l / BN, col = l % BN;
                unsigned v = 0;
                if (kb + kk < d.k && nb + col + CopyBytes - 1 < d.n)
                    v = *reinterpret_cast<const unsigned*>(
                        d.b + static_cast<long long>(kb + kk) * d.sb + nb + col);
                bs[(col + 0) * Pitch + kk] = static_cast<signed char>(v);
                bs[(col + 1) * Pitch + kk] = static_cast<signed char>(v >> 8);
                bs[(col + 2) * Pitch + kk] = static_cast<signed char>(v >> 16);
                bs[(col + 3) * Pitch + kk] = static_cast<signed char>(v >> 24);
            }
            block_sync_lds();
#pragma unroll
            for (int ki = 0; ki < BK; ki += Tile::kWarpK)
            {
                V2 av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = *reinterpret_cast<const V2*>(
                        as + (wm * RM * Tile::kWarpM + r * Tile::kWarpM + lane % Tile::kWarpM) * Pitch + ki + kl);
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = *reinterpret_cast<const V2*>(
                        bs + (wn * RN * Tile::kWarpN + c * Tile::kWarpN + lane % Tile::kWarpM) * Pitch + ki + kl);
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            block_sync_lds();
        }
        {
            float sb[RN][Tile::AccElementsPerLane];
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < Tile::AccElementsPerLane; ++j)
                {
                    const int n = nb + wn * RN * Tile::kWarpN + c * Tile::kWarpN + lane / Tile::kWarpM + j * Tile::TransposedAccColumnStride;
                    sb[c][j] = n < d.n ? d.scale_b[n] : 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int m = mb + wm * RM * Tile::kWarpM + r * Tile::kWarpM + lane % Tile::kWarpM;
                if (m >= d.m)
                    continue;
                const float sa = d.scale_a[m];
                auto* out_row = static_cast<OutDataType*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
#pragma unroll
                    for (int j = 0; j < Tile::AccElementsPerLane; ++j)
                    {
                        const int n = nb + wn * RN * Tile::kWarpN + c * Tile::kWarpN + lane / Tile::kWarpM + j * Tile::TransposedAccColumnStride;
                        if (n < d.n)
                        {
                            out_row[n] = bit_cast<OutDataType>(scale_elem_to_u16<OutDataType>(acc[r][c][j], sa, sb[c][j]));
                        }
                    }
                }
            }
        }
    }
};

} // namespace ck_tile
