// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/fmha/kernel/fmha_bwd_fp32_common.hpp"

namespace ck_tile::fmha_fp32 {

// A block owns 16 rows of dQ or 16 rows of dK and dV. Recomputing the
// transposed scores trades two small GEMMs for independent output tiles,
// avoiding both atomic dQ updates and a global probability matrix.
template <int D, bool UseTF32>
struct ShortBackward
{
    static_assert(D == 64 || D == 128);
    using Mmac = ck_tile::WarpGemmAttributeMmacF32<UseTF32>;
    using Pair = typename Mmac::AVecType;
    using Acc  = typename Mmac::CVecType;

    CK_TILE_DEVICE static Pair load_pair(const float* x, int i, int stride, int bound)
    {
        return {i < bound ? x[i * stride] : 0.f, i + 1 < bound ? x[(i + 1) * stride] : 0.f};
    }

    CK_TILE_DEVICE void operator()(BackwardArgs a) const
    {
        const int h = blockIdx.y;
        const int hk = h / a.ratio;
        const int q_blocks = (a.sq + 15) / 16;
        const bool query = static_cast<int>(blockIdx.x) < q_blocks;
        const int wave = threadIdx.x / 64;
        const int mn = threadIdx.x % 16;
        const int group = (threadIdx.x % 64) / 16;
        const int row = 16 * (blockIdx.x - (query ? 0 : q_blocks)) + mn;
        const int col = 16 * wave + mn;
        const int rows = query ? a.sq : a.sk;
        const int cols = query ? a.sk : a.sq;
        const float* x = query ? a.q.data(h) : a.k.data(hk);
        const float* y = query ? a.k.data(hk) : a.q.data(h);
        const float* u = query ? a.dout.data(h) : a.v.data(hk);
        const float* v = query ? a.v.data(hk) : a.dout.data(h);
        const int sx = query ? a.q.row : a.k.row;
        const int sy = query ? a.k.row : a.q.row;
        const int su = query ? a.dout.row : a.v.row;
        const int sv = query ? a.v.row : a.dout.row;

        // Native 16x16x8 FP32 MMAC. Each lane supplies two consecutive K values
        // and owns C[lane % 16, lane / 16 + 4*j] for j in [0, 4).
        Acc score{}, dp{};
#pragma unroll
        for(int k = 0; k < D; k += 8)
        {
            const int i = k + 2 * group;
            const Pair q = row < rows ? load_pair(x + row * sx, i, 1, D) : Pair{};
            const Pair b = col < cols ? load_pair(y + col * sy, i, 1, D) : Pair{};
            const Pair o = row < rows ? load_pair(u + row * su, i, 1, D) : Pair{};
            const Pair c = col < cols ? load_pair(v + col * sv, i, 1, D) : Pair{};
            Mmac{}(score, q, b);
            Mmac{}(dp, o, c);
        }

        // Pad the LDS pitch to distribute rows across banks. Write zero for
        // out-of-range keys and fully masked rows before either output GEMM.
        __shared__ float ds[16][66];
        __shared__ float p[16][66];
#pragma unroll
        for(int j = 0; j < 4; ++j)
        {
            const int n = 16 * wave + group + 4 * j;
            const int iq = query ? row : n;
            const int ik = query ? n : row;
            const bool valid = !a.mask.IsOutOfBound(iq, ik);
            const float prob = valid ? expf(score[j] * a.scale - a.lse.data(h)[iq]) : 0.f;
            const float delta = valid ? a.delta.data(h)[iq] : 0.f;
            ds[mn][n] = ds_weight<UseTF32>(prob, dp[j] - delta, a.scale);
            if(!query)
                p[mn][n] = prob;
        }
        __syncthreads();

#pragma unroll
        for(int tile = 0; tile < D; tile += 64)
        {
            Acc grad{}, grad_v{};
            const int d = tile + wave * 16;
#pragma unroll
            for(int k = 0; k < 64; k += 8)
            {
                const int i = k + group * 2;
                Mmac{}(grad, Pair{ds[mn][i], ds[mn][i + 1]}, load_pair(y + d + mn, i, sy, cols));
                if(!query)
                    Mmac{}(grad_v, Pair{p[mn][i], p[mn][i + 1]}, load_pair(v + d + mn, i, sv, cols));
            }
            if(row < rows)
            {
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const int i = d + group + 4 * j;
                    if(query)
                        a.dq.data(h)[row * a.dq.row + i] = qk_gradient<UseTF32>(grad[j], a.scale);
                    else
                    {
                        a.dk.data(h)[row * a.dk.row + i] = qk_gradient<UseTF32>(grad[j], a.scale);
                        a.dv.data(h)[row * a.dv.row + i] = grad_v[j];
                    }
                }
            }
        }
    }

    template <typename Arch, typename Arguments>
    static auto make(const Arguments& a)
    {
        const int blocks = (a.seqlen_q + 15) / 16 + (a.seqlen_k + 15) / 16;
        return ck_tile::make_kernel<256, 1, Arch>(
            ShortBackward{}, dim3(blocks, a.nhead_q, a.batch), dim3(256), 0, BackwardArgs::make(a));
    }
};
} // namespace ck_tile::fmha_fp32
