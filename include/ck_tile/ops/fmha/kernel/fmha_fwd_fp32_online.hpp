// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <iostream>
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile::fmha_fp32 {

// One wave owns all D output columns of its 16-row fragments. Keep Q, the
// running softmax statistics and the output in registers across K/V tiles.
template <int D, bool Masked, int N, bool UseTF32, int Rows = 16, int Waves = 1,
          bool Prefetch = false>
struct OnlineForward
{
    static_assert(D == 64 || D == 128);
    static_assert(N == 16 || N == 32 || N == 64);
    static_assert(Rows == 16 || Rows == 32 ||
                  (UseTF32 && !Masked && D == 64 && Rows == 64));
    // All waves must visit the same K/V tiles and reach both barriers.
    static_assert(Waves == 1 || (Waves == 4 && UseTF32 && !Masked && D == 64 &&
                                 Rows == 16 && N == 16));
    static_assert(!Prefetch || (N == 16 && Waves == 1));
    static constexpr int Fragments        = Rows / 16;
    static constexpr bool RegisterWeights = UseTF32 || Rows > 16 || Prefetch;
    using Mmac = ck_tile::WarpGemmAttributeMmacF32<UseTF32>;
    using Pair = typename Mmac::AVecType;
    using Acc  = typename Mmac::CVecType;
    using Vec  = ck_tile::ext_vector_t<float, 4>;
    using Mask = ck_tile::SimplifiedGenericAttentionMask<Masked>;

    template <typename T>
    struct Matrix
    {
        T* ptr;
        int row, head, batch;

        CK_TILE_DEVICE T* data(int h) const
        {
            return ptr + static_cast<size_t>(blockIdx.z) * batch + static_cast<size_t>(h) * head;
        }
    };

    struct Args
    {
        Matrix<const float> q, k, v;
        Matrix<float> o, lse;
        int ratio;
        float scale;
        Mask mask;
    };

    CK_TILE_DEVICE static Vec load4(const float* x)
    {
        Vec v;
        __builtin_memcpy(&v, x, sizeof(v));
        return v;
    }

    // For four query fragments, give each lane consecutive float4s of Q and K.
    CK_TILE_DEVICE static int qk_offset(int j, int group)
    {
        return Rows == 64 ? group * 16 + 4 * j : j * 16 + 4 * group;
    }

    CK_TILE_DEVICE void operator()(Args a) const
    {
        const int lane   = threadIdx.x % 16;
        // Keep the mask range uniform across the block for single-wave kernels.
        const int group  = Waves == 1 ? threadIdx.x / 16 : threadIdx.x / 16 % 4;
        const int base   = Waves == 1 ? blockIdx.x * Rows
                                      : (blockIdx.x * Waves + threadIdx.x / 64) * Rows;
        const size_t row = base + lane;
        const int h      = blockIdx.y;
        const int hk     = h / a.ratio;
        const auto* q    = a.q.data(h);
        const auto* k    = a.k.data(hk);
        const auto* v    = a.v.data(hk);
        auto* o          = a.o.data(h);

        // Only the single-fragment FP32 kernel transposes weights via LDS.
        [[maybe_unused]] __shared__ float p[16][N + 2];
        Vec qs[Fragments][D / 16];
        Acc out[Fragments][D / 16]{};
        float norm[Fragments]{};
        float mx[Fragments];
#pragma unroll
        for(int r = 0; r < Fragments; ++r)
        {
            mx[r] = -__builtin_inff();
#pragma unroll
            for(int j = 0; j < D / 16; ++j)
                qs[r][j] = load4(q + (row + 16 * r) * a.q.row + qk_offset(j, group));
        }

        const auto range =
            a.mask.GetTileRangeAlongX(base, ck_tile::number<Rows>{}, ck_tile::number<N>{});
        // Load the first K tile before the loop. Later K loads overlap
        // softmax and PV, and the current V loads overlap QK.
        Vec next_k[D / 16];
        auto prefetch_k = [&](int offset) {
#pragma unroll
            for(int j = 0; j < D / 16; ++j)
                next_k[j] = load4(k + static_cast<size_t>(offset + lane) * a.k.row +
                                  qk_offset(j, group));
        };
        if constexpr(Prefetch)
            if(range[ck_tile::number<0>{}] < range[ck_tile::number<1>{}])
                prefetch_k(range[ck_tile::number<0>{}]);
        for(int start = range[ck_tile::number<0>{}]; start < range[ck_tile::number<1>{}]; start += N)
        {
            // Four waves read one 16x64 tile of K and V together. Pad the
            // leading dimension for the column reads of K below.
            [[maybe_unused]] __shared__ Vec ks[16][16 + 2];
            [[maybe_unused]] __shared__ Vec vs[16][16 + 2];
            if constexpr(Waves == 4)
            {
                const int x      = threadIdx.x / 16;
                const size_t col = start + x;
                __syncthreads();
                ks[x][lane] = load4(k + col * a.k.row + lane * 4);
                vs[x][lane] = load4(v + col * a.v.row + lane * 4);
                __syncthreads();
            }
            Vec vv[4][D / 64];
            if constexpr(Prefetch)
            {
#pragma unroll
                for(int j = 0; j < 4; ++j)
#pragma unroll
                    for(int t = 0; t < D / 64; ++t)
                        vv[j][t] = load4(v + static_cast<size_t>(start + 4 * j + group) *
                                                a.v.row + 64 * t + 4 * lane);
            }
            Acc scores[Fragments][N / 16]{};
#pragma unroll
            for(int t = 0; t < N / 16; ++t)
            {
                const size_t col = start + 16 * t + lane;
#pragma unroll
                for(int j = 0; j < D / 16; ++j)
                {
                    const Vec y = Prefetch ? next_k[j]
                                : Waves == 4 ? ks[lane][j * 4 + group]
                                             : load4(k + col * a.k.row + qk_offset(j, group));
#pragma unroll
                    for(int r = 0; r < Fragments; ++r)
                    {
                        const Vec x = qs[r][j];
                        Mmac{}(scores[r][t], Pair{x[0], x[1]}, Pair{y[0], y[1]});
                        Mmac{}(scores[r][t], Pair{x[2], x[3]}, Pair{y[2], y[3]});
                    }
                }
            }

            if constexpr(Prefetch)
                if(start + N < range[ck_tile::number<1>{}])
                    prefetch_k(start + N);

            // Four lanes spaced 16 apart share a row of a basic FP32 MMAC.
#pragma unroll
            for(int r = 0; r < Fragments; ++r)
            {
                float top = mx[r];
#pragma unroll
                for(int t = 0; t < N / 16; ++t)
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        float x = scores[r][t][j] * a.scale;
                        if constexpr(Masked)
                        {
                            const int n = t * 16 + group + 4 * j;
                            if(a.mask.IsOutOfBound(base + 16 * r + lane, start + n))
                                x = -__builtin_inff();
                        }
                        scores[r][t][j] = x;
                        top          = fmaxf(top, x);
                    }
                top = fmaxf(top, __shfl_xor(top, 16, 64));
                top = fmaxf(top, __shfl_xor(top, 32, 64));

                // A fully masked prefix has zero weight. Avoid -inf - (-inf).
                const float shift  = top == -__builtin_inff() ? 0.f : top;
                const float factor = expf(mx[r] - shift);
                mx[r]              = top;
                float sum          = 0.f;
                if constexpr(!RegisterWeights)
                    __syncthreads();
#pragma unroll
                for(int t = 0; t < N / 16; ++t)
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        const float w = expf(scores[r][t][j] - shift);
                        if constexpr(RegisterWeights)
                            scores[r][t][j] = w;
                        else
                            p[lane][t * 16 + group + 4 * j] = w;
                        sum += w;
                    }
                sum += __shfl_xor(sum, 16, 64);
                sum += __shfl_xor(sum, 32, 64);
                norm[r] = norm[r] * factor + sum;
#pragma unroll
                for(int t = 0; t < D / 16; ++t)
                    out[r][t] *= factor;
            }

            if constexpr(RegisterWeights)
            {
                // The score fragment holds columns group + 4*i. Load matching
                // V rows in that order and reuse each float4 across queries.
#pragma unroll
                for(int j = 0; j < N; j += 8)
                {
                    const int i    = (j % 16) / 4;
                    const size_t s = start + j + group;
#pragma unroll
                    for(int t = 0; t < D / 64; ++t)
                    {
                        const int d  = t * 64 + lane * 4;
                        const Vec v0 = Prefetch ? vv[j / 4][t]
                                       : Waves == 4 ? vs[j + group][lane]
                                                    : load4(v + s * a.v.row + d);
                        const Vec v1 = Prefetch ? vv[j / 4 + 1][t]
                                       : Waves == 4 ? vs[j + group + 4][lane]
                                                    : load4(v + (s + 4) * a.v.row + d);
#pragma unroll
                        for(int u = 0; u < 4; ++u)
#pragma unroll
                            for(int r = 0; r < Fragments; ++r)
                                Mmac{}(out[r][t * 4 + u],
                                       Pair{scores[r][j / 16][i], scores[r][j / 16][i + 1]},
                                       Pair{v0[u], v1[u]});
                    }
                }
            }
            else
            {
                __syncthreads();

#pragma unroll
                for(int t = 0; t < D / 16; ++t)
                {
                    const int d = t * 16 + lane;
#pragma unroll
                    for(int j = 0; j < N; j += 8)
                    {
                        const int n    = j + 2 * group;
                        const size_t s = start + n;
                        Mmac{}(out[0][t],
                               Pair{p[lane][n], p[lane][n + 1]},
                               Pair{v[s * a.v.row + d], v[(s + 1) * a.v.row + d]});
                    }
                }
            }
        }

#pragma unroll
        for(int r = 0; r < Fragments; ++r)
        {
            const float inv = norm[r] > 0.f ? 1.f / norm[r] : 0.f;
            if(group == 0)
                a.lse.data(h)[row + 16 * r] =
                    norm[r] > 0.f ? mx[r] + logf(norm[r]) : -__builtin_inff();
#pragma unroll
            for(int t = 0; t < D / 16; ++t)
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const int col = RegisterWeights ? (t / 4) * 64 + 4 * (group + 4 * j) + t % 4
                                                    : 16 * t + group + 4 * j;
                    o[(row + 16 * r) * a.o.row + col] = out[r][t][j] * inv;
                }
        }
    }

    template <typename Arch, typename Arguments>
    static float launch(const ck_tile::stream_config& s, const Arguments& a)
    {
        const Args args{
            {static_cast<const float*>(a.q_ptr), a.stride_q, a.nhead_stride_q, a.batch_stride_q},
            {static_cast<const float*>(a.k_ptr), a.stride_k, a.nhead_stride_k, a.batch_stride_k},
            {static_cast<const float*>(a.v_ptr), a.stride_v, a.nhead_stride_v, a.batch_stride_v},
            {static_cast<float*>(a.o_ptr), a.stride_o, a.nhead_stride_o, a.batch_stride_o},
            {static_cast<float*>(a.lse_ptr), 1, a.nhead_stride_lse, a.batch_stride_lse},
            a.nhead_q / a.nhead_k, a.scale_s,
            ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                a.window_size_left, a.window_size_right, a.seqlen_q, a.seqlen_k,
                a.mask_type == static_cast<int>(GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT))};
        if(s.log_level_ > 0)
            std::cout << ", fmha_fwd_d" << D << (UseTF32 ? "_tf32" : "_fp32")
                      << "_batch_online_b" << Rows << "x" << N << (Waves == 4 ? "_w4" : "")
                      << std::flush;
        const dim3 grid(a.seqlen_q / (Rows * Waves), a.nhead_q, a.batch);
        return ck_tile::launch_kernel(
            s, ck_tile::make_kernel<64 * Waves, 1, Arch>(
                   OnlineForward{}, grid, dim3(64 * Waves), 0, args));
    }
};

// Codegen selects only fixed-batch training traits with row-major V, LSE
// and no bias, dropout or sink. Leave tails and padded inputs to CK Tile.
template <typename Trait, typename Arch, bool tf32, typename Arguments, typename Fallback>
float forward(const ck_tile::stream_config& s, const Arguments& a, Fallback fallback)
{
    constexpr int D       = Trait::HDim;
    constexpr bool masked = Trait::FmhaMask::IsMasking;
    constexpr bool gfx936 = Arch::value == ck_tile::hcu_target_enum::gfx936;
    // Keep the masked D128 tile small on gfx936 to avoid register spills.
    constexpr int width936 = masked ? 16 : (D == 64 ? 64 : 32);
    constexpr int width938 = D == 64 ? 16 : (masked ? 64 : 32);
    using Kernel = OnlineForward<D, masked, tf32 ? 16 : (gfx936 ? width936 : width938), tf32>;
    const auto queries    = static_cast<int64_t>(a.batch) * a.nhead_q * a.seqlen_q;
    if(a.hdim_q == D && a.hdim_v == D && a.seqlen_q >= 64 && a.seqlen_k >= 64 &&
       a.seqlen_q % 64 == 0 && a.seqlen_k % 64 == 0 && !a.seqlen_q_ptr && !a.seqlen_k_ptr &&
       !a.cu_seqlen_q_ptr && !a.cu_seqlen_k_ptr && !a.seqstart_q_ptr && !a.seqstart_k_ptr &&
       a.lse_ptr && a.sink_size == 0 && !a.sink_ptr &&
       (tf32 || gfx936 || D == 128 || masked || queries > 1024))
    {
        if constexpr(tf32 && gfx936 && D == 64 && !masked)
        {
            // Reuse K/V across 64 queries. Large grids have enough parallelism
            // for one wave per block; smaller grids share the tile via LDS.
            if(queries >= 131072 && a.seqlen_k >= 512)
                return OnlineForward<D, false, 64, true, 64>::template launch<Arch>(s, a);
            if(queries >= 8192)
                return OnlineForward<D, false, 16, true, 16, 4>::template launch<Arch>(s, a);
        }
        else if constexpr(!gfx936 && D == 64)
        {
            // On gfx938 a narrow prefetched tile keeps small grids busy.
            // Larger grids can amortize a 64-key tile across two fragments.
            constexpr int wide_rows = masked ? (tf32 ? 8192 : 16384) : 65536;
            if(queries >= wide_rows)
                return OnlineForward<D, masked, 64, tf32, 32>::template launch<Arch>(s, a);
            if(!masked && queries >= 8192)
                return OnlineForward<D, masked, 16, tf32, 32, 1, true>::template launch<Arch>(s, a);
            return OnlineForward<D, masked, 16, tf32, 16, 1, true>::template launch<Arch>(s, a);
        }
        else if constexpr(D == 128)
        {
            // Two query fragments share K/V. Limit the key tile to 16 to keep
            // both output fragments in registers without spilling.
            constexpr int fp32_rows = gfx936 ? (masked ? 32768 : 8192) : (masked ? 8192 : 4096);
            constexpr int min_rows  = tf32 ? (gfx936 ? 4096 : 1024) : fp32_rows;
            if(queries >= min_rows)
                return OnlineForward<D, masked, 16, tf32, 32, 1, !gfx936 || !masked>::template launch<Arch>(
                    s, a);
        }
        else
        {
            constexpr int min_rows = tf32 ? 4096 : (masked ? 32768 : 65536);
            if(queries >= min_rows)
                return OnlineForward<D, masked, 64, tf32, 32>::template launch<Arch>(s, a);
        }
        return Kernel::template launch<Arch>(s, a);
    }
    return fallback(s, a);
}

} // namespace ck_tile::fmha_fp32
