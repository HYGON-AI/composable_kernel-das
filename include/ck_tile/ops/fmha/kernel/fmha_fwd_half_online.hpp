// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"
#include <iostream>

namespace ck_tile::fmha_half {

// A wave keeps the queries and FP32 output in registers. Each 16-key block
// is shared by all query fragments, without materializing scores or probabilities.
template <int D, bool BF16, bool Causal, int Rows, bool Dropout = false>
struct PackedForward
{
    using Mmac = std::conditional_t<BF16,
                                    ck_tile::WarpGemmAttributeMmacImplBf16Bf16F32M16N16K16,
                                    ck_tile::WarpGemmAttributeMmacImplF16F16F32M16N16K16>;
    using T   = typename Mmac::ADataType;
    using Vec = typename Mmac::AVecType;
    using Acc = typename Mmac::CVecType;
    static constexpr int R = Rows / 16;
    static_assert(D == 64 || D == 128);

    struct Drop
    {
        DropoutArgs args;
        uint8_t* randval;
        int stride, head_stride;
    };

    struct Args
    {
        const T *q, *k, *v;
        T* o;
        float* lse;
        const int *qs, *ks;
        int qh, kh, vh, oh, lh;
        float scale;
        std::conditional_t<Dropout, Drop, std::monostate> drop;
    };

    CK_TILE_DEVICE static Vec load(const T* p)
    {
        Vec x;
        __builtin_memcpy(&x, p, sizeof(x));
        return x;
    }

    CK_TILE_DEVICE void operator()(Args a) const
    {
        const int b     = blockIdx.z;
        const int head  = blockIdx.y;
        const int first = blockIdx.x * Rows;
        const int qb    = a.qs[b];
        const int nq    = a.qs[b + 1] - qb;
        if(first >= nq)
            return;

        const int kb    = a.ks[b];
        const int nk    = a.ks[b + 1] - kb;
        const int lane  = threadIdx.x % 16;
        const int group = threadIdx.x / 16;
        const T* q      = a.q + size_t(head) * a.qh + size_t(qb) * D;
        const T* k      = a.k + size_t(head) * a.kh + size_t(kb) * D;
        const T* v      = a.v + size_t(head) * a.vh + size_t(kb) * D;
        T* o            = a.o + size_t(head) * a.oh + size_t(qb) * D;

        Vec query[R][D / 16];
        Acc out[R][D / 16]{};
        float norm[R]{}, top[R];
#pragma unroll
        for(int r = 0; r < R; ++r)
        {
            top[r] = -__builtin_inff();
            const int row = min(first + 16 * r + lane, nq - 1);
#pragma unroll
            for(int j = 0; j < D / 16; ++j)
                query[r][j] = load(q + size_t(row) * D + 16 * j + 4 * group);
        }
        // Reuse one Philox result across four 16-key steps. If requested,
        // store the entire final 64-key tile visited by qr_async.
        [[maybe_unused]] const auto rng = [&]() {
            if constexpr(Dropout)
                return a.drop.args.rng(b, head);
            else
                return std::monostate{};
        }();
        [[maybe_unused]] DropoutRng::Words random[R]{};
        int end = Causal ? min(nk, first + Rows) : nk;
        if constexpr(Dropout && Causal)
            if(a.drop.randval)
                end = min(nk, (first + Rows + 63) / 64 * 64);
        // Prime K only for nonempty sequences. Each iteration overlaps the
        // current V loads with QK and the next K loads with softmax and PV.
        Vec keys[D / 16];
        auto load_keys = [&](int start) {
            const int key = min(start + lane, nk - 1);
#pragma unroll
            for(int j = 0; j < D / 16; ++j)
                keys[j] = load(k + size_t(key) * D + 16 * j + 4 * group);
        };
        if(end > 0)
            load_keys(0);
        for(int start = 0; start < end; start += 16)
        {
            // Read V in QK fragment order so the weights feed PV directly.
            Vec values[D / 64][4];
#pragma unroll
            for(int t = 0; t < D / 64; ++t)
#pragma unroll
                for(int i = 0; i < 4; ++i)
                    values[t][i] = load(v + size_t(min(start + group + 4 * i, nk - 1)) * D +
                                         64 * t + 4 * lane);

            Acc score[R]{};
#pragma unroll
            for(int j = 0; j < D / 16; ++j)
            {
                const Vec kj = keys[j];
#pragma unroll
                for(int r = 0; r < R; ++r)
                    Mmac{}(score[r], query[r][j], kj);
            }

            if(start + 16 < end)
                load_keys(start + 16);

            Vec weights[R];
            Vec residual[R];
#pragma unroll
            for(int r = 0; r < R; ++r)
            {
                // The four lanes spaced 16 apart hold columns group + 4*i.
                const int row = first + 16 * r + lane;
                const int limit = Causal ? min(nk, row + 1) : nk;
                float mx = top[r];
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const float z = start + group + 4 * j < limit
                                        ? scaled_logit(score[r][j], a.scale)
                                        : -__builtin_inff();
                    score[r][j] = z;
                    mx = fmaxf(mx, z);
                }
                mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
                mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
                const float alpha = exp2f((top[r] - mx) * 1.44269504f);
                top[r] = mx;
                [[maybe_unused]] DropoutRng::Bytes bytes{};
                if constexpr(Dropout)
                {
                    if(start % 64 == 0)
                        random[r] = rng.tile(row, start);
                    bytes = rng.forward(random[r], start % 64 / 16);
                }
                float sum = 0;
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const float p = exp2f((score[r][j] - mx) * 1.44269504f);
                    sum += p;
                    // Scale before either FP16 conversion, including the residual.
                    // The largest unnormalized probability is one.
                    float weight = p * kDropoutWeightScale<T>;
                    if constexpr(Dropout)
                    {
                        weight = bytes[j] <= a.drop.args.threshold ? weight : 0.f;
                        const int col = start + group + 4 * j;
                        if(a.drop.randval && row < nq && col < nk)
                            a.drop.randval[size_t(head) * a.drop.head_stride +
                                           size_t(qb + row) * a.drop.stride + col] = bytes[j];
                    }
                    weights[r][j] = ck_tile::type_convert<T>(weight);
                    // Nearby weights can round to the same value even without
                    // dropout. Reuse V for the low part before cancellation.
                    residual[r][j] = ck_tile::type_convert<T>(
                        weight - ck_tile::type_convert<float>(weights[r][j]));
                }
                // The running maximum is common to the four lanes. Reduce
                // their partial denominators only after the last key block.
                norm[r] = norm[r] * alpha + sum;
#pragma unroll
                for(int j = 0; j < D / 16; ++j)
                    out[r][j] *= alpha;
            }

#pragma unroll
            for(int t = 0; t < D / 64; ++t)
            {
                const auto& value = values[t];
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const Vec column{value[0][j], value[1][j], value[2][j], value[3][j]};
#pragma unroll
                    for(int r = 0; r < R; ++r)
                    {
                        Mmac{}(out[r][4 * t + j], weights[r], column);
                        Mmac{}(out[r][4 * t + j], residual[r], column);
                    }
                }
            }
        }
#pragma unroll
        for(int r = 0; r < R; ++r)
        {
            const int row = first + 16 * r + lane;
            float sum = norm[r];
            sum += __shfl_xor(sum, 16, 64);
            sum += __shfl_xor(sum, 32, 64);
            if(row >= nq)
                continue;
            if(group == 0)
                a.lse[size_t(head) * a.lh + qb + row] =
                    sum > 0 ? top[r] + logf(sum) : -__builtin_inff();
            // Apply inverted dropout after the FP32 reduction. The reciprocal
            // keep probability can exceed the FP16 range before normalization.
            float inv = sum > 0 ? (1.f / kDropoutWeightScale<T>) / sum : 0.f;
            if constexpr(Dropout)
                inv *= a.drop.args.inv_keep;
#pragma unroll
            for(int t = 0; t < D / 64; ++t)
#pragma unroll
                for(int i = 0; i < 4; ++i)
                {
                    Vec result;
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                        result[j] = ck_tile::type_convert<T>(out[r][t * 4 + j][i] * inv);
                    __builtin_memcpy(o + size_t(row) * D + 64 * t + 4 * (group + 4 * i),
                                     &result, sizeof(result));
                }
        }
    }

    template <typename Arch, typename Arguments>
    static float launch(const ck_tile::stream_config& s, const Arguments& a)
    {
        Args args{static_cast<const T*>(a.q_ptr), static_cast<const T*>(a.k_ptr),
                        static_cast<const T*>(a.v_ptr), static_cast<T*>(a.o_ptr),
                        static_cast<float*>(a.lse_ptr), static_cast<const int*>(a.seqstart_q_ptr),
                        static_cast<const int*>(a.seqstart_k_ptr), a.nhead_stride_q,
                        a.nhead_stride_k, a.nhead_stride_v, a.nhead_stride_o, a.nhead_stride_lse,
                        a.scale_s, {}};
        if constexpr(Dropout)
        {
            args.drop = {DropoutArgs::make(a),
                         a.s_randval ? static_cast<uint8_t*>(a.rand_val_ptr) : nullptr,
                         a.stride_randval, a.nhead_stride_randval};
        }
        if(s.log_level_ > 0)
            std::cout << ", fmha_fwd_d" << D << (BF16 ? "_bf16" : "_fp16")
                      << "_group_online_b" << Rows << "x16" << (Dropout ? "_dropout" : "")
                      << std::flush;
        const dim3 grid((a.max_seqlen_q + Rows - 1) / Rows, a.nhead_q, a.batch);
        return ck_tile::launch_kernel(
            s, ck_tile::make_kernel<64, 1, Arch>(PackedForward{}, grid, dim3(64), 0, args));
    }
};

template <int D, bool BF16, typename Arch, bool Dropout, typename Arguments>
float forward(const ck_tile::stream_config& s, const Arguments& a, bool causal)
{
    if(causal)
        return PackedForward<D, BF16, true, 32, Dropout>::template launch<Arch>(s, a);
    return PackedForward<D, BF16, false, 32, Dropout>::template launch<Arch>(s, a);
}

// Codegen limits this path to row-major group mode with LSE and optional
// dropout. Leave padding, GQA, sliding windows and other layouts to CK Tile.
template <typename Trait, typename Arch, bool bf16, typename Arguments, typename Fallback>
float dispatch_forward(const ck_tile::stream_config& s, const Arguments& a, Fallback fallback)
{
    constexpr int D       = Trait::HDim;
    constexpr bool causal = Trait::FmhaMask::IsMasking;
    const bool valid_mask = causal ? a.mask_type == static_cast<int>(GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT) &&
                                         a.window_size_left == -1 && a.window_size_right == 0
                                   : a.mask_type == static_cast<int>(GenericAttentionMaskEnum::NO_MASK);
    if(valid_mask && a.hdim_q == D && a.hdim_v == D && a.nhead_q == a.nhead_k &&
       a.stride_q == D && a.stride_k == D && a.stride_v == D && a.stride_o == D &&
       a.seqstart_q_ptr && a.seqstart_k_ptr && !a.seqlen_q_ptr && !a.seqlen_k_ptr &&
       !a.cu_seqlen_q_ptr && !a.cu_seqlen_k_ptr && a.max_seqlen_q > 0 && a.lse_ptr &&
       !a.sink_ptr && a.sink_size == 0)
        return forward<D, bf16, Arch, Trait::kHasDropout>(s, a, causal);
    return fallback(s, a);
}

} // namespace ck_tile::fmha_half
