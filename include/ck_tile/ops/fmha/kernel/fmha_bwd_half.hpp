// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/fmha/block/fp16_score_gradient.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile::fmha_half {

// Bound register use for D=128 gradient kernels on gfx938.
template <typename Kernel, typename Args>
#if defined(__gfx938__) && __has_attribute(amdgpu_num_vgpr)
__attribute__((amdgpu_num_vgpr(192)))
#endif
__global__ __launch_bounds__(256, 1) void bounded_gradients(Args a)
{
    Kernel{}(a);
}

// One block owns 64 keys. Keep K, V and both output gradients in registers,
// streaming 16 query rows at a time. Only the FP32 dQ buffer crosses blocks.
template <int D, bool BF16, bool Replay>
struct PackedBackward
{
    static_assert(D == 64 || D == 128);
    using Mmac = std::conditional_t<BF16,
                                    ck_tile::WarpGemmAttributeMmacImplBf16Bf16F32M16N16K16,
                                    ck_tile::WarpGemmAttributeMmacImplF16F16F32M16N16K16>;
    using T   = typename Mmac::ADataType;
    using Vec = typename Mmac::AVecType;
    using Acc = typename Mmac::CVecType;
    using Grad = Fp16ScoreGradient;
    static constexpr float kWeightScale = kDropoutWeightScale<T>;
    static constexpr float kGradScale   = BF16 ? 1.f : Grad::scale;
    static constexpr int N = D / 16;
    using Row = ck_tile::ext_vector_t<T, N>;

    struct Args
    {
        const T *q, *k, *v, *o, *dout;
        T *dq, *dk, *dv;
        const float* lse;
        float *delta, *scratch;
        const int *qs, *ks;
        int total_q, total_k, batch;
        float scale, keep, inv_keep, grad_scale;
        std::conditional_t<Replay, DropoutArgs, ck_tile::tuple<>> drop{};
    };

    template <typename V>
    CK_TILE_DEVICE static V load(const T* p)
    {
        V x;
        __builtin_memcpy(&x, p, sizeof(x));
        return x;
    }

    CK_TILE_DEVICE static int sequence(const Args& a, int row)
    {
        int b = 0, end = a.batch;
        while(b + 1 < end)
        {
            const int mid = b + (end - b) / 2;
            if(a.qs[mid] <= row)
                b = mid;
            else
                end = mid;
        }
        return b;
    }

    // Keep the same MMAC reduction order as Gradients. A scalar reduction
    // can differ by multiple units for large but identical QK dot products.
    template <bool Causal, bool Cooperative = false>
    CK_TILE_DEVICE static void recompute(Args a, int b, int row, float& shift, float& inv, float& dot)
    {
        const int lane = threadIdx.x % 16;
        const int group = threadIdx.x / 16 % 4;
        const size_t h = size_t(blockIdx.y) * a.total_q;
        const int kb = a.ks[b];
        const int nk = a.ks[b + 1] - kb;
        const int count = Causal ? min(nk, row - a.qs[b] + 1) : nk;
        if(count == 0)
            return;

        // Replicate the selected query across the wave. Each 16-lane
        // subgroup reduces the same row over its 16 key columns.
        float top = -__builtin_inff(), sum = 0.f, center = 0.f;
        constexpr int waves = Cooperative ? 4 : 1;
        const int part = Cooperative ? threadIdx.x / 64 : 0;
        for(int first = part * 16; first < count; first += waves * 16)
        {
            const int col = first + lane;
            const auto key = size_t(blockIdx.y) * a.total_k + kb + min(col, count - 1);
            Acc score{}, dp{};
#pragma unroll
            for(int t = 0; t < N; ++t)
            {
                const int d = t * 16 + group * 4;
                const size_t qpos = (h + row) * D + d;
                const size_t kpos = key * D + d;
                Mmac{}(score, load<Vec>(a.k + kpos), load<Vec>(a.q + qpos));
                Mmac{}(dp, load<Vec>(a.v + kpos), load<Vec>(a.dout + qpos));
            }
            if constexpr(Replay)
            {
                // Pull this query's byte for each key from its owning subgroup.
                const int qrow = row - a.qs[b];
                const auto words = a.drop.rng(b, blockIdx.y).tile(qrow, first);
                const auto bytes = DropoutRng::backward(words, first / 16 % 4);
                const int byte = __shfl(int(bytes[qrow % 4]), 16 * (qrow / 4 % 4) + lane, 64);
                if(byte > a.drop.threshold)
                    dp[0] = 0.f;
            }
            const float z = col < count ? scaled_logit(score[0], a.scale) : -__builtin_inff();
            float next = fmaxf(top, z);
#pragma unroll
            for(int j = 8; j > 0; j /= 2)
                next = fmaxf(next, __shfl_xor(next, j, 16));
            const float rescale = exp2f((top - next) * 1.44269504f);
            const float weight = exp2f((z - next) * 1.44269504f);
            sum = sum * rescale + weight;
            center = center * rescale + weight * dp[0];
            top = next;
        }
#pragma unroll
        for(int j = 8; j > 0; j /= 2)
        {
            sum += __shfl_xor(sum, j, 16);
            center += __shfl_xor(center, j, 16);
        }
        if constexpr(Cooperative)
        {
            // Merge partial softmax statistics in common units. Empty waves
            // contribute zero to both sums when the sequence has < 64 keys.
            __shared__ float maxima[waves], sums[waves], dots[waves];
            if(threadIdx.x % 64 == 0)
            {
                maxima[part] = top;
                sums[part]   = sum;
                dots[part]   = center;
            }
            __syncthreads();
            top = maxima[0];
#pragma unroll
            for(int i = 1; i < waves; ++i)
                top = fmaxf(top, maxima[i]);
            sum = center = 0.f;
#pragma unroll
            for(int i = 0; i < waves; ++i)
            {
                const float factor = exp2f((maxima[i] - top) * 1.44269504f);
                sum += sums[i] * factor;
                center += dots[i] * factor;
            }
            __syncthreads();
        }
        shift = top;
        inv = 1.f / sum;
        dot = center * inv;
    }

    // Each subgroup reduces one row while clearing its part of dQ. Rows
    // that need a second pass borrow the entire wave for the score MMACs.
    template <bool Causal, bool Cooperative>
    struct Prepare
    {
        template <typename Flags = std::nullptr_t>
        CK_TILE_DEVICE void operator()(Args a, Flags recomputed = nullptr) const
        {
            constexpr int width = D / 4;
            const int lane = threadIdx.x % 64;
            const int row = (blockIdx.x * 256 + threadIdx.x) / width;
            const size_t h = size_t(blockIdx.y) * a.total_q;
            float dot = 0.f, magnitude = 0.f, peak = 0.f, q_peak = 0.f;
            float shift = 0.f, inv = 1.f;
            if(row < a.total_q)
            {
                const size_t pos = (h + row) * D + (lane % width) * 4;
                const Vec o  = load<Vec>(a.o + pos);
                const Vec dy = load<Vec>(a.dout + pos);
                const Vec q  = load<Vec>(a.q + pos);
                __builtin_memset(a.scratch + pos, 0, sizeof(Acc));
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const float product = type_convert<float>(o[j]) * type_convert<float>(dy[j]);
                    dot += product;
                    magnitude += __builtin_fabsf(product);
                    peak = fmaxf(peak, __builtin_fabsf(product));
                    q_peak = fmaxf(q_peak, __builtin_fabsf(type_convert<float>(q[j])));
                }
#pragma unroll
                for(int j = width / 2; j > 0; j /= 2)
                {
                    dot += __shfl_xor(dot, j, width);
                    magnitude += __shfl_xor(magnitude, j, width);
                }
                shift = a.lse[h + row];
            }
            // Check each sample, not the maximum length of the batch. A
            // short sequence or a large O*dO can amplify rounding of O.
            // Even a small dot can hide cancellation. The error in the row
            // sum from rounding O is about u * sum(abs(O*dO)), where u is
            // unit roundoff. In dK this is amplified by Q * scale. Each lane
            // votes for its four Q columns using the whole row's magnitude.
            // Above 2^10 the FP32 LSE loses at least 2^-13 of resolution.
            const int b = sequence(a, row);
            const int keys = a.batch == 1 ? a.total_k : a.ks[b + 1] - a.ks[b];
            // Repeated rows can send the same rounding error to a key
            // across the sequence, even for dense, mixed-sign dO. Compare
            // neighbouring row statistics within this wave, excluding padding.
            const float other_shift = __shfl_xor(shift, width, 64);
            const float other_dot   = __shfl_xor(dot, width, 64);
            const bool repeated = (row ^ 1) < a.total_q &&
                                  __float_as_uint(shift) == __float_as_uint(other_shift) &&
                                  __float_as_uint(dot) == __float_as_uint(other_dot);
            const bool risk = repeated || revisit_dot<T>(dot, magnitude, peak, q_peak, a.scale);
            if constexpr(Replay)
                dot *= a.keep;
            auto pending = __ballot(row < a.total_q &&
                                    (keys <= 32 || __builtin_fabsf(shift) >= 0x1p10f ||
                                     __builtin_fabsf(dot) >= 16.f || risk));
            // A single lane's vote selects its entire row. Record the ballot
            // before the non-cooperative loop consumes it, only in validation.
            if constexpr(!std::is_same_v<Flags, std::nullptr_t>)
            {
                if(row < a.total_q && lane % width == 0)
                    recomputed[h + row] = ((pending >> lane) & ((1ull << width) - 1)) != 0;
            }
            if constexpr(Cooperative)
            {
                // On long sequences even one rare recomputation can hold up
                // Prepare. Give all four waves alternate 16-key tiles in the
                // same row, retaining the original per-tile Philox coordinates.
                constexpr int rows = 256 / width;
                __shared__ int retry[rows];
                if(lane % width == 0)
                    retry[threadIdx.x / width] = ((pending >> lane) & ((1ull << width) - 1)) != 0;
                __syncthreads();
#pragma unroll 1
                for(int i = 0; i < rows; ++i)
                {
                    if(!retry[i])
                        continue;
                    const int selected = blockIdx.x * rows + i;
                    float new_shift = 0.f, new_inv = 1.f, new_dot = 0.f;
                    recompute<Causal, true>(
                        a, sequence(a, selected), selected, new_shift, new_inv, new_dot);
                    if(row == selected)
                    {
                        shift = new_shift;
                        inv = new_inv;
                        dot = new_dot;
                    }
                }
            }
            else
            {
                while(pending)
                {
                    const int start = (__builtin_ffsll(pending) - 1) / width * width;
                    const int selected = __shfl(row, start, 64);
                    float new_shift = 0.f, new_inv = 1.f, new_dot = 0.f;
                    recompute<Causal>(a, __shfl(b, start, 64), selected, new_shift, new_inv, new_dot);
                    if(row == selected)
                    {
                        shift = new_shift;
                        inv = new_inv;
                        dot = new_dot;
                    }
                    pending &= ~(((1ull << width) - 1) << start);
                }
            }
            if(row < a.total_q && lane % width == 0)
            {
                // Store (shift, inverse denominator) in the unused dQ output
                // until Finish. Ordinary rows use (LSE, 1), avoiding a branch
                // in the repeated score calculation and any extra allocation.
                a.delta[h + row] = dot;
                __builtin_memcpy(a.dq + h * 4 + row * 2, &shift, sizeof(float));
                __builtin_memcpy(a.dq + h * 4 + (a.total_q + row) * 2, &inv, sizeof(float));
            }
        }
    };

    struct Finish
    {
        CK_TILE_DEVICE void operator()(Args a) const
        {
            const int i = blockIdx.x * 256 + threadIdx.x;
            if(i >= a.total_q * (D / 4))
                return;
            const size_t offset = size_t(blockIdx.y) * a.total_q * D + size_t(i) * 4;
            Acc dq;
            __builtin_memcpy(&dq, a.scratch + offset, sizeof(dq));
            Vec result;
#pragma unroll
            for(int j = 0; j < 4; ++j)
                result[j] = type_convert<T>(dq[j] * a.grad_scale);
            __builtin_memcpy(a.dq + offset, &result, sizeof(result));
        }
    };

    template <bool Causal>
    struct Gradients
    {
        CK_TILE_DEVICE void operator()(Args a) const
        {
            const int tid   = threadIdx.x;
            const int wave  = __builtin_amdgcn_readfirstlane(tid / 64);
            const int lane  = tid % 16;
            const int group = tid / 16 % 4;
            const int b     = blockIdx.z;
            const int kb    = a.ks[b];
            const int nk    = a.ks[b + 1] - kb;
            const int first = blockIdx.x * 64;
            if(first >= nk)
                return;

            const int qb = a.qs[b];
            const int nq = a.qs[b + 1] - qb;
            const int col = first + wave * 16 + lane;
            const size_t hq = size_t(blockIdx.y) * a.total_q + qb;
            const size_t hk = size_t(blockIdx.y) * a.total_k + kb;
            const T* q      = a.q + hq * D;
            const T* dout   = a.dout + hq * D;
            const T* k      = a.k + hk * D;
            const T* v      = a.v + hk * D;
            const T* shift = a.dq + 4 * size_t(blockIdx.y) * a.total_q + 2 * qb;
            const T* inv = shift + 2 * a.total_q;
            const float* delta = a.delta + hq;
            // Limit atomic writes to this sequence. The buffer descriptor
            // discards lanes outside the last partial tile.
            const auto dq =
                ck_tile::make_wave_buffer_resource(a.scratch + hq * D, nq * D * sizeof(float));
            constexpr int Z = N / 4;
            // One extra 4-element vector shifts consecutive rows by two
            // 32-bit LDS banks, avoiding conflicts on the transposed reads.
            __shared__ Vec x[16][D / 4 + 1], y[16][D / 4 + 1];
            __shared__ T ds[16][68];
            // One byte per wave. Publish all votes with the dS barrier and
            // read the aligned four-byte group in a single LDS transaction.
            alignas(4) __shared__ unsigned char votes[4];
            // Four waves consume the same Philox tile. Generate four tiles
            // together and share the results via the existing Q/dO barrier.
            __shared__ DropoutRng::Words tiles[Replay ? 4 : 1][64];
            // Sum(dS) is zero before rounding. Remove a common offset from
            // each K column in dQ, but keep K unchanged for the logits. Use
            // one origin for the entire sequence, even across key blocks.
            __shared__ T origin[D];
            if(tid < D)
            {
                float pivot = type_convert<float>(k[tid]);
                const float lo = fminf(pivot * 0.5f, pivot * 2.f);
                const float hi = fmaxf(pivot * 0.5f, pivot * 2.f);
                // Sterbenz's lemma guarantees exact subtraction in this range.
                for(int i = 1; __builtin_fabsf(pivot) > 0.f && i < nk; ++i)
                {
                    const float element = type_convert<float>(k[i * D + tid]);
                    if(element < lo || element > hi)
                        pivot = 0.f;
                }
                origin[tid] = type_convert<T>(pivot);
            }
            __syncthreads();
            Vec key[N], value[N], kt[4][Z];
            Acc dk[N]{}, dv[N]{};
#pragma unroll
            for(int t = 0; t < N; ++t)
            {
                const int i = min(col, nk - 1) * D + t * 16 + group * 4;
                key[t] = load<Vec>(k + i);
                value[t] = load<Vec>(v + i);
            }
#pragma unroll
            for(int r = 0; r < 4; ++r)
#pragma unroll
                for(int t = 0; t < Z; ++t)
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        const int key_row = min(first + 16 * r + 4 * group + j, nk - 1);
                        const int feature = (wave * Z + t) * 16 + lane;
                        kt[r][t][j] = type_convert<T>(type_convert<float>(k[key_row * D + feature]) -
                                                       type_convert<float>(origin[feature]));
                    }

            const int begin = Causal ? first : 0;
            const int row = tid / 16;
            const auto rng = [&]() {
                if constexpr(Replay)
                    return a.drop.rng(b, blockIdx.y);
                else
                    return ck_tile::tuple<>{};
            }();
            if(begin < nq)
            {
                const int i = min(begin + row, nq - 1) * D + lane * N;
                Row next_q = load<Row>(q + i);
                Row next_do = load<Row>(dout + i);
                for(int base = begin; base < nq; base += 16)
                {
                    if constexpr(Replay)
                    {
                        if(base % 64 == 0)
                            tiles[wave][tid % 64] = rng.tile(base + wave * 16, first);
                    }
                    // The dS barrier in the previous iteration also releases x/y.
                    __builtin_memcpy(&x[row][lane * Z], &next_q, sizeof(Row));
                    __builtin_memcpy(&y[row][lane * Z], &next_do, sizeof(Row));
                    __syncthreads();
                    if(base + 16 < nq)
                    {
                        const int next = min(base + 16 + row, nq - 1) * D + lane * N;
                        next_q  = load<Row>(q + next);
                        next_do = load<Row>(dout + next);
                    }
                    Acc norm, dot, reciprocal;
                    if(base + 16 <= nq)
                    {
                        norm = load<Acc>(shift + 2 * (base + group * 4));
                        reciprocal = load<Acc>(inv + 2 * (base + group * 4));
                        __builtin_memcpy(&dot, delta + base + group * 4, sizeof(Acc));
                    }
                    else
                    {
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                        {
                            const int idx = min(base + group * 4 + j, nq - 1);
                            norm[j] = load<float>(shift + 2 * idx);
                            reciprocal[j] = load<float>(inv + 2 * idx);
                            dot[j]  = delta[idx];
                        }
                    }

                    DropoutRng::Bytes random{};
                    if constexpr(Replay)
                        random = DropoutRng::backward(tiles[base / 16 % 4][tid % 64], wave);
                    Acc score{}, dp{};
#pragma unroll
                    for(int t = 0; t < N; ++t)
                    {
                        const int idx = t * 16 + 4 * group;
                        const int r = lane % 4 * 4 + lane / 4;
                        Mmac{}(score, key[t], load<Vec>(reinterpret_cast<const T*>(x[r]) + idx));
                        Mmac{}(dp, value[t], load<Vec>(reinterpret_cast<const T*>(y[r]) + idx));
                    }
                    Vec p, deriv;
                    [[maybe_unused]] bool overflow = false;
                    Vec p_residual;
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        const int r = group * 4 + j;
                        const bool active = (col < nk && base + r < nq) &&
                                            (!Causal || base + r >= col);
                        // Round the scaled score before subtraction as in Prepare.
                        const float z = scaled_logit(score[j], a.scale);
                        const float prob = active ? exp2f((z - norm[j]) * 1.44269504f) *
                                                        reciprocal[j] : 0.f;
                        // Apply 1/keep to FP32 accumulators after the products.
                        // A dropped key still contributes -P * D to dS.
                        bool kept = true;
                        if constexpr(Replay)
                            kept = random[j] <= a.drop.threshold;
                        const float weight = kept ? prob * kWeightScale : 0.f;
                        p[j] = ck_tile::type_convert<T>(weight);
                        p_residual[j] = ck_tile::type_convert<T>(
                            weight - ck_tile::type_convert<float>(p[j]));
                        // A one-element softmax is constant. Avoid a spurious
                        // gradient from dot(dO, round(V / keep)) on these rows.
                        const bool singleton = nk == 1 || (Causal && base + r == 0);
                        float grad = singleton ? 0.f : prob * ((kept ? dp[j] : 0.f) - dot[j]);
                        score[j] = grad * kGradScale;
                        if constexpr(!BF16)
                            grad = Grad::pack(score[j], overflow);
                        deriv[j] = ck_tile::type_convert<T>(grad);
                        ds[r][16 * wave + lane] = deriv[j];
                    }
                    // The score permutation gives each lane four contiguous
                    // query rows, matching the vector loads of LSE and delta.
                    Row qt[4], dt[4];
                    // Keep Q out of registers until dV has consumed dO on
                    // the wide BF16 path where these fragments compete.
#if defined(__gfx938__)
                    constexpr bool defer_q = BF16 && D == 128 && !Replay;
#else
                    constexpr bool defer_q = false;
#endif
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        if constexpr(!defer_q)
                            __builtin_memcpy(&qt[j], &x[group * 4 + j][lane * Z], sizeof(Row));
                        __builtin_memcpy(&dt[j], &y[group * 4 + j][lane * Z], sizeof(Row));
                    }
                    Acc partial[Z]{};
                    auto accumulate = [&]() {
                        if constexpr(!BF16)
                        {
                            const bool large = __ballot(overflow) != 0;
                            if(tid % 64 == 0)
                                votes[wave] = large;
                        }
                        __syncthreads();
#pragma unroll
                        for(int t = 0; t < N; ++t)
                        {
                            const Vec qv{qt[0][t], qt[1][t], qt[2][t], qt[3][t]};
                            Mmac{}(dk[t], deriv, qv);
                        }
                        // Redistribute dS across waves so each wave accumulates
                        // one quarter of D before issuing a single dQ partial.
#pragma unroll
                        for(int r = 0; r < 4; ++r)
                        {
                            const Vec d = load<Vec>(&ds[lane][r * 16 + group * 4]);
#pragma unroll
                            for(int t = 0; t < Z; ++t)
                                Mmac{}(partial[t], kt[r][t], d);
                        }
                    };
#pragma unroll
                    for(int t = 0; t < N; ++t)
                    {
                        const Vec dy{dt[0][t], dt[1][t], dt[2][t], dt[3][t]};
                        Mmac{}(dv[t], p, dy);
                        Mmac{}(dv[t], p_residual, dy);
                    }
                    if constexpr(defer_q)
                    {
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                            __builtin_memcpy(&qt[j], &x[group * 4 + j][lane * Z], sizeof(Row));
                    }
                    accumulate();
                    // A short softmax (including the leading causal tile)
                    // can lose cancellation even with small dS if Q or K is
                    // large. Use a uniform branch, independent of the dS scale.
                    auto refine = [&](float divisor) {
                        __syncthreads();
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                        {
                            float band = score[j];
                            if constexpr(!BF16)
                            {
                                bool unused = false;
                                band = divisor == 1.f ? Grad::pack(band, unused)
                                                    : Grad::next(band, divisor, unused);
                            }
                            deriv[j] = type_convert<T>(band - type_convert<float>(deriv[j]));
                            ds[group * 4 + j][16 * wave + lane] = deriv[j];
                        }
                        accumulate();
                    };
                    auto any_overflow = [&]() {
                        unsigned int flags;
                        __builtin_memcpy(&flags, votes, sizeof(flags));
                        return flags != 0;
                    };
                    if(nk <= 32 || (Causal && base < 32) || (Replay && a.keep < 0.5f) ||
                       (!BF16 && any_overflow()))
                        refine(1.f);
                    if constexpr(!BF16)
                    {
                        float divisor = Grad::step;
#pragma unroll 1
                        for(int pass = 0; pass < 2 && any_overflow(); ++pass)
                        {
                            __syncthreads();
                            overflow = false;
#pragma unroll
                            for(int j = 0; j < 4; ++j)
                            {
                                deriv[j] = type_convert<T>(Grad::next(score[j], divisor, overflow));
                                ds[group * 4 + j][16 * wave + lane] = deriv[j];
                            }
                            // Keep both products in the current band's units.
#pragma unroll
                            for(auto& acc : dk)
                                acc *= 1.f / divisor;
#pragma unroll
                            for(auto& acc : partial)
                                acc *= 1.f / divisor;
                            accumulate();
                            refine(divisor);
#pragma unroll
                            for(auto& acc : dk)
                                acc *= divisor;
#pragma unroll
                            for(auto& acc : partial)
                                acc *= divisor;
                            divisor *= Grad::step;
                        }
                    }
#pragma unroll
                    for(int j = 0; j < 4; ++j)
#pragma unroll
                        for(int t = 0; t < Z; ++t)
                        {
                            const int offset =
                                (base + group + j * 4) * D + (wave * Z + t) * 16 + lane;
                            ck_tile::llvm_amdgcn_raw_buffer_atomic_add_fp32(
                                partial[t][j], dq, 4 * offset, 0, 0);
                        }
                }
            }
            if(col >= nk)
                return;
#pragma unroll
            for(int j = 0; j < 4; ++j)
            {
                Row sk, sv;
#pragma unroll
                for(int t = 0; t < N; ++t)
                {
                    sk[t] = ck_tile::type_convert<T>(dk[t][j] * a.grad_scale);
                    sv[t] = ck_tile::type_convert<T>(dv[t][j] * a.inv_keep);
                }
                const size_t i = (hk + col) * D + (group + 4 * j) * N;
                __builtin_memcpy(a.dk + i, &sk, sizeof(sk));
                __builtin_memcpy(a.dv + i, &sv, sizeof(sv));
            }
        }
    };

    template <typename Arch, bool Causal, typename A>
    static float launch(const ck_tile::stream_config& s, const A& a, uint8_t* recomputed = nullptr)
    {
        Args args{static_cast<const T*>(a.q_ptr), static_cast<const T*>(a.k_ptr),
                  static_cast<const T*>(a.v_ptr), static_cast<const T*>(a.o_ptr),
                  static_cast<const T*>(a.do_ptr), static_cast<T*>(a.dq_ptr),
                  static_cast<T*>(a.dk_ptr), static_cast<T*>(a.dv_ptr),
                  static_cast<const float*>(a.lse_ptr), static_cast<float*>(a.d_ptr),
                  static_cast<float*>(a.workspace_ptr), static_cast<const int*>(a.seqstart_q_ptr),
                  static_cast<const int*>(a.seqstart_k_ptr), a.seqlen_q, a.seqlen_k, a.batch, a.scale,
                  1.f - a.p_drop, 1.f / kWeightScale, a.scale / kGradScale};
        if constexpr(Replay)
        {
            args.drop = DropoutArgs::make(a);
            args.inv_keep = args.drop.inv_keep / kWeightScale;
            args.grad_scale *= args.drop.inv_keep;
        }
        const dim3 rows((a.seqlen_q * (D / 4) + 255) / 256, a.nhead_q);
        const dim3 grid((a.max_seqlen_k + 63) / 64, a.nhead_q, a.batch);
        auto gradients = [=](const ck_tile::stream_config& stream) {
            if constexpr(D == 128 && Arch::value == ck_tile::hcu_target_enum::gfx938)
                bounded_gradients<Gradients<Causal>><<<grid, 256, 0, stream.stream_id_>>>(args);
            else
                ck_tile::make_kernel<256, 1, Arch>(
                    Gradients<Causal>{}, grid, dim3(256), 0, args)(stream);
        };
        constexpr bool cooperate = BF16 && Replay && D == 128 && !Causal &&
                                   Arch::value == ck_tile::hcu_target_enum::gfx938;
        // Only the validation entry point receives the extra device argument.
        if(recomputed)
            return ck_tile::launch_kernel(
                s,
                ck_tile::make_kernel<256, 1, Arch>(
                    Prepare<Causal, cooperate>{}, rows, dim3(256), 0, args, recomputed),
                gradients,
                ck_tile::make_kernel<256, 1, Arch>(Finish{}, rows, dim3(256), 0, args));
        return ck_tile::launch_kernel(
            s,
            ck_tile::make_kernel<256, 1, Arch>(Prepare<Causal, cooperate>{}, rows, dim3(256), 0, args),
            gradients,
            ck_tile::make_kernel<256, 1, Arch>(Finish{}, rows, dim3(256), 0, args));
    }
};

} // namespace ck_tile::fmha_half
