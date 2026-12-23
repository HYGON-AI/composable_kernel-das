// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile::fmha_half {

// Bound register use for the D=128 replay kernel on gfx938.
template <typename Kernel, typename Args>
#if defined(__gfx938__) && __has_attribute(amdgpu_num_vgpr)
__attribute__((amdgpu_num_vgpr(192)))
#endif
__global__ __launch_bounds__(256, 1) void replay_gradients(Args a)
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
    static constexpr int N = D / 16;
    using Row = ck_tile::ext_vector_t<T, N>;

    struct Args
    {
        const T *q, *k, *v, *o, *dout;
        T *dq, *dk, *dv;
        const float* lse;
        float *delta, *scratch;
        const int *qs, *ks;
        int total_q, total_k;
        float scale;
        std::conditional_t<Replay, DropoutArgs, ck_tile::tuple<>> drop{};
    };

    template <typename V>
    CK_TILE_DEVICE static V load(const T* p)
    {
        V x;
        __builtin_memcpy(&x, p, sizeof(x));
        return x;
    }

    // Combine delta = dot(O, dO) and clearing the dQ accumulator. Both are
    // performed on every invocation, even when the workspace is reused.
    template <bool Finish>
    struct Rows
    {
        CK_TILE_DEVICE void operator()(Args a) const
        {
            const int i = blockIdx.x * 256 + threadIdx.x;
            constexpr int lanes = D / 4;
            const int row = i / lanes;
            if(row >= a.total_q)
                return;
            const size_t h = size_t(blockIdx.y) * a.total_q;
            const size_t offset = h * D + size_t(i) * 4;
            if constexpr(Finish)
            {
                Acc dq;
                __builtin_memcpy(&dq, a.scratch + offset, sizeof(dq));
                Vec result;
#pragma unroll
                for(int j = 0; j < 4; ++j)
                    result[j] = ck_tile::type_convert<T>(dq[j] * a.scale);
                __builtin_memcpy(a.dq + offset, &result, sizeof(result));
            }
            else
            {
                const Vec o  = load<Vec>(a.o + offset);
                const Vec dy = load<Vec>(a.dout + offset);
                __builtin_memset(a.scratch + offset, 0, sizeof(Acc));
                float dot = 0;
#pragma unroll
                for(int j = 0; j < 4; ++j)
                    dot += ck_tile::type_convert<float>(o[j]) * ck_tile::type_convert<float>(dy[j]);
#pragma unroll
                for(int j = lanes / 2; j > 0; j /= 2)
                    dot += __shfl_xor(dot, j, lanes);
                if(i % lanes == 0)
                    a.delta[h + row] = dot;
            }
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
            const float* lse = a.lse + hq;
            const float* delta = a.delta + hq;
            // Limit atomic writes to this sequence. The buffer descriptor
            // discards lanes outside the last partial tile.
            const auto dq =
                ck_tile::make_wave_buffer_resource(a.scratch + hq * D, nq * D * sizeof(float));
            constexpr int Z = N / 4;
            __shared__ Row x[16][17], y[16][17];
            __shared__ T ds[16][72];
            // Four waves consume the same Philox tile. Generate four tiles
            // together and share the results via the existing Q/dO barrier.
            __shared__ DropoutRng::Words tiles[Replay ? 4 : 1][64];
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
                        kt[r][t][j] = k[key_row * D + (wave * Z + t) * 16 + lane];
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
                    // The dS barrier in the previous iteration also releases x/y.
                    x[row][lane] = next_q;
                    y[row][lane] = next_do;
                    if constexpr(Replay)
                    {
                        if(base % 64 == 0)
                            tiles[wave][tid % 64] = rng.tile(base + wave * 16, first);
                    }
                    __syncthreads();
                    if(base + 16 < nq)
                    {
                        const int next = min(base + 16 + row, nq - 1) * D + lane * N;
                        next_q  = load<Row>(q + next);
                        next_do = load<Row>(dout + next);
                    }
                    Acc norm, dot;
                    if(base + 16 <= nq)
                    {
                        __builtin_memcpy(&norm, lse + base + group * 4, sizeof(Acc));
                        __builtin_memcpy(&dot, delta + base + group * 4, sizeof(Acc));
                    }
                    else
                    {
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                        {
                            const int idx = min(base + group * 4 + j, nq - 1);
                            norm[j] = lse[idx];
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
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        const int r = group * 4 + j;
                        const bool active = col < nk && base + r < nq && (!Causal || base + r >= col);
                        const float prob =
                            active ? exp2f((score[j] * a.scale - norm[j]) * 1.44269504f) : 0.f;
                        // Dropout scales P in dV and dP in the softmax derivative.
                        // Even a dropped key contributes -P * dot(O, dO) to dS.
                        float weight = prob;
                        if constexpr(Replay)
                        {
                            const float factor = random[j] <= a.drop.threshold ? a.drop.inv_keep : 0.f;
                            weight *= factor;
                            dp[j] *= factor;
                        }
                        p[j] = ck_tile::type_convert<T>(weight);
                        // A one-element softmax is constant. Avoid a spurious
                        // gradient from dot(dO, round(V / keep)) on these rows.
                        const bool singleton = nk == 1 || (Causal && base + r == 0);
                        const float grad = singleton ? 0.f : prob * (dp[j] - dot[j]);
                        deriv[j] = ck_tile::type_convert<T>(grad);
                        ds[r][16 * wave + lane] = deriv[j];
                    }
                    // The score permutation gives each lane four contiguous
                    // query rows, matching the vector loads of LSE and delta.
                    Row qt[4], dt[4];
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        qt[j] = x[group * 4 + j][lane];
                        dt[j] = y[group * 4 + j][lane];
                    }
                    __syncthreads();
#pragma unroll
                    for(int t = 0; t < N; ++t)
                    {
                        const Vec qv{qt[0][t], qt[1][t], qt[2][t], qt[3][t]};
                        const Vec dy{dt[0][t], dt[1][t], dt[2][t], dt[3][t]};
                        Mmac{}(dv[t], p, dy);
                        Mmac{}(dk[t], deriv, qv);
                    }
                    // Redistribute dS across waves so each wave accumulates
                    // one quarter of D before issuing a single dQ partial.
                    Acc partial[Z]{};
#pragma unroll
                    for(int r = 0; r < 4; ++r)
                    {
                        const Vec d = load<Vec>(&ds[lane][r * 16 + group * 4]);
#pragma unroll
                        for(int t = 0; t < Z; ++t)
                            Mmac{}(partial[t], kt[r][t], d);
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
                    sk[t] = ck_tile::type_convert<T>(dk[t][j] * a.scale);
                    sv[t] = ck_tile::type_convert<T>(dv[t][j]);
                }
                const size_t i = (hk + col) * D + (group + 4 * j) * N;
                __builtin_memcpy(a.dk + i, &sk, sizeof(sk));
                __builtin_memcpy(a.dv + i, &sv, sizeof(sv));
            }
        }
    };

    template <typename Arch, bool Causal, typename A>
    static float launch(const ck_tile::stream_config& s, const A& a)
    {
        Args args{static_cast<const T*>(a.q_ptr), static_cast<const T*>(a.k_ptr),
                  static_cast<const T*>(a.v_ptr), static_cast<const T*>(a.o_ptr),
                  static_cast<const T*>(a.do_ptr), static_cast<T*>(a.dq_ptr),
                  static_cast<T*>(a.dk_ptr), static_cast<T*>(a.dv_ptr),
                  static_cast<const float*>(a.lse_ptr), static_cast<float*>(a.d_ptr),
                  static_cast<float*>(a.workspace_ptr), static_cast<const int*>(a.seqstart_q_ptr),
                  static_cast<const int*>(a.seqstart_k_ptr), a.seqlen_q, a.seqlen_k, a.scale};
        if constexpr(Replay)
            args.drop = DropoutArgs::make(a);
        const dim3 rows((a.seqlen_q * (D / 4) + 255) / 256, a.nhead_q);
        const dim3 grid((a.max_seqlen_k + 63) / 64, a.nhead_q, a.batch);
        auto gradients = [=](const ck_tile::stream_config& stream) {
            if constexpr(Replay && D == 128 && Arch::value == ck_tile::hcu_target_enum::gfx938)
                replay_gradients<Gradients<Causal>><<<grid, 256, 0, stream.stream_id_>>>(args);
            else
                ck_tile::make_kernel<256, 1, Arch>(
                    Gradients<Causal>{}, grid, dim3(256), 0, args)(stream);
        };
        return ck_tile::launch_kernel(
            s,
            ck_tile::make_kernel<256, 1, Arch>(Rows<false>{}, rows, dim3(256), 0, args),
            gradients,
            ck_tile::make_kernel<256, 1, Arch>(Rows<true>{}, rows, dim3(256), 0, args));
    }
};

} // namespace ck_tile::fmha_half
