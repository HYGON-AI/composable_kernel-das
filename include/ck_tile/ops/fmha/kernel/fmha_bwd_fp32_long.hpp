// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/fmha/kernel/fmha_bwd_fp32_common.hpp"
#include <limits>

namespace ck_tile::fmha_fp32 {

// This kernel reads complete 64-token tiles. Keep tails and highly asymmetric
// attention on the general path. At D64 the extra score GEMMs pay off only
// while the original one-block-per-K-tile grid underfills the device.
template <int D, bool Gfx938, typename Arguments>
int long_tile_rows(const Arguments& a)
{
    const int sq = a.seqlen_q;
    const int sk = a.seqlen_k;
    if(sq < 128 || sk < 128 || sq % 64 != 0 || sk % 64 != 0 ||
       sq / 2 > sk || sk / 2 > sq)
        return 0;

    const auto heads = static_cast<int64_t>(a.batch) * a.nhead_q;
    const int length = sq > sk ? sq : sk;
    const bool causal = a.mask_type != static_cast<int>(GenericAttentionMaskEnum::NO_MASK) &&
                        a.window_size_left < 0 && a.window_size_right == 0;
    if constexpr(D == 64)
    {
        const int limit = causal ? 4096 : 2048;
        if(heads > limit / length)
            return 0;
    }

    // Smaller tiles expose more blocks. Causal tiles have uneven work and
    // benefit from this longer. Larger grids can reuse the loaded fragments
    // across two sets of 16 rows. The crossover differs by architecture.
    constexpr int full_limit   = Gfx938 ? 1536 : 640;
    constexpr int causal_limit = Gfx938 ? 2560 : 1024;
    return heads <= (causal ? causal_limit : full_limit) / length ? 16 : 32;
}

// Fixed-stride training. A lane reads and writes four adjacent D
// elements. Small grids still need the extra waves of the 64-column kernel.
template <int D, bool Gfx936, bool UseTF32, typename Arguments>
bool use_vector_bwd(const Arguments& a, bool causal)
{
    const int s = a.seqlen_q;
    if(s != a.seqlen_k || s < 64 || s % 64 != 0 || s > std::numeric_limits<int>::max() / D ||
       a.nhead_q != a.nhead_k ||
       a.stride_q != D || a.stride_k != D || a.stride_v != D || a.stride_do != D ||
       a.stride_dq != D || a.stride_dk != D || a.stride_dv != D ||
       (!causal && a.mask_type != static_cast<int>(GenericAttentionMaskEnum::NO_MASK)))
        return false;

    // The unmasked D128 inner loop uses byte offsets in buffer loads.
    if(D == 128 && !causal && s > std::numeric_limits<int>::max() / (D * 4))
        return false;

    const auto heads = static_cast<int64_t>(a.batch) * a.nhead_q;
    // Native TF32 reduces the cost of recomputing the scores. The vector
    // path avoids the extra reduction on gfx938, including causal D64.
    if constexpr(UseTF32)
        return heads >= (D == 64 && causal && s == 128 ? 32 : 8);
    if constexpr(Gfx936)
    {
        // A single wave handles D64. Causal blocks with few heads leave
        // too little parallel work on longer sequences.
        return heads >= (D == 64 && causal && s > 64 ? 32 : 8);
    }
    if(s == 64)
        return heads >= 8;
    if constexpr(D == 64)
    {
        if(causal)
            return heads >= (s >= 512 ? 8 : 32);
        return heads >= 8 && heads > 4095 / s;
    }
    return heads >= 8 && heads > 2047 / s;
}

// The vector path consumes whole 64-row tiles. A subgroup reads one row
// of O and dO in contiguous groups of four, then reduces within the wave.
template <int D>
struct RowDot
{
    using Vec = ck_tile::ext_vector_t<float, 4>;
    using Matrix = BackwardArgs::Matrix<const float>;
    using Output = BackwardArgs::Matrix<float>;
    static constexpr int Width   = D / 4;
    static constexpr int Threads = 256;
    static constexpr int Rows    = Threads / Width;
    static_assert(64 % Rows == 0);

    CK_TILE_DEVICE void operator()(Matrix o, Matrix dout, Output delta) const
    {
        const int h    = blockIdx.y;
        const int lane = threadIdx.x % Width;
        const int row  = blockIdx.x * Rows + threadIdx.x / Width;
        const auto* x  = o.data(h) + static_cast<size_t>(row) * o.row;
        const auto* y  = dout.data(h) + row * D;
        Vec a, b;
        __builtin_memcpy(&a, x + lane * 4, sizeof(Vec));
        __builtin_memcpy(&b, y + lane * 4, sizeof(Vec));
        float dot = 0;
#pragma unroll
        for(int k = 0; k < 4; ++k)
            dot += a[k] * b[k];
#pragma unroll
        for(int step = Width / 2; step > 0; step /= 2)
            dot += __shfl_xor(dot, step, Width);
        if(lane == 0)
            delta.data(h)[row] = dot;
    }
    template <typename Arch, typename Arguments>
    static auto make(const Arguments& a)
    {
        const Matrix o{static_cast<const float*>(a.o_ptr), a.stride_o,
                       a.nhead_stride_o, a.batch_stride_o};
        const Matrix dout{static_cast<const float*>(a.do_ptr), a.stride_do,
                          a.nhead_stride_do, a.batch_stride_do};
        const Output delta{static_cast<float*>(a.d_ptr), 1,
                           a.nhead_stride_lsed, a.batch_stride_lsed};
        const dim3 grid(a.seqlen_q / Rows, a.nhead_q, a.batch);
        return ck_tile::make_kernel<Threads, 1, Arch>(RowDot{}, grid, dim3(Threads), 0, o, dout, delta);
    }
};

// Causal dS stores only the lower triangle of 32x32 tiles, including the
// full diagonal. Use the same element count on the host and device.
CK_TILE_HOST_DEVICE constexpr size_t ds_head_size(size_t s, bool causal)
{
    return causal ? s * (s + 32) / 2 : s * s;
}

// A pass stores score gradients for B * (H / passes) heads. Prefer
// fewer launches, but avoid small grids when the dS budget is tight. The
// original S / D passes always fit the standard [B,H,S,D] dQ scratch.
template <bool Gfx936, bool UseTF32, int D>
int head_passes(int batch, int h, int s, size_t ds_budget, bool causal)
{
    // On gfx938 the packed triangle also pays off for long FP32 D128
    // sequences. Keep shorter FP32 sequences on the vector path.
    if(batch <= 0 || h <= 0 || (causal && (Gfx936 || (!UseTF32 && (D != 128 || s != 2048)))))
        return 0;
    const size_t heads = static_cast<size_t>(batch) * h;
    if constexpr(D == 64)
    {
        if(Gfx936 || (!causal && s < 512))
            return 0;
        // At S=128 the packed triangle has 80 entries per row on average,
        // more than the 64 dQ slots. Keep the vector fallback on a tight budget.
        if(s == 128 && heads > ds_budget / (ds_head_size(s, causal) * sizeof(float)))
            return 0;
    }
    if(s == 128)
        return heads >= (UseTF32 ? 32 : 64) ? 1 : 0;
    if(s == 256)
        return !causal && heads >= 128 && h % 2 == 0 ? 2 : 0;
    if(s != 512 && s != 1024 && s != 2048)
        return 0;

    const int original = s / D;
    // At S=512 even eight heads suffice for TF32 on gfx936 and for
    // causal D64 on gfx938. Other paths need a larger grid.
    const bool small_grid   = UseTF32 && (Gfx936 || (D == 64 && causal));
    const size_t min_heads  = s == 512 && !small_grid ? 32 : 8;
    const size_t max_heads  = ds_budget / (ds_head_size(s, causal) * sizeof(float));
    for(int passes = 1; passes < original && heads / passes >= min_heads; passes *= 2)
        if(h % passes == 0 && heads / passes <= max_heads)
            return passes;
    // With a tight scratch budget, the D64 FP32 vector kernel avoids
    // launching many small grids to process one head at a time.
    if constexpr(D == 64 && !UseTF32)
        return 0;
    const size_t fallback_heads = causal ? 128 : (Gfx936 ? 192 : 96);
    return heads >= fallback_heads && h % original == 0 ? original : 0;
}

struct HeadSchedule
{
    int passes, heads, last_heads, batches;
};

// At S=2048 nine heads yield 576 blocks, exactly eight per CU on gfx938.
// Keep the original scratch size and avoid a short final grid by combining
// the tail with the preceding pass whenever both fit in the same buffer.
template <typename Arguments>
HeadSchedule dense_head_schedule(const Arguments& a, HeadSchedule regular)
{
    const auto total = static_cast<int64_t>(a.batch) * a.nhead_q;
    if(a.seqlen_q != 2048 || total < 18 || total > std::numeric_limits<int>::max())
        return regular;

    // With grid.z=1, a flat head index must address the same data as (B,H).
    const auto flat = [&](int batch, int head) {
        return batch == static_cast<int64_t>(head) * a.nhead_q;
    };
    if(a.batch > 1 &&
       (!flat(a.batch_stride_q, a.nhead_stride_q) || !flat(a.batch_stride_k, a.nhead_stride_k) ||
        !flat(a.batch_stride_v, a.nhead_stride_v) || !flat(a.batch_stride_do, a.nhead_stride_do) ||
        !flat(a.batch_stride_dq, a.nhead_stride_dq) || !flat(a.batch_stride_dk, a.nhead_stride_dk) ||
        !flat(a.batch_stride_dv, a.nhead_stride_dv) || !flat(a.batch_stride_lsed, a.nhead_stride_lsed)))
        return regular;

    constexpr int step = 9;
    const int capacity = regular.batches * regular.heads;
    if(capacity < step)
        return regular;
    const int limit = capacity < 16 ? capacity : 16;
    const int full  = (static_cast<int>(total) - limit + step - 1) / step;
    const int tail  = static_cast<int>(total) - full * step;
    if(tail < 8)
        return regular;
    return {full + 1, step, tail, 1};
}

// Group eight adjacent keys together so the KV stores and the four-wide
// loads in dQ both access neighboring values. The maximum S here is 2048.
template <bool Causal>
CK_TILE_DEVICE int ds_offset(int q, int k, int s)
{
    if constexpr(Causal)
    {
        // Previous query tiles occupy tile*(tile+32)/2 entries. Within
        // this query tile each eight-key group occupies 32*8 entries.
        const int tile = q / 32 * 32;
        return tile * (tile + 32) / 2 + (k / 8) * 32 * 8 + (q % 32) * 8 + k % 8;
    }
    return (k / 8) * s * 8 + q * 8 + k % 8;
}

template <int D, int Rows, bool Vectorized = false, bool Causal = false, bool UseTF32 = false>
struct LongBackward
{
    static_assert(D == 64 || D == 128);
    static_assert(Rows == 16 || Rows == 32);
    static_assert(!Vectorized || Rows == 32);
    using Mmac = ck_tile::WarpGemmAttributeMmacF32<UseTF32>;
    using Pair = typename Mmac::AVecType;
    using Acc  = typename Mmac::CVecType;
    using Vec  = ck_tile::ext_vector_t<float, 4>;
    using Offset = std::conditional_t<Vectorized, int, size_t>;
    static constexpr int N = Vectorized ? D / 4 : 64;
    static constexpr int Threads = 4 * N;
    static constexpr bool RegisterTile = Vectorized && D == 64;
    static constexpr int Fragments = Rows / 16;
    static constexpr int GradUnroll = D == 128 && Rows == 32 ? 4 : 8;

    // Padding spreads the row accesses across LDS banks.
    struct Storage
    {
        float ds[Rows][N + 2];
        float p[Rows][N + 2];
    };

    CK_TILE_DEVICE static Vec load4(const float* ptr)
    {
        Vec v;
        __builtin_memcpy(&v, ptr, sizeof(v));
        return v;
    }

    // One descriptor per wave avoids recomputing 64-bit addresses in
    // the reduction loop. The stride-based and causal paths keep load4.
    static constexpr bool Buffered = Vectorized && D == 128 && !Causal;
    using Source = std::conditional_t<Buffered, ck_tile::int32x4_t, const float*>;

    CK_TILE_DEVICE static Source source(const float* ptr)
    {
        if constexpr(Buffered)
            return ck_tile::make_wave_buffer_resource(ptr);
        else
            return ptr;
    }

    CK_TILE_DEVICE static Vec read4(Source src, Offset offset)
    {
        if constexpr(Buffered)
            return ck_tile::llvm_amdgcn_raw_buffer_load_fp32x4(src, offset * 4, 0, 0);
        else
            return load4(src + offset);
    }

    // A 16x16x8 MMAC consumes two rows per lane. Load four adjacent
    // dimensions from both rows, then reuse them across both row fragments.
    struct GradInputs
    {
        Vec y0, y1, v0, v1;

        template <bool Query>
        CK_TILE_DEVICE void load(Source y, Source v, int offset)
        {
            // D64 keeps MMAC columns group + 4*j in registers. Pair
            // consecutive j values with rows four apart in the other operand.
            constexpr int delta = RegisterTile ? 4 * D : D;
            y0 = read4(y, offset);
            y1 = read4(y, offset + delta);
            if constexpr(!Query)
            {
                v0 = read4(v, offset);
                v1 = read4(v, offset + delta);
            }
        }
    };

    // Q blocks compute dQ = dS K. KV blocks compute dK = dS^T Q and
    // dV = P^T dO, with the transposed scores recomputed in those blocks.
    // Each block owns its output rows across all reduction tiles.
    template <bool Query>
    CK_TILE_DEVICE static void run(const BackwardArgs& a, Storage& lds, int base)
    {
        const int h     = blockIdx.y;
        const int hk    = h / a.ratio;
        const int wave  = threadIdx.x / 64;
        const int lane  = threadIdx.x % 16;
        const int group = threadIdx.x % 64 / 16;
        const auto x    = Query ? a.q : a.k;
        const auto u    = Query ? a.dout : a.v;
        const auto y    = Query ? a.k : a.q;
        const auto v    = Query ? a.v : a.dout;
        const auto* xp  = x.data(Query ? h : hk);
        const auto* up  = u.data(Query ? h : hk);
        const auto* yp  = y.data(Query ? hk : h);
        const auto* vp  = v.data(Query ? hk : h);
        const auto* lse = a.lse.data(h);
        const auto* dot = a.delta.data(h);

        const auto ys = source(yp);
        const auto vs = source(vp);
        const int sx = Vectorized ? D : x.row;
        const int su = Vectorized ? D : u.row;
        const int sy = Vectorized ? D : y.row;
        const int sv = Vectorized ? D : v.row;

        // Keep the stationary operand outside the reduction loop. Each
        // 16-wide fragment feeds two 16x16x8 MMACs in the same K order on
        // both operands. The four lanes along K each load four FP32 values.
        Vec fixed_x[Fragments][D / 16], fixed_u[Fragments][D / 16];
#pragma unroll
        for(int r = 0; r < Fragments; ++r)
        {
            const Offset row = base + 16 * r + lane;
#pragma unroll
            for(int k = 0; k < D / 16; ++k)
            {
                const int i = 16 * k + 4 * group;
                fixed_x[r][k] = load4(xp + row * sx + i);
                fixed_u[r][k] = load4(up + row * su + i);
            }
        }

        int first, last;
        if constexpr(Vectorized)
        {
            // Equal lengths and N dividing Rows make the diagonal tile exact.
            first = Causal && !Query ? base : 0;
            last  = Causal && Query ? base + Rows : (Query ? a.sk : a.sq);
        }
        else
        {
            const auto range = Query
                ? a.mask.GetTileRangeAlongX(base, ck_tile::number<Rows>{}, ck_tile::number<N>{})
                : a.mask.GetTileRangeAlongY(base, ck_tile::number<N>{}, ck_tile::number<Rows>{});
            first = range[ck_tile::number<0>{}];
            last  = range[ck_tile::number<1>{}];
        }
        Acc grad[Fragments][D / N]{}, grad_v[Fragments][D / N]{};
        for(int start = first; start < last; start += N)
        {
            // Transposed scores in the KV blocks use the same four query
            // statistics for both 16-row fragments. Start those reads early.
            constexpr bool Prefetch = Vectorized && !Query && D == 128;
            Vec norm{}, delta{};
            if constexpr(Prefetch)
            {
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const int q = start + wave * 16 + (Buffered ? 4 * group + j : group + 4 * j);
                    norm[j]     = lse[q];
                    delta[j]    = dot[q];
                }
            }
            // Transpose the 4 x 4 lane index for contiguous per-lane
            // normalization loads. Undo the permutation on the MMAC output.
            const int column = Buffered ? lane % 4 * 4 + lane / 4 : lane;
            const Offset col = start + wave * 16 + column;
            Acc score[Fragments]{}, dp[Fragments]{};
            // D64 can overlap both vector loads with QK and dO V. D128 loads
            // on demand to avoid spilling the larger register tile.
            GradInputs prefetched[N / 8]{};
            if constexpr(RegisterTile)
            {
#pragma unroll
                for(int k = 0; k < N; k += 8)
                {
                    const int offset = (start + k + group) * D + lane * 4;
                    prefetched[k / 8].template load<Query>(ys, vs, offset);
                }
            }
#pragma unroll
            for(int k = 0; k < D / 16; ++k)
            {
                const int i = 16 * k + 4 * group;
                const Vec b = Buffered ? read4(ys, col * sy + i) : load4(yp + col * sy + i);
                const Vec c = Buffered ? read4(vs, col * sv + i) : load4(vp + col * sv + i);
#pragma unroll
                for(int j = 0; j < 4; j += 2)
                {
#pragma unroll
                    for(int r = 0; r < Fragments; ++r)
                    {
                        const Vec q = fixed_x[r][k];
                        const Vec o = fixed_u[r][k];
                        Mmac{}(score[r], Pair{q[j], q[j + 1]}, Pair{b[j], b[j + 1]});
                        Mmac{}(dp[r], Pair{o[j], o[j + 1]}, Pair{c[j], c[j + 1]});
                    }
                }
            }

            Acc local_p[Fragments]{}, local_ds[Fragments]{};
            // Finish consuming the previous tile before overwriting it.
            if constexpr(!RegisterTile)
                __syncthreads();
#pragma unroll
            for(int r = 0; r < Fragments; ++r)
            {
                const int m = lane + 16 * r;
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const int n = wave * 16 + (Buffered ? 4 * group + j : group + 4 * j);
                    const int iq = Query ? base + m : start + n;
                    const int ik = Query ? start + n : base + m;
                    if constexpr(Vectorized)
                    {
                        const float row_lse = Prefetch ? norm[j] : lse[iq];
                        const float row_dot = Prefetch ? delta[j] : dot[iq];
                        const float logp = Causal && iq < ik ? -__builtin_inff()
                                                             : score[r][j] * a.scale - row_lse;
                        const float prob = __expf(logp);
                        const float ds   = ds_weight<UseTF32>(prob, dp[r][j] - row_dot, a.scale);
                        if constexpr(RegisterTile)
                        {
                            local_ds[r][j] = ds;
                            if constexpr(!Query)
                                local_p[r][j] = prob;
                        }
                        else
                        {
                            lds.ds[m][n] = ds;
                            if constexpr(!Query)
                                lds.p[m][n] = prob;
                        }
                    }
                    else
                    {
                        const bool valid = !a.mask.IsOutOfBound(iq, ik);
                        const float prob = valid ? expf(score[r][j] * a.scale - lse[iq]) : 0.f;
                        lds.ds[m][n] = valid ? ds_weight<UseTF32>(prob, dp[r][j] - dot[iq], a.scale) : 0.f;
                        if constexpr(!Query)
                            lds.p[m][n] = prob;
                    }
                }
            }
            if constexpr(!RegisterTile)
                __syncthreads();

            if constexpr(Vectorized)
            {
#if defined(__gfx936__)
                constexpr int VectorUnroll = Buffered ? 4 : 2;
#else
                constexpr int VectorUnroll = 2;
#endif
#pragma unroll VectorUnroll
                for(int k = 0; k < N; k += 8)
                {
                    const int i = k + 2 * group;
                    GradInputs inputs;
                    if constexpr(D == 64)
                        inputs = prefetched[k / 8];
                    else
                        inputs.template load<Query>(ys, vs, (start + i) * D + (wave * 16 + lane) * 4);
#pragma unroll
                    for(int r = 0; r < Fragments; ++r)
                    {
                        const int m = lane + 16 * r;
                        // One wave owns the entire D64 tile. Its register
                        // pairs are (0,1) and (2,3) for k = 0 and 8.
                        const int j = k / 4;
                        const Pair ds = RegisterTile ? Pair{local_ds[r][j], local_ds[r][j + 1]}
                                                     : Pair{lds.ds[m][i], lds.ds[m][i + 1]};
#pragma unroll
                        for(int t = 0; t < 4; ++t)
                        {
                            Mmac{}(grad[r][t], ds, Pair{inputs.y0[t], inputs.y1[t]});
                            if constexpr(!Query)
                            {
                                const Pair p = RegisterTile ? Pair{local_p[r][j], local_p[r][j + 1]}
                                                            : Pair{lds.p[m][i], lds.p[m][i + 1]};
                                Mmac{}(grad_v[r][t], p, Pair{inputs.v0[t], inputs.v1[t]});
                            }
                        }
                    }
                }
            }
            else
            {
#pragma unroll
                for(int t = 0; t < D / N; ++t)
                {
                    const int d = t * N + 16 * wave + lane;
                    // Reuse each load across both 16-row fragments. At D128
                    // with 32 rows, fully unrolling spills the live operands.
#pragma unroll GradUnroll
                    for(int k = 0; k < N; k += 8)
                    {
                        const int i = k + 2 * group;
                        const size_t s = start + i;
#pragma unroll
                        for(int r = 0; r < Fragments; ++r)
                        {
                            const int m = lane + 16 * r;
                            Mmac{}(grad[r][t],
                                   Pair{lds.ds[m][i], lds.ds[m][i + 1]},
                                   Pair{yp[s * y.row + d], yp[(s + 1) * y.row + d]});
                            if constexpr(!Query)
                                Mmac{}(grad_v[r][t],
                                       Pair{lds.p[m][i], lds.p[m][i + 1]},
                                       Pair{vp[s * v.row + d], vp[(s + 1) * v.row + d]});
                        }
                    }
                }
            }
        }

        // An empty range writes zero. GQA retains one dK/dV partial per
        // query head, just as in the general backward kernel.
#pragma unroll
        for(int r = 0; r < Fragments; ++r)
        {
            const Offset row = base + 16 * r + lane;
            if constexpr(Vectorized)
            {
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const int offset = row * D + (wave * 16 + group + 4 * j) * 4;
                    Vec values, values_v;
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                    {
                        values[t] = qk_gradient<UseTF32>(grad[r][t][j], a.scale);
                        if constexpr(!Query)
                            values_v[t] = grad_v[r][t][j];
                    }
                    if constexpr(Query)
                        __builtin_memcpy(a.dq.data(h) + offset, &values, sizeof(Vec));
                    else
                    {
                        __builtin_memcpy(a.dk.data(h) + offset, &values, sizeof(Vec));
                        __builtin_memcpy(a.dv.data(h) + offset, &values_v, sizeof(Vec));
                    }
                }
            }
            else
            {
#pragma unroll
                for(int t = 0; t < D / N; ++t)
                {
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        const int d = t * N + wave * 16 + group + 4 * j;
                        if constexpr(Query)
                            a.dq.data(h)[row * a.dq.row + d] = qk_gradient<UseTF32>(grad[r][t][j], a.scale);
                        else
                        {
                            a.dk.data(h)[row * a.dk.row + d] = qk_gradient<UseTF32>(grad[r][t][j], a.scale);
                            a.dv.data(h)[row * a.dv.row + d] = grad_v[r][t][j];
                        }
                    }
                }
            }
        }
    }

    CK_TILE_DEVICE void operator()(BackwardArgs a) const
    {
        __shared__ Storage lds;
        const int block = blockIdx.x;
        // Issue the more expensive KV blocks first on the equal-length path.
        const int first = Vectorized ? a.sk / Rows : a.sq / Rows;
        if(block < first)
            run<!Vectorized>(a, lds, block * Rows);
        else
            run<Vectorized>(a, lds, (block - first) * Rows);
    }

    template <typename Arch, typename Arguments>
    static auto make(const Arguments& a)
    {
        const int blocks = a.seqlen_q / Rows + a.seqlen_k / Rows;
        return ck_tile::make_kernel<Threads, 1, Arch>(
            LongBackward{}, dim3(blocks, a.nhead_q, a.batch), dim3(Threads), 0, BackwardArgs::make(a));
    }
};

// Each pass computes dK and dV for a group of heads, then consumes the
// saved dS for dQ. No atomics or reads of a previous dQ are needed.
template <bool UseTF32, bool Causal = false, int D = 128>
struct HeadBackward
{
    using Tile = LongBackward<128, 32, true, false>;
    using Vec  = Tile::Vec;
    using Pair = Tile::Pair;
    using Acc  = Tile::Acc;
    using Mmac = ck_tile::WarpGemmAttributeMmacF32<UseTF32>;
    static_assert(D == 128 || (D == 64 && (UseTF32 || !Causal)));

    CK_TILE_DEVICE static float* scores(float* workspace, int s)
    {
        const size_t head = static_cast<size_t>(blockIdx.z) * (Causal ? gridDim.x : gridDim.y) +
                            (Causal ? blockIdx.x : blockIdx.y);
        return workspace + head * ds_head_size(s, Causal);
    }

    // Wave 0 keeps K and computes P, then dV = P^T dO. Wave 1 keeps V
    // and computes dP, then dK = dS^T Q. Wave 0 sends P to wave 1.
    // Alternating LDS slots let the next tile start before both waves have
    // finished reading this tile. The barrier on the next slot protects reuse.
    template <bool ScalarOffsets, int Parts = 1, bool Dense2048 = false, bool Prefetch = false>
    struct KV
    {
        static_assert(Parts == 1 || (D == 128 && Parts == 2 && !Causal));
        static_assert(!Dense2048 || (!UseTF32 && !Causal && D == 128 && Parts == 1));
        static_assert(!Prefetch || (!UseTF32 && !Causal && D == 128 && Parts == 1 && !Dense2048));
        // One TF32 wave pair on gfx938 can share Q/dO via LDS and avoid
        // issuing a second set of global loads for P and dP.
        static constexpr bool Reuse = UseTF32 && ScalarOffsets && Parts == 1;
        // Only the small FP32 grid at S=1024 uses two 512-query reductions.
        // TF32 also uses two parts, with a runtime sequence length.
        static constexpr bool Split1024 = !UseTF32 && Parts == 2;

        CK_TILE_DEVICE static Vec read(Tile::Source src, int offset, int start)
        {
            if constexpr(ScalarOffsets)
                return ck_tile::llvm_amdgcn_raw_buffer_load_fp32x4(src, offset * 4, start * D * 4, 0);
            else
                return Tile::read4(src, start * D + offset);
        }

        CK_TILE_DEVICE void operator()(BackwardArgs a, float* workspace, int first_head) const
        {
            __shared__ Vec prob[Parts][2][2][64];
            [[maybe_unused]] __shared__ Vec inputs[2][16][D / 4 + 1];
            const int part   = Parts == 1 ? 0 : __builtin_amdgcn_readfirstlane(threadIdx.x / 128);
            const int wave   = Split1024 ? __builtin_amdgcn_readfirstlane(threadIdx.x / 64 % 2)
                               : Reuse   ? __builtin_amdgcn_readfirstlane(threadIdx.x / 64)
                                         : threadIdx.x / 64 % 2;
            const int lane   = threadIdx.x % 16;
            const int group  = threadIdx.x % 64 / 16;
            const int row    = (Causal ? blockIdx.y : blockIdx.x) * 32 + lane;
            const int h      = first_head + (Causal ? blockIdx.x : blockIdx.y);
            const auto* x    = wave == 0 ? a.k.data(h) : a.v.data(h);
            const auto y     = Tile::source(wave == 0 ? a.q.data(h) : a.dout.data(h));
            const auto z     = Tile::source(wave == 0 ? a.dout.data(h) : a.q.data(h));
            const auto stats = Tile::source(wave == 0 ? a.lse.data(h) : a.delta.data(h));
            const int sq     = Split1024 ? 1024 : a.sq;
            const auto ds    = Tile::source(scores(workspace, sq));
            Vec fixed[2][D / 16];
#pragma unroll
            for(int r = 0; r < 2; ++r)
#pragma unroll
                for(int k = 0; k < D / 16; ++k)
                    fixed[r][k] = Tile::load4(x + (row + 16 * r) * D + k * 16 + 4 * group);

            Acc grad[2][D / 16]{};
            const int length = sq / Parts;
            // The first visible query for this block is its first key.
            const int first = Causal ? blockIdx.y * 32 : part * length;
            const int end   = Dense2048 ? 2048 : (part + 1) * length;

            // Wave 0 loads dO and wave 1 loads Q in the layout used by
            // dV and dK. Adjacent lanes read consecutive float4s. Retain
            // those fragments and let the other wave read them from LDS
            // in score order, overlapping the next tile with both GEMMs.
            struct Inputs
            {
                Vec grad[D / 64][4];
                Vec norm;
            };
            auto prefetch = [&](int start) {
                Inputs data{};
#pragma unroll
                for(int j = 0; j < 4; ++j)
                    data.norm[j] = ck_tile::llvm_amdgcn_raw_buffer_load_fp32(
                        stats, (group + 4 * j) * 4, start * 4, 0);
#pragma unroll
                for(int t = 0; t < D / 64; ++t)
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                        data.grad[t][j] = read(z, (group + 4 * j) * D + t * 64 + lane * 4, start);
                return data;
            };
            Inputs next{};
            if constexpr(Reuse)
                next = prefetch(first);
            // The fixed length allows the compiler to unroll without a tail.
            constexpr int Unroll = Dense2048 ? 8 : (Split1024 ? 4 : 1);
#pragma unroll Unroll
            for(int start = first; start < end; start += 16)
            {
                const Inputs current = next;
                if constexpr(Reuse)
                {
#pragma unroll
                    for(int t = 0; t < D / 64; ++t)
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                            inputs[wave][group + 4 * j][t * 16 + lane] = current.grad[t][j];
                    __syncthreads();
                    if(start + 16 < end)
                        next = prefetch(start + 16);
                    __builtin_amdgcn_sched_barrier(0);
                }
                // On gfx938 keep score and gradient loads on opposite sides
                // of the score GEMM. Overlap gradient reads with softmax.
                Vec next_y[D / 16], next_z[D / 64][4];
                if constexpr(Prefetch)
                {
#pragma unroll
                    for(int k = 0; k < D / 16; ++k)
                        next_y[k] = read(y, lane * D + group * 4 + k * 16, start);
                    __builtin_amdgcn_sched_barrier(0);
                }
                const int slot = start / 16 % 2;
                Acc score[2]{};
                Vec norm = current.norm;
                if constexpr(!Reuse)
                {
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        const int q = group + 4 * j;
                        norm[j] = ScalarOffsets
                                      ? ck_tile::llvm_amdgcn_raw_buffer_load_fp32(stats, q * 4, start * 4, 0)
                                      : ck_tile::llvm_amdgcn_raw_buffer_load_fp32(stats, (start + q) * 4, 0, 0);
                    }
                }
#pragma unroll
                for(int k = 0; k < D / 16; ++k)
                {
                    const Vec b = Reuse      ? inputs[1 - wave][lane][group + k * 4]
                                  : Prefetch ? next_y[k]
                                             : read(y, lane * D + group * 4 + k * 16, start);
#pragma unroll
                    for(int j = 0; j < 4; j += 2)
#pragma unroll
                        for(int r = 0; r < 2; ++r)
                        {
                            const Vec f = fixed[r][k];
                            Mmac{}(score[r], Pair{f[j], f[j + 1]}, Pair{b[j], b[j + 1]});
                        }
                }
                if constexpr(Prefetch)
                {
#pragma unroll
                    for(int t = 0; t < D / 64; ++t)
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                            next_z[t][j] = read(z, (group + 4 * j) * D + t * 64 + lane * 4, start);
                    __builtin_amdgcn_sched_barrier(0);
                }
                if(wave == 0)
                {
#pragma unroll
                    for(int r = 0; r < 2; ++r)
                    {
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                            score[r][j] = Causal && start + group + 4 * j < row + 16 * r
                                              ? 0.f
                                              : __expf(score[r][j] * a.scale - norm[j]);
                    }
                }
                else
                {
#pragma unroll
                    for(int r = 0; r < 2; ++r)
                        score[r] -= norm;
                }
#pragma unroll
                for(int r = 0; r < 2; ++r)
                    if(wave == 0)
                        prob[part][slot][r][threadIdx.x % 64] = score[r];
                __syncthreads();
                Vec weight[2];
                if(wave == 1)
                {
#pragma unroll
                    for(int r = 0; r < 2; ++r)
                        weight[r] = prob[part][slot][r][threadIdx.x % 64];
#pragma unroll
                    for(int r = 0; r < 2; ++r)
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                        {
                            weight[r][j] = ds_weight<UseTF32>(weight[r][j], score[r][j], a.scale);
                            // Dense dS advances eight elements per query row. Keep
                            // that wave-uniform byte offset in a scalar register.
                            const int q = (Dense2048 ? 0 : start) + group + 4 * j;
                            const int off = ds_offset<Causal>(q, row + 16 * r, sq);
                            ck_tile::llvm_amdgcn_raw_buffer_store_fp32(
                                weight[r][j], ds, off * 4, Dense2048 ? start * 8 * 4 : 0, 0);
                        }
                }
                else
                {
                    weight[0] = score[0];
                    weight[1] = score[1];
                }
                // The four coefficients in each lane correspond to query
                // rows group + 4*j. Pair them with the matching rows of dO or Q.
#pragma unroll
                for(int t = 0; t < D / 64; ++t)
#pragma unroll
                    for(int j = 0; j < 4; j += 2)
                    {
                        const int off = (group + 4 * j) * D + t * 64 + lane * 4;
                        const Vec b0 = Reuse      ? current.grad[t][j]
                                       : Prefetch ? next_z[t][j]
                                                  : read(z, off, start);
                        const Vec b1 = Reuse      ? current.grad[t][j + 1]
                                       : Prefetch ? next_z[t][j + 1]
                                                  : read(z, off + 4 * D, start);
#pragma unroll
                        for(int r = 0; r < 2; ++r)
                        {
                            const Pair w{weight[r][j], weight[r][j + 1]};
#pragma unroll
                            for(int d = 0; d < 4; ++d)
                                Mmac{}(grad[r][t * 4 + d], w, Pair{b0[d], b1[d]});
                        }
                    }
            }
            // A small grid can split the query reduction across two wave pairs.
            // Merge four vectors at a time so the reduction uses only 8 KiB.
            if constexpr(Parts == 2)
            {
                __shared__ Vec partial[2][4][64];
#pragma unroll
                for(int i = 0; i < 16; i += 4)
                {
                    __syncthreads();
                    if(part == 1)
                    {
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                            partial[wave][j][threadIdx.x % 64] = grad[i / 8][i % 8 + j];
                    }
                    __syncthreads();
                    if(part == 0)
                    {
#pragma unroll
                        for(int j = 0; j < 4; ++j)
                            grad[i / 8][i % 8 + j] += partial[wave][j][threadIdx.x % 64];
                    }
                }
                if(part != 0)
                    return;
            }
            float* out = wave == 0 ? a.dv.data(h) : a.dk.data(h);
#pragma unroll
            for(int r = 0; r < 2; ++r)
#pragma unroll
                for(int t = 0; t < D / 64; ++t)
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        Vec value;
#pragma unroll
                        for(int d = 0; d < 4; ++d)
                            value[d] = qk_gradient<UseTF32>(grad[r][4 * t + d][j],
                                                            wave == 0 ? 1.f : a.scale);
                        const int off = (row + 16 * r) * D + 64 * t + 4 * group + 16 * j;
                        __builtin_memcpy(out + off, &value, sizeof(value));
                    }
        }
    };

    // Small tiles can split the output columns between two waves or blocks.
    // One wave covering D=128 reuses the same dS tile for both halves.
    template <int Threads = 128, int Rows = 32, int Columns = 64>
    struct Q
    {
        static_assert(Columns == 64 || (Columns == D && Threads == 64));
        static constexpr int Fragments = Rows / 16;
        static constexpr int Halves    = Columns / 64;
        static constexpr bool Split    = Threads == 64 && Columns < D;
        // At S=1024 the 32-row split kernel walks all query tiles in a
        // column half together so adjacent blocks can reuse the same K.
        static constexpr bool Split1024 = Split && Rows == 32;

        CK_TILE_DEVICE void operator()(BackwardArgs a, float* workspace, int first_head) const
        {
            const int lane  = threadIdx.x % 16;
            const int group = threadIdx.x / 16 % 4;
            const int wave  = Split1024 ? blockIdx.x / 32 : (Split ? blockIdx.x % 2 : threadIdx.x / 64);
            const int h     = first_head + (Causal ? blockIdx.x : blockIdx.y);
            const int tile  = Causal      ? gridDim.y - 1 - blockIdx.y
                              : Split1024 ? blockIdx.x % 32
                                          : (Split ? blockIdx.x / 2 : blockIdx.x);
            const int row   = tile * Rows + lane;
            const auto k    = Tile::source(a.k.data(h));
            const auto ds   = Tile::source(scores(workspace, a.sq));
            float* dq       = a.dq.data(h);
            Acc grad[Fragments][4 * Halves]{};
            // Issue the next buffer reads before consuming the current tile.
            // Each step covers 16 keys, so its dS offset is a scalar multiple
            // of S (32 in a causal tile). All supported S are multiples of 32.
            struct TileData
            {
                Vec coeffs[Fragments];
                Vec b[Halves][4];
            };
            auto load = [&](int i) {
                TileData t;
                const int col = group * 4;
                const int off = col * D + (wave * 16 + lane) * 4;
#pragma unroll
                for(int r = 0; r < Fragments; ++r)
                    t.coeffs[r] = ck_tile::llvm_amdgcn_raw_buffer_load_fp32x4(
                        ds, ds_offset<Causal>(row + 16 * r, col, a.sq) * 4,
                        i * (Causal ? 32 : a.sq) * 4, 0);
#pragma unroll
                for(int j = 0; j < 4; ++j)
#pragma unroll
                    for(int w = 0; w < Halves; ++w)
                        t.b[w][j] = ck_tile::llvm_amdgcn_raw_buffer_load_fp32x4(
                            k, (off + 64 * w) * 4, (i + j) * D * 4, 0);
                return t;
            };
            auto consume = [&](const TileData& data) {
#pragma unroll
                for(int j = 0; j < 4; j += 2)
#pragma unroll
                    for(int w = 0; w < Halves; ++w)
                    {
                        const Vec b0 = data.b[w][j];
                        const Vec b1 = data.b[w][j + 1];
#pragma unroll
                        for(int r = 0; r < Fragments; ++r)
                        {
                            const Pair coeff{data.coeffs[r][j], data.coeffs[r][j + 1]};
#pragma unroll
                            for(int t = 0; t < 4; ++t)
                                Mmac{}(grad[r][4 * w + t], coeff, Pair{b0[t], b1[t]});
                        }
                    }
            };
            // KV writes only the lower triangle of 32x32 tiles in causal
            // mode. Stop at the diagonal to avoid stale scratch from prior heads.
            static_assert(!Causal || (Rows == 32 && !Split));
            const int end = Causal ? row - lane + Rows : a.sq;
            TileData cur = load(0);
#pragma unroll 1
            for(int i = 16; i < end - 16; i += 32)
            {
                TileData next = load(i);
                __builtin_amdgcn_sched_barrier(0);
                consume(cur);
                cur = load(i + 16);
                __builtin_amdgcn_sched_barrier(0);
                consume(next);
            }
            TileData tail = load(end - 16);
            consume(cur);
            consume(tail);
#pragma unroll
            for(int r = 0; r < Fragments; ++r)
#pragma unroll
                for(int j = 0; j < 4; ++j)
#pragma unroll
                    for(int w = 0; w < Halves; ++w)
                    {
                        const int off = (row + 16 * r) * D + (wave + w) * 64 + (group + 4 * j) * 4;
                        Vec result;
#pragma unroll
                        for(int t = 0; t < 4; ++t)
                            result[t] = qk_gradient<UseTF32>(grad[r][4 * w + t][j], a.scale);
                        __builtin_memcpy(dq + off, &result, sizeof(Vec));
                    }
        }
    };

    template <typename Arch, typename Arguments>
    static auto make(const Arguments& a, HeadSchedule schedule)
    {
        const auto args = BackwardArgs::make(a);
        auto* workspace = static_cast<float*>(a.workspace_ptr);
        // In causal mode, schedule the longest tiles first across all heads
        // of a batch: increasing key order in KV, decreasing query order in Q.
        const int tiles = a.seqlen_q / 32;
        const size_t total_blocks = static_cast<size_t>(tiles) * a.batch * a.nhead_q;
        return [=](const ck_tile::stream_config& stream) {
            for(int pass = 0; pass < schedule.passes; ++pass)
            {
                const int first_head = pass * schedule.heads;
                const int heads = pass + 1 == schedule.passes ? schedule.last_heads : schedule.heads;
                const dim3 grid(Causal ? heads : tiles, Causal ? tiles : heads, schedule.batches);
                const size_t blocks = static_cast<size_t>(grid.z) * grid.y * grid.x;
                constexpr bool gfx938 = Arch::value == ck_tile::hcu_target_enum::gfx938;
                if constexpr(gfx938 && !UseTF32 && !Causal && D == 128)
                {
                    // At eight or nine heads, unroll the fixed KV loop and reuse
                    // K across 64 query rows without underfilling the device.
                    if(args.sq == 2048 && (blocks == 512 || blocks == 576))
                    {
                        ck_tile::make_kernel<128, 1, Arch>(
                            KV<true, 1, true>{}, grid, dim3(128), 0, args, workspace, first_head)(stream);
                        const dim3 q_grid(grid.x / 2, grid.y, grid.z);
                        ck_tile::make_kernel<128, 1, Arch>(
                            Q<128, 64>{}, q_grid, dim3(128), 0, args, workspace, first_head)(stream);
                        continue;
                    }
                }
                if constexpr(gfx938 && !Causal && D == 128)
                {
                    // Base the reduction order on the total grid, not the dS budget.
                    if(!UseTF32 && (args.sq == 512 || args.sq == 1024) && blocks >= 1024)
                        ck_tile::make_kernel<128, 1, Arch>(KV<true, 1, false, !UseTF32>{},
                                                          grid, dim3(128), 0, args, workspace, first_head)(stream);
                    else if(total_blocks <= 256 && (UseTF32 ? args.sq >= 1024 : args.sq == 1024))
                        ck_tile::make_kernel<256, 1, Arch>(
                            KV<true, 2>{}, grid, dim3(256), 0, args, workspace, first_head)(stream);
                    else
                        ck_tile::make_kernel<128, 1, Arch>(
                            KV<true>{}, grid, dim3(128), 0, args, workspace, first_head)(stream);
                }
                else
                    ck_tile::make_kernel<128, 1, Arch>(
                        KV<gfx938>{}, grid, dim3(128), 0, args, workspace, first_head)(stream);

                if constexpr(gfx938 && (UseTF32 || D == 64))
                {
                    // One wave consumes all D columns. FP32 keeps 32 rows
                    // for parallelism. Dense TF32 reuses K across 64 rows.
                    if constexpr(UseTF32 && !Causal)
                    {
                        if(args.sq >= 512)
                        {
                            const dim3 q_grid(grid.x / 2, grid.y, grid.z);
                            ck_tile::make_kernel<64, 1, Arch>(
                                Q<64, 64, D>{}, q_grid, dim3(64), 0, args, workspace, first_head)(stream);
                            continue;
                        }
                    }
                    ck_tile::make_kernel<64, 1, Arch>(
                        Q<64, 32, D>{}, grid, dim3(64), 0, args, workspace, first_head)(stream);
                    continue;
                }
                else if constexpr(gfx938 && !Causal)
                {
                    if(blocks <= 256 && args.sq == 1024)
                    {
                        const dim3 q_grid(grid.x * 2, grid.y, grid.z);
                        ck_tile::make_kernel<64, 1, Arch>(
                            Q<64>{}, q_grid, dim3(64), 0, args, workspace, first_head)(stream);
                        continue;
                    }
                    if(blocks >= 2048 && args.sq >= 512)
                    {
                        ck_tile::make_kernel<64, 1, Arch>(
                            Q<64, 64>{}, grid, dim3(64), 0, args, workspace, first_head)(stream);
                        continue;
                    }
                }
                if constexpr(!gfx938 || (!UseTF32 && D == 128))
                    ck_tile::make_kernel<128, 1, Arch>(
                        Q<>{}, grid, dim3(128), 0, args, workspace, first_head)(stream);
            }
        };
    }
};

} // namespace ck_tile::fmha_fp32
