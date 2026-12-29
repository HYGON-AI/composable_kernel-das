// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_problem.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nn_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_policy.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// Single-Kernel Zero-Barrier Wave-Private Direct-to-LDS B + Direct-VGPR A + Intra-WG LSU
template <class Problem>
struct Int8NNWavePrivateLsuPipeline
{
    using Tile = typename Problem::Tile;
    using OutDataType = typename Problem::OutDataType;
    static constexpr int BM = Tile::kM, BN = Tile::kN, BK = Tile::kK;
    static constexpr int WM = Tile::kWM, WN = Tile::kWN;
    static constexpr int Threads = Tile::Threads;
    static constexpr int RM = Tile::RM, RN = Tile::RN;
    using Options = typename Problem::Options;
    static constexpr int LSU = Tile::kWK, Waves = Tile::NumWarps;
    static constexpr int Band = Options::Band, Slots = Options::Slots;
    static constexpr bool SlcB = Options::SlcB;
    static_assert(Tile::kWM == 1 && BK == Tile::kWarpK);
    using Native = Int8NNNativeMmac;
    static constexpr int BFragmentsPerRead = Native::BFragmentsPerMatrixRead;
    static constexpr int WaveColumns = RN * Tile::kWarpN;
    static constexpr int LoadBytes = Native::DirectLoadBytes;
    static constexpr int BLanesPerGlobalRow = WaveColumns / LoadBytes;
    static constexpr int BSwizzleMask = BLanesPerGlobalRow - 1;
    static constexpr int BLoadsPerIter = RN / BFragmentsPerRead;
    static constexpr int WaveSlotBytes = BLoadsPerIter * Native::DirectLoadWaveBytes;
    static constexpr int MainLdsBytes  = Waves * Slots * WaveSlotBytes;
    static constexpr int RedLdsBytes =
        (LSU > 1) ? (LSU * BM * BN * sizeof(int)) : 0;
    static constexpr int LdsBytes      = MainLdsBytes > RedLdsBytes ? MainLdsBytes : RedLdsBytes;
    static constexpr int kMinBlocksPerCu = Options::MinBlocksPerCu;
    static constexpr int LoadsPerIter  = BLoadsPerIter + RM;
    static_assert((BM == 16 || BM == 32) && (RN == 2 || RN == 4) &&
                  (LSU == 1 || LSU == 2 || LSU == 4 || LSU == 8));
    static_assert(LdsBytes <= 65536);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;

    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes) { return Int8NNBlockPolicy::resource(p, bytes); }
    template <bool Slc = false>
    CK_TILE_DEVICE static void direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        Int8NNBlockPolicy::direct_load_scalar<Slc>(r, vaddr, soffset, base);
    }
    CK_TILE_DEVICE static void load_a_vgpr(V2& dst, V4 r, unsigned vaddr, unsigned soffset)
    {
        Int8NNBlockPolicy::load_a_vgpr(dst, r, vaddr, soffset);
    }
    template <unsigned ImmOffset>
    CK_TILE_DEVICE static void buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        Int8NNBlockPolicy::buffer_store_int32<ImmOffset, false>(val, vaddr, r, soffset);
    }
    CK_TILE_DEVICE static void buffer_store_dwordx4(V4 val, unsigned vaddr, V4 r, unsigned soffset)
    {
        asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen" : : "v"(val), "v"(vaddr), "s"(r), "s"(soffset) : "memory");
    }
    template <unsigned ImmOffset = 0>
    CK_TILE_DEVICE static void buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        Int8NNBlockPolicy::buffer_store_short<ImmOffset, false>(val, vaddr, r, soffset);
    }

    template <int S, int RN_Val>

    CK_TILE_DEVICE static void
    do_issue_lds_read(V4& q0, V4& q1, unsigned addr0, unsigned addr1)
    {
        constexpr unsigned SOff = static_cast<unsigned>(S * WaveSlotBytes);
        asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                     : "=v"(q0)
                     : "v"(addr0), "n"(SOff)
                     : "memory");
        if constexpr (RN_Val > 2)
        {
            asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                         : "=v"(q1)
                         : "v"(addr1), "n"(SOff)
                         : "memory");
        }
    }

    template <int RN_Val, int RM_Val>
    CK_TILE_DEVICE static void do_compute_slot(V4 (&acc)[RM_Val][RN_Val],
                                               const V2 (&a_pipe_slot)[RM_Val],
                                               const V4& q0,
                                               const V4& q1)
    {
        if constexpr (RN_Val == 4)
        {
            V2 bv[4] = {V2{q0[0], q0[1]}, V2{q0[2], q0[3]}, V2{q1[0], q1[1]}, V2{q1[2], q1[3]}};
#pragma unroll
            for (int r = 0; r < RM_Val; ++r)
            {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(
                        acc[r][c], a_pipe_slot[r], bv[c]);
            }
        }
        else
        {
            V2 bv[2] = {V2{q0[0], q0[1]}, V2{q0[2], q0[3]}};
#pragma unroll
            for (int r = 0; r < RM_Val; ++r)
            {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(
                        acc[r][c], a_pipe_slot[r], bv[c]);
            }
        }
    }

    static constexpr bool ScaledPairLoad  = Options::ScaledPairLoad;
    static constexpr bool VectorLoadA     = Options::VectorLoadA;
    static constexpr bool PairK           = Options::PairK;
    static constexpr bool PreloadScale    = Options::PreloadScale;
    static_assert(!ScaledPairLoad || (BM == 32 && BN == 64 && WN == 1 && LSU == 4));
    static_assert(!VectorLoadA ||
                  (BM == 32 && ((BN == 64 && WN == 1 && (LSU == 2 || LSU == 4)) ||
                                (BN == 128 && WN == 2 && LSU == 2))));
    static constexpr bool CacheScaleB = ScaledPairLoad;
    static constexpr bool FullTileOutput = Options::FullTileOutput;
    static constexpr bool FixedScaleTile = (ScaledPairLoad && !VectorLoadA) || FullTileOutput;
    static constexpr unsigned OutputBytes = sizeof(OutDataType);
    static constexpr int ReductionStride = BN;
    static constexpr int ReductionColumnsPerLane = sizeof(V4) / sizeof(int);
    static constexpr int ReductionSwizzleRowMask = Options::PairReductionStores ? 0 : 7;
    static constexpr int ProbeLoads = LoadsPerIter - ((ScaledPairLoad || VectorLoadA) ? 1 : 0);

    template <class ArgumentArray>
    CK_TILE_DEVICE void operator()(ArgumentArray args) const
    {
        __shared__ __align__(Native::DirectLoadBytes) unsigned char storage[LdsBytes];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % Tile::WaveSize, wave = tid / Tile::WaveSize;
        const int wave_s = __builtin_amdgcn_readfirstlane(wave);
        const int wn     = wave_s % WN;
        const int lk     = wave_s / WN;
        int mi = blockIdx.y, ni = blockIdx.x;
        if constexpr (Options::ReverseOddGroupTiles)
        {
            if (blockIdx.z & 1)
                ni = gridDim.x - 1 - ni;
        }
        if constexpr (Band > 1)
        {
            const int mt = (d.m + BM - 1) / BM, nt = (d.n + BN - 1) / BN;
            const int linear = mi * nt + ni, band = linear / (nt * Band);
            const int rem = mt - band * Band, h = rem < Band ? rem : Band,
                      in = linear - band * nt * Band;
            mi           = band * Band + in % h;
            ni           = in / h;
        }
        const int mb      = __builtin_amdgcn_readfirstlane(mi * BM);
        const int nb      = __builtin_amdgcn_readfirstlane(ni * BN);
        const int nb_wave = __builtin_amdgcn_readfirstlane(nb + wn * (RN * Tile::kWarpN));

        const auto ar = resource(d.a, static_cast<unsigned>(static_cast<long long>(d.m) * d.sa));
        const auto br = resource(d.b, static_cast<unsigned>(static_cast<long long>(d.k) * d.sb));
        V4 acc[RM][RN]{};

        const int kl = (lane / Tile::kWarpM) * Int8NNNativeMmac::ABytesPerLane;
        unsigned a_vaddr[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int row = mb + r * Tile::kWarpM + (lane % Tile::kWarpM);
            a_vaddr[r] = (Options::FullTileInput || row < d.m)
                             ? (static_cast<unsigned>(row) * static_cast<unsigned>(d.sa) +
                                static_cast<unsigned>(kl))
                             : 0x80000000u;
        }

        unsigned b_vaddr0;
        unsigned b_vaddr1 = 0x80000000u;
        unsigned b_read_addr0;
        unsigned b_read_addr1 = 0;

        const unsigned base_lds      = static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
        const unsigned wave_lds_base = __builtin_amdgcn_readfirstlane(base_lds + wave_s * (Slots * WaveSlotBytes));
        const unsigned b_stage_stride =
            __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sb) * static_cast<unsigned>(BK));

        if constexpr (RN == 4)
        {
            const int bk0          = lane / BLanesPerGlobalRow;
            const int bn0          = ((lane % BLanesPerGlobalRow) * LoadBytes) ^
                                     ((bk0 & BSwizzleMask) * LoadBytes);
            const bool b_col_valid = Options::FullTileInput || (nb_wave + bn0 < d.n);
            b_vaddr0 = b_col_valid ? (static_cast<unsigned>(bk0) * static_cast<unsigned>(d.sb) +
                                      static_cast<unsigned>(nb_wave + bn0))
                                   : 0x80000000u;
            b_vaddr1 = b_col_valid
                           ? (static_cast<unsigned>(bk0 + Tile::WaveSize / BLanesPerGlobalRow) * static_cast<unsigned>(d.sb) +
                              static_cast<unsigned>(nb_wave + bn0))
                           : 0x80000000u;

            b_read_addr0 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(
                    storage + wave_s * (Slots * WaveSlotBytes) +
                    (lane / BFragmentsPerRead) * WaveColumns +
                    (((lane % BFragmentsPerRead) * LoadBytes) ^
                     (((lane / BFragmentsPerRead) & BSwizzleMask) * LoadBytes))));
            b_read_addr1 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(
                    storage + wave_s * (Slots * WaveSlotBytes) +
                    (lane / BFragmentsPerRead) * WaveColumns +
                    ((BFragmentsPerRead * Tile::kWarpN + (lane % BFragmentsPerRead) * LoadBytes) ^
                     (((lane / BFragmentsPerRead) & BSwizzleMask) * LoadBytes))));
        }
        else // RN == 2
        {
            const int bk0          = lane / BLanesPerGlobalRow;
            const int bn0          = ((lane % BLanesPerGlobalRow) * LoadBytes) ^
                                     ((bk0 & BSwizzleMask) * LoadBytes);
            const bool b_col_valid = Options::FullTileInput || (nb_wave + bn0 < d.n);
            b_vaddr0 = b_col_valid ? (static_cast<unsigned>(bk0) * static_cast<unsigned>(d.sb) +
                                      static_cast<unsigned>(nb_wave + bn0))
                                   : 0x80000000u;

            b_read_addr0 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(
                    storage + wave_s * (Slots * WaveSlotBytes) +
                    (lane / BFragmentsPerRead) * WaveColumns +
                    (((lane % BFragmentsPerRead) * LoadBytes) ^
                     (((lane / BFragmentsPerRead) & BSwizzleMask) * LoadBytes))));
        }

        const int total_stages = (d.k + BK - 1) / BK;
        const int my_iters = (lk < total_stages) ? ((total_stages - 1 - lk) / LSU + 1) : 0;

        V2 a_pipe[Slots][RM];
        V4 a_wide[Slots];
        auto issue_global = [&](int it, int slot, bool check_k_tail) {
            const int st = (ScaledPairLoad || (VectorLoadA && PairK)) ? (lk + (it / 2) * LSU) * 2 + (it % 2)
                                             : lk + it * LSU;
            const unsigned a_soff = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(st * BK));
            const unsigned b_soff =
                __builtin_amdgcn_readfirstlane(static_cast<unsigned>(st) * b_stage_stride);
            const unsigned s_lds = wave_lds_base + static_cast<unsigned>(slot * WaveSlotBytes);
            auto load_b = [&] {
                direct_load_scalar<SlcB>(br, b_vaddr0, b_soff, s_lds);
                if constexpr (RN > 2)
                    direct_load_scalar<SlcB>(
                        br, b_vaddr1, b_soff, s_lds + Native::DirectLoadWaveBytes);
            };
            if constexpr (!Options::IssueAFirst)
                load_b();
            if constexpr (ScaledPairLoad || VectorLoadA)
            {
                const unsigned row = mb + lane % Tile::kWarpN + ((lane & 16) != 0 ? 16 : 0);
                const unsigned col = (lane / 32) * 16;
                const unsigned address = row * d.sa + col;
                asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                             : "=v"(a_wide[slot])
                             : "v"(address), "s"(ar), "s"(a_soff)
                             : "memory");
            }
            else
            {
                if (!check_k_tail || st * BK + BK <= d.k)
                {
    #pragma unroll
                    for (int r = 0; r < RM; ++r)
                        load_a_vgpr(a_pipe[slot][r], ar, a_vaddr[r], a_soff);
                }
                else
                {
    #pragma unroll
                    for (int r = 0; r < RM; ++r)
                    {
                        const unsigned vaddr_tail = (st * BK + kl < d.k) ? a_vaddr[r] : 0x80000000u;
                        load_a_vgpr(a_pipe[slot][r], ar, vaddr_tail, a_soff);
                    }
                }
            }
            if constexpr (Options::IssueAFirst)
                load_b();
        };

        V4 q0, q1;
        auto consume_slot = [&](auto slot_c) {
            constexpr int S = decltype(slot_c)::value;
            if constexpr (ScaledPairLoad || VectorLoadA)
            {
                const auto data = a_wide[S];
                const bool high = (lane & 16) != 0;
                const int x = __shfl_xor(high ? data[0] : data[2], Tile::kWarpM, Tile::WaveSize);
                const int y = __shfl_xor(high ? data[1] : data[3], Tile::kWarpM, Tile::WaveSize);
                do_issue_lds_read<S, RN>(q0, q1, b_read_addr0, b_read_addr1);
                V2 av[RM] = {high ? V2{x, y} : V2{data[0], data[1]},
                             high ? V2{data[2], data[3]} : V2{x, y}};
                if constexpr (RN == 4)
                {
                    asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
                    V2 bv0[2] = {V2{q0[0], q0[1]}, V2{q0[2], q0[3]}};
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                    {
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][0], av[r], bv0[0]);
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][1], av[r], bv0[1]);
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    V2 bv1[2] = {V2{q1[0], q1[1]}, V2{q1[2], q1[3]}};
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                    {
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][2], av[r], bv1[0]);
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][3], av[r], bv1[1]);
                    }
                }
                else
                {
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    do_compute_slot<RN, RM>(acc, av, q0, q1);
                }
            }
            else if constexpr (RN == 4)
            {
                do_issue_lds_read<S, RN>(q0, q1, b_read_addr0, b_read_addr1);
                // q0 and q1 are two independent ds_read_m32x32_b8 ops; overlap q0 MMACs with q1 LDS latency.
                asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
                V2 bv0[2] = {V2{q0[0], q0[1]}, V2{q0[2], q0[3]}};
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][0], a_pipe[S][r], bv0[0]);
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][1], a_pipe[S][r], bv0[1]);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                V2 bv1[2] = {V2{q1[0], q1[1]}, V2{q1[2], q1[3]}};
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][2], a_pipe[S][r], bv1[0]);
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][3], a_pipe[S][r], bv1[1]);
                }
            }
            else
            {
                do_issue_lds_read<S, RN>(q0, q1, b_read_addr0, b_read_addr1);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                do_compute_slot<RN, RM>(acc, a_pipe[S], q0, q1);
            }
        };

        if (Options::FixedIters > 0 && my_iters == Options::FixedIters)
        {
            if constexpr (Options::FixedIters > 0)
            {
            static_assert(Options::FixedIters >= Slots && Options::FixedIters % Slots == 0);
            static_for<0, Slots - 1, 1>{}([&](auto i) {
                constexpr int slot = decltype(i)::value;
                issue_global(slot, slot, false);
            });
            __builtin_amdgcn_sched_barrier(0);
            for (int iter = 0; iter + 2 * Slots <= Options::FixedIters; iter += Slots)
            {
                static_for<0, Slots, 1>{}([&](auto p_idx) {
                    constexpr int p = decltype(p_idx)::value;
                    issue_global(iter + p + (Slots - 1), (p + (Slots - 1)) % Slots, false);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"((Slots - 1) * ProbeLoads) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    consume_slot(number<p>{});
                    __builtin_amdgcn_sched_barrier(0);
                });
            }
            constexpr int LastBase = Options::FixedIters - Slots;
            static_for<0, Slots, 1>{}([&](auto p_idx) {
                constexpr int p = decltype(p_idx)::value;
                if constexpr (p == 0)
                    issue_global(LastBase + Slots - 1, Slots - 1, false);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(%0)" ::"n"((Slots - 1 - p) * ProbeLoads) : "memory");
                __builtin_amdgcn_sched_barrier(0);
                consume_slot(number<p>{});
                __builtin_amdgcn_sched_barrier(0);
            });
            }
        }
        else if (my_iters >= Slots)
        {
            if constexpr (Slots == 4)
            {
                issue_global(0, 0, false);
                issue_global(1, 1, false);
                issue_global(2, 2, false);
            }
            else
            {
                static_for<0, Slots - 1, 1>{}([&](auto i) {
                    constexpr int slot = decltype(i)::value;
                    issue_global(slot, slot, false);
                });
            }
            __builtin_amdgcn_sched_barrier(0);
            int iter = 0;
            for (; iter + 2 * Slots <= my_iters; iter += Slots)
            {
                static_for<0, Slots, 1>{}([&](auto p_idx) {
                    constexpr int p = decltype(p_idx)::value;
                    issue_global(iter + p + (Slots - 1), (p + (Slots - 1)) % Slots, false);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"((Slots - 1) * ProbeLoads) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    consume_slot(number<p>{});
                    __builtin_amdgcn_sched_barrier(0);
                });
            }
            // A full drain needs one last refill, then consumes the remaining slots.
            if (my_iters - iter == Slots)
            {
                static_for<0, Slots, 1>{}([&](auto p_idx) {
                    constexpr int p = decltype(p_idx)::value;
                    if constexpr (p == 0)
                        issue_global(iter + Slots - 1, Slots - 1, true);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"((Slots - 1 - p) * ProbeLoads) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    consume_slot(number<p>{});
                    __builtin_amdgcn_sched_barrier(0);
                });
            }
            else
                static_for<0, 2 * Slots - 1, 1>{}([&](auto p_idx) {
                constexpr int p = decltype(p_idx)::value;
                const int it    = iter + p;
                if (it < my_iters)
                {
                    if (it + (Slots - 1) < my_iters)
                    {
                        issue_global(it + (Slots - 1), (p + (Slots - 1)) % Slots, it + (Slots - 1) == my_iters - 1);
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"((Slots - 1) * ProbeLoads) : "memory");
                    }
                    else
                    {
                        __builtin_amdgcn_sched_barrier(0);
                        const int rem_flight = (my_iters - 1) - it;
                        if (rem_flight == 2)
                            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(2 * ProbeLoads) : "memory");
                        else if (rem_flight == 1)
                            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(1 * ProbeLoads) : "memory");
                        else
                            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    consume_slot(number<p % Slots>{});
                    __builtin_amdgcn_sched_barrier(0);
                }
            });
        }
        else
        {
            for (int it = 0; it < my_iters; ++it)
            {
                issue_global(it, 0, it == my_iters - 1);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                consume_slot(number<0>{});
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (LSU == 1)
        {
            {
                const unsigned sc_bytes =
                    __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 2u);
                const long long rem_rows = static_cast<long long>(d.m) - mb;
                if (rem_rows <= 0)
                    return;
                const unsigned long long rem_bytes =
                    static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
                const unsigned cr_bytes =
                    rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
                const auto cr        = resource(static_cast<OutDataType*>(d.c) + static_cast<long long>(mb) * d.sc, cr_bytes);
                const unsigned vaddr = static_cast<unsigned>(lane / Tile::kWarpN) * sc_bytes +
                                       static_cast<unsigned>(nb_wave + (lane % Tile::kWarpN)) * OutputBytes;
                float sb[RN];
                static_for<0, RN, 1>{}([&](auto c_idx) {
                    constexpr int c = decltype(c_idx)::value;
                    const int col = nb_wave + c * Tile::kWarpN + (lane % Tile::kWarpN);
                    sb[c] = (col < d.n) ? d.scale_b[col] : 0.0f;
                });
                static_for<0, RM, 1>{}([&](auto r_idx) {
                    constexpr int r = decltype(r_idx)::value;
                    static_for<0, Tile::AccElementsPerLane, 1>{}([&](auto j_idx) {
                        constexpr int j = decltype(j_idx)::value;
                        const int cur_row = r * Tile::kWarpM + j * Tile::AccRowStride + (lane / Tile::kWarpN);
                        if (cur_row < rem_rows)
                        {
                            const float sa = d.scale_a[mb + cur_row];
                            const unsigned soff = __builtin_amdgcn_readfirstlane(
                                static_cast<unsigned>(r * Tile::kWarpM + j * Tile::AccRowStride) * sc_bytes);
                            static_for<0, RN, 1>{}([&](auto c_idx) {
                                constexpr int c = decltype(c_idx)::value;
                                const int col = nb_wave + c * Tile::kWarpN + (lane % Tile::kWarpN);
                                uint16_t val = 0;
                                if (col < d.n)
                                {
                                    const float f = static_cast<float>(acc[r][c][j]) * (sa * sb[c]);
                                    val = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
                                }
                                    // Each lane already owns one adjacent BF16 column.
                                // Avoid a cross-lane exchange and half-wave store mask.
                                if (col < d.n)
                                    buffer_store_short<static_cast<unsigned>(c * Tile::kWarpN * sizeof(OutDataType))>(
                                        val, vaddr, cr, soff);
                            });
                        }
                    });
                });
            }
        }
        else if constexpr (Options::WideStore8)
        {
            static_assert(BM == 32 && (BN == 128 || BN == 64) && Options::PairReductionStores);
            constexpr int Step          = ReductionStride * Tile::AccRowStride / 64;
            constexpr int ThreadsPerRow = BN / 8;
            constexpr int RowsPerPass   = Threads / ThreadsPerRow;
            constexpr int Passes        = BM / RowsPerPass;
            const int col_local         = (tid % ThreadsPerRow) * 8;
            const int row_base          = tid / ThreadsPerRow;
            using F4                    = ext_vector_t<float, 4>;
            F4 sb0{}, sb1{};
            __builtin_memcpy(&sb0, d.scale_b + nb + col_local, sizeof(sb0));
            __builtin_memcpy(&sb1, d.scale_b + nb + col_local + 4, sizeof(sb1));
            float sa_arr[Passes];
#pragma unroll
            for (int p = 0; p < Passes; ++p)
                sa_arr[p] = d.scale_a[mb + p * RowsPerPass + row_base];
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_barrier" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            auto* red_lds          = reinterpret_cast<int*>(storage);
            const int slice_base   = lk * (BM * ReductionStride);
            const int n_local_base = wn * WaveColumns + (lane % Tile::kWarpN);
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int row = r * Tile::kWarpM + lane / Tile::kWarpN;
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
                    const int column = n_local_base + c * Tile::kWarpN;
                    const unsigned address = static_cast<unsigned>(reinterpret_cast<uintptr_t>(
                        red_lds + slice_base + row * ReductionStride + column));
                    asm volatile("ds_write2st64_b32 %0, %1, %2 offset0:0 offset1:%3"
                                 :: "v"(address), "v"(acc[r][c][0]), "v"(acc[r][c][1]),
                                    "n"(Step) : "memory");
                    asm volatile("ds_write2st64_b32 %0, %1, %2 offset0:%3 offset1:%4"
                                 :: "v"(address), "v"(acc[r][c][2]), "v"(acc[r][c][3]),
                                    "n"(2 * Step), "n"(3 * Step) : "memory");
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            const V4 output_resource = resource(
                static_cast<OutDataType*>(d.c) + static_cast<long long>(mb) * d.sc,
                static_cast<unsigned>(BM * d.sc * sizeof(OutDataType)));
#pragma unroll
            for (int p = 0; p < Passes; ++p)
            {
                const int row_local = p * RowsPerPass + row_base;
                const float sa      = sa_arr[p];
                const int idx       = row_local * ReductionStride + col_local;
                V4 sum0{}, sum1{};
                __builtin_memcpy(&sum0, &red_lds[idx], sizeof(sum0));
                __builtin_memcpy(&sum1, &red_lds[idx + 4], sizeof(sum1));
#pragma unroll
                for (int s = 1; s < LSU; ++s)
                {
                    V4 term0{}, term1{};
                    __builtin_memcpy(&term0, &red_lds[s * (BM * ReductionStride) + idx], sizeof(term0));
                    __builtin_memcpy(&term1, &red_lds[s * (BM * ReductionStride) + idx + 4], sizeof(term1));
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        sum0[c] += term0[c];
                        sum1[c] += term1[c];
                    }
                }
                uint16_t h[8];
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    h[c] = bit_cast<uint16_t>(
                        int8_nn_scale_out<OutDataType>(static_cast<float>(sum0[c]) * (sa * sb0[c])));
                    h[4 + c] = bit_cast<uint16_t>(
                        int8_nn_scale_out<OutDataType>(static_cast<float>(sum1[c]) * (sa * sb1[c])));
                }
                V4 out_vec{};
                __builtin_memcpy(&out_vec, h, sizeof(out_vec));
                const unsigned offset = static_cast<unsigned>(
                    (row_local * d.sc + nb + col_local) * sizeof(OutDataType));
                if constexpr (Options::SlcC)
                    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen glc slc"
                                 :: "v"(out_vec), "v"(offset), "s"(output_resource) : "memory");
                else
                    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen"
                                 :: "v"(out_vec), "v"(offset), "s"(output_resource) : "memory");
            }
        }
        else
        {
            constexpr int PreloadColsPerThread = ReductionColumnsPerLane;
            constexpr int PreloadThreadsPerRow = BN / PreloadColsPerThread;
            constexpr int PreloadRowsPerPass   = Threads / PreloadThreadsPerRow;
            constexpr int PreloadTotalPasses   = (BM + PreloadRowsPerPass - 1) / PreloadRowsPerPass;
            const int preload_col_local = (tid % PreloadThreadsPerRow) * PreloadColsPerThread;
            const int preload_row_base  = (tid / PreloadThreadsPerRow);
            using PreloadScaleVec = ext_vector_t<float, PreloadColsPerThread>;
            PreloadScaleVec preloaded_scale_b{};
            float preloaded_scale_a[PreloadTotalPasses]{};
            if constexpr (PreloadScale)
            {
                if (FullTileOutput || nb + preload_col_local + PreloadColsPerThread - 1 < d.n)
                    __builtin_memcpy(&preloaded_scale_b, d.scale_b + nb + preload_col_local, sizeof(preloaded_scale_b));
#pragma unroll
                for (int p = 0; p < PreloadTotalPasses; ++p)
                {
                    const int m = mb + p * PreloadRowsPerPass + preload_row_base;
                    if (FullTileOutput || m < d.m)
                        preloaded_scale_a[p] = d.scale_a[m];
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_barrier" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            auto* red_lds          = reinterpret_cast<int*>(storage);
            const int slice_base   = lk * (BM * ReductionStride);
            const int n_local_base = wn * WaveColumns + (lane % Tile::kWarpN);
            if constexpr (Options::PairReductionStores)
            {
                static_assert((ScaledPairLoad || VectorLoadA) && Tile::AccElementsPerLane == 4);
                static_assert(ReductionStride * Tile::AccRowStride % 64 == 0);
                constexpr int Step = ReductionStride * Tile::AccRowStride / 64;
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    const int row = r * Tile::kWarpM + lane / Tile::kWarpN;
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                    {
                        const int column = n_local_base + c * Tile::kWarpN;
                        const unsigned address = static_cast<unsigned>(reinterpret_cast<uintptr_t>(
                            red_lds + slice_base + row * ReductionStride + column));
                        asm volatile("ds_write2st64_b32 %0, %1, %2 offset0:0 offset1:%3"
                                     :: "v"(address), "v"(acc[r][c][0]), "v"(acc[r][c][1]),
                                        "n"(Step) : "memory");
                        asm volatile("ds_write2st64_b32 %0, %1, %2 offset0:%3 offset1:%4"
                                     :: "v"(address), "v"(acc[r][c][2]), "v"(acc[r][c][3]),
                                        "n"(2 * Step), "n"(3 * Step) : "memory");
                    }
                }
            }
            else
            {
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int j = 0; j < Tile::AccElementsPerLane; ++j)
                    {
                        if (FullTileOutput || mb + r * Tile::kWarpM + j * Tile::AccRowStride < d.m)
                        {
                            const int m_local = r * Tile::kWarpM + (lane / Tile::kWarpN) + j * Tile::AccRowStride;
#pragma unroll
                            for (int c = 0; c < RN; ++c)
                            {
                                const int raw_col = n_local_base + c * Tile::kWarpN;
                                const int lds_col = raw_col ^ ((m_local & ReductionSwizzleRowMask) * ReductionColumnsPerLane);
                                red_lds[slice_base + m_local * ReductionStride + lds_col] =
                                    acc[r][c][j];
                            }
                        }
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            const long long rem_rows = static_cast<long long>(d.m) - mb;
            if (rem_rows <= 0)
                return;
            const int valid_rows  = rem_rows < BM ? static_cast<int>(rem_rows) : BM;
            constexpr int ColsPerThread = ReductionColumnsPerLane;
            constexpr int ThreadsPerRow = BN / ColsPerThread;
            constexpr int RowsPerPass   = Threads / ThreadsPerRow;
            constexpr int TotalPasses   = (BM + RowsPerPass - 1) / RowsPerPass;

            const int col_local = (tid % ThreadsPerRow) * ColsPerThread;
            const int row_base  = (tid / ThreadsPerRow);

            {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
                __builtin_amdgcn_sched_barrier(0);
                using ScaleVector = ext_vector_t<float, ColsPerThread>;
                ScaleVector cached_scale_b{};
                if constexpr (CacheScaleB)
                    __builtin_memcpy(&cached_scale_b, d.scale_b + nb + col_local,
                                     sizeof(cached_scale_b));
                V4 output_resource{};
                if constexpr (ScaledPairLoad || Options::SlcC)
                    output_resource = resource(
                        static_cast<OutDataType*>(d.c) + static_cast<long long>(mb) * d.sc,
                        static_cast<unsigned>(valid_rows * d.sc * sizeof(OutDataType)));
#pragma unroll
                for (int p = 0; p < TotalPasses; ++p)
                {
                    const int row_local = p * RowsPerPass + row_base;
                    if (FixedScaleTile || row_local < valid_rows)
                    {
                        if (!FixedScaleTile && nb + col_local >= d.n)
                            continue;
                        const int lds_col = col_local ^ ((row_local & ReductionSwizzleRowMask) * ReductionColumnsPerLane);
                        const int idx = row_local * ReductionStride + lds_col;
                        V4 sum        = *reinterpret_cast<const V4*>(&red_lds[idx]);
                        {
#pragma unroll
                            for (int s = 1; s < LSU; ++s)
                            {
                                const V4 term = *reinterpret_cast<const V4*>(&red_lds[s * (BM * ReductionStride) + idx]);
                                sum[0] += term[0];
                                sum[1] += term[1];
                                sum[2] += term[2];
                                sum[3] += term[3];
                            }
                        }
                        const float sa = (PreloadScale && LSU > 1)
                                             ? preloaded_scale_a[p]
                                             : d.scale_a[mb + row_local];
                        auto* out_row = static_cast<OutDataType*>(d.c) +
                                        static_cast<long long>(mb + row_local) * d.sc;
                        const int n = nb + col_local;
                        if (FixedScaleTile || n + ColsPerThread - 1 < d.n)
                        {
                            using F4 = ext_vector_t<float, ColsPerThread>;
                            F4 sb;
                            if constexpr (PreloadScale && LSU > 1)
                                sb = preloaded_scale_b;
                            else if constexpr (CacheScaleB)
                                sb = cached_scale_b;
                            else
                                __builtin_memcpy(&sb, d.scale_b + n, sizeof(sb));
                            uint64_t packed = 0;
#pragma unroll
                            for (int c = 0; c < ColsPerThread; ++c)
                            {
                                const float f = static_cast<float>(sum[c]) * (sa * sb[c]);
                                const uint16_t value = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
                                packed |= static_cast<uint64_t>(value) << (c * Int8NNHalfwordBits);
                            }
                            if constexpr (Options::SlcC)
                            {
                                const unsigned offset = static_cast<unsigned>(
                                    (row_local * d.sc + n) * sizeof(OutDataType));
                                asm volatile("buffer_store_dwordx2 %0, %1, %2, 0 offen glc slc"
                                             :
                                             : "v"(packed), "v"(offset), "s"(output_resource)
                                             : "memory");
                            }
                            else if constexpr (ScaledPairLoad)
                            {
                                const unsigned offset = static_cast<unsigned>(
                                    (row_local * d.sc + n) * sizeof(OutDataType));
                                asm volatile("buffer_store_dwordx2 %0, %1, %2, 0 offen"
                                             :
                                             : "v"(packed), "v"(offset), "s"(output_resource)
                                             : "memory");
                            }
                            else
                                __builtin_memcpy(out_row + n, &packed, sizeof(packed));
                        }
                        else
                        {
#pragma unroll
                            for (int c = 0; c < ColsPerThread; ++c)
                            {
                                if (n + c < d.n)
                                {
                                    const float f = static_cast<float>(sum[c]) *
                                                    (sa * d.scale_b[n + c]);
                                    out_row[n + c] = int8_nn_scale_out<OutDataType>(f);
                                }
                            }
                        }
                    }
                }
#pragma clang diagnostic pop
            }
        }
    }
};

} // namespace ck_tile
