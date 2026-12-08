// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_problem.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nn_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_policy.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w8a8_int8_nn_epilogue.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// Dedicated INT8 NN experiment. B stays [K,N] in LDS: the matrix read
// redistributes a 32x32 byte tile into two native 16x16x32 operand fragments.
// No prepacked B, host Matmul loop, or shared BF16 pipeline modifications.
template <class Problem>
struct Int8NNMatrixPipeline
{
    using Tile = typename Problem::Tile;
    using OutDataType = typename Problem::OutDataType;
    static constexpr int BM = Tile::kM, BN = Tile::kN, BK = Tile::kK;
    static constexpr int WM = Tile::kWM, WN = Tile::kWN;
    static constexpr int Threads = Tile::Threads;
    using Native = Int8NNNativeMmac;
    static constexpr int LoadBytes = Native::DirectLoadBytes;
    static constexpr int WaveLoadBytes = Native::DirectLoadWaveBytes;
    static constexpr int BlockLoadBytes = Tile::DirectLoadBlockBytes;

    static constexpr int RM = Tile::RM, RN = Tile::RN;
    using Config = typename Problem::Options;
    static constexpr auto Direct = Config::Direct;
    static constexpr auto Slots = Config::Slots;
    static constexpr auto Swizzle = Config::Swizzle;
    static constexpr auto OperandAhead = Config::OperandAhead;
    static constexpr auto V7Schedule = Config::V7Schedule;
    static constexpr auto Band = Config::Band;
    static constexpr auto Pad = Config::Pad;
    static constexpr auto EpiTiles = Config::EpiTiles;
    static constexpr auto EpiSwizzle = Config::EpiSwizzle;
    static constexpr auto LongKPolicy = Config::LongKPolicy;
    static_assert(BK == Tile::kWarpK);
    static constexpr int ABytes = BM * BK, BBytes = BK * BN, StageBytes = ABytes + BBytes;
    static constexpr int MaxBSwizzleMask = 7; // Rotate the low three K-row bits.
    static constexpr int BChunksPerRow = BN / LoadBytes;
    static constexpr int BSwizzleMask =
        BChunksPerRow - 1 < MaxBSwizzleMask ? BChunksPerRow - 1 : MaxBSwizzleMask;
    static constexpr int LegacyEpiFragments = 2;
    static constexpr int LegacyEpiColumns = LegacyEpiFragments * Tile::kWarpN;
    static constexpr int EpiStoreElements = sizeof(uint64_t) / sizeof(OutDataType);
    static constexpr int LegacyEpiPasses =
        Tile::kWarpM * LegacyEpiColumns / (Tile::WaveSize * EpiStoreElements);
    static constexpr int BFragmentsPerRead = Native::BFragmentsPerMatrixRead;
    static constexpr bool DirectEpi   = (EpiTiles == 0 && EpiSwizzle == 2);
    static constexpr int EpiPitch =
        DirectEpi ? 0
                  : (EpiSwizzle ? EpiTiles * Tile::kWarpN : LegacyEpiColumns + EpiStoreElements);
    static constexpr int EpiWaveInts  = Tile::kWarpM * EpiPitch;
    static constexpr int EpiBytes     = WM * WN * EpiWaveInts * sizeof(int);
    static constexpr int LdsBytes = StageBytes * Slots > EpiBytes ? StageBytes* Slots : EpiBytes;
    static_assert((EpiTiles == 2 && EpiSwizzle == 0) || (EpiTiles == 4 && EpiSwizzle == 1) ||
                  DirectEpi);
    static_assert(DirectEpi || RN % EpiTiles == 0);
    static_assert(DirectEpi || EpiSwizzle || EpiTiles == 2);
    static_assert(RN % BFragmentsPerRead == 0 && BM % (WM * Tile::kWarpM) == 0 && BN % (WN * Tile::kWarpN) == 0);
    static_assert(Direct && Swizzle && !OperandAhead);
    static_assert((V7Schedule && Slots == 4) || (!V7Schedule && Slots == 2));
    static_assert(!V7Schedule || (Direct && Slots == 4 && !OperandAhead && !Pad));
    static_assert(!V7Schedule || (ABytes % BlockLoadBytes == 0 || 2 * ABytes == BlockLoadBytes));
    static_assert(!V7Schedule || (BBytes % BlockLoadBytes == 0 || 2 * BBytes == BlockLoadBytes));
    static_assert((BN & (BN - 1)) == 0);
    static_assert(Band != 0);
    static_assert(LongKPolicy == 0 || LongKPolicy == 3 || LongKPolicy == 4 || LongKPolicy == 5 ||
                  LongKPolicy == 6 || LongKPolicy == 10 || LongKPolicy == 11 || LongKPolicy == 12 ||
                  LongKPolicy == 13 || LongKPolicy == 15 || LongKPolicy == 16);
    static constexpr int ReadPolicy =
        (LongKPolicy == 3 || LongKPolicy == 4 || LongKPolicy == 5) ? 1 : 0;
    static constexpr int LoadPolicy =
        (LongKPolicy == 3) ? 1
                           : ((LongKPolicy == 4 || LongKPolicy == 5 || LongKPolicy == 6) ? 2 : 0);
    static constexpr bool StickyPriority = LongKPolicy == 5;
    static constexpr bool Ring4Deep      = LongKPolicy >= 10;
    static_assert(Band >= 1 || Ring4Deep);
    static constexpr int RingBLoads   = BBytes / BlockLoadBytes;
    static constexpr int RingReads    = RM + RN / BFragmentsPerRead;
    static constexpr int RingLoads    = 1 + RingBLoads;
    static constexpr int RingTwoLoads = 2 * RingLoads;
    static_assert(!Ring4Deep || (V7Schedule && Slots == 4 && DirectEpi));
    static_assert(!Ring4Deep || (ABytes == BlockLoadBytes && (RingBLoads == 1 || RingBLoads == 2)));
    using U4 = ext_vector_t<unsigned, 4>;
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    CK_TILE_DEVICE static int b_xor(int k)
    {
        const int p = k & BSwizzleMask;
        if constexpr (V7Schedule)
            return (((p & 3) << 1) | ((p >> 2) & 1)) * LoadBytes;
        else
            return p * LoadBytes;
    }

    CK_TILE_DEVICE static V4 matrix_read(const unsigned char* p)
    {
        V4 v;
        const unsigned address = static_cast<unsigned>(reinterpret_cast<uintptr_t>(p));
        asm volatile("ds_read_m32x32_b8 %0, %1" : "=v"(v) : "v"(address) : "memory");
        return v;
    }
    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes)
    {
        const auto address = reinterpret_cast<uintptr_t>(p);
        return V4{static_cast<int>(address),
                  static_cast<int>(address >> 32),
                  static_cast<int>(bytes),
                  0x00020000};
    }
    CK_TILE_DEVICE static void direct_load(V4 r, unsigned vaddr, unsigned base)
    {
        asm volatile("s_mov_b32 m0, %2\n\tbuffer_load_dwordx4 %0, %1, 0 offen lds" ::"v"(vaddr),
                     "s"(r),
                     "s"(base)
                     : "memory");
    }
    CK_TILE_DEVICE static void
    direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds" ::"v"(vaddr),
                     "s"(r),
                     "s"(soffset),
                     "s"(base)
                     : "memory");
    }
    CK_TILE_DEVICE static void
    direct_load_indexed(V4 r, uint64_t pair, unsigned soffset, unsigned base)
    {
        asm volatile(
            "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 idxen offen slc lds" ::"v"(pair),
            "s"(r),
            "s"(soffset),
            "s"(base)
            : "memory");
    }
    template <bool Slc = false>
    CK_TILE_DEVICE static void
    direct_load_scalar_ring4(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds" ::"v"(vaddr),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
        else
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds" ::"v"(vaddr),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
    }
    template <bool Slc = true>
    CK_TILE_DEVICE static void
    direct_load_indexed_ring4(V4 r, uint64_t pair, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 idxen offen slc lds" ::"v"(
                    pair),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
        else
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 idxen offen lds" ::"v"(pair),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
    }
    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void buffer_store_dwordx2(V2 val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
        else
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dwordx2 %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
    }

    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void buffer_store_dwordx4(V4 val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
        else
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
    }

    template <bool Slc = false>
    CK_TILE_DEVICE static void global_store_dwordx4(V4 val, int* ptr)
    {
        if constexpr (Slc)
        {
            asm volatile("global_store_dwordx4 %0, %1, off slc"
                         :
                         : "v"(ptr), "v"(val)
                         : "memory");
        }
        else
        {
            asm volatile("global_store_dwordx4 %0, %1, off"
                         :
                         : "v"(ptr), "v"(val)
                         : "memory");
        }
    }

    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
        else
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
    }
    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
        else
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
    }
    template <class ArgumentArray>
    CK_TILE_DEVICE void operator()(ArgumentArray args) const
    {
        __shared__ __align__(Native::DirectLoadBytes) unsigned char storage[LdsBytes];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % Tile::WaveSize, wave = tid / Tile::WaveSize;
        const int wm = wave / WN,
                  wn = wave % WN;
        int mi = blockIdx.y, ni = blockIdx.x;
        Int8NNTilePartitioner<BM, BN, Band>::GetOutputTileIndex(mi, ni, d.m, d.n);
        const int mb = mi * BM, nb = ni * BN;
        const auto ar = resource(d.a, static_cast<unsigned>(static_cast<long long>(d.m) * d.sa));
        const auto br = resource(d.b, static_cast<unsigned>(static_cast<long long>(d.k) * d.sb));
        unsigned a_stride_desc = 64;
        if constexpr (V7Schedule)
        {
            while (a_stride_desc * 2 <= static_cast<unsigned>(d.sa) && a_stride_desc * 2 <= 0x3fffu)
                a_stride_desc *= 2;
        }
        auto ar_indexed = ar;
        if constexpr (V7Schedule)
            ar_indexed[1] |= static_cast<int>((a_stride_desc << 16) | (1u << 30));
        V4 acc[RM][RN]{};
        if constexpr (Ring4Deep)
        {

            const unsigned row    = (tid * LoadBytes) / BK;
            const unsigned ak     = ((tid * LoadBytes) % BK) ^ (((row >> 2) & 1) * LoadBytes);
            const unsigned index  = static_cast<unsigned>(mb) + row;
            const unsigned offset = index * (static_cast<unsigned>(d.sa) - a_stride_desc) + ak;
            const uint64_t a_pair =
                static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
            const unsigned bk       = (tid * LoadBytes) / BN;
            const unsigned bn       = ((tid * LoadBytes) % BN) ^ b_xor(bk);
            const unsigned b_offset = bk * d.sb + nb + bn;
            const unsigned base_lds = static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
            const unsigned a_lds    = __builtin_amdgcn_readfirstlane(base_lds + wave * WaveLoadBytes);
            const unsigned b_lds  = __builtin_amdgcn_readfirstlane(base_lds + ABytes + wave * WaveLoadBytes);
            const unsigned b_step = static_cast<unsigned>(d.sb) * BK;
            const unsigned b_half_step = static_cast<unsigned>(d.sb) * static_cast<unsigned>(BK / 2);

            auto load4 = [&](int stage, int slot) {
                const unsigned slot_bytes = static_cast<unsigned>(slot * StageBytes);
                direct_load_indexed_ring4<Config::UseSlcA>(
                    ar_indexed, a_pair, static_cast<unsigned>(stage * BK), a_lds + slot_bytes);
                direct_load_scalar_ring4<false>(
                    br, b_offset, static_cast<unsigned>(stage) * b_step, b_lds + slot_bytes);
                if constexpr (RingBLoads == 2)
                {
                    direct_load_scalar_ring4<false>(br,
                                                    b_offset,
                                                    static_cast<unsigned>(stage) * b_step +
                                                        b_half_step,
                                                    b_lds + slot_bytes + BlockLoadBytes);
                }
            };
            auto read_fixed4 = [&](auto slot, V2(&av)[RM], V2(&bv)[RN]) {
                constexpr unsigned Offset = decltype(slot)::value * StageBytes;
#pragma unroll
                for (int c = 0; c < RN; c += BFragmentsPerRead)
                {
                    const int n =
                        (wn * RN * Tile::kWarpN + c * Tile::kWarpN +
                         (lane % BFragmentsPerRead) * LoadBytes) ^
                        b_xor(lane / BFragmentsPerRead);
                    const unsigned address = static_cast<unsigned>(
                        reinterpret_cast<uintptr_t>(storage + (lane / BFragmentsPerRead) * BN + n));
                    V4 v;
                    asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                                 : "=v"(v)
                                 : "v"(address), "n"(Offset + ABytes)
                                 : "memory");
                    bv[c]     = V2{v[0], v[1]};
                    bv[c + 1] = V2{v[2], v[3]};
                }
                const int r0_row        = wm * RM * Tile::kWarpM + lane % Tile::kWarpM;
                const int a_k           = (lane / Tile::kWarpM) * Native::ABytesPerLane ^ (((r0_row >> 2) & 1) * LoadBytes);
                const unsigned a_addr0  = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(storage + r0_row * BK + a_k));
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    asm volatile("ds_read_b64 %0, %1 offset:%2"
                                 : "=v"(av[r])
                                 : "v"(a_addr0), "n"(Offset + r * Tile::kWarpM * BK)
                                 : "memory");
                }
            };
            auto compute4 = [&](V2(&av)[RM], V2(&bv)[RN]) {
                if constexpr (Config::RaisePriority)
                    asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                if constexpr (Config::RaisePriority)
                    asm volatile("s_setprio 0" ::: "memory");
            };

            const int stages = d.k / BK;
            V2 av[2][RM], bv[2][RN];
            load4(0, 0);
            load4(1, 1);
            load4(2, 2);
            load4(3, 3);
            asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"n"(RingTwoLoads) : "memory");
            read_fixed4(number<0>{}, av[0], bv[0]);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            auto run_group4_deep = [&](auto group) {
                constexpr bool ComputeAfterBarrier = decltype(group)::value == 0;
                auto step4                         = [&](auto phase, auto tail, int stage) {
                    constexpr int p       = decltype(phase)::value;
                    constexpr int cur     = p & 1;
                    constexpr int next    = (p + 1) & 1;
                    constexpr bool IsTail = decltype(tail)::value != 0;
                    if constexpr (!IsTail || p < Slots - 1)
                        read_fixed4(number<(p + 1) % Slots>{}, av[next], bv[next]);
                    if constexpr (!IsTail)
                        load4(stage + Slots, p % Slots);
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (!IsTail || p < Slots - 1)
                        asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(RingReads) : "memory");
                    else
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    if constexpr (!ComputeAfterBarrier)
                    {
                        compute4(av[cur], bv[cur]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    if constexpr (!IsTail)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(RingTwoLoads) : "memory");
                    else if constexpr (p == 0)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(RingLoads) : "memory");
                    else
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    asm volatile("s_barrier" ::: "memory");
                    if constexpr (ComputeAfterBarrier)
                    {
                        compute4(av[cur], bv[cur]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                };
                int stage = 0;
                for (; stage + 2 * Slots <= stages; stage += Slots)
                {
                    static_for<0, Slots, 1>{}([&](auto p) {
                        step4(p, number<0>{}, stage + p);
                    });
                }
                static_for<0, Slots, 1>{}([&](auto p) {
                    step4(p, number<1>{}, stage + p);
                });
            };
            if (wave < WM * WN / 2)
                run_group4_deep(number<0>{});
            else
                run_group4_deep(number<1>{});
            Int8NNRing4Epilogue<Tile, Pad, LdsBytes, OutDataType>::run(
                d, storage, acc, mb, nb, wave, lane);
        }
        else
        {
            struct FixedLoadAddresses
            {
                uint64_t a_pair;
                unsigned b_offset;
                unsigned a_lds;
                unsigned b_lds;
                unsigned b_step;
            };
            [[maybe_unused]] const auto fixed_load = [&]() {
                FixedLoadAddresses fixed{};
                if constexpr (V7Schedule && LoadPolicy == 2)
                {
                    static_assert(BM == 256 && BN == 256 && Threads == 512);
                    const unsigned row   = tid / 2;
                    const unsigned ak    = ((tid * LoadBytes) % BK) ^ (((row >> 2) & 1) * LoadBytes);
                    const unsigned index = mb + row;
                    const unsigned offset =
                        index * (static_cast<unsigned>(d.sa) - a_stride_desc) + ak;
                    fixed.a_pair =
                        static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
                    const unsigned bk = (tid * LoadBytes) / BN;
                    const unsigned bn = ((tid * LoadBytes) % BN) ^ b_xor(bk);
                    fixed.b_offset    = bk * d.sb + nb + bn;
                    const unsigned base =
                        static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
                    fixed.a_lds  = __builtin_amdgcn_readfirstlane(base + wave * WaveLoadBytes);
                    fixed.b_lds  = __builtin_amdgcn_readfirstlane(base + ABytes + wave * WaveLoadBytes);
                    fixed.b_step = static_cast<unsigned>(d.sb) * BK;
                }
                return fixed;
            }();
            auto load = [&](int stage, int slot) {
                if constexpr (V7Schedule && LoadPolicy > 0)
                {
                    static_assert(BM == 256 && BN == 256 && Threads == 512);
                    static_assert(ABytes == BlockLoadBytes && BBytes == BlockLoadBytes);
                    if constexpr (LoadPolicy == 2)
                    {
                        direct_load_indexed(ar_indexed,
                                            fixed_load.a_pair,
                                            stage * BK,
                                            fixed_load.a_lds + slot * StageBytes);
                        direct_load_scalar(br,
                                           fixed_load.b_offset,
                                           stage * fixed_load.b_step,
                                           fixed_load.b_lds + slot * StageBytes);
                    }
                    else
                    {
                        const unsigned row   = tid / 2;
                        const unsigned ak    = ((tid * LoadBytes) % BK) ^ (((row >> 2) & 1) * LoadBytes);
                        const unsigned index = mb + row;
                        const unsigned offset =
                            index * (static_cast<unsigned>(d.sa) - a_stride_desc) + ak;
                        const uint64_t pair =
                            static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
                        const unsigned base =
                            static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
                        const unsigned a_base =
                            __builtin_amdgcn_readfirstlane(base + slot * StageBytes + wave * WaveLoadBytes);
                        direct_load_indexed(ar_indexed, pair, stage * BK, a_base);
                        const unsigned bk     = (tid * LoadBytes) / BN;
                        const unsigned bn     = ((tid * LoadBytes) % BN) ^ b_xor(bk);
                        const unsigned b_base = __builtin_amdgcn_readfirstlane(
                            base + slot * StageBytes + ABytes + wave * WaveLoadBytes);
                        direct_load_scalar(br, bk * d.sb + nb + bn, stage * BK * d.sb, b_base);
                    }
                }
                else
                {

                    auto* as = storage + slot * StageBytes;
                    auto* bs = as + ABytes;
#pragma unroll
                    for (int q = 0; q < (ABytes + BlockLoadBytes - 1) / BlockLoadBytes; ++q)
                    {
                        const int linear = tid * LoadBytes + q * BlockLoadBytes, row = linear / BK;
                        const int k = (linear % BK) ^ (Swizzle ? ((row >> 2) & 1) * LoadBytes : 0);
                        if (linear < ABytes)
                        {
                            if constexpr (Direct)
                            {
                                const unsigned base = __builtin_amdgcn_readfirstlane(
                                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(as)) +
                                    wave * WaveLoadBytes + q * BlockLoadBytes);
                                if constexpr (V7Schedule)
                                {
                                    // The host sends M tails and tiny K to the two-slot
                                    // path, so this hot loop has no layout branch.
                                    const unsigned index = mb + row;
                                    const unsigned offset =
                                        index * (static_cast<unsigned>(d.sa) - a_stride_desc) + k;
                                    const uint64_t pair = static_cast<uint64_t>(index) |
                                                          (static_cast<uint64_t>(offset) << 32);
                                    direct_load_indexed(ar_indexed, pair, stage * BK, base);
                                }
                                else
                                {
                                    unsigned address = (mb + row) * d.sa + stage * BK + k;
                                    if constexpr (Pad)
                                        if (mb + row >= d.m || stage * BK + k + LoadBytes - 1 >= d.k)
                                            address = 0x80000000u;
                                    direct_load(ar, address, base);
                                }
                            }
                            else
                            {
                                U4 v{};
                                if (mb + row < d.m)
                                    v = *reinterpret_cast<const U4*>(
                                        d.a + static_cast<long long>(mb + row) * d.sa + stage * BK +
                                        k);
                                *reinterpret_cast<U4*>(as + linear) = v;
                            }
                        }
                    }
#pragma unroll
                    for (int q = 0; q < (BBytes + BlockLoadBytes - 1) / BlockLoadBytes; ++q)
                    {
                        const int linear = tid * LoadBytes + q * BlockLoadBytes, k = linear / BN;
                        const int n =
                            (linear % BN) ^
                            (Swizzle ? (V7Schedule ? b_xor(k) : (k & BSwizzleMask) * LoadBytes) : 0);
                        if (linear < BBytes)
                        {
                            if constexpr (Direct)
                            {
                                const unsigned base = __builtin_amdgcn_readfirstlane(
                                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(bs)) +
                                    wave * WaveLoadBytes + q * BlockLoadBytes);
                                if constexpr (V7Schedule)
                                    direct_load_scalar(
                                        br, k * d.sb + nb + n, stage * BK * d.sb, base);
                                else
                                {
                                    unsigned address = (stage * BK + k) * d.sb + nb + n;
                                    if constexpr (Pad)
                                        if (stage * BK + k >= d.k || nb + n + LoadBytes - 1 >= d.n)
                                            address = 0x80000000u;
                                    direct_load(br, address, base);
                                }
                            }
                            else
                            {
                                U4 v = *reinterpret_cast<const U4*>(
                                    d.b + static_cast<long long>(stage * BK + k) * d.sb + nb + n);
                                *reinterpret_cast<U4*>(bs + linear) = v;
                            }
                        }
                    }
                }
            };
            auto arrive = []() {
                // Direct-to-LDS is tracked by VM; ordinary stores by LGKM.
                if constexpr (Direct)
                {
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                }
                else
                {
                    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
                }
            };
            auto read = [&](int slot, V2(&av)[RM], V2(&bv)[RN]) {
                const auto* as = storage + slot * StageBytes;
                const auto* bs = as + ABytes;
#pragma unroll
                for (int c = 0; c < RN; c += BFragmentsPerRead)
                {
                    const int n =
                        (wn * RN * Tile::kWarpN + c * Tile::kWarpN + (lane % BFragmentsPerRead) * LoadBytes) ^
                        (Swizzle ? (V7Schedule ? b_xor(lane / BFragmentsPerRead) : ((lane / BFragmentsPerRead) & BSwizzleMask) * LoadBytes)
                                 : 0);
                    const V4 v = matrix_read(bs + (lane / BFragmentsPerRead) * BN + n);
                    bv[c]      = V2{v[0], v[1]};
                    bv[c + 1]  = V2{v[2], v[3]};
                }
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    const int row = wm * RM * Tile::kWarpM + r * Tile::kWarpM + lane % Tile::kWarpM;
                    const int k   = (lane / Tile::kWarpM) * Native::ABytesPerLane ^ (Swizzle ? ((row >> 2) & 1) * LoadBytes : 0);
                    if constexpr (V7Schedule)
                    {
                        // Exactly one LGKM event per A fragment for partial waits.
                        const unsigned address =
                            static_cast<unsigned>(reinterpret_cast<uintptr_t>(as + row * BK + k));
                        asm volatile("ds_read_b64 %0, %1" : "=v"(av[r]) : "v"(address) : "memory");
                    }
                    else
                        av[r] = *reinterpret_cast<const V2*>(as + row * BK + k);
                }
            };
            auto compute = [&](V2(&av)[RM], V2(&bv)[RN]) {
                asm volatile("s_setprio 3" ::: "memory");
                if constexpr (V7Schedule && BM == 256 && BN == 256)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                    {
#pragma unroll
                        for (int r = 0; r < RM; ++r)
                            WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                    }
                }
                else
                {
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                    {
#pragma unroll
                        for (int c = 0; c < RN; ++c)
                            WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                    }
                }
                if constexpr (V7Schedule)
                    asm volatile("s_setprio 1" ::: "memory");
                else
                    asm volatile("s_setprio 0" ::: "memory");
            };
            auto read_fixed = [&](auto slot, V2(&av)[RM], V2(&bv)[RN]) {
                constexpr unsigned Offset = decltype(slot)::value * StageBytes;
#pragma unroll
                for (int c = 0; c < RN; c += BFragmentsPerRead)
                {
                    const int n =
                        (wn * RN * Tile::kWarpN + c * Tile::kWarpN + (lane % BFragmentsPerRead) * LoadBytes) ^
                        (Swizzle ? (V7Schedule ? b_xor(lane / BFragmentsPerRead) : ((lane / BFragmentsPerRead) & BSwizzleMask) * LoadBytes)
                                 : 0);
                    const unsigned address = static_cast<unsigned>(
                        reinterpret_cast<uintptr_t>(storage + (lane / BFragmentsPerRead) * BN + n));
                    V4 v;
                    asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                                 : "=v"(v)
                                 : "v"(address), "n"(Offset + ABytes)
                                 : "memory");
                    bv[c]     = V2{v[0], v[1]};
                    bv[c + 1] = V2{v[2], v[3]};
                }
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    const int row = wm * RM * Tile::kWarpM + r * Tile::kWarpM + lane % Tile::kWarpM;
                    const int k   = (lane / Tile::kWarpM) * Native::ABytesPerLane ^ (Swizzle ? ((row >> 2) & 1) * LoadBytes : 0);
                    const unsigned address =
                        static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * BK + k));
                    asm volatile("ds_read_b64 %0, %1 offset:%2"
                                 : "=v"(av[r])
                                 : "v"(address), "n"(Offset)
                                 : "memory");
                }
            };
            auto read_half = [&](auto slot, auto half, V2(&av)[RM], V2(&bv)[RN]) {
                constexpr unsigned Offset = decltype(slot)::value * StageBytes;
                constexpr int Half        = decltype(half)::value;
#pragma unroll
                for (int c = Half * (RN / BFragmentsPerRead); c < (Half + 1) * (RN / BFragmentsPerRead); c += BFragmentsPerRead)
                {
                    const int n =
                        (wn * RN * Tile::kWarpN + c * Tile::kWarpN +
                         (lane % BFragmentsPerRead) * LoadBytes) ^
                        b_xor(lane / BFragmentsPerRead);
                    const unsigned address = static_cast<unsigned>(
                        reinterpret_cast<uintptr_t>(storage + (lane / BFragmentsPerRead) * BN + n));
                    V4 v;
                    asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                                 : "=v"(v)
                                 : "v"(address), "n"(Offset + ABytes)
                                 : "memory");
                    bv[c]     = V2{v[0], v[1]};
                    bv[c + 1] = V2{v[2], v[3]};
                }
#pragma unroll
                for (int r = Half * (RM / 2); r < (Half + 1) * (RM / 2); ++r)
                {
                    const int row = wm * RM * Tile::kWarpM + r * Tile::kWarpM + lane % Tile::kWarpM;
                    const int k   = (lane / Tile::kWarpM) * Native::ABytesPerLane ^ (((row >> 2) & 1) * LoadBytes);
                    const unsigned address =
                        static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * BK + k));
                    asm volatile("ds_read_b64 %0, %1 offset:%2"
                                 : "=v"(av[r])
                                 : "v"(address), "n"(Offset)
                                 : "memory");
                }
                __builtin_amdgcn_sched_barrier(0);
            };
            auto compute_half = [&](auto half, V2(&av)[RM], V2(&bv)[RN]) {
                constexpr int Half = decltype(half)::value;
                __builtin_amdgcn_sched_barrier(0);
                if constexpr (!StickyPriority || Half == 0)
                    asm volatile("s_setprio 3" ::: "memory");
#pragma unroll
                for (int c = Half * (RN / BFragmentsPerRead); c < (Half + 1) * (RN / BFragmentsPerRead); ++c)
                {
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
                if constexpr (!StickyPriority || Half == 1)
                    asm volatile("s_setprio 1" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
            };
            const int stages = Pad ? (d.k + BK - 1) / BK : d.k / BK;
            if constexpr (V7Schedule)
            {
                // V7 phase discipline: four LDS slots, three operand banks,
                // read k+2, prefetch k+5, and retain two future VM stages.
                constexpr int Reads = RM + RN / BFragmentsPerRead, Step = BlockLoadBytes;
                V2 av[3][RM], bv[3][RN];
                for (int st = 0; st < 4; ++st)
                    load(st, st);
                arrive();
                read_fixed(number<0>{}, av[0], bv[0]);
                read_fixed(number<1>{}, av[1], bv[1]);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                load(4, 0);
                auto run_group = [&](auto group) {
                    constexpr bool ComputeFirst = decltype(group)::value == 0;
                    constexpr int Loads =
                        ABytes / Step + BBytes / Step +
                        (ComputeFirst ? int(ABytes % Step != 0) + int(BBytes % Step != 0) : 0);
                    auto step = [&](auto phase, auto tail, int stage) {
                        constexpr int p = decltype(phase)::value, cur = p % 3, next = (p + 2) % 3;
                        constexpr bool IsTail    = decltype(tail)::value != 0;
                        constexpr bool GuardTail = IsTail && BM == 128 && BN == 128;
                        if constexpr (ComputeFirst && ReadPolicy == 0)
                            compute(av[cur], bv[cur]);
                        else if constexpr (ComputeFirst && ReadPolicy == 1)
                            compute_half(number<0>{}, av[cur], bv[cur]);
                        // Unused tail operands stay inside the allocated ring.
                        // Dummy loads wrap to stage 0, keeping request counts fixed.
                        if constexpr (ReadPolicy == 0)
                        {
                            if constexpr (GuardTail)
                            {
                                if (stage + 2 < stages)
                                    read_fixed(number<(p + 2) % 4>{}, av[next], bv[next]);
                            }
                            else
                            {
                                read_fixed(number<(p + 2) % 4>{}, av[next], bv[next]);
                            }
                        }
                        else
                        {
                            static_assert(BM == 256 && BN == 256 && RM == 4 && RN == 8);
                            read_half(number<(p + 2) % 4>{}, number<0>{}, av[next], bv[next]);
                            if constexpr (ComputeFirst)
                                compute_half(number<1>{}, av[cur], bv[cur]);
                            read_half(number<(p + 2) % 4>{}, number<1>{}, av[next], bv[next]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        if (!GuardTail || stage + 2 < stages)
                            asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(Reads) : "memory");
                        else
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        // At this boundary every wave releases reads through k+1
                        // and completes DMA through k+3. Only DMA k+4 may remain.
                        // Thus DMA k+5 can safely overwrite slot k+1 below, while
                        // the next iteration can read k+3 after this same barrier.
                        if (!GuardTail || stage + 4 < stages)
                            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(Loads) : "memory");
                        else
                            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                        asm volatile("s_barrier" ::: "memory");
                        if constexpr (GuardTail)
                        {
                            if (stage + 5 < stages)
                                load(stage + 5, (p + 5) % 4);
                        }
                        else
                        {
                            const int future = (!IsTail && p < 7)
                                                   ? stage + 5
                                                   : (stage + 5 < stages ? stage + 5 : 0);
                            load(future, (p + 5) % 4);
                        }
                        if constexpr (!ComputeFirst)
                            compute(av[cur], bv[cur]);
                        __builtin_amdgcn_sched_barrier(0);
                    };
                    int stage = 0;
                    for (; stage + 12 <= stages; stage += 12)
                    {
                        static_for<0, 12, 1>{}([&](auto p) {
                            step(p, number<0>{}, stage + p);
                        });
                    }
                    static_for<0, 11, 1>{}([&](auto p) {
                        if (stage + p < stages)
                            step(p, number<1>{}, stage + p);
                    });
                };
                if (wave < WM * WN / 2)
                    run_group(number<0>{});
                else
                    run_group(number<1>{});
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
            }
            else
            {
                load(0, 0);
                arrive();
                for (int stage = 0; stage < stages; ++stage)
                {
                    const int slot = stage % Slots;
                    if (stage + 1 < stages)
                        load(stage + 1, (stage + 1) % Slots);
                    V2 av[RM], bv[RN];
                    read(slot, av, bv);
                    compute(av, bv);
                    arrive(); // All readers release the slot before recycling.
                }
            }
            if constexpr (EpiTiles == 2 && EpiSwizzle == 0)
            {


                    // Retain the validated wave-local C shuffle and 16B global stores.
                    auto* epi = reinterpret_cast<int*>(storage) + wave * EpiWaveInts;
                    using F4 = ext_vector_t<float, 4>;
                    F4 scale_b4[RN / LegacyEpiFragments];
#pragma unroll
                    for (int c0 = 0; c0 < RN; c0 += LegacyEpiFragments)
                    {
                        const int col = (lane * EpiStoreElements) % LegacyEpiColumns;
                        const int n = nb + wn * RN * Tile::kWarpN + c0 * Tile::kWarpN + col;
                        scale_b4[c0 / LegacyEpiFragments] = SlicedScaleTilePolicy<EpiStoreElements>::load_scale_b_vector(d.scale_b, n, d.n);
                    }
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                    {
                        float scale_a2[2];
#pragma unroll
                        for (int q = 0; q < LegacyEpiPasses; ++q)
                        {
                            const int row = (lane * EpiStoreElements + q * Tile::WaveSize * EpiStoreElements) / LegacyEpiColumns;
                            const int m = mb + wm * RM * Tile::kWarpM + r * Tile::kWarpM + row;
                            scale_a2[q] = m < d.m ? d.scale_a[m] : 0.0f;
                        }
#pragma unroll
                        for (int c0 = 0; c0 < RN; c0 += LegacyEpiFragments)
                        {
#pragma unroll
                            for (int c = 0; c < LegacyEpiFragments; ++c)
                            {
#pragma unroll
                                for (int j = 0; j < Tile::AccElementsPerLane; ++j)
                                    epi[(lane % Tile::kWarpM) * EpiPitch + c * Tile::kWarpN + lane / Tile::kWarpM + j * Tile::TransposedAccColumnStride] =
                                        acc[r][c0 + c][j];
                            }
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                            for (int q = 0; q < LegacyEpiPasses; ++q)
                            {
                                const int linear = lane * EpiStoreElements + q * Tile::WaveSize * EpiStoreElements;
                                const int row = linear / LegacyEpiColumns;
                                const int col = linear % LegacyEpiColumns;
                                V4 v;
                                __builtin_memcpy(&v, epi + row * EpiPitch + col, sizeof(v));
                                const int m = mb + wm * RM * Tile::kWarpM + r * Tile::kWarpM + row,
                                          n = nb + wn * RN * Tile::kWarpN + c0 * Tile::kWarpN + col;
                                if (m < d.m)
                                {
                                    const float sa = scale_a2[q];
                                    auto* out_row = static_cast<OutDataType*>(d.c) + static_cast<long long>(m) * d.sc;
                                    if (!Pad || n + EpiStoreElements - 1 < d.n)
                                    {
                                        const uint64_t p64 = scale_vec4_to_u16x4_packed<OutDataType>(v, sa, scale_b4[c0 / LegacyEpiFragments]);
                                        __builtin_memcpy(out_row + n, &p64, sizeof(p64));
                                    }
                                    else
                                    {
#pragma unroll
                                        for (int k = 0; k < EpiStoreElements; ++k)
                                        {
                                            if (n + k < d.n)
                                            {
                                                out_row[n + k] = bit_cast<OutDataType>(
                                                    scale_elem_to_u16<OutDataType>(v[k], sa, scale_b4[c0 / LegacyEpiFragments][k]));
                                            }
                                        }
                                    }
                                }
                            }
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
                    }
            }
            else
            {
                // Retain the validated wave-local C shuffle and 16B global stores.
                auto* epi = reinterpret_cast<int*>(storage) + wave * EpiWaveInts;
                using F4 = ext_vector_t<float, 4>;
                F4 scale_b_cached[RN / EpiTiles][EpiTiles];
#pragma unroll
                for (int c_idx = 0; c_idx < RN / EpiTiles; ++c_idx)
                {
                    const int c0 = c_idx * EpiTiles;
#pragma unroll
                    for (int q = 0; q < EpiTiles; ++q)
                    {
                        const int linear = lane * EpiStoreElements + q * Tile::WaveSize * EpiStoreElements;
                        const int col = linear % (EpiTiles * Tile::kWarpN);
                        const int n = nb + wn * RN * Tile::kWarpN + c0 * Tile::kWarpN + col;
                        scale_b_cached[c_idx][q] = SlicedScaleTilePolicy<EpiStoreElements>::load_scale_b_vector(d.scale_b, n, d.n);
                    }
                }
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    float scale_a_cached[EpiTiles];
#pragma unroll
                    for (int q = 0; q < EpiTiles; ++q)
                    {
                        const int linear = lane * EpiStoreElements + q * Tile::WaveSize * EpiStoreElements;
                        const int row = linear / (EpiTiles * Tile::kWarpN);
                        const int m = mb + wm * RM * Tile::kWarpM + r * Tile::kWarpM + row;
                        scale_a_cached[q] = (m < d.m) ? d.scale_a[m] : 0.0f;
                    }
#pragma unroll
                    for (int c_idx = 0; c_idx < RN / EpiTiles; ++c_idx)
                    {
                        const int c0 = c_idx * EpiTiles;
#pragma unroll
                        for (int c = 0; c < EpiTiles; ++c)
                        {
#pragma unroll
                            for (int j = 0; j < Tile::AccElementsPerLane; ++j)
                                epi[(lane % Tile::kWarpM) * EpiPitch +
                                    ((c * Tile::kWarpN + lane / Tile::kWarpM + j * Tile::TransposedAccColumnStride) ^
                                     (EpiSwizzle ? ((lane % Tile::kWarpM) & 7) * 4 : 0))] = acc[r][c0 + c][j];
                        }
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                        for (int q = 0; q < EpiTiles; ++q)
                        {
                            const int linear = lane * EpiStoreElements + q * Tile::WaveSize * EpiStoreElements;
                            const int row = linear / (EpiTiles * Tile::kWarpN);
                            const int col = linear % (EpiTiles * Tile::kWarpN);
                            V4 v;
                            __builtin_memcpy(&v,
                                             epi + row * EpiPitch +
                                                 (col ^ (EpiSwizzle ? (row & 7) * 4 : 0)),
                                             sizeof(v));
                            const int m = mb + wm * RM * Tile::kWarpM + r * Tile::kWarpM + row,
                                      n = nb + wn * RN * Tile::kWarpN + c0 * Tile::kWarpN + col;
                            if (m < d.m)
                            {
                                const float sa = scale_a_cached[q];
                                auto* out_row = static_cast<OutDataType*>(d.c) + static_cast<long long>(m) * d.sc;
                                if (!Pad || n + EpiStoreElements - 1 < d.n)
                                {
                                    const uint64_t p64 = scale_vec4_to_u16x4_packed<OutDataType>(v, sa, scale_b_cached[c_idx][q]);
                                    __builtin_memcpy(out_row + n, &p64, sizeof(p64));
                                }
                                else
                                {
#pragma unroll
                                    for (int k = 0; k < EpiStoreElements; ++k)
                                    {
                                        if (n + k < d.n)
                                        {
                                            const float sb = scale_b_cached[c_idx][q][k];
                                            out_row[n + k] = bit_cast<OutDataType>(scale_elem_to_u16<OutDataType>(v[k], sa, sb));
                                        }
                                    }
                                }
                            }
                        }
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
                }
            }
        }
    }
};

// BK=64 Direct-to-LDS decode with 32, 64 or 128 rows per tile.
template <class Problem>
struct Int8NNDecodeMatrix64Pipeline
{
    using Tile = typename Problem::Tile;
    using OutDataType = typename Problem::OutDataType;
    static constexpr int BM = Tile::kM, BN = Tile::kN, BK = Tile::kK;
    static constexpr int WM = Tile::kWM, WN = Tile::kWN;
    static constexpr int Threads = Tile::Threads;
    using Native = Int8NNNativeMmac;
    static constexpr int LoadBytes = Native::DirectLoadBytes;
    static constexpr int WaveLoadBytes = Native::DirectLoadWaveBytes;
    static constexpr int BlockLoadBytes = Tile::DirectLoadBlockBytes;

    static constexpr int RM = Tile::RM, RN = Tile::RN;
    using Config = typename Problem::Options;
    static constexpr int Band = Config::Band, StoreColumns = Config::StoreColumns;
    static constexpr int Slots = Config::Slots;
    static_assert(Slots == 2 || Slots == 4);
    static_assert(BK == 2 * Tile::kWarpK);
    static constexpr int BFragmentsPerRead = Native::BFragmentsPerMatrixRead;
    static constexpr int BHalfBytes = Tile::kWarpK * BN;
    static constexpr int ABytes     = BM * BK;
    static constexpr int BBytes     = BK * BN;
    static constexpr int StageBytes = ABytes + BBytes;
    static constexpr int LdsBytes   = Slots * StageBytes;
    static constexpr int ALoads     = (ABytes + BlockLoadBytes - 1) / BlockLoadBytes;
    static constexpr int BLoads     = BBytes / BlockLoadBytes;
    static constexpr int Loads      = ALoads + BLoads;
    static constexpr int TwoLoads   = 2 * Loads;
    static constexpr int Reads      = 2 * (RM + RN / BFragmentsPerRead);
    static_assert(Threads == 256 && BN == 128 && (BM == 32 || BM == 64 || BM == 128));
    static_assert(ALoads >= 1 && BLoads == 2);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;

    CK_TILE_DEVICE static int b_xor(int k)
    {
        const int p = k & 7;
        return (((p & 3) << 1) | ((p >> 2) & 1)) * LoadBytes;
    }
    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes) { return Int8NNBlockPolicy::resource(p, bytes); }
    CK_TILE_DEVICE static void direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        Int8NNBlockPolicy::direct_load_scalar<false>(r, vaddr, soffset, base);
    }

    template <class ArgumentArray>
    CK_TILE_DEVICE void operator()(ArgumentArray args) const
    {
        __shared__ __align__(Native::DirectLoadBytes) unsigned char storage[LdsBytes];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % Tile::WaveSize, wave = tid / Tile::WaveSize;
        const int wm = wave / WN,
                  wn = wave % WN;
        int mi = blockIdx.y, ni = blockIdx.x;
        Int8NNTilePartitioner<BM, BN, Band>::GetOutputTileIndex(mi, ni, d.m, d.n);
        const int mb = mi * BM, nb = ni * BN;
        const auto ar = resource(d.a, static_cast<unsigned>(static_cast<long long>(d.m) * d.sa));
        const auto br = resource(d.b, static_cast<unsigned>(static_cast<long long>(d.k) * d.sb));
        V4 acc[RM][RN]{};

        unsigned a_vaddr[ALoads];
#pragma unroll
        for (int q = 0; q < ALoads; ++q)
        {
            const unsigned linear = static_cast<unsigned>(q * BlockLoadBytes + tid * LoadBytes);
            const int row         = static_cast<int>(linear / BK);
            const unsigned ak     = (linear % BK) ^ (static_cast<unsigned>((row >> 1) & 3) * static_cast<unsigned>(LoadBytes));
            a_vaddr[q]            = (mb + row < d.m)
                                        ? (static_cast<unsigned>(mb + row) * static_cast<unsigned>(d.sa) + ak)
                                        : 0x80000000u;
        }
        const unsigned bk0 = static_cast<unsigned>(tid * LoadBytes) / static_cast<unsigned>(BN);
        const unsigned bn0 =
            (static_cast<unsigned>(tid * LoadBytes) % static_cast<unsigned>(BN)) ^ static_cast<unsigned>(b_xor(bk0));
        const unsigned b_vaddr =
            bk0 * static_cast<unsigned>(d.sb) + static_cast<unsigned>(nb) + bn0;
        const unsigned base_lds = static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
        const unsigned a_lds    = __builtin_amdgcn_readfirstlane(base_lds + wave * WaveLoadBytes);
        const unsigned b_lds    = __builtin_amdgcn_readfirstlane(base_lds + ABytes + wave * WaveLoadBytes);
        const unsigned b_step   = static_cast<unsigned>(d.sb) * BK;
        const unsigned b_half   = static_cast<unsigned>(d.sb) * Tile::kWarpK;

        auto load = [&](int stage, int slot) {
            const unsigned slot_off = static_cast<unsigned>(slot * StageBytes);
            const unsigned a_soff   = static_cast<unsigned>(stage * BK);
            const unsigned b_soff   = static_cast<unsigned>(stage) * b_step;
#pragma unroll
            for (int q = 0; q < ALoads; ++q)
            {
                if constexpr (ABytes % BlockLoadBytes == 0)
                    direct_load_scalar(ar, a_vaddr[q], a_soff, a_lds + slot_off + q * BlockLoadBytes);
                else if (q != ALoads - 1 || wave * WaveLoadBytes < ABytes % BlockLoadBytes)
                    direct_load_scalar(ar, a_vaddr[q], a_soff,
                                       a_lds + slot_off + q * BlockLoadBytes);
            }
            direct_load_scalar(br, b_vaddr, b_soff, b_lds + slot_off);
            direct_load_scalar(br, b_vaddr, b_soff + b_half, b_lds + slot_off + BHalfBytes);
        };

        auto read_fixed = [&](auto slot, V2(&av0)[RM], V2(&av1)[RM], V2(&bv0)[RN], V2(&bv1)[RN]) {
            constexpr unsigned Offset = decltype(slot)::value * StageBytes;
#pragma unroll
            for (int c = 0; c < RN; c += BFragmentsPerRead)
            {
                const int n =
                        (wn * RN * Tile::kWarpN + c * Tile::kWarpN +
                         (lane % BFragmentsPerRead) * LoadBytes) ^
                        b_xor(lane / BFragmentsPerRead);
                const unsigned address = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(storage + (lane / BFragmentsPerRead) * BN + n));
                V4 v0, v1;
                asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                             : "=v"(v0)
                             : "v"(address), "n"(Offset + ABytes)
                             : "memory");
                asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                             : "=v"(v1)
                             : "v"(address), "n"(Offset + ABytes + BHalfBytes)
                             : "memory");
                bv0[c]     = V2{v0[0], v0[1]};
                bv0[c + 1] = V2{v0[2], v0[3]};
                bv1[c]     = V2{v1[0], v1[1]};
                bv1[c + 1] = V2{v1[2], v1[3]};
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int row  = wm * RM * Tile::kWarpM + r * Tile::kWarpM + (lane % Tile::kWarpM);
                const int swiz = ((row >> 1) & 3) * LoadBytes;
                const int k0   = ((lane / Tile::kWarpM) * Native::ABytesPerLane) ^ swiz;
                const int k1   = (Tile::kWarpK + (lane / Tile::kWarpM) * Native::ABytesPerLane) ^ swiz;
                const unsigned ad0 =
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * BK + k0));
                const unsigned ad1 =
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * BK + k1));
                asm volatile("ds_read_b64 %0, %1 offset:%2"
                             : "=v"(av0[r])
                             : "v"(ad0), "n"(Offset)
                             : "memory");
                asm volatile("ds_read_b64 %0, %1 offset:%2"
                             : "=v"(av1[r])
                             : "v"(ad1), "n"(Offset)
                             : "memory");
            }
        };

        auto compute = [&](V2(&av0)[RM], V2(&av1)[RM], V2(&bv0)[RN], V2(&bv1)[RN]) {
            if constexpr (Config::SetPriority)
                asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][c], av0[r], bv0[c]);
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][c], av1[r], bv1[c]);
            }
            if constexpr (Config::SetPriority)
                asm volatile("s_setprio 0" ::: "memory");
        };

        // With a half-block A load, the B-only waves issue one fewer VM operation per slot.
        auto wait_loads = [&](auto count) {
            constexpr int count_stages = decltype(count)::value;
            if constexpr (ABytes % BlockLoadBytes != 0)
            {
                if (wave * WaveLoadBytes >= ABytes % BlockLoadBytes)
                {
                    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(count_stages * (Loads - 1)) : "memory");
                    return;
                }
            }
            asm volatile("s_waitcnt vmcnt(%0)" : : "n"(count_stages * Loads) : "memory");
        };
        const int stages = d.k / BK;
        V2 av0[2][RM], av1[2][RM], bv0[2][RN], bv1[2][RN];
        load(0, 0);
        load(1, 1);
        if constexpr (Slots == 4)
        {
            load(2, 2);
            load(3, 3);
        }
        if constexpr (Slots == 2)
        {
            asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
        }
        else if constexpr (ABytes % BlockLoadBytes == 0)
            asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"n"(TwoLoads) : "memory");
        else
        {
            wait_loads(number<2>{});
            asm volatile("s_barrier" ::: "memory");
        }
        read_fixed(number<0>{}, av0[0], av1[0], bv0[0], bv1[0]);
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

        auto run_group4 = [&](auto group) {
            constexpr bool ComputeAfterBarrier = decltype(group)::value == 0;
            auto step4                         = [&](auto phase, auto tail, int stage) {
                constexpr int p       = decltype(phase)::value;
                constexpr int cur     = p & 1;
                constexpr int next    = (p + 1) & 1;
                constexpr int TailStages = decltype(tail)::value;
                const int remaining = TailStages < 0 ? stages - stage : TailStages;
                const bool read_next = TailStages == 0 || remaining > 1;
                const bool refill = TailStages == 0 || remaining > Slots;
                if (read_next)
                    read_fixed(number<(p + 1) % Slots>{}, av0[next], av1[next], bv0[next], bv1[next]);
                if (refill)
                    load(stage + Slots, p);
                __builtin_amdgcn_sched_barrier(0);
                if (read_next)
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(Reads) : "memory");
                else
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if constexpr (!ComputeAfterBarrier)
                {
                    compute(av0[cur], av1[cur], bv0[cur], bv1[cur]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                if constexpr (Slots == 2)
                {
                    // The next phase reads the refill and reuses the slot just read by peers.
                    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
                }
                else if constexpr (ABytes % BlockLoadBytes == 0)
                {
                    if (refill)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(TwoLoads) : "memory");
                    else if (remaining > 3)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(Loads) : "memory");
                    else
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
                else
                {
                    if (refill)
                        wait_loads(number<2>{});
                    else if (remaining > 3)
                        wait_loads(number<1>{});
                    else
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
                asm volatile("s_barrier" ::: "memory");
                if constexpr (ComputeAfterBarrier)
                {
                    compute(av0[cur], av1[cur], bv0[cur], bv1[cur]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            };
            int stage = 0;
            for (; stage + 2 * Slots <= stages; stage += Slots)
            {
                static_for<0, Slots, 1>{}([&](auto p) {
                    step4(p, number<0>{}, stage + p);
                });
            }
            // Select a full drain by its remaining phases, independent of input K.
            if (stages - stage == Slots)
            {
                static_for<0, Slots, 1>{}([&](auto p) {
                    step4(p, number<Slots - decltype(p)::value>{}, stage + p);
                });
                return;
            }
            static_for<0, Slots, 1>{}([&](auto p) {
                step4(p, number<-1>{}, stage + p);
            });
            stage += Slots;
            if (stage < stages)
            {
                static_for<0, Slots - 1, 1>{}([&](auto p) {
                    if (stage + p < stages)
                        step4(p, number<-1>{}, stage + p);
                });
            }
        };
        if (wave < 2)
            run_group4(number<0>{});
        else
            run_group4(number<1>{});
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        Int8NNDecode64Epilogue<Tile, StoreColumns, OutDataType>::run(
            d, storage, acc, mb, nb, wave, lane);
    }
};


} // namespace ck_tile
