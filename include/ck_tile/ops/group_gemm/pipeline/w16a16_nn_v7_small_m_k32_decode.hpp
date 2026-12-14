// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Unified K32 Direct-to-LDS V7 Decode pipelines for BF16 NN:
// - Bf16NNScheduleV7SmallM32K32    (5014): 32x128x32, 3-stage, 30KB LDS, 2 CTAs/CU
// - Bf16NNScheduleV7SmallMK32Pgr4  (5015): 64x128x32, 4-stage PGR4, 48KB LDS, 1 CTA/CU
// - Bf16NNScheduleV7M128K32        (5019): 128x128x32, 4-stage PGR4, 64KB LDS, 1 CTA/CU
// - Bf16NNScheduleV7SmallMK32S2A3B (5008): 64x128x32, asymmetric 2A+3B, 32KB LDS, 2 CTAs/CU
// - Bf16NNScheduleV7M128K32S2      (5009): 128x128x32, 2A+2B, 32KB LDS, 2 CTAs/CU
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_pipeline_common.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_small_m_pipeline.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
namespace ck_tile {

struct V7SmallM32K32Geometry
{
    static constexpr index_t kBlockM           = 32;
    static constexpr index_t kBlockN           = 128;
    static constexpr index_t kStageK           = 32;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 4;
    static constexpr index_t kThreads          = 256;
    static constexpr index_t kWaveTileM        = 16;
    static constexpr index_t kWaveTileN        = 64;
    static constexpr index_t kMTilesPerWave    = 1;
    static constexpr index_t kNTilesPerWave    = 4;
    static constexpr index_t kMmacPerStage     = kMTilesPerWave * kNTilesPerWave; // 4 (8 MMACs per K32)
    static constexpr index_t kNumStages        = 3;
    static constexpr index_t kOpRing           = 2;
    static constexpr index_t kPhaseCycle       = 6;
    static constexpr index_t kPrefetchDist     = 3;
    static constexpr index_t kLdsBytesA        = 2048;
    static constexpr index_t kLdsBytesB        = 8192;
    static constexpr index_t kLdsBytesPerStage = kLdsBytesA + kLdsBytesB; // 10240B
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage; // 30720B
};

namespace v7m32k32 {

template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(uint32_t base, v7u::vec4_bf16 (&out)[2])
{
    v7u::vec8_bf16 d0;
    asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                 : "=&v"(d0)
                 : "v"(base), "n"(Offset)
                 : "memory");
    out[0] = __builtin_shufflevector(d0, d0, 0, 1, 2, 3);
    out[1] = __builtin_shufflevector(d0, d0, 4, 5, 6, 7);
}

} // namespace v7m32k32

template <typename Problem, int FixedStages = 0>
struct Bf16NNScheduleV7SmallM32K32 : Bf16NNMatrixPipelineTraits<Problem, V7SmallM32K32Geometry, V7SmallMAccTile<V7SmallM32K32Geometry>>
{
    using G       = V7SmallM32K32Geometry;
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][2];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t b_pair;
        uint64_t a_pair;
        uint32_t a_rd;
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
        int wid;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
#pragma unroll
        for(index_t half = 0; half < 2; ++half)
        {
#pragma unroll
            for(index_t n = 0; n < G::kNTilesPerWave; ++n)
            {
                acc.v[n] = v7u::mmac_bf16(
                    a_bank[bank][half], b_bank[bank][half * G::kNTilesPerWave + n], acc.v[n]);
                if(half == 0 && n == 0)
                    v7u::set_prio<3>();
            }
        }
        v7u::set_prio<1>();
    }

    template <bool kLoadA>
    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        const uint32_t so_b =
            __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
        const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        if constexpr(kLoadA)
        {
            const uint32_t so_a =
                __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
            const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
            v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        }
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
        const uint32_t so_b2 =
            __builtin_amdgcn_readfirstlane(so_b + 4u * (uint32_t)s.b_stride_bytes);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b2, m0_b + 4096u);
    }

    template <int kPos,
              bool kLoadA,
              bool kBarrier = true,
              bool kSteady  = true,
              int kBankCur  = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 1) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 1) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(kSteady)
        {
            v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7m32k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            issue_loads<kLoadA>(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_all_buffer_data_arrived<false>(kLoadA ? 3 : 2);
            v7u::wait_lds_data_arrived<false>(0);
            if constexpr(kBarrier)
                v7u::wait_all_warp_arrived();
        }
        else
        {
            const bool do_read = (kt + 1) < (FixedStages > 0 ? FixedStages : s.n_stages);
            const bool do_load = (kt + G::kPrefetchDist) < (FixedStages > 0 ? FixedStages : s.n_stages);
            if(do_read)
            {
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7m32k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            if(do_load)
                issue_loads<kLoadA>(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            if(do_load)
            {
                v7u::wait_all_buffer_data_arrived<false>(kLoadA ? 3 : 2);
                v7u::wait_lds_data_arrived<false>(0);
                if constexpr(kBarrier)
                    v7u::wait_all_warp_arrived();
            }
            else if((kt + 2) < (FixedStages > 0 ? FixedStages : s.n_stages))
            {
                v7u::wait_all_buffer_data_arrived<false>(0);
                v7u::wait_lds_data_arrived<false>(0);
                if constexpr(kBarrier)
                    v7u::wait_all_warp_arrived();
            }
            else if(do_read)
            {
                v7u::wait_lds_data_arrived<false>(0);
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

template <typename Problem, int FixedStages>
CK_TILE_DEVICE void Bf16NNScheduleV7SmallM32K32<Problem, FixedStages>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;

    const index_t tid       = threadIdx.x;
    const int wid           = (int)(tid >> 6);
    const int lane          = (int)(tid & (G::kWaveSize - 1));
    const int wave_m        = wid >> 1;
    const int wave_n        = wid & 1;
    const int wave_m_start  = wave_m * (int)G::kWaveTileM;
    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i)
        acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.wid            = wid;
    S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;
    S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)((wid & 1) * 1024));
    S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

    // A = [M, K], K-contiguous (32x32 = 2048B loaded by waves 0 & 1)
    {
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_row_global   = m_block_start + (wid & 1) * 16 + (lane >> 2);
        const uint32_t a_kh      = (uint32_t)(lane & 3) ^ (uint32_t)((lane >> 3) & 3);
        const uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
        const uint32_t a_index =
            (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                ? (uint32_t)a_row_global
                : 0xffffffffu;
        S.a_pair = (uint64_t)a_index |
                   ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

        const uint32_t a_rho      = (uint32_t)(lane & 15);
        const uint32_t a_uu       = (uint32_t)(lane >> 4);
        const uint32_t a_rotation = ((a_rho >> 1) & 3u) * 16u;
        S.a_rd = (uint32_t)(wave_m_start * 64) + a_rho * 64u + ((a_uu * 16u) ^ a_rotation);
    }

    // B = [K, N], N-contiguous (32x128 = 8192B)
    {
        const uint32_t row   = (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t r16   = row & 15u;
        const uint32_t b_k   = (r16 & 3u) + 8u * (r16 >> 2);
        const uint32_t octet = (uint32_t)(lane & 15) ^ (4u * (r16 & 1u));
        const uint32_t col   = (uint32_t)n_block_start + 8u * octet;
        const uint32_t stride       = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        const uint32_t offset = b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair              = (uint64_t)b_k | ((uint64_t)offset << 32);
        S.b_rsrc              = make_buffer_rsrc(
            p.b_ptr, stride, (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r] =
            (uint32_t)G::kLdsBytesA + rk * (uint32_t)(G::kBlockN * 2) + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    int kt = 0;
    if(S.wid < 2)
    {
#pragma unroll
        for(index_t st = 0; st < G::kNumStages; ++st)
        {
            const int kStage    = (st < S.n_stages) ? (int)st : 0;
            const uint32_t slot = (uint32_t)(st * G::kLdsBytesPerStage);
            issue_loads<true>(S, kStage, slot);
        }
        wait_all_buffer_data_arrived<true>(3 * 2); // slot 0 landed, slots 1 & 2 in flight
        wait_all_warp_arrived();
        v7m32k32::read_a<G, 0>(S.a_rd, a_bank[0]);
        v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
        wait_all_buffer_data_arrived<true>(3); // slot 1 landed, slot 2 in flight
        wait_lds_data_arrived<false>(0);
        wait_all_warp_arrived();

        if constexpr(FixedStages > 0)
        {
            static_assert(FixedStages >= 9);
            constexpr int kSteadyEnd = ((FixedStages - (int)G::kPrefetchDist) / (int)G::kPhaseCycle) * (int)G::kPhaseCycle;
#pragma unroll 1
            for(; kt < kSteadyEnd; kt += (int)G::kPhaseCycle)
            {
                stage_step<0, true>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<1, true>(S, acc, a_bank, b_bank, kt + 1);
                stage_step<2, true>(S, acc, a_bank, b_bank, kt + 2);
                stage_step<3, true>(S, acc, a_bank, b_bank, kt + 3);
                stage_step<4, true>(S, acc, a_bank, b_bank, kt + 4);
                stage_step<5, true, false>(S, acc, a_bank, b_bank, kt + 5);
                wait_all_warp_arrived();
            }
            constexpr int kRem = FixedStages - kSteadyEnd;
            if constexpr(kRem > 0) stage_step<0, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 0);
            if constexpr(kRem > 1) stage_step<1, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 1);
            if constexpr(kRem > 2) stage_step<2, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 2);
            if constexpr(kRem > 3) stage_step<3, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 3);
            if constexpr(kRem > 4) stage_step<4, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 4);
            if constexpr(kRem > 5) stage_step<5, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 5);
            if constexpr(kRem > 6) stage_step<0, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 6);
            if constexpr(kRem > 7) stage_step<1, true, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 7);
            return;
        }

#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle + (int)G::kPrefetchDist <= S.n_stages); go;)
        {
            stage_step<0, true>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, true>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, true>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, true>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, true>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, true, false>(S, acc, a_bank, b_bank, kt + 5);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle + (int)G::kPrefetchDist <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<0, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, true, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    }
    else
    {
#pragma unroll
        for(index_t st = 0; st < G::kNumStages; ++st)
        {
            const int kStage    = (st < S.n_stages) ? (int)st : 0;
            const uint32_t slot = (uint32_t)(st * G::kLdsBytesPerStage);
            issue_loads<false>(S, kStage, slot);
        }
        wait_all_buffer_data_arrived<true>(2 * 2); // slot 0 landed, slots 1 & 2 in flight
        wait_all_warp_arrived();
        v7m32k32::read_a<G, 0>(S.a_rd, a_bank[0]);
        v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
        wait_all_buffer_data_arrived<true>(2); // slot 1 landed, slot 2 in flight
        wait_lds_data_arrived<false>(0);
        wait_all_warp_arrived();

        if constexpr(FixedStages > 0)
        {
            static_assert(FixedStages >= 9);
            constexpr int kSteadyEnd = ((FixedStages - (int)G::kPrefetchDist) / (int)G::kPhaseCycle) * (int)G::kPhaseCycle;
#pragma unroll 1
            for(; kt < kSteadyEnd; kt += (int)G::kPhaseCycle)
            {
                stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
                stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
                stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
                stage_step<4, false>(S, acc, a_bank, b_bank, kt + 4);
                stage_step<5, false, false>(S, acc, a_bank, b_bank, kt + 5);
                wait_all_warp_arrived();
            }
            constexpr int kRem = FixedStages - kSteadyEnd;
            if constexpr(kRem > 0) stage_step<0, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 0);
            if constexpr(kRem > 1) stage_step<1, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 1);
            if constexpr(kRem > 2) stage_step<2, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 2);
            if constexpr(kRem > 3) stage_step<3, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 3);
            if constexpr(kRem > 4) stage_step<4, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 4);
            if constexpr(kRem > 5) stage_step<5, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 5);
            if constexpr(kRem > 6) stage_step<0, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 6);
            if constexpr(kRem > 7) stage_step<1, false, true, false>(S, acc, a_bank, b_bank, kSteadyEnd + 7);
            return;
        }

#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle + (int)G::kPrefetchDist <= S.n_stages); go;)
        {
            stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, false>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, false, false>(S, acc, a_bank, b_bank, kt + 5);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle + (int)G::kPrefetchDist <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<0, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, false, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    }
}

template <index_t TileN, int Waves = 4>
struct V7SmallMK32Pgr4Geometry
{
    static constexpr index_t kBlockM           = 64;
    static constexpr index_t kBlockN           = TileN;
    static constexpr index_t kStageK           = 32;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = Waves;
    static constexpr index_t kThreads          = Waves * 64;
    static constexpr index_t kWaveTileM        = 64 / (Waves / 2);
    static constexpr index_t kWaveTileN        = TileN / 2;
    static constexpr index_t kMTilesPerWave    = kWaveTileM / 16;
    static constexpr index_t kNTilesPerWave    = TileN / 32;
    static constexpr index_t kMmacPerStage     = kMTilesPerWave * kNTilesPerWave;
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + 2 * (TileN / 64);
    static constexpr index_t kLoadsPerStage    = (Waves == 8) ? 2 : (1 + (TileN / 64));
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 2;
    static constexpr index_t kPhaseCycle       = 4;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kLdsBytesA        = 4096;
    static constexpr index_t kLdsBytesB        = 32 * TileN * 2;
    static constexpr index_t kLdsBytesPerStage = kLdsBytesA + kLdsBytesB;
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage;
};

template <typename Problem, index_t TileN, bool kSlcB = false, int FixedStages = 0, int Waves = 4,
          bool ByteOffsetB = false, bool WaitBeforeMmac = false, bool TransposeMmac = false>
struct Bf16NNScheduleV7SmallMK32Pgr4 : Bf16NNMatrixPipelineTraits<Problem, V7SmallMK32Pgr4Geometry<TileN, Waves>, V7SmallMAccTile<V7SmallMK32Pgr4Geometry<TileN, Waves>>>
{
    using G = V7SmallMK32Pgr4Geometry<TileN, Waves>;
    static_assert(TileN == 128 || TileN == 64);
    static_assert(Waves == 4 || (Waves == 8 && TileN == 128));
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        std::conditional_t<ByteOffsetB, uint32_t, uint64_t> b_address;
        uint64_t a_pair;
        uint32_t a_rd[G::kMTilesPerWave];
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
#pragma unroll
        for(index_t i = 0; i < 2 * G::kMmacPerStage; ++i)
        {
            const index_t half = i / G::kMmacPerStage;
            const index_t tile = i % G::kMmacPerStage;
            const index_t m    = tile / G::kNTilesPerWave;
            const index_t n    = tile % G::kNTilesPerWave;
            const auto a = a_bank[bank][half * G::kMTilesPerWave + m];
            const auto b = b_bank[bank][half * G::kNTilesPerWave + n];
            if constexpr(TransposeMmac)
                acc.v[tile] = v7u::mmac_bf16(b, a, acc.v[tile]);
            else
                acc.v[tile] = v7u::mmac_bf16(a, b, acc.v[tile]);
            if(i == 0)
                v7u::set_prio<3>();
        }
        v7u::set_prio<1>();
    }

    template <bool BFirst = false>
    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
        const uint32_t so_b =
            __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
        const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
        const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        auto emit_a = [&]() {
            if constexpr(Waves == 8)
            {
                if((threadIdx.x >> 6) < 4)
                    v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
            }
            else
                v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        };
        auto emit_b = [&]() {
            if constexpr(ByteOffsetB)
            {
                static_assert(!kSlcB && G::kBlockN == 128 && Waves == 4);
                const uint32_t second = s.b_address + 4u * static_cast<uint32_t>(s.b_stride_bytes);
                v7u::buffer_load_dwordx4_offen_lds(s.b_rsrc, s.b_address, so_b, m0_b);
                v7u::buffer_load_dwordx4_offen_lds(s.b_rsrc, second, so_b, m0_b + 4096u);
            }
            else if constexpr(kSlcB)
            {
                v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_address, so_b, m0_b);
                if constexpr(G::kBlockN == 128 && Waves == 4)
                {
                    const uint32_t so_b2 =
                        __builtin_amdgcn_readfirstlane(so_b + 4u * (uint32_t)s.b_stride_bytes);
                    v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_address, so_b2, m0_b + 4096u);
                }
            }
            else
            {
                v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_address, so_b, m0_b);
                if constexpr(G::kBlockN == 128 && Waves == 4)
                {
                    const uint32_t so_b2 =
                        __builtin_amdgcn_readfirstlane(so_b + 4u * (uint32_t)s.b_stride_bytes);
                    v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_address, so_b2, m0_b + 4096u);
                }
            }
        };
        if constexpr(BFirst)
        {
            emit_b();
            emit_a();
        }
        else
        {
            emit_a();
            emit_b();
        }
    }

    template <int kPos,
              bool kSteady      = true,
              int kBankCur      = kPos % G::kOpRing,
              int kBankNext     = (kPos + 1) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 1) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void
    stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        auto read_a_slot = [&](auto& out) {
            if constexpr(G::kMTilesPerWave == 1)
                v7m32k32::read_a<G, kReadSlot>(s.a_rd[0], out);
            else
                v7k32::read_a<G, kReadSlot>(s.a_rd, out);
        };
        auto wait_buf_2 = [&]() {
            if constexpr(Waves == 8)
            {
                if((threadIdx.x >> 6) < 4)
                    v7u::wait_all_buffer_data_arrived<false>(4);
                else
                    v7u::wait_all_buffer_data_arrived<false>(2);
            }
            else
                v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
        };
        auto wait_buf_1 = [&]() {
            if constexpr(Waves == 8)
            {
                if((threadIdx.x >> 6) < 4)
                    v7u::wait_all_buffer_data_arrived<false>(2);
                else
                    v7u::wait_all_buffer_data_arrived<false>(1);
            }
            else
                v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
        };
        if constexpr(kSteady)
        {
            v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            read_a_slot(a_bank[kBankNext]);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            issue_loads(s, kt + G::kPrefetchDist, kLoadSlot);
            if constexpr(WaitBeforeMmac)
            {
                // Publish the next LDS panel before computing from the current register bank.
                wait_buf_2();
                v7u::wait_all_warp_arrived();
                mmac_tile(acc, a_bank, b_bank, kBankCur);
            }
            else
            {
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                wait_buf_2();
                v7u::wait_all_warp_arrived();
            }
        }
        else
        {
            const bool do_read = (kt + 1) < s.n_stages;
            if(do_read)
            {
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                read_a_slot(a_bank[kBankNext]);
            }
            if(do_read)
                v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            else
                v7u::wait_lds_data_arrived<false>(0);
            if(kt + G::kPrefetchDist < s.n_stages)
                issue_loads(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            if(kt + G::kPrefetchDist < s.n_stages)
            {
                wait_buf_2();
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 3 < s.n_stages)
            {
                wait_buf_1();
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 2 < s.n_stages)
            {
                v7u::wait_all_buffer_data_arrived<false>(0);
                v7u::wait_all_warp_arrived();
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

template <typename Problem, index_t TileN, bool kSlcB, int FixedStages, int Waves, bool ByteOffsetB, bool WaitBeforeMmac, bool TransposeMmac>
CK_TILE_DEVICE void Bf16NNScheduleV7SmallMK32Pgr4<Problem, TileN, kSlcB, FixedStages, Waves, ByteOffsetB, WaitBeforeMmac, TransposeMmac>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;

    const index_t tid       = threadIdx.x;
    const int wid           = (int)(tid >> 6);
    const int lane          = (int)(tid & (G::kWaveSize - 1));
    const int wave_m        = wid >> 1;
    const int wave_n        = wid & 1;
    const int wave_m_start  = wave_m * (int)G::kWaveTileM;
    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i)
        acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;
    S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)((wid & 3) * 1024));
    S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

    // B = [K, N], N-contiguous (setup before A so stage-0 B can fire first)
    {
        constexpr bool narrow = G::kBlockN == 64;
        const uint32_t row    = narrow ? (uint32_t)(tid >> 3) : (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t r16    = row & 15u;
        const uint32_t b_k    = (r16 & 3u) + 8u * (r16 >> 2) + ((narrow || Waves == 8) ? 4u * (row >> 4) : 0u);
        const uint32_t octet  = (uint32_t)(lane & (narrow ? 7 : 15)) ^ (4u * (r16 & 1u));
        const uint32_t col    = (uint32_t)n_block_start + 8u * octet;
        const uint32_t pitch = static_cast<uint32_t>(S.b_stride_bytes);
        const uint32_t stride = ByteOffsetB ? 0u : v7u::fast_srd_stride(pitch);
        const uint32_t offset = b_k * (pitch - stride) + col * 2u;
        if constexpr(ByteOffsetB)
            S.b_address = offset;
        else
            S.b_address = static_cast<uint64_t>(b_k) | (static_cast<uint64_t>(offset) << 32);
        S.b_rsrc = make_buffer_rsrc(
            p.b_ptr, stride, static_cast<uint32_t>(static_cast<int64_t>(p.k) * pitch), false);
    }

    // A = [M, K], K-contiguous
    {
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_row_global   = m_block_start + (wid & 3) * 16 + (lane >> 2);
        const uint32_t a_kh      = (uint32_t)(lane & 3) ^ (uint32_t)((lane >> 3) & 3);
        uint32_t a_stride_desc   = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
        const uint32_t a_index =
            (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                ? (uint32_t)a_row_global
                : 0xffffffffu;
        S.a_pair = (uint64_t)a_index |
                   ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

        const uint32_t a_rho      = (uint32_t)(lane & 15);
        const uint32_t a_uu       = (uint32_t)(lane >> 4);
        const uint32_t a_rotation = ((a_rho >> 1) & 3u) * 16u;
        S.a_rd[0] = (uint32_t)(wave_m_start * 64) + a_rho * 64u + ((a_uu * 16u) ^ a_rotation);
        if constexpr(G::kMTilesPerWave > 1)
            S.a_rd[1] = S.a_rd[0] + 1024u;
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r] =
            (uint32_t)G::kLdsBytesA + rk * (uint32_t)(G::kBlockN * 2) + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    if constexpr(FixedStages > 0)
    {
        static_assert(FixedStages >= 8 && (FixedStages % 4 == 0));
        issue_loads<true>(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        if constexpr(Waves == 8)
        {
            if(wid < 4) wait_all_buffer_data_arrived<true>(4);
            else wait_all_buffer_data_arrived<true>(2);
        }
        else
            wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        if constexpr(G::kMTilesPerWave == 1)
            v7m32k32::read_a<G, 0>(S.a_rd[0], a_bank[0]);
        else
            v7k32::read_a<G, 0>(S.a_rd, a_bank[0]);
        v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);

        int kt = 0;
#pragma unroll 1
        for(; kt + 7 < FixedStages; kt += (int)G::kPhaseCycle)
        {
            stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        }
        stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
        return;
    }

    if(S.n_stages >= 4)
    {
        issue_loads<true>(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        if constexpr(Waves == 8)
        {
            if(wid < 4) wait_all_buffer_data_arrived<true>(4);
            else wait_all_buffer_data_arrived<true>(2);
        }
        else
            wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        if constexpr(G::kMTilesPerWave == 1)
            v7m32k32::read_a<G, 0>(S.a_rd[0], a_bank[0]);
        else
            v7k32::read_a<G, 0>(S.a_rd, a_bank[0]);
        v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
    }
    else
    {
        for(int kt = 0; kt < S.n_stages; ++kt)
        {
            const uint32_t slot = (uint32_t)((kt % G::kNumStages) * G::kLdsBytesPerStage);
            issue_loads(S, kt, slot);
            wait_all_buffer_data_arrived<true>(0);
            wait_all_warp_arrived();
            auto read_a_short = [&](auto off_tag) {
                if constexpr(G::kMTilesPerWave == 1)
                    v7m32k32::read_a<G, decltype(off_tag)::value>(S.a_rd[0], a_bank[0]);
                else
                    v7k32::read_a<G, decltype(off_tag)::value>(S.a_rd, a_bank[0]);
            };
            if(kt == 0)
            {
                read_a_short(std::integral_constant<uint32_t, 0>{});
                v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
            }
            else if(kt == 1)
            {
                read_a_short(std::integral_constant<uint32_t, 1 * G::kLdsBytesPerStage>{});
                v7k32::read_b<G, 1 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
            }
            else
            {
                read_a_short(std::integral_constant<uint32_t, 2 * G::kLdsBytesPerStage>{});
                v7k32::read_b<G, 2 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
            }
            wait_lds_data_arrived<false>(0);
            mmac_tile(acc, a_bank, b_bank, 0);
            wait_all_warp_arrived();
        }
        return;
    }

    int kt = 0;
#pragma unroll 1
    for(bool go = (kt + 7 < S.n_stages); go;)
    {
        stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        kt += (int)G::kPhaseCycle;
        go = (kt + 7 < S.n_stages);
    }
    if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
}

template <index_t TileN>
struct V7M128K32Geometry
{
    static constexpr index_t kBlockM           = 128;
    static constexpr index_t kBlockN           = TileN;
    static constexpr index_t kStageK           = 32;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 4;
    static constexpr index_t kThreads          = 256;
    static constexpr index_t kWaveTileM        = 64;
    static constexpr index_t kWaveTileN        = TileN / 2;
    static constexpr index_t kMTilesPerWave    = 4;
    static constexpr index_t kNTilesPerWave    = TileN / 32;
    static constexpr index_t kMmacPerStage     = kMTilesPerWave * kNTilesPerWave;
    static constexpr index_t kReadsPerStage    = 4 + 2 * (TileN / 64); // 8 for N=128
    static constexpr index_t kLoadsPerStage    = 2 + (TileN / 64);     // 4 for N=128
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 2;
    static constexpr index_t kPhaseCycle       = 4;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kLdsBytesA        = 8192;
    static constexpr index_t kLdsBytesB        = 32 * TileN * 2;
    static constexpr index_t kLdsBytesPerStage = kLdsBytesA + kLdsBytesB;
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage;
};

namespace v7m128k32 {

template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(const uint32_t (&base)[G::kMTilesPerWave],
                           v7u::vec4_bf16 (&out)[2 * G::kMTilesPerWave])
{
    if constexpr(G::kMTilesPerWave == 2)
    {
        v7u::vec8_bf16 d0, d1;
        asm volatile("ds_read_b128 %0, %2 offset:%4\n\t"
                     "ds_read_b128 %1, %3 offset:%4\n"
                     : "=&v"(d0), "=&v"(d1)
                     : "v"(base[0]), "v"(base[1]), "n"(Offset) : "memory");
        out[0] = __builtin_shufflevector(d0, d0, 0, 1, 2, 3);
        out[1] = __builtin_shufflevector(d1, d1, 0, 1, 2, 3);
        out[2] = __builtin_shufflevector(d0, d0, 4, 5, 6, 7);
        out[3] = __builtin_shufflevector(d1, d1, 4, 5, 6, 7);
    }
    else
    {
        static_assert(G::kMTilesPerWave == 4);

    v7u::vec8_bf16 d0, d1, d2, d3;
    asm volatile("ds_read_b128 %0, %4 offset:%8\n\t"
                 "ds_read_b128 %1, %5 offset:%8\n\t"
                 "ds_read_b128 %2, %6 offset:%8\n\t"
                 "ds_read_b128 %3, %7 offset:%8\n"
                 : "=&v"(d0), "=&v"(d1), "=&v"(d2), "=&v"(d3)
                 : "v"(base[0]), "v"(base[1]), "v"(base[2]), "v"(base[3]), "n"(Offset)
                 : "memory");
    out[0] = __builtin_shufflevector(d0, d0, 0, 1, 2, 3);
    out[1] = __builtin_shufflevector(d1, d1, 0, 1, 2, 3);
    out[2] = __builtin_shufflevector(d2, d2, 0, 1, 2, 3);
    out[3] = __builtin_shufflevector(d3, d3, 0, 1, 2, 3);
    out[4] = __builtin_shufflevector(d0, d0, 4, 5, 6, 7);
    out[5] = __builtin_shufflevector(d1, d1, 4, 5, 6, 7);
    out[6] = __builtin_shufflevector(d2, d2, 4, 5, 6, 7);
    out[7] = __builtin_shufflevector(d3, d3, 4, 5, 6, 7);
    }
}

} // namespace v7m128k32

CK_TILE_HOST_DEVICE constexpr uint32_t v7_fixed_srd_stride(uint32_t pitch_bytes)
{
    uint32_t s = 64u;
    while(s * 2u <= pitch_bytes && s * 2u <= 0x3fffu)
        s *= 2u;
    return s;
}

template <typename Problem, index_t TileN, bool kSlcB = false, int FixedLda = 0, int FixedLdb = 0, int FixedStages = 0>
struct Bf16NNScheduleV7M128K32 : Bf16NNMatrixPipelineTraits<Problem, V7M128K32Geometry<TileN>, V7SmallMAccTile<V7M128K32Geometry<TileN>>>
{
    using G = V7M128K32Geometry<TileN>;
    static_assert(TileN == 64 || TileN == 128);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t b_pair;
        uint64_t a_pair[2];
        uint32_t a_rd[4];
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
#pragma unroll
        for(index_t i = 0; i < 2 * G::kMmacPerStage; ++i)
        {
            const index_t half = i / G::kMmacPerStage;
            const index_t tile = i % G::kMmacPerStage;
            const index_t m    = tile / G::kNTilesPerWave;
            const index_t n    = tile % G::kNTilesPerWave;
            acc.v[tile] = v7u::mmac_bf16(a_bank[bank][half * G::kMTilesPerWave + m],
                                         b_bank[bank][half * G::kNTilesPerWave + n],
                                         acc.v[tile]);
            if(i == 0)
                v7u::set_prio<3>();
        }
        v7u::set_prio<1>();
    }

    template <bool BFirst = false>
    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        const uint32_t b_stride_b =
            FixedLdb > 0 ? (uint32_t)(FixedLdb * 2) : (uint32_t)s.b_stride_bytes;
        const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
        const uint32_t so_b =
            __builtin_amdgcn_readfirstlane((uint32_t)((uint32_t)(kStage * G::kStageK) * b_stride_b));
        const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
        const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        auto emit_a = [&]() {
            v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair[0], so_a, m0_a);
            v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair[1], so_a, m0_a + 4096u);
        };
        auto emit_b = [&]() {
            if constexpr(kSlcB)
            {
                v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b, m0_b);
                if constexpr(G::kBlockN == 128)
                {
                    const uint32_t so_b2 =
                        __builtin_amdgcn_readfirstlane(so_b + 4u * b_stride_b);
                    v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b2, m0_b + 4096u);
                }
            }
            else
            {
                v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
                if constexpr(G::kBlockN == 128)
                {
                    const uint32_t so_b2 =
                        __builtin_amdgcn_readfirstlane(so_b + 4u * b_stride_b);
                    v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b2, m0_b + 4096u);
                }
            }
        };
        if constexpr(BFirst)
        {
            emit_b();
            emit_a();
        }
        else
        {
            emit_a();
            emit_b();
        }
    }

    template <int kPos,
              bool kSteady      = true,
              int kBankCur      = kPos % G::kOpRing,
              int kBankNext     = (kPos + 1) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 1) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void
    stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(kSteady)
        {
            v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            issue_loads(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_lds_data_arrived<false>(0);
            v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
            v7u::wait_all_warp_arrived();
        }
        else
        {
            const bool do_read = (kt + 1) < (FixedStages > 0 ? FixedStages : s.n_stages);
            if(do_read)
            {
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            if(kt + G::kPrefetchDist < (FixedStages > 0 ? FixedStages : s.n_stages))
                issue_loads(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_lds_data_arrived<false>(0);
            if(kt + G::kPrefetchDist < (FixedStages > 0 ? FixedStages : s.n_stages))
            {
                v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 3 < (FixedStages > 0 ? FixedStages : s.n_stages))
            {
                v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 2 < (FixedStages > 0 ? FixedStages : s.n_stages))
            {
                v7u::wait_all_buffer_data_arrived<false>(0);
                v7u::wait_all_warp_arrived();
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

template <typename Problem, index_t TileN, bool kSlcB, int FixedLda, int FixedLdb, int FixedStages>
CK_TILE_DEVICE void Bf16NNScheduleV7M128K32<Problem, TileN, kSlcB, FixedLda, FixedLdb, FixedStages>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;

    const index_t tid       = threadIdx.x;
    const int wid           = (int)(tid >> 6);
    const int lane          = (int)(tid & (G::kWaveSize - 1));
    const int wave_m        = wid >> 1;
    const int wave_n        = wid & 1;
    const int wave_m_start  = wave_m * (int)G::kWaveTileM;
    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i)
        acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
    S.b_stride_bytes = FixedLdb > 0 ? FixedLdb * 2 : (int)p.b_stride * 2;
    S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
    S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

    // B = [K, N], N-contiguous (issue setup before A so stage-0 B can start earliest)
    {
        constexpr bool narrow = G::kBlockN == 64;
        const uint32_t row    = narrow ? (uint32_t)(tid >> 3) : (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t r16    = row & 15u;
        const uint32_t b_k    = (r16 & 3u) + 8u * (r16 >> 2) + (narrow ? 4u * (row >> 4) : 0u);
        const uint32_t octet  = (uint32_t)(lane & (narrow ? 7 : 15)) ^ (4u * (r16 & 1u));
        const uint32_t col    = (uint32_t)n_block_start + 8u * octet;
        const uint32_t b_pitch = FixedLdb > 0 ? (uint32_t)(FixedLdb * 2) : (uint32_t)S.b_stride_bytes;
        uint32_t stride       = v7u::fast_srd_stride(b_pitch);
        if constexpr(FixedLdb > 0)
        {
            constexpr uint32_t kBStride = v7_fixed_srd_stride((uint32_t)(FixedLdb * 2));
            stride = kBStride;
        }
        const uint32_t offset = b_k * (b_pitch - stride) + col * 2u;
        S.b_pair              = (uint64_t)b_k | ((uint64_t)offset << 32);
        S.b_rsrc              = make_buffer_rsrc(
            p.b_ptr, stride, (uint32_t)((int64_t)p.k * b_pitch), false);
    }

    // A = [M, K], K-contiguous (128x32 = 8192B: 2 loads of 64 rows each, no slc for L2 reuse)
    {
        const int a_stride_bytes = FixedLda > 0 ? FixedLda * 2 : (int)p.a_stride * 2;
        const uint32_t a_kh      = (uint32_t)(lane & 3) ^ (uint32_t)((lane >> 3) & 3);
        uint32_t a_stride_desc   = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        if constexpr(FixedLda > 0)
        {
            constexpr uint32_t kAStride = v7_fixed_srd_stride((uint32_t)(FixedLda * 2));
            a_stride_desc = kAStride;
        }
        const uint32_t a_off_rem    = (uint32_t)a_stride_bytes - a_stride_desc;
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

#pragma unroll
        for(int h = 0; h < 2; ++h)
        {
            const int a_row_global = m_block_start + h * 64 + wid * 16 + (lane >> 2);
            const uint32_t a_index =
                (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                    ? (uint32_t)a_row_global
                    : 0xffffffffu;
            S.a_pair[h] = (uint64_t)a_index |
                          ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
        }

        const uint32_t a_rho      = (uint32_t)(lane & 15);
        const uint32_t a_uu       = (uint32_t)(lane >> 4);
        const uint32_t a_rotation = ((a_rho >> 1) & 3u) * 16u;
        const uint32_t a_base     = (uint32_t)(wave_m_start * 64) + a_rho * 64u + ((a_uu * 16u) ^ a_rotation);
#pragma unroll
        for(int m = 0; m < 4; ++m)
            S.a_rd[m] = a_base + (uint32_t)(m * 1024);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r] =
            (uint32_t)G::kLdsBytesA + rk * (uint32_t)(G::kBlockN * 2) + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    if constexpr(FixedStages > 0)
    {
        static_assert(FixedStages >= 8 && (FixedStages % 4 == 0));
        issue_loads<true>(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
        v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);

        int kt = 0;
#pragma unroll 1
        for(; kt + 7 < FixedStages; kt += (int)G::kPhaseCycle)
        {
            stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        }
        stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
        return;
    }

    if(S.n_stages >= 4)
    {
        issue_loads<true>(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
        v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
    }
    else
    {
        for(int kt = 0; kt < S.n_stages; ++kt)
        {
            const uint32_t slot = (uint32_t)((kt % G::kNumStages) * G::kLdsBytesPerStage);
            issue_loads(S, kt, slot);
            wait_all_buffer_data_arrived<true>(0);
            wait_all_warp_arrived();
            if(kt == 0)
            {
                v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
                v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
            }
            else if(kt == 1)
            {
                v7m128k32::read_a<G, 1 * G::kLdsBytesPerStage>(S.a_rd, a_bank[0]);
                v7k32::read_b<G, 1 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
            }
            else
            {
                v7m128k32::read_a<G, 2 * G::kLdsBytesPerStage>(S.a_rd, a_bank[0]);
                v7k32::read_b<G, 2 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
            }
            wait_lds_data_arrived<false>(0);
            mmac_tile(acc, a_bank, b_bank, 0);
            wait_all_warp_arrived();
        }
        return;
    }

    int kt = 0;
#pragma unroll 1
    for(bool go = (kt + 7 < S.n_stages); go;)
    {
        stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        kt += (int)G::kPhaseCycle;
        go = (kt + 7 < S.n_stages);
    }
    if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
}

struct V7SmallMK32S2A3BGeometry
{
    static constexpr index_t kBlockM        = 64;
    static constexpr index_t kBlockN        = 128;
    static constexpr index_t kStageK        = 32;
    static constexpr index_t kWaveSize      = 64;
    static constexpr index_t kWaves         = 4;
    static constexpr index_t kThreads       = 256;
    static constexpr index_t kWaveTileM     = 32;
    static constexpr index_t kWaveTileN     = 64;
    static constexpr index_t kMTilesPerWave = 2;
    static constexpr index_t kNTilesPerWave = 4;
    static constexpr index_t kMmacPerStage  = kMTilesPerWave * kNTilesPerWave;
    static constexpr index_t kReadsPerStage = 6;
    static constexpr index_t kNumStagesA    = 2;
    static constexpr index_t kNumStagesB    = 3;
    static constexpr index_t kOpRing        = 2;
    static constexpr index_t kPhaseCycle    = 6;
    static constexpr index_t kLdsBytesA     = 4096;
    static constexpr index_t kLdsBytesB     = 8192;
    static constexpr index_t kLdsBaseB      = kNumStagesA * kLdsBytesA; // 8192
    static constexpr index_t kLdsBytes      = kLdsBaseB + kNumStagesB * kLdsBytesB; // 32768
};

template <typename Problem, bool kSlcB = false, int FixedStages = 0,
          bool kSingleRow = false, bool kPrioritizeWaves = true>
struct Bf16NNScheduleV7SmallMK32S2A3B : Bf16NNMatrixPipelineTraits<Problem, V7SmallMK32S2A3BGeometry, V7SmallMAccTile<V7SmallMK32S2A3BGeometry>>
{
    using G       = V7SmallMK32S2A3BGeometry;
    using AccTile = V7SmallMAccTile<G>;
    static_assert(!kSingleRow || FixedStages == 7168 / G::kStageK);
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t b_pair;
        uint64_t a_pair;
        uint32_t a_rd[2];
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
#pragma unroll
        for(index_t i = 0; i < 2 * G::kMmacPerStage; ++i)
        {
            const index_t half = i / G::kMmacPerStage;
            const index_t tile = i % G::kMmacPerStage;
            const index_t m    = tile / G::kNTilesPerWave;
            const index_t n    = tile % G::kNTilesPerWave;
            acc.v[tile]        = v7u::mmac_bf16(a_bank[bank][half * G::kMTilesPerWave + m],
                                         b_bank[bank][half * G::kNTilesPerWave + n],
                                         acc.v[tile]);
            if constexpr(kPrioritizeWaves)
            {
                if(i == 0)
                    v7u::set_prio<3>();
            }
        }
        if constexpr(kPrioritizeWaves)
            v7u::set_prio<1>();
    }

    template <uint32_t Offset>
    CK_TILE_DEVICE static void read_a(const Addr& s,
                                     v7u::vec4_bf16 (&out)[2 * G::kMTilesPerWave])
    {
        if constexpr(kSingleRow)
        {
            // The second M tile of every wave contains only out-of-bounds rows.
            v7u::vec8_bf16 data;
            asm volatile("ds_read_b128 %0, %1 offset:%2"
                         : "=&v"(data) : "v"(s.a_rd[0]), "n"(Offset) : "memory");
            const v7u::vec4_bf16 zeros{0, 0, 0, 0};
            out[0] = __builtin_shufflevector(data, data, 0, 1, 2, 3);
            out[1] = zeros;
            out[2] = __builtin_shufflevector(data, data, 4, 5, 6, 7);
            out[3] = zeros;
        }
        else
            v7k32::read_a<G, Offset>(s.a_rd, out);
    }

    CK_TILE_DEVICE static void issue_load_a(const Addr& s, int kStage, uint32_t slot_a)
    {
        const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
        const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot_a);
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
    }

    CK_TILE_DEVICE static void issue_load_b(const Addr& s, int kStage, uint32_t slot_b)
    {
        const uint32_t so_b =
            __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
        const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot_b);
        const uint32_t so_b2 =
            __builtin_amdgcn_readfirstlane(so_b + 4u * (uint32_t)s.b_stride_bytes);
        if constexpr(kSlcB)
        {
            v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b, m0_b);
            v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b2, m0_b + 4096u);
        }
        else
        {
            v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
            v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b2, m0_b + 4096u);
        }
    }

    template <int kPos,
              bool kSteady       = true,
              int kBankCur       = kPos % G::kOpRing,
              int kBankNext      = (kPos + 1) % G::kOpRing,
              uint32_t kReadSlotA = (uint32_t)(((kPos + 1) % G::kNumStagesA) * G::kLdsBytesA),
              uint32_t kLoadSlotA = (uint32_t)((kPos % G::kNumStagesA) * G::kLdsBytesA),
              uint32_t kReadSlotB = (uint32_t)(((kPos + 1) % G::kNumStagesB) * G::kLdsBytesB),
              uint32_t kLoadSlotB = (uint32_t)((kPos % G::kNumStagesB) * G::kLdsBytesB)>
    CK_TILE_DEVICE static void
    stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(kSteady)
        {
            v7k32::read_b<G, kReadSlotB>(s.b_rb, b_bank[kBankNext]);
            read_a<kReadSlotA>(s, a_bank[kBankNext]);
            issue_load_a(s, kt + 2, kLoadSlotA);
            issue_load_b(s, kt + 3, kLoadSlotB);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_lds_data_arrived<false>(0);
            v7u::wait_all_buffer_data_arrived<false>(2);
            v7u::wait_all_warp_arrived();
        }
        else
        {
            const bool do_read = (kt + 1) < (FixedStages > 0 ? FixedStages : s.n_stages);
            if(do_read)
            {
                v7k32::read_b<G, kReadSlotB>(s.b_rb, b_bank[kBankNext]);
                read_a<kReadSlotA>(s, a_bank[kBankNext]);
            }
            if(kt + 2 < (FixedStages > 0 ? FixedStages : s.n_stages))
                issue_load_a(s, kt + 2, kLoadSlotA);
            if(kt + 3 < (FixedStages > 0 ? FixedStages : s.n_stages))
                issue_load_b(s, kt + 3, kLoadSlotB);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_lds_data_arrived<false>(0);
            if(kt + 3 < (FixedStages > 0 ? FixedStages : s.n_stages))
            {
                v7u::wait_all_buffer_data_arrived<false>(2);
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 2 < (FixedStages > 0 ? FixedStages : s.n_stages))
            {
                v7u::wait_all_buffer_data_arrived<false>(0);
                v7u::wait_all_warp_arrived();
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        using namespace v7u_detail;
        (void)smem;

        const index_t tid       = threadIdx.x;
        const int wid           = (int)(tid >> 6);
        const int lane          = (int)(tid & (G::kWaveSize - 1));
        const int wave_m        = wid >> 1;
        const int wave_n        = wid & 1;
        const int wave_m_start  = wave_m * (int)G::kWaveTileM;
        const int m_block_start = p.m_start;
        const int n_block_start = p.n_start;

#pragma unroll
        for(index_t i = 0; i < G::kMmacPerStage; ++i)
            acc.v[i] = vec4_fp32{0, 0, 0, 0};

        Addr S;
        S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
        S.b_stride_bytes = (int)p.b_stride * 2;
        S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
        S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBaseB + wid * 1024));

        // A = [M, K], K-contiguous
        {
            const int a_stride_bytes = (int)p.a_stride * 2;
            const int a_row_global   = m_block_start + wid * 16 + (lane >> 2);
            const uint32_t a_kh      = (uint32_t)(lane & 3) ^ (uint32_t)((lane >> 3) & 3);
            const uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
            const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
            const uint32_t a_index =
                (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                    ? (uint32_t)a_row_global
                    : 0xffffffffu;
            S.a_pair = (uint64_t)a_index |
                       ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
            const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
            S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

            const uint32_t a_rho      = (uint32_t)(lane & 15);
            const uint32_t a_uu       = (uint32_t)(lane >> 4);
            const uint32_t a_rotation = ((a_rho >> 1) & 3u) * 16u;
            S.a_rd[0] = (uint32_t)(wave_m_start * 64) + a_rho * 64u + ((a_uu * 16u) ^ a_rotation);
            S.a_rd[1] = S.a_rd[0] + 1024u;
        }

        // B = [K, N], N-contiguous
        {
            const uint32_t row   = (uint32_t)(wid * 4 + (lane >> 4));
            const uint32_t r16   = row & 15u;
            const uint32_t b_k   = (r16 & 3u) + 8u * (r16 >> 2);
            const uint32_t octet = (uint32_t)(lane & 15) ^ (4u * (r16 & 1u));
            const uint32_t col   = (uint32_t)n_block_start + 8u * octet;
            uint32_t stride      = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
            const uint32_t offset = b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
            S.b_pair              = (uint64_t)b_k | ((uint64_t)offset << 32);
            S.b_rsrc              = make_buffer_rsrc(
                p.b_ptr, stride, (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
        }
        const uint32_t rk = (uint32_t)(lane >> 2);
        const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
        for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
        {
            const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
            S.b_rb[r] =
                (uint32_t)G::kLdsBaseB + rk * (uint32_t)(G::kBlockN * 2) + 16u * (octet ^ ph);
        }

        AOpBank a_bank;
        BOpBank b_bank;

        if constexpr(FixedStages == 224)
        {
            issue_load_a(S, 0, 0 * G::kLdsBytesA);
            issue_load_b(S, 0, 0 * G::kLdsBytesB);
            issue_load_a(S, 1, 1 * G::kLdsBytesA);
            issue_load_b(S, 1, 1 * G::kLdsBytesB);
            issue_load_b(S, 2, 2 * G::kLdsBytesB);
            wait_all_buffer_data_arrived<false>(5);
            wait_all_warp_arrived();
            v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
            read_a<0>(S, a_bank[0]);
            wait_lds_data_arrived<false>(0);
            wait_all_buffer_data_arrived<false>(2);
            wait_all_warp_arrived();

#pragma unroll 1
            for(int stage = 0; stage < 216; stage += 6)
            {
                stage_step<0>(S, acc, a_bank, b_bank, stage + 0);
                stage_step<1>(S, acc, a_bank, b_bank, stage + 1);
                stage_step<2>(S, acc, a_bank, b_bank, stage + 2);
                stage_step<3>(S, acc, a_bank, b_bank, stage + 3);
                stage_step<4>(S, acc, a_bank, b_bank, stage + 4);
                stage_step<5>(S, acc, a_bank, b_bank, stage + 5);
            }
            stage_step<0>(S, acc, a_bank, b_bank, 216);
            stage_step<1>(S, acc, a_bank, b_bank, 217);
            stage_step<2>(S, acc, a_bank, b_bank, 218);
            stage_step<3>(S, acc, a_bank, b_bank, 219);
            stage_step<4>(S, acc, a_bank, b_bank, 220);
            stage_step<5, false>(S, acc, a_bank, b_bank, 221);
            stage_step<0, false>(S, acc, a_bank, b_bank, 222);
            stage_step<1, false>(S, acc, a_bank, b_bank, 223);
            return;
        }

        if(S.n_stages >= 4)
        {
            issue_load_a(S, 0, 0 * G::kLdsBytesA);
            issue_load_b(S, 0, 0 * G::kLdsBytesB);
            issue_load_a(S, 1, 1 * G::kLdsBytesA);
            issue_load_b(S, 1, 1 * G::kLdsBytesB);
            issue_load_b(S, 2, 2 * G::kLdsBytesB);
            wait_all_buffer_data_arrived<false>(5);
            wait_all_warp_arrived();
            v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
            v7k32::read_a<G, 0>(S.a_rd, a_bank[0]);
            wait_lds_data_arrived<false>(0);
            wait_all_buffer_data_arrived<false>(2);
            wait_all_warp_arrived();
        }
        else
        {
            for(int kt = 0; kt < S.n_stages; ++kt)
            {
                issue_load_a(S, kt, 0);
                issue_load_b(S, kt, 0);
                wait_all_buffer_data_arrived<true>(0);
                wait_all_warp_arrived();
                v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
                v7k32::read_a<G, 0>(S.a_rd, a_bank[0]);
                wait_lds_data_arrived<false>(0);
                mmac_tile(acc, a_bank, b_bank, 0);
                wait_all_warp_arrived();
            }
            return;
        }

        if(S.n_stages == 16)
        {
            S.n_stages = 16;
#pragma unroll 1
            for(int stage = 0; stage < 12; stage += 6)
            {
                stage_step<0>(S, acc, a_bank, b_bank, stage + 0);
                stage_step<1>(S, acc, a_bank, b_bank, stage + 1);
                stage_step<2>(S, acc, a_bank, b_bank, stage + 2);
                stage_step<3>(S, acc, a_bank, b_bank, stage + 3);
                stage_step<4>(S, acc, a_bank, b_bank, stage + 4);
                stage_step<5>(S, acc, a_bank, b_bank, stage + 5);
            }
            stage_step<0, false>(S, acc, a_bank, b_bank, 12);
            stage_step<1, false>(S, acc, a_bank, b_bank, 13);
            stage_step<2, false>(S, acc, a_bank, b_bank, 14);
            stage_step<3, false>(S, acc, a_bank, b_bank, 15);
            return;
        }
        if(S.n_stages == 24)
        {
            S.n_stages = 24;
#pragma unroll 1
            for(int stage = 0; stage < 18; stage += 6)
            {
                stage_step<0>(S, acc, a_bank, b_bank, stage + 0);
                stage_step<1>(S, acc, a_bank, b_bank, stage + 1);
                stage_step<2>(S, acc, a_bank, b_bank, stage + 2);
                stage_step<3>(S, acc, a_bank, b_bank, stage + 3);
                stage_step<4>(S, acc, a_bank, b_bank, stage + 4);
                stage_step<5>(S, acc, a_bank, b_bank, stage + 5);
            }
            stage_step<0, false>(S, acc, a_bank, b_bank, 18);
            stage_step<1, false>(S, acc, a_bank, b_bank, 19);
            stage_step<2, false>(S, acc, a_bank, b_bank, 20);
            stage_step<3, false>(S, acc, a_bank, b_bank, 21);
            stage_step<4, false>(S, acc, a_bank, b_bank, 22);
            stage_step<5, false>(S, acc, a_bank, b_bank, 23);
            return;
        }
        if(S.n_stages == 64)
        {
            S.n_stages = 64;
#pragma unroll 1
            for(int stage = 0; stage < 60; stage += 6)
            {
                stage_step<0>(S, acc, a_bank, b_bank, stage + 0);
                stage_step<1>(S, acc, a_bank, b_bank, stage + 1);
                stage_step<2>(S, acc, a_bank, b_bank, stage + 2);
                stage_step<3>(S, acc, a_bank, b_bank, stage + 3);
                stage_step<4>(S, acc, a_bank, b_bank, stage + 4);
                stage_step<5>(S, acc, a_bank, b_bank, stage + 5);
            }
            stage_step<0, false>(S, acc, a_bank, b_bank, 60);
            stage_step<1, false>(S, acc, a_bank, b_bank, 61);
            stage_step<2, false>(S, acc, a_bank, b_bank, 62);
            stage_step<3, false>(S, acc, a_bank, b_bank, 63);
            return;
        }
        int kt = 0;
#pragma unroll 1
        for(bool go = (kt + 8 < S.n_stages); go;)
        {
            stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5>(S, acc, a_bank, b_bank, kt + 5);
            kt += (int)G::kPhaseCycle;
            go = (kt + 8 < S.n_stages);
        }
        if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    }
};

template <int Waves = 4, int NumStages = 2>
struct V7M128K32S2Geometry
{
    static constexpr index_t kBlockM           = 128;
    static constexpr index_t kBlockN           = 128;
    static constexpr index_t kStageK           = 32;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = Waves;
    static constexpr index_t kThreads          = kWaves * kWaveSize;
    static constexpr index_t kWaveTileM        = kBlockM / (kWaves / 2);
    static constexpr index_t kWaveTileN        = 64;
    static constexpr index_t kMTilesPerWave    = kWaveTileM / 16;
    static constexpr index_t kNTilesPerWave    = 4;
    static constexpr index_t kMmacPerStage     = kMTilesPerWave * kNTilesPerWave;
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + kNTilesPerWave;
    static constexpr index_t kLoadsPerStage    = 16 / kWaves;
    static constexpr index_t kALoadsPerWave = 8 / kWaves;
    static constexpr index_t kNumStages        = NumStages;
    static constexpr index_t kOpRing           = 2;
    static constexpr index_t kPhaseCycle       = NumStages;
    static constexpr index_t kPrefetchDist     = NumStages;
    static constexpr index_t kLdsBytesA        = 8192;
    static constexpr index_t kLdsBytesB        = 8192;
    static constexpr index_t kLdsBytesPerStage = kLdsBytesA + kLdsBytesB; // 16384
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage;
};

template <typename Problem, bool kSlcB = false, int FixedStages = 0, int Waves = 4, bool EarlyB = false, int NumStages = 2>
struct Bf16NNScheduleV7M128K32S2 : Bf16NNMatrixPipelineTraits<Problem, V7M128K32S2Geometry<Waves, NumStages>, V7SmallMAccTile<V7M128K32S2Geometry<Waves, NumStages>>>
{
    using G       = V7M128K32S2Geometry<Waves, NumStages>;
    static_assert(NumStages == 2 || NumStages == 3 || NumStages == 4);
    static_assert(Waves == 4 || Waves == 8);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t b_pair;
        uint64_t a_pair[G::kALoadsPerWave];
        uint32_t a_rd[G::kMTilesPerWave];
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
#pragma unroll
        for(index_t i = 0; i < 2 * G::kMmacPerStage; ++i)
        {
            const index_t half = i / G::kMmacPerStage;
            const index_t tile = i % G::kMmacPerStage;
            const index_t m    = tile / G::kNTilesPerWave;
            const index_t n    = tile % G::kNTilesPerWave;
            acc.v[tile]        = v7u::mmac_bf16(a_bank[bank][half * G::kMTilesPerWave + m],
                                         b_bank[bank][half * G::kNTilesPerWave + n],
                                         acc.v[tile]);
            if(i == 0)
                v7u::set_prio<3>();
        }
        v7u::set_prio<1>();
    }

    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
        const uint32_t so_b =
            __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
        const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
        const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        if constexpr(Waves == 8)
        {
            v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair[0], so_a, m0_a);
            if constexpr(kSlcB)
                v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b, m0_b);
            else
                v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
        }
        else
        {
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair[0], so_a, m0_a);
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair[1], so_a, m0_a + 4096u);
        const uint32_t so_b2 =
            __builtin_amdgcn_readfirstlane(so_b + 4u * (uint32_t)s.b_stride_bytes);
        if constexpr(kSlcB)
        {
            v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b, m0_b);
            v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b2, m0_b + 4096u);
        }
        else
        {
            v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
            v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b2, m0_b + 4096u);
        }
        }
    }

    template <int kPos,
              bool kSteady       = true,
              int kBankCur       = kPos % G::kOpRing,
              int kBankNext      = (kPos + 1) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 1) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void
    stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(NumStages == 4)
        {
            const int n_st = FixedStages > 0 ? FixedStages : s.n_stages;
            if constexpr(kSteady)
            {
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
                issue_loads(s, kt + 4, kLoadSlot);
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                v7u::wait_lds_data_arrived<false>(0);
                v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
                v7u::wait_all_warp_arrived();
            }
            else
            {
                if(kt + 1 < n_st)
                {
                    v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                    v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
                }
                if(kt + 4 < n_st)
                    issue_loads(s, kt + 4, kLoadSlot);
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                v7u::wait_lds_data_arrived<false>(0);
                if(kt + 4 < n_st)
                {
                    v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
                    v7u::wait_all_warp_arrived();
                }
                else if(kt + 3 < n_st)
                {
                    v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
                    v7u::wait_all_warp_arrived();
                }
                else if(kt + 2 < n_st)
                {
                    v7u::wait_all_buffer_data_arrived<false>(0);
                    v7u::wait_all_warp_arrived();
                }
            }
        }
        else if constexpr(NumStages == 3)
        {
            if constexpr(kSteady)
            {
                issue_loads(s, kt + 3, kLoadSlot);
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                v7u::wait_lds_data_arrived<false>(0);
                v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
                v7u::wait_all_warp_arrived();
            }
            else
            {
                if(kt + 3 < s.n_stages)
                    issue_loads(s, kt + 3, kLoadSlot);
                if(kt + 1 < s.n_stages)
                {
                    v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                    v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
                }
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                v7u::wait_lds_data_arrived<false>(0);
                if(kt + 3 < s.n_stages)
                {
                    v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
                    v7u::wait_all_warp_arrived();
                }
                else if(kt + 2 < s.n_stages)
                {
                    v7u::wait_all_buffer_data_arrived<false>(0);
                    v7u::wait_all_warp_arrived();
                }
            }
        }
        else if constexpr(kSteady)
        {
            issue_loads(s, kt + 2, kLoadSlot);
            v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_lds_data_arrived<false>(0);
            v7u::wait_all_buffer_data_arrived<false>(0);
            v7u::wait_all_warp_arrived();
        }
        else
        {
            if(kt + 2 < s.n_stages)
                issue_loads(s, kt + 2, kLoadSlot);
            if(kt + 1 < s.n_stages)
            {
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7m128k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_lds_data_arrived<false>(0);
            if(kt + 2 < s.n_stages)
            {
                v7u::wait_all_buffer_data_arrived<false>(0);
                v7u::wait_all_warp_arrived();
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        using namespace v7u_detail;
        (void)smem;

        const index_t tid       = threadIdx.x;
        const int wid           = (int)(tid >> 6);
        const int lane          = (int)(tid & (G::kWaveSize - 1));
        const int wave_m        = wid >> 1;
        const int wave_n        = wid & 1;
        const int wave_m_start  = wave_m * (int)G::kWaveTileM;
        const int m_block_start = p.m_start;
        const int n_block_start = p.n_start;

#pragma unroll
        for(index_t i = 0; i < G::kMmacPerStage; ++i)
            acc.v[i] = vec4_fp32{0, 0, 0, 0};

        Addr S;
        S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
        S.b_stride_bytes = (int)p.b_stride * 2;
        S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
        S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

        if constexpr(Waves == 8 && EarlyB)
{
            const uint32_t row   = (uint32_t)(wid * 4 + (lane >> 4));
            const uint32_t r16   = row & 15u;
            const uint32_t b_k   = (r16 & 3u) + 8u * (r16 >> 2) +
                (Waves == 8 ? 4u * (row >> 4) : 0u);
            const uint32_t octet = (uint32_t)(lane & 15) ^ (4u * (r16 & 1u));
            const uint32_t col   = (uint32_t)n_block_start + 8u * octet;
            uint32_t stride      = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
            const uint32_t offset = b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
            S.b_pair              = (uint64_t)b_k | ((uint64_t)offset << 32);
            const uint32_t b_k_extent =
                FixedStages > 0 ? (uint32_t)(FixedStages * G::kStageK) : (uint32_t)p.k;
            S.b_rsrc = make_buffer_rsrc(
                p.b_ptr, stride, (uint32_t)((int64_t)b_k_extent * S.b_stride_bytes), false);
        }
        if constexpr(Waves == 8 && EarlyB)
        {
            if constexpr(kSlcB)
                v7u::buffer_load_dwordx4_idxen_lds_t(S.b_rsrc, S.b_pair, 0u, S.m0_b_base);
            else
                v7u::buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair, 0u, S.m0_b_base);
        }

        // A = [M, K], K-contiguous
        {
            const int a_stride_bytes = (int)p.a_stride * 2;
            const uint32_t a_kh      = (uint32_t)(lane & 3) ^ (uint32_t)((lane >> 3) & 3);
            uint32_t a_stride_desc   = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
            const uint32_t a_off_rem    = (uint32_t)a_stride_bytes - a_stride_desc;
            const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
            S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

#pragma unroll
            for(int h = 0; h < G::kALoadsPerWave; ++h)
            {
                const int a_row_global = m_block_start + h * (G::kWaves * 16) + wid * 16 + (lane >> 2);
                const uint32_t a_index =
                    (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                        ? (uint32_t)a_row_global
                        : 0xffffffffu;
                S.a_pair[h] = (uint64_t)a_index |
                              ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
            }

            const uint32_t a_rho      = (uint32_t)(lane & 15);
            const uint32_t a_uu       = (uint32_t)(lane >> 4);
            const uint32_t a_rotation = ((a_rho >> 1) & 3u) * 16u;
            const uint32_t a_base     = (uint32_t)(wave_m_start * 64) + a_rho * 64u + ((a_uu * 16u) ^ a_rotation);
#pragma unroll
            for(int m = 0; m < G::kMTilesPerWave; ++m)
                S.a_rd[m] = a_base + (uint32_t)(m * 1024);
        }

        // Original four-wave descriptor order.
        if constexpr(!(Waves == 8 && EarlyB))
{
            const uint32_t row   = (uint32_t)(wid * 4 + (lane >> 4));
            const uint32_t r16   = row & 15u;
            const uint32_t b_k   = (r16 & 3u) + 8u * (r16 >> 2) +
                (Waves == 8 ? 4u * (row >> 4) : 0u);
            const uint32_t octet = (uint32_t)(lane & 15) ^ (4u * (r16 & 1u));
            const uint32_t col   = (uint32_t)n_block_start + 8u * octet;
            uint32_t stride      = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
            const uint32_t offset = b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
            S.b_pair              = (uint64_t)b_k | ((uint64_t)offset << 32);
            const uint32_t b_k_extent =
                FixedStages > 0 ? (uint32_t)(FixedStages * G::kStageK) : (uint32_t)p.k;
            S.b_rsrc = make_buffer_rsrc(
                p.b_ptr, stride, (uint32_t)((int64_t)b_k_extent * S.b_stride_bytes), false);
        }
        const uint32_t rk = (uint32_t)(lane >> 2);
        const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
        for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
        {
            const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
            S.b_rb[r] =
                (uint32_t)G::kLdsBytesA + rk * (uint32_t)(G::kBlockN * 2) + 16u * (octet ^ ph);
        }

        AOpBank a_bank;
        BOpBank b_bank;

        if constexpr(NumStages == 4)
        {
            const int n_st = FixedStages > 0 ? FixedStages : S.n_stages;
            S.n_stages = n_st;
            if(n_st >= 4)
            {
                issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
                issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
                issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
                issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
                wait_all_buffer_data_arrived<false>(3 * G::kLoadsPerStage);
                wait_all_warp_arrived();
                v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
                v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
                wait_lds_data_arrived<false>(0);
                wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
                wait_all_warp_arrived();
                int kt = 0;
#pragma unroll 1
                for(; kt + 7 < n_st; kt += 4)
                {
                    stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
                    stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
                    stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
                    stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
                }
                if(kt < n_st) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
            }
            return;
        }
        if constexpr(NumStages == 3)
        {
            const int n_st = FixedStages > 0 ? FixedStages : S.n_stages;
            S.n_stages = n_st;
            if(n_st >= 3)
            {
                if constexpr(Waves == 8 && EarlyB)
                    v7u::buffer_load_dwordx4_idxen_lds(S.a_rsrc, S.a_pair[0], 0u, S.m0_a_base);
                else
                    issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
                issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
                issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
                wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
                wait_all_warp_arrived();
                v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
                v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
                wait_lds_data_arrived<false>(0);
                int kt = 0;
#pragma unroll 1
                for(; kt + 5 < n_st; kt += 3)
                {
                    stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
                    stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
                    stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
                }
                if(kt < n_st) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
                if(kt < n_st) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
            }
            return;
        }
        if constexpr(FixedStages > 0)
        {
            static_assert(FixedStages >= 4 && (FixedStages % 2 == 0));
            if constexpr(Waves == 8 && EarlyB)
            {
                v7u::buffer_load_dwordx4_idxen_lds(S.a_rsrc, S.a_pair[0], 0u, S.m0_a_base);
            }
            else
            {
                issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
            }
            issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
            wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
            wait_all_warp_arrived();
            v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
            v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
            wait_lds_data_arrived<false>(0);
            wait_all_buffer_data_arrived<false>(0);
            wait_all_warp_arrived();

#pragma unroll 1
            for(int kt = 0; kt < FixedStages - 3; kt += (int)G::kPhaseCycle)
            {
                stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
            }
            constexpr uint32_t kReadSlot1 = (uint32_t)(1 * G::kLdsBytesPerStage);
            v7k32::read_b<G, kReadSlot1>(S.b_rb, b_bank[1]);
            v7m128k32::read_a<G, kReadSlot1>(S.a_rd, a_bank[1]);
            mmac_tile(acc, a_bank, b_bank, 0);
            wait_lds_data_arrived<false>(0);
            mmac_tile(acc, a_bank, b_bank, 1);
        }
        else
        {
            if(S.n_stages >= 2)
            {
                if constexpr(Waves == 8 && EarlyB)
                {
                    v7u::buffer_load_dwordx4_idxen_lds(S.a_rsrc, S.a_pair[0], 0u, S.m0_a_base);
                }
                else
                {
                    issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
                }
                issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
                wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
                wait_all_warp_arrived();
                v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
                v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
                wait_lds_data_arrived<false>(0);
                wait_all_buffer_data_arrived<false>(0);
                wait_all_warp_arrived();
            }
            else
            {
                for(int kt = 0; kt < S.n_stages; ++kt)
                {
                    issue_loads(S, kt, 0);
                    wait_all_buffer_data_arrived<true>(0);
                    wait_all_warp_arrived();
                    v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
                    v7m128k32::read_a<G, 0>(S.a_rd, a_bank[0]);
                    wait_lds_data_arrived<false>(0);
                    mmac_tile(acc, a_bank, b_bank, 0);
                    wait_all_warp_arrived();
                }
                return;
            }

            int kt = 0;
#pragma unroll 1
            for(bool go = (kt + 3 < S.n_stages); go;)
            {
                stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
                kt += (int)G::kPhaseCycle;
                go = (kt + 3 < S.n_stages);
            }
            if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
            if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
            if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        }
    }
};

// Compatibility names select policies; they are not independent pipelines.
template <typename Problem, int FixedStages = 0>
using GemmPipelineV7SmallM32K32 = Bf16NNMatrixPipeline<Bf16NNScheduleV7SmallM32K32<Problem, FixedStages>>;

template <typename Problem, index_t TileN, bool kSlcB = false, int FixedStages = 0, int Waves = 4,
          bool ByteOffsetB = false, bool WaitBeforeMmac = false, bool TransposeMmac = false>
using GemmPipelineV7SmallMK32Pgr4 = Bf16NNMatrixPipeline<
    Bf16NNScheduleV7SmallMK32Pgr4<Problem, TileN, kSlcB, FixedStages, Waves, ByteOffsetB, WaitBeforeMmac, TransposeMmac>>;



template <typename Problem, index_t TileN, bool kSlcB = false, int FixedLda = 0, int FixedLdb = 0, int FixedStages = 0>
using GemmPipelineV7M128K32 = Bf16NNMatrixPipeline<Bf16NNScheduleV7M128K32<Problem, TileN, kSlcB, FixedLda, FixedLdb, FixedStages>>;

template <typename Problem, bool kSlcB = false, int FixedStages = 0,
          bool kSingleRow = false, bool kPrioritizeWaves = true>
using GemmPipelineV7SmallMK32S2A3B = Bf16NNMatrixPipeline<
    Bf16NNScheduleV7SmallMK32S2A3B<Problem, kSlcB, FixedStages, kSingleRow, kPrioritizeWaves>>;

template <typename Problem, bool kSlcB = false, int FixedStages = 0, int Waves = 4, bool EarlyB = false, int NumStages = 2>
using GemmPipelineV7M128K32S2 = Bf16NNMatrixPipeline<Bf16NNScheduleV7M128K32S2<Problem, kSlcB, FixedStages, Waves, EarlyB, NumStages>>;



} // namespace ck_tile
#pragma clang diagnostic pop
