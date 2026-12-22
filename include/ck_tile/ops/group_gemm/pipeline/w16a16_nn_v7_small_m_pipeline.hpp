// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_uniform.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_pipeline_common.hpp"

// Logical tiles 64x128/64x64, four waves, 4-stage ring, k-stage 16.
// Physical A=128x16 and B=16x128 panels keep 16 B/lane Direct-to-LDS;
// unused rows/columns are zero-filled by invalid INDEX loads. 32 KB LDS/CTA.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
namespace ck_tile {
template <index_t TileN>
struct V7SmallMGeometry
{
    static_assert(TileN == 64 || TileN == 128);
    static constexpr index_t kBlockM=64, kBlockN=TileN, kStageK=16;
    static constexpr index_t kWaveSize=64, kWaves=4, kThreads=256;
    static constexpr index_t kWaveTileM=32, kWaveTileN=TileN/2;
    static constexpr index_t kMTilesPerWave=2, kNTilesPerWave=TileN/32;
    static constexpr index_t kMmacPerStage=kMTilesPerWave*kNTilesPerWave;
    static constexpr index_t kNumStages=4, kOpRing=3, kPhaseCycle=12, kWaveGroup=2, kPrefetchDist=5;
    static constexpr index_t kLdsBytesA=4096, kLdsBytesB=4096, kLdsBytesPerStage=8192;
    static constexpr index_t kLdsBytes=kNumStages*kLdsBytesPerStage;
};
template <typename G>
struct V7SmallMAccTile
{
    v7u::vec4_fp32 v[G::kMmacPerStage];
};
namespace v7sm {
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(uint32_t base, v7u::vec4_bf16 (&out)[G::kMTilesPerWave])
{
    static_assert(G::kMTilesPerWave == 2);
    asm volatile("ds_read_b64 %0, %2 offset:%3\n\tds_read_b64 %1, %2 offset:%4\n"
        : "=&v"(out[0]), "=&v"(out[1]) : "v"(base), "n"(Offset), "n"(Offset+512u) : "memory");
}
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_b(const uint32_t (&rb)[G::kNTilesPerWave/2],
                           v7u::vec4_bf16 (&out)[G::kNTilesPerWave])
{
    if constexpr(G::kNTilesPerWave == 4)
        v7u::ds_read_m32x16_x4<Offset>(rb,out);
    else
    {
        v7u::vec8_bf16 data;
        asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2\n"
            : "=&v"(data) : "v"(rb[0]), "n"(Offset) : "memory");
        out[0]=__builtin_shufflevector(data,data,0,1,2,3);
        out[1]=__builtin_shufflevector(data,data,4,5,6,7);
    }
}
} // namespace v7sm
template <typename Problem, index_t TileN, bool UseASlc = true>
struct GemmPipelineV7SmallM
{
    using G       = V7SmallMGeometry<TileN>;
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind = V7UniformKind::NN;

    // The framework's trait for the raw (no tensor view, no tile window) kernel
    // path: see GroupedGemmKernel's is_grouped_gemm_v7_uniform_pipeline.
    static constexpr bool IsV7UniformPipeline = true;

    static constexpr V7UniformKind kind = kKind;

    // ---- framework-facing surface (what GroupedGemmKernel reads) --------
    // The kernel takes BlockSize as a VALUE, not a call: keep the member form.
    static constexpr index_t BlockSize = G::kThreads;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    static constexpr index_t KPerBlock = remove_cvref_t<typename Problem::BlockGemmShape>::kK;

    // The one-CTA-per-tile structure the register budget depends on: the config
    // must be non-persistent, and nothing double-buffers.
    static constexpr bool UsePersistentKernel = false;
    static constexpr bool DoubleSmemBuffer    = false;
    static constexpr bool Preshuffle          = false;

    // The 32 KB ring permits two resident CTAs when registers allow.
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return G::kLdsBytes; }

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    // Per-thread scalar state: the descriptors / per-lane bases the k loop needs.
    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint32_t a_vaddr, b_vaddr;      // per-lane global byte offsets (TN, NN-B)
        uint64_t b_pair;
        uint64_t a_pair;                // NN A: {index, offset} idxen pair
        uint32_t a_rd;                  // NN A b64 read base
        uint32_t a_rb[2];               // TN A m32x16 read bases
        uint32_t b_rb[G::kNTilesPerWave / 2];               // B m32x16 read bases
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int a_stride_bytes;   // TN: the A panel's row pitch (the k advance);
                              // NN keeps the K-contiguous 2-byte advance and
                              // never reads this.
        int n_stages;
        int wid;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                      const AOpBank& a_bank,
                                      const BOpBank& b_bank,
                                      int bank)
    {
        // The pragma-unrolled loop body is written out for bank 0 so the MMAC
        // burst starts with a `s_setprio 3` as in the reference kernel.
        acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
        }
        v7u::set_prio<1>();
    }

    template <int kBank, uint32_t kReadSlot, uint32_t kLoadSlot>
    CK_TILE_DEVICE static void issue_load_and_read(Addr& s,
                                                   AOpBank& a_bank,
                                                   BOpBank& b_bank,
                                                   int kt)
    {
        if((kt + 2) < s.n_stages)
        {
            if constexpr(kKind == V7UniformKind::NN)
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
                v7sm::read_a<G, kReadSlot>(s.a_rd, a_bank[kBank]);
            }
            else
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
                v7u::ds_read_m32x16_x4<kReadSlot>(s.a_rb, a_bank[kBank]);
            }
        }
        // The k advance rides the soffsets in every form: the descriptor base is
        // never rewritten inside the loop.
        const int kStage   = (kt + G::kPrefetchDist < s.n_stages) ? kt + G::kPrefetchDist : 0;
        // A's k advance: NN walks a K-contiguous [M, K] operand (32 B per
        // 16-wide stage); TN walks the [K, M] panel row-major, so one stage is
        // a_stride_bytes (16 panel rows). The reference kernels advance
        // exactly this way (bf16_gemm_tn_hipc issue_load_and_read).
        const uint32_t so_a =
            (uint32_t)(kStage * G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)s.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(kStage * G::kStageK * s.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            v7u::buffer_load_dwordx4_idxen_lds_t(
                s.a_rsrc, s.a_pair, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b, s.m0_b_base + kLoadSlot);
        }
        else
        {
            v7u::buffer_load_dwordx4_offen_lds(
                s.a_rsrc, s.a_vaddr, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b, s.m0_b_base + kLoadSlot);
        }
    }

    // One k-stage. kGroupA selects the phase order (compile-time: the divergent
    // runtime branch per step compiled to a full exec-mask prologue every step);
    // kBarrier=false on the last step of an unrolled cycle, where the caller
    // emits the barrier after its loop control so the trip test overlaps the
    // drain instead of being exposed behind it.
    template <int kPos,
              bool kGroupA  = false,
              bool kBarrier = true,
              int kBankCur  = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 2) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 2) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot =
                  (uint32_t)(((kPos + G::kPrefetchDist) % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(kGroupA)
        {
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot>(s, a_bank, b_bank, kt);
            v7u::wait_lds_data_arrived<false>(G::kMTilesPerWave + G::kNTilesPerWave / 2);
        }
        else
        {
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot>(s, a_bank, b_bank, kt);
            v7u::wait_lds_data_arrived<false>(G::kMTilesPerWave + G::kNTilesPerWave / 2);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
        }
        v7u::wait_all_buffer_data_arrived<false>(4);
        // Retire the look-ahead reads before the block barrier: on the next
        // step a different wave can overwrite that shared ring slot.
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(kBarrier)
        {
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

// ---------------------------------------------------------------------------
// The tile body. Written once, with `if constexpr` on the operand layout; the
// ring arithmetic follows the original V7 kernel. The smaller MMAC bursts
// require the additional LDS completion wait before each block barrier.
// ---------------------------------------------------------------------------
template <typename Problem, index_t TileN, bool UseASlc>
CK_TILE_DEVICE void GemmPipelineV7SmallM<Problem, TileN, UseASlc>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;   // the ring is the launcher's dynamic LDS allocation

    const index_t tid  = threadIdx.x;
    const int wid      = (int)(tid >> 6);
    const int lane     = (int)(tid & (G::kWaveSize - 1));
    const int wave_m   = wid >> 1;
    const int wave_n   = wid & 1;
    const int wave_m_start = wave_m * (int)G::kWaveTileM;

    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i) acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.wid            = wid;
    S.n_stages       = (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;

    const uint32_t m0_a_base = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
    const uint32_t m0_b_base =
        __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));
    S.m0_a_base = m0_a_base;
    S.m0_b_base = m0_b_base;

    if constexpr(kKind == V7UniformKind::NN)
    {
        // ---- A = [M, K], K-contiguous ------------------------------------
        const int a_stride_bytes = (int)p.a_stride * 2;
        // Lane pairs fetch one row's two 16 B k-halves; rows r = 4..7, 12..15
        // (mod 16) take the halves swapped, which spreads the b64 read phases
        // over all 8 bank groups (a plain row-major 32 B stride reaches 4 and
        // measured 2-way conflicts on every read phase).
        const int a_row_global = m_block_start + wid * 32 + (lane >> 1);
        const uint32_t a_kh =
            ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
        // Descriptor STRIDE = rotation period: the largest power-of-two multiple
        // of 64 that fits the 14-bit field. Non-power-of-two pitches keep the
        // rotation through the idxen split (index*STRIDE + row*rem + col is
        // byte-identical to row*pitch + col).
        S.a_stride_bytes    = a_stride_bytes;   // unused on the NN advance path
        const uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
        // Rows past this group's M must not be fetched: the strided idxen
        // descriptor range-checks the INDEX, and its size field (bytes) does
        // not bound the row count, so an M tail would read up to 255 rows past
        // the group. Index 0xffffffff is out of range for any size: the load
        // writes 0 into the row's LDS slot without a memory access (measured).
        const uint32_t a_index =
            a_row_global < p.m && a_row_global < m_block_start + G::kBlockM ? (uint32_t)a_row_global : 0xffffffffu;
        S.a_pair = (uint64_t)a_index |
                   ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);
        // Read base: row (lane&15) at +32*row, 8 B k-unit (lane>>4) at +du, with
        // du compensating the swapped rows' [kh1|kh0] placement.
        const uint32_t a_rho = (uint32_t)(lane & 15);
        const uint32_t a_uu  = (uint32_t)(lane >> 4);
        const uint32_t a_t   = (a_rho >> 2) & 1;
        const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
        S.a_rd = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
    }
    else
    {
        // ---- A = [K, M], M-contiguous (the mirrored NN-B case) ------------
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_k_in_stage   = wid * 2 + (lane >> 5);
        const int a_m_global =
            m_block_start + 8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1))));
        S.a_vaddr = (uint32_t)(a_k_in_stage * a_stride_bytes + a_m_global * 2);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.k * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, (uint32_t)a_stride_bytes, a_size_bytes, false);
        S.a_stride_bytes = a_stride_bytes;
    }

    {
        // Four waves write a physical 16x128 B panel: four K rows per wave.
        // For logical N=64 its unused half is zero-filled via an invalid INDEX;
        // no out-of-tile column is fetched, including on the final N tile.
        const int b_k = (int)tid >> 4;
        const uint32_t octet = (uint32_t)(lane & 15) ^ (4u * (uint32_t)(b_k & 1));
        const uint32_t col = (uint32_t)n_block_start + 8u * octet;
        const uint32_t stride = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        const uint32_t index = octet < (uint32_t)(G::kBlockN / 8) ? (uint32_t)b_k : 0xffffffffu;
        const uint32_t offset = (uint32_t)b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair = (uint64_t)index | ((uint64_t)offset << 32);
        S.b_rsrc = make_buffer_rsrc(p.b_ptr, stride,
                                  (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r] = (uint32_t)G::kLdsBytesA + rk * 256u + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    // Prologue: fill the ring, consume banks 0/1, prime the pre-loop slot.
    // so_a: NN walks K-contiguous A (32 B per stage); TN walks the [K, M]
    // panel row-major (a_stride_bytes per stage) -- see issue_load_and_read.
#pragma unroll
    for(index_t st = 0; st < G::kNumStages; ++st)
    {
        const uint32_t so_a =
            (uint32_t)(st * G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)S.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(st * G::kStageK * S.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            buffer_load_dwordx4_idxen_lds_t(
                S.a_rsrc, S.a_pair, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
        else
        {
            buffer_load_dwordx4_offen_lds(
                S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
    }

    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 1));
    if constexpr(kKind == V7UniformKind::NN)
    {
        v7sm::read_a<G, 0>(S.a_rd, a_bank[0]);
    }
    else
    {
        ds_read_m32x16_x4<0>(S.a_rb, a_bank[0]);
    }
    v7sm::read_b<G, 0>(S.b_rb, b_bank[0]);
    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 2));
    if constexpr(kKind == V7UniformKind::NN)
    {
        v7sm::read_a<G, G::kLdsBytesPerStage>(S.a_rd, a_bank[1]);
    }
    else
    {
        ds_read_m32x16_x4<G::kLdsBytesPerStage>(S.a_rb, a_bank[1]);
    }
    v7sm::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
    wait_all_buffer_data_arrived<true>(2);
    // lgkmcnt(0), not 8: the pre-loop load below overwrites slot 0, so both
    // prologue bursts must be fully drained first.
    wait_lds_data_arrived<false>(0);
    wait_all_warp_arrived();
    {
        constexpr uint32_t kPreSlot =
            (uint32_t)(((G::kPrefetchDist - 1) % G::kNumStages) * G::kLdsBytesPerStage);
        // Runtime, not constexpr: it wraps to 0 when the K extent is exactly the
        // ring's own depth (K == kNumStages * kStageK), same as the reference.
        const int kPre4 = __builtin_amdgcn_readfirstlane((S.n_stages > (int)G::kPrefetchDist - 1) ? (int)G::kPrefetchDist - 1 : 0);
        const uint32_t so_a =
            (uint32_t)(kPre4 * (int)G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)S.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(kPre4 * (int)G::kStageK * S.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            if constexpr(UseASlc)
                buffer_load_dwordx4_idxen_lds_t(S.a_rsrc, S.a_pair, so_a, S.m0_a_base + kPreSlot);
            else
                buffer_load_dwordx4_idxen_lds(S.a_rsrc, S.a_pair, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair, so_b, S.m0_b_base + kPreSlot);
        }
        else
        {
            buffer_load_dwordx4_offen_lds(S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair, so_b, S.m0_b_base + kPreSlot);
        }
    }

    // The k loop. One divergent branch for the whole kernel (not per step): the
    // exec-mask save/restore is paid once, and each arm is straight-line because
    // kGroupA is a compile-time parameter. The branch must stay DIVERGENT: the
    // uniform-branch variant corrupts on this toolchain (the scheduler reorders
    // the inline-asm waits).
    int kt = 0;
    if(S.wid < (int)G::kWaveGroup)
    {
#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle <= S.n_stages); go;)
        {
            stage_step<0, true>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, true>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, true>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, true>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, true>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, true>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<6, true>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<7, true>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<8, true>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<9, true>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<10, true>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<11, true, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<6, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<7, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<8, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<9, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<10, true>(S, acc, a_bank, b_bank, kt); ++kt; }
    }
    else
    {
#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle <= S.n_stages); go;)
        {
            stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, false>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, false>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<6, false>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<7, false>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<8, false>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<9, false>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<10, false>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<11, false, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<6, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<7, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<8, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<9, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<10, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    }
}



template <index_t TileN>
struct V7SmallMK32Geometry
{
    static constexpr index_t kBlockM=64, kBlockN=TileN, kStageK=32;
    static constexpr index_t kWaveSize=64, kWaves=4, kThreads=256;
    static constexpr index_t kWaveTileM=32, kWaveTileN=TileN/2;
    static constexpr index_t kMTilesPerWave=2, kNTilesPerWave=TileN/32;
    static constexpr index_t kMmacPerStage=2*kNTilesPerWave; // accumulator fragments; two MMACs per fragment/stage
    static constexpr index_t kReadsPerStage=2+2*(TileN/64);
    static constexpr index_t kLoadsPerStage=1+TileN/64;
    static constexpr index_t kNumStages=4, kOpRing=3, kPhaseCycle=12, kWaveGroup=2, kPrefetchDist=5;
    static constexpr index_t kLdsBytesA=4096, kLdsBytesB=32*TileN*2, kLdsBytesPerStage=kLdsBytesA+kLdsBytesB;
    static constexpr index_t kLdsBytes=kNumStages*kLdsBytesPerStage;
};
namespace v7k32 {
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(const uint32_t (&base)[2],
                            v7u::vec4_bf16 (&out)[2 * G::kMTilesPerWave])
{
    v7u::vec8_bf16 d0,d1;
    asm volatile("ds_read_b128 %0, %2 offset:%4\n\t"
                 "ds_read_b128 %1, %3 offset:%4\n"
        : "=&v"(d0), "=&v"(d1) : "v"(base[0]), "v"(base[1]), "n"(Offset) : "memory");
    out[0]=__builtin_shufflevector(d0,d0,0,1,2,3);
    out[1]=__builtin_shufflevector(d1,d1,0,1,2,3);
    out[2]=__builtin_shufflevector(d0,d0,4,5,6,7);
    out[3]=__builtin_shufflevector(d1,d1,4,5,6,7);
}
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_b(const uint32_t (&base)[G::kNTilesPerWave/2],
                            v7u::vec4_bf16 (&out)[2 * G::kNTilesPerWave])
{
    constexpr uint32_t half_stride=16u * G::kBlockN * 2u;
    if constexpr(G::kNTilesPerWave == 4)
    {
        v7u::vec4_bf16 half0[4],half1[4];
        v7u::ds_read_m32x16_x4<Offset>(base,half0);
        v7u::ds_read_m32x16_x4<Offset+half_stride>(base,half1);
#pragma unroll
        for(int i=0;i<4;++i) { out[i]=half0[i]; out[i+4]=half1[i]; }
    }
    else
    {
        v7u::vec8_bf16 h0,h1;
        asm volatile("ds_read_m32x16_b16 %0, %2 offset:%3\n\t"
                     "ds_read_m32x16_b16 %1, %2 offset:%4\n"
            : "=&v"(h0), "=&v"(h1)
            : "v"(base[0]), "n"(Offset), "n"(Offset+half_stride) : "memory");
        out[0]=__builtin_shufflevector(h0,h0,0,1,2,3);
        out[1]=__builtin_shufflevector(h0,h0,4,5,6,7);
        out[2]=__builtin_shufflevector(h1,h1,0,1,2,3);
        out[3]=__builtin_shufflevector(h1,h1,4,5,6,7);
    }
}
} // namespace v7k32
template <typename Problem, index_t TileN>
struct GemmPipelineV7SmallMK32
{
    using G       = V7SmallMK32Geometry<TileN>;
    static_assert(TileN == 128 || TileN == 64);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind = V7UniformKind::NN;

    // The framework's trait for the raw (no tensor view, no tile window) kernel
    // path: see GroupedGemmKernel's is_grouped_gemm_v7_uniform_pipeline.
    static constexpr bool IsV7UniformPipeline = true;

    static constexpr V7UniformKind kind = kKind;

    // ---- framework-facing surface (what GroupedGemmKernel reads) --------
    // The kernel takes BlockSize as a VALUE, not a call: keep the member form.
    static constexpr index_t BlockSize = G::kThreads;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    static constexpr index_t KPerBlock = remove_cvref_t<typename Problem::BlockGemmShape>::kK;

    // The one-CTA-per-tile structure the register budget depends on: the config
    // must be non-persistent, and nothing double-buffers.
    static constexpr bool UsePersistentKernel = false;
    static constexpr bool DoubleSmemBuffer    = false;
    static constexpr bool Preshuffle          = false;

    // The 32 KB ring permits two resident CTAs when registers allow.
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return G::kLdsBytes; }

    using AOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][2 * G::kNTilesPerWave];

    // Per-thread scalar state: the descriptors / per-lane bases the k loop needs.
    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint32_t a_vaddr, b_vaddr;      // per-lane global byte offsets (TN, NN-B)
        uint64_t b_pair;
        uint64_t a_pair;                // NN A: {index, offset} idxen pair
        uint32_t a_rd[2];                  // NN A b64 read base
        uint32_t a_rb[2];               // TN A m32x16 read bases
        uint32_t b_rb[G::kNTilesPerWave / 2];               // B m32x16 read bases
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int a_stride_bytes;   // TN: the A panel's row pitch (the k advance);
                              // NN keeps the K-contiguous 2-byte advance and
                              // never reads this.
        int n_stages;
        int wid;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
        // Two complementary 16-term subsets of each 32-wide K panel.
        // Each lane's A b128 splits into the two matching four-BF16 operands.
#pragma unroll
        for(index_t i = 0; i < 2 * G::kMmacPerStage; ++i)
        {
            const index_t half = i / G::kMmacPerStage;
            const index_t tile = i % G::kMmacPerStage;
            const index_t m = tile / G::kNTilesPerWave;
            const index_t n = tile % G::kNTilesPerWave;
            acc.v[tile] = v7u::mmac_bf16(a_bank[bank][half * G::kMTilesPerWave + m],
                                       b_bank[bank][half * G::kNTilesPerWave + n],
                                       acc.v[tile]);
            if(i == 0) v7u::set_prio<3>();
        }
        v7u::set_prio<1>();
    }

    template <int kBank, uint32_t kReadSlot, uint32_t kLoadSlot>
    CK_TILE_DEVICE static void issue_load_and_read(Addr& s,
                                                   AOpBank& a_bank,
                                                   BOpBank& b_bank,
                                                   int kt)
    {
        if((kt + 2) < s.n_stages)
        {
            if constexpr(kKind == V7UniformKind::NN)
            {
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
                v7k32::read_a<G, kReadSlot>(s.a_rd, a_bank[kBank]);
            }
            else
            {
                v7k32::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
                v7u::ds_read_m32x16_x4<kReadSlot>(s.a_rb, a_bank[kBank]);
            }
        }
        // The k advance rides the soffsets in every form: the descriptor base is
        // never rewritten inside the loop.
        const int kStage   = (kt + G::kPrefetchDist < s.n_stages) ? kt + G::kPrefetchDist : 0;
        // NN advances one32-wide K stage (64 bytes) in each row of A.
        // B advances32 physical rows; its two panels use the matched K permutation.
        const uint32_t so_a =
            (uint32_t)(kStage * G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)s.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(kStage * G::kStageK * s.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            v7u::buffer_load_dwordx4_idxen_lds_t(
                s.a_rsrc, s.a_pair, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b, s.m0_b_base + kLoadSlot);
            if constexpr(G::kBlockN == 128)
            {
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b + 4u * (uint32_t)s.b_stride_bytes,
                s.m0_b_base + kLoadSlot + 4096u);
            }
        }
        else
        {
            v7u::buffer_load_dwordx4_offen_lds(
                s.a_rsrc, s.a_vaddr, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b, s.m0_b_base + kLoadSlot);
            if constexpr(G::kBlockN == 128)
            {
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b + 4u * (uint32_t)s.b_stride_bytes,
                s.m0_b_base + kLoadSlot + 4096u);
            }
        }
    }

    // One k-stage. kGroupA selects the phase order (compile-time: the divergent
    // runtime branch per step compiled to a full exec-mask prologue every step);
    // kBarrier=false on the last step of an unrolled cycle, where the caller
    // emits the barrier after its loop control so the trip test overlaps the
    // drain instead of being exposed behind it.
    template <int kPos,
              bool kGroupA  = false,
              bool kBarrier = true,
              int kBankCur  = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 2) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 2) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot =
                  (uint32_t)(((kPos + G::kPrefetchDist) % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(kGroupA)
        {
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot>(s, a_bank, b_bank, kt);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
        }
        else
        {
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot>(s, a_bank, b_bank, kt);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
        }
        v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
        // Retire the look-ahead reads before the block barrier: on the next
        // step a different wave can overwrite that shared ring slot.
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(kBarrier)
        {
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

// ---------------------------------------------------------------------------
// The tile body. Written once, with `if constexpr` on the operand layout; the
// ring arithmetic follows the original V7 kernel. The smaller MMAC bursts
// require the additional LDS completion wait before each block barrier.
// ---------------------------------------------------------------------------
template <typename Problem, index_t TileN>
CK_TILE_DEVICE void GemmPipelineV7SmallMK32<Problem, TileN>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;   // the ring is the launcher's dynamic LDS allocation

    const index_t tid  = threadIdx.x;
    const int wid      = (int)(tid >> 6);
    const int lane     = (int)(tid & (G::kWaveSize - 1));
    const int wave_m   = wid >> 1;
    const int wave_n   = wid & 1;
    const int wave_m_start = wave_m * (int)G::kWaveTileM;

    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i) acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.wid            = wid;
    S.n_stages       = (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;

    const uint32_t m0_a_base = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
    const uint32_t m0_b_base =
        __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));
    S.m0_a_base = m0_a_base;
    S.m0_b_base = m0_b_base;

    if constexpr(kKind == V7UniformKind::NN)
    {
        // ---- A = [M, K], K-contiguous ------------------------------------
        const int a_stride_bytes = (int)p.a_stride * 2;
        // Lane pairs fetch one row's two 16 B k-halves; rows r = 4..7, 12..15
        // (mod 16) take the halves swapped, which spreads the b64 read phases
        // over all 8 bank groups (a plain row-major 32 B stride reaches 4 and
        // measured 2-way conflicts on every read phase).
        const int a_row_global = m_block_start + wid * 16 + (lane >> 2);
        // Four 16-byte lanes cover one complete 32-wide A row. Rotate
        // quarters by the row group; the LDS read below reverses the rotation.
        const uint32_t a_kh = (uint32_t)(lane & 3) ^ (uint32_t)((lane >> 4) & 3);
        // Descriptor STRIDE = rotation period: the largest power-of-two multiple
        // of 64 that fits the 14-bit field. Non-power-of-two pitches keep the
        // rotation through the idxen split (index*STRIDE + row*rem + col is
        // byte-identical to row*pitch + col).
        S.a_stride_bytes    = a_stride_bytes;   // unused on the NN advance path
        const uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
        // Rows past this group's M must not be fetched: the strided idxen
        // descriptor range-checks the INDEX, and its size field (bytes) does
        // not bound the row count, so an M tail would read up to 255 rows past
        // the group. Index 0xffffffff is out of range for any size: the load
        // writes 0 into the row's LDS slot without a memory access (measured).
        const uint32_t a_index =
            a_row_global < p.m && a_row_global < m_block_start + G::kBlockM ? (uint32_t)a_row_global : 0xffffffffu;
        S.a_pair = (uint64_t)a_index |
                   ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);
        // Read base: row (lane&15) at +32*row, 8 B k-unit (lane>>4) at +du, with
        // du compensating the swapped rows' [kh1|kh0] placement.
        const uint32_t a_rho = (uint32_t)(lane & 15);
        const uint32_t a_uu = (uint32_t)(lane >> 4);
        const uint32_t a_rotation = ((a_rho >> 2) & 3u) * 16u;
        S.a_rd[0] = (uint32_t)(wave_m_start * 64) + a_rho * 64u +
                    ((a_uu * 16u) ^ a_rotation);
        S.a_rd[1] = S.a_rd[0] + 1024u; // second 16-row fragment

    }
    else
    {
        // ---- A = [K, M], M-contiguous (the mirrored NN-B case) ------------
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_k_in_stage   = wid * 2 + (lane >> 5);
        const int a_m_global =
            m_block_start + 8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1))));
        S.a_vaddr = (uint32_t)(a_k_in_stage * a_stride_bytes + a_m_global * 2);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.k * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, (uint32_t)a_stride_bytes, a_size_bytes, false);
        S.a_stride_bytes = a_stride_bytes;
    }

    {
        // A single b128 A read supplies two four-BF16 K subsets. Lay B out
        // as two 16-row panels matching those subsets: row r maps to
        // (r % 4) + 8 * (r / 4), and the second panel adds four K rows.
        constexpr bool narrow = G::kBlockN == 64;
        const uint32_t row = narrow ? (uint32_t)(tid >> 3)
                                    : (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t r16 = row & 15u;
        const uint32_t b_k = (r16 & 3u) + 8u * (r16 >> 2) +
                             (narrow ? 4u * (row >> 4) : 0u);
        const uint32_t octet = (uint32_t)(lane & (narrow ? 7 : 15)) ^
                               (4u * (r16 & 1u));
        const uint32_t col = (uint32_t)n_block_start + 8u * octet;
        const uint32_t stride = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        const uint32_t offset = b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair = (uint64_t)b_k | ((uint64_t)offset << 32);
        S.b_rsrc = make_buffer_rsrc(p.b_ptr, stride,
                                  (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r] = (uint32_t)G::kLdsBytesA + rk * (uint32_t)(G::kBlockN * 2) + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    // Prologue: fill the ring, consume banks 0/1, prime the pre-loop slot.
    // so_a: NN walks K-contiguous A (32 B per stage); TN walks the [K, M]
    // panel row-major (a_stride_bytes per stage) -- see issue_load_and_read.
#pragma unroll
    for(index_t st = 0; st < G::kNumStages; ++st)
    {
        const uint32_t so_a =
            (uint32_t)(st * G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)S.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(st * G::kStageK * S.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            buffer_load_dwordx4_idxen_lds_t(
                S.a_rsrc, S.a_pair, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
            if constexpr(G::kBlockN == 128)
            {
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b + 4u * (uint32_t)S.b_stride_bytes,
                S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage) + 4096u);
            }
        }
        else
        {
            buffer_load_dwordx4_offen_lds(
                S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
            if constexpr(G::kBlockN == 128)
            {
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b + 4u * (uint32_t)S.b_stride_bytes,
                S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage) + 4096u);
            }
        }
    }

    wait_all_buffer_data_arrived<true>(G::kLoadsPerStage * (G::kNumStages - 1));
    if constexpr(kKind == V7UniformKind::NN)
    {
        v7k32::read_a<G, 0>(S.a_rd, a_bank[0]);
    }
    else
    {
        ds_read_m32x16_x4<0>(S.a_rb, a_bank[0]);
    }
    v7k32::read_b<G, 0>(S.b_rb, b_bank[0]);
    wait_all_buffer_data_arrived<true>(G::kLoadsPerStage * (G::kNumStages - 2));
    if constexpr(kKind == V7UniformKind::NN)
    {
        v7k32::read_a<G, G::kLdsBytesPerStage>(S.a_rd, a_bank[1]);
    }
    else
    {
        ds_read_m32x16_x4<G::kLdsBytesPerStage>(S.a_rb, a_bank[1]);
    }
    v7k32::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
    wait_all_buffer_data_arrived<true>(G::kLoadsPerStage);
    // lgkmcnt(0), not 8: the pre-loop load below overwrites slot 0, so both
    // prologue bursts must be fully drained first.
    wait_lds_data_arrived<false>(0);
    wait_all_warp_arrived();
    {
        constexpr uint32_t kPreSlot =
            (uint32_t)(((G::kPrefetchDist - 1) % G::kNumStages) * G::kLdsBytesPerStage);
        // Runtime, not constexpr: it wraps to 0 when the K extent is exactly the
        // ring's own depth (K == kNumStages * kStageK), same as the reference.
        const int kPre4 = __builtin_amdgcn_readfirstlane((S.n_stages > (int)G::kPrefetchDist - 1) ? (int)G::kPrefetchDist - 1 : 0);
        const uint32_t so_a =
            (uint32_t)(kPre4 * (int)G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)S.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(kPre4 * (int)G::kStageK * S.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            buffer_load_dwordx4_idxen_lds_t(S.a_rsrc, S.a_pair, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair, so_b, S.m0_b_base + kPreSlot);
            if constexpr(G::kBlockN == 128)
            {
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair,
                so_b + 4u * (uint32_t)S.b_stride_bytes, S.m0_b_base + kPreSlot + 4096u);
            }
        }
        else
        {
            buffer_load_dwordx4_offen_lds(S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair, so_b, S.m0_b_base + kPreSlot);
            if constexpr(G::kBlockN == 128)
            {
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair,
                so_b + 4u * (uint32_t)S.b_stride_bytes, S.m0_b_base + kPreSlot + 4096u);
            }
        }
    }

    // The k loop. One divergent branch for the whole kernel (not per step): the
    // exec-mask save/restore is paid once, and each arm is straight-line because
    // kGroupA is a compile-time parameter. The branch must stay DIVERGENT: the
    // uniform-branch variant corrupts on this toolchain (the scheduler reorders
    // the inline-asm waits).
    int kt = 0;
    if(S.wid < (int)G::kWaveGroup)
    {
#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle <= S.n_stages); go;)
        {
            stage_step<0, true>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, true>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, true>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, true>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, true>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, true>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<6, true>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<7, true>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<8, true>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<9, true>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<10, true>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<11, true, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<6, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<7, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<8, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<9, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<10, true>(S, acc, a_bank, b_bank, kt); ++kt; }
    }
    else
    {
#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle <= S.n_stages); go;)
        {
            stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, false>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, false>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<6, false>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<7, false>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<8, false>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<9, false>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<10, false>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<11, false, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<6, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<7, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<8, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<9, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<10, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    }
}



} // namespace ck_tile
#pragma clang diagnostic pop

// Unified 128x128x16 Direct-to-LDS V7 Decode pipelines for BF16 NN:
// - Bf16NNScheduleV7M128N128K16Miwt8x2 (5007): 128x128x16, 4x1 waves, 32KB LDS, 2 CTAs/CU
// - Bf16NNScheduleV7Square128Pgr4      (5018): 128x128x16, 2x2 waves PGR4, 32KB LDS, 2 CTAs/CU
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
namespace ck_tile {

namespace v7sq {
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(uint32_t base, v7u::vec4_bf16 (&out)[G::kMTilesPerWave])
{
    v7u::ds_read_b64_x4<Offset>(base, out[0], out[1], out[2], out[3]);
}
} // namespace v7sq

struct V7Miwt8x2Geometry
{
    static constexpr index_t kBlockM           = 128;
    static constexpr index_t kBlockN           = 128;
    static constexpr index_t kStageK           = 16;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 4;
    static constexpr index_t kThreads          = 256;
    static constexpr index_t kWaveTileM        = 32;
    static constexpr index_t kWaveTileN        = 128;
    static constexpr index_t kMTilesPerWave    = 2;
    static constexpr index_t kNTilesPerWave    = 8;
    static constexpr index_t kMmacPerStage     = kMTilesPerWave * kNTilesPerWave; // 16
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + kNTilesPerWave / 2; // 6
    static constexpr index_t kLoadsPerStage    = 2;
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 2;
    static constexpr index_t kPhaseCycle       = 4;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kLdsBytesA        = 4096;
    static constexpr index_t kLdsBytesB        = 4096;
    static constexpr index_t kLdsBytesPerStage = 8192;
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage;
};

template <typename Problem, index_t TileN, bool kSlcB = false, int FixedStages = 0>
struct Bf16NNScheduleV7M128N128K16Miwt8x2 : Bf16NNMatrixPipelineTraits<Problem, V7Miwt8x2Geometry, V7SmallMAccTile<V7Miwt8x2Geometry>>
{
    using G = V7Miwt8x2Geometry;
    static_assert(TileN == 128);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t a_pair, b_pair;
        uint32_t a_rd;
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
        acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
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
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        if constexpr(kSlcB)
            v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b, m0_b);
        else
            v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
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
            v7u::ds_read_m32x16_x8<kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7sm::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            issue_loads(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
            v7u::wait_all_warp_arrived();
        }
        else
        {
            const bool do_read = (kt + 1) < s.n_stages;
            if(do_read)
            {
                v7u::ds_read_m32x16_x8<kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7sm::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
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
                v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 3 < s.n_stages)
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

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

template <typename Problem, index_t TileN, bool kSlcB, int FixedStages>
CK_TILE_DEVICE void Bf16NNScheduleV7M128N128K16Miwt8x2<Problem, TileN, kSlcB, FixedStages>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;

    const index_t tid       = threadIdx.x;
    const int wid           = (int)(tid >> 6);
    const int lane          = (int)(tid & (G::kWaveSize - 1));
    const int wave_m_start  = wid * (int)G::kWaveTileM;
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

    // A = [M, K], K-contiguous (no slc)
    {
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_row_global   = m_block_start + wid * 32 + (lane >> 1);
        const uint32_t a_kh      = ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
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

        const uint32_t a_rho = (uint32_t)(lane & 15);
        const uint32_t a_uu  = (uint32_t)(lane >> 4);
        const uint32_t a_t   = (a_rho >> 2) & 1;
        const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
        S.a_rd               = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
    }

    // B = [K, N], N-contiguous
    {
        const uint32_t b_k    = (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t octet  = (uint32_t)(lane & 15) ^ (4u * (b_k & 1u));
        const uint32_t col    = (uint32_t)n_block_start + 8u * octet;
        const uint32_t stride       = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        const uint32_t index  = octet < (uint32_t)(G::kBlockN / 8) ? (uint32_t)b_k : 0xffffffffu;
        const uint32_t offset = (uint32_t)b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair              = (uint64_t)index | ((uint64_t)offset << 32);
        S.b_rsrc              = make_buffer_rsrc(
            p.b_ptr, stride, (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(4 * r + (lane & 3));
        S.b_rb[r]            = (uint32_t)G::kLdsBytesA + rk * 256u + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    if constexpr(FixedStages > 0)
    {
        static_assert(FixedStages >= 8 && (FixedStages % 4 == 0));
        issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        v7u::ds_read_m32x16_x8<0>(S.b_rb, b_bank[0]);
        v7sm::read_a<G, 0>(S.a_rd, a_bank[0]);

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
        issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        v7u::ds_read_m32x16_x8<0>(S.b_rb, b_bank[0]);
        v7sm::read_a<G, 0>(S.a_rd, a_bank[0]);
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
                v7u::ds_read_m32x16_x8<0>(S.b_rb, b_bank[0]);
                v7sm::read_a<G, 0>(S.a_rd, a_bank[0]);
            }
            else if(kt == 1)
            {
                v7u::ds_read_m32x16_x8<1 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
                v7sm::read_a<G, 1 * G::kLdsBytesPerStage>(S.a_rd, a_bank[0]);
            }
            else
            {
                v7u::ds_read_m32x16_x8<2 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
                v7sm::read_a<G, 2 * G::kLdsBytesPerStage>(S.a_rd, a_bank[0]);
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

struct V7Square128Pgr4Geometry
{
    static constexpr index_t kBlockM           = 128;
    static constexpr index_t kBlockN           = 128;
    static constexpr index_t kStageK           = 16;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 4;
    static constexpr index_t kThreads          = 256;
    static constexpr index_t kWaveTileM        = 64;
    static constexpr index_t kWaveTileN        = 64;
    static constexpr index_t kMTilesPerWave    = 4;
    static constexpr index_t kNTilesPerWave    = 4;
    static constexpr index_t kMmacPerStage     = 16;
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + kNTilesPerWave / 2; // 6
    static constexpr index_t kLoadsPerStage    = 2;
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 3;
    static constexpr index_t kPhaseCycle       = 12;
    static constexpr index_t kWaveGroup        = 2;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kLdsBytesA        = 4096;
    static constexpr index_t kLdsBytesB        = 4096;
    static constexpr index_t kLdsBytesPerStage = 8192;
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage;
};

template <typename Problem, index_t TileN>
struct Bf16NNScheduleV7Square128Pgr4 : Bf16NNMatrixPipelineTraits<Problem, V7Square128Pgr4Geometry, V7SmallMAccTile<V7Square128Pgr4Geometry>>
{
    using G = V7Square128Pgr4Geometry;
    static_assert(TileN == 128);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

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
        acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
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
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
    }

    template <int kPos,
              bool kBarrier = true,
              bool kSteady  = true,
              int kBankCur  = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 2) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 2) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        const int kStage = (kt + G::kPrefetchDist < s.n_stages) ? kt + G::kPrefetchDist : 0;
        if constexpr(kSteady)
        {
            v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            issue_loads(s, kStage, kLoadSlot);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
        }
        else
        {
            const bool do_read = (kt + 2) < s.n_stages;
            if(do_read)
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            issue_loads(s, kStage, kLoadSlot);
            if(do_read)
                v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            else
                v7u::wait_lds_data_arrived<false>(0);
        }
        mmac_tile(acc, a_bank, b_bank, kBankCur);
        v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
        if constexpr(kBarrier)
            v7u::wait_all_warp_arrived();
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

template <typename Problem, index_t TileN>
CK_TILE_DEVICE void Bf16NNScheduleV7Square128Pgr4<Problem, TileN>::run_tile(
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
    S.n_stages       = (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;
    S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
    S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

    // A = [M, K], K-contiguous (no slc)
    {
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_row_global   = m_block_start + wid * 32 + (lane >> 1);
        const uint32_t a_kh      = ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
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

        const uint32_t a_rho = (uint32_t)(lane & 15);
        const uint32_t a_uu  = (uint32_t)(lane >> 4);
        const uint32_t a_t   = (a_rho >> 2) & 1;
        const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
        S.a_rd               = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
    }

    // B = [K, N], N-contiguous
    {
        const uint32_t b_k    = (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t octet  = (uint32_t)(lane & 15) ^ (4u * (b_k & 1u));
        const uint32_t col    = (uint32_t)n_block_start + 8u * octet;
        const uint32_t stride       = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        const uint32_t index  = octet < (uint32_t)(G::kBlockN / 8) ? (uint32_t)b_k : 0xffffffffu;
        const uint32_t offset = (uint32_t)b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair              = (uint64_t)index | ((uint64_t)offset << 32);
        S.b_rsrc              = make_buffer_rsrc(
            p.b_ptr, stride, (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r]            = (uint32_t)G::kLdsBytesA + rk * 256u + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

#pragma unroll
    for(index_t st = 0; st < G::kNumStages; ++st)
    {
        const int kStage    = (st < S.n_stages) ? (int)st : 0;
        const uint32_t slot = (uint32_t)(st * G::kLdsBytesPerStage);
        issue_loads(S, kStage, slot);
    }

    wait_all_buffer_data_arrived<true>(G::kLoadsPerStage * (G::kNumStages - 2));
    wait_all_warp_arrived();
    v7sq::read_a<G, 0>(S.a_rd, a_bank[0]);
    v7sm::read_b<G, 0>(S.b_rb, b_bank[0]);
    wait_all_buffer_data_arrived<true>(G::kLoadsPerStage);
    if(S.n_stages > 1)
    {
        v7sq::read_a<G, G::kLdsBytesPerStage>(S.a_rd, a_bank[1]);
        v7sm::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
        wait_lds_data_arrived<false>(G::kReadsPerStage);
    }
    else
    {
        wait_lds_data_arrived<false>(0);
    }
    wait_all_warp_arrived();

    int kt = 0;
#pragma unroll 1
    for(bool go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages); go;)
    {
        stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        stage_step<4>(S, acc, a_bank, b_bank, kt + 4);
        stage_step<5>(S, acc, a_bank, b_bank, kt + 5);
        stage_step<6>(S, acc, a_bank, b_bank, kt + 6);
        stage_step<7>(S, acc, a_bank, b_bank, kt + 7);
        stage_step<8>(S, acc, a_bank, b_bank, kt + 8);
        stage_step<9>(S, acc, a_bank, b_bank, kt + 9);
        stage_step<10>(S, acc, a_bank, b_bank, kt + 10);
        stage_step<11, false>(S, acc, a_bank, b_bank, kt + 11);
        kt += (int)G::kPhaseCycle;
        go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages);
        wait_all_warp_arrived();
    }
    if(kt < S.n_stages) { stage_step<0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<3, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<4, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<5, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<6, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<7, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<8, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<9, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<10, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<11, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
}

template <index_t BM, index_t BN, int ResidentRows = 0>
struct V7RectK16W8Geometry
{
    static_assert((BM == 128 && BN == 256) || (BM == 256 && BN == 128));
    static constexpr index_t kBlockM           = BM;
    static constexpr index_t kBlockN           = BN;
    static constexpr index_t kStageK           = 16;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 8;
    static constexpr index_t kThreads          = 512;
    static constexpr index_t kWaveTileM        = 64;
    static constexpr index_t kWaveTileN        = 64;
    static constexpr index_t kMTilesPerWave    = 4;
    static constexpr index_t kNTilesPerWave    = 4;
    static constexpr index_t kMmacPerStage     = 16;
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + kNTilesPerWave / 2; // 6
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 3;
    static constexpr index_t kPhaseCycle       = 12;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kResidentK        = 7168;
    static constexpr index_t kResidentRowBytes = kResidentK * 2;
    static constexpr index_t kLdsBytesA        = ResidentRows == 0 ? BM * kStageK * 2 : 0;
    static constexpr index_t kLdsBytesB        = kStageK * BN * 2;
    static constexpr index_t kLdsBytesPerStage = kLdsBytesA + kLdsBytesB;
    static constexpr index_t kResidentBase     = kNumStages * kLdsBytesPerStage;
    static constexpr index_t kZeroBase         = kResidentBase + ResidentRows * kResidentRowBytes;
    static constexpr index_t kLdsBytes         = kZeroBase + (ResidentRows == 0 ? 0 : kStageK * 2);
    static_assert(kLdsBytes <= 65536);
};

using V7M128N256K16W8Geometry = V7RectK16W8Geometry<128, 256>;
using V7M256N128K16W8Geometry = V7RectK16W8Geometry<256, 128>;

template <bool M256_N128, int ResidentRows>
using V7RectK16Geometry = std::conditional_t<M256_N128,
                                             V7M256N128K16W8Geometry,
                                             V7RectK16W8Geometry<128, 256, ResidentRows>>;

template <typename Problem, bool M256_N128 = false, bool kSlcB = false, int FixedStages = 0,
          bool kMLe32 = false, int ResidentRows = 0>
struct Bf16NNScheduleV7RectK16W8 : Bf16NNMatrixPipelineTraits<
    Problem, V7RectK16Geometry<M256_N128, ResidentRows>,
    V7SmallMAccTile<V7RectK16Geometry<M256_N128, ResidentRows>>>
{
    using G = V7RectK16Geometry<M256_N128, ResidentRows>;
    using AccTile = V7SmallMAccTile<G>;
    static constexpr index_t kOperandReads =
        ResidentRows > 0 ? 1 + G::kNTilesPerWave / 2 : G::kReadsPerStage;
    static_assert(ResidentRows == 0 || (!M256_N128 && ResidentRows <= 2 &&
                  FixedStages * G::kStageK == G::kResidentK));
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t a_pair;
        uint32_t b_vaddr;
        uint32_t a_rd;
        uint32_t a_stage_mask;
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
    };

    CK_TILE_DEVICE static void preload_a(const V7UniformTileParams& p, int tid)
    {
        constexpr uint32_t kLaneBytes = 16;
        constexpr uint32_t kWaveBytes = G::kWaveSize * kLaneBytes;
        constexpr uint32_t kStripesPerRow = G::kResidentRowBytes / kWaveBytes;
        static_assert(G::kResidentRowBytes % kWaveBytes == 0);
        const uint32_t wave = static_cast<uint32_t>(tid) / G::kWaveSize;
        const uint32_t lane_bytes = (static_cast<uint32_t>(tid) % G::kWaveSize) * kLaneBytes;
        const uint32_t row_pitch = static_cast<uint32_t>(p.a_stride) * 2;
        const auto rsrc = v7u::make_buffer_rsrc(
            p.a_ptr, row_pitch, (static_cast<uint32_t>(p.m) - 1) * row_pitch + G::kResidentRowBytes,
            false);

        if(tid < G::kStageK / 4)
        {
            const uint32_t addr = G::kZeroBase + static_cast<uint32_t>(tid) * 8;
            const v7u::vec4_bf16 zeros{0, 0, 0, 0};
            asm volatile("ds_write_b64 %0, %1" :: "v"(addr), "v"(zeros) : "memory");
        }
        for(uint32_t stripe = wave; stripe < ResidentRows * kStripesPerRow; stripe += G::kWaves)
        {
            const uint32_t row = static_cast<uint32_t>(p.m_start) + stripe / kStripesPerRow;
            const uint32_t offset = row * row_pitch + (stripe % kStripesPerRow) * kWaveBytes;
            v7u::buffer_load_dwordx4_offen_lds(
                rsrc, lane_bytes, __builtin_amdgcn_readfirstlane(offset),
                __builtin_amdgcn_readfirstlane(G::kResidentBase + stripe * kWaveBytes));
        }
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<true>(0);
    }

    template <uint32_t Offset>
    CK_TILE_DEVICE static void read_a(const Addr& s,
                                     int kStage,
                                     v7u::vec4_bf16 (&out)[G::kMTilesPerWave])
    {
        if constexpr(ResidentRows > 0)
        {
            const uint32_t addr = s.a_rd + (static_cast<uint32_t>(kStage * G::kStageK * 2) &
                                             s.a_stage_mask);
            asm volatile("ds_read_b64 %0, %1" : "=&v"(out[0]) : "v"(addr) : "memory");
            const v7u::vec4_bf16 zeros{0, 0, 0, 0};
            out[1] = zeros;
            out[2] = zeros;
            out[3] = zeros;
        }
        else
            v7sq::read_a<G, Offset>(s.a_rd, out);
    }

    CK_TILE_DEVICE static void load_b_lds(const v7u::buffer_rsrc_t& rsrc,
                                          uint32_t vaddr,
                                          uint32_t soffset,
                                          uint32_t m0)
    {
        if constexpr(kSlcB)
        {
            asm volatile("s_mov_b32 m0, %[m0]\n\t"
                         "buffer_load_dwordx4 %[v], %[rsrc], %[so] offen slc lds\n"
                         :
                         : [v] "v"(vaddr), [rsrc] "s"(rsrc), [so] "s"(soffset), [m0] "s"(m0)
                         : "memory");
        }
        else
        {
            v7u::buffer_load_dwordx4_offen_lds(rsrc, vaddr, soffset, m0);
        }
    }

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
        acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
        }
        v7u::set_prio<1>();
    }

    template <bool kLoadA, bool kLoadB>
    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        if constexpr(kLoadA)
        {
            const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
            const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
            v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        }
        if constexpr(kLoadB)
        {
            const uint32_t so_b =
                __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
            const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
            load_b_lds(s.b_rsrc, s.b_vaddr, so_b, m0_b);
        }
    }

    template <bool kLoadA,
              bool kLoadB,
              int kPos,
              bool kBarrier      = true,
              bool kSteady       = true,
              int kBankCur       = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 2) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 2) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void
    stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        constexpr int kLoads = (kLoadA ? 1 : 0) + (kLoadB ? 1 : 0);
        if constexpr(FixedStages >= 16)
        {
            if constexpr(kSteady)
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                read_a<kReadSlot>(s, kt + 2, a_bank[kBankNext]);
                issue_loads<kLoadA, kLoadB>(s, kt + G::kPrefetchDist, kLoadSlot);
                v7u::wait_lds_data_arrived<false>(kOperandReads);
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                v7u::wait_all_buffer_data_arrived<false>(kLoads);
                if constexpr(kBarrier)
                    v7u::wait_all_warp_arrived();
            }
            else
            {
                const bool do_read = (kt + 2) < FixedStages;
                if(do_read)
                {
                    v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                    read_a<kReadSlot>(s, kt + 2, a_bank[kBankNext]);
                    v7u::wait_lds_data_arrived<false>(kOperandReads);
                }
                else
                {
                    v7u::wait_lds_data_arrived<false>(0);
                }
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                if(do_read)
                {
                    v7u::wait_all_buffer_data_arrived<false>(0);
                    if constexpr(kBarrier)
                        v7u::wait_all_warp_arrived();
                }
            }
            return;
        }
        const int kStage     = (kt + G::kPrefetchDist < s.n_stages) ? kt + G::kPrefetchDist : 0;
        if constexpr(kSteady)
        {
            v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            issue_loads<kLoadA, kLoadB>(s, kStage, kLoadSlot);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
        }
        else
        {
            const bool do_read = (kt + 2) < s.n_stages;
            if(do_read)
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            issue_loads<kLoadA, kLoadB>(s, kStage, kLoadSlot);
            if(do_read)
                v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            else
                v7u::wait_lds_data_arrived<false>(0);
        }
        mmac_tile(acc, a_bank, b_bank, kBankCur);
        v7u::wait_all_buffer_data_arrived<false>(kLoads);
        if constexpr(kBarrier)
            v7u::wait_all_warp_arrived();
    }

    template <bool kLoadA, bool kLoadB>
    CK_TILE_DEVICE static void run_loop(Addr& S, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank)
    {
        using namespace v7u_detail;
        constexpr int kLoads = (kLoadA ? 1 : 0) + (kLoadB ? 1 : 0);
#pragma unroll
        for(index_t st = 0; st < G::kNumStages; ++st)
        {
            const int kStage    = (st < S.n_stages) ? (int)st : 0;
            const uint32_t slot = (uint32_t)(st * G::kLdsBytesPerStage);
            issue_loads<kLoadA, kLoadB>(S, kStage, slot);
        }
        wait_all_buffer_data_arrived<true>(kLoads * (G::kNumStages - 2));
        wait_all_warp_arrived();
        read_a<0>(S, 0, a_bank[0]);
        v7sm::read_b<G, 0>(S.b_rb, b_bank[0]);
        wait_all_buffer_data_arrived<true>(kLoads);
        if(S.n_stages > 1)
        {
            read_a<G::kLdsBytesPerStage>(S, 1, a_bank[1]);
            v7sm::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
            wait_lds_data_arrived<false>(kOperandReads);
        }
        else
        {
            wait_lds_data_arrived<false>(0);
        }
        wait_all_warp_arrived();

        if constexpr(FixedStages >= 16)
        {
            constexpr int kSteadyCyclesEnd =
                ((FixedStages - (int)G::kPrefetchDist) / (int)G::kPhaseCycle) * (int)G::kPhaseCycle;
#pragma unroll 1
            for(int kt = 0; kt < kSteadyCyclesEnd; kt += (int)G::kPhaseCycle)
            {
                stage_step<kLoadA, kLoadB, 0>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<kLoadA, kLoadB, 1>(S, acc, a_bank, b_bank, kt + 1);
                stage_step<kLoadA, kLoadB, 2>(S, acc, a_bank, b_bank, kt + 2);
                stage_step<kLoadA, kLoadB, 3>(S, acc, a_bank, b_bank, kt + 3);
                stage_step<kLoadA, kLoadB, 4>(S, acc, a_bank, b_bank, kt + 4);
                stage_step<kLoadA, kLoadB, 5>(S, acc, a_bank, b_bank, kt + 5);
                stage_step<kLoadA, kLoadB, 6>(S, acc, a_bank, b_bank, kt + 6);
                stage_step<kLoadA, kLoadB, 7>(S, acc, a_bank, b_bank, kt + 7);
                stage_step<kLoadA, kLoadB, 8>(S, acc, a_bank, b_bank, kt + 8);
                stage_step<kLoadA, kLoadB, 9>(S, acc, a_bank, b_bank, kt + 9);
                stage_step<kLoadA, kLoadB, 10>(S, acc, a_bank, b_bank, kt + 10);
                stage_step<kLoadA, kLoadB, 11, false>(S, acc, a_bank, b_bank, kt + 11);
                wait_all_warp_arrived();
            }
            static_for<0, FixedStages - kSteadyCyclesEnd, 1>{}([&](auto ti) {
                constexpr int kOff         = decltype(ti)::value;
                constexpr int kKt          = kSteadyCyclesEnd + kOff;
                constexpr bool kSteadyStep = (kKt + (int)G::kPrefetchDist) < FixedStages;
                stage_step<kLoadA, kLoadB, kOff % 12, true, kSteadyStep>(
                    S, acc, a_bank, b_bank, kKt);
            });
            return;
        }

        int kt = 0;
#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages); go;)
        {
            stage_step<kLoadA, kLoadB, 0>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<kLoadA, kLoadB, 1>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<kLoadA, kLoadB, 2>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<kLoadA, kLoadB, 3>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<kLoadA, kLoadB, 4>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<kLoadA, kLoadB, 5>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<kLoadA, kLoadB, 6>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<kLoadA, kLoadB, 7>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<kLoadA, kLoadB, 8>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<kLoadA, kLoadB, 9>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<kLoadA, kLoadB, 10>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<kLoadA, kLoadB, 11, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 1, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 2, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 3, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 4, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 5, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 6, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 7, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 8, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 9, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 10, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 11, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        using namespace v7u_detail;
        (void)smem;

        const index_t tid       = threadIdx.x;
        const int wid           = (int)(tid >> 6);
        const int lane          = (int)(tid & (G::kWaveSize - 1));
        const int wave_m        = M256_N128 ? (wid >> 1) : (wid >> 2);
        const int wave_n        = M256_N128 ? (wid & 1) : (wid & 3);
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

        // A = [M, K], K-contiguous
        if constexpr(ResidentRows > 0)
        {
            const int row = wave_m_start + (lane & 15);
            const bool active = row < ResidentRows;
            S.a_rd = active ? G::kResidentBase + row * G::kResidentRowBytes + (lane >> 4) * 8
                            : G::kZeroBase;
            S.a_stage_mask = active ? 0xffffffffu : 0;
        }
        else
        {
            const int a_stride_bytes = (int)p.a_stride * 2;
            const int a_row_global   = m_block_start + (M256_N128 ? wid : (wid & 3)) * 32 + (lane >> 1);
            const uint32_t a_kh      = ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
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

            const uint32_t a_rho = (uint32_t)(lane & 15);
            const uint32_t a_uu  = (uint32_t)(lane >> 4);
            const uint32_t a_t   = (a_rho >> 2) & 1;
            const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
            S.a_rd               = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
        }

        // B = [K, N], N-contiguous
        {
            const int b_k_in_stage = M256_N128
                ? ((wid & 3) * 4 + (lane >> 4))
                : (wid * 2 + (lane >> 5));
            const int b_n_global = M256_N128
                ? (n_block_start + 8 * ((lane & 15) ^ (4 * (b_k_in_stage & 1))))
                : (n_block_start + 8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1)))));
            S.b_vaddr                   = (uint32_t)(b_k_in_stage * S.b_stride_bytes + b_n_global * 2);
            const uint32_t b_size_bytes = (uint32_t)((int64_t)p.k * S.b_stride_bytes);
            S.b_rsrc = make_buffer_rsrc(p.b_ptr, (uint32_t)S.b_stride_bytes, b_size_bytes, false);
        }

        if constexpr(M256_N128)
        {
            const uint32_t rk = (uint32_t)(lane >> 2);
            const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
            for(int r = 0; r < 2; ++r)
            {
                const uint32_t o = (uint32_t)(8 * wave_n) + 4u * (uint32_t)r + (uint32_t)(lane & 3);
                S.b_rb[r]        = (uint32_t)G::kLdsBytesA + rk * 256u + 16u * (o ^ ph);
            }
        }
        else
        {
            const uint32_t rw    = (uint32_t)((lane >> 2) & 1);
            const uint32_t ph    = 4u * rw;
            const uint32_t b_rd0 = (uint32_t)G::kLdsBytesA + (uint32_t)(1024 * (lane >> 3)) + 512u * rw;
#pragma unroll
            for(int r = 0; r < 2; ++r)
            {
                const uint32_t o = (uint32_t)(8 * wave_n) + 4u * (uint32_t)r + (uint32_t)(lane & 3);
                S.b_rb[r]        = b_rd0 + 16u * (o ^ ph);
            }
        }

        AOpBank a_bank;
        BOpBank b_bank;
        if constexpr(ResidentRows > 0)
        {
            preload_a(p, tid);
            run_loop<false, true>(S, acc, a_bank, b_bank);
        }
        else if constexpr(M256_N128)
        {
            if(wid < 4)
                run_loop<true, true>(S, acc, a_bank, b_bank);
            else
                run_loop<true, false>(S, acc, a_bank, b_bank);
        }
        else
        {
            if constexpr(kMLe32)
            {
                if(__builtin_amdgcn_readfirstlane(wid) == 0)
                    run_loop<true, true>(S, acc, a_bank, b_bank);
                else
                    run_loop<false, true>(S, acc, a_bank, b_bank);
            }
            else
            {
                if(wid < 4)
                    run_loop<true, true>(S, acc, a_bank, b_bank);
                else
                    run_loop<false, true>(S, acc, a_bank, b_bank);
            }
        }
    }
};

template <typename Problem, bool kSlcB = false, int FixedStages = 0, bool kMLe32 = false,
          int ResidentRows = 0>
using GemmPipelineV7M128N256K16W8 = Bf16NNMatrixPipeline<
    Bf16NNScheduleV7RectK16W8<Problem, false, kSlcB, FixedStages, kMLe32, ResidentRows>>;

template <typename Problem>
using GemmPipelineV7M256N128K16W8 = Bf16NNMatrixPipeline<Bf16NNScheduleV7RectK16W8<Problem, true>>;

// Compatibility names select policies; they are not independent pipelines.
template <typename Problem, index_t TileN, bool kSlcB = false, int FixedStages = 0>
using GemmPipelineV7M128N128K16Miwt8x2 = Bf16NNMatrixPipeline<Bf16NNScheduleV7M128N128K16Miwt8x2<Problem, TileN, kSlcB, FixedStages>>;

template <typename Problem, index_t TileN>
using GemmPipelineV7Square128Pgr4 = Bf16NNMatrixPipeline<Bf16NNScheduleV7Square128Pgr4<Problem, TileN>>;

template <typename Problem, bool M256_N128 = false>
using GemmPipelineV7RectK16W8 = Bf16NNMatrixPipeline<Bf16NNScheduleV7RectK16W8<Problem, M256_N128>>;

} // namespace ck_tile
#pragma clang diagnostic pop

// Tail schedules for 128- and 256-column tiles.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
namespace ck_tile {

template <index_t TileN>
struct Bf16NNTailGeometry
{
    static_assert(TileN == 128 || TileN == 256);
    static constexpr index_t kBlockM = 128, kBlockN = TileN, kStageK = 16;
    static constexpr index_t kWaveSize = 64, kWaves = TileN == 256 ? 8 : 4;
    static constexpr index_t kThreads = kWaves * kWaveSize;
    static constexpr index_t kWaveTileM = 64, kWaveTileN = 64;
    static constexpr index_t kMTilesPerWave = 4, kNTilesPerWave = 4;
    static constexpr index_t kMmacPerStage = 16;
    static constexpr index_t kNumStages = 4, kOpRing = 3, kPhaseCycle = 12;
    static constexpr index_t kWaveGroup = kWaves / 2, kPrefetchDist = 5;
    static constexpr index_t kLdsBytesA = 4096, kLdsBytesB = TileN * 32;
    static constexpr index_t kLdsBytesPerStage = kLdsBytesA + kLdsBytesB;
    static constexpr index_t kLdsBytes = kNumStages * kLdsBytesPerStage;
    static constexpr index_t kNWaveShift = TileN == 256 ? 2 : 1;
    static constexpr index_t kNWaveMask = TileN == 256 ? 3 : 1;
    static constexpr index_t kABytesPerWave = kLdsBytesA / kWaves;
    static constexpr index_t kALoadBytes = kABytesPerWave / kWaveSize;
    static constexpr index_t kARowsPerWave = TileN == 256 ? 16 : 32;
    static constexpr index_t kARowShift = TileN == 256 ? 2 : 1;
    static constexpr index_t kBRowShift = TileN == 256 ? 5 : 4;
    static constexpr index_t kBPackMask = TileN == 256 ? 31 : 15;
};

// Four waves cover the full 128 columns and distinct 32-row strips.
struct Bf16NNTailWideWave : Bf16NNTailGeometry<128>
{
    static constexpr index_t kWaveTileM = 32, kWaveTileN = 128;
    static constexpr index_t kMTilesPerWave = 2, kNTilesPerWave = 8;
    static constexpr index_t kNWaveShift = 0, kNWaveMask = 0;
};

template <index_t TileN, bool TransposeWideWave>
using Bf16NNTailWaveGeometry = std::conditional_t<TransposeWideWave, Bf16NNTailWideWave,
                                                  Bf16NNTailGeometry<TileN>>;

namespace bf16_nn_tail {
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(uint32_t base, v7u::vec4_bf16 (&out)[G::kMTilesPerWave])
{
    if constexpr(G::kMTilesPerWave == 2)
        v7sm::read_a<G, Offset>(base, out);
    else
        v7u::ds_read_b64_x4<Offset>(base, out[0], out[1], out[2], out[3]);
}

template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_b(const uint32_t (&rb)[G::kNTilesPerWave / 2],
                           v7u::vec4_bf16 (&out)[G::kNTilesPerWave])
{
    if constexpr(G::kNTilesPerWave == 8)
        v7u::ds_read_m32x16_x8<Offset>(rb, out);
    else
        v7sm::read_b<G, Offset>(rb, out);
}

template <index_t TileN>
CK_TILE_DEVICE void load_a(v7u::buffer_rsrc_t rsrc, uint64_t pair,
                           uint32_t soffset, uint32_t m0)
{
    if constexpr(TileN == 256)
    {
        asm volatile("s_mov_b32 m0, %[m0]\n\t"
                     "buffer_load_dwordx2 %[pair], %[rsrc], %[so] idxen offen lds\n"
                     : : [pair] "v"(pair), [rsrc] "s"(rsrc), [so] "s"(soffset),
                         [m0] "s"(m0) : "memory");
    }
    else
    {
        v7u::buffer_load_dwordx4_idxen_lds(rsrc, pair, soffset, m0);
    }
}
} // namespace bf16_nn_tail

template <typename Problem, index_t TileN, int FixedStages = 0, bool TransposeWideWave = false>
struct Bf16NNTailSchedule
    : Bf16NNMatrixPipelineTraits<Problem,
                                 Bf16NNTailWaveGeometry<TileN, TransposeWideWave>,
                                 V7SmallMAccTile<Bf16NNTailWaveGeometry<TileN, TransposeWideWave>>>
{
    using G       = Bf16NNTailWaveGeometry<TileN, TransposeWideWave>;
    static_assert(!TransposeWideWave || TileN == 128);
    static_assert(TileN == 128 || TileN == 256);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind = V7UniformKind::NN;

    static constexpr V7UniformKind kind = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    // Per-thread scalar state: the descriptors / per-lane bases the k loop needs.
    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint32_t a_vaddr, b_vaddr;      // per-lane global byte offsets (TN, NN-B)
        uint64_t b_pair;
        uint64_t a_pair;                // NN A: {index, offset} idxen pair
        uint32_t a_rd;                  // NN A b64 read base
        uint32_t a_rb[2];               // TN A m32x16 read bases
        uint32_t b_rb[G::kNTilesPerWave / 2];               // B m32x16 read bases
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int a_stride_bytes;   // TN: the A panel's row pitch (the k advance);
                              // NN keeps the K-contiguous 2-byte advance and
                              // never reads this.
        int n_stages;
        int wid;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                      const AOpBank& a_bank,
                                      const BOpBank& b_bank,
                                      int bank)
    {
        const auto multiply = [](const auto& a, const auto& b, const auto& c) {
            if constexpr(TransposeWideWave)
                return v7u::mmac_bf16(b, a, c);
            else
                return v7u::mmac_bf16(a, b, c);
        };
        // The pragma-unrolled loop body is written out for bank 0 so the MMAC
        // burst starts with a `s_setprio 3` as in the reference kernel.
        acc.v[0] = multiply(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = multiply(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
        }
        v7u::set_prio<1>();
    }

    template <int kBank, uint32_t kReadSlot, uint32_t kLoadSlot, bool kDoRead = true, bool kDoLoad = true>
    CK_TILE_DEVICE static void issue_load_and_read(Addr& s,
                                                   AOpBank& a_bank,
                                                   BOpBank& b_bank,
                                                   int kt)
    {
        if(kDoRead && (FixedStages > 0 || (kt + 2) < s.n_stages))
        {
            if constexpr(kKind == V7UniformKind::NN)
            {
                bf16_nn_tail::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
                bf16_nn_tail::read_a<G, kReadSlot>(s.a_rd, a_bank[kBank]);
            }
            else
            {
                bf16_nn_tail::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
                v7u::ds_read_m32x16_x4<kReadSlot>(s.a_rb, a_bank[kBank]);
            }
        }
        if constexpr(!kDoLoad)
            return;
        // The k advance rides the soffsets in every form: the descriptor base is
        // never rewritten inside the loop.
        const int kStage   = FixedStages > 0
                                 ? (kt + G::kPrefetchDist)
                                 : ((kt + G::kPrefetchDist < s.n_stages) ? kt + G::kPrefetchDist : 0);
        // A's k advance: NN walks a K-contiguous [M, K] operand (32 B per
        // 16-wide stage); TN walks the [K, M] panel row-major, so one stage is
        // a_stride_bytes (16 panel rows). The reference kernels advance
        // exactly this way (bf16_gemm_tn_hipc issue_load_and_read).
        const uint32_t so_a =
            (uint32_t)(kStage * G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)s.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(kStage * G::kStageK * s.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            bf16_nn_tail::load_a<TileN>(
                s.a_rsrc, s.a_pair, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b, s.m0_b_base + kLoadSlot);
        }
        else
        {
            v7u::buffer_load_dwordx4_offen_lds(
                s.a_rsrc, s.a_vaddr, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_idxen_lds(
                s.b_rsrc, s.b_pair, so_b, s.m0_b_base + kLoadSlot);
        }
    }

    // One k-stage. kGroupA selects the phase order (compile-time: the divergent
    // runtime branch per step compiled to a full exec-mask prologue every step);
    // kBarrier=false on the last step of an unrolled cycle, where the caller
    // emits the barrier after its loop control so the trip test overlaps the
    // drain instead of being exposed behind it.
    template <int kPos,
              bool kGroupA  = false,
              bool kBarrier = true,
              bool kDoRead  = true,
              bool kDoLoad  = true,
              int kVmCnt    = 4,
              int kBankCur  = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 2) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 2) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot =
                  (uint32_t)(((kPos + G::kPrefetchDist) % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(kGroupA)
        {
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot, kDoRead, kDoLoad>(s, a_bank, b_bank, kt);
            if constexpr(kDoRead)
                v7u::wait_lds_data_arrived<false>(G::kMTilesPerWave + G::kNTilesPerWave / 2);
        }
        else
        {
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot, kDoRead, kDoLoad>(s, a_bank, b_bank, kt);
            if constexpr(kDoRead)
                v7u::wait_lds_data_arrived<false>(G::kMTilesPerWave + G::kNTilesPerWave / 2);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
        }
        if constexpr(kVmCnt >= 0)
            v7u::wait_all_buffer_data_arrived<false>(kVmCnt);
        // Retire the look-ahead reads before the block barrier: on the next
        // step a different wave can overwrite that shared ring slot.
        if constexpr(kDoRead)
            v7u::wait_lds_data_arrived<false>(0);
        if constexpr(kBarrier)
        {
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

// ---------------------------------------------------------------------------
// The tile body. Written once, with `if constexpr` on the operand layout; the
// ring arithmetic follows the original V7 kernel. The smaller MMAC bursts
// require the additional LDS completion wait before each block barrier.
// ---------------------------------------------------------------------------
template <typename Problem, index_t TileN, int FixedStages, bool TransposeWideWave>
CK_TILE_DEVICE void Bf16NNTailSchedule<Problem, TileN, FixedStages, TransposeWideWave>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;   // the ring is the launcher's dynamic LDS allocation

    const index_t tid  = threadIdx.x;
    const int wid      = (int)(tid >> 6);
    const int lane     = (int)(tid & (G::kWaveSize - 1));
    const int wave_m   = wid >> G::kNWaveShift;
    const int wave_n   = wid & G::kNWaveMask;
    const int wave_m_start = wave_m * (int)G::kWaveTileM;

    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i) acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.wid            = wid;
    S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;

    const uint32_t m0_a_base = __builtin_amdgcn_readfirstlane((uint32_t)(wid * G::kABytesPerWave));
    const uint32_t m0_b_base =
        __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));
    S.m0_a_base = m0_a_base;
    S.m0_b_base = m0_b_base;

    if constexpr(kKind == V7UniformKind::NN)
    {
        // ---- A = [M, K], K-contiguous ------------------------------------
        const int a_stride_bytes = (int)p.a_stride * 2;
        // Narrow tiles load two 16 B halves per row; wide tiles load four
        // 8 B quarters. Both preserve the original row-dependent half swap.
        const int a_row_global =
            m_block_start + wid * G::kARowsPerWave + (lane >> G::kARowShift);
        uint32_t a_kh;
        if constexpr(TileN == 256)
            a_kh = (uint32_t)(lane & 3) ^ (2u * ((uint32_t)(lane >> 4) & 1u));
        else
            a_kh = ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
        // Descriptor STRIDE = rotation period: the largest power-of-two multiple
        // of 64 that fits the 14-bit field. Non-power-of-two pitches keep the
        // rotation through the idxen split (index*STRIDE + row*rem + col is
        // byte-identical to row*pitch + col).
        S.a_stride_bytes    = a_stride_bytes;   // unused on the NN advance path
        uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
        // Rows past this group's M must not be fetched: the strided idxen
        // descriptor range-checks the INDEX, and its size field (bytes) does
        // not bound the row count. Mask padded M rows explicitly.
        // Index 0xffffffff is out of range for any size: the load
        // writes 0 into the row's LDS slot without a memory access (measured).
        const uint32_t a_index =
            a_row_global < p.m && a_row_global < m_block_start + G::kBlockM ? (uint32_t)a_row_global : 0xffffffffu;
        S.a_pair = (uint64_t)a_index |
                   ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * G::kALoadBytes)) << 32);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);
        // Read base: row (lane&15) at +32*row, 8 B k-unit (lane>>4) at +du, with
        // du compensating the swapped rows' [kh1|kh0] placement.
        const uint32_t a_rho = (uint32_t)(lane & 15);
        const uint32_t a_uu  = (uint32_t)(lane >> 4);
        const uint32_t a_t   = (a_rho >> 2) & 1;
        const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
        S.a_rd = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
    }
    else
    {
        // ---- A = [K, M], M-contiguous (the mirrored NN-B case) ------------
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_k_in_stage   = wid * 2 + (lane >> 5);
        const int a_m_global =
            m_block_start + 8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1))));
        S.a_vaddr = (uint32_t)(a_k_in_stage * a_stride_bytes + a_m_global * 2);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.k * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, (uint32_t)a_stride_bytes, a_size_bytes, false);
        S.a_stride_bytes = a_stride_bytes;
    }

    {
        // Four/eight waves write a 16xTileN B panel. The original per-lane
        // mapping is selected by the compile-time geometry; tail octets are
        // zero-filled through an invalid INDEX.
        const int b_k = (int)tid >> G::kBRowShift;
        const uint32_t octet = (uint32_t)(lane & G::kBPackMask) ^ (4u * (uint32_t)(b_k & 1));
        const uint32_t col = (uint32_t)n_block_start + 8u * octet;
        uint32_t stride = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        // Contract N%8==0: a complete BF16 octet is either inside this
        // row or zero-filled by invalid idxen. Both load and store mask N.
        const uint32_t index = col + 8u <= (uint32_t)p.n ? (uint32_t)b_k : 0xffffffffu;
        const uint32_t offset = (uint32_t)b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair = (uint64_t)index | ((uint64_t)offset << 32);
        S.b_rsrc = make_buffer_rsrc(p.b_ptr, stride,
                                  (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r] = (uint32_t)G::kLdsBytesA + rk * (uint32_t)(TileN * 2) + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    // Prologue: fill the ring, consume banks 0/1, prime the pre-loop slot.
    // so_a: NN walks K-contiguous A (32 B per stage); TN walks the [K, M]
    // panel row-major (a_stride_bytes per stage) -- see issue_load_and_read.
#pragma unroll
    for(index_t st = 0; st < G::kNumStages; ++st)
    {
        const uint32_t so_a =
            (uint32_t)(st * G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)S.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(st * G::kStageK * S.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            bf16_nn_tail::load_a<TileN>(
                S.a_rsrc, S.a_pair, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
        else
        {
            buffer_load_dwordx4_offen_lds(
                S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_idxen_lds(
                S.b_rsrc, S.b_pair, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
    }

    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 1));
    if constexpr(kKind == V7UniformKind::NN)
    {
        bf16_nn_tail::read_a<G, 0>(S.a_rd, a_bank[0]);
    }
    else
    {
        ds_read_m32x16_x4<0>(S.a_rb, a_bank[0]);
    }
    bf16_nn_tail::read_b<G, 0>(S.b_rb, b_bank[0]);
    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 2));
    if constexpr(kKind == V7UniformKind::NN)
    {
        bf16_nn_tail::read_a<G, G::kLdsBytesPerStage>(S.a_rd, a_bank[1]);
    }
    else
    {
        ds_read_m32x16_x4<G::kLdsBytesPerStage>(S.a_rb, a_bank[1]);
    }
    bf16_nn_tail::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
    wait_all_buffer_data_arrived<true>(2);
    // lgkmcnt(0), not 8: the pre-loop load below overwrites slot 0, so both
    // prologue bursts must be fully drained first.
    wait_lds_data_arrived<false>(0);
    wait_all_warp_arrived();
    {
        constexpr uint32_t kPreSlot =
            (uint32_t)(((G::kPrefetchDist - 1) % G::kNumStages) * G::kLdsBytesPerStage);
        // Runtime, not constexpr: it wraps to 0 when the K extent is exactly the
        // ring's own depth (K == kNumStages * kStageK), same as the reference.
        const int kPre4 = __builtin_amdgcn_readfirstlane((S.n_stages > (int)G::kPrefetchDist - 1) ? (int)G::kPrefetchDist - 1 : 0);
        const uint32_t so_a =
            (uint32_t)(kPre4 * (int)G::kStageK *
                       (kKind == V7UniformKind::NN ? 2u : (uint32_t)S.a_stride_bytes));
        const uint32_t so_b = (uint32_t)(kPre4 * (int)G::kStageK * S.b_stride_bytes);
        if constexpr(kKind == V7UniformKind::NN)
        {
            bf16_nn_tail::load_a<TileN>(S.a_rsrc, S.a_pair, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair, so_b, S.m0_b_base + kPreSlot);
        }
        else
        {
            buffer_load_dwordx4_offen_lds(S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_idxen_lds(S.b_rsrc, S.b_pair, so_b, S.m0_b_base + kPreSlot);
        }
    }

    // The k loop. One divergent branch for the whole kernel (not per step): the
    // exec-mask save/restore is paid once, and each arm is straight-line because
    // kGroupA is a compile-time parameter. The branch must stay DIVERGENT: the
    // uniform-branch variant corrupts on this toolchain (the scheduler reorders
    // the inline-asm waits).
    int kt = 0;
    if(S.wid < (int)G::kWaveGroup)
    {
        if constexpr(FixedStages > 0)
        {
            static_assert(FixedStages >= (int)G::kPhaseCycle);
            constexpr int kMainEnd = ((FixedStages - (int)G::kPrefetchDist) / (int)G::kPhaseCycle) * (int)G::kPhaseCycle;
#pragma unroll 1
            for(; kt < kMainEnd; kt += (int)G::kPhaseCycle)
            {
                stage_step<0, true>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<1, true>(S, acc, a_bank, b_bank, kt + 1);
                stage_step<2, true>(S, acc, a_bank, b_bank, kt + 2);
                stage_step<3, true>(S, acc, a_bank, b_bank, kt + 3);
                stage_step<4, true>(S, acc, a_bank, b_bank, kt + 4);
                stage_step<5, true>(S, acc, a_bank, b_bank, kt + 5);
                stage_step<6, true>(S, acc, a_bank, b_bank, kt + 6);
                stage_step<7, true>(S, acc, a_bank, b_bank, kt + 7);
                stage_step<8, true>(S, acc, a_bank, b_bank, kt + 8);
                stage_step<9, true>(S, acc, a_bank, b_bank, kt + 9);
                stage_step<10, true>(S, acc, a_bank, b_bank, kt + 10);
                stage_step<11, true, false>(S, acc, a_bank, b_bank, kt + 11);
                wait_all_warp_arrived();
            }
            static_for<0, FixedStages - kMainEnd, 1>{}([&](auto si) {
                constexpr int j      = decltype(si)::value;
                constexpr int kPos   = j % (int)G::kPhaseCycle;
                constexpr int kStage = kMainEnd + j;
                constexpr bool kRead = (kStage + 2 < FixedStages);
                constexpr bool kLoad = (kStage + (int)G::kPrefetchDist < FixedStages);
                constexpr int kRem   = FixedStages - 1 - kStage;
                constexpr int kVm    = kLoad ? 4 : (kRem == 4 ? 2 : (kRem == 3 ? 0 : -1));
                constexpr bool kBar  = (kStage + 2 < FixedStages);
                stage_step<kPos, true, kBar, kRead, kLoad, kVm>(S, acc, a_bank, b_bank, kStage);
            });
        }
        else
        {
        #pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle <= S.n_stages); go;)
        {
            stage_step<0, true>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, true>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, true>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, true>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, true>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, true>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<6, true>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<7, true>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<8, true>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<9, true>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<10, true>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<11, true, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<6, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<7, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<8, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<9, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<10, true>(S, acc, a_bank, b_bank, kt); ++kt; }
        }
    }
    else
    {
        if constexpr(FixedStages > 0)
        {
            static_assert(FixedStages >= (int)G::kPhaseCycle);
            constexpr int kMainEnd = ((FixedStages - (int)G::kPrefetchDist) / (int)G::kPhaseCycle) * (int)G::kPhaseCycle;
#pragma unroll 1
            for(; kt < kMainEnd; kt += (int)G::kPhaseCycle)
            {
                stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
                stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
                stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
                stage_step<4, false>(S, acc, a_bank, b_bank, kt + 4);
                stage_step<5, false>(S, acc, a_bank, b_bank, kt + 5);
                stage_step<6, false>(S, acc, a_bank, b_bank, kt + 6);
                stage_step<7, false>(S, acc, a_bank, b_bank, kt + 7);
                stage_step<8, false>(S, acc, a_bank, b_bank, kt + 8);
                stage_step<9, false>(S, acc, a_bank, b_bank, kt + 9);
                stage_step<10, false>(S, acc, a_bank, b_bank, kt + 10);
                stage_step<11, false, false>(S, acc, a_bank, b_bank, kt + 11);
                wait_all_warp_arrived();
            }
            static_for<0, FixedStages - kMainEnd, 1>{}([&](auto si) {
                constexpr int j      = decltype(si)::value;
                constexpr int kPos   = j % (int)G::kPhaseCycle;
                constexpr int kStage = kMainEnd + j;
                constexpr bool kRead = (kStage + 2 < FixedStages);
                constexpr bool kLoad = (kStage + (int)G::kPrefetchDist < FixedStages);
                constexpr int kRem   = FixedStages - 1 - kStage;
                constexpr int kVm    = kLoad ? 4 : (kRem == 4 ? 2 : (kRem == 3 ? 0 : -1));
                constexpr bool kBar  = (kStage + 2 < FixedStages);
                stage_step<kPos, false, kBar, kRead, kLoad, kVm>(S, acc, a_bank, b_bank, kStage);
            });
        }
        else
        {
        #pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle <= S.n_stages); go;)
        {
            stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<4, false>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<5, false>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<6, false>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<7, false>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<8, false>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<9, false>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<10, false>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<11, false, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<4, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<5, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<6, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<7, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<8, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<9, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<10, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        }
    }
}

// Compatibility names select policies; they are not independent pipelines.
template <typename Problem, index_t TileN, int FixedStages = 0, bool TransposeWideWave = false>
using GemmPipelineV7Tail128 =
    Bf16NNMatrixPipeline<Bf16NNTailSchedule<Problem, TileN, FixedStages, TransposeWideWave>>;

template <typename Problem, index_t TileN, int FixedStages = 0>
using GemmPipelineV7Tail256 = Bf16NNMatrixPipeline<Bf16NNTailSchedule<Problem, TileN, FixedStages>>;

} // namespace ck_tile
#pragma clang diagnostic pop
