// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_uniform.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_pipeline_common.hpp"

#include <cstdint>

// V7 uniform schedule with the SLC modifier disabled for NN A loads.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
namespace ck_tile {
template <typename Problem, V7UniformKind kKind>
struct Bf16NNScheduleV7CacheNoSlc : Bf16NNMatrixPipelineTraits<Problem, V7UniformGeometry, V7UniformAccTile>
{
    using G       = V7UniformGeometry;
    using AccTile = V7UniformAccTile;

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
        uint64_t a_pair;                // NN A: {index, offset} idxen pair
        uint32_t a_rd;                  // NN A b64 read base
        uint32_t a_rb[2];               // TN A m32x16 read bases
        uint32_t b_rb[4];               // B m32x16 read bases
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int a_stride_bytes;   // TN: the A panel's row pitch (the k advance);
                              // NN keeps the K-contiguous 2-byte advance and
                              // never reads this.
        int n_stages;
        int wid;
    };

    CK_TILE_DEVICE static void mmac32(AccTile& acc,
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
                v7u::ds_read_m32x16_x8<kReadSlot>(s.b_rb, b_bank[kBank]);
                v7u::ds_read_b64_x4<kReadSlot>(
                    s.a_rd, a_bank[kBank][0], a_bank[kBank][1], a_bank[kBank][2], a_bank[kBank][3]);
            }
            else
            {
                v7u::ds_read_m32x16_x8<kReadSlot>(s.b_rb, b_bank[kBank]);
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
            v7u::buffer_load_dwordx4_idxen_lds(
                s.a_rsrc, s.a_pair, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_offen_lds(
                s.b_rsrc, s.b_vaddr, so_b, s.m0_b_base + kLoadSlot);
        }
        else
        {
            v7u::buffer_load_dwordx4_offen_lds(
                s.a_rsrc, s.a_vaddr, so_a, s.m0_a_base + kLoadSlot);
            v7u::buffer_load_dwordx4_offen_lds(
                s.b_rsrc, s.b_vaddr, so_b, s.m0_b_base + kLoadSlot);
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
            mmac32(acc, a_bank, b_bank, kBankCur);
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot>(s, a_bank, b_bank, kt);
            v7u::wait_lds_data_arrived<false>(8);
        }
        else
        {
            issue_load_and_read<kBankNext, kReadSlot, kLoadSlot>(s, a_bank, b_bank, kt);
            v7u::wait_lds_data_arrived<false>(8);
            mmac32(acc, a_bank, b_bank, kBankCur);
        }
        v7u::wait_all_buffer_data_arrived<false>(4);
        if constexpr(kBarrier)
        {
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

// ---------------------------------------------------------------------------
// The tile body. Written once, with `if constexpr` on the operand layout; the
// instruction order, the waits and the ring arithmetic are the reference
// kernels' (see the header note for what each one is worth).
// ---------------------------------------------------------------------------
template <typename Problem, V7UniformKind kKind>
CK_TILE_DEVICE void Bf16NNScheduleV7CacheNoSlc<Problem, kKind>::run_tile(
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
            a_row_global < p.m ? (uint32_t)a_row_global : 0xffffffffu;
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
        // ---- B = [K, N], N-contiguous (both layouts) ----------------------
        const int b_stride_bytes = S.b_stride_bytes;
        // Monotonic walk: lanes 0-31 walk row 2w's full 512 B in address order,
        // lanes 32-63 walk row 2w+1's; the odd row's lane->octet map is XORed by
        // 4 so the two rows land on complementary bank halves. That is the L1
        // request-merge shape (the merged walk measured 310.8 -> 369.1 TF).
        const int b_k_in_stage = wid * 2 + (lane >> 5);
        const int b_n_global =
            n_block_start + 8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1))));
        S.b_vaddr     = (uint32_t)(b_k_in_stage * b_stride_bytes + b_n_global * 2);
        const uint32_t b_size_bytes = (uint32_t)((int64_t)p.k * b_stride_bytes);
        S.b_rsrc      = make_buffer_rsrc(p.b_ptr, (uint32_t)b_stride_bytes, b_size_bytes, false);
    }

    // Read anchors, one per-lane vaddr per read: lane l supplies read r's anchor
    // for octet o = base + 4r + (l&3), row parity rw = (l>>2)&1, window (l>>3):
    //   addr = 1024*(l>>3) + 512*rw + 16*(o ^ (4*rw))
    // (the ^4*rw is the same phase term the walk applies to the odd row, so the
    // two reads hit complementary bank halves). One register per read is what
    // makes "+4 octets" a free immediate; the per-lane anchors are why the read
    // forms take arrays.
    const uint32_t rw = (uint32_t)((lane >> 2) & 1);
    const uint32_t ph = 4u * rw;
    const uint32_t b_rd0 =
        (uint32_t)G::kLdsBytesA + (uint32_t)(1024 * (lane >> 3)) + 512u * rw;
#pragma unroll
    for(int r = 0; r < 4; ++r)
    {
        const uint32_t o = (uint32_t)(16 * wave_n) + 4u * (uint32_t)r + (uint32_t)(lane & 3);
        S.b_rb[r]        = b_rd0 + 16u * (o ^ ph);
    }
    const uint32_t a_rd0 = (uint32_t)(1024 * (lane >> 3)) + 512u * rw;
#pragma unroll
    for(int r = 0; r < 2; ++r)
    {
        const uint32_t o = (uint32_t)(8 * wave_m) + 4u * (uint32_t)r + (uint32_t)(lane & 3);
        S.a_rb[r]        = a_rd0 + 16u * (o ^ ph);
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
            buffer_load_dwordx4_idxen_lds(
                S.a_rsrc, S.a_pair, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_offen_lds(
                S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
        else
        {
            buffer_load_dwordx4_offen_lds(
                S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            buffer_load_dwordx4_offen_lds(
                S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
    }

    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 1));
    if constexpr(kKind == V7UniformKind::NN)
    {
        ds_read_b64_x4<0>(S.a_rd, a_bank[0][0], a_bank[0][1], a_bank[0][2], a_bank[0][3]);
    }
    else
    {
        ds_read_m32x16_x4<0>(S.a_rb, a_bank[0]);
    }
    ds_read_m32x16_x8<0>(S.b_rb, b_bank[0]);
    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 2));
    if constexpr(kKind == V7UniformKind::NN)
    {
        ds_read_b64_x4<G::kLdsBytesPerStage>(
            S.a_rd, a_bank[1][0], a_bank[1][1], a_bank[1][2], a_bank[1][3]);
    }
    else
    {
        ds_read_m32x16_x4<G::kLdsBytesPerStage>(S.a_rb, a_bank[1]);
    }
    ds_read_m32x16_x8<G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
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
            buffer_load_dwordx4_idxen_lds(S.a_rsrc, S.a_pair, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_offen_lds(S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + kPreSlot);
        }
        else
        {
            buffer_load_dwordx4_offen_lds(S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + kPreSlot);
            buffer_load_dwordx4_offen_lds(S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + kPreSlot);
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

// Compatibility names select policies; they are not independent pipelines.
template <typename Problem, V7UniformKind kKind>
using GemmPipelineV7CacheNoSlc = Bf16NNMatrixPipeline<Bf16NNScheduleV7CacheNoSlc<Problem, kKind>>;

} // namespace ck_tile
#pragma clang diagnostic pop

// Rectangular prefill tiles: 128x256 / 256x128, K16.
// Eight compute waves, four compact shared-LDS stages, three operand banks.
// Half-width panels use lanes0..31 of EVERY wave, preserving two VM requests
// per stage per wave. All waits/barriers occur after EXEC reconverges.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
namespace ck_tile {
template <index_t TileM, index_t TileN>
struct V7PrefillTileGeometry
{
    static_assert((TileM == 128 && TileN == 256) || (TileM == 256 && TileN == 128));
    static constexpr index_t kBlockM=TileM, kBlockN=TileN, kStageK=16;
    static constexpr index_t kWaveSize=64, kWaves=8, kThreads=512;
    static constexpr index_t kWaveGridM=4, kWaveGridN=2;
    static constexpr index_t kWaveTileM=TileM/4, kWaveTileN=TileN/2;
    static constexpr index_t kMTilesPerWave=kWaveTileM/16, kNTilesPerWave=kWaveTileN/16;
    static constexpr index_t kMmacPerStage=kMTilesPerWave*kNTilesPerWave;
    static constexpr index_t kNumStages=4, kOpRing=3, kPhaseCycle=12, kWaveGroup=4, kPrefetchDist=5;
    static constexpr index_t kLdsBytesA=TileM*16*2, kLdsBytesB=TileN*16*2;
    static constexpr index_t kLdsBytesPerStage=kLdsBytesA+kLdsBytesB;
    static constexpr index_t kLdsBytes=kNumStages*kLdsBytesPerStage;
    static_assert(kLdsBytes==49152 && kMmacPerStage==16);

};
template <typename G>
struct V7PrefillTileAccTile
{
    v7u::vec4_fp32 v[G::kMmacPerStage];
};
namespace v7pt {
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(uint32_t base, v7u::vec4_bf16 (&out)[G::kMTilesPerWave])
{
    if constexpr(G::kMTilesPerWave == 4)
        v7u::ds_read_b64_x4<Offset>(base,out[0],out[1],out[2],out[3]);
    else
    asm volatile("ds_read_b64 %0, %2 offset:%3\n\tds_read_b64 %1, %2 offset:%4\n"
        : "=&v"(out[0]), "=&v"(out[1]) : "v"(base), "n"(Offset), "n"(Offset+512u) : "memory");
}
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_b(const uint32_t (&rb)[G::kNTilesPerWave/2],
                           v7u::vec4_bf16 (&out)[G::kNTilesPerWave])
{
    if constexpr(G::kNTilesPerWave == 8)
        v7u::ds_read_m32x16_x8<Offset>(rb,out);
    else if constexpr(G::kNTilesPerWave == 4)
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
template <typename G, bool NoSlc>
CK_TILE_DEVICE void load_a(v7u::buffer_rsrc_t rsrc, uint64_t pair, uint32_t so, uint32_t m0)
{
    if(G::kBlockM == 256 || (threadIdx.x & 63) < 32)
    {
        if constexpr(NoSlc) v7u::buffer_load_dwordx4_idxen_lds(rsrc,pair,so,m0);
        else v7u::buffer_load_dwordx4_idxen_lds_t(rsrc,pair,so,m0);
    }
}
template <typename G>
CK_TILE_DEVICE void load_b(v7u::buffer_rsrc_t rsrc, uint32_t vaddr, uint32_t so, uint32_t m0)
{
    if(G::kBlockN == 256 || (threadIdx.x & 63) < 32)
        v7u::buffer_load_dwordx4_offen_lds(rsrc,vaddr,so,m0);
}
} // namespace v7pt
template <typename Problem, index_t TileM, index_t TileN, bool NoSlc>
struct GemmPipelineV7PrefillTile
{
    using G       = V7PrefillTileGeometry<TileM, TileN>;
    using AccTile = V7PrefillTileAccTile<G>;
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

    // Compact48KiB ring; one CTA/CU. Smaller accumulator64VGPR/lane.
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return G::kLdsBytes; }

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    // Per-thread scalar state: the descriptors / per-lane bases the k loop needs.
    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint32_t a_vaddr, b_vaddr;      // per-lane global byte offsets (TN, NN-B)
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
                v7pt::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
                v7pt::read_a<G, kReadSlot>(s.a_rd, a_bank[kBank]);
            }
            else
            {
                v7pt::read_b<G, kReadSlot>(s.b_rb, b_bank[kBank]);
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
            v7pt::load_a<G, NoSlc>(
                s.a_rsrc, s.a_pair, so_a, s.m0_a_base + kLoadSlot);
            v7pt::load_b<G>(
                s.b_rsrc, s.b_vaddr, so_b, s.m0_b_base + kLoadSlot);
        }
        else
        {
            v7u::buffer_load_dwordx4_offen_lds(
                s.a_rsrc, s.a_vaddr, so_a, s.m0_a_base + kLoadSlot);
            v7pt::load_b<G>(
                s.b_rsrc, s.b_vaddr, so_b, s.m0_b_base + kLoadSlot);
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
template <typename Problem, index_t TileM, index_t TileN, bool NoSlc>
CK_TILE_DEVICE void GemmPipelineV7PrefillTile<Problem, TileM, TileN, NoSlc>::run_tile(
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

    const uint32_t m0_a_base = __builtin_amdgcn_readfirstlane((uint32_t)(wid * (G::kLdsBytesA / G::kWaves)));
    const uint32_t m0_b_base =
        __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * (G::kLdsBytesB / G::kWaves)));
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
        const int a_row_global = m_block_start + wid * (G::kBlockM / G::kWaves) + (lane >> 1);
        const uint32_t a_kh =
            ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
        // Descriptor STRIDE = rotation period: the largest power-of-two multiple
        // of 64 that fits the 14-bit field. Non-power-of-two pitches keep the
        // rotation through the idxen split (index*STRIDE + row*rem + col is
        // byte-identical to row*pitch + col).
        S.a_stride_bytes    = a_stride_bytes;   // unused on the NN advance path
        uint32_t a_stride_desc = 64u;
        while(a_stride_desc * 2u <= (uint32_t)a_stride_bytes && a_stride_desc * 2u <= 0x3fffu)
        {
            a_stride_desc *= 2u;
        }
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
        // 256N:64 lanes write two512B rows; 128N:32 lanes write two256B rows.
        constexpr int lanes_per_row=G::kBlockN/8;
        const int b_k=wid*2+(lane/lanes_per_row);
        const uint32_t octet=(uint32_t)(lane%lanes_per_row) ^ (4u*(uint32_t)(b_k&1));
        const uint32_t col=(uint32_t)n_block_start+8u*octet;
        S.b_vaddr=(uint32_t)(b_k*S.b_stride_bytes)+col*2u;
        S.b_rsrc=make_buffer_rsrc(p.b_ptr,(uint32_t)S.b_stride_bytes,
                                (uint32_t)((int64_t)p.k*S.b_stride_bytes),false);
    }
    const uint32_t rk=(uint32_t)(lane>>2);
    const uint32_t ph=4u*(rk&1u);
#pragma unroll
    for(int r=0;r<G::kNTilesPerWave/2;++r)
    {
        const uint32_t octet=(uint32_t)(G::kWaveTileN/8*wave_n+4*r+(lane&3));
        S.b_rb[r]=(uint32_t)G::kLdsBytesA+rk*(G::kBlockN*2u)+16u*(octet^ph);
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
            v7pt::load_a<G, NoSlc>(
                S.a_rsrc, S.a_pair, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            v7pt::load_b<G>(
                S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
        else
        {
            buffer_load_dwordx4_offen_lds(
                S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + (uint32_t)(st * G::kLdsBytesPerStage));
            v7pt::load_b<G>(
                S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + (uint32_t)(st * G::kLdsBytesPerStage));
        }
    }

    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 1));
    if constexpr(kKind == V7UniformKind::NN)
    {
        v7pt::read_a<G, 0>(S.a_rd, a_bank[0]);
    }
    else
    {
        ds_read_m32x16_x4<0>(S.a_rb, a_bank[0]);
    }
    v7pt::read_b<G, 0>(S.b_rb, b_bank[0]);
    wait_all_buffer_data_arrived<true>(2 * (G::kNumStages - 2));
    if constexpr(kKind == V7UniformKind::NN)
    {
        v7pt::read_a<G, G::kLdsBytesPerStage>(S.a_rd, a_bank[1]);
    }
    else
    {
        ds_read_m32x16_x4<G::kLdsBytesPerStage>(S.a_rb, a_bank[1]);
    }
    v7pt::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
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
            v7pt::load_a<G, NoSlc>(S.a_rsrc, S.a_pair, so_a, S.m0_a_base + kPreSlot);
            v7pt::load_b<G>(S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + kPreSlot);
        }
        else
        {
            buffer_load_dwordx4_offen_lds(S.a_rsrc, S.a_vaddr, so_a, S.m0_a_base + kPreSlot);
            v7pt::load_b<G>(S.b_rsrc, S.b_vaddr, so_b, S.m0_b_base + kPreSlot);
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

// 768-thread (4 producer waves + 8 consumer waves) DepthU=64 256x256x64
// warp-specialized BF16 NN pipeline and matching coalesced LDS epilogue.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
#pragma clang diagnostic ignored "-Wsign-conversion"

namespace ck_tile {

struct V7WaspNnGeometry
{
    static constexpr index_t kWaveSize        = 64;
    static constexpr index_t kConsumerWaves   = 8;
    static constexpr index_t kProducerWaves   = 4;
    static constexpr index_t kWaves           = kConsumerWaves + kProducerWaves;   // 12
    static constexpr index_t kThreads         = kWaves * kWaveSize;                // 768

    static constexpr index_t kTileM           = 256;
    static constexpr index_t kTileN           = 256;
    static constexpr index_t kStageK          = 64;
    static constexpr index_t kPassK           = 32;
    static constexpr index_t kNumStages       = 2;

    static constexpr index_t kWaveTileM       = 32;    // 8 consumer waves x 32M = 256M
    static constexpr index_t kWaveTileN       = 256;   // each consumer covers 256N
    static constexpr index_t kMTilesPerWave   = kWaveTileM / 16;   // 2
    static constexpr index_t kNTilesPerWave   = kWaveTileN / 16;   // 16
    static constexpr index_t kAccPerWave      = kMTilesPerWave * kNTilesPerWave;   // 32

    // B stage: 4 sub-panels x 16 K-rows x 256 N-cols x 2 B = 32768 B; 2 stages = 65536 B.
    static constexpr uint32_t kSubPanelBytes  = 8192u;
    static constexpr uint32_t kLdsStageBytes  = 32768u;
    static constexpr index_t  kLdsBytes       = 65536;
};

struct V7WaspNnAccTile
{
    using acc_vec_t = float __attribute__((ext_vector_type(4)));
    acc_vec_t v[V7WaspNnGeometry::kAccPerWave];
};

namespace v7_wasp_nn_detail {

using vec4_bf16 = unsigned short __attribute__((ext_vector_type(4)));
using vec8_bf16 = unsigned short __attribute__((ext_vector_type(8)));
using vec4_fp32 = float __attribute__((ext_vector_type(4)));
using u32x4     = int32_t __attribute__((ext_vector_type(4)));
using buffer_rsrc_t = int32_t __attribute__((ext_vector_type(4)));

union alignas(16) stage16_t
{
    u32x4     d4;
    vec4_bf16 frag[2];
};
static_assert(sizeof(stage16_t) == 16, "16 B operand staging unit");

CK_TILE_DEVICE vec4_fp32 mmac_bf16(vec4_bf16 a, vec4_bf16 b, vec4_fp32 c)
{
    return __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
}

template <int Prio>
CK_TILE_DEVICE void set_prio()
{
    static_assert(Prio >= 0 && Prio <= 3);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_setprio %0" ::"n"(Prio));
    __builtin_amdgcn_sched_barrier(0);
}

CK_TILE_DEVICE void barrier()
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

CK_TILE_DEVICE void wait_vmcnt0()
{
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
}

CK_TILE_DEVICE void wait_lgkmcnt0()
{
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
}

CK_TILE_DEVICE buffer_rsrc_t make_buffer_rsrc(const void* ptr,
                                              uint32_t stride_bytes,
                                              uint32_t size_bytes,
                                              bool allow_swizzle)
{
    buffer_rsrc_t r;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    r[0]                = (int32_t)(addr & 0xffffffffu);
    r[1]                = (int32_t)(addr >> 32);
    r[2]                = (int32_t)size_bytes;
    r[3]                = 0x00020000;
    uint32_t w1         = (stride_bytes & 0x3fffu) << 16;
#if defined(__gfx936__) || defined(__gfx938__)
    if(allow_swizzle && stride_bytes % 64u == 0u)
    {
        const uint32_t s64 = stride_bytes / 64u;
        if((s64 & (s64 - 1u)) == 0u)
        {
            w1 |= 1u << 30;
        }
    }
#else
    (void)allow_swizzle;
#endif
    r[1] |= (int32_t)w1;
    return r;
}

// 8 B-stream panels into LDS: 4 sub-panels (8 KiB apart) x 2 half-panels (1 KiB apart).
// With p_wid in 0..3 starting at p_wid * 2048 inside sub-panel 0, the m0 deltas are
// +0x400, +0x1c00, +0x400, +0x1c00, +0x400, +0x1c00, +0x400.
CK_TILE_DEVICE void producer_buffer_load_b_x8_lds(buffer_rsrc_t rsrc,
                                                  uint32_t m0_init,
                                                  uint32_t soffset,
                                                  const uint32_t (&v)[8])
{
    asm volatile(
        "s_mov_b32 m0, %1\n\t"
        "buffer_load_dwordx4 %0, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %2, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x1c00\n\t"
        "buffer_load_dwordx4 %3, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %4, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x1c00\n\t"
        "buffer_load_dwordx4 %5, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %6, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x1c00\n\t"
        "buffer_load_dwordx4 %7, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %8, %9, %10 offen lds\n"
        :
        : "v"(v[0]), "s"(m0_init), "v"(v[1]), "v"(v[2]), "v"(v[3]),
          "v"(v[4]), "v"(v[5]), "v"(v[6]), "v"(v[7]), "s"(rsrc), "s"(soffset)
        : "memory");
}

// Consumer Direct-to-VGPR A prefetch for 2 M-tiles x 2 K32-halves (4 x 16 B).
template <bool ASlc>
CK_TILE_DEVICE void consumer_load_a_x4_idxen(buffer_rsrc_t rsrc,
                                             uint64_t p0,
                                             uint64_t p1,
                                             uint32_t soffset,
                                             u32x4& o00,
                                             u32x4& o10,
                                             u32x4& o01,
                                             u32x4& o11)
{
    if constexpr(ASlc)
    {
        asm volatile(
            "buffer_load_dwordx4 %0, %4, %6, %7 idxen offen offset:0 slc\n\t"
            "buffer_load_dwordx4 %1, %4, %6, %7 idxen offen offset:64 slc\n\t"
            "buffer_load_dwordx4 %2, %5, %6, %7 idxen offen offset:0 slc\n\t"
            "buffer_load_dwordx4 %3, %5, %6, %7 idxen offen offset:64 slc\n"
            : "=&v"(o00), "=&v"(o10), "=&v"(o01), "=&v"(o11)
            : "v"(p0), "v"(p1), "s"(rsrc), "s"(soffset)
            : "memory");
    }
    else
    {
        asm volatile(
            "buffer_load_dwordx4 %0, %4, %6, %7 idxen offen offset:0\n\t"
            "buffer_load_dwordx4 %1, %4, %6, %7 idxen offen offset:64\n\t"
            "buffer_load_dwordx4 %2, %5, %6, %7 idxen offen offset:0\n\t"
            "buffer_load_dwordx4 %3, %5, %6, %7 idxen offen offset:64\n"
            : "=&v"(o00), "=&v"(o10), "=&v"(o01), "=&v"(o11)
            : "v"(p0), "v"(p1), "s"(rsrc), "s"(soffset)
            : "memory");
    }
}

// 8 x ds_read_m32x16_b16 across 256 N columns for one B sub-panel at compile-time SLOT + SUB*8192.
// Each ds_read outputs 16 B (8 bf16) covering 2 adjacent N-tiles directly into stage16_t.
template <uint32_t kBase>
CK_TILE_DEVICE void ds_read_m32x16_b_subpanel(uint32_t rb_even,
                                              uint32_t rb_odd,
                                              stage16_t (&out)[8])
{
    static_assert(kBase + 384u <= 65535u, "ds_read_m32x16_b16 immediate overflow");
    asm volatile(
        "ds_read_m32x16_b16 %0, %8 offset:%c10\n\t"
        "ds_read_m32x16_b16 %1, %9 offset:%c11\n\t"
        "ds_read_m32x16_b16 %2, %8 offset:%c12\n\t"
        "ds_read_m32x16_b16 %3, %9 offset:%c13\n\t"
        "ds_read_m32x16_b16 %4, %8 offset:%c14\n\t"
        "ds_read_m32x16_b16 %5, %9 offset:%c15\n\t"
        "ds_read_m32x16_b16 %6, %8 offset:%c16\n\t"
        "ds_read_m32x16_b16 %7, %9 offset:%c17\n"
        : "=&v"(out[0].d4), "=&v"(out[1].d4), "=&v"(out[2].d4), "=&v"(out[3].d4),
          "=&v"(out[4].d4), "=&v"(out[5].d4), "=&v"(out[6].d4), "=&v"(out[7].d4)
        : "v"(rb_even), "v"(rb_odd),
          "n"(kBase + 0u),   "n"(kBase + 0u),
          "n"(kBase + 128u), "n"(kBase + 128u),
          "n"(kBase + 256u), "n"(kBase + 256u),
          "n"(kBase + 384u), "n"(kBase + 384u)
        : "memory");
}

}   // namespace v7_wasp_nn_detail

// Coalesced 16 B LDS-staged store epilogue for 8 consumer waves (wid = 0..7), each 32M x 256N.
// Uses all 64 KiB LDS (8 x 8192 B slabs), barrier-free inside store_tile because pipeline exits
// through a 12-wave lgkmcnt(0)+s_barrier drain before entering here.
template <typename Element_O_, typename AccTile_, typename Geometry = V7WaspNnGeometry>
struct GroupedGemmV7WaspNnStoreEpilogue
{
    using Element_O = remove_cvref_t<Element_O_>;
    using AccTile   = remove_cvref_t<AccTile_>;
    using G         = Geometry;

    using ODataType  = Element_O;
    using DsDataType = ck_tile::tuple<>;
    using DsLayout   = ck_tile::tuple<>;
    static constexpr index_t NumDTensor                    = 0;
    static constexpr memory_operation_enum MemoryOperation = memory_operation_enum::set;

    static constexpr int kE      = (int)sizeof(Element_O);      // 2
    static constexpr int kRowB   = (int)G::kWaveTileN * kE;     // 512 B
    static constexpr int kUnits  = kRowB / 16;                  // 32 (16 B vectors per row)
    static constexpr int kSliceB = 16 * kRowB;                  // 8192 B per 16-row slice

    static_assert(kE == 2, "V7 Wasp NN epilogue currently supports 2-byte outputs");
    static_assert(kSliceB * (int)G::kConsumerWaves <= (int)G::kLdsBytes,
                  "per-consumer LDS staging slabs must fit 64 KiB LDS");

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE static bf16_t float_to_bf16_rne(float f)
    {
        union
        {
            float    fp32;
            uint32_t u32;
        } u = {f};
        u.u32 += 0x7fffu + ((u.u32 >> 16) & 1u);
        bf16_t r;
        *reinterpret_cast<uint16_t*>(&r) = (uint16_t)(u.u32 >> 16);
        return r;
    }

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void* smem)
    {
        using namespace v7_wasp_nn_detail;
        (void)smem;

        const int tid = (int)threadIdx.x;
        const int wid = tid >> 6;
        if(wid >= (int)G::kConsumerWaves)
        {
            return;
        }

        Element_O* d_out       = reinterpret_cast<Element_O*>(p.d_ptr);
        const index_t d_stride = p.d_stride;
        const int lane         = tid & 63;
        const int wave_m_start = wid * (int)G::kWaveTileM;

        wait_vmcnt0();

        const uint32_t epi_base = (uint32_t)(wid * kSliceB);
        const uint32_t row_q    = (uint32_t)(lane & 15);
        const uint32_t row_xor  = (uint32_t)(lane & 7);
        const uint32_t col_q    = (uint32_t)(lane >> 4);

#pragma unroll
        for(index_t mF = 0; mF < G::kMTilesPerWave; ++mF)
        {
#pragma unroll
            for(index_t nF = 0; nF < G::kNTilesPerWave; ++nF)
            {
                const index_t idx = mF * G::kNTilesPerWave + nF;
#pragma unroll
                for(int c = 0; c < 4; ++c)
                {
                    const uint32_t byte = (col_q + (uint32_t)(nF * 16 + 4 * c)) * (uint32_t)kE;
                    const uint32_t addr = epi_base + row_q * (uint32_t)kRowB +
                                          (((byte >> 4) ^ row_xor) << 4) + (byte & 15u);
                    const Element_O val = float_to_bf16_rne(acc.v[idx][c]);
                    const uint16_t bits = *reinterpret_cast<const uint16_t*>(&val);
                    asm volatile("ds_write_b16 %0, %1" ::"v"(addr), "v"((uint32_t)bits) : "memory");
                }
            }
            wait_lgkmcnt0();

            constexpr int kJ = kSliceB / 64 / 16;   // 8 reads per lane (4 rows x 512 B per pass)
            u32x4 vj[kJ];
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t    = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in = t / (uint32_t)kUnits;
                const uint32_t u    = t % (uint32_t)kUnits;
                const uint32_t addr =
                    epi_base + r_in * (uint32_t)kRowB + ((u ^ (r_in & 7u)) << 4);
                asm volatile("ds_read_b128 %0, %1" : "=v"(vj[j]) : "v"(addr) : "memory");
            }
            wait_lgkmcnt0();
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t    = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in = t / (uint32_t)kUnits;
                const uint32_t u    = t % (uint32_t)kUnits;
                const index_t row   = p.m_start + wave_m_start + mF * 16 + (index_t)r_in;
                if(row < p.m)
                {
                    const index_t col0 = p.n_start + (index_t)u * (16 / kE);
                    *reinterpret_cast<u32x4*>(&d_out[row * d_stride + col0]) = vj[j];
                }
            }
        }
    }
};

template <typename Problem, bool kASlc = false, int kSetPrio = 1>
struct GemmPipelineV7WaspNn
{
    using G       = V7WaspNnGeometry;
    using AccTile = V7WaspNnAccTile;

    static constexpr bool IsV7UniformPipeline = true;
    static constexpr index_t BlockSize        = G::kThreads;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    static constexpr index_t KPerBlock           = G::kStageK;
    static constexpr bool UsePersistentKernel    = false;
    static constexpr bool DoubleSmemBuffer       = false;
    static constexpr bool Preshuffle             = false;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return G::kLdsBytes; }

    template <int Odd4>
    CK_TILE_DEVICE static void mmac32_half_sub(
        const v7_wasp_nn_detail::stage16_t (&a_half)[G::kMTilesPerWave],
        const v7_wasp_nn_detail::stage16_t (&b_sub)[8],
        AccTile& acc)
    {
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            static_for<0, 8, 1>{}([&](auto r) {
                static_for<0, 2, 1>{}([&](auto ns) {
                    constexpr index_t acc_idx = m.value * 16 + r.value * 2 + ns.value;
                    acc.v[acc_idx] = v7_wasp_nn_detail::mmac_bf16(
                        a_half[m.value].frag[Odd4], b_sub[r.value].frag[ns.value], acc.v[acc_idx]);
                });
            });
        });
    }

    CK_TILE_DEVICE static void mmac64(
        const v7_wasp_nn_detail::stage16_t (&a_half)[G::kMTilesPerWave],
        const v7_wasp_nn_detail::stage16_t (&b_pair)[2][8],
        AccTile& acc)
    {
        using namespace v7_wasp_nn_detail;
        acc.v[0] = mmac_bf16(a_half[0].frag[0], b_pair[0][0].frag[0], acc.v[0]);
        if constexpr(kSetPrio > 0)
        {
            set_prio<kSetPrio>();
        }
        acc.v[1] = mmac_bf16(a_half[0].frag[0], b_pair[0][0].frag[1], acc.v[1]);
        static_for<1, 8, 1>{}([&](auto r) {
            static_for<0, 2, 1>{}([&](auto ns) {
                constexpr index_t acc_idx = r.value * 2 + ns.value;
                acc.v[acc_idx] =
                    mmac_bf16(a_half[0].frag[0], b_pair[0][r.value].frag[ns.value], acc.v[acc_idx]);
            });
        });
        static_for<0, 8, 1>{}([&](auto r) {
            static_for<0, 2, 1>{}([&](auto ns) {
                constexpr index_t acc_idx = 16 + r.value * 2 + ns.value;
                acc.v[acc_idx] =
                    mmac_bf16(a_half[1].frag[0], b_pair[0][r.value].frag[ns.value], acc.v[acc_idx]);
            });
        });
        mmac32_half_sub<1>(a_half, b_pair[1], acc);
        if constexpr(kSetPrio > 0)
        {
            set_prio<0>();
        }
    }

    template <int kSlot, int kHalf, bool kIssueNextA, int kNextSlot>
    CK_TILE_DEVICE static void consumer_run_c_stage(
        v7_wasp_nn_detail::buffer_rsrc_t a_rsrc,
        uint64_t a_p0,
        uint64_t a_p1,
        uint32_t rb_even,
        uint32_t rb_odd,
        v7_wasp_nn_detail::stage16_t (&a_buf)[2][2][G::kMTilesPerWave],
        v7_wasp_nn_detail::stage16_t (&b_frag)[2][8],
        AccTile& acc,
        int kt,
        int n_stages)
    {
        using namespace v7_wasp_nn_detail;
        constexpr uint32_t kStageBase = (uint32_t)kSlot * G::kLdsStageBytes;

        ds_read_m32x16_b_subpanel<kStageBase + 0u>(rb_even, rb_odd, b_frag[0]);
        ds_read_m32x16_b_subpanel<kStageBase + G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();
        mmac64(a_buf[kHalf][0], b_frag, acc);

        barrier();

        ds_read_m32x16_b_subpanel<kStageBase + 2u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[0]);
        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                const uint32_t so_next =
                    __builtin_amdgcn_readfirstlane((uint32_t)((kt + 1) * (int)G::kStageK * 2));
                consumer_load_a_x4_idxen<kASlc>(a_rsrc,
                                                a_p0,
                                                a_p1,
                                                so_next,
                                                a_buf[kNextSlot][0][0].d4,
                                                a_buf[kNextSlot][1][0].d4,
                                                a_buf[kNextSlot][0][1].d4,
                                                a_buf[kNextSlot][1][1].d4);
            }
        }
        ds_read_m32x16_b_subpanel<kStageBase + 3u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();
        mmac64(a_buf[kHalf][1], b_frag, acc);

        barrier();

        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                wait_vmcnt0();
            }
        }
    }

    template <int kSlot, int kHalf, bool kIssueNextA, int kNextSlot>
    CK_TILE_DEVICE static void consumer_run_cp_stage(
        v7_wasp_nn_detail::buffer_rsrc_t a_rsrc,
        uint64_t a_p0,
        uint64_t a_p1,
        uint32_t rb_even,
        uint32_t rb_odd,
        v7_wasp_nn_detail::stage16_t (&a_buf)[2][2][G::kMTilesPerWave],
        v7_wasp_nn_detail::stage16_t (&b_frag)[2][8],
        AccTile& acc,
        int kt,
        int n_stages)
    {
        using namespace v7_wasp_nn_detail;
        constexpr uint32_t kStageBase = (uint32_t)kSlot * G::kLdsStageBytes;

        ds_read_m32x16_b_subpanel<kStageBase + 0u>(rb_even, rb_odd, b_frag[0]);
        ds_read_m32x16_b_subpanel<kStageBase + G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();

        barrier();

        mmac64(a_buf[kHalf][0], b_frag, acc);

        ds_read_m32x16_b_subpanel<kStageBase + 2u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[0]);
        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                const uint32_t so_next =
                    __builtin_amdgcn_readfirstlane((uint32_t)((kt + 1) * (int)G::kStageK * 2));
                consumer_load_a_x4_idxen<kASlc>(a_rsrc,
                                                a_p0,
                                                a_p1,
                                                so_next,
                                                a_buf[kNextSlot][0][0].d4,
                                                a_buf[kNextSlot][1][0].d4,
                                                a_buf[kNextSlot][0][1].d4,
                                                a_buf[kNextSlot][1][1].d4);
            }
        }
        ds_read_m32x16_b_subpanel<kStageBase + 3u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();

        barrier();

        mmac64(a_buf[kHalf][1], b_frag, acc);

        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                wait_vmcnt0();
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        using namespace v7_wasp_nn_detail;
        (void)smem;

        const index_t tid = threadIdx.x;
        const int wid     = (int)(tid >> 6);
        const int lane    = (int)(tid & (G::kWaveSize - 1));
        const int n_stages = __builtin_amdgcn_readfirstlane((int)(p.k / G::kStageK));

        if(n_stages <= 0)
        {
            if(wid < (int)G::kConsumerWaves)
            {
#pragma unroll
                for(index_t i = 0; i < G::kAccPerWave; ++i)
                {
                    acc.v[i] = vec4_fp32{0.f, 0.f, 0.f, 0.f};
                }
            }
            barrier();
            return;
        }

        if(wid >= (int)G::kConsumerWaves)
        {
            // ---- Producer waves wid = 8..11 (p_wid = 0..3) ----------------
            const int p_wid           = wid - (int)G::kConsumerWaves;
            const uint32_t b_stride_b = (uint32_t)p.b_stride * 2u;
            const uint64_t b_total_64 = (uint64_t)p.k * (uint64_t)b_stride_b;
            const uint32_t b_size_b   = (uint32_t)(b_total_64 < 0xfffffff0ull ? b_total_64 : 0xfffffff0ull);
            const buffer_rsrc_t b_rsrc = make_buffer_rsrc(p.b_ptr, b_stride_b, b_size_b, false);

            const int b_n_global =
                p.n_start +
                8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1))));

            uint32_t b_v[8];
#pragma unroll
            for(int sub = 0; sub < 4; ++sub)
            {
                const int kh   = sub >> 1;
                const int odd4 = sub & 1;
#pragma unroll
                for(int hp = 0; hp < 2; ++hp)
                {
                    const int b_k_in_stage =
                        kh * 32 + p_wid * 8 + odd4 * 4 + hp * 2 + (lane >> 5);
                    b_v[sub * 2 + hp] =
                        (uint32_t)b_k_in_stage * b_stride_b + (uint32_t)(b_n_global * 2);
                }
            }
#pragma unroll
            for(int i = 0; i < 8; ++i)
            {
                asm volatile("" : "+v"(b_v[i]));
            }

            const uint32_t m0_slot0 =
                __builtin_amdgcn_readfirstlane((uint32_t)(p_wid * 2048));
            const uint32_t m0_slot1 =
                __builtin_amdgcn_readfirstlane(G::kLdsStageBytes + (uint32_t)(p_wid * 2048));

            // Prologue: issue stage 0 -> slot 0, rendezvous, drain, publish.
            producer_buffer_load_b_x8_lds(b_rsrc, m0_slot0, 0u, b_v);
            barrier();
            wait_vmcnt0();
            barrier();

            int kt = 0;
#pragma unroll 1
            for(; kt + 1 < n_stages; kt += 2)
            {
                {
                    const uint32_t so =
                        __builtin_amdgcn_readfirstlane((uint32_t)(kt + 1) * 64u * b_stride_b);
                    producer_buffer_load_b_x8_lds(b_rsrc, m0_slot1, so, b_v);
                    barrier();
                    wait_vmcnt0();
                    barrier();
                }
                if(kt + 2 < n_stages)
                {
                    const uint32_t so =
                        __builtin_amdgcn_readfirstlane((uint32_t)(kt + 2) * 64u * b_stride_b);
                    producer_buffer_load_b_x8_lds(b_rsrc, m0_slot0, so, b_v);
                    barrier();
                    wait_vmcnt0();
                    barrier();
                }
                else
                {
                    barrier();
                    barrier();
                }
            }
            if(kt < n_stages)
            {
                barrier();
                barrier();
            }
        }
        else
        {
            // ---- Consumer waves wid = 0..7 --------------------------------
#pragma unroll
            for(index_t i = 0; i < G::kAccPerWave; ++i)
            {
                acc.v[i] = vec4_fp32{0.f, 0.f, 0.f, 0.f};
            }

            const uint32_t a_stride_b = (uint32_t)p.a_stride * 2u;
            uint32_t a_stride_desc    = 64u;
            while(a_stride_desc * 2u <= a_stride_b && a_stride_desc * 2u <= 0x2000u)
            {
                a_stride_desc *= 2u;
            }
            const uint32_t a_off_rem   = a_stride_b - a_stride_desc;
            const uint64_t a_total_64  = (uint64_t)p.m * (uint64_t)a_stride_b;
            const uint32_t a_size_b    = (uint32_t)(a_total_64 < 0xfffffff0ull ? a_total_64 : 0xfffffff0ull);
            const buffer_rsrc_t a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_b, true);

            const uint32_t row  = (uint32_t)(lane & 15);
            const uint32_t colg = (uint32_t)(lane >> 4);
            const int m0_row    = p.m_start + wid * (int)G::kWaveTileM + (int)row;
            const int m1_row    = m0_row + 16;

            const uint32_t idx0 = (m0_row < p.m) ? (uint32_t)m0_row : 0xffffffffu;
            const uint32_t idx1 = (m1_row < p.m) ? (uint32_t)m1_row : 0xffffffffu;
            const uint32_t off0 =
                (m0_row < p.m) ? ((uint32_t)m0_row * a_off_rem + colg * 16u) : 0u;
            const uint32_t off1 =
                (m1_row < p.m) ? ((uint32_t)m1_row * a_off_rem + colg * 16u) : 0u;

            uint64_t a_p0 = (uint64_t)idx0 | ((uint64_t)off0 << 32);
            uint64_t a_p1 = (uint64_t)idx1 | ((uint64_t)off1 << 32);
            asm volatile("" : "+v"(a_p0), "+v"(a_p1));

            const uint32_t rw    = (uint32_t)((lane >> 2) & 1);
            const uint32_t b_rd0 = (uint32_t)(1024 * (lane >> 3)) + 512u * rw;
            uint32_t rb_even     = b_rd0 + 16u * (4u * rw + (uint32_t)(lane & 3));
            uint32_t rb_odd      = b_rd0 + 16u * (4u * (1u - rw) + (uint32_t)(lane & 3));
            asm volatile("" : "+v"(rb_even), "+v"(rb_odd));

            stage16_t a_buf[2][2][G::kMTilesPerWave];
            stage16_t b_frag[2][8];

            // Prime A(0) into a_buf[0] while producer primes B(0) -> slot 0.
            consumer_load_a_x4_idxen<kASlc>(a_rsrc,
                                            a_p0,
                                            a_p1,
                                            0u,
                                            a_buf[0][0][0].d4,
                                            a_buf[0][1][0].d4,
                                            a_buf[0][0][1].d4,
                                            a_buf[0][1][1].d4);
            barrier();
            wait_vmcnt0();
            barrier();

            int kt = 0;
            if(wid < 4)
            {
#pragma unroll 1
                for(; kt + 1 < n_stages; kt += 2)
                {
                    consumer_run_c_stage<0, 0, true, 1>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                    consumer_run_c_stage<1, 1, true, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt + 1, n_stages);
                }
                if(kt < n_stages)
                {
                    consumer_run_c_stage<0, 0, false, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                }
            }
            else
            {
#pragma unroll 1
                for(; kt + 1 < n_stages; kt += 2)
                {
                    consumer_run_cp_stage<0, 0, true, 1>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                    consumer_run_cp_stage<1, 1, true, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt + 1, n_stages);
                }
                if(kt < n_stages)
                {
                    consumer_run_cp_stage<0, 0, false, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                }
            }
        }

        // Drain all 12 waves before consumer epilogue borrows the 64 KiB LDS.
        wait_lgkmcnt0();
        barrier();
    }
};

}   // namespace ck_tile

#pragma clang diagnostic pop
