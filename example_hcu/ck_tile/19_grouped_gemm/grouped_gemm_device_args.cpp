// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_bw_family_selected.hpp"
#include "ck_tile/host/device_prop.hpp"
// Header-only: the tile bound the v7 instances are launched with. Nothing from
// it is instantiated unless the v7 route runs (see grouped_gemm_v7_uniform_launch).
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_uniform_launch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_swizzle_policy.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_PREFILL_WASP)
int launch_grouped_gemm_prefill_wasp(void*, int groups, int m, int n, int k, hipStream_t);
int launch_grouped_gemm_prefill_uniform256(void*, int groups, int m, int n, int k, hipStream_t);
#endif

extern "C" int ck_tile_hcu_grouped_gemm_bw_family_fp16_device_args(
    void*, int, std::uint32_t, hipStream_t);
extern "C" int ck_tile_hcu_grouped_gemm_bw_family_fp16_nn_device_args(
    void*, int, std::uint32_t, hipStream_t);
extern "C" int ck_tile_hcu_grouped_gemm_bw_family_bf16_device_args(
    void*, int, std::uint32_t, hipStream_t);
extern "C" int ck_tile_hcu_grouped_gemm_bw_family_bf16_nn_device_args(
    void*, int, std::uint32_t, hipStream_t);

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_BW_TN)
extern "C" int ck_tile_hcu_grouped_gemm_bw_family_bf16_tn_blas_transposed_device_args(
    void*, int, std::uint32_t, hipStream_t);
extern "C" int
ck_tile_hcu_grouped_gemm_bw_family_bf16_tn_blas_transposed_logical_k_tail_device_args(
    void*, int, std::uint32_t, hipStream_t);
#endif

extern "C" int ck_tile_hcu_grouped_gemm_registry_fp16_device_args(
    std::uint32_t, std::uint32_t, void*, int, std::uint32_t, hipStream_t);
extern "C" int ck_tile_hcu_grouped_gemm_registry_bf16_device_args(
    std::uint32_t, std::uint32_t, void*, int, std::uint32_t, hipStream_t);
extern "C" int ck_tile_hcu_grouped_gemm_bf16_tn_fp32_transposed_accumulate_device_args(
    void*, int, std::uint32_t, hipStream_t);
extern "C" int ck_tile_hcu_grouped_gemm_fp16_tn_fp32_transposed_accumulate_device_args(
    void*, int, std::uint32_t, hipStream_t);
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_SMALL_M_BF16_NT)
extern "C" int ck_tile_hcu_grouped_gemm_small_m_bf16_nt_device_args(
    void*, int, std::int64_t, std::int64_t, std::int64_t, hipStream_t);
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_GFX936_PROMOTED)
extern "C" int
ck_tile_hcu_grouped_gemm_bw_family_bf16_nn_rr_fixed_srd_lds8_boundary_lds0_vmem0_device_args(
    void*, int, std::uint32_t, hipStream_t);
extern "C" int
ck_tile_hcu_grouped_gemm_bw_family_bf16_nn_rr_fast_vmem3_early_final_barrier_ck_device_args(
    void*, int, std::uint32_t, hipStream_t);
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
// The v7 instances take one extra argument the other families do not need: an
// upper bound on the (group, m tile, n tile) tile count, rounded up to a whole
// number of CTAs. Their config is non-persistent (one tile per CTA, by
// construction -- see gemm_pipeline_v7_uniform.hpp), so the launcher has to size the
// grid, and per-group M is device-resident. The bound is computed from the
// problem's host-visible lengths/capacities below. NN also takes the common
// per-group tile count (0 when the problem does not state one).
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_m01_8_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_drain_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, bool);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_drain_k_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, bool, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, bool);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_k_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, bool, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_square128_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_square128_k_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, int, bool, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_fulltile_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_k_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_fulltile_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_tpg_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32n64_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x256_k16_w8_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, bool);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_a_noslc_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_a_noslc_m01_8_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_cache_m01_5_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_cache_noslc_m01_5_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_fulltile_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_k_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_steady_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_steady_k_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_tpg_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_fulltile_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_k_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_noslc_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, std::int32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_swizzle_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, std::uint32_t, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_wasp_k64_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, std::uint32_t, int);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_packed_tail_device_args(
    void*, int, std::uint32_t, hipStream_t, ck_tile::index_t, ck_tile::index_t, ck_tile::index_t, std::uint64_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_wave_aligned_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, std::uint32_t);
extern "C" int ck_tile_hcu_grouped_gemm_v8_bf16_tn_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t);
#endif
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_mainline_device_args(
    void*, int, hipStream_t, std::uint64_t, int, int, int, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_cooperative_device_args(
    void*, int, hipStream_t, std::uint64_t, int, int, int, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_k32_d4_slcb_device_args(
    void*, int, hipStream_t, std::uint64_t, int, int, int, int);
#endif

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_single_row_device_args(
    void*, int, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x256_k16_w8_opt_device_args(
    void*, int, std::uint32_t, hipStream_t, std::uint64_t, ck_tile::index_t, bool, int, bool, bool);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_resident_a_device_args(
    void*, int, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_packed_device_args(
    void*, int, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_steady_packed_device_args(
    void*, int, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_transposed_device_args(
    void*, int, hipStream_t, std::uint64_t, ck_tile::index_t);
extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_splitk4_device_args(
    void*, int, hipStream_t, std::uint64_t, int, int, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_split_last_wave_device_args(
    void*, int, hipStream_t, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_m32_w8_device_args(
    void*, int, hipStream_t);

namespace {

constexpr std::uint32_t ArchGfx936 =
    CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
constexpr std::uint32_t ArchGfx938 =
    CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1;
constexpr std::uint32_t ArchGfx946 =
    CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX946_V1;
constexpr std::uint32_t DTypeFp16 = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1;
constexpr std::uint32_t DTypeBf16 = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1;
constexpr std::uint32_t LayoutNt  = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1;
constexpr std::uint32_t LayoutNn  = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1;
constexpr std::uint32_t LayoutTn  = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1;

constexpr int Gfx936DecodeWaveCUs = 80;
using InstanceId = ck_tile::GroupedGemmInstanceId;
constexpr auto Bf16SplitK4Id = static_cast<ck_tile::GroupedGemmInstanceId>(6110);
constexpr auto Bf16CoopK32D4SlcBId = static_cast<ck_tile::GroupedGemmInstanceId>(6113);
constexpr auto Bf16M128N256K16W8Id = static_cast<ck_tile::GroupedGemmInstanceId>(6114);
constexpr auto Bf16DecodeSplitLastWaveId = static_cast<ck_tile::GroupedGemmInstanceId>(6116);
constexpr auto Bf16DecodeM32NoSlcAId = static_cast<ck_tile::GroupedGemmInstanceId>(6117);
const ck_tile::GroupedGemmCandidateIdentity* find_bf16_candidate(InstanceId id)
{
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
    if(id == Bf16SplitK4Id)
    {
        static constexpr ck_tile::GroupedGemmCandidateIdentity candidate{
            Bf16SplitK4Id, "decode.nn.a_reg.b_private_lds.16x64x16.s4.lsu4",
            ck_tile::GroupedGemmCandidateFamily::decode};
        return &candidate;
    }
    if(id == Bf16CoopK32D4SlcBId)
    {
        static constexpr ck_tile::GroupedGemmCandidateIdentity candidate{
            Bf16CoopK32D4SlcBId, "decode.nn.coop.k32.d4.slcb",
            ck_tile::GroupedGemmCandidateFamily::decode};
        return &candidate;
    }
    if(id == Bf16DecodeSplitLastWaveId)
    {
        static constexpr ck_tile::GroupedGemmCandidateIdentity candidate{
            Bf16DecodeSplitLastWaveId, "decode.nn.v7.split_last_wave",
            ck_tile::GroupedGemmCandidateFamily::decode};
        return &candidate;
    }
    if(id == Bf16DecodeM32NoSlcAId)
    {
        static constexpr ck_tile::GroupedGemmCandidateIdentity candidate{
            Bf16DecodeM32NoSlcAId, "decode.nn.coop.m32.k32.d4.w8.noslca",
            ck_tile::GroupedGemmCandidateFamily::decode};
        return &candidate;
    }
#endif
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
    if(id == Bf16M128N256K16W8Id)
    {
        static constexpr ck_tile::GroupedGemmCandidateIdentity candidate{
            Bf16M128N256K16W8Id, "v7.nn_b.small_m.128x256x16.w8",
            ck_tile::GroupedGemmCandidateFamily::v7};
        return &candidate;
    }
#endif
    return ck_tile::find_grouped_gemm_candidate(id);
}

static_assert(static_cast<std::uint32_t>(InstanceId::none) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NONE_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::bw_family_selected) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_SELECTED_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::bw_family_bf16_nn_fixed_srd_lds8) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BF16_NN_FIXED_SRD_LDS8_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::bw_family_bf16_nn_fast_vmem3) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BF16_NN_FAST_VMEM3_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::bw_family_blas_transposed) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BLAS_TRANSPOSED_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::bw_family_logical_k_tail) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_LOGICAL_K_TAIL_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::gfx936_v3_256_m_only_padding) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_256_M_ONLY_PADDING_V1);
static_assert(
    static_cast<std::uint32_t>(InstanceId::gfx936_v3_dsreadm_backward_m_only_padding) ==
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_DSREADM_BACKWARD_M_ONLY_PADDING_V1);
static_assert(
    static_cast<std::uint32_t>(InstanceId::gfx936_v3_default_backward_m_only_padding) ==
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_DEFAULT_BACKWARD_M_ONLY_PADDING_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::gfx938_mls_large_256) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX938_MLS_LARGE_256_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::gfx938_mls_small_128) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX938_MLS_SMALL_128_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v4_128_m_only_padding) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_128_M_ONLY_PADDING_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v4_128_full_padding) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_128_FULL_PADDING_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v4_64_nonpadding) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_NONPADDING_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v4_64_full_padding) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_FULL_PADDING_V1);
static_assert(
    static_cast<std::uint32_t>(
        InstanceId::v6_m32_nonpadding_mle8_family_b_gfx936) ==
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V6_M32_NONPADDING_MLE8_FAMILY_B_GFX936_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v3_128_m4_full_padding) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V3_128_M4_FULL_PADDING_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v3_128_m4_full_padding_gfx936) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V3_128_M4_FULL_PADDING_GFX936_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v4_64_m01_4_gfx936) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_M01_4_GFX936_V1);
static_assert(static_cast<std::int32_t>(ck_tile::GroupedGemmCandidateFamily::bw_family) ==
              CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_BW_V1);
static_assert(static_cast<std::int32_t>(ck_tile::GroupedGemmCandidateFamily::gfx936_v3) ==
              CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX936_V3_V1);
static_assert(static_cast<std::int32_t>(ck_tile::GroupedGemmCandidateFamily::gfx938_mls) ==
              CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX938_MLS_V1);
static_assert(static_cast<std::int32_t>(ck_tile::GroupedGemmCandidateFamily::v4) ==
              CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v8_bf16_tn) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V8_BF16_TN_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn_m01_8) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_M01_8_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn_swizzle) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SWIZZLE_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn_swizzle_noslc) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SWIZZLE_NOSLC_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn_wasp_k64) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_WASP_K64_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn_wasp_k64_slc) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_WASP_K64_SLC_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn_packed_tail) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_PACKED_TAIL_V1);
static_assert(static_cast<std::uint32_t>(InstanceId::v7_bf16_nn_wave_aligned) ==
              CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_WAVE_ALIGNED_V1);
static_assert(static_cast<std::int32_t>(ck_tile::GroupedGemmCandidateFamily::v7) ==
              CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1);

constexpr std::uint32_t KnownProblemFlags =
    CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1 |
    CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1 |
    CK_TILE_HCU_GROUPED_GEMM_PROBLEM_FP32_TRANSPOSED_ACCUMULATE_V1 |
    CK_TILE_HCU_GROUPED_GEMM_PROBLEM_SMALL_M_INPUTS_COMPATIBLE_V1 |
    CK_TILE_HCU_GROUPED_GEMM_PROBLEM_PREFILL_WASP_INPUTS_COMPATIBLE_V1;
constexpr std::uint32_t KnownPolicyFlags =
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_BW_FAMILY_V1 |
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_V3_V1 |
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_DSREADM_V1 |
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX938_MLS_V1 |
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_BF16_NN_PROMOTED_V1 |
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_BF16_TN_LOGICAL_K_TAIL_V1 |
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_SMALL_M_V1;

bool all_zero(const std::uint64_t* values, std::size_t count)
{
    for(std::size_t i = 0; i < count; ++i)
    {
        if(values[i] != 0)
            return false;
    }
    return true;
}

template <typename T>
int validate_versioned_header(const T* value)
{
    if(value == nullptr)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    if(value->struct_size < sizeof(T))
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1;
    if(value->abi_version != CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1;
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
}

template <std::size_t N>
void copy_name(char (&destination)[N], const std::string& source)
{
    const auto count = std::min(source.size(), N - 1);
    std::memcpy(destination, source.data(), count);
    destination[count] = '\0';
}

template <std::size_t N>
void copy_name(char (&destination)[N], std::string_view source)
{
    const auto count = std::min(source.size(), N - 1);
    std::memcpy(destination, source.data(), count);
    destination[count] = '\0';
}

int detect_arch(ck_tile::GroupedGemmArch& arch)
{
    const auto target = ck_tile::get_hcu_target_enum();
    if(target == ck_tile::hcu_target_enum::gfx936)
    {
        arch = ck_tile::GroupedGemmArch::gfx936;
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    if(target == ck_tile::hcu_target_enum::gfx938)
    {
        arch = ck_tile::GroupedGemmArch::gfx938;
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    if(target == ck_tile::hcu_target_enum::gfx946)
    {
        arch = ck_tile::GroupedGemmArch::gfx946;
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1;
}

int convert_dimension(const ck_tile_hcu_grouped_gemm_dimension_v1& source,
                      ck_tile::GroupedGemmDimensionSummary& destination)
{
    if(source.reserved != 0)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    if(source.kind == CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1)
    {
        destination = ck_tile::GroupedGemmDimensionSummary::Common(source.extent);
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    if(source.kind ==
       CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1)
    {
        destination =
            ck_tile::GroupedGemmDimensionSummary::DeviceLengthsWithCapacity(source.extent);
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
}

int convert_problem(const ck_tile_hcu_grouped_gemm_problem_v1* source,
                    ck_tile::GroupedGemmProblem& problem,
                    ck_tile::GroupedGemmSelectorPolicy& policy)
{
    int status = validate_versioned_header(source);
    if(status != 0)
        return status;
    if(source->reserved0 != 0 || !all_zero(source->reserved, 4) ||
       (source->problem_flags & ~KnownProblemFlags) != 0 ||
       (source->policy_disable_flags & ~KnownPolicyFlags) != 0)
    {
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    }

    status = detect_arch(problem.arch);
    if(status != 0)
        return status;

    if(source->data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1)
        problem.data_type = ck_tile::GroupedGemmDataType::fp16;
    else if(source->data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1)
        problem.data_type = ck_tile::GroupedGemmDataType::bf16;
    else
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;

    if(source->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1)
        problem.layout = ck_tile::GroupedGemmLayout::nt;
    else if(source->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1)
        problem.layout = ck_tile::GroupedGemmLayout::nn;
    else if(source->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1)
        problem.layout = ck_tile::GroupedGemmLayout::tn;
    else
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;

    problem.group_count = source->group_count;
    problem.may_have_empty_groups =
        (source->problem_flags &
         CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1) != 0;
    problem.fp32_transposed_accumulate =
        (source->problem_flags &
         CK_TILE_HCU_GROUPED_GEMM_PROBLEM_FP32_TRANSPOSED_ACCUMULATE_V1) != 0;
    problem.small_m_inputs_are_compatible =
        (source->problem_flags &
         CK_TILE_HCU_GROUPED_GEMM_PROBLEM_SMALL_M_INPUTS_COMPATIBLE_V1) != 0;
    problem.wasp_inputs_are_compatible =
        (source->problem_flags &
         CK_TILE_HCU_GROUPED_GEMM_PROBLEM_PREFILL_WASP_INPUTS_COMPATIBLE_V1) != 0;
#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_PREFILL_WASP)
    policy.enable_gfx936_prefill_wasp = false;
#endif
    problem.group_lengths_are_ragged =
        (source->problem_flags &
         CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1) != 0;
    if((status = convert_dimension(source->m, problem.m)) != 0 ||
       (status = convert_dimension(source->n, problem.n)) != 0 ||
       (status = convert_dimension(source->k, problem.k)) != 0)
    {
        return status;
    }

    // Only explicit new decode requests can skip unrelated policy parsing.
    // Read these existing switches once and keep every legacy fallback below.
    const auto decode_switch = [](const char* enable, const char* disable) {
        const char* e = std::getenv(enable);
        const char* d = std::getenv(disable);
        return e != nullptr && e[0] == '1' && e[1] == '\0' &&
            !(d != nullptr && d[0] == '1' && d[1] == '\0');
    };
    const auto decode_default_on_switch = [](const char* enable, const char* disable) {
        const char* d = std::getenv(disable);
        if(d != nullptr && d[0] == '1' && d[1] == '\0')
            return false;
        const char* e = std::getenv(enable);
        if(e != nullptr)
            return e[0] == '1' && e[1] == '\0';
        return true;
    };
    const auto decode_variant = [](const char* name, int maximum) {
        const char* v = std::getenv(name);
        if(v == nullptr) return 0;
        if(v[0] < '0' || v[0] > '9') return -1;
        int value = v[0] - '0';
        if(v[1] != '\0')
        {
            if(value == 0 || v[1] < '0' || v[1] > '9' || v[2] != '\0') return -1;
            value = value * 10 + v[1] - '0';
        }
        return value <= maximum ? value : -1;
    };
    policy.enable_bf16_nn_decode_mainline = decode_switch(
        "CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_MAINLINE",
        "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_MAINLINE");
    policy.bf16_nn_decode_mainline_variant = decode_variant(
        "CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_MAINLINE_VARIANT", 42);
    policy.enable_bf16_nn_decode_short = decode_switch(
        "CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_SHORT",
        "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_SHORT");
    policy.bf16_nn_decode_short_variant = decode_variant(
        "CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_SHORT_VARIANT", 5);
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
    const bool priority_decode_requested =
        (policy.enable_bf16_nn_decode_mainline &&
         policy.bf16_nn_decode_mainline_variant >= 6 &&
         policy.bf16_nn_decode_mainline_variant <= 42) ||
        (policy.enable_bf16_nn_decode_short &&
         policy.bf16_nn_decode_short_variant >= 3 &&
         policy.bf16_nn_decode_short_variant <= 5);
    // A failed priority lookup is followed by the full legacy policy reader.
    // Avoid that extra selector call when the new decode contract cannot match.
    // This guard only removes impossible requests; the pure selector remains
    // authoritative for every supported shape, variant and disable policy.
    const bool priority_decode_common =
        problem.arch == ck_tile::GroupedGemmArch::gfx936 &&
        problem.data_type == ck_tile::GroupedGemmDataType::bf16 &&
        problem.layout == ck_tile::GroupedGemmLayout::nn &&
        problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
        problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
        problem.k.kind == ck_tile::GroupedGemmDimensionKind::common &&
        !problem.may_have_empty_groups && !problem.group_lengths_are_ragged &&
        problem.group_count >= 1 && problem.group_count <= 1024 &&
        problem.m.extent >= 1 && problem.m.extent <= 256;
    const bool priority_mainline_geometry = priority_decode_common &&
        policy.enable_bf16_nn_decode_mainline && problem.m.extent <= 64 &&
        problem.n.extent >= 1024 && problem.n.extent <= 4096 &&
        problem.n.extent % 128 == 0 && problem.k.extent >= 2048 &&
        problem.k.extent <= 8192 && problem.k.extent % 128 == 0 &&
        (policy.bf16_nn_decode_mainline_variant != 42 || problem.m.extent >= 17);
    const bool priority_short_geometry = priority_decode_common &&
        policy.enable_bf16_nn_decode_short && problem.group_count <= 32 &&
        problem.n.extent >= 128 && problem.n.extent <= 4096 &&
        problem.n.extent % 128 == 0 && problem.k.extent >= 64 &&
        problem.k.extent < 2048 && problem.k.extent % 32 == 0;
    if(priority_decode_requested && (priority_mainline_geometry || priority_short_geometry) &&
       decode_switch("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_FAST_POLICY",
                     "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_FAST_POLICY"))
    {
        const auto priority_decode_candidate =
            ck_tile::select_grouped_gemm_candidate(problem, policy);
        const int priority_decode_id = static_cast<int>(priority_decode_candidate.instance_id);
        if((priority_decode_id >= 6013 && priority_decode_id <= 6018) ||
           (priority_decode_id >= 6020 && priority_decode_id <= 6035))
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
#endif

    const auto disabled = source->policy_disable_flags;
    policy.enable_bw_family =
        (disabled & CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_BW_FAMILY_V1) == 0;
    policy.enable_gfx936_v3 =
        (disabled & CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_V3_V1) == 0;
    policy.enable_gfx936_dsreadm =
        (disabled & CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_DSREADM_V1) == 0;
    policy.enable_gfx938_mls =
        (disabled & CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX938_MLS_V1) == 0;
    policy.enable_gfx936_bf16_nn_promoted =
        (disabled &
         CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_BF16_NN_PROMOTED_V1) == 0;
    policy.enable_bf16_tn_logical_k_tail =
        (disabled &
         CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_BF16_TN_LOGICAL_K_TAIL_V1) == 0;
    policy.enable_gfx936_small_m =
        (disabled & CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_SMALL_M_V1) == 0;

    // CK-owned rollback switches. The selector itself is a pure function of
    // Problem+Policy; env handling stays in this adapter so same-process A/B
    // does not require the consumer to translate those names into flags.
    if(!ck_tile_hcu_grouped_gemm_bf16_nn_fixed_srd_lds8_enabled())
        policy.enable_gfx936_bf16_nn_promoted = false;
    if(!ck_tile_hcu_grouped_gemm_bf16_tn_logical_k_tail_enabled())
        policy.enable_bf16_tn_logical_k_tail = false;

    // The v7 NN and v8 TN kernels are opt-in. Their environment switches
    // enable routes that the selector disables by default.
    policy.enable_bf16_v7_nn = ck_tile_hcu_grouped_gemm_bf16_v7_nn_enabled();
    policy.enable_bf16_v8_tn = ck_tile_hcu_grouped_gemm_bf16_v8_tn_enabled();
    policy.enable_bf16_v7_nn_m01_8 = ck_tile_hcu_grouped_gemm_bf16_v7_nn_m01_8_enabled();
    const int small_n = ck_tile_hcu_grouped_gemm_bf16_v7_nn_small_m_tile_n();
    policy.enable_bf16_v7_nn_small_m = small_n != 0;
    policy.bf16_v7_nn_small_m_tile_n = small_n;
    policy.enable_bf16_v7_nn_a_noslc = ck_tile_hcu_grouped_gemm_bf16_v7_nn_a_noslc_enabled();
    policy.enable_bf16_v7_nn_swizzle = ck_tile_hcu_grouped_gemm_bf16_v7_nn_swizzle_enabled();
    if(policy.enable_bf16_v7_nn_swizzle)
    {
        const int swizzle_cache =
            decode_variant("CK_TILE_GROUPED_GEMM_BF16_V7_NN_SWIZZLE_CACHE", 2);
        if(swizzle_cache == 1 || swizzle_cache == 2)
            policy.bf16_v7_nn_swizzle_cache = swizzle_cache;
    }
    policy.bf16_v7_nn_wasp_k64 = 0;
    const char* wasp_k64_disable =
        std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_WASP_K64");
    const char* wasp_k64_enable =
        std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_WASP_K64");
    const int wasp_k64 =
        wasp_k64_enable == nullptr
            ? 1
            : decode_variant("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_WASP_K64", 2);
    if((wasp_k64 == 1 || wasp_k64 == 2) &&
       !(wasp_k64_disable != nullptr && wasp_k64_disable[0] == '1' &&
         wasp_k64_disable[1] == '\0'))
    {
        policy.bf16_v7_nn_wasp_k64 = wasp_k64;
        const int wasp_cache =
            decode_variant("CK_TILE_GROUPED_GEMM_BF16_V7_NN_WASP_CACHE", 2);
        if(wasp_cache == 1 || wasp_cache == 2)
            policy.bf16_v7_nn_wasp_cache = wasp_cache;
    }
    policy.enable_bf16_v7_nn_packed_tail = decode_default_on_switch(
        "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_PACKED_TAIL",
        "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_PACKED_TAIL");
    policy.enable_bf16_v7_nn_wave_aligned = decode_default_on_switch(
        "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_WAVE_ALIGNED",
        "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_WAVE_ALIGNED");
    const char* cache_walk = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_CACHE_WALK");
    const char* cache_walk_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_CACHE_WALK");
    if(cache_walk != nullptr && cache_walk[0] != '\0' && cache_walk[1] == '\0' &&
       (cache_walk[0] == '1' || cache_walk[0] == '5' || cache_walk[0] == '8') &&
       !(cache_walk_disable != nullptr && cache_walk_disable[0] == '1' && cache_walk_disable[1] == '\0'))
        policy.bf16_v7_nn_cache_walk = cache_walk[0] - '0';
    const char* tail_enable = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_N_TAIL");
    const char* tail_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_N_TAIL");
    policy.enable_bf16_v7_nn_tail128 = tail_enable != nullptr && (tail_enable[0] == '1' || tail_enable[0] == '2') && tail_enable[1] == '\0' &&
        !(tail_disable != nullptr && tail_disable[0] == '1' && tail_disable[1] == '\0');
    policy.bf16_v7_nn_tail_tile_n = tail_enable != nullptr && tail_enable[0] == '2' ? 256 : 128;
    const char* cache_grid = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_CACHE_GRID");
    const char* cache_grid_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_CACHE_GRID");
    policy.enable_bf16_v7_nn_cache_grid = cache_grid != nullptr && cache_grid[0] == '1' && cache_grid[1] == '\0' &&
        !(cache_grid_disable != nullptr && cache_grid_disable[0] == '1' && cache_grid_disable[1] == '\0');
    const char* depth8_enable = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_DEPTH8");
    const char* depth8_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_DEPTH8");
    policy.enable_bf16_nn_decode_depth8 = depth8_enable != nullptr &&
        depth8_enable[0] == '1' && depth8_enable[1] == '\0' &&
        !(depth8_disable != nullptr && depth8_disable[0] == '1' && depth8_disable[1] == '\0');
    const char* decode_enable = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_WAVE");
    const char* decode_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_WAVE");
    policy.enable_bf16_nn_decode_wave = decode_enable != nullptr &&
        decode_enable[0] == '1' && decode_enable[1] == '\0' &&
        !(decode_disable != nullptr && decode_disable[0] == '1' && decode_disable[1] == '\0');
    const char* bvector_enable = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_BVECTOR");
    const char* bvector_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_BVECTOR");
    if(bvector_enable != nullptr && (bvector_enable[0] == '1' || bvector_enable[0] == '2') &&
       bvector_enable[1] == '\0' &&
       !(bvector_disable != nullptr && bvector_disable[0] == '1' && bvector_disable[1] == '\0'))
        policy.bf16_nn_decode_bvector = bvector_enable[0] - '0';
#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
    policy.enable_bf16_nn_decode_depth8 = false;
    policy.enable_bf16_nn_decode_mainline = false;
    policy.enable_bf16_nn_decode_short = false;
    policy.enable_bf16_nn_decode_wave = false;
    policy.bf16_nn_decode_bvector = 0;
#endif
    // Local experimental adapter: no public ABI flags or shared provider header.
    const char* experiment = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_SMALL_M_EXPERIMENT");
    const char* experiment_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_SMALL_M_EXPERIMENT");
    const char* small_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_SMALL_M");
    const auto experiment_is_disabled = [](const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; };
    if(experiment != nullptr && experiment[0] >= '1' && experiment[0] <= '9' &&
       experiment[1] == '\0' && !experiment_is_disabled(experiment_disable) && !experiment_is_disabled(small_disable))
        policy.bf16_v7_nn_small_m_experiment = experiment[0] - '0';


#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_GFX936_PROMOTED)
    // Do not name InstanceId 1001/1002 when this TU cannot dispatch them.
    policy.enable_gfx936_bf16_nn_promoted = false;
#endif

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_SMALL_M_BF16_NT)
    policy.enable_gfx936_small_m = false;
#endif

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
    // Same rule for InstanceId 5000/5001/5002: this archive does not carry the
    // v7 entries (gfx936-only, dedicated codegen contract), so the route must
    // not be selectable.
    policy.enable_bf16_v7_nn = false;
    policy.enable_bf16_v8_tn = false;
    policy.enable_bf16_v7_nn_m01_8 = false;
    policy.enable_bf16_v7_nn_small_m = false;
    policy.enable_bf16_v7_nn_a_noslc = false;
    policy.bf16_v7_nn_small_m_experiment = 0;
    policy.bf16_v7_nn_cache_walk = 0;
    policy.enable_bf16_v7_nn_cache_grid = false;
    policy.enable_bf16_v7_nn_swizzle = false;
    policy.bf16_v7_nn_swizzle_cache = 0;
    policy.bf16_v7_nn_wasp_k64 = 0;
    policy.bf16_v7_nn_wasp_cache = 0;
    policy.enable_bf16_v7_nn_packed_tail = false;
    policy.enable_bf16_v7_nn_wave_aligned = false;
    policy.enable_bf16_v7_nn_tail128 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX938_DISABLE)
    policy.enable_p1_family_a_v3_128_gfx938 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX936_DISABLE)
    policy.enable_p1_family_a_v3_128_gfx936 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_P1_FAMILY_B_V6_M32_MLE8_GFX936_DISABLE)
    policy.enable_p1_family_b_v6_m32_mle8_gfx936 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_P2_BF16_G8_V4_64_M01_4_GFX936_DISABLE)
    policy.enable_p2_bf16_g8_v4_64_m01_4_gfx936 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_P2_BF16_G8_GFX936_FC2_NN_FAST_VMEM3_DISABLE)
    policy.enable_p2_bf16_g8_gfx936_fc2_nn_fast_vmem3 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_P2_BF16_G8_GFX938_V5_FC1_ROUTE_DISABLE)
    policy.enable_p2_bf16_g8_gfx938_v5_fc1_route = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_P3_FP16_TN_M1024_K4096_ROUTE_DISABLE)
    policy.enable_p3_fp16_tn_m1024_k4096_route = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_RDC_BUILD)
    // These architecture-specialized code objects are retained for non-RDC
    // builds, but real gfx936/gfx938 validation shows they are not correct
    // after device linking. Keep the selected InstanceId honest by applying
    // a build-capability policy before selection instead of dispatching a
    // different kernel behind the specialized ID.
    policy.enable_bw_selected      = false;
    policy.enable_gfx938_mls_large = false;
#endif

    return ck_tile::is_valid_grouped_gemm_problem(problem)
               ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
               : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
ck_tile::GroupedGemmSelection select_bf16_nn_prefill(
    const ck_tile::GroupedGemmProblem& problem, const ck_tile::GroupedGemmSelectorPolicy& policy)
{
    const char* v7_disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN");
    const char* v7_enable  = std::getenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN");
    const bool explicit_v7_off =
        (v7_disable != nullptr && v7_disable[0] == '1' && v7_disable[1] == '\0') ||
        (v7_enable != nullptr && !(v7_enable[0] == '1' && v7_enable[1] == '\0'));
    const bool is_p2_fc2_default =
        !policy.enable_bf16_v7_nn && problem.group_count == 8 &&
        problem.m.extent >= 2049 && problem.m.extent <= 2221 &&
        problem.n.extent == 2048 && problem.k.extent == 7168;
    if(!explicit_v7_off && !is_p2_fc2_default)
    {
        if(problem.m.extent >= 2048 && problem.k.extent <= 1536 &&
           problem.k.extent % 32 == 0 && problem.n.extent >= 256 &&
           problem.n.extent % 256 == 0 &&
           ck_tile::grouped_gemm_v7_tile_bound(problem) <= ck_tile::kGroupedGemmV7MaxTiles)
        {
            if(problem.n.extent == 256 && problem.k.extent == 512)
                return {ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64,
                        ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_wasp_k64};
            return {ck_tile::GroupedGemmInstanceId::v7_bf16_nn_packed_tail,
                    ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_packed_tail};
        }
        auto prefill_policy              = policy;
        prefill_policy.enable_bf16_v7_nn = true;
        return ck_tile::select_grouped_gemm_candidate(problem, prefill_policy);
    }
    return ck_tile::select_grouped_gemm_candidate(problem, policy);
}
#endif

ck_tile::GroupedGemmSelection select_default_device_args_candidate(
    const ck_tile::GroupedGemmProblem& problem, const ck_tile::GroupedGemmSelectorPolicy& policy)
{
    const bool uniform_gfx936_bf16_nn =
        problem.arch == ck_tile::GroupedGemmArch::gfx936 &&
        problem.data_type == ck_tile::GroupedGemmDataType::bf16 &&
        problem.layout == ck_tile::GroupedGemmLayout::nn &&
        problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
        problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
        problem.k.kind == ck_tile::GroupedGemmDimensionKind::common &&
        !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
        problem.group_count <= ck_tile::kGroupedGemmV7NnMaxGroups;
    const bool decode_override =
        policy.bf16_v7_nn_small_m_experiment != 0 || policy.enable_bf16_nn_decode_mainline ||
        policy.enable_bf16_nn_decode_short || policy.enable_bf16_nn_decode_wave ||
        policy.enable_bf16_nn_decode_depth8 || policy.bf16_nn_decode_bvector != 0;
    if(!uniform_gfx936_bf16_nn || decode_override)
        return ck_tile::select_grouped_gemm_candidate(problem, policy);

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
    if(problem.m.extent > 256)
        return select_bf16_nn_prefill(problem, policy);
#endif

    if(policy.bf16_v7_nn_cache_walk != 0 || policy.enable_bf16_v7_nn_a_noslc)
        return ck_tile::select_grouped_gemm_candidate(problem, policy);

    const auto m = problem.m.extent;
    const auto n = problem.n.extent;
    const auto k = problem.k.extent;
    const auto g = problem.group_count;

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
    if(n == 1024 && k == 2048)
    {
        const auto blocks = g * (n / 128);
        const auto tail = blocks - 3 * Gfx936DecodeWaveCUs;
        if(tail > 0 && tail <= Gfx936DecodeWaveCUs / 2)
        {
            if(m == 128)
                return {Bf16DecodeSplitLastWaveId,
                        static_cast<ck_tile::GroupedGemmSelectionReason>(6116)};
            if(m == 32)
                return {Bf16DecodeM32NoSlcAId,
                        static_cast<ck_tile::GroupedGemmSelectionReason>(6117)};
        }
    }
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
    const auto fits_v7 = [&]() {
        return n >= 256 && n % 256 == 0 && k >= 64 && k <= 8192 && k % 16 == 0 &&
               n <= std::int64_t{2147483647} / (2 * k) &&
               ck_tile::grouped_gemm_v7_tile_bound(problem) <= ck_tile::kGroupedGemmV7MaxTiles;
    };
    const auto fits_exp = [&](std::int64_t tm, std::int64_t tn) {
        return n >= tn && n % tn == 0 && k >= 64 && k <= 8192 && k % 16 == 0 &&
               n <= std::int64_t{2147483647} / (2 * k) &&
               ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, tm, tn) <=
                   ck_tile::kGroupedGemmV7MaxTiles;
    };
    const auto ret = [&](ck_tile::GroupedGemmInstanceId id,
                         ck_tile::GroupedGemmSelectionReason reason) {
        // Same 64x128 tile shape. Change the cache policy only when this
        // path already selects the no-SLC instance on the short-K family.
        if(id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc &&
           m <= 64 && n >= 3072 && k >= 1024 && k <= 2304 && k % 32 == 0)
            return ck_tile::GroupedGemmSelection{
                ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32,
                ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32};
        return ck_tile::GroupedGemmSelection{id, reason};
    };

    // 1. Vector-aligned N tail (N % 128 != 0, N % 8 == 0): route directly to tail128/tail256
    //    without falling back to v4 (k <= 4096, m <= 128 contract from selector).
    if(!policy.enable_bf16_v7_nn_tail128 &&
       m >= 1 && m <= 128 && k >= 64 && k <= 4096 && k % 16 == 0 &&
       n >= 128 && n % 8 == 0 && n % 128 != 0 &&
       m <= std::int64_t{2147483647} / (2 * k) &&
       n <= std::int64_t{2147483647} / (2 * k))
    {
        if(m <= 16 && g < 256 &&
           ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 128) <=
               ck_tile::kGroupedGemmV7MaxTiles)
            return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail128,
                       ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_tail128);
        if(ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 256) <=
           ck_tile::kGroupedGemmV7MaxTiles)
            return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256,
                       ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_tail256);
    }

    // 2. K-16 aligned but not K-32 aligned (N % 128 == 0): avoid v4 fallback; use K16 V7 pipelines.
    if(m >= 1 && m <= 256 && n >= 128 && n % 128 == 0 &&
       k >= 64 && k <= 8192 && k % 16 == 0 && k % 32 != 0 &&
       n <= std::int64_t{2147483647} / (2 * k))
    {
        if(m >= 65)
        {
            if(fits_v7() && g * (n / 256) >= 4096)
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
            if(fits_exp(128, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x64_k32);
        }
        else if(fits_exp(64, 128))
        {
            return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                       ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc);
        }
    }

    // 3. Main K-32 aligned Decode BF16 NN (M in [1, 256], N % 128 == 0, K in [128, 8192]).
    if(m >= 1 && m <= 256 && n >= 128 && n % 128 == 0 &&
       k >= 128 && k <= 8192 && k % 32 == 0 &&
       n <= std::int64_t{2147483647} / (2 * k))
    {
        const std::int64_t gnt = g * (n / 128);
        const bool balanced_k1536 = k == 1536 && n >= 3072 && n <= 4096 && gnt == 192;
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
        const bool short_k_coop = k == 768 && n == 2048 && g == 4 && m <= 64;
        const bool k1536_coop = (balanced_k1536 && m <= 32) ||
                                (k == 1536 && g == 12 && m <= 16 && (n == 2048 || n == 3072));
        const bool k2048_coop = k == 2048 &&
            ((n == 1024 && g == 32 && m <= 32) ||
             (n == 1536 && (g == 4 || g == 16) && m <= 8) ||
             (n == 3072 && g <= 6 && m <= 32));
        const bool k4096_coop = k == 4096 && n == 3072 && g == 8 && m <= 32;
        const bool narrow_short_k = g == 64 && m <= 64 && n == 256 && k == 512;
        if(short_k_coop || k1536_coop || k2048_coop || k4096_coop || (narrow_short_k && m <= 2))
            return {Bf16CoopK32D4SlcBId, static_cast<ck_tile::GroupedGemmSelectionReason>(6113)};
        if(narrow_short_k || (g == 32 && m <= 32 && n == 2048 && k == 768))
            return {Bf16SplitK4Id, static_cast<ck_tile::GroupedGemmSelectionReason>(6110)};
#endif
        if(m <= 2 && n >= 6144 && k >= 6144 && fits_exp(64, 128))
            return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32,
                       ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32);
        if(balanced_k1536 && m == 64 && fits_exp(64, 128))
            return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                       ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
        const std::int64_t ctas256 = g * (n / 256);
        const auto wave_util_pct   = [](std::int64_t ctas) -> std::int64_t {
            if(ctas <= 0)
                return 0;
            const std::int64_t waves = (ctas + 79) / 80;
            return (100 * ctas) / (waves * 80);
        };
        const std::int64_t util256 = wave_util_pct(ctas256);

        // Regime A: M in [192, 256]
        if(m >= 192)
        {
            if(m == 256 && n == 1536 && k == 2048 &&
               ctas256 > 2 * Gfx936DecodeWaveCUs &&
               ctas256 <= 2 * Gfx936DecodeWaveCUs + Gfx936DecodeWaveCUs / 2 &&
               fits_exp(128, 256))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_tail256);
            const bool short_k_tail = k >= 64 && k <= 1024 && k % 64 == 0 &&
                                      ctas256 >= 80 && ctas256 <= 320 &&
                                      ctas256 % 80 > 0 && ctas256 % 80 <= 40;
            const bool wide_mid_k = n == 4096 && k == 1536 && ctas256 >= 192;
            if(m == 256 && (short_k_tail || wide_mid_k) && fits_v7())
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_packed_tail,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_packed_tail);
            if(((g == 4 && n == 2048 && k == 768) ||
                (g == 64 && n == 1024 && k == 2048)) && fits_exp(128, 256))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_tail256);
            if(g == 8 && m == 256 && n == 1024 && k == 2048 && fits_exp(128, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail128,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_tail128);
            if(((g == 4 && ((n == 1536 && k == 2048) || (n == 2048 && k == 512))) ||
                (g == 8 && n == 1024 && (k == 512 || k == 768))) && fits_exp(128, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail128,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_tail128);
            if(((gnt <= 64 && n >= 2048 && k <= 768) || (n <= 256 && k <= 512)) && fits_exp(128, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_square128,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_square128);
            if(g == 8 && n == 1024 && k == 2048 && fits_exp(128, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x64_k32);
            if((gnt <= 64 || n <= 256) && fits_exp(128, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
            if(fits_v7())
            {
                const bool use_m01_8 = (k <= 3072) || (n == 4096 && k >= 7168);
                return use_m01_8
                    ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                          ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8)
                    : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                          ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
            }
            if(fits_exp(128, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
        }
        // Regime B: M in [65, 128]
        else if(m >= 65)
        {
            if(fits_exp(128, 256) &&
               ((g == 4 && n == 3072 && k == 4096) ||
                (g == 8 && n == 1536 && k == 2048)))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_tail256);
            if(fits_exp(128, 256) &&
               ((g == 4 && n == 4096 && k == 1536) ||
                (g == 8 && n == 4096 && (k == 1536 || k == 2048 || k == 4096 || k == 6144 || k == 7168)) ||
                (g == 12 && ((n == 7168 && k == 2048) || (n == 4096 && k == 7168))) ||
                (g == 16 && ((n == 2048 && k == 4096) ||
                             (n == 4096 && (k == 6144 || k == 7168)))) ||
                (g == 32 && n == 4096 && k == 1536)))
                return {Bf16M128N256K16W8Id, static_cast<ck_tile::GroupedGemmSelectionReason>(6114)};
            if(fits_v7())
            {
                if(k >= 6144 && gnt >= 256 && !(n == 4096 && util256 <= 80 && ctas256 >= 160))
                {
                    const bool use_5005 = (k == 6144 || gnt >= 3072);
                    return use_5005
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8);
                }
                if(k >= 4096 && ctas256 == 128)
                {
                    const bool use_5005 = (n >= 4096 && k == 4096);
                    return use_5005
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8);
                }
                if(k >= 3072 && ctas256 >= 128 && util256 > 80 &&
                   !(n == 3072 && k == 4096 && ctas256 >= 576))
                {
                    const bool use_5005 = (n == 3072 && k == 4096 && ctas256 >= 288);
                    return use_5005
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8);
                }
                if(k >= 4096 && n <= 3072 && util256 >= 88 && ctas256 < 576)
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8);
                if(k == 2048 && ((n >= 6144 && gnt >= 448) || (n >= 4096 && gnt >= 2048)))
                {
                    const bool use_5005 = (n == 4096 || (n == 6144 && gnt <= 768));
                    return use_5005
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8);
                }
                if(g == 4 && n == 3072 && k == 4096)
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_cache_noslc_m01_5,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_cache_noslc_m01_5);
                if(g == 4 && n == 4096 && k == 1536)
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8);
            }
            if(fits_exp(128, 128) && (g == 32 && n == 1024 && k == 2048))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x128_k32);
            if(fits_exp(128, 128))
            {
                if((k <= 768 && n == 2048 && gnt >= 128 && gnt <= 256) ||
                   (k == 1536 && n == 4096 && gnt == 128) ||
                   (k == 2048 && ((n == 4096 && gnt == 256) || (n == 1024 && gnt == 256))))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_square128,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_square128);
                if((g == 4 && n == 2048 && k == 768))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x128_k32);
                if(g == 16 && n == 1024 && k == 2048)
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x64_k32);
                if(k >= 3072)
                    return gnt <= 96
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x128_k32);
                if(k == 2048 && n <= 1536 && (gnt <= 64 || gnt >= 192))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x128_k32);
                if(k == 1536 && n >= 3072 &&
                   (gnt >= 768 || (n == 4096 && gnt <= 256 && gnt != 192)))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x64_k32);
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
            }
        }
        // Regime C: M in [33, 64]
        else if(m >= 33)
        {
            if(fits_exp(128, 128) &&
               ((g == 12 && n == 4096 && k == 7168) ||
                (g == 64 && n == 2048 && k == 4096)))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_128x128_k32);
            if(fits_exp(64, 128) &&
               ((k <= 768 && n == 2048 && gnt >= 128 && gnt <= 256) ||
                (k == 1536 && n == 4096 && (gnt == 128 || g == 8 || g == 12)) ||
                (k == 1536 && n == 3072 && g == 16) ||
                (k == 2048 && n <= 1536 && 96 <= gnt && gnt <= 128) ||
                (k == 2048 && n == 4096 && (g == 8 || g == 32)) ||
                (k == 3072 && n == 3584 && gnt == 1568) ||
                (k == 3584 && n == 6144 && gnt == 1344) ||
                (k == 4096 && n == 3072 && (gnt == 96 || gnt == 144 || g == 24)) ||
                (k == 4096 && n == 2048 && (gnt == 256 || gnt == 1024)) ||
                (k >= 4096 && n == 4096 && (gnt == 512 || (k == 4096 && g == 32))) ||
                (k == 7168 && n == 6144 && gnt >= 576)))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32);
            if(fits_v7())
            {
                if(k >= 6144 && gnt >= 576)
                    return gnt >= 1152
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
                if(k >= 3072 && gnt >= 768 && !(n == 4096 && k == 4096 && gnt <= 1536) &&
                   !(n == 3072 && k == 4096 && ctas256 == 576))
                {
                    const bool use_5006 = (ctas256 >= 672 || k == 3072);
                    return use_5006
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
                }
                if(k >= 4096 && n <= 3072 && util256 >= 85)
                    return ctas256 >= 144
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
            }
            if(k >= 3072)
            {
                if(gnt <= 256 && n >= 4096 && fits_exp(128, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
                if(gnt <= 96 && fits_exp(64, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc);
                if(fits_exp(64, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
            }
            if(k == 2048)
            {
                if(n <= 1536 && fits_exp(64, 128))
                    return (96 <= gnt && gnt <= 128)
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
                if(n >= 6144)
                {
                    if((gnt >= 768 || (n >= 7168 && gnt >= 448)) && gnt < 2688 && fits_exp(128, 128))
                        return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                                   ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
                    if(gnt >= 2688 && fits_exp(64, 128))
                        return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                                   ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc);
                    if(fits_exp(64, 128))
                        return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                                   ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
                }
                if(fits_exp(64, 128))
                    return (512 <= gnt && gnt <= 1024)
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc);
            }
            if(k <= 768 && ((n >= 2048 && gnt >= 512) || gnt <= 64) && fits_exp(64, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
            if(k == 1536 && n >= 3072 && (gnt >= 1536 || gnt == 192))
            {
                if(gnt >= 1536 && fits_exp(128, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
                if(fits_exp(64, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
            }
            if(fits_exp(64, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc);
        }
        // Regime D: M in [1, 32]
        else
        {
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
            if(n == 4096 && gnt >= 1024 && k >= 2048 && k % 128 == 0 && (m <= 16 || k <= 4096) &&
               fits_exp(64, 128))
                return ret(ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_b_reuse_d2,
                           ck_tile::GroupedGemmSelectionReason::bf16_nn_decode_mainline);
#endif
            if(g == 16 && m == 32 && n == 1024 && k == 2048 && fits_exp(32, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32_steady);
            if(fits_exp(64, 128) &&
               ((k == 1536 && n == 4096 && gnt == 128) ||
                (k == 2048 && n == 1024 && gnt == 128) ||
                (k == 3072 && ((n == 3584 && gnt == 1568) || (g == 12 && m >= 16 && n == 7168))) ||
                (k == 3584 && n == 6144 && gnt == 1344) ||
                (k == 4096 && ((n == 3072 && (gnt == 144 || (g == 24 && m >= 16))) ||
                               (n == 2048 && (gnt == 256 || (m >= 17 && gnt == 1024))))) ||
                (k >= 4096 && n == 4096 &&
                 (gnt == 512 || (k == 7168 && (gnt == 384 || (g == 8 && m <= 2))))) ||
                (k == 7168 && n == 6144 && gnt >= 576 && !((g == 96 && m <= 2) || (g == 48 && m == 1)))))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32);
            if(fits_v7())
            {
                if(m == 32 && n == 4096 && gnt >= 1024 && k >= 6144)
                    return (k >= 7168)
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
                if((k >= 5120 && gnt >= 1728) ||
                   (k >= 5120 && gnt >= 432 && n != 4096 && gnt != 864) ||
                   (k >= 7168 && gnt >= 768) ||
                   (k >= 3072 && gnt >= 2688) ||
                   (m == 32 && k >= 3072 && gnt >= 1568))
                {
                    const bool use_5006 =
                        (n >= 6144 && gnt >= 4608) || (k == 5120 && gnt == 432) ||
                        (m == 32 && k == 3072 && gnt <= 2048);
                    return use_5006
                        ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8)
                        : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                              ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
                }
                if(n >= 8192 && gnt >= 8192)
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc_m01_8);
                if(k >= 4096 && n <= 2048 && gnt >= 2048)
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_a_noslc);
            }
            if(k <= 1536)
            {
                if((k == 1536 && gnt >= 768) || (k >= 1024 && gnt >= 2048) || (n <= 256))
                {
                    if(k == 1536 && n == 3072 && gnt >= 1536 && fits_exp(128, 128))
                        return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                                   ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
                    if(fits_exp(64, 128))
                        return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                                   ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc);
                }
                if(fits_exp(32, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32_steady);
            }
            if(n >= 5120 && k <= 2304 && fits_exp(64, 128))
                return (gnt >= 448 || n == 5120)
                    ? ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc,
                          ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_noslc)
                    : ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                          ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
            if(gnt <= 256 && n >= 2048 && k >= 2048 &&
               (gnt == 256 || (k >= 4096 && gnt <= 96 && n <= 3072)))
            {
                if(k == 7168 && gnt == 256 && fits_exp(128, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_drain);
                if(fits_exp(32, 128))
                    return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady,
                               ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32_steady);
            }
            if(k == 2048 && n == 1536 && 96 <= gnt && gnt <= 192 && fits_exp(32, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k32_steady);
            if(fits_exp(64, 128))
                return ret(ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady,
                           ck_tile::GroupedGemmSelectionReason::v7_bf16_nn_small_m_k16_steady);
        }
    }
#endif
    return ck_tile::select_grouped_gemm_candidate(problem, policy);
}

int write_selection(const ck_tile::GroupedGemmProblem& problem,
                    const ck_tile::GroupedGemmSelection& selected,
                    ck_tile_hcu_grouped_gemm_selection_v1* output)
{
    int status = validate_versioned_header(output);
    if(status != 0)
        return status;
    const std::uint32_t output_size = output->struct_size;
    *output                         = {};
    output->struct_size             = output_size;
    output->abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    output->instance_id = static_cast<std::uint32_t>(selected.instance_id);
    output->reason      = static_cast<std::int32_t>(selected.reason);
    copy_name(output->instance_name,
              selected.instance_id == Bf16SplitK4Id ?
                  std::string("ck.gg.gfx936.bf16.NN.decode.nn.a_reg.b_private_lds.16x64x16.s4.lsu4") :
              selected.instance_id == Bf16CoopK32D4SlcBId ?
                  std::string("ck.gg.gfx936.bf16.NN.decode.nn.coop.k32.d4.slcb") :
              selected.instance_id == Bf16M128N256K16W8Id ?
                  std::string("ck.gg.gfx936.bf16.NN.v7.nn_b.small_m.128x256x16.w8") :
              selected.instance_id == Bf16DecodeSplitLastWaveId ?
                  std::string("ck.gg.gfx936.bf16.NN.decode.nn.v7.split_last_wave") :
              selected.instance_id == Bf16DecodeM32NoSlcAId ?
                  std::string("ck.gg.gfx936.bf16.NN.decode.nn.coop.m32.k32.d4.w8.noslca") :
                  ck_tile::stable_grouped_gemm_instance_id(problem, selected));
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
}


bool requires_default_num_cu(ck_tile::GroupedGemmInstanceId id)
{
    return id == ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_small_m ||
           id == ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_wasp ||
           id == ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_uniform256;
}

int dispatch_registry_candidate(const ck_tile::GroupedGemmProblem& problem,
                                ck_tile::GroupedGemmInstanceId instance_id,
                                const ck_tile_hcu_grouped_gemm_launch_v1& launch)
{
    const auto stream = reinterpret_cast<hipStream_t>(launch.stream);
    void* device_args = const_cast<void*>(launch.device_args);
    const int groups  = problem.group_count;
    const auto dtype  = problem.data_type;
    const auto layout = problem.layout;

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
    if(instance_id == Bf16DecodeSplitLastWaveId)
        return ck_tile_hcu_grouped_gemm_bf16_nn_decode_split_last_wave_device_args(
            device_args, groups, stream,
            static_cast<int>(problem.n.extent / 128), Gfx936DecodeWaveCUs);
    if(instance_id == Bf16DecodeM32NoSlcAId)
        return ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_m32_w8_device_args(
            device_args, groups, stream);
    if(instance_id == Bf16SplitK4Id)
    {
        const int tpg = static_cast<int>(problem.n.extent / 64);
        return ck_tile_hcu_grouped_gemm_bf16_nn_decode_splitk4_device_args(
            device_args, groups, stream, static_cast<std::uint64_t>(groups) * tpg, tpg,
            static_cast<int>(problem.m.extent), static_cast<int>(problem.n.extent),
            static_cast<int>(problem.k.extent));
    }
    if(instance_id == Bf16CoopK32D4SlcBId)
    {
        const int tpg = static_cast<int>(problem.n.extent / 128);
        return ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_k32_d4_slcb_device_args(
            device_args, groups, stream, static_cast<std::uint64_t>(groups) * tpg, tpg,
            static_cast<int>(problem.m.extent), static_cast<int>(problem.n.extent),
            static_cast<int>(problem.k.extent));
    }
#endif
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
    if(instance_id == Bf16M128N256K16W8Id &&
       dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
    {
        const auto tiles = static_cast<std::uint64_t>(
            ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 256));
        const auto cu             = static_cast<std::uint64_t>(launch.num_cu > 0 ? launch.num_cu : 80);
        const auto tile_slots     = tiles > 0 ? ((tiles + cu - 1) / cu) * cu : tiles;
        const auto tpg            = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                                        ? static_cast<ck_tile::index_t>(tiles / groups)
                                        : 0;
        const bool common_dense = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
            problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
            problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
            problem.k.kind == ck_tile::GroupedGemmDimensionKind::common;
        const bool full_tile = common_dense &&
            problem.m.extent > 0 && problem.m.extent % 128 == 0 &&
            problem.n.extent > 0 && problem.n.extent % 256 == 0;
        if(common_dense && problem.n.extent == 6144 && problem.k.extent == 7168 &&
           problem.m.extent >= 1 && problem.m.extent <= 32)
        {
            if(problem.arch == ck_tile::GroupedGemmArch::gfx936 && groups == 96 &&
               problem.m.extent == 2)
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_resident_a_device_args(
                    device_args, groups, stream, tile_slots, tpg);
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x256_k16_w8_opt_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg,
                false, 7168, false, problem.m.extent == 1);
        }
        if(common_dense && groups == 4 && problem.m.extent == 128 &&
           problem.n.extent == 4096 && problem.k.extent == 1536)
        {
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x256_k16_w8_opt_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg,
                true, 1536, true, false);
        }
        return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x256_k16_w8_device_args(
            device_args, groups, launch.num_cu, stream, tile_slots, tpg, full_tile);
    }
#endif
    switch(instance_id)
    {
    case ck_tile::GroupedGemmInstanceId::bf16_tn_fp32_transposed_accumulate:
        return ck_tile_hcu_grouped_gemm_bf16_tn_fp32_transposed_accumulate_device_args(
            device_args, groups, launch.num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::fp16_tn_fp32_transposed_accumulate:
        return ck_tile_hcu_grouped_gemm_fp16_tn_fp32_transposed_accumulate_device_args(
            device_args, groups, launch.num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_uniform256:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_PREFILL_WASP)
        return launch_grouped_gemm_prefill_uniform256(
            device_args, groups, problem.m.extent, problem.n.extent, problem.k.extent, stream);
#else
        break;
#endif
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_wasp:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_PREFILL_WASP)
        return launch_grouped_gemm_prefill_wasp(
            device_args, groups, problem.m.extent, problem.n.extent, problem.k.extent, stream);
#else
        break;
#endif
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_small_m:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_SMALL_M_BF16_NT)
        if(ck_tile::is_grouped_gemm_small_m_compatible(problem))
            return ck_tile_hcu_grouped_gemm_small_m_bf16_nt_device_args(
                device_args, groups, problem.m.extent, problem.n.extent, problem.k.extent, stream);
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::none: break;
    case ck_tile::GroupedGemmInstanceId::bw_family_selected:
        if(dtype == ck_tile::GroupedGemmDataType::fp16)
        {
            if(layout == ck_tile::GroupedGemmLayout::nt)
                return ck_tile_hcu_grouped_gemm_bw_family_fp16_device_args(
                    device_args, groups, launch.num_cu, stream);
            if(layout == ck_tile::GroupedGemmLayout::nn)
                return ck_tile_hcu_grouped_gemm_bw_family_fp16_nn_device_args(
                    device_args, groups, launch.num_cu, stream);
        }
        if(dtype == ck_tile::GroupedGemmDataType::bf16)
        {
            if(layout == ck_tile::GroupedGemmLayout::nt)
                return ck_tile_hcu_grouped_gemm_bw_family_bf16_device_args(
                    device_args, groups, launch.num_cu, stream);
            if(layout == ck_tile::GroupedGemmLayout::nn)
                return ck_tile_hcu_grouped_gemm_bw_family_bf16_nn_device_args(
                    device_args, groups, launch.num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::bw_family_bf16_nn_fixed_srd_lds8:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_GFX936_PROMOTED)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_bw_family_bf16_nn_rr_fixed_srd_lds8_boundary_lds0_vmem0_device_args(
                device_args, groups, launch.num_cu, stream);
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::bw_family_bf16_nn_fast_vmem3:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_GFX936_PROMOTED)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_bw_family_bf16_nn_rr_fast_vmem3_early_final_barrier_ck_device_args(
                device_args, groups, launch.num_cu, stream);
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::bw_family_blas_transposed:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_BW_TN)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::tn)
            return ck_tile_hcu_grouped_gemm_bw_family_bf16_tn_blas_transposed_device_args(
                device_args, groups, launch.num_cu, stream);
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::bw_family_logical_k_tail:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_BW_TN)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::tn)
            return ck_tile_hcu_grouped_gemm_bw_family_bf16_tn_blas_transposed_logical_k_tail_device_args(
                device_args, groups, launch.num_cu, stream);
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_device_args(
                device_args,
                groups,
                launch.num_cu,
                stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_swizzle:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
        {
            auto spec = v7_swizzle_launch::select_v7_nn_swizzle_spec(
                problem.m.extent, problem.n.extent, problem.k.extent, launch.num_cu);
            v7_swizzle_launch::V7NnSwizzleSpec override_spec{};
            if(v7_swizzle_launch::parse_v7_nn_swizzle_spec_override(
                   std::getenv("CK_TILE_GROUPED_GEMM_BF16_V7_NN_SWIZZLE_SPEC"), override_spec))
            {
                spec = override_spec;
            }
            const int no_slc =
                instance_id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc ? 1 : 0;
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_swizzle_device_args(
                device_args,
                groups,
                launch.num_cu,
                stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem),
                v7_swizzle_launch::pack_v7_nn_swizzle_spec(spec),
                no_slc);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_packed_tail:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
        {
            const std::int64_t m_tiles     = (problem.m.extent + 255) / 256;
            const std::int64_t n_tiles     = problem.n.extent / 256;
            const std::int64_t tpg         = m_tiles * n_tiles;
            const std::int64_t total_256   = static_cast<std::int64_t>(groups) * tpg;
            const std::int64_t cu          =
                launch.num_cu > 0 ? static_cast<std::int64_t>(launch.num_cu) : 80;
            const std::int64_t rem_256     = total_256 % cu;
            const bool split_tail          = rem_256 > 0 && 2 * rem_256 <= cu;
            const std::int64_t head_256    = split_tail ? (total_256 - rem_256) : total_256;
            const std::int64_t launch_slots =
                split_tail ? (head_256 + 2 * rem_256) : total_256;
            const std::int64_t max_i32 =
                static_cast<std::int64_t>(std::numeric_limits<ck_tile::index_t>::max());
            if(tpg <= 0 || tpg > max_i32 || total_256 <= 0 || total_256 > max_i32 ||
               launch_slots <= 0 || launch_slots > max_i32)
            {
                return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_packed_tail_device_args(
                device_args,
                groups,
                launch.num_cu,
                stream,
                static_cast<ck_tile::index_t>(tpg),
                static_cast<ck_tile::index_t>(head_256),
                static_cast<ck_tile::index_t>(total_256),
                static_cast<std::uint64_t>(launch_slots));
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wave_aligned:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
        {
            auto spec = v7_swizzle_launch::select_v7_nn_swizzle_spec(
                problem.m.extent, problem.n.extent, problem.k.extent, launch.num_cu);
            v7_swizzle_launch::V7NnSwizzleSpec override_spec{};
            if(v7_swizzle_launch::parse_v7_nn_swizzle_spec_override(
                   std::getenv("CK_TILE_GROUPED_GEMM_BF16_V7_NN_SWIZZLE_SPEC"), override_spec))
            {
                spec = override_spec;
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_wave_aligned_device_args(
                device_args,
                groups,
                launch.num_cu,
                stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem),
                v7_swizzle_launch::pack_v7_nn_swizzle_spec(spec));
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64_slc:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
        {
            auto spec = v7_swizzle_launch::select_v7_nn_wasp_swizzle_spec(
                problem.m.extent, problem.n.extent, launch.num_cu);
            v7_swizzle_launch::V7NnSwizzleSpec override_spec{};
            if(v7_swizzle_launch::parse_v7_nn_swizzle_spec_override(
                   std::getenv("CK_TILE_GROUPED_GEMM_BF16_V7_NN_SWIZZLE_SPEC"), override_spec))
            {
                spec = override_spec;
            }
            const int a_slc =
                instance_id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64_slc ? 1 : 0;
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_wasp_k64_device_args(
                device_args,
                groups,
                launch.num_cu,
                stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem),
                v7_swizzle_launch::pack_v7_nn_swizzle_spec(spec),
                a_slc);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_m01_8:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_m01_8_device_args(
                device_args,
                groups,
                launch.num_cu,
                stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_a_noslc_device_args(
                device_args, groups, launch.num_cu, stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_a_noslc_m01_8_device_args(
                device_args, groups, launch.num_cu, stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_cache_m01_5:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_cache_m01_5_device_args(
                device_args, groups, launch.num_cu, stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_cache_noslc_m01_5:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_cache_noslc_m01_5_device_args(
                device_args, groups, launch.num_cu, stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu),
                v7_uniform_launch::tiles_per_group(problem));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_xor:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_early:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_both:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_xor:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_early:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_both:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k16_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k16_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k32_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_shared:

        break;
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k16_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k16_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d5:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_a2_b3:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d4_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_a2_b3_phase:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d4_w8_phase:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k64_d2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k64_d2_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_k32_d2_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_k32_d3_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_b_reuse_d2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_b_reuse_d3:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_low_lds_n128_d2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_low_lds_n128_d2_w4:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const int variant = static_cast<int>(instance_id) - 6020;
            const int tile_n = variant >= 10 && variant <= 13 ? 256 : 128;
            const int tpg = static_cast<int>(problem.n.extent / tile_n);
            return ck_tile_hcu_grouped_gemm_bf16_nn_decode_cooperative_device_args(
                device_args, groups, stream, static_cast<std::uint64_t>(tpg) * groups, tpg,
                static_cast<int>(problem.m.extent), static_cast<int>(problem.n.extent),
                static_cast<int>(problem.k.extent), variant);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_serial:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_n64:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_n32:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const int variant = static_cast<int>(instance_id) - 6004;
            const int tile_n = variant == 3 ? 64 : variant == 4 ? 32 : 128;
            const int tpg = static_cast<int>(problem.n.extent / tile_n);
            return ck_tile_hcu_grouped_gemm_bf16_nn_decode_mainline_device_args(
                device_args, groups, stream, static_cast<std::uint64_t>(tpg) * groups, tpg,
                static_cast<int>(problem.m.extent), static_cast<int>(problem.n.extent),
                static_cast<int>(problem.k.extent), variant);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_bvector2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_bvector4:

        break;
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_depth8:

        break;
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_wave:

        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail128:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 128));
            const auto tile_slots = tiles;
            const auto tpg = static_cast<ck_tile::index_t>(tiles / groups);
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                                   problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.m.extent > 0 && (problem.m.extent % 128 == 0) &&
                                   problem.n.extent > 0 && (problem.n.extent % 128 == 0);
            if(full_tile)
            {
                if(problem.k.kind == ck_tile::GroupedGemmDimensionKind::common && problem.k.extent == 2048)
                {
                    if(problem.arch == ck_tile::GroupedGemmArch::gfx936 && groups == 8 &&
                       problem.m.extent == 256 && problem.n.extent == 1024)
                        return ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_packed_device_args(
                            device_args, groups, stream, tile_slots, tpg);
                    return ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_k_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg, 2048);
                }
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_fulltile_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg);
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 32, 128));
            const auto tile_slots = tiles;
            const auto tpg = (groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups ? static_cast<ck_tile::index_t>(tiles / groups) : 0);
            const int fk = (!problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                            problem.k.kind == ck_tile::GroupedGemmDimensionKind::common)
                               ? static_cast<int>(problem.k.extent)
                               : 0;
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_steady_k_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg, fk);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 64, 128));
            const auto tile_slots = tiles;
            const auto tpg = (groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups ? static_cast<ck_tile::index_t>(tiles / groups) : 0);
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                                   problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.m.extent == 64 &&
                                   problem.n.extent > 0 && (problem.n.extent % 128 == 0);
            const int fk = (!problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                            problem.k.kind == ck_tile::GroupedGemmDimensionKind::common)
                               ? static_cast<int>(problem.k.extent)
                               : 0;
            if(full_tile)
            {
                const auto tpg_exact = tiles / groups;
                if(problem.arch == ck_tile::GroupedGemmArch::gfx936 && groups == 32 &&
                   tpg_exact == 16 && fk == 4096)
                    return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_steady_packed_device_args(
                        device_args, groups, stream, tile_slots, tpg);
                const int ftpg = (tpg_exact == 12) ? 12 : ((tpg_exact == 8 && groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups) ? 8 : 0);
                if(problem.arch == ck_tile::GroupedGemmArch::gfx936 && ftpg == 8 && fk == 2048)
                    return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_transposed_device_args(
                        device_args, groups, stream, tile_slots, tpg);
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_tpg_device_args(
                    device_args, groups, launch.num_cu, stream, tile_slots, tpg, ftpg, fk);
            }
            if(!problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
               problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
               problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
               problem.m.extent > 0 && problem.m.extent < 64 &&
               problem.n.extent > 0 && (problem.n.extent % 128 == 0) && fk == 2048)
            {
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_tpg_device_args(
                    device_args, groups, launch.num_cu, stream, tile_slots, tpg, -1, fk);
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 256));
            const auto tile_slots = tiles;
            const auto tpg = static_cast<ck_tile::index_t>(tiles / groups);
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                                   problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.m.extent > 0 && (problem.m.extent % 128 == 0) &&
                                   problem.n.extent > 0 && (problem.n.extent % 256 == 0);
            if(full_tile)
            {
                if(problem.k.kind == ck_tile::GroupedGemmDimensionKind::common &&
                   (problem.k.extent == 768 || problem.k.extent == 1536 || problem.k.extent == 2048))
                    return ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_k_device_args(
                        device_args, groups, launch.num_cu, stream, tile_slots, tpg,
                        static_cast<int>(problem.k.extent));
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_fulltile_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg);
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 64, 128));
            const auto tile_slots = tiles;
            const auto tpg = (groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups ? static_cast<ck_tile::index_t>(tiles / groups) : 0);
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_noslc_device_args(device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(
                ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 128));
            const auto tile_slots = tiles;
            const auto tpg = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                ? static_cast<ck_tile::index_t>(tiles / groups) : 0;
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                problem.m.extent > 0 && problem.m.extent % 128 == 0 &&
                problem.n.extent > 0 && problem.n.extent % 128 == 0;
            const int fk = (!problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                            problem.k.kind == ck_tile::GroupedGemmDimensionKind::common)
                               ? static_cast<int>(problem.k.extent)
                               : 0;
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_drain_k_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg, full_tile, fk);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(
                ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 64, 128));
            const auto tile_slots = tiles;
            const auto tpg = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                ? static_cast<ck_tile::index_t>(tiles / groups) : 0;
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                problem.m.extent > 0 && problem.m.extent % 64 == 0 &&
                problem.n.extent > 0 && problem.n.extent % 128 == 0;
            const int fk = (!problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                            problem.k.kind == ck_tile::GroupedGemmDimensionKind::common)
                               ? static_cast<int>(problem.k.extent)
                               : 0;
            if(problem.arch == ck_tile::GroupedGemmArch::gfx936 && fk == 7168 &&
               (groups == 24 || groups == 48 || groups == 96) &&
               problem.m.kind == ck_tile::GroupedGemmDimensionKind::common && problem.m.extent == 1 &&
               problem.n.kind == ck_tile::GroupedGemmDimensionKind::common && problem.n.extent == 6144)
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_single_row_device_args(
                    device_args, groups, stream, tile_slots, tpg);
            if(problem.arch == ck_tile::GroupedGemmArch::gfx936 && fk == 7168 &&
               groups == 96 && problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
               problem.m.extent == 2 && problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
               problem.n.extent == 6144)
            {
                constexpr int chunk_groups = 48;
                const auto chunk_tiles = static_cast<std::uint64_t>(chunk_groups) * tpg;
                auto* args = static_cast<ck_tile::GemmTransKernelArgImpl<0>*>(device_args);
                const auto launch_chunk = [&](void* chunk_args) {
                    return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_k_device_args(
                        chunk_args, chunk_groups, launch.num_cu, stream, chunk_tiles, tpg, false, fk);
                };
                const int first = launch_chunk(args);
                if(first != 0)
                    return first;
                return launch_chunk(args + chunk_groups);
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_k_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg, full_tile, fk);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_square128:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(
                ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 128));
            const auto tile_slots = tiles;
            const auto tpg = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                ? static_cast<ck_tile::index_t>(tiles / groups) : 0;
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                                   problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.m.extent > 0 && (problem.m.extent % 128 == 0) &&
                                   problem.n.extent > 0 && (problem.n.extent % 128 == 0);
            const int fixed_k = (!problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                                 problem.k.kind == ck_tile::GroupedGemmDimensionKind::common)
                                    ? static_cast<int>(problem.k.extent)
                                    : 0;
            if(full_tile || fixed_k != 0)
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_square128_k_device_args(
                    device_args, groups, launch.num_cu, stream, tile_slots, tpg,
                    fixed_k, full_tile, 0);
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_square128_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(
                ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 128));
            const auto tile_slots = tiles;
            const auto tpg = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                ? static_cast<ck_tile::index_t>(tiles / groups) : 0;
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                                   problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.m.extent > 0 && (problem.m.extent % 128 == 0) &&
                                   problem.n.extent > 0 && (problem.n.extent % 128 == 0);
            if(full_tile)
            {
                const int fk = problem.k.kind == ck_tile::GroupedGemmDimensionKind::common
                                   ? static_cast<int>(problem.k.extent)
                                   : 0;
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_k_device_args(
                    device_args, groups, launch.num_cu, stream, tile_slots, tpg, fk);
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(
                ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 128));
            const auto tile_slots = tiles;
            const auto tpg = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                ? static_cast<ck_tile::index_t>(tiles / groups) : 0;
            const bool full_tile = !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
                                   problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
                                   problem.m.extent > 0 && (problem.m.extent % 128 == 0) &&
                                   problem.n.extent > 0 && (problem.n.extent % 128 == 0);
            if(full_tile)
            {
                const int fixed_k = problem.k.kind == ck_tile::GroupedGemmDimensionKind::common
                                        ? static_cast<int>(problem.k.extent)
                                        : 0;
                const int fixed_tpg = (problem.m.extent == 128 &&
                                       (problem.n.extent == 2048 || problem.n.extent == 1536))
                                          ? static_cast<int>(problem.n.extent / 128)
                                          : 0;
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_tpg_device_args(
                    device_args, groups, launch.num_cu, stream, tile_slots, tpg,
                    fixed_tpg, fixed_k);
            }
            if(!problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
               problem.m.kind == ck_tile::GroupedGemmDimensionKind::common &&
               problem.n.kind == ck_tile::GroupedGemmDimensionKind::common &&
               problem.k.kind == ck_tile::GroupedGemmDimensionKind::common &&
               problem.k.extent == 4096)
            {
                return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_tpg_device_args(
                    device_args, groups, launch.num_cu, stream, tile_slots, tpg, -1, 4096);
            }
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32n64:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
        {
            const auto tiles = static_cast<std::uint64_t>(
                ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 64, 64));
            const auto tile_slots = tiles;
            const auto tpg = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                ? static_cast<ck_tile::index_t>(tiles / groups) : 0;
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32n64_device_args(
                device_args, groups, launch.num_cu, stream, tile_slots, tpg);
        }
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m128:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m128_device_args(
                device_args, groups, launch.num_cu, stream,
                v7_small_m_launch::block_id_range(problem, launch.num_cu, 128),
                v7_small_m_launch::tiles_per_group(problem, 128));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m64:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 && layout == ck_tile::GroupedGemmLayout::nn)
            return ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m64_device_args(
                device_args, groups, launch.num_cu, stream,
                v7_small_m_launch::block_id_range(problem, launch.num_cu, 64),
                v7_small_m_launch::tiles_per_group(problem, 64));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::v8_bf16_tn:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
        if(dtype == ck_tile::GroupedGemmDataType::bf16 &&
           layout == ck_tile::GroupedGemmLayout::tn)
            return ck_tile_hcu_grouped_gemm_v8_bf16_tn_device_args(
                device_args,
                groups,
                launch.num_cu,
                stream,
                v7_uniform_launch::block_id_range(problem, launch.num_cu));
#endif
        break;
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_256_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_dsreadm_backward_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_default_backward_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_large_256:
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_small_128:
    case ck_tile::GroupedGemmInstanceId::v4_128_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::v4_128_full_padding:
    case ck_tile::GroupedGemmInstanceId::v4_64_nonpadding:
    case ck_tile::GroupedGemmInstanceId::v4_64_full_padding:
    case ck_tile::GroupedGemmInstanceId::v6_m32_nonpadding_mle8_family_b_gfx936:
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding:
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding_gfx936:
    case ck_tile::GroupedGemmInstanceId::v4_64_m01_4_gfx936:
        if(dtype == ck_tile::GroupedGemmDataType::fp16)
            return ck_tile_hcu_grouped_gemm_registry_fp16_device_args(
                static_cast<std::uint32_t>(instance_id),
                static_cast<std::uint32_t>(layout),
                device_args,
                groups,
                launch.num_cu,
                stream);
        if(dtype == ck_tile::GroupedGemmDataType::bf16)
            return ck_tile_hcu_grouped_gemm_registry_bf16_device_args(
                static_cast<std::uint32_t>(instance_id),
                static_cast<std::uint32_t>(layout),
                device_args,
                groups,
                launch.num_cu,
                stream);
        break;
    }
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

struct V1CandidateMetadata
{
    std::uint32_t architecture_mask = ArchGfx936 | ArchGfx938 | ArchGfx946;
    std::uint32_t data_type_mask     = DTypeFp16 | DTypeBf16;
    std::uint32_t layout_mask        = LayoutNt | LayoutNn | LayoutTn;
    std::uint32_t contract_flags     = 0;
    bool compiled                   = false;
};

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
constexpr bool HasDecodeBf16 = true;
#else
constexpr bool HasDecodeBf16 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
constexpr bool HasV7V8Bf16 = true;
#else
constexpr bool HasV7V8Bf16 = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_GFX936_PROMOTED)
constexpr bool HasGfx936Promoted = true;
#else
constexpr bool HasGfx936Promoted = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_BW_TN)
constexpr bool HasBwTn = true;
#else
constexpr bool HasBwTn = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_SMALL_M_BF16_NT)
constexpr bool HasSmallMBf16Nt = true;
#else
constexpr bool HasSmallMBf16Nt = false;
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_PREFILL_WASP)
constexpr bool HasPrefillWasp = true;
#else
constexpr bool HasPrefillWasp = false;
#endif

// Query, candidate enumeration and probing share the same instance capabilities.
constexpr V1CandidateMetadata v1_candidate_metadata(InstanceId id)
{
    switch(id)
    {
    case Bf16SplitK4Id:
    case Bf16CoopK32D4SlcBId:
    case Bf16DecodeSplitLastWaveId:
    case Bf16DecodeM32NoSlcAId:
    case InstanceId::bf16_nn_decode_coop_k16_d4:
    case InstanceId::bf16_nn_decode_coop_k16_d8:
    case InstanceId::bf16_nn_decode_coop_k32_d4:
    case InstanceId::bf16_nn_decode_coop_k32_d5:
    case InstanceId::bf16_nn_decode_coop_k32_a2_b3:
    case InstanceId::bf16_nn_decode_coop_k32_d4_w8:
    case InstanceId::bf16_nn_decode_coop_k32_a2_b3_phase:
    case InstanceId::bf16_nn_decode_coop_k32_d4_w8_phase:
    case InstanceId::bf16_nn_decode_coop_k64_d2:
    case InstanceId::bf16_nn_decode_coop_k64_d2_w8:
    case InstanceId::bf16_nn_decode_coop_n256_k32_d2_w8:
    case InstanceId::bf16_nn_decode_coop_n256_k32_d3_w8:
    case InstanceId::bf16_nn_decode_coop_n256_b_reuse_d2:
    case InstanceId::bf16_nn_decode_coop_n256_b_reuse_d3:
    case InstanceId::bf16_nn_decode_low_lds_n128_d2:
    case InstanceId::bf16_nn_decode_low_lds_n128_d2_w4:
    case InstanceId::bf16_nn_decode_mainline_d4:
    case InstanceId::bf16_nn_decode_mainline_d8:
    case InstanceId::bf16_nn_decode_mainline_serial:
    case InstanceId::bf16_nn_decode_short_n64:
    case InstanceId::bf16_nn_decode_short_n32:
        return {ArchGfx936, DTypeBf16, LayoutNn, 0, HasDecodeBf16};
    case Bf16M128N256K16W8Id:
    case InstanceId::v7_bf16_nn:
    case InstanceId::v7_bf16_nn_swizzle:
    case InstanceId::v7_bf16_nn_swizzle_noslc:
    case InstanceId::v7_bf16_nn_wasp_k64:
    case InstanceId::v7_bf16_nn_wasp_k64_slc:
    case InstanceId::v7_bf16_nn_packed_tail:
    case InstanceId::v7_bf16_nn_wave_aligned:
    case InstanceId::v7_bf16_nn_m01_8:
    case InstanceId::v7_bf16_nn_small_m128:
    case InstanceId::v7_bf16_nn_small_m64:
    case InstanceId::v7_bf16_nn_a_noslc:
    case InstanceId::v7_bf16_nn_a_noslc_m01_8:
    case InstanceId::v7_bf16_nn_small_m_drain:
    case InstanceId::v7_bf16_nn_small_m_k32:
    case InstanceId::v7_bf16_nn_small_m_square128:
    case InstanceId::v7_bf16_nn_small_m_128x64_k32:
    case InstanceId::v7_bf16_nn_small_m_128x128_k32:
    case InstanceId::v7_bf16_nn_small_m_k32n64:
    case InstanceId::v7_bf16_nn_cache_m01_5:
    case InstanceId::v7_bf16_nn_cache_noslc_m01_5:
    case InstanceId::v7_bf16_nn_tail128:
    case InstanceId::v7_bf16_nn_small_m_k32_steady:
    case InstanceId::v7_bf16_nn_small_m_k16_steady:
    case InstanceId::v7_bf16_nn_tail256:
    case InstanceId::v7_bf16_nn_small_m_noslc:
        return {ArchGfx936, DTypeBf16, LayoutNn, 0, HasV7V8Bf16};
    case InstanceId::bf16_tn_fp32_transposed_accumulate:
        return {ArchGfx936 | ArchGfx938 | ArchGfx946,
                DTypeBf16,
                LayoutTn,
                CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_FP32_TRANSPOSED_ACCUMULATE_V1,
                true};
    case InstanceId::fp16_tn_fp32_transposed_accumulate:
        return {ArchGfx936 | ArchGfx938 | ArchGfx946,
                DTypeFp16,
                LayoutTn,
                CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_FP32_TRANSPOSED_ACCUMULATE_V1,
                true};
    case InstanceId::gfx936_bf16_nt_prefill_uniform256:
    case InstanceId::gfx936_bf16_nt_prefill_wasp:
        return {ArchGfx936,
                DTypeBf16,
                LayoutNt,
                CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_PREFILL_WASP_INPUTS_V1,
                HasPrefillWasp};
    case InstanceId::gfx936_bf16_nt_small_m:
        return {ArchGfx936,
                DTypeBf16,
                LayoutNt,
                CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_SMALL_M_INPUTS_V1,
                HasSmallMBf16Nt};
    case InstanceId::bw_family_selected:
        return {ArchGfx936, DTypeFp16 | DTypeBf16, LayoutNt | LayoutNn, 0, true};
    case InstanceId::bw_family_bf16_nn_fixed_srd_lds8:
    case InstanceId::bw_family_bf16_nn_fast_vmem3:
        return {ArchGfx936, DTypeBf16, LayoutNn, 0, HasGfx936Promoted};
    case InstanceId::bw_family_blas_transposed:
    case InstanceId::bw_family_logical_k_tail:
        return {ArchGfx936 | ArchGfx938,
                DTypeBf16,
                LayoutTn,
                CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_C_TRANSPOSED_VIEW_V1,
                HasBwTn};
    case InstanceId::gfx936_v3_256_m_only_padding:
        return {ArchGfx936, DTypeFp16 | DTypeBf16, LayoutNt, 0, true};
    case InstanceId::gfx936_v3_dsreadm_backward_m_only_padding:
        return {ArchGfx936, DTypeFp16 | DTypeBf16, LayoutNn | LayoutTn, 0, true};
    case InstanceId::gfx936_v3_default_backward_m_only_padding:
        return {ArchGfx936, DTypeFp16 | DTypeBf16, LayoutNn, 0, true};
    case InstanceId::gfx938_mls_large_256:
        return {ArchGfx938, DTypeFp16 | DTypeBf16, LayoutNt | LayoutNn | LayoutTn, 0, true};
    case InstanceId::gfx938_mls_small_128:
        return {ArchGfx938, DTypeFp16 | DTypeBf16, LayoutNt, 0, true};
    case InstanceId::v4_128_m_only_padding:
    case InstanceId::v4_64_nonpadding:
    case InstanceId::v4_64_full_padding:
        return {ArchGfx936 | ArchGfx938 | ArchGfx946,
                DTypeFp16 | DTypeBf16,
                LayoutNt | LayoutNn | LayoutTn,
                0,
                true};
    case InstanceId::v3_128_m4_full_padding:
        return {ArchGfx938, DTypeFp16, LayoutNn, 0, true};
    case InstanceId::v3_128_m4_full_padding_gfx936:
    case InstanceId::v6_m32_nonpadding_mle8_family_b_gfx936:
        return {ArchGfx936, DTypeFp16, LayoutNn, 0, true};
    case InstanceId::v4_64_m01_4_gfx936:
        return {ArchGfx936, DTypeBf16, LayoutNt | LayoutNn, 0, true};
    case InstanceId::v4_128_full_padding:
        return {ArchGfx936 | ArchGfx938 | ArchGfx946,
                DTypeBf16,
                LayoutNt | LayoutNn | LayoutTn,
                0,
                true};
    case InstanceId::bf16_nn_decode_direct_main_xor:
    case InstanceId::bf16_nn_decode_direct_main_early:
    case InstanceId::bf16_nn_decode_direct_main_both:
    case InstanceId::bf16_nn_decode_direct_short_xor:
    case InstanceId::bf16_nn_decode_direct_short_early:
    case InstanceId::bf16_nn_decode_direct_short_both:
    case InstanceId::bf16_nn_decode_shared_k16_d4:
    case InstanceId::bf16_nn_decode_shared_k16_d8:
    case InstanceId::bf16_nn_decode_shared_k32_d4:
    case InstanceId::bf16_nn_decode_short_shared:
    case InstanceId::bf16_nn_decode_bvector2:
    case InstanceId::bf16_nn_decode_bvector4:
    case InstanceId::bf16_nn_decode_depth8:
    case InstanceId::bf16_nn_decode_wave:
        return {ArchGfx936, DTypeBf16, LayoutNn, 0, false};
    case InstanceId::v8_bf16_tn:
        return {ArchGfx936, DTypeBf16, LayoutTn, 0, HasV7V8Bf16};
    case InstanceId::none:
    default: return {};
    }
}

std::int32_t probe_v1_support(const ck_tile::GroupedGemmProblem& problem,
                              ck_tile::GroupedGemmInstanceId id)
{
    if(!ck_tile::is_valid_grouped_gemm_problem(problem))
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    const auto metadata = v1_candidate_metadata(id);
    if(find_bf16_candidate(id) == nullptr || !metadata.compiled)
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;

    const std::uint32_t arch_bit =
        problem.arch == ck_tile::GroupedGemmArch::gfx936 ? ArchGfx936
        : problem.arch == ck_tile::GroupedGemmArch::gfx938 ? ArchGfx938
        : problem.arch == ck_tile::GroupedGemmArch::gfx946 ? ArchGfx946
                                                           : 0u;
    if((arch_bit & metadata.architecture_mask) == 0)
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_ARCH_V1;

    const std::uint32_t dtype_bit =
        problem.data_type == ck_tile::GroupedGemmDataType::fp16 ? DTypeFp16 : DTypeBf16;
    const std::uint32_t layout_bit =
        problem.layout == ck_tile::GroupedGemmLayout::nt ? LayoutNt
        : problem.layout == ck_tile::GroupedGemmLayout::nn ? LayoutNn
                                                           : LayoutTn;
    if((dtype_bit & metadata.data_type_mask) == 0 || (layout_bit & metadata.layout_mask) == 0)
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;

    const bool wants_fp32_tacc =
        (metadata.contract_flags &
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_FP32_TRANSPOSED_ACCUMULATE_V1) != 0;
    if(problem.fp32_transposed_accumulate != wants_fp32_tacc)
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;

    const bool common_m = problem.m.kind == ck_tile::GroupedGemmDimensionKind::common;
    const bool common_k = problem.k.kind == ck_tile::GroupedGemmDimensionKind::common;
    const bool has_var_k = !common_k;
    const auto m = problem.m.extent;
    const auto n = problem.n.extent;
    const auto k = problem.k.extent;
    const auto g = problem.group_count;
    constexpr auto i32_max = std::int64_t{std::numeric_limits<std::int32_t>::max()};
    const bool i32_span =
        common_k && !problem.group_lengths_are_ragged && !problem.may_have_empty_groups &&
        k <= 1073741823 && m <= i32_max / (2 * k) && n <= i32_max / (2 * k);

    if(id == ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_small_m)
    {
        return ck_tile::is_grouped_gemm_small_m_compatible(problem)
                   ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                   : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    if(id == ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_wasp ||
       id == ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_uniform256)
    {
        const bool base_wasp =
            problem.wasp_inputs_are_compatible && !problem.group_lengths_are_ragged &&
            !problem.may_have_empty_groups && common_m && common_k &&
            m >= 2048 && n % 256 == 0 && k >= 64 && k % 64 == 0 &&
            m <= i32_max / 2 / k && n <= i32_max / 2 / k && m <= i32_max / n &&
            (1 + (m - 1) / 256) <= i32_max / (n / 256) / g;
        if(!base_wasp)
            return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
        if(id == ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_uniform256 &&
           (g > 65535 || m % 256 != 0))
            return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
    }

    if(id == Bf16SplitK4Id)
    {
        const bool ok = common_m && !has_var_k && !problem.group_lengths_are_ragged &&
                        !problem.may_have_empty_groups && g <= 1024 &&
                        m >= 1 && m <= 64 && n >= 128 && n <= 8192 && n % 64 == 0 &&
                        k >= 256 && k <= 8192 && k % 32 == 0 && n <= i32_max / (2 * k);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    if(id == Bf16DecodeSplitLastWaveId || id == Bf16DecodeM32NoSlcAId)
    {
        const bool ok = common_m && !has_var_k && !problem.group_lengths_are_ragged &&
                        !problem.may_have_empty_groups && n == 1024 && k == 2048 &&
                        ((id == Bf16DecodeSplitLastWaveId && m == 128) ||
                         (id == Bf16DecodeM32NoSlcAId && m == 32));
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    if(id == Bf16CoopK32D4SlcBId)
    {
        const bool ok = common_m && !has_var_k && !problem.group_lengths_are_ragged &&
                        !problem.may_have_empty_groups && g <= 1024 &&
                        m >= 1 && m <= 64 && n >= 128 && n <= 8192 && n % 128 == 0 &&
                        k >= 256 && k <= 8192 && k % 32 == 0 && n <= i32_max / (2 * k);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    if(id == Bf16M128N256K16W8Id)
    {
        const bool ok = common_m && i32_span && g <= ck_tile::kGroupedGemmV7NnMaxGroups &&
                        m <= 128 && n % 256 == 0 && k >= 64 && k <= 8192 && k % 16 == 0 &&
                        ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 256) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }

    switch(id)
    {
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn:
    {
        const bool ok = !has_var_k && !problem.may_have_empty_groups &&
                        g <= ck_tile::kGroupedGemmV7NnMaxGroups &&
                        k >= 64 && k % 16 == 0 && n % 256 == 0 &&
                        ck_tile::grouped_gemm_v7_tile_bound(problem) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v8_bf16_tn:
    {
        const bool ok = !has_var_k && !problem.may_have_empty_groups &&
                        g <= ck_tile::kGroupedGemmV8TnMaxGroups &&
                        k >= 64 && k % 16 == 0 && n % 256 == 0 &&
                        ck_tile::grouped_gemm_v7_tile_bound(problem) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_m01_8:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_cache_m01_5:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_cache_noslc_m01_5:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_swizzle:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wave_aligned:
    {
        const bool ok = common_m && i32_span && g <= ck_tile::kGroupedGemmV7NnMaxGroups &&
                        k >= 64 && k % 16 == 0 && n % 256 == 0 &&
                        ck_tile::grouped_gemm_v7_tile_bound(problem) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_packed_tail:
    {
        const std::int64_t tpg = ((m + 255) / 256) * (n / 256);
        const bool ok = common_m && i32_span && g <= ck_tile::kGroupedGemmV7NnMaxGroups &&
                        k >= 64 && k % 16 == 0 && n % 256 == 0 &&
                        tpg > 0 && tpg <= i32_max && g * tpg <= ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64_slc:
    {
        const bool ok = common_m && i32_span && g <= ck_tile::kGroupedGemmV7NnMaxGroups &&
                        k >= 128 && k % 64 == 0 && n % 256 == 0 &&
                        ck_tile::grouped_gemm_v7_tile_bound(problem) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m128:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m64:
    {
        const std::int32_t tn =
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m128 ? 128 : 64;
        const bool ok = common_m && !has_var_k && !problem.group_lengths_are_ragged &&
                        !problem.may_have_empty_groups &&
                        g <= ck_tile::kGroupedGemmV7NnMaxGroups && m <= 256 &&
                        k >= 64 && k <= 4096 && k % 16 == 0 && n % tn == 0 &&
                        ck_tile::grouped_gemm_v7_small_m_tile_bound(problem, tn) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail128:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256:
    {
        const std::int32_t tn =
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256 ? 256 : 128;
        const bool ok = common_m && i32_span && g <= ck_tile::kGroupedGemmV7NnMaxGroups &&
                        m <= 256 && k >= 64 && k <= 4096 && k % 16 == 0 &&
                        n >= tn && n % 8 == 0 &&
                        ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, tn) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_square128:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32n64:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32:
    {
        const bool k32 =
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32 ||
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32n64 ||
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady ||
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32 ||
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32;
        const bool m64_cap =
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady ||
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady ||
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc;
        const std::int32_t exp_m =
            (id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain ||
             id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_square128 ||
             id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32 ||
             id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32)
                ? 128
                : (id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady ? 32 : 64);
        const std::int32_t exp_n =
            id == ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32n64 ? 64 : 128;
        const bool ok = common_m && i32_span && g <= ck_tile::kGroupedGemmV7NnMaxGroups &&
                        m <= (m64_cap ? 64 : 256) &&
                        k >= (k32 ? 128 : 64) && k <= 8192 &&
                        k % (k32 ? 32 : 16) == 0 && n % exp_n == 0 &&
                        ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, exp_m, exp_n) <=
                            ck_tile::kGroupedGemmV7MaxTiles;
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_serial:
    {
        const bool ok = common_m && !has_var_k && !problem.group_lengths_are_ragged &&
                        !problem.may_have_empty_groups && g <= 1024 &&
                        m <= 64 && n >= 1024 && n <= 4096 && n % 128 == 0 &&
                        k >= 2048 && k <= 8192 && k % 128 == 0 && n <= i32_max / (2 * k);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_n64:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_n32:
    {
        const bool ok = common_m && !has_var_k && !problem.group_lengths_are_ragged &&
                        !problem.may_have_empty_groups && g <= 32 &&
                        m <= 64 && n >= 128 && n <= 4096 && n % 128 == 0 &&
                        k >= 64 && k < 2048 && k % 32 == 0 && n <= i32_max / (2 * k);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k16_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k16_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d5:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_a2_b3:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d4_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_a2_b3_phase:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k32_d4_w8_phase:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k64_d2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_k64_d2_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_k32_d2_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_k32_d3_w8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_b_reuse_d2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_coop_n256_b_reuse_d3:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_low_lds_n128_d2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_low_lds_n128_d2_w4:
    {
        const int variant = static_cast<int>(id) - 6020;
        const std::int32_t tn = (variant >= 10 && variant <= 13) ? 256 : 128;
        const bool min_m17 = (variant == 5 || variant == 7 || variant == 9);
        const bool ok = common_m && !has_var_k && !problem.group_lengths_are_ragged &&
                        !problem.may_have_empty_groups && g <= 1024 &&
                        m >= (min_m17 ? 17 : 1) && m <= 64 &&
                        n >= 1024 && n <= 4096 && n % tn == 0 &&
                        k >= 2048 && k <= 8192 && k % 128 == 0 && n <= i32_max / (2 * k);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::bw_family_selected:
    case ck_tile::GroupedGemmInstanceId::bw_family_bf16_nn_fixed_srd_lds8:
    case ck_tile::GroupedGemmInstanceId::bw_family_bf16_nn_fast_vmem3:
    case ck_tile::GroupedGemmInstanceId::bw_family_blas_transposed:
    {
        const bool ok = (n % 256 == 0 && k % 64 == 0);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::bw_family_logical_k_tail:
    {
        const bool ok = (n % 256 == 0 && k >= 64 && k % 8 == 0);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_256_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_dsreadm_backward_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_default_backward_m_only_padding:
    {
        const bool ok = (n % 256 == 0 && k % 64 == 0);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v4_128_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::v4_64_m01_4_gfx936:
    {
        const bool ok = (n % 128 == 0 && k % 64 == 0);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v4_64_nonpadding:
    {
        const bool ok = (n % 128 == 0);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::v6_m32_nonpadding_mle8_family_b_gfx936:
    {
        const bool ok = (m <= 32 && n % 32 == 0 && k % 16 == 0);
        return ok ? CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1
                  : CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_large_256:
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_small_128:
    case ck_tile::GroupedGemmInstanceId::v4_128_full_padding:
    case ck_tile::GroupedGemmInstanceId::v4_64_full_padding:
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding:
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding_gfx936:
    case ck_tile::GroupedGemmInstanceId::bf16_tn_fp32_transposed_accumulate:
    case ck_tile::GroupedGemmInstanceId::fp16_tn_fp32_transposed_accumulate:
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
    case ck_tile::GroupedGemmInstanceId::none:
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_small_m:
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_wasp:
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_uniform256:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_depth8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_wave:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_bvector2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_bvector4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k16_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k16_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k32_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_shared:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_xor:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_early:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_both:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_xor:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_early:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_both:
    default:
        return CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }
}

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_select_device_args_v1(
    const ck_tile_hcu_grouped_gemm_problem_v1* source,
    ck_tile_hcu_grouped_gemm_selection_v1* output)
{
    try
    {
        ck_tile::GroupedGemmProblem problem;
        ck_tile::GroupedGemmSelectorPolicy policy;
        int status = convert_problem(source, problem, policy);
        if(status != 0)
            return status;
        const auto selected = select_default_device_args_candidate(problem, policy);
        if(!selected.supported())
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
        return write_selection(problem, selected, output);
    }
    catch(...)
    {
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_run_device_args_v1(
    const ck_tile_hcu_grouped_gemm_problem_v1* source,
    const ck_tile_hcu_grouped_gemm_launch_v1* launch,
    ck_tile_hcu_grouped_gemm_selection_v1* output)
{
    try
    {
        int status = validate_versioned_header(launch);
        if(status != 0)
            return status;
        if(launch->device_args == nullptr || !all_zero(launch->reserved, 4))
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;

        ck_tile::GroupedGemmProblem problem;
        ck_tile::GroupedGemmSelectorPolicy policy;
        status = convert_problem(source, problem, policy);
        if(status != 0)
            return status;
        const auto selected = select_default_device_args_candidate(problem, policy);
        if(!selected.supported())
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
        if(launch->expected_instance_id != 0 &&
           launch->expected_instance_id != static_cast<std::uint32_t>(selected.instance_id))
        {
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1;
        }
        if(launch->num_cu != 0 && requires_default_num_cu(selected.instance_id))
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
        if(output != nullptr)
        {
            status = write_selection(problem, selected, output);
            if(status != 0)
                return status;
        }
        return dispatch_registry_candidate(problem, selected.instance_id, *launch);
    }
    catch(...)
    {
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
    }
}

extern "C" const char* ck_tile_hcu_grouped_gemm_instance_name_v1(
    std::uint32_t instance_id)
{
    const auto* candidate = find_bf16_candidate(
        static_cast<ck_tile::GroupedGemmInstanceId>(instance_id));
    return candidate == nullptr ? nullptr : candidate->canonical_suffix.data();
}

extern "C" int ck_tile_hcu_grouped_gemm_query_instance_v1(
    std::uint32_t instance_id,
    ck_tile_hcu_grouped_gemm_candidate_info_v1* output)
{
    try
    {
        int status = validate_versioned_header(output);
        if(status != 0)
            return status;
        const auto id = static_cast<ck_tile::GroupedGemmInstanceId>(instance_id);
        const auto* candidate = find_bf16_candidate(id);
        if(candidate == nullptr)
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;

        const auto metadata = v1_candidate_metadata(id);
        const std::uint32_t output_size = output->struct_size;
        *output                         = {};
        output->struct_size             = output_size;
        output->abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
        output->instance_id = instance_id;
        output->family      = static_cast<std::int32_t>(candidate->family);
        output->architecture_mask = metadata.architecture_mask;
        output->data_type_mask    = metadata.data_type_mask;
        output->layout_mask       = metadata.layout_mask;
        output->contract_flags    = metadata.contract_flags;
        copy_name(output->canonical_name, candidate->canonical_suffix);
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    catch(...)
    {
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_list_candidates_v1(
    std::uint32_t* instance_ids, std::size_t capacity, std::size_t* count)
{
    try
    {
        if(count == nullptr || (capacity > 0 && instance_ids == nullptr))
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
        std::size_t total = 0;
        auto emit = [&](ck_tile::GroupedGemmInstanceId id) {
            if(!v1_candidate_metadata(id).compiled)
                return;
            if(instance_ids != nullptr && total < capacity)
                instance_ids[total] = static_cast<std::uint32_t>(id);
            ++total;
        };
        for(const auto& candidate : ck_tile::grouped_gemm_candidate_registry)
            emit(candidate.id);
        emit(Bf16SplitK4Id);
        emit(Bf16CoopK32D4SlcBId);
        emit(Bf16M128N256K16W8Id);
        emit(Bf16DecodeSplitLastWaveId);
        emit(Bf16DecodeM32NoSlcAId);
        *count = total;
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    catch(...)
    {
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_probe_instance_v1(
    const ck_tile_hcu_grouped_gemm_problem_v1* source,
    std::uint32_t instance_id,
    ck_tile_hcu_grouped_gemm_candidate_probe_v1* probe)
{
    try
    {
        int status = validate_versioned_header(probe);
        if(status != 0)
            return status;
        if(source == nullptr)
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;

        const std::uint32_t probe_size = probe->struct_size;
        *probe = {};
        probe->struct_size = probe_size;
        probe->abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
        probe->instance_id = instance_id;
        probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;

        const auto id = static_cast<ck_tile::GroupedGemmInstanceId>(instance_id);
        const auto* candidate = find_bf16_candidate(id);
        const auto metadata   = v1_candidate_metadata(id);
        const bool compiled = candidate != nullptr && metadata.compiled;
        if(compiled)
        {
            probe->family = static_cast<std::int32_t>(candidate->family);
            probe->architecture_mask = metadata.architecture_mask;
            probe->data_type_mask    = metadata.data_type_mask;
            probe->layout_mask       = metadata.layout_mask;
            probe->contract_flags    = metadata.contract_flags;
            copy_name(probe->canonical_name, candidate->canonical_suffix);
        }

        ck_tile::GroupedGemmProblem problem;
        ck_tile::GroupedGemmSelectorPolicy policy;
        status = convert_problem(source, problem, policy);
        if(status == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1 ||
           status == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1)
        {
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_INVALID_ARGUMENT_V1;
            return status;
        }
        if(status == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1)
        {
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_INVALID_ARGUMENT_V1;
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
        }
        if(status == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1)
        {
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_ARCH_V1;
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
        }
        if(status != 0 || !compiled)
        {
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
        }

        probe->support_status = probe_v1_support(problem, id);
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
    }
    catch(...)
    {
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_run_instance_v1(
    const ck_tile_hcu_grouped_gemm_problem_v1* source,
    std::uint32_t instance_id,
    const ck_tile_hcu_grouped_gemm_launch_v1* launch,
    ck_tile_hcu_grouped_gemm_selection_v1* output)
{
    try
    {
        int status = validate_versioned_header(launch);
        if(status != 0)
            return status;
        if(launch->device_args == nullptr || !all_zero(launch->reserved, 4))
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;

        ck_tile::GroupedGemmProblem problem;
        ck_tile::GroupedGemmSelectorPolicy policy;
        status = convert_problem(source, problem, policy);
        if(status != 0)
            return status;

        const auto id = static_cast<ck_tile::GroupedGemmInstanceId>(instance_id);
        const std::int32_t support = probe_v1_support(problem, id);
        if(support == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_ARCH_V1)
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1;
        if(support != CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1)
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;

        if(launch->expected_instance_id != 0 &&
           launch->expected_instance_id != instance_id)
        {
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1;
        }
        if(launch->num_cu != 0 && requires_default_num_cu(id))
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
        if(output != nullptr)
        {
            const ck_tile::GroupedGemmSelection forced{
                id, static_cast<ck_tile::GroupedGemmSelectionReason>(0)};
            status = write_selection(problem, forced, output);
            if(status != 0)
                return status;
        }
        return dispatch_registry_candidate(problem, id, *launch);
    }
    catch(...)
    {
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
    }
}
