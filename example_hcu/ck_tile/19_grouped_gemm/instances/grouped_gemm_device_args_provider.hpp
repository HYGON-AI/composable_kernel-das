// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "grouped_gemm_impl.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

namespace grouped_gemm_device_args_detail {

using Row = ck_tile::tensor_layout::gemm::RowMajor;
using Col = ck_tile::tensor_layout::gemm::ColumnMajor;

template <typename PrecType>
struct RegistryV3WarpRakedMOnlyTail
    : GemmConfigComputeV3RegPrefetch256W16Group8Aligned<PrecType>
{
    static constexpr bool kPadM = true;
};

template <typename PrecType>
struct RegistryV4M4M01_4MOnlyTail : GemmConfigComputeV4SquareM4M01_4<PrecType>
{
    static constexpr bool kPadM = true;
};

template <typename Config,
          typename PrecType,
          typename ALayout,
          typename BLayout,
          ck_tile::GroupedGemmMFilter MFilter = ck_tile::GroupedGemmMFilter::All,
          ck_tile::index_t MFilterAlign = 0,
          typename PipelineTraits = PipelineTypeTraits<Config::Pipeline>>
int launch_one(void* device_args,
               int group_count,
               std::uint32_t num_cu,
               hipStream_t stream)
{
    grouped_gemm_tileloop<Config,
                          ALayout,
                          BLayout,
                          Row,
                          PrecType,
                           PrecType,
                           float,
                           PrecType,
                           0,
                           MFilter,
                           MFilterAlign,
                           PipelineTraits>(ck_tile::stream_config{stream},
                                   group_count,
                                   device_args,
                                   {},
                                   false,
                                   num_cu);
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
}

template <typename Config,
          typename PrecType,
          ck_tile::GroupedGemmMFilter MFilter = ck_tile::GroupedGemmMFilter::All,
          ck_tile::index_t MFilterAlign       = 0>
int launch_layout(ck_tile::GroupedGemmLayout layout,
                  void* device_args,
                  int group_count,
                  std::uint32_t num_cu,
                  hipStream_t stream)
{
    if(layout == ck_tile::GroupedGemmLayout::nt)
        return launch_one<Config, PrecType, Row, Col, MFilter, MFilterAlign>(
            device_args, group_count, num_cu, stream);
    if(layout == ck_tile::GroupedGemmLayout::nn)
        return launch_one<Config, PrecType, Row, Row, MFilter, MFilterAlign>(
            device_args, group_count, num_cu, stream);
    if(layout == ck_tile::GroupedGemmLayout::tn)
        return launch_one<Config, PrecType, Col, Row, MFilter, MFilterAlign>(
            device_args, group_count, num_cu, stream);
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

template <typename AlignedConfig,
          typename TailConfig,
          typename PrecType,
          typename ALayout,
          typename BLayout>
int launch_m_only_hybrid_one(void* device_args,
                             int group_count,
                             std::uint32_t num_cu,
                             hipStream_t stream)
{
    // Partition groups by the aligned tile, not the tail tile. Instance 2001
    // pairs DSReadM 256 with a V4 128 padded tail; filtering the tail on 128
    // drops M=1920/2176 (128-mod-256) from both kernels.
    constexpr ck_tile::index_t align = AlignedConfig::M_Tile;
    int status = launch_one<AlignedConfig,
                             PrecType,
                             ALayout,
                             BLayout,
                             ck_tile::GroupedGemmMFilter::Aligned,
                             align>(
        device_args, group_count, num_cu, stream);
    if(status != 0)
        return status;
    return launch_one<TailConfig,
                       PrecType,
                       ALayout,
                       BLayout,
                       ck_tile::GroupedGemmMFilter::Unaligned,
                       align>(
        device_args, group_count, num_cu, stream);
}

template <typename AlignedConfig,
          typename TailConfig,
          typename PrecType>
int launch_m_only_hybrid(ck_tile::GroupedGemmLayout layout,
                         void* device_args,
                         int group_count,
                         std::uint32_t num_cu,
                         hipStream_t stream)
{
    if(layout == ck_tile::GroupedGemmLayout::nt)
        return launch_m_only_hybrid_one<
            AlignedConfig, TailConfig, PrecType, Row, Col>(
            device_args, group_count, num_cu, stream);
    if(layout == ck_tile::GroupedGemmLayout::nn)
        return launch_m_only_hybrid_one<
            AlignedConfig, TailConfig, PrecType, Row, Row>(
            device_args, group_count, num_cu, stream);
    if(layout == ck_tile::GroupedGemmLayout::tn)
        return launch_m_only_hybrid_one<
            AlignedConfig, TailConfig, PrecType, Col, Row>(
            device_args, group_count, num_cu, stream);
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

template <typename Config,
          typename PrecType,
          ck_tile::GroupedGemmLayout TargetLayout,
          ck_tile::GroupedGemmMFilter MFilter = ck_tile::GroupedGemmMFilter::All,
          ck_tile::index_t MFilterAlign       = 0>
int launch_layout_only(void* device_args,
                       int group_count,
                       std::uint32_t num_cu,
                       hipStream_t stream)
{
    if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nt)
        return launch_one<Config, PrecType, Row, Col, MFilter, MFilterAlign>(
            device_args, group_count, num_cu, stream);
    else if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nn)
        return launch_one<Config, PrecType, Row, Row, MFilter, MFilterAlign>(
            device_args, group_count, num_cu, stream);
    else if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::tn)
        return launch_one<Config, PrecType, Col, Row, MFilter, MFilterAlign>(
            device_args, group_count, num_cu, stream);
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

template <typename AlignedConfig,
          typename TailConfig,
          typename PrecType,
          ck_tile::GroupedGemmLayout TargetLayout>
int launch_m_only_hybrid_only(void* device_args,
                              int group_count,
                              std::uint32_t num_cu,
                              hipStream_t stream)
{
    if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nt)
        return launch_m_only_hybrid_one<AlignedConfig, TailConfig, PrecType, Row, Col>(
            device_args, group_count, num_cu, stream);
    else if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nn)
        return launch_m_only_hybrid_one<AlignedConfig, TailConfig, PrecType, Row, Row>(
            device_args, group_count, num_cu, stream);
    else if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::tn)
        return launch_m_only_hybrid_one<AlignedConfig, TailConfig, PrecType, Col, Row>(
            device_args, group_count, num_cu, stream);
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

template <typename PrecType, ck_tile::GroupedGemmLayout TargetLayout>
int launch_registry_candidate_layout(ck_tile::GroupedGemmInstanceId instance_id,
                                     void* device_args,
                                     int group_count,
                                     std::uint32_t num_cu,
                                     hipStream_t stream)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wswitch-enum"
    switch(instance_id)
    {
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX936)
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_256_m_only_padding:
        if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nt)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3RegPrefetch256W16Group8Aligned<PrecType>,
                RegistryV3WarpRakedMOnlyTail<PrecType>,
                PrecType,
                Row,
                Col>(device_args, group_count, num_cu, stream);
        break;
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_dsreadm_backward_m_only_padding:
        if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nn)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3DsreadmStage256W8<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType,
                Row,
                Row>(device_args, group_count, num_cu, stream);
        if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::tn)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3DsreadmStage256W8<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType,
                Col,
                Row>(device_args, group_count, num_cu, stream);
        break;
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_default_backward_m_only_padding:
        if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nn)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3RegPrefetch256W16Group8DefaultPolicyAllLayouts<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType,
                Row,
                Row>(device_args, group_count, num_cu, stream);
        break;
#endif
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX938)
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_large_256:
        return launch_layout_only<GemmConfigMls256<PrecType>, PrecType, TargetLayout>(
            device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_small_128:
        if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nt)
            return launch_one<GemmConfigMls<PrecType>, PrecType, Row, Col>(
                device_args, group_count, num_cu, stream);
        break;
#endif
    case ck_tile::GroupedGemmInstanceId::v4_128_m_only_padding:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX936)
        if constexpr(TargetLayout != ck_tile::GroupedGemmLayout::nn)
            return launch_m_only_hybrid_only<
                GemmConfigComputeV4SquareM4M01_4<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType,
                TargetLayout>(device_args, group_count, num_cu, stream);
        else
#endif
        return launch_m_only_hybrid_only<GemmConfigComputeV4SquareM4<PrecType>,
                                         GemmConfigComputeV4SquareM4MOnlyPad<PrecType>,
                                         PrecType,
                                         TargetLayout>(
            device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::v4_128_full_padding:
        if constexpr(std::is_same_v<PrecType, ck_tile::bf16_t>)
        {
            return launch_layout_only<GemmConfigComputeV4SquareWideMpad<PrecType>,
                                      PrecType,
                                      TargetLayout>(device_args, group_count, num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::v4_64_nonpadding:
        return launch_layout_only<GemmConfigComputeV4<PrecType>, PrecType, TargetLayout>(
            device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::v4_64_full_padding:
        return launch_layout_only<GemmConfigComputeV4Mpad<PrecType>, PrecType, TargetLayout>(
            device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::v4_64_m01_4_gfx936:
        if constexpr(std::is_same_v<PrecType, ck_tile::bf16_t>)
        {
            if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nt ||
                         TargetLayout == ck_tile::GroupedGemmLayout::nn)
                return launch_layout_only<GemmConfigComputeV4M01_4Gfx936<PrecType>,
                                          PrecType,
                                          TargetLayout>(
                    device_args, group_count, num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::v6_m32_nonpadding_mle8_family_b_gfx936:
        if constexpr(std::is_same_v<PrecType, ck_tile::half_t>)
        {
            if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nn)
                return launch_layout_only<GemmConfigComputeV6FamilyBM32Mle8Gfx936<PrecType>,
                                          PrecType,
                                          TargetLayout>(
                    device_args, group_count, num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding:
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding_gfx936:
        if constexpr(std::is_same_v<PrecType, ck_tile::half_t>)
        {
            if constexpr(TargetLayout == ck_tile::GroupedGemmLayout::nn)
                return launch_layout_only<GemmConfigComputeV3SquareM4Mpad<PrecType>,
                                          PrecType,
                                          TargetLayout>(
                    device_args, group_count, num_cu, stream);
        }
        break;
    default: break;
    }
#pragma clang diagnostic pop
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

template <typename PrecType>
int launch_registry_candidate(ck_tile::GroupedGemmInstanceId instance_id,
                              ck_tile::GroupedGemmLayout layout,
                              void* device_args,
                              int group_count,
                              std::uint32_t num_cu,
                              hipStream_t stream)
{
    // 这里只按 stable InstanceId 调用编译期已经生成的 kernel 模板：
    // - GFX936 宏只开放 V3/DSReadM 与对应 V4 hybrid；
    // - GFX938 宏只开放 MLS 与通用 V4；
    // - dtype 由 PrecType、layout 由 NT/NN/TN 分支固定。
    // selector 未选中的 ID 或 layout 组合返回 unsupported；这里不会在运行时
    // 实例化新的 C++ template。
    switch(instance_id)
    {
    case ck_tile::GroupedGemmInstanceId::none:
    case ck_tile::GroupedGemmInstanceId::bw_family_selected:
    case ck_tile::GroupedGemmInstanceId::bw_family_bf16_nn_fixed_srd_lds8:
    case ck_tile::GroupedGemmInstanceId::bw_family_bf16_nn_fast_vmem3:
    case ck_tile::GroupedGemmInstanceId::bw_family_blas_transposed:
    case ck_tile::GroupedGemmInstanceId::bw_family_logical_k_tail:
    // The FP32 beta=1 entry has its own output type and provider.
    case ck_tile::GroupedGemmInstanceId::bf16_tn_fp32_transposed_accumulate:
    case ck_tile::GroupedGemmInstanceId::fp16_tn_fp32_transposed_accumulate:
    // The v7 instances (5000/5001) are not registry candidates: they are
    // dispatched by grouped_gemm_device_args.cpp straight to their device-args
    // entries (see dispatch_registry_candidate), so reaching this switch with
    // one of them is a caller error and falls through to unsupported.
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn:
    case ck_tile::GroupedGemmInstanceId::v8_bf16_tn:
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_uniform256:
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_prefill_wasp:
    case ck_tile::GroupedGemmInstanceId::gfx936_bf16_nt_small_m:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_m01_8:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m128:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m64:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_drain:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_square128:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32n64:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_cache_m01_5:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_cache_noslc_m01_5:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail128:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k32_steady:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_tail256:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_noslc:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_swizzle:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wasp_k64_slc:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_packed_tail:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_wave_aligned:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x64_k32:
    case ck_tile::GroupedGemmInstanceId::v7_bf16_nn_small_m_128x128_k32:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_depth8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_xor:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_early:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_main_both:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_xor:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_early:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_direct_short_both:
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
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k16_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k16_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_shared_k32_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_shared:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_d4:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_d8:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_mainline_serial:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_n64:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_short_n32:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_wave:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_bvector2:
    case ck_tile::GroupedGemmInstanceId::bf16_nn_decode_bvector4: break;
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX936)
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_256_m_only_padding:
        if(layout == ck_tile::GroupedGemmLayout::nt)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3RegPrefetch256W16Group8Aligned<PrecType>,
                RegistryV3WarpRakedMOnlyTail<PrecType>,
                PrecType,
                Row,
                Col>(device_args, group_count, num_cu, stream);
        break;
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_dsreadm_backward_m_only_padding:
        if(layout == ck_tile::GroupedGemmLayout::nn)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3DsreadmStage256W8<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType,
                Row,
                Row>(device_args, group_count, num_cu, stream);
        if(layout == ck_tile::GroupedGemmLayout::tn)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3DsreadmStage256W8<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType,
                Col,
                Row>(device_args, group_count, num_cu, stream);
        break;
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_default_backward_m_only_padding:
        if(layout == ck_tile::GroupedGemmLayout::nn)
            return launch_m_only_hybrid_one<
                GemmConfigComputeV3RegPrefetch256W16Group8DefaultPolicyAllLayouts<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType,
                Row,
                Row>(device_args, group_count, num_cu, stream);
        break;
#else
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_256_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_dsreadm_backward_m_only_padding:
    case ck_tile::GroupedGemmInstanceId::gfx936_v3_default_backward_m_only_padding: break;
#endif
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX938)
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_large_256:
        return launch_layout<GemmConfigMls256<PrecType>, PrecType>(
            layout, device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_small_128:
        if(layout == ck_tile::GroupedGemmLayout::nt)
            return launch_one<GemmConfigMls<PrecType>, PrecType, Row, Col>(
                device_args, group_count, num_cu, stream);
        break;
#else
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_large_256:
    case ck_tile::GroupedGemmInstanceId::gfx938_mls_small_128: break;
#endif
    case ck_tile::GroupedGemmInstanceId::v4_128_m_only_padding:
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX936)
        if(layout != ck_tile::GroupedGemmLayout::nn)
            return launch_m_only_hybrid<
                GemmConfigComputeV4SquareM4M01_4<PrecType>,
                RegistryV4M4M01_4MOnlyTail<PrecType>,
                PrecType>(layout, device_args, group_count, num_cu, stream);
#endif
        return launch_m_only_hybrid<GemmConfigComputeV4SquareM4<PrecType>,
                                    GemmConfigComputeV4SquareM4MOnlyPad<PrecType>,
                                    PrecType>(
            layout, device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::v4_128_full_padding:
        if constexpr(std::is_same_v<PrecType, ck_tile::bf16_t>)
        {
            return launch_layout<GemmConfigComputeV4SquareWideMpad<PrecType>,
                                 PrecType>(layout, device_args, group_count, num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::v4_64_nonpadding:
        return launch_layout<GemmConfigComputeV4<PrecType>, PrecType>(
            layout, device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::v4_64_full_padding:
        return launch_layout<GemmConfigComputeV4Mpad<PrecType>, PrecType>(
            layout, device_args, group_count, num_cu, stream);
    case ck_tile::GroupedGemmInstanceId::v4_64_m01_4_gfx936:
        if constexpr(std::is_same_v<PrecType, ck_tile::bf16_t>)
        {
            if(layout == ck_tile::GroupedGemmLayout::nt ||
               layout == ck_tile::GroupedGemmLayout::nn)
                return launch_layout<GemmConfigComputeV4M01_4Gfx936<PrecType>,
                                     PrecType>(
                    layout, device_args, group_count, num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::v6_m32_nonpadding_mle8_family_b_gfx936:
        if constexpr(std::is_same_v<PrecType, ck_tile::half_t>)
        {
            if(layout == ck_tile::GroupedGemmLayout::nn)
                return launch_layout<GemmConfigComputeV6FamilyBM32Mle8Gfx936<PrecType>,
                                     PrecType>(
                    layout, device_args, group_count, num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding:
        if constexpr(std::is_same_v<PrecType, ck_tile::half_t>)
        {
            if(layout == ck_tile::GroupedGemmLayout::nn)
                return launch_layout<GemmConfigComputeV3SquareM4Mpad<PrecType>, PrecType>(
                    layout, device_args, group_count, num_cu, stream);
        }
        break;
    case ck_tile::GroupedGemmInstanceId::v3_128_m4_full_padding_gfx936:
        if constexpr(std::is_same_v<PrecType, ck_tile::half_t>)
        {
            if(layout == ck_tile::GroupedGemmLayout::nn)
                return launch_layout<GemmConfigComputeV3SquareM4Mpad<PrecType>, PrecType>(
                    layout, device_args, group_count, num_cu, stream);
        }
        break;
    default: break;
    }
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
}

} // namespace grouped_gemm_device_args_detail
