// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY)
#include "../grouped_gemm_device_args_provider.hpp"

extern "C" int ck_tile_hcu_grouped_gemm_registry_bf16_tn_device_args(
    std::uint32_t instance_id,
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream)
{
    return grouped_gemm_device_args_detail::launch_registry_candidate_layout<
        ck_tile::bf16_t,
        ck_tile::GroupedGemmLayout::tn>(
        static_cast<ck_tile::GroupedGemmInstanceId>(instance_id),
        device_args,
        group_count,
        num_cu,
        stream);
}
#endif
