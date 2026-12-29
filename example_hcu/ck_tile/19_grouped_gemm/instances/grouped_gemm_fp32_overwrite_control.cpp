// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "grouped_gemm_fp32_accumulate_launch.hpp"

// Match the gfx936/gfx938 DSReadM FP32 launch with the old-output load compiled out.
extern "C" int ck_grouped_gemm_fp32_write_benchmark(
    int dtype, void* args, int groups, std::uint32_t num_cu, hipStream_t stream)
{
    if(dtype == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1)
        return grouped_gemm_fp32_dsreadm<ck_tile::bf16_t, false>(args, groups, num_cu, stream);
    return grouped_gemm_fp32_dsreadm<ck_tile::half_t, false>(args, groups, num_cu, stream);
}
