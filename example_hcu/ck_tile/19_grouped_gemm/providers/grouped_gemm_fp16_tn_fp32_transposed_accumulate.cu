// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "instances/grouped_gemm_fp32_accumulate_launch.hpp"

extern "C" int ck_tile_hcu_grouped_gemm_fp16_tn_fp32_transposed_accumulate_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream)
{
    return launch_grouped_gemm_fp32_accumulate<ck_tile::half_t>(
        device_args, group_count, num_cu, stream);
}
