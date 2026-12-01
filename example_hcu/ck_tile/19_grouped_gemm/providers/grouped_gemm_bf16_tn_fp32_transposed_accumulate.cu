// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "instances/grouped_gemm_impl.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"

namespace {

struct GemmConfigBf16TnFp32Accumulate : GemmConfigComputeV3_2<ck_tile::bf16_t>
{
    static constexpr bool kPadM      = true;
    static constexpr bool kPadN      = true;
    static constexpr bool kPadK      = true;
    static constexpr bool InplaceAdd = true;
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_bf16_tn_fp32_transposed_accumulate_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Col = ck_tile::tensor_layout::gemm::ColumnMajor;
    // The caller builds B^T*A descriptors on its stream. Both the accumulator
    // and the stored output are FP32; beta=1 is fused into the final C shuffle.
    grouped_gemm_tileloop<GemmConfigBf16TnFp32Accumulate,
                          Col,
                          Row,
                          Row,
                          ck_tile::bf16_t,
                          ck_tile::bf16_t,
                          float,
                          float>(
        ck_tile::stream_config{stream}, group_count, device_args, {}, false, num_cu);
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
}
