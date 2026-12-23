// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile::fmha_fp32 {

// Match the general pipeline: in TF32, feed unscaled dS to the MMAC and
// scale dQ/dK after accumulation. This also keeps scale out of the quadratic
// inner loop. Preserve the original FP32 order of operations.
template <bool UseTF32>
CK_TILE_DEVICE float ds_weight(float p, float dp, float scale)
{
    return (UseTF32 ? p : scale * p) * dp;
}

template <bool UseTF32>
CK_TILE_DEVICE float qk_gradient(float grad, float scale)
{
    return UseTF32 ? grad * scale : grad;
}

// Common fixed-length tensor views for the two independent-output kernels.
struct BackwardArgs
{
    template <typename T>
    struct Matrix
    {
        T* ptr;
        int row, head, batch;

        CK_TILE_DEVICE T* data(int h) const
        {
            return ptr + static_cast<size_t>(blockIdx.z) * batch + static_cast<size_t>(h) * head;
        }
    };

    Matrix<const float> q, k, v, dout, lse, delta;
    Matrix<float> dq, dk, dv;
    int sq, sk, ratio;
    float scale;
    ck_tile::SimplifiedGenericAttentionMask<true> mask;

    template <typename Arguments>
    static BackwardArgs make(const Arguments& a)
    {
        const auto type = static_cast<GenericAttentionMaskEnum>(a.mask_type);
        const bool none = type == GenericAttentionMaskEnum::NO_MASK;
        return {
            {static_cast<const float*>(a.q_ptr), a.stride_q, a.nhead_stride_q, a.batch_stride_q},
            {static_cast<const float*>(a.k_ptr), a.stride_k, a.nhead_stride_k, a.batch_stride_k},
            {static_cast<const float*>(a.v_ptr), a.stride_v, a.nhead_stride_v, a.batch_stride_v},
            {static_cast<const float*>(a.do_ptr), a.stride_do, a.nhead_stride_do, a.batch_stride_do},
            {static_cast<const float*>(a.lse_ptr), 1, a.nhead_stride_lsed, a.batch_stride_lsed},
            {static_cast<const float*>(a.d_ptr), 1, a.nhead_stride_lsed, a.batch_stride_lsed},
            {static_cast<float*>(a.dq_ptr), a.stride_dq, a.nhead_stride_dq, a.batch_stride_dq},
            {static_cast<float*>(a.dk_ptr), a.stride_dk, a.nhead_stride_dk, a.batch_stride_dk},
            {static_cast<float*>(a.dv_ptr), a.stride_dv, a.nhead_stride_dv, a.batch_stride_dv},
            a.seqlen_q, a.seqlen_k, a.nhead_q / a.nhead_k, a.scale,
            ck_tile::make_generic_attention_mask_from_lr_window<
                ck_tile::SimplifiedGenericAttentionMask<true>>(
                none ? -1 : a.window_size_left, none ? -1 : a.window_size_right,
                a.seqlen_q, a.seqlen_k, type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT)};
    }
};

} // namespace ck_tile::fmha_fp32
