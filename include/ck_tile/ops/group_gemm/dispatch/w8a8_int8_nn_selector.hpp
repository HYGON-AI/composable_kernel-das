// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"

namespace ck_tile {

// Simplified general rule-based dispatch selector for scaled INT8 NN -> BF16/FP16 on gfx936.
inline Int8NNInstanceId select_int8_nn_instance(int g, int m, int n, int k)
{
    using Id = Int8NNInstanceId;

    // 1. Unaligned N or K (general alignment check)
    if(n % 128 != 0 || k % 64 != 0)
    {
        if(m >= 128)
            return Id::matrix_128_pad_8wave;
        if(n % 128 != 0 && m <= 32)
            return m <= 16 ? Id::wave16_n64 : Id::wave32_vector_a;
        return Id::matrix_64_pad;
    }

    // 2. Prefill & Mid-range Tier: M >= 128
    if(m >= 256)
    {
        if(m < 512 && k <= 768)
            return Id::matrix_128x128;
        if(m == 256 && k == 2048 && g * n <= 8192)
            return Id::matrix_128x256;
        if(k >= 4096)
            return Id::prefill_n_band;
        if(k == 1536)
            return Id::prefill_slc_a;
        return Id::prefill_ring;
    }
    if(m >= 128)
        return k <= 1536 ? Id::matrix_128x128 : Id::matrix_128x256;

    // 3. Decode Tier: M < 128
    if(m <= 8)
    {
        if(n >= 4096 && k >= 4096)
            return (k == 4096 && m <= 4) ? Id::decode32_bk64_no_priority : Id::decode_bk64;
        if(g >= 32 && n == 4096 && k >= 1536)
            return Id::decode64_bk64_two_slots_no_priority;
        if(k <= 1536 || (n == 4096 && k == 2048) || (k == 2048 && n <= 1536 && g <= 16))
            return Id::wave16_n128_three_slots_slc_b;
        return Id::decode32_bk64_no_priority;
    }
    if(m <= 16)
    {
        if(k == 2048 && n <= 1536)
            return g <= 8 ? Id::wave32_n64_slc_b
                          : (g >= 32 ? Id::decode32_bk64_no_priority : Id::wave16_n128_aligned_slc_b);
        return k >= 1024 ? Id::decode32_bk64_no_priority : Id::wave16_n128_aligned_slc_b;
    }
    if(m == 32)
    {
        if(n <= 2048 && (k == 512 || (k <= 768 && g >= 8)))
            return Id::wave32_n128_vector_a_first;
        if(k == 2048 && n <= 1536 && g <= 8)
            return Id::wave32_pair_scale_reverse_n;
        if(k <= 768 || (k == 2048 && n <= 1536) || (n >= 3072 && k >= 1024))
            return Id::decode32_bk64_no_priority;
        return Id::decode_bk64;
    }
    if(m == 64 && n >= 3072 && k >= 1024)
        return Id::decode_bk64_vector_store;
    if(m == 64 && n <= 256 && k <= 512)
        return Id::decode64_bk64_two_slots_no_priority;
    return Id::decode_bk64;
}

} // namespace ck_tile
