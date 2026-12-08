// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"
#include <cstdint>

namespace ck_tile {
namespace group_gemm_bf16_bits {

constexpr uint32_t DiscardedBits          = 16U;
constexpr uint32_t RoundToNearestEvenBias = 0x7fffU;
constexpr uint32_t Fp32MagnitudeMask      = 0x7fffffffU;
constexpr uint32_t Fp32Infinity           = 0x7f800000U;
constexpr uint32_t Fp32HighHalfMask       = 0xffff0000U;
constexpr uint32_t Fp32QuietNanBit        = 0x00400000U;
constexpr uint32_t Bf16QuietNanBit        = 0x40U;

} // namespace group_gemm_bf16_bits

// Inline-asm RNE rounding returning shifted-unaligned 32-bit value (caller reads >> 16).
CK_TILE_DEVICE uint32_t f32_to_bf16_bits_rne_asm(float value)
{
    const uint32_t bits = bit_cast<uint32_t>(value);
#if defined(__gfx936__)
    uint32_t lsb, rounded;
    asm volatile("v_bfe_u32 %[lsb], %[bits], 16, 1\n\t"
                 "v_add3_u32 %[rounded], %[bits], %[bias], %[lsb]"
                 : [lsb] "=&v"(lsb), [rounded] "=&v"(rounded)
                 : [bits] "v"(bits), [bias] "s"(group_gemm_bf16_bits::RoundToNearestEvenBias));
    return rounded;
#else
    return bits + group_gemm_bf16_bits::RoundToNearestEvenBias + ((bits >> 16) & 1U);
#endif
}

CK_TILE_DEVICE uint16_t f32_to_bf16_rne(float value)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    const uint32_t bits    = bit_cast<uint32_t>(value);
    const uint32_t rounded = bits + group_gemm_bf16_bits::RoundToNearestEvenBias + ((bits >> 16) & 1U);
    return static_cast<uint16_t>(rounded >> group_gemm_bf16_bits::DiscardedBits);
#else
    return bit_cast<uint16_t>(type_convert<bf16_t>(value));
#endif
}

CK_TILE_DEVICE uint16_t f32_to_bf16_rne_safe(float value)
{
    const uint32_t bits = bit_cast<uint32_t>(value);
    if((bits & group_gemm_bf16_bits::Fp32MagnitudeMask) > group_gemm_bf16_bits::Fp32Infinity)
        return static_cast<uint16_t>((bits >> group_gemm_bf16_bits::DiscardedBits) |
                                     group_gemm_bf16_bits::Bf16QuietNanBit);
    return static_cast<uint16_t>(f32_to_bf16_bits_rne_asm(value) >>
                                 group_gemm_bf16_bits::DiscardedBits);
}

CK_TILE_DEVICE uint32_t f32x2_to_bf16x2_rne(float v0, float v1)
{
    return static_cast<uint32_t>(f32_to_bf16_rne(v0)) |
           (static_cast<uint32_t>(f32_to_bf16_rne(v1)) << 16U);
}

} // namespace ck_tile
