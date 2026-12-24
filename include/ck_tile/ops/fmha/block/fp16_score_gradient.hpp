// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile::fmha_half {

// Rounding O can change dot(O,dO) by roughly u * sum(abs(O*dO)).
// A dominant key can collect this error across many queries even for
// moderate Q. Also revisit rows where a single channel accounts for at
// least half of the magnitude. Its rounding error can dominate D even
// when the dot is neither close to zero nor a sum of like signs.
template <typename T>
CK_TILE_DEVICE bool revisit_dot(float dot, float magnitude, float peak, float q_peak, float scale)
{
    constexpr float epsilon = std::is_same_v<T, fp16_t> ? 0x1p-10f : 0x1p-7f;
    const float value = __builtin_fabsf(dot);
    const bool sensitive = magnitude > 0.f &&
                           (peak >= 0.5f * magnitude ||
                            value >= (1.f - epsilon) * magnitude || value == 0.f ||
                            (magnitude >= 8.f && value <= epsilon * magnitude));
    return sensitive || peak >= 4.f || magnitude >= 64.f ||
           magnitude * q_peak * __builtin_fabsf(scale) >= 8.f;
}

// Split unscaled dS by magnitude, without letting an outlier set the scale
// for a whole tile. The first product carries small gradients. Each additional
// product covers another 24 exponent bits, with its smallest nonzero operand
// near 2^-8 (still normal in FP16). Two extra products cover |dS| up to 2^52,
// well above two dot products of 128 finite FP16 pairs. Apply the attention
// scale and inverted dropout only after the FP32 reductions.
struct Fp16ScoreGradient
{
    static constexpr float scale = 0x1p12f;
    static constexpr float step  = 0x1p24f;

    CK_TILE_DEVICE static float pack(float x, bool& overflow)
    {
        const bool large = __builtin_fabsf(x) > 65504.f;
        overflow |= large;
        return large ? 0.f : x;
    }

    // x has already been multiplied by scale. Exclude every value that
    // contributed to an earlier product, even in a mixed-magnitude row.
    CK_TILE_DEVICE static float next(float x, float divisor, bool& overflow)
    {
        const float y = x / divisor;
        return pack(__builtin_fabsf(y) > 65504.f / step ? y : 0.f, overflow);
    }
};

} // namespace ck_tile::fmha_half
