// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Header-only pure host/device tile-swizzle bijection and operator-property policy for 7040..7041.
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

#include <cstdint>

namespace v7_swizzle_launch {

struct V7NnSwizzleSpec
{
    std::int32_t m01;
    std::int32_t n01;
    std::int32_t absorb_rem;
};

struct V7NnTileCoord
{
    std::int32_t m;
    std::int32_t n;
};

constexpr std::uint32_t pack_v7_nn_swizzle_spec(V7NnSwizzleSpec spec)
{
    const std::uint32_t m = static_cast<std::uint32_t>(spec.m01 > 0 ? spec.m01 : 1) & 0x3ffu;
    const std::uint32_t n = static_cast<std::uint32_t>(spec.n01 > 0 ? spec.n01 : 1) & 0x3ffu;
    const std::uint32_t a =
        static_cast<std::uint32_t>(spec.absorb_rem > 0 ? spec.absorb_rem : 0) & 0x3ffu;
    return m | (n << 10) | (a << 20);
}

constexpr V7NnSwizzleSpec unpack_v7_nn_swizzle_spec(std::uint32_t packed)
{
    return {
        static_cast<std::int32_t>(packed & 0x3ffu),
        static_cast<std::int32_t>((packed >> 10) & 0x3ffu),
        static_cast<std::int32_t>((packed >> 20) & 0x3ffu),
    };
}

// Total bijection mapping tile_id in [0, M0 * N0) -> {iM, iN} in [0, M0) x [0, N0).
// First partitions columns into blocks of width n01 (absorbing small trailing N remainders <=
// absorb_rem into the last full column block), then partitions rows within each column block into
// column-major strips of height m01 (absorbing small trailing M remainders <= absorb_rem into the
// last full M-strip so no M0%m01==1 tail row exists).
#if defined(CK_TILE_HOST_DEVICE)
CK_TILE_HOST_DEVICE
#elif defined(__HIP__)
__host__ __device__
#endif
constexpr V7NnTileCoord map_tile_2d_swizzle(std::int32_t tile_id,
                                            std::int32_t M0,
                                            std::int32_t N0,
                                            std::int32_t m01,
                                            std::int32_t n01,
                                            std::int32_t absorb_rem)
{
    if(M0 <= 1)
    {
        return {0, tile_id};
    }
    if(N0 <= 1)
    {
        return {tile_id, 0};
    }

    const std::int32_t n_blk         = (n01 <= 0 || n01 >= N0) ? N0 : n01;
    const std::int32_t n_full        = N0 / n_blk;
    const std::int32_t n_rem         = N0 - n_full * n_blk;
    const bool merge_n               = (absorb_rem > 0 && n_rem > 0 && n_rem <= absorb_rem);
    const std::int32_t full_n_blocks = merge_n ? (n_full - 1) : n_full;
    const std::int32_t col_blk_tiles = M0 * n_blk;
    const std::int32_t split_n_tiles = full_n_blocks * col_blk_tiles;

    std::int32_t local_2d = 0;
    std::int32_t n_base   = 0;
    std::int32_t n_cur    = N0;
    if(tile_id < split_n_tiles)
    {
        const std::int32_t col_blk_idx = tile_id / col_blk_tiles;
        local_2d                       = tile_id - col_blk_idx * col_blk_tiles;
        n_base                         = col_blk_idx * n_blk;
        n_cur                          = n_blk;
    }
    else
    {
        local_2d = tile_id - split_n_tiles;
        n_base   = full_n_blocks * n_blk;
        n_cur    = N0 - n_base;
    }

    const std::int32_t m_blk         = (m01 <= 0 || m01 >= M0) ? M0 : m01;
    const std::int32_t m_full        = M0 / m_blk;
    const std::int32_t m_rem         = M0 - m_full * m_blk;
    const bool merge_m               = (absorb_rem > 0 && m_rem > 0 && m_rem <= absorb_rem);
    const std::int32_t full_m_strips = merge_m ? (m_full - 1) : m_full;
    const std::int32_t strip_tiles   = m_blk * n_cur;
    const std::int32_t split_m_tiles = full_m_strips * strip_tiles;

    std::int32_t in_strip = 0;
    std::int32_t m_base   = 0;
    std::int32_t m_cur    = M0;
    if(local_2d < split_m_tiles)
    {
        const std::int32_t strip_idx = local_2d / strip_tiles;
        in_strip                     = local_2d - strip_idx * strip_tiles;
        m_base                       = strip_idx * m_blk;
        m_cur                        = m_blk;
    }
    else
    {
        in_strip = local_2d - split_m_tiles;
        m_base   = full_m_strips * m_blk;
        m_cur    = M0 - m_base;
    }

    const std::int32_t n_off = in_strip / m_cur;
    const std::int32_t m_off = in_strip - n_off * m_cur;
    return {m_base + m_off, n_base + n_off};
}

// Compute runtime (m01, n01, absorb_rem) solely from operator dimensions (m, n, k) and hardware CU
// count (num_cu, 80 on gfx936). Never reads shape IDs or model names.
constexpr V7NnSwizzleSpec select_v7_nn_swizzle_spec(std::int64_t m,
                                                    std::int64_t n,
                                                    std::int64_t k,
                                                    std::uint32_t num_cu = 80)
{
    const std::int32_t M0 = static_cast<std::int32_t>((m + 255) / 256);
    const std::int32_t N0 = static_cast<std::int32_t>((n + 255) / 256);
    const std::int32_t cu = static_cast<std::int32_t>(num_cu > 0 ? num_cu : 80);
    const bool no_slc     = ck_tile::grouped_gemm_v7_nn_swizzle_uses_noslc(m, n, k);

    if(!no_slc)
    {
        if(M0 >= 64 && N0 >= 12 && k >= 1536)
        {
            return {2, N0, 1};
        }
        return {1, N0, 0};
    }

    if(k <= 4096)
    {
        if(N0 <= 20 || M0 <= 8)
        {
            const std::int32_t wave_m = cu / 16 > 0 ? cu / 16 : 5;
            return {wave_m, N0, 1};
        }
        for(const std::int32_t d : {8, 10, 9, 7, 6})
        {
            if(M0 % d == 0)
            {
                return {d, N0, 1};
            }
        }
        return {8, N0, 2};
    }

    if(N0 >= 24)
    {
        if(M0 >= 16 && M0 < 32 && N0 % 8 == 0)
        {
            return {10, 8, 2};
        }
        if(M0 >= 16)
        {
            for(const std::int32_t d : {16, 12, 10, 8})
            {
                if(M0 % d == 0)
                {
                    return {d, N0, 2};
                }
            }
            return {16, N0, 3};
        }
        return {8, N0, 1};
    }

    if(k >= 8192)
    {
        return {8, N0, 1};
    }

    if(k <= 6144 && M0 >= 64 && N0 == 16)
    {
        return {2, N0, 1};
    }

    if(N0 > 0 && cu % N0 == 0)
    {
        const std::int32_t w = cu / N0;
        if(w > 1 && M0 % w == 1 && M0 % 8 == 0)
        {
            return {8, N0, 1};
        }
        return {w > 0 ? w : 1, N0, 1};
    }

    return {8, N0, 1};
}

// Compute runtime (m01, n01, absorb_rem) for DepthU=64 768-thread warp-specialized BF16 NN
// (7050/7051) solely from operator tile counts (M0, N0) and hardware CU count (num_cu).
constexpr V7NnSwizzleSpec select_v7_nn_wasp_swizzle_spec(std::int64_t m,
                                                         std::int64_t n,
                                                         std::uint32_t num_cu = 80)
{
    const std::int32_t M0    = static_cast<std::int32_t>((m + 255) / 256);
    const std::int32_t N0    = static_cast<std::int32_t>((n + 255) / 256);
    const std::int32_t cu    = static_cast<std::int32_t>(num_cu > 0 ? num_cu : 80);
    const std::int32_t wave5 = cu >= 16 ? cu / 16 : 5;
    std::int32_t n01         = N0 > 0 ? N0 : 1;
    if(N0 > 16)
    {
        if(N0 % 16 == 0)
            n01 = 16;
        else if(N0 % 14 == 0)
            n01 = 14;
        else if(N0 % 12 == 0)
            n01 = 12;
        else
            n01 = 16;
    }
    if(N0 > 16 && M0 >= 16 && (M0 % 4) == 0 && (M0 % wave5) != 0)
    {
        return {4, n01, 0};
    }
    return {wave5, n01, 0};
}

// Parse optional zero-rebuild micro-screening spec override "m01,n01,absorb".
// Returns true and writes `out` only on strict valid syntax; ignores nullptr / "" / "auto".
inline bool parse_v7_nn_swizzle_spec_override(const char* env_val, V7NnSwizzleSpec& out)
{
    if(env_val == nullptr || env_val[0] == '\0')
    {
        return false;
    }
    int vals[3]  = {0, 0, 0};
    int part     = 0;
    bool has_dig = false;
    for(const char* p = env_val; *p != '\0'; ++p)
    {
        if(*p == ',')
        {
            if(!has_dig || part >= 2)
            {
                return false;
            }
            ++part;
            has_dig = false;
            continue;
        }
        if(*p < '0' || *p > '9')
        {
            return false;
        }
        has_dig    = true;
        vals[part] = vals[part] * 10 + (*p - '0');
        if(vals[part] > 1023)
        {
            return false;
        }
    }
    if(part != 2 || !has_dig)
    {
        return false;
    }
    if(vals[0] < 1 || vals[0] > 256 || vals[1] < 1 || vals[1] > 256 || vals[2] < 0 ||
       vals[2] > 32)
    {
        return false;
    }
    out = {vals[0], vals[1], vals[2]};
    return true;
}

} // namespace v7_swizzle_launch
