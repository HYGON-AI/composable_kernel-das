// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

namespace ck_tile {

// Common extents in elements. An empty shape leaves scheduling to the
// per-group device descriptors.
struct GroupedGemmWaspShape
{
    int m = 0, n = 0, k = 0;
};

// Packet sizes and coordinates are in output tiles.
struct GroupedGemmWaspTraversal
{
    int group_m = 0;
    int group_n = 0;
    bool m_fast = false;
    bool snake  = false;

    struct Coordinate
    {
        int m, n;
    };

    // Split slow-axis strips into fast-axis packets. Both edge sizes use the
    // actual remaining extent, so partial packets consume no extra block IDs.
#if defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr Coordinate tile_at(int id, int mt, int nt) const
    {
        const int fast        = m_fast ? mt : nt;
        const int slow        = m_fast ? nt : mt;
        const int fast_width  = m_fast ? group_m : group_n;
        const int slow_height = m_fast ? group_n : group_m;
        const int slow_base   = (id / fast / slow_height) * slow_height;
        const int height      = slow - slow_base < slow_height ? slow - slow_base : slow_height;
        const int in_strip    = id - slow_base * fast;
        const int packet      = in_strip / height / fast_width;
        const int fast_base   = packet * fast_width;
        const int width       = fast - fast_base < fast_width ? fast - fast_base : fast_width;
        const int local       = in_strip - fast_base * height;
        const int f           = fast_base + local % width;
        const int row         = local / width;
        const int s           = slow_base + (snake && (packet & 1) ? height - 1 - row : row);
        return m_fast ? Coordinate{f, s} : Coordinate{s, f};
    }
};

// Both launches use the full 256x256 parent grid. first_parent is global
// across GEMMs; m_tiles and n_tiles are the extents of one GEMM in that grid.
struct GroupedGemmWaspTileRange
{
    int first_parent, m_tiles, n_tiles;
    struct Origin
    {
        int group, row, col;
    };

    // The full-tile split uses N-major parents with no packet lookup.
    template <int Tile>
#if defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr Origin linear_origin(int block) const
    {
        static_assert(Tile == 128 || Tile == 256);
        constexpr int axis   = 256 / Tile;
        const int parent     = first_parent + block / (axis * axis);
        const int part       = block % (axis * axis);
        const int row        = parent / n_tiles;
        return {row / m_tiles,
                (row % m_tiles) * 256 + (part / axis) * Tile,
                (parent % n_tiles) * 256 + (part % axis) * Tile};
    }

    template <int Tile>
#if defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr Origin origin(int block, GroupedGemmWaspTraversal traversal) const
    {
        static_assert(Tile == 128 || Tile == 256);
        constexpr int axis      = 256 / Tile;
        constexpr int pieces    = axis * axis;
        const int parent        = first_parent + block / pieces;
        const int part          = block % pieces;
        const int per_group     = m_tiles * n_tiles;
        int tile                = parent % per_group;
#if defined(CK_TILE_GROUPED_GEMM_WASP_REVERSE_CTA_ORDER)
        tile = per_group - 1 - tile;
#endif
        const auto position = traversal.tile_at(tile, m_tiles, n_tiles);
        return {parent / per_group,
                position.m * 256 + (part / axis) * Tile,
                position.n * 256 + (part % axis) * Tile};
    }
};

// Keep the single dispatch when a full round cannot be launched, or when
// the four quadrants would need more than one final round on the stream's CUs.
constexpr int grouped_gemm_wasp_main_tiles(int tiles, int cus)
{
    if(cus <= 0 || tiles < cus)
        return tiles;
    const int remaining = tiles % cus;
    return remaining <= cus / 4 ? tiles - remaining : tiles;
}

} // namespace ck_tile
