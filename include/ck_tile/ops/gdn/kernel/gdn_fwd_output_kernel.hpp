// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gdn/pipeline/gdn_fwd_output_pipeline.hpp"
#include <stdexcept>

#define CK_TILE_GDN_OUTPUT_HEAD_FIRST 1

namespace gdn {

template <typename DataType,
          ck_tile::index_t GroupSize = 1,
          ck_tile::index_t ValueSplit = 1,
          bool PreshuffledH = false,
          bool TwoRows = false,
          bool PairedEpilogue = false,
          bool HeadFirst = false>
struct GdnOutputTiledMmacFwdKernel
{
    using Problem =
        GdnOutputFwdProblem<DataType, GroupSize, ValueSplit, PreshuffledH, TwoRows, PairedEpilogue,
                            HeadFirst>;
    using Pipeline = GdnOutputFwdPipeline<Problem>;
    using Kargs    = typename Problem::Kargs;

    static constexpr ck_tile::index_t kRowTile   = Problem::kRowTile;
    static constexpr ck_tile::index_t kValueTile = Problem::kValueTile;
    static constexpr ck_tile::index_t kBlockSize = Problem::kBlockSize;
    static constexpr ck_tile::index_t kChunkSize = Problem::kChunkSize;
    static constexpr ck_tile::index_t kValueSplit = Problem::kValueSplit;

    CK_TILE_HOST static constexpr dim3 GridSize(const Kargs& args)
    {
        const auto groups = args.num_value_heads / GroupSize;
        if(args.num_chunks <= 0 || args.num_qk_heads <= 0 || args.num_value_heads <= 0 ||
           args.num_value_heads % GroupSize != 0 || groups % args.num_qk_heads != 0)
            throw std::invalid_argument("GDN output requires positive chunks and whole groups per Q head");

        if constexpr(HeadFirst)
            return dim3(groups, args.num_chunks, kValueSplit);
        constexpr auto tiles_per_chunk = Problem::kUseTwoRows ? 1 : kChunkSize / kRowTile;
        return dim3(static_cast<unsigned int>(args.num_chunks) * tiles_per_chunk,
                    groups,
                    kValueSplit);
    }

    CK_TILE_DEVICE void operator()(Kargs args) const { Pipeline{}(args); }
};

} // namespace gdn
