// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"

namespace {

using Bf16 = ck_tile::bf16_t;
using Row = ck_tile::tensor_layout::gemm::RowMajor;
using GroupArg = ck_tile::UniversalGemmKernelArgs<1, 1, 0>;
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <typename Config>
using Shape = ck_tile::TileGemmShape<
    ck_tile::sequence<Config::M_Tile, Config::N_Tile, Config::K_Tile>,
    ck_tile::sequence<Config::M_Warp, Config::N_Warp, Config::K_Warp>,
    ck_tile::sequence<Config::M_Warp_Tile, Config::N_Warp_Tile, Config::K_Warp_Tile>>;

template <typename Config>
using Traits = ck_tile::TileGemmUniversalTraits<
    Config::kPadM, Config::kPadN, Config::kPadK, Config::DoubleSmemBuffer, Row, Row, Row,
    Config::TransposeC, false, false, 1, false, false,
    Config::SupportsFastRowMajorB, Config::SupportsFastColumnMajorA>;

template <typename Config>
using Problem = ck_tile::UniversalGemmPipelineProblem<
    Bf16, Bf16, float, Shape<Config>, Traits<Config>, Config::Scheduler, true,
    ck_tile::TailNumber::Full, ck_tile::null_type, ck_tile::null_type, false, 2, 2>;

CK_TILE_DEVICE ck_tile::V7UniformTileParams tile_params(const GroupArg& arg, int row, int col)
{
    ck_tile::V7UniformTileParams p{};
    p.a_ptr = arg.as_ptr[0];
    p.b_ptr = arg.bs_ptr[0];
    p.d_ptr = arg.e_ptr;
    p.m = arg.M;
    p.n = arg.N;
    p.k = arg.K;
    p.a_stride = arg.stride_As[0];
    p.b_stride = arg.stride_Bs[0];
    p.d_stride = arg.stride_E;
    p.m_start = row;
    p.n_start = col;
    return p;
}

using HeadPipeline = ck_tile::GemmPipelineV7M128K32<
    Problem<GemmConfigV7SmallExperiment<5>>, 128, false, 0, 0, 64>;
using TailPipeline = ck_tile::GemmPipelineV7SmallMK32Pgr4<
    Problem<GemmConfigV7SmallExperiment<1>>, 128, false, 64>;

struct SplitLastWave
{
    static constexpr int kBlockSize = HeadPipeline::BlockSize;
    static constexpr int kColumnsPerTile = HeadPipeline::G::kBlockN;
    static constexpr int kLdsBytes =
        HeadPipeline::G::kLdsBytes > TailPipeline::G::kLdsBytes
            ? HeadPipeline::G::kLdsBytes : TailPipeline::G::kLdsBytes;
    static_assert(HeadPipeline::BlockSize == TailPipeline::BlockSize);
    static_assert(HeadPipeline::G::kBlockM == 2 * TailPipeline::G::kBlockM);
    static_assert(kColumnsPerTile == TailPipeline::G::kBlockN);

    template <typename Pipeline>
    CK_TILE_DEVICE static void run(const ck_tile::V7UniformTileParams& p)
    {
        typename Pipeline::AccTile acc;
        Pipeline::run_tile(p, acc, nullptr);
        ck_tile::GroupedGemmV7SmallMStoreEpilogue<
            Bf16, typename Pipeline::AccTile, typename Pipeline::G, true>::store_tile(p, acc, nullptr);
    }

    template <typename TilesPerGroup>
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args,
                                   TilesPerGroup tiles_per_group,
                                   int head_tiles) const
    {
        const int block = ck_tile::get_block_1d_id();
        // Full waves use one CTA per 128x128 tile. The last wave has two
        // CTAs per tile, each computing a different half of M.
        const bool head = block < head_tiles;
        const int tail_block = block - head_tiles;
        const int tile = head ? block : head_tiles + tail_block / 2;
        const int group = tile / tiles_per_group;
        const int col = (tile % tiles_per_group) * kColumnsPerTile;
        const auto* descriptors = reinterpret_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(
            ck_tile::cast_pointer_to_generic_address_space(args));
        if(head)
            run<HeadPipeline>(tile_params(descriptors[group].group_karg, 0, col));
        else
            run<TailPipeline>(tile_params(descriptors[group].group_karg,
                                          (tail_block % 2) * TailPipeline::G::kBlockM,
                                          col));
    }
};

struct CoopFullM32W8
{
    using Geometry = ck_tile::decode_nn_cooperative::Geometry<2, 32, 4, 8>;
    static constexpr int kBlockSize = 512;
    static constexpr int kMinOccupancy = 1;
    static constexpr int kLdsBytes = Geometry::LdsBytes;

    CK_TILE_DEVICE static void run_tile(const GroupArg& arg, int tile, int)
    {
        const ck_tile::decode_nn_mainline::Params p{
            static_cast<const uint16_t*>(arg.as_ptr[0]),
            static_cast<const uint16_t*>(arg.bs_ptr[0]),
            static_cast<uint16_t*>(arg.e_ptr),
            32, arg.N, arg.K, arg.stride_As[0], arg.stride_Bs[0], arg.stride_E, tile * 128};
        ck_tile::decode_nn_cooperative::run<2, 32, 4, false, false, 8, false, 64, 2048, 1024>(p);
    }
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_split_last_wave_device_args(
    void* args, int groups, hipStream_t stream, int tiles_per_group, int cu)
{
    if(args == nullptr || groups <= 0 || tiles_per_group <= 0 || cu <= 0)
        return -1;
    const int total = groups * tiles_per_group;
    const int tail = total % cu;
    const auto launch = [&](auto divisor) {
        const auto kernel = ck_tile::make_kernel<SplitLastWave::kBlockSize, 1>(
            SplitLastWave{}, dim3(static_cast<unsigned>(total + tail)),
            dim3(SplitLastWave::kBlockSize), SplitLastWave::kLdsBytes,
            ck_tile::cast_pointer_to_constant_address_space(args), divisor, total - tail);
        ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    };
    if(tiles_per_group == 8)
        launch(ck_tile::number<8>{});
    else
        launch(tiles_per_group);
    return 0;
}

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_m32_w8_device_args(
    void* args, int groups, hipStream_t stream)
{
    if(args == nullptr || groups <= 0)
        return -1;
    constexpr int tiles_per_group = 8;
    return ck_tile::launch_bf16_nn_decode_grid<CoopFullM32W8, tiles_per_group>(
        args, groups, stream, static_cast<uint64_t>(groups) * tiles_per_group, tiles_per_group);
}
