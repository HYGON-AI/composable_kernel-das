// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_uniform_launch.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_small_m_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_small_m_k32_decode.hpp"

#include "ck_tile/ops/group_gemm/epilogue/w16a16_nn_decode_packed_epilogue.hpp"

template <ck_tile::index_t TileN>
struct GemmConfigV7SmallM : GemmConfigV7NnBf16
{
    static constexpr ck_tile::index_t M_Tile = 64, N_Tile = TileN;
    static constexpr ck_tile::index_t M_Warp = 2, N_Warp = 2;
    static constexpr int kBlockPerCu = 2;
};

struct GemmConfigV7SmallCache : GemmConfigV7SmallM<128>
{
    template <typename Problem>
    using ExperimentPipeline = ck_tile::GemmPipelineV7SmallM<Problem, 128, false>;
};

template <int Kind, int FixedStages = 0, int FixedLda = 0, int FixedLdb = 0, int Waves = 4, bool EarlyB = false, int NumStages = 2, bool SlcB = false, bool NarrowM = false>
struct GemmConfigV7SmallExperiment : GemmConfigV7SmallM<128>
{
    static constexpr ck_tile::index_t M_Tile = (Kind == 0 || Kind == 2 || Kind == 4 || Kind == 5 || Kind == 6) ? 128 : 64;
    static constexpr ck_tile::index_t N_Tile = (Kind == 3) ? 64 : ((Kind == 6) ? 256 : 128);
    static constexpr ck_tile::index_t M_Warp = (Kind == 0 || (Kind == 2 && Waves == 8)) ? 4 : 2;
    static constexpr ck_tile::index_t N_Warp = (Kind == 0) ? 1 : ((Kind == 6) ? 4 : 2);
    static constexpr int kBlockPerCu = (Kind == 5 || Kind == 6 || (Kind == 2 && NumStages >= 3)) ? 1 : 2;
    template <typename Problem>
    using ExperimentPipeline = std::conditional_t<Kind == 1,
        ck_tile::GemmPipelineV7SmallMK32S2A3B<Problem, false, FixedStages>,
        std::conditional_t<Kind == 2, ck_tile::GemmPipelineV7M128K32S2<Problem, false, FixedStages, Waves, EarlyB, NumStages>,
        std::conditional_t<Kind == 3, ck_tile::GemmPipelineV7SmallMK32<Problem, 64>,
        std::conditional_t<Kind == 4, ck_tile::GemmPipelineV7Square128Pgr4<Problem, 128>,
        std::conditional_t<Kind == 5, ck_tile::GemmPipelineV7M128K32<Problem, 128, false, FixedLda, FixedLdb, FixedStages>,
        std::conditional_t<Kind == 6, ck_tile::GemmPipelineV7M128N256K16W8<Problem, SlcB, FixedStages, NarrowM>,
                           ck_tile::GemmPipelineV7M128N128K16Miwt8x2<Problem, 128, false, FixedStages>>>>>>>;
};

template <int Kind, int FixedStages = 0, int Waves = 4>
struct GemmConfigV7Steady : GemmConfigV7SmallM<128>
{
    static constexpr ck_tile::index_t M_Tile = (Kind == 1) ? 32 : 64;
    static constexpr ck_tile::index_t M_Warp = (Waves == 8) ? 4 : 2;
    static constexpr ck_tile::index_t N_Warp = 2;
    static constexpr int kBlockPerCu = (Kind == 1) ? 2 : 1;
    static constexpr int kFixedStages = FixedStages;
    static constexpr bool kTransposeMmac = false;
    template <typename Problem>
    using ExperimentPipeline = std::conditional_t<Kind == 1,
        ck_tile::GemmPipelineV7SmallM32K32<Problem, FixedStages>,
        ck_tile::GemmPipelineV7SmallMK32Pgr4<Problem, 128, false, FixedStages, Waves>>;
};

struct GemmConfigV7Tail128 : GemmConfigV7SmallM<128>
{
    static constexpr ck_tile::index_t M_Tile = 128;
};

struct GemmConfigV7Tail256 : GemmConfigV7SmallM<128>
{
    static constexpr ck_tile::index_t M_Tile = 128, N_Tile = 256;
    static constexpr ck_tile::index_t N_Warp = 4;
    static constexpr int kBlockPerCu = 1;
};

namespace v7_small_m_launch {
inline std::uint64_t block_id_range(const ck_tile::GroupedGemmProblem& problem,
                                    std::uint32_t num_cu, ck_tile::index_t tile_n)
{
    const auto tiles = static_cast<std::uint64_t>(ck_tile::grouped_gemm_v7_small_m_tile_bound(problem, tile_n));
    const std::uint64_t slots = num_cu > 0 ? num_cu : 1;
    return (tiles + slots - 1) / slots * slots;
}

inline ck_tile::index_t tiles_per_group(const ck_tile::GroupedGemmProblem& problem,
                                        ck_tile::index_t tile_n)
{
    if(problem.group_count <= ck_tile::kGroupedGemmV7ScalarScanMaxGroups ||
       problem.m.kind != ck_tile::GroupedGemmDimensionKind::common || problem.group_lengths_are_ragged)
        return 0;
    return static_cast<ck_tile::index_t>(((problem.m.extent + 63) / 64) * ((problem.n.extent + tile_n - 1) / tile_n));
}

template <typename Config,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  hipStream_t stream)
{
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>::Problem;
    using Pipeline = ck_tile::GemmPipelineV7SmallM<Problem, Config::N_Tile>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<CDataType, typename Pipeline::AccTile, typename Pipeline::G>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, 256, 0, false, 0,
        ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}
} // namespace v7_small_m_launch

namespace v7_small_cache_launch {
template <typename Config,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  hipStream_t stream)
{
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>::Problem;
    using Pipeline = typename Config::template ExperimentPipeline<Problem>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<CDataType, typename Pipeline::AccTile, typename Pipeline::G>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, 256, 0, false, 0,
        ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}
} // namespace v7_small_cache_launch

namespace v7_small_experiment_launch {
template <typename Config,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          bool FullTile = false,
          int FixedTilesPerGroup = 0,
          bool SingleMTile = false,
          int FixedNTiles = 0>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  hipStream_t stream)
{
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>::Problem;
    using Pipeline = typename Config::template ExperimentPipeline<Problem>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<CDataType, typename Pipeline::AccTile, typename Pipeline::G, FullTile>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, Pipeline::BlockSize, FixedTilesPerGroup, SingleMTile, FixedNTiles,
        ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}
} // namespace v7_small_experiment_launch

namespace v7_steady_launch {
template <typename Config,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          bool FullTile = false,
          int FixedTilesPerGroup = 0,
          bool SingleMTile = false,
          bool PackedStore = false>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  hipStream_t stream)
{
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>::Problem;
    using Pipeline = typename Config::template ExperimentPipeline<Problem>;
    using G = typename Pipeline::G;
    using Packed = ck_tile::GroupedGemmV7DecodePackedBf16Epilogue<G, typename Pipeline::AccTile>;
    using OriginalEpilogue = std::conditional_t<PackedStore, Packed,
        ck_tile::GroupedGemmV7SmallMStoreEpilogue<CDataType, typename Pipeline::AccTile, G, FullTile>>;
    using Epilogue = std::conditional_t<Config::kTransposeMmac,
        ck_tile::GroupedGemmV7TransposedBf16Epilogue<G, typename Pipeline::AccTile>,
        OriginalEpilogue>;
    static_assert(!Config::kTransposeMmac || (FullTile && std::is_same_v<CDataType, ck_tile::bf16_t>));
    if constexpr(PackedStore)
    {
        static_assert(FullTile && std::is_same_v<CDataType, ck_tile::bf16_t>);
        static_assert(G::kNumStages == 4 && Config::kFixedStages > 0 && Config::kFixedStages % 4 == 0);
        // The final CTA barrier drains VMEM. It leaves only the last two input
        // slots in use, so the output slabs can reuse the first two slots.
        static_assert(Packed::kSlicesPerBatch * Packed::kSliceBytes * G::kWaves <=
                      2 * static_cast<unsigned>(G::kLdsBytesPerStage));
    }
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, Config::M_Warp * Config::N_Warp * 64, FixedTilesPerGroup, SingleMTile, 0,
        ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}
} // namespace v7_steady_launch

namespace v7_tail_launch {
enum class StoreMode { Default, Packed, TransposedWideWave };
template <typename Config,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          bool FullTile = false, int FixedStages = 0, int FixedTilesPerGroup = 0, int FixedNTiles = 0,
          StoreMode Store = StoreMode::Default>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  hipStream_t stream)
{
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>::Problem;
    constexpr bool transpose = Store == StoreMode::TransposedWideWave;
    using Pipeline = ck_tile::GemmPipelineV7Tail128<Problem, 128, FixedStages, transpose>;
    static_assert(Store == StoreMode::Default ||
                  (FullTile && FixedStages > 0 && std::is_same_v<CDataType, ck_tile::bf16_t>));
    using DefaultEpilogue =
        ck_tile::GroupedGemmV7TailStoreEpilogue<CDataType, typename Pipeline::AccTile, typename Pipeline::G, FullTile>;
    using G = typename Pipeline::G;
    using AccTile = typename Pipeline::AccTile;
    using Epilogue = std::conditional_t<transpose,
        ck_tile::GroupedGemmV7TransposedBf16Epilogue<G, AccTile>,
        std::conditional_t<Store == StoreMode::Packed,
                           ck_tile::GroupedGemmV7DecodePackedBf16Epilogue<G, AccTile>,
                           DefaultEpilogue>>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, 256, FixedTilesPerGroup, false, FixedNTiles,
        ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}
} // namespace v7_tail_launch

namespace v7_tail256_launch {
template <typename Config,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          bool FullTile = false,
          int FixedStages = 0,
          int FixedTilesPerGroup = 0,
          int FixedNTiles = 0>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  hipStream_t stream)
{
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>::Problem;
    using Pipeline = ck_tile::GemmPipelineV7Tail256<Problem, 256, FixedStages>;
    using Epilogue = ck_tile::GroupedGemmV7Tail256StoreEpilogue<CDataType, typename Pipeline::AccTile, typename Pipeline::G, FullTile>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, 512, FixedTilesPerGroup, false, FixedNTiles,
        ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}
} // namespace v7_tail256_launch
