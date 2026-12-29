// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_swizzle_wasp_launch.hpp"

// --- grouped_gemm_v7_bf16_nn_swizzle_device_args.cpp ---
namespace v7_tu_0 {
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Default-off runtime-parameterized 2D tile swizzle V7 BF16 NN instances (7040=SLC, 7041=NoSLC).

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_swizzle_device_args(
    void* args,
    int groups,
    std::uint32_t,
    hipStream_t stream,
    std::uint64_t slots,
    ck_tile::index_t tiles_per_group,
    std::uint32_t packed_spec,
    int no_slc)
{
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups ||
       slots == 0 || tiles_per_group < 0 || (no_slc != 0 && no_slc != 1))
    {
        return -1;
    }
    return no_slc != 0
               ? v7_swizzle_launch::launch<true>(
                     args, groups, slots, tiles_per_group, packed_spec, stream)
               : v7_swizzle_launch::launch<false>(
                     args, groups, slots, tiles_per_group, packed_spec, stream);
}
} // namespace v7_tu_0

// --- grouped_gemm_v7_bf16_nn_wasp_device_args.cpp ---
namespace v7_tu_1 {
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Default-off 768-thread DepthU=64 warp-specialized BF16 NN instances (7050=NoSLC, 7051=SLC).

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_wasp_k64_device_args(
    void* args,
    int groups,
    std::uint32_t,
    hipStream_t stream,
    std::uint64_t slots,
    ck_tile::index_t tiles_per_group,
    std::uint32_t packed_spec,
    int a_slc)
{
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups ||
       slots == 0 || tiles_per_group < 0 || (a_slc != 0 && a_slc != 1))
    {
        return -1;
    }
    return a_slc != 0
               ? v7_wasp_nn_launch::launch<true, 1>(
                     args, groups, slots, tiles_per_group, packed_spec, stream)
               : v7_wasp_nn_launch::launch<false, 1>(
                     args, groups, slots, tiles_per_group, packed_spec, stream);
}
} // namespace v7_tu_1

// --- grouped_gemm_v7_bf16_nn_wave_aligned_device_args.cpp ---
namespace v7_tu_2 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.


namespace {

using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <typename GroupedKernel>
struct GroupedGemmV7WaveAlignedSwizzleKernel
{
    using TilePartitioner = typename GroupedKernel::TilePartitioner;
    using TransKernelArg  = typename GroupedKernel::TransKernelArg;
    using GemmPipeline    = typename GroupedKernel::GemmPipeline;

    CK_TILE_HOST static constexpr auto BlockSize() -> dim3 { return GroupedKernel::BlockSize(); }

    CK_TILE_HOST_DEVICE static constexpr auto GetSmemSize() -> ck_tile::index_t
    {
        return GroupedKernel::GetSmemSize();
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* gemm_descs_const,
                                   ck_tile::index_t group_count,
                                   ck_tile::index_t tiles_per_group,
                                   std::uint32_t packed_spec) const
    {
        static_assert(ck_tile::is_grouped_gemm_v7_uniform_pipeline<GemmPipeline>::value);

        const auto* const descs = reinterpret_cast<const TransKernelArg*>(
            ck_tile::cast_pointer_to_generic_address_space(gemm_descs_const));
        const ck_tile::index_t block_id = ck_tile::get_block_1d_id();

        ck_tile::index_t group_id   = 0;
        ck_tile::index_t tile_begin = 0;
        if(tiles_per_group > 0)
        {
            group_id   = block_id / tiles_per_group;
            tile_begin = group_id * tiles_per_group;
        }
        else if(group_count <= ck_tile::kGroupedGemmV7ScalarScanMaxGroups)
        {
            for(; group_id < group_count; ++group_id)
            {
                const auto& karg             = descs[group_id].group_karg;
                const ck_tile::index_t tiles = TilePartitioner::GridSize(karg.M, karg.N);
                if(block_id < tile_begin + tiles)
                {
                    break;
                }
                tile_begin += tiles;
            }
        }
        else
        {
            ck_tile::GroupedGemmV7UniformKernel<GroupedKernel>::FindGroupByWaveScan(
                descs, group_count, block_id, group_id, tile_begin);
        }

        if(group_id >= group_count)
        {
            return;
        }

        const auto& kargs = descs[group_id].group_karg;
        if(kargs.K == 0 || !GroupedKernel::ShouldProcessM(kargs.M) ||
           (tiles_per_group > 0 &&
            block_id - tile_begin >= TilePartitioner::GridSize(kargs.M, kargs.N)))
        {
            return;
        }

        ck_tile::index_t local_tile = __builtin_amdgcn_readfirstlane(block_id - tile_begin);
        const ck_tile::index_t M0   = __builtin_amdgcn_readfirstlane(
            ck_tile::integer_divide_ceil(kargs.M, TilePartitioner::MPerBlock));
        const ck_tile::index_t N0 = __builtin_amdgcn_readfirstlane(
            ck_tile::integer_divide_ceil(kargs.N, TilePartitioner::NPerBlock));
        const std::uint32_t spec_u32            = __builtin_amdgcn_readfirstlane(packed_spec);
        const v7_swizzle_launch::V7NnSwizzleSpec spec =
            spec_u32 != 0 ? v7_swizzle_launch::unpack_v7_nn_swizzle_spec(spec_u32)
                          : v7_swizzle_launch::V7NnSwizzleSpec{8, N0, 1};

        const ck_tile::index_t strip_tiles = spec.m01 * spec.n01;
        const ck_tile::index_t group_tiles = M0 * N0;
        if(strip_tiles > 0 && strip_tiles < group_tiles)
        {
            // Continue at the corresponding strip phase when a group starts
            // partway through a dispatch wave. Rotate within the group only.
            const auto begin   = __builtin_amdgcn_readfirstlane(tile_begin);
            const auto shifted = local_tile + begin % strip_tiles;
            local_tile         = shifted >= group_tiles ? shifted - group_tiles : shifted;
        }

        const auto mapped = v7_swizzle_launch::map_tile_2d_swizzle(
            local_tile, M0, N0, spec.m01, spec.n01, spec.absorb_rem);
        const ck_tile::index_t iM = __builtin_amdgcn_readfirstlane(mapped.m);
        const ck_tile::index_t iN = __builtin_amdgcn_readfirstlane(mapped.n);

        GroupedKernel{}.Run(
            kargs, ck_tile::make_tuple(iM, iN), 0, group_id, group_count, false, 0, 1);
    }
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_wave_aligned_device_args(
    void* args,
    int groups,
    std::uint32_t,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group,
    std::uint32_t packed_spec)
{
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups ||
       tile_slots == 0 ||
       tile_slots > static_cast<std::uint64_t>(std::numeric_limits<ck_tile::index_t>::max()) ||
       tiles_per_group < 0)
    {
        return -1;
    }

    using Config = GemmConfigV7NnBf16;
    using Row    = ck_tile::tensor_layout::gemm::RowMajor;
    using Shape  = ck_tile::TileGemmShape<
        ck_tile::sequence<Config::M_Tile, Config::N_Tile, Config::K_Tile>,
        ck_tile::sequence<Config::M_Warp, Config::N_Warp, Config::K_Warp>,
        ck_tile::sequence<Config::M_Warp_Tile, Config::N_Warp_Tile, Config::K_Warp_Tile>>;

    using Traits = ck_tile::TileGemmUniversalTraits<Config::kPadM,
                                                    Config::kPadN,
                                                    Config::kPadK,
                                                    Config::DoubleSmemBuffer,
                                                    Row,
                                                    Row,
                                                    Row,
                                                    Config::TransposeC,
                                                    false,
                                                    false,
                                                    1,
                                                    false,
                                                    false,
                                                    Config::SupportsFastRowMajorB,
                                                    Config::SupportsFastColumnMajorA>;

    using Problem = ck_tile::UniversalGemmPipelineProblem<ck_tile::bf16_t,
                                                          ck_tile::bf16_t,
                                                          float,
                                                          Shape,
                                                          Traits,
                                                          Config::Scheduler,
                                                          true,
                                                          ck_tile::TailNumber::Full,
                                                          ck_tile::null_type,
                                                          ck_tile::null_type,
                                                          false,
                                                          2,
                                                          2>;

    using Pipeline = ck_tile::GemmPipelineV7CacheNoSlc<Problem, ck_tile::V7UniformKind::NN>;
    using Epilogue =
        ck_tile::GroupedGemmV7UniformStoreEpilogue<ck_tile::bf16_t, typename Pipeline::AccTile>;
    using Partitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape, 1, 1>;
    using Kernel =
        GroupedGemmV7WaveAlignedSwizzleKernel<ck_tile::GroupedGemmKernel<Partitioner, Pipeline, Epilogue>>;

    const dim3 grid(static_cast<unsigned>(tile_slots));
    const dim3 block(Kernel::BlockSize());
    const auto kernel = ck_tile::make_kernel<512, Config::kBlockPerCu>(
        Kernel{},
        grid,
        block,
        Kernel::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(args),
        groups,
        tiles_per_group,
        packed_spec);
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}
} // namespace v7_tu_2
