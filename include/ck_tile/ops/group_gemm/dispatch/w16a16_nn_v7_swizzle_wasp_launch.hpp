// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Runtime-parameterized 2D + tail-absorbing tile swizzle launcher for V7 256x256x16 BF16 NN.
// Keeps gemm_pipeline_v7_uniform.hpp / gemm_pipeline_v7_cache_noslc.hpp untouched.
#pragma once

#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_uniform_launch.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_swizzle_policy.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_tile_pipeline.hpp"

#include <cstdint>
#include <limits>
#include <type_traits>

namespace v7_swizzle_launch {

using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <typename GroupedKernel>
struct GroupedGemmV7SwizzleKernel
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

        const ck_tile::index_t local_tile = __builtin_amdgcn_readfirstlane(block_id - tile_begin);
        const ck_tile::index_t M0         = __builtin_amdgcn_readfirstlane(
            ck_tile::integer_divide_ceil(kargs.M, TilePartitioner::MPerBlock));
        const ck_tile::index_t N0 = __builtin_amdgcn_readfirstlane(
            ck_tile::integer_divide_ceil(kargs.N, TilePartitioner::NPerBlock));
        const std::uint32_t spec_u32 = __builtin_amdgcn_readfirstlane(packed_spec);
        const V7NnSwizzleSpec spec   = spec_u32 != 0 ? unpack_v7_nn_swizzle_spec(spec_u32)
                                                     : V7NnSwizzleSpec{8, N0, 1};
        const auto mapped            = map_tile_2d_swizzle(
            local_tile, M0, N0, spec.m01, spec.n01, spec.absorb_rem);
        const ck_tile::index_t iM = __builtin_amdgcn_readfirstlane(mapped.m);
        const ck_tile::index_t iN = __builtin_amdgcn_readfirstlane(mapped.n);

        GroupedKernel{}.Run(
            kargs, ck_tile::make_tuple(iM, iN), 0, group_id, group_count, false, 0, 1);
    }
};

template <bool NoSlc>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  std::uint32_t packed_spec,
                  hipStream_t stream)
{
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

    using Pipeline = std::conditional_t<
        NoSlc,
        ck_tile::GemmPipelineV7CacheNoSlc<Problem, ck_tile::V7UniformKind::NN>,
        ck_tile::GemmPipelineV7Uniform<Problem, Config::Pipeline == CK_TILE_PIPELINE_COMPUTE_V8 ? ck_tile::V7UniformKind::TN : ck_tile::V7UniformKind::NN>>;
    using Epilogue =
        ck_tile::GroupedGemmV7UniformStoreEpilogue<ck_tile::bf16_t, typename Pipeline::AccTile>;
    using Partitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape, 1, 1>;
    using Kernel =
        GroupedGemmV7SwizzleKernel<ck_tile::GroupedGemmKernel<Partitioner, Pipeline, Epilogue>>;

    if(kargs_dev == nullptr || group_count <= 0 || tile_slots == 0 ||
       tile_slots > static_cast<std::uint64_t>(std::numeric_limits<ck_tile::index_t>::max()) ||
       tiles_per_group < 0)
    {
        return -1;
    }

    const dim3 grid(static_cast<unsigned>(tile_slots));
    const dim3 block(Kernel::BlockSize());
    const auto kernel = ck_tile::make_kernel<512, Config::kBlockPerCu>(
        Kernel{},
        grid,
        block,
        Kernel::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(kargs_dev),
        group_count,
        tiles_per_group,
        packed_spec);
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

} // namespace v7_swizzle_launch

namespace v7_wasp_nn_launch {

using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <typename Problem, bool ASlc, int SetPrio>
struct GroupedGemmV7WaspNnKernel
{
    using Pipeline = ck_tile::GemmPipelineV7WaspNn<Problem, ASlc, SetPrio>;
    using Epilogue =
        ck_tile::GroupedGemmV7WaspNnStoreEpilogue<ck_tile::bf16_t, typename Pipeline::AccTile>;
    using TransKernelArg = ck_tile::GemmTransKernelArg;

    static constexpr ck_tile::index_t kMPerBlock = ck_tile::V7WaspNnGeometry::kTileM;
    static constexpr ck_tile::index_t kNPerBlock = ck_tile::V7WaspNnGeometry::kTileN;

    CK_TILE_HOST static constexpr auto BlockSize() -> dim3 { return dim3(Pipeline::BlockSize); }

    CK_TILE_HOST_DEVICE static constexpr auto GetSmemSize() -> ck_tile::index_t
    {
        return Pipeline::GetSmemSize();
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* gemm_descs_const,
                                   ck_tile::index_t group_count,
                                   ck_tile::index_t tiles_per_group,
                                   std::uint32_t packed_spec) const
    {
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
                const ck_tile::index_t m_t   = ck_tile::integer_divide_ceil(karg.M, kMPerBlock);
                const ck_tile::index_t n_t   = ck_tile::integer_divide_ceil(karg.N, kNPerBlock);
                const ck_tile::index_t tiles = m_t * n_t;
                if(block_id < tile_begin + tiles)
                {
                    break;
                }
                tile_begin += tiles;
            }
        }
        else
        {
            // Fallback scalar scan if tiles_per_group == 0 for larger group counts.
            for(; group_id < group_count; ++group_id)
            {
                const auto& karg             = descs[group_id].group_karg;
                const ck_tile::index_t m_t   = ck_tile::integer_divide_ceil(karg.M, kMPerBlock);
                const ck_tile::index_t n_t   = ck_tile::integer_divide_ceil(karg.N, kNPerBlock);
                const ck_tile::index_t tiles = m_t * n_t;
                if(block_id < tile_begin + tiles)
                {
                    break;
                }
                tile_begin += tiles;
            }
        }

        if(group_id >= group_count)
        {
            return;
        }

        const auto& kargs = descs[group_id].group_karg;
        const ck_tile::index_t M0 =
            __builtin_amdgcn_readfirstlane(ck_tile::integer_divide_ceil(kargs.M, kMPerBlock));
        const ck_tile::index_t N0 =
            __builtin_amdgcn_readfirstlane(ck_tile::integer_divide_ceil(kargs.N, kNPerBlock));
        if(kargs.K == 0 || kargs.M <= 0 || (tiles_per_group > 0 && block_id - tile_begin >= M0 * N0))
        {
            return;
        }

        const ck_tile::index_t local_tile = __builtin_amdgcn_readfirstlane(block_id - tile_begin);
        const std::uint32_t spec_u32      = __builtin_amdgcn_readfirstlane(packed_spec);
        const v7_swizzle_launch::V7NnSwizzleSpec spec =
            spec_u32 != 0 ? v7_swizzle_launch::unpack_v7_nn_swizzle_spec(spec_u32)
                          : v7_swizzle_launch::V7NnSwizzleSpec{5, N0, 1};
        const auto mapped = v7_swizzle_launch::map_tile_2d_swizzle(
            local_tile, M0, N0, spec.m01, spec.n01, spec.absorb_rem);
        const ck_tile::index_t iM = __builtin_amdgcn_readfirstlane(mapped.m);
        const ck_tile::index_t iN = __builtin_amdgcn_readfirstlane(mapped.n);

        const auto m_start = __builtin_amdgcn_readfirstlane(iM * kMPerBlock);
        const auto n_start = __builtin_amdgcn_readfirstlane(iN * kNPerBlock);

        ck_tile::V7UniformTileParams tp{};
        tp.a_ptr    = kargs.as_ptr[0];
        tp.b_ptr    = kargs.bs_ptr[0];
        tp.d_ptr    = kargs.e_ptr;
        tp.a_stride = kargs.stride_As[0];
        tp.b_stride = kargs.stride_Bs[0];
        tp.d_stride = kargs.stride_E;
        tp.m        = kargs.M;
        tp.k        = kargs.K;
        tp.m_start  = m_start;
        tp.n_start  = n_start;

        __shared__ char smem[GetSmemSize()];
        typename Pipeline::AccTile acc;
        Pipeline::run_tile(tp, acc, smem);
        Epilogue::store_tile(tp, acc, smem);
    }
};

template <bool ASlc, int SetPrio = 1>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  std::uint32_t packed_spec,
                  hipStream_t stream)
{
    using Row    = ck_tile::tensor_layout::gemm::RowMajor;
    using Shape  = ck_tile::TileGemmShape<ck_tile::sequence<256, 256, 64>,
                                          ck_tile::sequence<8, 1, 1>,
                                          ck_tile::sequence<16, 16, 16>>;
    using Traits = ck_tile::TileGemmUniversalTraits<false,
                                                    false,
                                                    false,
                                                    false,
                                                    Row,
                                                    Row,
                                                    Row,
                                                    false,
                                                    false,
                                                    false,
                                                    1,
                                                    false,
                                                    false,
                                                    true,
                                                    true>;
    using Problem =
        ck_tile::UniversalGemmPipelineProblem<ck_tile::bf16_t,
                                              ck_tile::bf16_t,
                                              float,
                                              Shape,
                                              Traits,
                                              ck_tile::GemmPipelineScheduler::Intrawave,
                                              true,
                                              ck_tile::TailNumber::Full,
                                              ck_tile::null_type,
                                              ck_tile::null_type,
                                              false,
                                              2,
                                              2>;
    using Kernel = GroupedGemmV7WaspNnKernel<Problem, ASlc, SetPrio>;

    if(kargs_dev == nullptr || group_count <= 0 || tile_slots == 0 ||
       tile_slots > static_cast<std::uint64_t>(std::numeric_limits<ck_tile::index_t>::max()) ||
       tiles_per_group < 0)
    {
        return -1;
    }

    const dim3 grid(static_cast<unsigned>(tile_slots));
    const dim3 block = Kernel::BlockSize();
    const auto kernel = ck_tile::make_kernel<768, 1>(
        Kernel{},
        grid,
        block,
        Kernel::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(kargs_dev),
        group_count,
        tiles_per_group,
        packed_spec);
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

}   // namespace v7_wasp_nn_launch
