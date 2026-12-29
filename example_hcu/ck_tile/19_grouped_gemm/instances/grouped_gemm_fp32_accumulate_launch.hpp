// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Only the FP32 TN instance translation units and the beta=0 benchmark
// control include this header. Keep their DSReadM compilation flags local.
#define CK_TILE_GROUPED_GEMM_DSREADM_DIRECT_G2L_TN
#define CK_TILE_GROUPED_GEMM_DSREADM_DIRECT_G2L_TN_CIRCULAR
#define CK_TILE_GROUPED_GEMM_DSREADM_DIRECT_G2L_TN_SCALAR_RESOURCE
#define CK_TILE_GROUPED_GEMM_DSREADM_SCALAR_VOFFSET_RECURRENCE
#define CK_TILE_GROUPED_GEMM_DSREADM_B_OPERAND_PIPELINED
#define CK_TILE_GROUPED_GEMM_DSREADM_BLAS_LDS_LAYOUT
#define CK_TILE_GROUPED_GEMM_DSREADM_BLAS_WAVE_GEMM
#define CK_TILE_GROUPED_GEMM_DSREADM_BLAS_COLUMN_MAJOR_IMMEDIATE_SCALAR_SHORT
#define CK_TILE_GROUPED_GEMM_DSREADM_LOGICAL_K_TAIL_VENDOR_OOB_PEELED

#include "grouped_gemm_impl.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"

namespace {
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

// The selected BLAS wave GEMM owns 128 FP32 accumulators per lane. Write
// them through the equivalent column-major view, without an LDS shuffle.
template <bool InplaceAdd>
struct GroupedGemmFp32DsreadmEpilogue
{
    using AccDataType                            = float;
    using ODataType                              = float;
    using DsDataType                             = ck_tile::tuple<>;
    using DsLayout                               = ck_tile::tuple<>;
    static constexpr ck_tile::index_t NumDTensor = 0;
    static constexpr auto MemoryOperation        = ck_tile::memory_operation_enum::set;

    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize() { return 0; }
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetVectorSizeC() { return 1; }

    template <ck_tile::index_t I>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetVectorSizeD(ck_tile::number<I>)
    { return 1; }

    template <typename OWindow, typename AccTile, typename DWindows>
    CK_TILE_DEVICE void
    operator()(OWindow& o_window, const AccTile& acc_tile, const DWindows&, void*) const
    {
        static_assert(ck_tile::remove_cvref_t<AccTile>::get_thread_buffer_size() == 128);
        const auto& c_buffer              = acc_tile.get_thread_buffer();
        const ck_tile::index_t tid        = ck_tile::get_thread_id();
        const ck_tile::index_t m_from_tid = (tid & 15) | ((tid & 64) >> 1);
        const ck_tile::index_t n_from_tid =
            ((tid & 16) >> 4) | ((tid & 32) >> 4) | ((tid & 128) >> 2) | ((tid & 256) >> 2);
        const auto origin = o_window.get_window_origin();
        auto o_view       = o_window.get_bottom_tensor_view();
        o_view.init_raw();

        ck_tile::static_for<0, 16, 1>{}([&](auto i_n) {
            constexpr ck_tile::index_t n       = i_n;
            constexpr ck_tile::index_t n_delta = ((n & 3) << 2) | ((n & 4) << 2) | ((n & 8) << 4);
            const auto coord                   = ck_tile::make_tensor_coordinate(
                o_view.get_tensor_descriptor(),
                ck_tile::array<ck_tile::index_t, 2>{origin.at(ck_tile::number<0>{}) + m_from_tid,
                                                                      origin.at(ck_tile::number<1>{}) + n_from_tid +
                                                                          n_delta});
            const auto offset = coord.get_offset();
            ck_tile::statically_indexed_array<ck_tile::thread_buffer<float, 1>, 8> old_values;
            if constexpr(InplaceAdd)
            {
                ck_tile::static_for<0, 8, 1>{}([&](auto i_m) {
                    constexpr ck_tile::index_t m = i_m;
                    constexpr ck_tile::index_t m_delta =
                        ((m & 1) << 4) | ((m & 2) << 5) | ((m & 4) << 5);
                    o_view.get_buffer_view()
                        .template get_raw<ck_tile::thread_buffer<float, 1>, false>(
                            old_values[i_m], offset, m_delta, true);
                });
                // Raw VMEM loads are asynchronous. Consume a batch only after
                // its completion, keeping eight old values live rather than 128.
                ck_tile::buffer_load_fence();
            }
            ck_tile::static_for<0, 8, 1>{}([&](auto i_m) {
                constexpr ck_tile::index_t m = i_m;
                constexpr ck_tile::index_t m_delta =
                    ((m & 1) << 4) | ((m & 2) << 5) | ((m & 4) << 5);
                float output = c_buffer[ck_tile::number<n | (m << 4)>{}];
                if constexpr(InplaceAdd)
                {
                    output += old_values[i_m][ck_tile::number<0>{}];
                }
                o_view.get_buffer_view().template set_raw_immediate<float, m_delta, false>(
                    offset, true, output);
            });
        });
        ck_tile::buffer_store_fence();
    }
};

template <typename T, bool InplaceAdd>
struct GroupedGemmFp32DsreadmKernel
{
    using Row         = ck_tile::tensor_layout::gemm::RowMajor;
    using Col         = ck_tile::tensor_layout::gemm::ColumnMajor;
    using Config      = GemmConfigComputeV3DsreadmStage256W8<T>;
    using Shape       = ck_tile::TileGemmShape<ck_tile::sequence<256, 256, 64>,
                                               ck_tile::sequence<2, 4, 1>,
                                               ck_tile::sequence<32, 32, 16>>;
    using Partitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape,
                                                                   Config::TileParitionerGroupNum,
                                                                   Config::TileParitionerM01>;
    using Traits      = ck_tile::PersistentTileGemmUniversalTraits<false,
                                                                   false,
                                                                   false,
                                                                   false,
                                                                   Col,
                                                                   Row,
                                                                   Col,
                                                                   false,
                                                                   false,
                                                                   false,
                                                                   true,
                                                                   true,
                                                                   true>;
    using Problem     = ck_tile::UniversalGemmPipelineProblem<T,
                                                              T,
                                                              float,
                                                              Shape,
                                                              Traits,
                                                              Config::Scheduler,
                                                              true,
                                                              ck_tile::TailNumber::Full>;
    using Pipeline    = ck_tile::GemmPipelineAgBgCrCompV3Dsreadm<Problem, true>;
    using FastKernel  = ck_tile::
        GroupedGemmKernel<Partitioner, Pipeline, GroupedGemmFp32DsreadmEpilogue<InplaceAdd>>;

    // The boundary path also uses DSReadM, with a smaller padded tile and the
    // generic LDS layout. Both paths use eight waves and the same LDS allocation.
    using TailShape       = ck_tile::TileGemmShape<ck_tile::sequence<128, 128, 64>,
                                                   ck_tile::sequence<2, 4, 1>,
                                                   ck_tile::sequence<32, 32, 16>>;
    using TailPartitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<TailShape, 8, 4>;
    using TailTraits      = ck_tile::PersistentTileGemmUniversalTraits<true,
                                                                       true,
                                                                       true,
                                                                       false,
                                                                       Col,
                                                                       Row,
                                                                       Row,
                                                                       false,
                                                                       false,
                                                                       false,
                                                                       true,
                                                                       true,
                                                                       true>;
    using TailProblem     = ck_tile::UniversalGemmPipelineProblem<T,
                                                                  T,
                                                                  float,
                                                                  TailShape,
                                                                  TailTraits,
                                                                  Config::Scheduler,
                                                                  true,
                                                                  ck_tile::TailNumber::Full,
                                                                  ck_tile::null_type,
                                                                  ck_tile::null_type,
                                                                  true,
                                                                  2,
                                                                  2>;
    struct TailPipeline : ck_tile::GemmPipelineAgBgCrCompV3Dsreadm<TailProblem, false>
    {
        // The generic non-staged consumer has one prefetched K64 tile.
        // Enter its hot loop for three tiles as well; the eight-wave base
        // classifier otherwise treats K=129..192 as a one-tile Odd tail.
        CK_TILE_HOST_DEVICE static constexpr bool BlockHasHotloop(ck_tile::index_t loops)
        { return loops > 2; }
    };
    using TailEpilogue = ck_tile::CShuffleEpilogue<
        ck_tile::CShuffleEpilogueProblem<T,
                                         T,
                                         ck_tile::tuple<>,
                                         float,
                                         float,
                                         ck_tile::tuple<>,
                                         Row,
                                         ck_tile::element_wise::PassThrough,
                                         128,
                                         128,
                                         2,
                                         4,
                                         32,
                                         32,
                                         16,
                                         false,
                                         ck_tile::memory_operation_enum::set,
                                         1,
                                         true,
                                         2,
                                         false,
                                         2,
                                         2,
                                         1,
                                         1,
                                         InplaceAdd>>;
    using TailKernel     = ck_tile::GroupedGemmKernel<TailPartitioner, TailPipeline, TailEpilogue>;
    using KernelArgs     = typename FastKernel::KernelArgs;
    using TransKernelArg = ck_tile::GemmTransKernelArg;
    static constexpr ck_tile::index_t kBlockSize = 512;
    static constexpr ck_tile::index_t SmemSize =
        ck_tile::max(FastKernel::GetSmemSize(), TailKernel::GetSmemSize());

    template <typename Kernel>
    CK_TILE_DEVICE static void RunTile(const KernelArgs& args, ck_tile::index_t tile, void* smem)
    {
        using TP = typename Kernel::TilePartitioner;
        const auto idx =
            ck_tile::OffsettedTile1DPartitioner<TP>::GetOffsetedTileIndex(0, args.M, args.N, tile);
        const typename Kernel::Base::SplitKBatchOffset split(args, 0);
        Kernel::RunGemmWithPipelineSelection(static_cast<const T*>(args.as_ptr[0]),
                                             static_cast<const T*>(args.bs_ptr[0]),
                                             static_cast<float*>(args.e_ptr),
                                             smem,
                                             args,
                                             split,
                                             idx.at(ck_tile::number<0>{}) * TP::MPerBlock,
                                             idx.at(ck_tile::number<1>{}) * TP::NPerBlock);
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* descriptors,
                                   ck_tile::index_t groups) const
    {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
        __shared__ char smem[SmemSize];
        const auto* args = reinterpret_cast<const TransKernelArg*>(
            ck_tile::cast_pointer_to_generic_address_space(descriptors));
        const auto grid        = ck_tile::get_grid_size();
        auto tile              = ck_tile::get_block_1d_id();
        ck_tile::index_t end   = 0;
        bool previous_fast     = false;
        bool has_previous_tile = false;
        for(ck_tile::index_t g = 0; g < groups; ++g)
        {
            const auto& arg = args[g].group_karg;
            if(arg.M == 0 || arg.N == 0 || (InplaceAdd && arg.K == 0))
                continue;
            // The peeled direct-load pipeline needs at least two K64 tiles.
            // Decide using the actual device K, never the host-visible capacity.
            const bool fast = arg.M % 256 == 0 && arg.N % 256 == 0 && arg.K > 64 &&
                              arg.stride_As[0] % 8 == 0 && arg.stride_Bs[0] % 8 == 0 &&
                              reinterpret_cast<std::uintptr_t>(arg.as_ptr[0]) % 16 == 0 &&
                              reinterpret_cast<std::uintptr_t>(arg.bs_ptr[0]) % 16 == 0;
            const auto start = end;
            end += fast ? Partitioner::GridSize(arg.N, arg.M)
                        : TailPartitioner::GridSize(arg.M, arg.N);
            while(tile < end)
            {
                // The two consumers interpret the shared allocation differently.
                // Finish outstanding LDS reads before changing its layout.
                if(has_previous_tile && fast != previous_fast)
                    ck_tile::block_sync_lds();
                previous_fast     = fast;
                has_previous_tile = true;
                if(fast)
                {
                    // The caller's row-major B^T*A output is byte-identical to
                    // column-major A^T*B. Transform only this register descriptor.
                    const KernelArgs transposed{arg.bs_ptr,
                                                arg.as_ptr,
                                                {},
                                                arg.e_ptr,
                                                arg.N,
                                                arg.M,
                                                arg.K,
                                                arg.stride_Bs,
                                                arg.stride_As,
                                                {},
                                                arg.stride_E,
                                                1};
                    RunTile<FastKernel>(transposed, tile - start, smem);
                }
                else if(arg.K != 0)
                {
                    RunTile<TailKernel>(arg, tile - start, smem);
                }
                else
                {
                    // beta=0 writes zero for an empty reduction. beta=1 skipped
                    // this group above, preserving its original FP32 bit pattern.
                    const auto idx =
                        ck_tile::OffsettedTile1DPartitioner<TailPartitioner>::GetOffsetedTileIndex(
                            0, arg.M, arg.N, tile - start);
                    for(ck_tile::index_t i = ck_tile::get_thread_id(); i < 128 * 128;
                        i += kBlockSize)
                    {
                        const auto m = idx.at(ck_tile::number<0>{}) * 128 + i / 128;
                        const auto n = idx.at(ck_tile::number<1>{}) * 128 + i % 128;
                        if(m < arg.M && n < arg.N)
                            static_cast<float*>(arg.e_ptr)[m * arg.stride_E + n] = 0;
                    }
                }
                tile += grid;
                if(tile >= end)
                    break;
            }
        }
#else
        (void)descriptors;
        (void)groups;
#endif
    }
};

template <typename T, bool InplaceAdd>
int grouped_gemm_fp32_dsreadm(void* device_args,
                              int group_count,
                              std::uint32_t num_cu,
                              hipStream_t stream)
{
    if(device_args == nullptr || group_count <= 0)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    using Kernel          = GroupedGemmFp32DsreadmKernel<T, InplaceAdd>;
    using ConstantPointer = const void CK_TILE_CONSTANT_ADDRESS_SPACE*;
    const auto entry =
        ck_tile::kentry<Kernel::kBlockSize, 1, Kernel, ConstantPointer, ck_tile::index_t>;
    int device;
    HIP_CHECK_ERROR(hipGetDevice(&device));
    static thread_local int cached_device = -1;
    static thread_local int occupancy     = 0;
    if(device != cached_device)
    {
        HIP_CHECK_ERROR(
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, entry, Kernel::kBlockSize, 0));
        cached_device = device;
    }
    const auto s = ck_tile::stream_config{stream};
    auto grid    = static_cast<std::uint32_t>(ck_tile::get_available_compute_units(s) * occupancy);
    if(num_cu > 0)
        grid = std::min(grid, num_cu);
    ck_tile::launch_kernel(s,
                           ck_tile::make_kernel<Kernel::kBlockSize, 1>(
                               Kernel{},
                               dim3(grid),
                               dim3(Kernel::kBlockSize),
                               0,
                               ck_tile::cast_pointer_to_constant_address_space(device_args),
                               group_count));
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
}

template <typename T>
struct GemmConfigTnFp32Accumulate : GemmConfigComputeV3_2<T>
{
    static constexpr bool kPadM      = true;
    static constexpr bool kPadN      = true;
    static constexpr bool kPadK      = true;
    static constexpr bool InplaceAdd = true;
};

template <typename T>
int launch_grouped_gemm_fp32_accumulate(void* device_args,
                                        int group_count,
                                        std::uint32_t num_cu,
                                        hipStream_t stream)
{
    const auto target = ck_tile::get_hcu_target_enum();
    if(target == ck_tile::hcu_target_enum::gfx936 || target == ck_tile::hcu_target_enum::gfx938)
        return grouped_gemm_fp32_dsreadm<T, true>(device_args, group_count, num_cu, stream);

    // Preserve the previous route on architectures without this validated DSReadM kernel.
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Col = ck_tile::tensor_layout::gemm::ColumnMajor;
    grouped_gemm_tileloop<GemmConfigTnFp32Accumulate<T>, Col, Row, Row, T, T, float, float>(
        ck_tile::stream_config{stream}, group_count, device_args, {}, false, num_cu);
    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
}

} // namespace
