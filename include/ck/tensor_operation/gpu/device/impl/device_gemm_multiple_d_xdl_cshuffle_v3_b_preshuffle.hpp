// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd.

#pragma once

#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "ck/utility/common_header.hpp"
#include "ck/tensor_description/tensor_descriptor.hpp"
#include "ck/tensor_description/tensor_descriptor_helper.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/device/device_gemm_multiple_d.hpp"
#include "ck/tensor_operation/gpu/device/gemm_specialization.hpp"
#include "ck/tensor_operation/gpu/grid/gridwise_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle.hpp"
#include "ck/host_utility/device_prop.hpp"
#include "ck/host_utility/kernel_launch.hpp"
#include "ck/host_utility/flush_cache.hpp"

namespace ck {
namespace tensor_operation {
namespace device {

template <typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename DsDataType,
          typename CDataType,
          typename GemmAccDataType,
          typename CShuffleDataType,
          typename AElementwiseOperation,
          typename BElementwiseOperation,
          typename CElementwiseOperation,
          GemmSpecialization GemmSpec,
          index_t BlockSize,
          index_t MPerBlock,
          index_t NPerBlock,
          index_t KPerBlock,
          index_t AK1,
          index_t BK1,
          index_t MPerXDL,
          index_t NPerXDL,
          index_t MXdlPerWave,
          index_t NXdlPerWave,
          typename ABlockTransferThreadClusterLengths_AK0_M_AK1,
          typename ABlockTransferThreadClusterArrangeOrder,
          typename ABlockTransferSrcAccessOrder,
          index_t ABlockTransferSrcVectorDim,
          index_t ABlockTransferSrcScalarPerVector,
          index_t ABlockTransferDstScalarPerVector_AK1,
          bool ABlockLdsExtraM,
          typename BBlockTransferThreadClusterLengths_BK0_N_BK1,
          typename BBlockTransferThreadClusterArrangeOrder,
          typename BBlockTransferSrcAccessOrder,
          index_t BBlockTransferSrcVectorDim,
          index_t BBlockTransferSrcScalarPerVector,
          index_t BBlockTransferDstScalarPerVector_BK1,
          bool BBlockLdsExtraN,
          index_t CShuffleMXdlPerWavePerShuffle,
          index_t CShuffleNXdlPerWavePerShuffle,
          typename CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
          typename CDEShuffleBlockTransferScalarPerVectors,
          BlockGemmPipelineScheduler BlkGemmPipeSched = BlockGemmPipelineScheduler::Intrawave,
          BlockGemmPipelineVersion BlkGemmPipelineVer = BlockGemmPipelineVersion::v1,
          typename ComputeTypeA                       = CDataType,
          typename ComputeTypeB                       = ComputeTypeA,
          typename LDSTypeA                           = ComputeTypeA,
          typename LDSTypeB                           = ComputeTypeB>
struct DeviceGemmMultiD_Xdl_CShuffle_V3_BPreshuffle
    : public DeviceGemmMultipleDSplitKBPreShuffle<ALayout,
                                                  BLayout,
                                                  DsLayout,
                                                  CLayout,
                                                  ADataType,
                                                  BDataType,
                                                  DsDataType,
                                                  CDataType,
                                                  AElementwiseOperation,
                                                  BElementwiseOperation,
                                                  CElementwiseOperation>
{
    static constexpr index_t NumDTensor = DsDataType::Size();

    // HCU MMAC uses wave64. Derive the N wave repeats using CK's wave64 tiling rules.
    static constexpr auto WarpTileConfig64 = GetWarpTileConfig<BlockSize,
                                                               MPerBlock,
                                                               NPerBlock,
                                                               MPerXDL,
                                                               NPerXDL,
                                                               MXdlPerWave,
                                                               CShuffleMXdlPerWavePerShuffle,
                                                               CShuffleNXdlPerWavePerShuffle,
                                                               true>();
    template <typename WarpTileConfig>
    using GridwiseGemmBase = GridwiseGemmMultiD_xdl_cshuffle_v3_b_preshuffle<
        ALayout,
        BLayout,
        DsLayout,
        CLayout,
        ADataType,
        BDataType,
        GemmAccDataType,
        CShuffleDataType,
        DsDataType,
        CDataType,
        AElementwiseOperation,
        BElementwiseOperation,
        CElementwiseOperation,
        GemmSpec,
        BlockSize,
        MPerBlock,
        NPerBlock,
        KPerBlock,
        AK1,
        BK1,
        WarpTileConfig::At(0),
        WarpTileConfig::At(1),
        WarpTileConfig::At(2),
        WarpTileConfig::At(3),
        ABlockTransferThreadClusterLengths_AK0_M_AK1,
        ABlockTransferThreadClusterArrangeOrder,
        ABlockTransferSrcAccessOrder,
        ABlockTransferSrcVectorDim,
        ABlockTransferSrcScalarPerVector,
        ABlockTransferDstScalarPerVector_AK1,
        false,
        ABlockLdsExtraM,
        BBlockTransferThreadClusterLengths_BK0_N_BK1,
        BBlockTransferThreadClusterArrangeOrder,
        BBlockTransferSrcAccessOrder,
        BBlockTransferSrcVectorDim,
        BBlockTransferSrcScalarPerVector,
        BBlockTransferDstScalarPerVector_BK1,
        false,
        BBlockLdsExtraN,
        WarpTileConfig::At(4),
        WarpTileConfig::At(5),
        CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
        CDEShuffleBlockTransferScalarPerVectors,
        BlkGemmPipeSched,
        BlkGemmPipelineVer,
        ComputeTypeA,
        ComputeTypeB,
        LDSTypeA,
        LDSTypeB>;
    using GridwiseGemm64 = GridwiseGemmBase<decltype(WarpTileConfig64)>;

    using Argument = typename GridwiseGemm64::Argument;

    int GetPreShuffleParameters() override { return WarpTileConfig64.At(1); }

    static constexpr bool IsValidCompilationParameter()
    { return GridwiseGemm64::IsValidCompilationParameter(); }

    static bool IsSupportedArgument(const Argument& arg)
    {
        return is_xdl_wmma_supported<ComputeTypeA, ComputeTypeB, MPerXDL, NPerXDL>() &&
               GridwiseGemm64::CheckValidity(arg);
    }

    struct Invoker : public BaseInvoker
    {
        using GridwiseGemm = GridwiseGemm64;

        template <InMemoryDataOperationEnum Op, TailNumber Tail>
        static constexpr auto GetKernel()
        {
            constexpr auto estimated_reg_a = MPerBlock * KPerBlock * sizeof(ADataType) / BlockSize /
                                             4 * (1 + GridwiseGemm::NWave);
            constexpr auto estimated_reg_b =
                NPerBlock * KPerBlock * sizeof(BDataType) / BlockSize / 4 * (2);
            constexpr auto estimated_reg_c =
                MPerBlock * NPerBlock * sizeof(GemmAccDataType) / BlockSize / 4;
            constexpr auto estimated_reg_total =
                estimated_reg_a + estimated_reg_b + estimated_reg_c;

            constexpr index_t minimum_occupancy = (estimated_reg_total >= 256) ? 1 : 2;

            if constexpr(BlkGemmPipelineVer == BlockGemmPipelineVersion::v1)
                return kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle<GridwiseGemm,
                                                                        true,
                                                                        Op,
                                                                        minimum_occupancy,
                                                                        Tail>;
            else
                return kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle_2lds<GridwiseGemm,
                                                                             true,
                                                                             Op,
                                                                             minimum_occupancy,
                                                                             Tail>;
        }

        float Run(const Argument& arg, const StreamConfig& stream_config = StreamConfig{})
        {
            if(!IsSupportedArgument(arg))
                throw std::runtime_error("Unsupported B-preshuffle GEMM argument");

            if(stream_config.log_level_ > 0)
                arg.Print();

            const auto [gdx, gdy, gdz] =
                GridwiseGemm::Gemm::CalculateGridSize(arg.M, arg.N, arg.KBatch);
            const dim3 grid(gdx, gdy, gdz);
            const dim3 block(BlockSize);

            constexpr auto set = InMemoryDataOperationEnum::Set;
            const bool odd = GridwiseGemm::CalculateKBlockLoopTailNum(arg.KRead) == TailNumber::Odd;
            auto kernel =
                odd ? GetKernel<set, TailNumber::Odd>() : GetKernel<set, TailNumber::Even>();
            if constexpr(GridwiseGemm::SupportsSplitK)
            {
                if(arg.KBatch > 1)
                {
                    constexpr auto add = InMemoryDataOperationEnum::AtomicAdd;
                    kernel             = odd ? GetKernel<add, TailNumber::Odd>()
                                             : GetKernel<add, TailNumber::Even>();
                }
            }

            auto clear_output = [&]() {
                if(arg.KBatch > 1)
                    hip_check_error(
                        hipMemsetAsync(arg.p_c_grid,
                                       0,
                                       static_cast<std::size_t>(arg.M) * arg.N * sizeof(CDataType),
                                       stream_config.stream_id_));
            };

            if(stream_config.flush_cache)
            {
                auto rotated      = arg;
                const auto a_desc = GridwiseGemm::Gemm::MakeAGridDescriptor_AK0_M_AK1(
                    arg.M, arg.MPadded, arg.K, arg.K, arg.StrideA, arg.K / AK1);
                const auto ds_desc = GridwiseGemm::Gemm::MakeDsGridDescriptor_M_N(
                    arg.M, arg.MPadded, arg.N, arg.NPadded, arg.StrideDs);
                std::array<std::size_t, NumDTensor> ds_sizes{};
                static_for<0, NumDTensor, 1>{}([&](auto i) {
                    using D     = remove_cvref_t<tuple_element_t<i.value, DsDataType>>;
                    ds_sizes[i] = ds_desc[i].GetElementSpaceSize() * sizeof(D);
                });
                ck::utility::RotatingMemWrapperMultiD<Argument, DsDataType> rotating_mem(
                    rotated,
                    stream_config.rotating_count,
                    a_desc.GetElementSpaceSize() * sizeof(ADataType),
                    static_cast<std::size_t>(arg.N) * arg.K * sizeof(BDataType),
                    ds_sizes);
                auto preprocess = [&]() {
                    ck::utility::flush_icache();
                    rotating_mem.Next();
                    clear_output();
                };
                return ck::utility::launch_and_time_kernel_with_preprocess<false>(
                    stream_config, preprocess, kernel, grid, block, 0, rotated);
            }
            if(arg.KBatch > 1)
                return launch_and_time_kernel_with_preprocess(
                    stream_config, clear_output, kernel, grid, block, 0, arg);

            return launch_and_time_kernel(stream_config, kernel, grid, block, 0, arg);
        }

        float Run(const BaseArgument* p_arg,
                  const StreamConfig& stream_config = StreamConfig{}) override
        { return Run(dynamic_cast<const Argument&>(*p_arg), stream_config); }
    };

    // polymorphic
    bool IsSupportedArgument(const BaseArgument* p_arg) override
    {
        const auto* arg = dynamic_cast<const Argument*>(p_arg);
        return arg && IsSupportedArgument(*arg);
    }

    static auto MakeArgument(const void* p_a,
                             const void* p_b,
                             std::array<const void*, NumDTensor> p_ds,
                             void* p_c,
                             index_t M,
                             index_t N,
                             index_t K,
                             index_t StrideA,
                             index_t StrideB,
                             std::array<index_t, NumDTensor> StrideDs,
                             index_t StrideC,
                             index_t KBatch,
                             AElementwiseOperation a_element_op,
                             BElementwiseOperation b_element_op,
                             CElementwiseOperation c_element_op)
    {
        if(KBatch <= 0)
            throw std::invalid_argument("KBatch must be positive");
        return Argument{static_cast<const ADataType*>(p_a),
                        static_cast<const BDataType*>(p_b),
                        p_ds,
                        static_cast<CDataType*>(p_c),
                        M,
                        N,
                        K,
                        StrideA,
                        StrideB,
                        StrideDs,
                        StrideC,
                        KBatch,
                        a_element_op,
                        b_element_op,
                        c_element_op};
    }

    static auto MakeInvoker() { return Invoker{}; }

    // polymorphic
    std::unique_ptr<BaseArgument> MakeArgumentPointer(const void* p_a,
                                                      const void* p_b,
                                                      std::array<const void*, NumDTensor> p_ds,
                                                      void* p_c,
                                                      index_t M,
                                                      index_t N,
                                                      index_t K,
                                                      index_t StrideA,
                                                      index_t StrideB,
                                                      std::array<ck::index_t, NumDTensor> StrideDs,
                                                      index_t StrideC,
                                                      index_t KBatch,
                                                      AElementwiseOperation a_element_op,
                                                      BElementwiseOperation b_element_op,
                                                      CElementwiseOperation c_element_op) override
    {
        return std::make_unique<Argument>(MakeArgument(p_a,
                                                       p_b,
                                                       p_ds,
                                                       p_c,
                                                       M,
                                                       N,
                                                       K,
                                                       StrideA,
                                                       StrideB,
                                                       StrideDs,
                                                       StrideC,
                                                       KBatch,
                                                       a_element_op,
                                                       b_element_op,
                                                       c_element_op));
    }

    // polymorphic
    std::unique_ptr<BaseInvoker> MakeInvokerPointer() override
    { return std::make_unique<Invoker>(); }

    // polymorphic
    std::string GetTypeString() const override
    {
        auto str = std::stringstream();

        std::map<BlockGemmPipelineScheduler, std::string> BlkGemmPipelineSchedulerToString{
            {BlockGemmPipelineScheduler::Intrawave, "Intrawave"},
            {BlockGemmPipelineScheduler::Interwave, "Interwave"}};

        std::map<BlockGemmPipelineVersion, std::string> BlkGemmPipelineVersionToString{
            {BlockGemmPipelineVersion::v1, "v1"},
            {BlockGemmPipelineVersion::v2, "v2"},
            {BlockGemmPipelineVersion::v3, "v3"}};

        // clang-format off
        str << "DeviceGemmMultiD_Xdl_CShuffle_V3_BPreshuffle"
            << "<"
            << getGemmSpecializationString(GemmSpec) << ", "
            << std::string(ALayout::name)[0]
            << std::string(BLayout::name)[0]
            << std::string(CLayout::name)[0]
            << ">"
            << " BlkSize: "
            << BlockSize << ", "
            << "BlkTile: "
            << MPerBlock<<"x"<<NPerBlock<<"x"<<KPerBlock << ", "
            << "WaveTile: "
            << MPerXDL<<"x"<<NPerXDL << ", "
            << "WaveMap: "
            << MXdlPerWave<<"x" << WarpTileConfig64.At(3)<<", "
            << "VmemReadVec: "
            << ABlockTransferSrcScalarPerVector<<"x"<<BBlockTransferSrcScalarPerVector<<", "
            << "BlkGemmPipelineScheduler: "
            << BlkGemmPipelineSchedulerToString[BlkGemmPipeSched] << ", "
            << "BlkGemmPipelineVersion: "
            << BlkGemmPipelineVersionToString[BlkGemmPipelineVer] << ", "
            << "BlkGemmPipelinePrefetchStages: "
            << GridwiseGemm64::BlockwiseGemmPipe::PrefetchStages;
        // clang-format on

        return str.str();
    }
};

} // namespace device
} // namespace tensor_operation
} // namespace ck
