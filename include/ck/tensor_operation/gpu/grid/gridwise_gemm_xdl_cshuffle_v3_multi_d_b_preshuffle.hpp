// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd.

#pragma once

#include <iostream>

#include "ck/tensor_operation/gpu/device/device_base.hpp"
#include "ck/tensor_operation/gpu/device/gemm_specialization.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/grid/gridwise_gemm_xdl_cshuffle_v3_multi_d.hpp"
#include "ck/tensor_operation/gpu/block/blockwise_gemm_pipeline_xdlops_b_preshuffle_selector.hpp"

namespace ck {

// Keep separate LDS declarations for the two independent A buffers in v2/v3.
template <typename GridwiseGemm,
          bool HasMainKBlockLoop,
          InMemoryDataOperationEnum CGlobalMemoryDataOperation,
          index_t MinimumOccupancy = 1,
          TailNumber TailNum       = TailNumber::Even>
__global__ void
#if CK_USE_LAUNCH_BOUNDS
__launch_bounds__(GridwiseGemm::MaxBlockSize, MinimumOccupancy)
#endif
    kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle(typename GridwiseGemm::Argument karg)
{
#if defined(CK_ARCH_HCU) || defined(__gfx9__)
    if constexpr(GridwiseGemm::template IsValidCompilationParameter<CGlobalMemoryDataOperation>())
    {
        constexpr auto bytes = GridwiseGemm::GetSharedMemoryNumberOfByte(get_device_arch());
        __shared__ char p_shared[bytes];
        GridwiseGemm::template Run<HasMainKBlockLoop, CGlobalMemoryDataOperation, TailNum>(
            karg, p_shared);
    }
#else
    ignore = karg;
#endif
}

template <typename GridwiseGemm,
          bool HasMainKBlockLoop,
          InMemoryDataOperationEnum CGlobalMemoryDataOperation,
          index_t MinimumOccupancy = 1,
          TailNumber TailNum       = TailNumber::Even>
__global__ void
#if CK_USE_LAUNCH_BOUNDS
__launch_bounds__(GridwiseGemm::MaxBlockSize, MinimumOccupancy)
#endif
    kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle_2lds(typename GridwiseGemm::Argument karg)
{
#if defined(CK_ARCH_HCU) || defined(__gfx9__)
    if constexpr(GridwiseGemm::template IsValidCompilationParameter<CGlobalMemoryDataOperation>())
    {
        constexpr auto bytes = GridwiseGemm::GetSharedMemoryNumberOfByte(get_device_arch());
        __shared__ char p_shared[bytes];
        __shared__ char p_shared1[bytes];
        GridwiseGemm::template Run<HasMainKBlockLoop, CGlobalMemoryDataOperation, TailNum>(
            karg, p_shared, p_shared1);
    }
#else
    ignore = karg;
#endif
}

template <typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CShuffleDataType,
          typename DsDataType,
          typename CDataType,
          typename AElementwiseOperation,
          typename BElementwiseOperation,
          typename CElementwiseOperation,
          tensor_operation::device::GemmSpecialization GemmSpec,
          index_t BlockSize,
          index_t MPerBlock,
          index_t NPerBlock,
          index_t KPerBlock,
          index_t AK1Value,
          index_t BK1Value,
          index_t MPerXdl,
          index_t NPerXdl,
          index_t MXdlPerWave,
          index_t NXdlPerWave,
          typename ABlockTransferThreadClusterLengths_AK0_M_AK1,
          typename ABlockTransferThreadClusterArrangeOrder,
          typename ABlockTransferSrcAccessOrder,
          index_t ABlockTransferSrcVectorDim,
          index_t ABlockTransferSrcScalarPerVector,
          index_t ABlockTransferDstScalarPerVector_AK1,
          bool AThreadTransferSrcResetCoordinateAfterRun,
          index_t ABlockLdsExtraM,
          typename BBlockTransferThreadClusterLengths_BK0_N_BK1,
          typename BBlockTransferThreadClusterArrangeOrder,
          typename BBlockTransferSrcAccessOrder,
          index_t BBlockTransferSrcVectorDim,
          index_t BBlockTransferSrcScalarPerVector,
          index_t BBlockTransferDstScalarPerVector_BK1,
          bool BThreadTransferSrcResetCoordinateAfterRun,
          index_t BBlockLdsExtraN,
          index_t CShuffleMXdlPerWavePerShuffle,
          index_t CShuffleNXdlPerWavePerShuffle,
          typename CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
          typename CDEShuffleBlockTransferScalarPerVectors,
          BlockGemmPipelineScheduler BlkGemmPipeSched = BlockGemmPipelineScheduler::Intrawave,
          BlockGemmPipelineVersion BlkGemmPipelineVer = BlockGemmPipelineVersion::v1,
          typename ComputeTypeA                       = CDataType,
          typename ComputeTypeB                       = ComputeTypeA,
          typename LDSTypeA                           = ADataType,
          typename LDSTypeB                           = BDataType>
struct GridwiseGemmMultiD_xdl_cshuffle_v3_b_preshuffle
{
    // Share argument handling, A/D/C descriptors and the HCU MMAC epilogue with regular
    // multi-D GEMM. B has its own packed global descriptor and never passes through LDS.
    using Gemm = GridwiseGemmMultiD_xdl_cshuffle_v3<
        ALayout,
        BLayout,
        DsLayout,
        CLayout,
        ADataType,
        BDataType,
        AccDataType,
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
        AK1Value,
        BK1Value,
        MPerXdl,
        NPerXdl,
        MXdlPerWave,
        NXdlPerWave,
        ABlockTransferThreadClusterLengths_AK0_M_AK1,
        ABlockTransferThreadClusterArrangeOrder,
        ABlockTransferSrcAccessOrder,
        ABlockTransferSrcVectorDim,
        ABlockTransferSrcScalarPerVector,
        ABlockTransferDstScalarPerVector_AK1,
        AThreadTransferSrcResetCoordinateAfterRun,
        ABlockLdsExtraM,
        BBlockTransferThreadClusterLengths_BK0_N_BK1,
        BBlockTransferThreadClusterArrangeOrder,
        BBlockTransferSrcAccessOrder,
        BBlockTransferSrcVectorDim,
        BBlockTransferSrcScalarPerVector,
        BBlockTransferDstScalarPerVector_BK1,
        BThreadTransferSrcResetCoordinateAfterRun,
        BBlockLdsExtraN,
        CShuffleMXdlPerWavePerShuffle,
        CShuffleNXdlPerWavePerShuffle,
        CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock,
        CDEShuffleBlockTransferScalarPerVectors,
        BlkGemmPipeSched,
        BlkGemmPipelineVer,
        ComputeTypeA,
        ComputeTypeB,
        LDSTypeA,
        LDSTypeB>;
    using Row                          = tensor_layout::gemm::RowMajor;
    using Base                         = typename Gemm::Base;
    using Argument                     = typename Gemm::Argument;
    using ThisThreadBlock              = typename Base::ThisThreadBlock;
    using Block2CTileMap               = typename Gemm::Block2CTileMapDefault;
    using Mfma                         = MfmaSelector<ComputeTypeA, MPerXdl, NPerXdl>;
    static constexpr auto I0           = Number<0>{};
    static constexpr auto I1           = Number<1>{};
    static constexpr auto I2           = Number<2>{};
    static constexpr auto AK0Number    = Base::AK0Number;
    static constexpr auto AK1Number    = Base::AK1Number;
    static constexpr auto MaxBlockSize = BlockSize;
    static constexpr auto KPack        = Gemm::KPack;
    static constexpr index_t KLane     = Mfma::GetKPerXdlops() / Mfma::GetK1PerXdlops();
    static constexpr index_t NLane     = NPerXdl;
    static constexpr index_t KRepeat   = KPerBlock / KLane / KPack;
    static constexpr index_t NWave     = NPerBlock / NPerXdl / NXdlPerWave;
    static constexpr index_t LdsBufferCount =
        BlkGemmPipelineVer == BlockGemmPipelineVersion::v1 ? 1 : 2;

    __host__ __device__ static auto CalculateBN0Shuffled(index_t N) { return N / NLane; }
    __host__ __device__ static auto CalculateBK0Shuffled(index_t K) { return K / (KLane * KPack); }

    // [N0, K0, KLane, NLane, KPack]. Split N0 across waves and flatten the lane vector.
    __host__ __device__ static auto MakeBGridDescriptor_Preshuffled(index_t N0, index_t K0)
    {
        constexpr index_t NkSwizzleNumber = KLane * NLane * KPack;
        return make_naive_tensor_descriptor(
            make_tuple(N0 / NWave, NWave, K0, NkSwizzleNumber),
            make_tuple(NWave * K0 * NkSwizzleNumber, K0 * NkSwizzleNumber, NkSwizzleNumber, I1));
    }

    __host__ __device__ static constexpr auto GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1()
    {
        return make_naive_tensor_descriptor_packed(
            make_tuple(Number<NXdlPerWave>{}, I1, Number<KRepeat>{}, Number<KPack>{}));
    }

    using BlockwiseGemmPipe = remove_cvref_t<
        decltype(BlockGemmBPreshufflePipeline_Selector<
                 BlkGemmPipelineVer,
                 BlkGemmPipeSched,
                 BlockSize,
                 LDSTypeA,
                 LDSTypeB,
                 ComputeTypeA,
                 AccDataType,
                 decltype(Base::GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(get_device_arch())),
                 decltype(GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1()),
                 decltype(Gemm::MakeAMmaTileDescriptor_M0_M1_M2_K(
                     Base::GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(get_device_arch()))),
                 decltype(Gemm::MakeBMmaTileDescriptor_N0_N1_N2_K(
                     GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1())),
                 ABlockTransferSrcScalarPerVector,
                 BBlockTransferSrcScalarPerVector,
                 MPerBlock,
                 NPerBlock,
                 KPerBlock,
                 MPerXdl,
                 NPerXdl,
                 MXdlPerWave,
                 NXdlPerWave,
                 KPack>())>;

    template <typename DeviceArch>
    __host__ __device__ static constexpr index_t GetSharedMemoryNumberOfByte(DeviceArch arch)
    { return Base::template GetSharedMemoryNumberOfByte<true>(arch); }

    // Atomic split-K applies the epilogue to each partial sum. Only distributive
    // operations can use it. HCU has no BF16 atomic add for this path.
    static constexpr auto StoreWidth = Base::CShuffleBlockTransferScalarPerVector_NPerBlock;
    static constexpr bool SupportsSplitK =
        ((is_same_v<CDataType, half_t> && (StoreWidth == 2 || StoreWidth == 4)) ||
         (is_same_v<CDataType, float> &&
          (StoreWidth == 1 || StoreWidth == 2 || StoreWidth == 4))) &&
        (is_same_v<CElementwiseOperation, tensor_operation::element_wise::PassThrough> ||
         is_same_v<CElementwiseOperation, tensor_operation::element_wise::MultiplyMultiply>);

    template <InMemoryDataOperationEnum Op = InMemoryDataOperationEnum::Set>
    __host__ __device__ static constexpr bool IsValidCompilationParameter()
    {
        // The B transfer converts each scalar directly into a compute register.
        // Packed sub-byte formats and arbitrary B transforms require a separate loader.
        if constexpr(!is_same_v<BElementwiseOperation,
                                tensor_operation::element_wise::PassThrough> ||
                     is_packed_type_v<BDataType> || !is_same_v<ComputeTypeA, ComputeTypeB> ||
                     (is_same_v<BDataType, f8_t> != is_same_v<ComputeTypeA, f8_t>))
            return false;

        // The shared multi-D epilogue vectorizes along N. For column-major
        // tensors this dimension is strided and requires scalar accesses.
        if constexpr(!is_same_v<CLayout, Row> && StoreWidth != 1)
            return false;
        bool valid_ds = true;
        static_for<0, DsDataType::Size(), 1>{}([&](auto i) {
            using Layout = remove_cvref_t<tuple_element_t<i.value, DsLayout>>;
            if constexpr(!is_same_v<Layout, Row> &&
                         CDEShuffleBlockTransferScalarPerVectors::At(i.value + 1) != 1)
                valid_ds = false;
        });

        // Reject oversized static LDS allocations during device compilation as well.
        constexpr auto arch = get_device_arch();
        return valid_ds &&
               GetSharedMemoryNumberOfByte(arch) * LdsBufferCount <= get_lds_size(arch) &&
               MPerXdl == 16 && NPerXdl == 16 &&
               (BlkGemmPipelineVer != BlockGemmPipelineVersion::v3 || MXdlPerWave >= 2) &&
               MPerBlock % (MXdlPerWave * MPerXdl) == 0 &&
               NPerBlock % (NXdlPerWave * NPerXdl) == 0 &&
               BlockSize == MPerBlock / (MXdlPerWave * MPerXdl) * NWave * get_warp_size() &&
               KLane * NLane == get_warp_size() && KPerBlock % (KLane * KPack) == 0 &&
               KPack % BBlockTransferSrcScalarPerVector == 0 &&
               MXdlPerWave % CShuffleMXdlPerWavePerShuffle == 0 &&
               NXdlPerWave % CShuffleNXdlPerWavePerShuffle == 0 &&
               (Op == InMemoryDataOperationEnum::Set ||
                (Op == InMemoryDataOperationEnum::AtomicAdd && SupportsSplitK));
    }

    __host__ static bool CheckValidity(const Argument& arg)
    {
        // A split must start on a complete group of B vectors. No K or N padding
        // is present in the caller's packed buffer, even with MNKPadding.
        if(!IsValidCompilationParameter() || arg.M <= 0 || arg.N <= 0 || arg.K <= 0 ||
           arg.KBatch <= 0 || arg.N % NPerBlock != 0 || arg.K % KPerBlock != 0 ||
           (arg.K / KPerBlock) % arg.KBatch != 0 || arg.StrideB != arg.K)
            return false;

        if(arg.KBatch > 1 &&
           (!SupportsSplitK || arg.StrideC != (is_same_v<CLayout, Row> ? arg.N : arg.M)))
            return false;

        using Spec = tensor_operation::device::GemmSpecialization;
        if constexpr(!is_same_v<ALayout, Row> && GemmSpec != Spec::MPadding &&
                     GemmSpec != Spec::MNPadding && GemmSpec != Spec::MKPadding &&
                     GemmSpec != Spec::MNKPadding)
        {
            if(arg.M % MPerBlock != 0)
                return false;
        }
        if((is_same_v<ALayout, Row> ? arg.K : arg.M) % ABlockTransferSrcScalarPerVector != 0 ||
           (is_same_v<CLayout, Row> ? arg.N : arg.M) % StoreWidth != 0)
            return false;

        // CK buffer instructions use 32-bit offsets. Check the physical span
        // (including row padding and zero-stride broadcasts) before launching.
        constexpr long_index_t max_bytes = long_index_t{1} << 31;
        const auto span = [](long_index_t rows, long_index_t cols, index_t stride, bool row_major) {
            return row_major ? (rows - 1) * stride + cols : (cols - 1) * stride + rows;
        };
        if(arg.StrideA < (is_same_v<ALayout, Row> ? arg.K : arg.M) ||
           arg.StrideC < (is_same_v<CLayout, Row> ? arg.N : arg.M) ||
           span(arg.M, arg.K, arg.StrideA, is_same_v<ALayout, Row>) >
               max_bytes / static_cast<long_index_t>(sizeof(ADataType)) ||
           static_cast<long_index_t>(arg.N) * arg.K >
               max_bytes / static_cast<long_index_t>(sizeof(BDataType)) ||
           span(arg.M, arg.N, arg.StrideC, is_same_v<CLayout, Row>) >
               max_bytes / static_cast<long_index_t>(sizeof(CDataType)))
            return false;
        bool valid_ds = true;
        static_for<0, DsDataType::Size(), 1>{}([&](auto i) {
            using D      = remove_cvref_t<tuple_element_t<i.value, DsDataType>>;
            using Layout = remove_cvref_t<tuple_element_t<i.value, DsLayout>>;
            if(arg.StrideDs[i] < 0 || span(arg.M, arg.N, arg.StrideDs[i], is_same_v<Layout, Row>) >
                                          max_bytes / static_cast<long_index_t>(sizeof(D)))
                valid_ds = false;
        });

        return valid_ds &&
               GetSharedMemoryNumberOfByte(gfx_invalid_t{}) * LdsBufferCount <= get_lds_size() &&
               CalculateHasMainKBlockLoop(arg.KRead);
    }

    __host__ __device__ static constexpr bool CalculateHasMainKBlockLoop(index_t K)
    {
        const index_t num_loop = K / KPerBlock;

        return BlockwiseGemmPipe::BlockHasHotloop(num_loop);
    }

    __host__ __device__ static constexpr TailNumber CalculateKBlockLoopTailNum(index_t K)
    {
        const index_t num_loop = K / KPerBlock;

        return BlockwiseGemmPipe::BlockLoopTailNum(num_loop);
    }

    template <bool HasMainKBlockLoop,
              InMemoryDataOperationEnum CGlobalMemoryDataOperation,
              TailNumber TailNum>
    __device__ static void Run(Argument& problem, void* p_shared, void* p_shared1 = nullptr)
    {
        // A advances by a logical K slice. B retains full K as its N0 stride.
        const index_t BK0Shuffled    = CalculateBK0Shuffled(problem.K);
        const index_t BN0Shuffled    = CalculateBN0Shuffled(problem.N);
        const index_t k_id           = blockIdx.z * CalculateBK0Shuffled(problem.KRead);
        const auto offset            = typename Gemm::SplitKBatchOffset(problem, blockIdx.z);
        const auto* p_a_grid         = problem.p_a_grid + offset.a_k_split_offset;
        const auto* p_b_grid         = problem.p_b_grid;
        const auto block_2_ctile_map = Block2CTileMap{problem.M, problem.N, 4};

        const auto a_grid_desc_ak0_m_ak1 = Gemm::MakeAGridDescriptor_AK0_M_AK1(
            problem.M, problem.MPadded, problem.K, problem.KPadded, problem.StrideA, problem.AK0);

        const auto b_grid_desc_bpreshuffled =
            MakeBGridDescriptor_Preshuffled(BN0Shuffled, BK0Shuffled);
        const auto c_grid_desc_m_n = Gemm::template MakeCGridDescriptor_M_N<CLayout>(
            problem.M, problem.MPadded, problem.N, problem.NPadded, problem.StrideC);

        const auto c_grid_desc_mblock_mperblock_nblock_nperblock =
            Gemm::MakeCGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(
                c_grid_desc_m_n, problem.MBlock, problem.NBlock);

        const auto a_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_a_grid, a_grid_desc_ak0_m_ak1.GetElementSpaceSize());
        const auto b_grid_buf = make_dynamic_buffer<AddressSpaceEnum::Global>(
            p_b_grid, b_grid_desc_bpreshuffled.GetElementSpaceSize());

        const auto block_work_idx =
            block_2_ctile_map.CalculateBottomIndex(make_multi_index(get_block_1d_id()));

        if(!block_2_ctile_map.ValidCTileIndex(
               block_work_idx,
               make_tuple(c_grid_desc_mblock_mperblock_nblock_nperblock.GetLength(I0),
                          c_grid_desc_mblock_mperblock_nblock_nperblock.GetLength(I2))))
        {
            return;
        }

        const index_t block_m_id = __builtin_amdgcn_readfirstlane(block_work_idx[I0]);
        const index_t block_n_id = __builtin_amdgcn_readfirstlane(block_work_idx[I1]);

        // Keep the block origin uniform within each wave.
        const index_t m_block_data_idx_on_grid =
            __builtin_amdgcn_readfirstlane(block_m_id * MPerBlock);

        const index_t n_block_data_idx_on_grid =
            __builtin_amdgcn_readfirstlane(block_n_id * NXdlPerWave);

        // A matrix in LDS memory, dst of blockwise copy
        constexpr auto a_block_desc_ak0_m_ak1 =
            Base::GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(get_device_arch());

        // Per-thread B register layout
        constexpr auto b_block_desc_bk0_n_bk1 = GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1();

        // A matrix blockwise copy
        auto a_blockwise_copy =
            ThreadGroupTensorSliceTransfer_v4r1<ThisThreadBlock,
                                                AElementwiseOperation,
                                                ck::tensor_operation::element_wise::PassThrough,
                                                InMemoryDataOperationEnum::Set,
                                                Sequence<AK0Number, MPerBlock, AK1Number>,
                                                ABlockTransferThreadClusterLengths_AK0_M_AK1,
                                                ABlockTransferThreadClusterArrangeOrder,
                                                ADataType,
                                                LDSTypeA,
                                                decltype(a_grid_desc_ak0_m_ak1),
                                                decltype(a_block_desc_ak0_m_ak1),
                                                ABlockTransferSrcAccessOrder,
                                                Sequence<0, 1, 2>,
                                                ABlockTransferSrcVectorDim,
                                                2,
                                                ABlockTransferSrcScalarPerVector,
                                                ABlockTransferDstScalarPerVector_AK1,
                                                1,
                                                1,
                                                AThreadTransferSrcResetCoordinateAfterRun,
                                                true,
                                                BlockwiseGemmPipe::GlobalBufferNum>(
                a_grid_desc_ak0_m_ak1,
                make_multi_index(0, m_block_data_idx_on_grid, 0),
                problem.a_element_op,
                a_block_desc_ak0_m_ak1,
                make_multi_index(0, 0, 0),
                ck::tensor_operation::element_wise::PassThrough{});

        auto b_blockwise_copy = ThreadwiseTensorSliceTransfer_v2<
            BDataType,
            ComputeTypeA,
            decltype(b_grid_desc_bpreshuffled),
            decltype(b_block_desc_bk0_n_bk1),
            Sequence<Number<NXdlPerWave>{}, I1, Number<KRepeat>{}, Number<KPack>{}>,
            Sequence<1, 2, 0, 3>,
            3,
            BBlockTransferSrcScalarPerVector,
            1,
            BThreadTransferSrcResetCoordinateAfterRun>(
            b_grid_desc_bpreshuffled,
            make_multi_index(n_block_data_idx_on_grid,
                             get_warp_local_1d_id() % NWave,
                             k_id,
                             KPack * get_lane_local_1d_id()));

        auto a_block_buf = [&]() {
            auto ping = make_dynamic_buffer<AddressSpaceEnum::Lds>(
                static_cast<LDSTypeA*>(p_shared), a_block_desc_ak0_m_ak1.GetElementSpaceSize());
            if constexpr(LdsBufferCount == 1)
                return ping;
            else
            {
                auto pong = make_dynamic_buffer<AddressSpaceEnum::Lds>(
                    static_cast<LDSTypeA*>(p_shared1),
                    a_block_desc_ak0_m_ak1.GetElementSpaceSize());
                return make_tuple(ping, pong);
            }
        }();
        // The pipeline owns the two VGPR buffers for B.
        auto b_block_buf                       = Tuple<>{};
        constexpr auto a_block_slice_copy_step = make_multi_index(KPerBlock / AK1Number, 0, 0);
        constexpr auto b_block_slice_copy_step = make_multi_index(0, 0, KRepeat, 0);

        // Blockwise GEMM pipeline
        static_assert(std::is_default_constructible_v<BlockwiseGemmPipe>);
        auto blockwise_gemm_pipeline = BlockwiseGemmPipe{};
        auto c_thread_buf            = blockwise_gemm_pipeline.GetCThreadBuffer();

        const index_t num_k_block_main_loop = __builtin_amdgcn_readfirstlane(
            (a_grid_desc_ak0_m_ak1.GetLength(I0) * a_grid_desc_ak0_m_ak1.GetLength(I2)) /
            KPerBlock);

        blockwise_gemm_pipeline.template Run<HasMainKBlockLoop, TailNum>(a_grid_desc_ak0_m_ak1,
                                                                         a_block_desc_ak0_m_ak1,
                                                                         a_blockwise_copy,
                                                                         a_grid_buf,
                                                                         a_block_buf,
                                                                         a_block_slice_copy_step,
                                                                         b_grid_desc_bpreshuffled,
                                                                         b_blockwise_copy,
                                                                         b_grid_buf,
                                                                         b_block_buf,
                                                                         b_block_slice_copy_step,
                                                                         c_thread_buf,
                                                                         num_k_block_main_loop);

        // shuffle C and write out
        const auto ds_grid_desc_m_n = Gemm::MakeDsGridDescriptor_M_N(
            problem.M, problem.MPadded, problem.N, problem.NPadded, problem.StrideDs);

        const auto ds_grid_desc_mblock_mperblock_nblock_nperblock =
            Gemm::MakeDsGridDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(
                ds_grid_desc_m_n, problem.MBlock, problem.NBlock);
        Base::template RunMultiDEpilogue<CGlobalMemoryDataOperation, false, false, false>(
            blockwise_gemm_pipeline,
            ds_grid_desc_mblock_mperblock_nblock_nperblock,
            c_grid_desc_mblock_mperblock_nblock_nperblock,
            c_thread_buf,
            block_m_id,
            block_n_id,
            p_shared,
            problem.p_ds_grid,
            problem.p_c_grid,
            problem.c_element_op);
    }
};

} // namespace ck
