#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_pipeline_common.hpp"
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_splitk.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"

namespace ck_tile {
namespace {

using GroupKernelArg = UniversalGemmKernelArgs<1, 1, 0>;

template <int Rows, int Depth, int WN, bool SlcB = false, bool VectorA = false, int LSU = 4 / WN, bool SlcC = false, int FixedIters = 0, bool FullTile = false, int FixedNTiles = 0>
struct DecodeSplitKSchedule
{
    static constexpr int BM            = Rows * 16;
    static constexpr int BN            = WN * 64;
    static constexpr int kBlockSize    = LSU * WN * 64;
    static constexpr int kLdsBytes     = LSU * WN * Depth * 2048;
    static constexpr int kMinOccupancy = (kBlockSize == 256 && kLdsBytes <= 32768) ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        const int ntiles = FixedNTiles > 0 ? FixedNTiles : (d.N / BN);
        decode_nn_splitk::Params params{reinterpret_cast<const uint16_t*>(d.as_ptr[0]),
                                        reinterpret_cast<const uint16_t*>(d.bs_ptr[0]),
                                        reinterpret_cast<uint16_t*>(d.e_ptr),
                                        d.M,
                                        d.N,
                                        d.K,
                                        d.stride_As[0],
                                        d.stride_Bs[0],
                                        d.stride_E,
                                        (tile / ntiles) * BM,
                                        (tile % ntiles) * BN};
        decode_nn_splitk::run<Rows, Depth, WN, SlcB, VectorA, LSU, SlcC, FixedIters, FullTile>(params);
    }
};

template <int Rows, int Depth, int WN, bool SlcB = false, bool VectorA = false,
          int LSU = 4 / WN, bool SlcC = false, int FixedIters = 0,
          bool FullTile = false, int FixedNTiles = 0>
using DecodeSplitKPipeline = Bf16NNWavePrivatePipeline<
    DecodeSplitKSchedule<Rows, Depth, WN, SlcB, VectorA, LSU, SlcC,
                         FixedIters, FullTile, FixedNTiles>>;

template <int Rows, int Depth, int WN, bool SlcB, bool VectorA, int LSU = 4 / WN, bool SlcC = false>
CK_TILE_HOST int launch_decode_splitk_cfg(void* args, int groups, hipStream_t stream, int m, int n)
{
    using Pipeline = DecodeSplitKPipeline<Rows, Depth, WN, SlcB, VectorA, LSU, SlcC>;
    if(n % Pipeline::BN != 0)
        return -1;
    const int mt  = (m + Pipeline::BM - 1) / Pipeline::BM;
    const int tpg = mt * (n / Pipeline::BN);
    return launch_bf16_nn_decode_grid<Pipeline>(
        args, groups, stream, static_cast<uint64_t>(groups) * tpg, tpg);
}

template <int Rows, int WN, bool SlcB, bool VectorA>
CK_TILE_HOST int launch_decode_splitk(void* args, int groups, hipStream_t stream, int m, int n)
{
    return launch_decode_splitk_cfg<Rows, 4, WN, SlcB, VectorA, 4 / WN, false>(args, groups, stream, m, n);
}

} // namespace
} // namespace ck_tile

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_splitk4_device_args(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg, int m, int n, int k)
{
    (void)tiles;
    (void)tpg;
    if(args == nullptr || groups < 1 || groups > 1024 || m < 1 || m > 64 ||
       n < 64 || n % 64 != 0 || k < 256 || k % 256 != 0 || k > 8192)
        return -1;
    const bool use_wn2 =
        (n % 128 == 0) &&
        ((k >= 2048) || (k == 768 && ((m <= 16 && groups == 4) || (m > 16 && groups >= 32))));
    if(use_wn2)
    {
        if(m <= 16)
            return ck_tile::launch_decode_splitk<1, 2, false, false>(args, groups, stream, m, n);
        return ck_tile::launch_decode_splitk<2, 2, false, true>(args, groups, stream, m, n);
    }
    if(groups == 64 && m == 64 && n == 256 && k == 512)
    {
        using Pipeline = ck_tile::DecodeSplitKPipeline<2, 4, 1, false, true, 4, false, 8, true, 4>;
        return ck_tile::launch_bf16_nn_decode_grid<Pipeline, 8>(
            args, groups, stream, static_cast<uint64_t>(groups) * 8, 8);
    }
    if(m <= 16)
        return ck_tile::launch_decode_splitk<1, 1, false, false>(args, groups, stream, m, n);
    return ck_tile::launch_decode_splitk<2, 1, false, true>(args, groups, stream, m, n);
}
