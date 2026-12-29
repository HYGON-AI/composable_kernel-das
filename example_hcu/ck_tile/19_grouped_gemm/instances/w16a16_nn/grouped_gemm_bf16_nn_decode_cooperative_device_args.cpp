#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_pipeline_common.hpp"
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"

namespace ck_tile {
namespace {

using GroupKernelArg = UniversalGemmKernelArgs<1, 1, 0>;

template <int TileN>
CK_TILE_DEVICE decode_nn_mainline::Params make_decode_params(const GroupKernelArg& a, int tile)
{
    return decode_nn_mainline::Params{reinterpret_cast<const uint16_t*>(a.as_ptr[0]),
                                      reinterpret_cast<const uint16_t*>(a.bs_ptr[0]),
                                      reinterpret_cast<uint16_t*>(a.e_ptr),
                                      a.M,
                                      a.N,
                                      a.K,
                                      a.stride_As[0],
                                      a.stride_Bs[0],
                                      a.stride_E,
                                      tile * TileN};
}

template <int Rows, int BlockK, int Depth, bool SlcA = true, bool SlcB = false, int Waves = 4, bool DirectStore = false, int FixedLda = 0, int FixedLdb = 0>
struct DecodeCoopSchedule
{
    using G = decode_nn_cooperative::Geometry<Rows, BlockK, Depth, Waves>;
    static constexpr int kBlockSize    = Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = (Waves == 4 && kLdsBytes <= 32768) ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative::run<Rows, BlockK, Depth, SlcA, SlcB, Waves, DirectStore, 0, FixedLda, FixedLdb>(
            make_decode_params<128>(d, tile));
    }
};

template <int Rows, int BlockK, int Depth, bool SlcA = true, bool SlcB = false, int Waves = 4, bool DirectStore = false, int FixedLda = 0, int FixedLdb = 0>
using DecodeCoopPipeline = Bf16NNCooperativePipeline<DecodeCoopSchedule<Rows, BlockK, Depth, SlcA, SlcB, Waves, DirectStore, FixedLda, FixedLdb>>;

template <int Rows, bool Phase = false>
struct DecodeCoopCompactPipeline
{
    using G = decode_nn_cooperative_compact::Geometry<Rows>;
    static constexpr int kBlockSize    = 256;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 2;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        if constexpr(Phase)
            decode_nn_resource_phase::run_compact<Rows>(make_decode_params<128>(d, tile));
        else
            decode_nn_cooperative_compact::run<Rows>(make_decode_params<128>(d, tile));
    }
};

template <int Rows>
struct DecodeCoopWidePhasePipeline
{
    using G = decode_nn_cooperative::Geometry<Rows, 32, 4, 8>;
    static constexpr int kBlockSize    = 512;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_resource_phase::run_wide<Rows>(make_decode_params<128>(d, tile));
    }
};

template <int Rows, int Waves = 4>
struct DecodeCoopK64Pipeline
{
    using G = decode_nn_cooperative_k64::Geometry<Rows, 64, 2, Waves>;
    static constexpr int kBlockSize    = Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = Waves == 4 ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative_k64::run<Rows, Waves>(make_decode_params<128>(d, tile));
    }
};

template <int Rows, int Depth, bool BReuse, int TileN = 256>
struct DecodeCoopN256Schedule
{
    using G = decode_nn_cooperative_n256::Geometry<Rows, 32, Depth, BReuse, TileN>;
    static constexpr int kBlockSize    = G::Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative_n256::run<Rows, Depth, BReuse, TileN>(
            make_decode_params<TileN>(d, tile));
    }
};

template <int Rows, int Depth, bool BReuse, int TileN = 256>
using DecodeCoopN256Pipeline = Bf16NNCooperativePipeline<DecodeCoopN256Schedule<Rows, Depth, BReuse, TileN>>;

template <int Rows>
struct DecodeLowLdsWave4N128Pipeline
{
    using G = decode_nn_cooperative_n256::Geometry<Rows, 32, 2, true, 128, true>;
    static constexpr int kBlockSize    = G::Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative_n256::run<Rows, 2, true, 128, true, false, true>(
            make_decode_params<128>(d, tile));
    }
};

template <int Rows>
CK_TILE_HOST int dispatch_decode_cooperative(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group, int variant)
{
    switch(variant)
    {
    case 0: return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 16, 4>>(args, groups, stream, tiles, tiles_per_group);
    case 1: return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 16, 8>>(args, groups, stream, tiles, tiles_per_group);
    case 2: return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 32, 4>>(args, groups, stream, tiles, tiles_per_group);
    case 3: return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 32, 5>>(args, groups, stream, tiles, tiles_per_group);
    case 4: return launch_bf16_nn_decode_grid<DecodeCoopCompactPipeline<Rows, false>>(args, groups, stream, tiles, tiles_per_group);
    case 5:
        if constexpr(Rows >= 2)
            return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 32, 4, true, false, 8>>(args, groups, stream, tiles, tiles_per_group);
        return -1;
    case 6: return launch_bf16_nn_decode_grid<DecodeCoopCompactPipeline<Rows, true>>(args, groups, stream, tiles, tiles_per_group);
    case 7:
        if constexpr(Rows >= 2)
            return launch_bf16_nn_decode_grid<DecodeCoopWidePhasePipeline<Rows>>(args, groups, stream, tiles, tiles_per_group);
        return -1;
    case 8: return launch_bf16_nn_decode_grid<DecodeCoopK64Pipeline<Rows, 4>>(args, groups, stream, tiles, tiles_per_group);
    case 9:
        if constexpr(Rows >= 2)
            return launch_bf16_nn_decode_grid<DecodeCoopK64Pipeline<Rows, 8>>(args, groups, stream, tiles, tiles_per_group);
        return -1;
    case 10: return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 2, false, 256>>(args, groups, stream, tiles, tiles_per_group);
    case 11: return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 3, false, 256>>(args, groups, stream, tiles, tiles_per_group);
    case 12: return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 2, true, 256>>(args, groups, stream, tiles, tiles_per_group);
    case 13: return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 3, true, 256>>(args, groups, stream, tiles, tiles_per_group);
    case 14: return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 2, true, 128>>(args, groups, stream, tiles, tiles_per_group);
    case 15: return launch_bf16_nn_decode_grid<DecodeLowLdsWave4N128Pipeline<Rows>>(args, groups, stream, tiles, tiles_per_group);
    default: return -1;
    }
}

} // namespace
} // namespace ck_tile

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_cooperative_device_args(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group,
    int m, int n, int k, int variant)
{
    if(args == nullptr || groups < 1 || groups > 1024 || m < 1 || m > 64 ||
       variant < 0 || variant > 15 || ((variant == 5 || variant == 7) && m <= 16) ||
       n < 1024 || n > 4096 || n % (variant >= 10 && variant <= 13 ? 256 : 128) != 0 ||
       k < 2048 || k > 8192 || k % 128 != 0 ||
       tiles_per_group != n / (variant >= 10 && variant <= 13 ? 256 : 128) ||
       tiles != static_cast<uint64_t>(groups) * tiles_per_group)
        return -1;
    if(m <= 16) return ck_tile::dispatch_decode_cooperative<1>(args, groups, stream, tiles, tiles_per_group, variant);
    if(m <= 32) return ck_tile::dispatch_decode_cooperative<2>(args, groups, stream, tiles, tiles_per_group, variant);
    return ck_tile::dispatch_decode_cooperative<4>(args, groups, stream, tiles, tiles_per_group, variant);
}

template <int FixedTilesPerGroup = 0, int FixedLda = 0, int FixedLdb = 0, int PipelineDepth = 4>
static int launch_coop_k32_d4_slcb_impl(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group, int m)
{
    if(m <= 4)
        return ck_tile::launch_bf16_nn_decode_grid<
            ck_tile::DecodeCoopPipeline<1, 32, PipelineDepth, false, true, 4, true, FixedLda, FixedLdb>,
            FixedTilesPerGroup>(
            args, groups, stream, tiles, tiles_per_group);
    if(m <= 16)
        return ck_tile::launch_bf16_nn_decode_grid<
            ck_tile::DecodeCoopPipeline<1, 32, PipelineDepth, false, true, 4, false, FixedLda, FixedLdb>,
            FixedTilesPerGroup>(
            args, groups, stream, tiles, tiles_per_group);
    if(m <= 32)
        return ck_tile::launch_bf16_nn_decode_grid<
            ck_tile::DecodeCoopPipeline<2, 32, PipelineDepth, false, true, 4, false, FixedLda, FixedLdb>,
            FixedTilesPerGroup>(
            args, groups, stream, tiles, tiles_per_group);
    return ck_tile::launch_bf16_nn_decode_grid<
        ck_tile::DecodeCoopPipeline<4, 32, (PipelineDepth > 5 ? 5 : PipelineDepth), false, true, 4, false, FixedLda, FixedLdb>,
        FixedTilesPerGroup>(
        args, groups, stream, tiles, tiles_per_group);
}

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_k32_d4_slcb_device_args(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group,
    int m, int n, int k)
{
    if(args == nullptr || groups < 1 || groups > 1024 || m < 1 || m > 64 ||
       n < 128 || n > 8192 || n % 128 != 0 || k < 256 || k > 8192 || k % 32 != 0 ||
       tiles_per_group != n / 128 || tiles != static_cast<uint64_t>(groups) * tiles_per_group)
        return -1;
    if(k == 2048 && groups == 4 && tiles_per_group == 12 && m <= 8)
        return launch_coop_k32_d4_slcb_impl<12, 2048, 1536, 6>(
            args, groups, stream, tiles, tiles_per_group, m);
    if(k == 2048 && tiles_per_group == 8)
        return launch_coop_k32_d4_slcb_impl<8, 2048, 1024>(
            args, groups, stream, tiles, tiles_per_group, m);
    if(k == 768 && tiles_per_group == 16)
        return launch_coop_k32_d4_slcb_impl<16, 768, 2048>(
            args, groups, stream, tiles, tiles_per_group, m);
    return launch_coop_k32_d4_slcb_impl<>(
        args, groups, stream, tiles, tiles_per_group, m);
}
