// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <cstdint>
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nn_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_mmac_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_matrix_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_wave_private_pipeline.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace ck_tile {

enum class Int8NNInstanceId : int
{
#define CK_TILE_INT8_NN_INSTANCE(Symbol, Id, Name, ...) Symbol = Id,
#include "instances/w8a8_int8/w8a8_int8_nn_instances.inc"
#undef CK_TILE_INT8_NN_INSTANCE
};

struct Int8NNInstance
{
    Int8NNInstanceId id;
    const char* trace_name;
};

inline constexpr Int8NNInstance int8_nn_instances[] = {
#define CK_TILE_INT8_NN_INSTANCE(Symbol, Id, Name, ...) {Int8NNInstanceId::Symbol, Name},
#include "instances/w8a8_int8/w8a8_int8_nn_instances.inc"
#undef CK_TILE_INT8_NN_INSTANCE
};

constexpr const Int8NNInstance* find_int8_nn_instance(std::uint32_t id)
{
    for (const auto& instance : int8_nn_instances)
        if (static_cast<std::uint32_t>(instance.id) == id)
            return &instance;
    return nullptr;
}



// Shape guards inspect only this host-visible common summary. Tensor pointers
// are not dereferenced here. Alignment/strides are declared by the v2 contract.
struct Int8NNDeviceLaunch
{
    Int8NNDecodeArgs summary{};
    int groups = 0;
    Int8NNDeviceArgsView view{};
    bool empty() const { return groups == 0; }
    int size() const { return groups; }
    const Int8NNDecodeArgs& operator[](int) const { return summary; }
    const Int8NNDecodeArgs* begin() const { return &summary; }
    const Int8NNDecodeArgs* end() const { return &summary + 1; }
};

struct Int8NNInspectLaunch : Int8NNDeviceLaunch
{
    mutable Int8NNInstanceId resolved = Int8NNInstanceId::fallback;
    Int8NNInstanceId requested        = Int8NNInstanceId::fallback;
};

// Resolve the existing configuration guards without launching a kernel.
template <class Pipeline>
inline float launch_int8_nn_grid(const Int8NNInspectLaunch& args, const stream_config&)
{
    using Fallback = Int8NNMmacPipeline<
        Int8NNProblem<Int8NNTileShape<64, 64, 64, 2, 2>, typename Pipeline::OutDataType, void>>;
    args.resolved =
        std::is_same_v<Pipeline, Fallback> ? Int8NNInstanceId::fallback : args.requested;
    return 0;
}

template <class P, class = void>
struct Int8NNMinBlocksPerCu
{
    static constexpr int value = 1;
};
template <class P>
struct Int8NNMinBlocksPerCu<P, std::void_t<decltype(P::kMinBlocksPerCu)>>
{
    static constexpr int value = P::kMinBlocksPerCu;
};

template <class Pipeline>
inline float launch_int8_nn_grid(const Int8NNDeviceLaunch& args, const stream_config& stream)
{
    using Grid = Int8NNGemmKernel<Pipeline>;
    return launch_kernel(stream,
                         make_kernel<Grid::kBlockSize, Int8NNMinBlocksPerCu<Pipeline>::value>(
                             Int8NNDeviceArgsKernel<Pipeline>{},
                             Grid::GridSize(args.groups, args.summary.m, args.summary.n),
                             Grid::BlockSize(),
                             0,
                             args.view));
}



template <class Pipeline>
inline float launch_int8_nn_grid(const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    using Kernel = Int8NNGemmKernel<Pipeline>;
    DeviceMem workspace(args.size() * sizeof(Int8NNDecodeArgs));
    HIP_CHECK_ERROR(hipMemcpyAsync(workspace.GetDeviceBuffer(),
                                   args.data(),
                                   args.size() * sizeof(Int8NNDecodeArgs),
                                   hipMemcpyHostToDevice,
                                   s.stream_id_));
    const dim3 grid = Kernel::GridSize(static_cast<int>(args.size()), args[0].m, args[0].n);
    return launch_kernel(
        s,
        make_kernel<Kernel::kBlockSize, 1>(Kernel{},
                                grid,
                                Kernel::BlockSize(),
                                0,
                                static_cast<const Int8NNDecodeArgs*>(workspace.GetDeviceBuffer())));
}


#ifndef CK_INT8_NN_BM
#define CK_INT8_NN_BM 64
#define CK_INT8_NN_BN 64
#define CK_INT8_NN_WM 2
#define CK_INT8_NN_WN 2
#endif
#ifndef CK_INT8_NN_BK
#define CK_INT8_NN_BK 64
#endif

using Int8NNFallbackTile =
    Int8NNTileShape<CK_INT8_NN_BM, CK_INT8_NN_BN, CK_INT8_NN_BK, CK_INT8_NN_WM, CK_INT8_NN_WN>;

template <typename OutDataType = bf16_t, class Args>
inline float launch_int8_nn_mmac(const Args& args, const stream_config& s)
{
    using Problem = Int8NNProblem<Int8NNFallbackTile, OutDataType, void>;
    return launch_int8_nn_grid<Int8NNMmacPipeline<Problem>>(args, s);
}

template <typename OutDataType, int BM, int BN, int WN, int LSU,
          int Band, bool SlcB = false, class Options = DefaultWavePrivateOptions>
using Int8NNWaveInstance = Int8NNWavePrivateLsuPipeline<
    Int8NNProblem<Int8NNTileShape<BM, BN, Int8NNNativeMmac::K, 1, WN, LSU>,
                  OutDataType,
                  Int8NNWaveOptions<Band, SlcB, Options>>>;

template <typename OutDataType = bf16_t, class Options = ScaledPairDecodeOptions>
using Int8NNScaledPairDecode =
    Int8NNWaveInstance<OutDataType, 32, 64, 1, 4, 1, true, Options>;

template <typename OutDataType = bf16_t, class Options = ScaledPairDecodeOptions, class Args>
inline float launch_int8_nn_scaled_pair_decode(
    const Args& args, const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.m != 32 || d.n % 64 || d.k < 512 || d.k % 256 ||
            d.sa != d.k || d.sb != d.n || d.sc != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % Int8NNNativeMmac::DirectLoadBytes || reinterpret_cast<uintptr_t>(d.b) % Int8NNNativeMmac::DirectLoadBytes ||
            reinterpret_cast<uintptr_t>(d.c) % 8)
            return launch_int8_nn_grid<Int8NNWaveInstance<OutDataType, 32, 64, 1, 4, 1, true, DefaultWavePrivateOptions>>(args, s);
    return launch_int8_nn_grid<Int8NNScaledPairDecode<OutDataType, Options>>(args, s);
}

template <bool SlcB = false, bool VectorA = true, bool PairK = false, typename OutDataType = bf16_t>
using Int8NNVectorADecode =
    Int8NNWaveInstance<OutDataType, 32, 64, 1, 4, 1, SlcB, VectorADecodeOptions<VectorA, PairK>>;

template <typename OutDataType = bf16_t, bool SlcB = false, bool VectorA = true, bool PairK = false, class Args>
inline float launch_int8_nn_vector_a_decode(
    const Args& args, const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.m != 32 || d.k < 512 || d.k % 256 ||
            d.sa != d.k || d.sb != d.n || d.sc != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % Int8NNNativeMmac::DirectLoadBytes || reinterpret_cast<uintptr_t>(d.b) % Int8NNNativeMmac::DirectLoadBytes ||
            reinterpret_cast<uintptr_t>(d.c) % 4)
            return launch_int8_nn_grid<Int8NNWaveInstance<OutDataType, 32, 64, 1, 4, 1, SlcB, DefaultWavePrivateOptions>>(args, s);
    return launch_int8_nn_grid<Int8NNVectorADecode<SlcB, VectorA, PairK, OutDataType>>(args, s);
}

template <class Problem, class Args>
inline float launch_int8_nn_matrix(const Args& args,
                                   const stream_config& s)
{
    using Tile = typename Problem::Tile;
    using Config = typename Problem::Options;
    using OutDataType = typename Problem::OutDataType;
    if (args.empty())
        return -1;
    constexpr int kAlignment = Config::Pad ? Tile::kK / 2 : Tile::kK;
    constexpr int nAlignment = Config::Pad ? Int8NNNativeMmac::DirectLoadBytes : Tile::kN;
    for (const auto& d : args)
        if (d.k < kAlignment || d.k % kAlignment || d.n % nAlignment ||
            d.sa != d.k || d.sb != d.n || reinterpret_cast<uintptr_t>(d.a) % Int8NNNativeMmac::DirectLoadBytes ||
            reinterpret_cast<uintptr_t>(d.b) % Int8NNNativeMmac::DirectLoadBytes)
            return -1;
    if constexpr (Config::LongKPolicy >= 10)
    {
        if (args[0].m % Tile::kM || args[0].k < 8 * Tile::kK || args[0].k % (4 * Tile::kK))
            return launch_int8_nn_mmac<OutDataType>(args, s);
    }
    else if constexpr (Config::V7Schedule)
    {
        if (args[0].m % Tile::kM || args[0].k < 8 * Tile::kK)
        {
            using ShortProblem = Int8NNProblem<Tile, OutDataType, typename Config::Short>;
            return launch_int8_nn_matrix<ShortProblem>(args, s);
        }
    }
    return launch_int8_nn_grid<Int8NNMatrixPipeline<Problem>>(args, s);
}

template <class Problem, class Args>
inline float launch_int8_nn_decode_matrix64(const Args& args,
                                            const stream_config& s)
{
    using Tile = typename Problem::Tile;
    using Config = typename Problem::Options;
    using OutDataType = typename Problem::OutDataType;
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < 8 * Tile::kK || d.k % Tile::kK || d.n % Tile::kN || d.sa != d.k || d.sb != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % Int8NNNativeMmac::DirectLoadBytes || reinterpret_cast<uintptr_t>(d.b) % Int8NNNativeMmac::DirectLoadBytes)
            return launch_int8_nn_mmac<OutDataType>(args, s);
    if constexpr (Config::StoreColumns == 4)
        for (const auto& d : args)
            if (d.sc % 4 || reinterpret_cast<uintptr_t>(d.c) % 8)
            {
                using Fallback = Int8NNProblem<Tile, OutDataType, Int8NNDecode64Options<Config::Band, 0>>;
                return launch_int8_nn_decode_matrix64<Fallback>(args, s);
            }
    return launch_int8_nn_grid<Int8NNDecodeMatrix64Pipeline<Problem>>(args, s);
}

template <class Pipeline, class Args>
inline float launch_int8_nn_wave_private_lsu(const Args& args,
                                             const stream_config& s)
{
    using Tile = typename Pipeline::Tile;
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < 2 * Tile::kK || d.k % (Tile::kK / 2) || d.n % Int8NNNativeMmac::DirectLoadBytes || d.sa != d.k || d.sb != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % 8 || reinterpret_cast<uintptr_t>(d.b) % Int8NNNativeMmac::DirectLoadBytes)
            return launch_int8_nn_mmac<typename Pipeline::OutDataType>(args, s);
    return launch_int8_nn_grid<Pipeline>(args, s);
}

template <class Pipeline, class Args>
inline float launch_int8_nn_full_tile_vector_wave(const Args& args, const stream_config& s)
{
    using Tile = typename Pipeline::Tile;
    for (const auto& arg : args)
        if (arg.m != Tile::kM || arg.n % Tile::kN ||
            arg.k % (2 * Tile::kK * Tile::kWK) ||
            reinterpret_cast<uintptr_t>(arg.a) % Int8NNNativeMmac::DirectLoadBytes)
            return launch_int8_nn_mmac<typename Pipeline::OutDataType>(args, s);
    return launch_int8_nn_wave_private_lsu<Pipeline>(args, s);
}



inline const char* int8_nn_instance_name(Int8NNInstanceId id)
{
    const auto* instance = find_int8_nn_instance(static_cast<std::uint32_t>(id));
    return instance ? instance->trace_name : "invalid";
}

template <typename OutDataType = bf16_t, class Args>
inline float launch_int8_nn_instance(Int8NNInstanceId id, const Args& args, const stream_config& s)
{
    switch (id)
    {
#define CK_TILE_INT8_NN_INSTANCE(Symbol, Id, Name, ...) \
    case Int8NNInstanceId::Symbol: { __VA_ARGS__ }
#include "instances/w8a8_int8/w8a8_int8_nn_instances.inc"
#undef CK_TILE_INT8_NN_INSTANCE
    }
    return launch_int8_nn_mmac<OutDataType>(args, s);
}

} // namespace ck_tile
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_selector.hpp"

namespace ck_tile {

template <class OutDataType, class Args>
bool try_int8_nn_optimized(const Args& args, const stream_config& s, float& ms)
{
    if (args.empty() || std::getenv("CK_INT8_NN_OPT_DISABLE"))
        return false;
    const auto& f = args[0];
    const int g = static_cast<int>(args.size());
    const char* requested = std::getenv("CK_INT8_NN_EXPERIMENT");

    for (const auto& d : args)
    {
        if (d.M != f.M || d.N != f.N || d.K != f.K || d.k_batch != 1 || d.stride_A != d.K ||
            d.stride_B != d.N || d.stride_E != d.N || !d.scale_a_ptr || !d.scale_b_ptr ||
            reinterpret_cast<std::uintptr_t>(d.a_ptr) % 4 ||
            reinterpret_cast<std::uintptr_t>(d.b_ptr) % 4)
            return false;
    }
    int device = 0;
    hipDeviceProp_t props{};
    HIP_CHECK_ERROR(hipGetDevice(&device));
    HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));
    if (std::strncmp(props.gcnArchName, "gfx936", 6) != 0)
        return false;

    std::vector<Int8NNDecodeArgs> packed;
    packed.reserve(args.size());
    for (const auto& d : args)
        packed.push_back({static_cast<const signed char*>(d.a_ptr),
                          static_cast<const signed char*>(d.b_ptr),
                          d.e_ptr,
                          static_cast<const float*>(d.scale_a_ptr),
                          static_cast<const float*>(d.scale_b_ptr),
                          d.M,
                          d.N,
                          d.K,
                          d.stride_A,
                          d.stride_B,
                          d.stride_E});

    if (requested)
    {
        for (const auto& instance : int8_nn_instances)
        {
            if (instance.id != Int8NNInstanceId::fallback &&
                std::strcmp(requested, instance.trace_name) == 0)
            {
                std::cout << "INT8_NN_EXPERIMENT " << instance.trace_name << std::endl;
                ms = launch_int8_nn_instance<OutDataType>(instance.id, packed, s);
                return true;
            }
        }
        // Unknown/retired requests never silently benchmark a different candidate.
        throw std::invalid_argument("Unsupported INT8 NN configuration");
    }

    const auto selected = select_int8_nn_instance(g, f.M, f.N, f.K);
    if (s.log_level_ > 0 || std::getenv("CK_INT8_NN_TRACE_ROUTE"))
        std::cout << "INT8_NN_OPT route=" << int8_nn_instance_name(selected)
                  << " variant=" << static_cast<int>(selected) << std::endl;
    ms = launch_int8_nn_instance<OutDataType>(selected, packed, s);
    return true;
}

} // namespace ck_tile
