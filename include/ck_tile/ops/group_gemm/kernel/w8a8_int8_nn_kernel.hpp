// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"

#include <hip/hip_runtime.h>
#include <vector>

namespace ck_tile {

// Maps workgroup (blockIdx.x, blockIdx.y) to (mi, ni) output tile indices with optional
// M-band (Band > 1) or N-band (Band < 0) spatial locality swizzling.
template <int BM, int BN, int Band = 1>
struct Int8NNTilePartitioner
{
    CK_TILE_DEVICE static void GetOutputTileIndex(int& mi, int& ni, int m, int n)
    {
        if constexpr (Band > 1)
        {
            const int mt     = (m + BM - 1) / BM;
            const int nt     = n / BN;
            const int linear = mi * nt + ni;
            const int band   = linear / (nt * Band);
            const int rem    = mt - band * Band;
            const int h      = rem < Band ? rem : Band;
            const int in     = linear - band * nt * Band;
            mi               = band * Band + in % h;
            ni               = in / h;
        }
        else if constexpr (Band < 0)
        {
            constexpr int NBand = -Band;
            const int mt        = (m + BM - 1) / BM;
            const int nt        = n / BN;
            const int linear    = mi * nt + ni;
            const int nband     = linear / (mt * NBand);
            const int rem_n     = nt - nband * NBand;
            const int w         = rem_n < NBand ? rem_n : NBand;
            const int in        = linear - nband * mt * NBand;
            ni                  = nband * NBand + in % w;
            mi                  = in / w;
        }
    }
};

// Host-to-device kernel descriptor for uniform-shape scaled INT8 NN grouped GEMM.
struct Int8NNDecodeArgs
{
    const signed char* a;
    const signed char* b;
    void* c;
    const float* scale_a;
    const float* scale_b;
    int m, n, k, sa, sb, sc;
};

using Int8NNKernelArgs = Int8NNDecodeArgs;

// Kernel wrapper mirroring ck_tile::GroupedGemmKernel: defines GridSize/BlockSize and invokes Pipeline.
template <class Pipeline>
struct Int8NNGemmKernel
{
    using Tile = typename Pipeline::Tile;
    static constexpr int kBlockSize = Tile::Threads;

    CK_TILE_HOST static dim3 GridSize(int g, int m, int n)
    {
        return dim3{static_cast<unsigned>((n + Tile::kN - 1) / Tile::kN),
                    static_cast<unsigned>((m + Tile::kM - 1) / Tile::kM),
                    static_cast<unsigned>(g)};
    }

    CK_TILE_HOST static dim3 BlockSize() { return dim3{kBlockSize}; }

    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const { Pipeline{}(args); }
};

// View the unchanged public GEMM argument array directly in the compute kernel.
// No conversion kernel, staging allocation, descriptor upload or CPU readback.
struct Int8NNDeviceArgsView
{
    const GemmTransKernelArg* groups;
    const ck_tile_hcu_grouped_gemm_scales_v2* scales;
    CK_TILE_DEVICE Int8NNDecodeArgs operator[](unsigned group) const
    {
        const auto& d     = groups[group].group_karg;
        const auto& scale = scales[group];
        return {static_cast<const signed char*>(d.as_ptr[0]),
                static_cast<const signed char*>(d.bs_ptr[0]),
                d.e_ptr,
                scale.scale_a,
                scale.scale_b,
                d.M,
                d.N,
                d.K,
                d.stride_As[0],
                d.stride_Bs[0],
                d.stride_E};
    }
};

template <class Pipeline>
struct Int8NNDeviceArgsKernel
{
    CK_TILE_DEVICE void operator()(Int8NNDeviceArgsView args) const { Pipeline{}(args); }
};

} // namespace ck_tile
