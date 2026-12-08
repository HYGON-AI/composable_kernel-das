// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include <cstdint>

namespace ck_tile {

// Generic 1D grouped-GEMM kernel wrapper mirroring Int8NNGemmKernel<Pipeline>.
template <class Pipeline, int FixedTilesPerGroup = 0>
struct Bf16NNDecodeGridKernel
{
    static constexpr int kBlockSize   = Pipeline::kBlockSize;
    static constexpr int kMinOccupancy = Pipeline::kMinOccupancy;

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args,
                                   int groups,
                                   int tiles_per_group) const
    {
        const uint32_t block = static_cast<uint32_t>(get_block_1d_id());
        int tpg;
        int group;
        int tile;
        if constexpr(FixedTilesPerGroup > 0)
        {
            tpg   = FixedTilesPerGroup;
            group = static_cast<int>(block / static_cast<uint32_t>(FixedTilesPerGroup));
            tile  = static_cast<int>(block % static_cast<uint32_t>(FixedTilesPerGroup));
        }
        else
        {
            tpg   = tiles_per_group;
            group = static_cast<int>(block) / tiles_per_group;
            tile  = static_cast<int>(block) - group * tiles_per_group;
            if(group >= groups)
                return;
        }
        const auto* descriptors = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& d = descriptors[group].group_karg;
        Pipeline::run_tile(d, tile, tpg);
    }
};

template <class Pipeline, int FixedTilesPerGroup = 0>
CK_TILE_HOST int launch_bf16_nn_decode_grid(void* args,
                                            int groups,
                                            hipStream_t stream,
                                            uint64_t tiles,
                                            int tiles_per_group)
{
    using Kernel = Bf16NNDecodeGridKernel<Pipeline, FixedTilesPerGroup>;
    const auto kernel = make_kernel<Kernel::kBlockSize, Kernel::kMinOccupancy>(
        Kernel{},
        dim3(static_cast<unsigned>(tiles)),
        dim3(Kernel::kBlockSize),
        Pipeline::kLdsBytes,
        cast_pointer_to_constant_address_space(args),
        groups,
        tiles_per_group);
    launch_kernel(stream_config{stream}, kernel);
    return 0;
}

} // namespace ck_tile
