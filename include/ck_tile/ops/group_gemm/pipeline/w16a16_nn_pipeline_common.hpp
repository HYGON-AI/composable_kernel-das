// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"

namespace ck_tile {

// A schedule owns instruction ordering. The pipeline owns the framework contract.
// Keep schedule selection at compile time; no runtime branch or tile loop is added.
template <typename Problem, typename Geometry, typename Accumulator>
struct Bf16NNMatrixPipelineTraits
{
    static constexpr bool IsV7UniformPipeline = true;
    static constexpr index_t BlockSize = Geometry::kThreads;
    static constexpr index_t KPerBlock =
        remove_cvref_t<typename Problem::BlockGemmShape>::kK;
    static constexpr bool UsePersistentKernel = false;
    static constexpr bool DoubleSmemBuffer = false;
    static constexpr bool Preshuffle = false;
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return Geometry::kLdsBytes;
    }
};

template <typename Schedule>
struct Bf16NNMatrixPipeline : Schedule
{
};

template <typename Schedule>
struct Bf16NNCooperativePipeline : Schedule
{
};

template <typename Schedule>
struct Bf16NNWavePrivatePipeline : Schedule
{
};

} // namespace ck_tile
