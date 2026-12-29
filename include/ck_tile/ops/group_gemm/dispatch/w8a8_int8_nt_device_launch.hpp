// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_kernel.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_wasp_kernel.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_k_parallel_kernel.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w8a8_int8_nt_epilogue.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instances.hpp"

namespace ck_tile {

template <bool BF, class P, class Epi = GroupedInt8NtScaledWaspEpilogue<P, BF>>
int launch_w8a8_int8_nt_wasp(
    const void* args, const void* scales, int g, int m, int n, hipStream_t stream)
{
    const int mm = P::Transpose ? n : m, nn = P::Transpose ? m : n;
    const int mt = (mm + P::BM - 1) / P::BM, nt = (nn + P::BN - 1) / P::BN;
    const dim3 grid(mt * nt, 1, g);
    // MaskedM16's tuned kernel uses the FP16 scalar fallback. New LDS routes
    // keep the requested output format in their scalar fallback.
    constexpr bool fallback_bf =
        BF && !std::is_same_v<P, int8_nt_instances::ScaledRawM256N384MaskedM16>;
    using Kernel = GroupedInt8NtScaledWaspKernel<P, fallback_bf, Epi>;
    launch_kernel(stream_config{stream, false},
                  make_kernel<P::Threads, 1>(Kernel{},
                                             grid,
                                             dim3(P::Threads),
                                             0,
                                             static_cast<const GemmTransKernelArg*>(args),
                                             static_cast<const Int8NtScaleArgs*>(scales)));
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, class P>
int launch_w8a8_int8_nt_cooperative(
    const void* args, const void* scales, int groups, int m, int n, hipStream_t stream)
{
    using Kernel = GroupedInt8NtScaledTileKernel<P, BF>;
    dim3 grid(P::MFirst ? (m + P::BM - 1) / P::BM : (n + P::BN - 1) / P::BN,
              P::MFirst ? (n + P::BN - 1) / P::BN : (m + P::BM - 1) / P::BM,
              groups);
    if constexpr(P::MGroup > 0)
    {
        const int mt = (m + P::BM - 1) / P::BM, nt = (n + P::BN - 1) / P::BN;
        grid = dim3(((mt + P::MGroup - 1) / P::MGroup) * P::MGroup * nt, 1, groups);
    }
    launch_kernel(stream_config{stream, false},
                  make_kernel<P::Threads, P::MinBlocks>(
                      Kernel{},
                      grid,
                      dim3(P::Threads),
                      0,
                      static_cast<const GemmTransKernelArg*>(args),
                      static_cast<const Int8NtScaleArgs*>(scales)));
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, int Rows>
int launch_w8a8_int8_nt_k_parallel(
    const void* args, const void* scales, int g, int n, hipStream_t stream)
{
    using K = GroupedInt8NtScaledKParallelKernel<Rows, BF>;
    const stream_config config{stream, false};
    const dim3 grid((n + 3) / 4, 1, g);
    const dim3 threads(512);
    launch_kernel(config,
                  make_kernel<512, 1>(K{},
                                      grid,
                                      threads,
                                      0,
                                      static_cast<const GemmTransKernelArg*>(args),
                                      static_cast<const Int8NtScaleArgs*>(scales)));
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

} // namespace ck_tile
