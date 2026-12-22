// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// CK-owned INT8 NN device-argument provider. No host descriptor staging.
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"

namespace {
ck_tile::Int8NNDeviceLaunch common_launch(int g, int m, int n, int k)
{
    ck_tile::Int8NNDeviceLaunch args;
    args.groups     = g;
    args.summary.m  = m;
    args.summary.n  = n;
    args.summary.k  = k;
    args.summary.sa = k;
    args.summary.sb = n;
    args.summary.sc = n;
    return args;
}
} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_resolve_variant(int g, int m, int n, int k)
{
    ck_tile::Int8NNInspectLaunch args;
    static_cast<ck_tile::Int8NNDeviceLaunch&>(args) = common_launch(g, m, n, k);
    args.requested                                  = ck_tile::select_int8_nn_instance(g, m, n, k);
    const float status = ck_tile::launch_int8_nn_instance<ck_tile::bf16_t>(
        args.requested, args, ck_tile::stream_config{});
    return static_cast<int>(status < 0 ? ck_tile::Int8NNInstanceId::fallback : args.resolved);
}

extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_probe_variant(
    int variant, int g, int m, int n, int k)
{
    const auto* inst = ck_tile::find_int8_nn_instance(static_cast<std::uint32_t>(variant));
    if(inst == nullptr)
        return 0;
    ck_tile::Int8NNInspectLaunch args;
    static_cast<ck_tile::Int8NNDeviceLaunch&>(args) = common_launch(g, m, n, k);
    args.requested                                  = inst->id;
    const float status = ck_tile::launch_int8_nn_instance<ck_tile::bf16_t>(
        args.requested, args, ck_tile::stream_config{});
    if(status < 0)
        return 0;
    if(args.requested == ck_tile::Int8NNInstanceId::fallback)
        return (k >= 64) ? 1 : 0;
    return args.resolved == args.requested ? 1 : 0;
}

extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_run_device_args(
    int output_type,
    int variant,
    const void* device_args,
    const ck_tile_hcu_grouped_gemm_scales_v2* device_scales,
    int groups,
    int m,
    int n,
    int k,
    void* stream)
{
    auto args = common_launch(groups, m, n, k);
    args.view = {static_cast<const ck_tile::GemmTransKernelArg*>(device_args), device_scales};
    const ck_tile::stream_config config{static_cast<hipStream_t>(stream)};
    const auto instance = static_cast<ck_tile::Int8NNInstanceId>(variant);
    float status;
    if(output_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1)
        status = ck_tile::launch_int8_nn_instance<ck_tile::bf16_t>(instance, args, config);
    else
        status = ck_tile::launch_int8_nn_instance<ck_tile::fp16_t>(instance, args, config);
    return status < 0 ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1 : 0;
}
