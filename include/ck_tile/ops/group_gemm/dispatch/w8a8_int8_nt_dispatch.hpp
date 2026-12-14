// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_device_launch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instances.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"

namespace ck_tile {

template <bool BF>
int dispatch_w8a8_int8_nt_instance(unsigned instance,
                                   const void* args,
                                   const void* scales,
                                   int g,
                                   int m,
                                   int n,
                                   hipStream_t stream)
{
    using namespace ck_tile::int8_nt_instances;
    switch(static_cast<Int8NtInstanceKey>(instance))
    {
#define CK_INT8_NT_LAUNCH_COOPERATIVE(name, ...)                       \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_cooperative<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_NT_LAUNCH_WASP(name, ...)                              \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_wasp<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_NT_LAUNCH_PAIRED_WASP(name, ...)                       \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_wasp<BF, __VA_ARGS__, GroupedInt8NtPairedStoreEpilogue<__VA_ARGS__, BF>>( \
            args, scales, g, m, n, stream);
#define CK_INT8_NT_LAUNCH_K_PARALLEL(name, rows)                       \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_k_parallel<BF, rows>(args, scales, g, n, stream);
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) CK_INT8_NT_LAUNCH_##kind(name, __VA_ARGS__)
#include "instances/w8a8_int8/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
#undef CK_INT8_NT_LAUNCH_K_PARALLEL
#undef CK_INT8_NT_LAUNCH_PAIRED_WASP
#undef CK_INT8_NT_LAUNCH_WASP
#undef CK_INT8_NT_LAUNCH_COOPERATIVE
    case Int8NtInstanceKey::none:
    default: return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }
}

} // namespace ck_tile
