// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

// --- grouped_gemm_v7_bf16_nn_tail128_device_args.cpp ---
namespace v7_tu_0 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// P6f independent experimental instance 5013; attribute contract in selector.
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_fulltile_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_packed_device_args(
    void* args, int groups, hipStream_t stream, std::uint64_t tiles,
    ck_tile::index_t tiles_per_group)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    return v7_tail_launch::launch<GemmConfigV7Tail128, Row, Row, Row, Bf16, Bf16, float,
        Bf16, true, 128, 16, 8, v7_tail_launch::StoreMode::TransposedWideWave>(args, groups, tiles, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_k_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group, int fixed_k)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(fixed_k == 2048)
    {
        if(groups == 4 && tiles_per_group == 24)
            return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,0,24,12>(args,groups,tiles,tiles_per_group,stream);
        if(groups == 8 && tiles_per_group == 16)
            return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,0,16,8>(args,groups,tiles,tiles_per_group,stream);
    }
    return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}
} // namespace v7_tu_0

// --- grouped_gemm_v7_bf16_nn_tail256_device_args.cpp ---
namespace v7_tu_1 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// P6f independent experimental instance 5016; attribute contract in selector.
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_fulltile_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_k_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group, int fixed_k)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(fixed_k == 768)
    {
        if(groups == 4 && tiles_per_group == 16)
            return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,48,16,8>(args,groups,tiles,tiles_per_group,stream);
        return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,48>(args,groups,tiles,tiles_per_group,stream);
    }
    if(fixed_k == 1536)
        return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,96>(args,groups,tiles,tiles_per_group,stream);
    if(fixed_k == 2048)
    {
        if(groups == 8 && tiles_per_group == 6)
            return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,128,6,6>(args,groups,tiles,tiles_per_group,stream);
        return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,128>(args,groups,tiles,tiles_per_group,stream);
    }
    return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}
} // namespace v7_tu_1
