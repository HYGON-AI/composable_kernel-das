// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
// Unified v2 C ABI for INT8 NN and INT8 NT row/column scale grouped GEMM.

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_selector.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_selector.hpp"
#include "ck_tile/host/device_prop.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_resolve_variant(int, int, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_probe_variant(int, int, int, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_run_device_args(
    int, int, const void*, const ck_tile_hcu_grouped_gemm_scales_v2*, int, int, int, int, void*);
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
extern "C" int ck_tile_w8a8_int8_nt_probe_private(
    unsigned, int, int, int, int, int, int, int, int, int);
extern "C" int ck_tile_w8a8_int8_nt_launch_private(
    unsigned, unsigned, const void*, const void*, int, int, int, hipStream_t);
#endif

namespace {

using Problem   = ck_tile_hcu_grouped_gemm_problem_v2;
using Launch    = ck_tile_hcu_grouped_gemm_launch_v2;
using Candidate = ck_tile_hcu_grouped_gemm_candidate_info_v2;
using Selection = ck_tile_hcu_grouped_gemm_selection_v2;

constexpr int UnsupportedArch = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1;
constexpr int Success         = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
constexpr int Invalid         = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
constexpr int Unsupported     = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
constexpr int Mismatch        = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1;
constexpr int InternalError   = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
constexpr auto V2Abi          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;

bool dispatch_trace_enabled()
{
    const char* value = std::getenv("CK_TILE_HCU_GROUPED_GEMM_DISPATCH_TRACE");
    return value != nullptr && value[0] != '0';
}

template <typename T>
int validate(const T* argument, uint32_t version)
{
    if(argument == nullptr)
        return Invalid;
    if(argument->struct_size < sizeof(T))
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1;
    if(argument->abi_version != version)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1;
    if(!std::all_of(std::begin(argument->reserved),
                    std::end(argument->reserved),
                    [](uint64_t reserved) { return reserved == 0; }))
        return Invalid;
    return Success;
}

int validate_launch_v2(const Launch* launch)
{
    const int status = validate(launch, V2Abi);
    if(status != Success)
        return status;
    if(launch->device_args == nullptr || launch->device_scales == nullptr)
        return Invalid;
    if(launch->device_quant_args != nullptr || launch->num_cu != 0)
        return Unsupported;
    return Success;
}

int validate_selection(Selection* out)
{
    if(out == nullptr)
        return Invalid;
    if(out->struct_size < sizeof(Selection))
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1;
    if(out->abi_version != CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION &&
       out->abi_version != V2Abi)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1;
    if(!std::all_of(std::begin(out->reserved),
                    std::end(out->reserved),
                    [](uint64_t reserved) { return reserved == 0; }))
        return Invalid;
    return Success;
}

// ============================================================================
// INT8 NN helpers
// ============================================================================

void format_nn_name(char* dst, unsigned capacity, uint32_t id)
{
    const bool fp16     = id >= CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2;
    const unsigned base = fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2
                               : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2;
    std::snprintf(dst,
                  capacity,
                  "ck.gg.gfx936.int8.NN.rowcol.%s.variant_%u",
                  fp16 ? "fp16" : "bf16",
                  id - base);
}

int validate_nn_problem(const Problem* p)
{
    constexpr unsigned Dense  = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2;
    constexpr unsigned Fp32Sc = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;

    if(p->group_count < 1 || p->group_count > 1024 || p->m.extent < 1 || p->n.extent < 1 ||
       p->k.extent < 1)
        return Invalid;
    if(p->problem_flags != 0 || (p->quant_flags & ~(Dense | Fp32Sc)) != 0 ||
       p->m.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       p->n.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       p->k.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       p->max_m != p->m.extent || p->max_stride_a != p->k.extent ||
       p->max_stride_b != p->n.extent || p->max_stride_c != p->n.extent)
        return Unsupported;
    if(p->m.extent > 16 * 65535 || p->n.extent > std::numeric_limits<int>::max() ||
       p->k.extent > std::numeric_limits<int>::max() || p->n.extent % 4 || p->k.extent % 4 ||
       p->m.extent * p->k.extent > std::numeric_limits<int>::max() ||
       p->n.extent * p->k.extent > std::numeric_limits<int>::max() ||
       p->m.extent * p->n.extent > std::numeric_limits<int>::max())
        return Unsupported;

    if(ck_tile::get_hcu_target_enum() != ck_tile::hcu_target_enum::gfx936)
        return UnsupportedArch;
    return Success;
}

int select_nn_core(const Problem* p, uint32_t& out_id, int& out_variant)
{
    const int status = validate_nn_problem(p);
    if(status != Success)
        return status;

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
    out_variant = ck_tile_hcu_grouped_gemm_int8_nn_resolve_variant(
        p->group_count,
        static_cast<int>(p->m.extent),
        static_cast<int>(p->n.extent),
        static_cast<int>(p->k.extent));
    if(!ck_tile::find_int8_nn_instance(static_cast<uint32_t>(out_variant)))
        return Unsupported;
    const uint32_t base =
        p->c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
            ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2
            : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2;
    out_id = base + static_cast<uint32_t>(out_variant);
    return Success;
#else
    (void)out_id;
    (void)out_variant;
    return UnsupportedArch;
#endif
}

// ============================================================================
// INT8 NT helpers
// ============================================================================

struct NtInstance
{
    uint32_t id;
    int32_t c_data_type;
    unsigned key;
    const char* name;
};

constexpr auto NtBase = ck_tile::Int8NtInstanceBase;

NtInstance find_nt_instance(uint32_t id)
{
    const auto key = ck_tile::int8_nt_instance_key(id);
    const char* name = ck_tile::int8_nt_instance_name(key);
    if(name == nullptr)
        return {};
    const bool is_fp16 = (id & ck_tile::Int8NtFp16Bit) != 0;
    return {id,
            is_fp16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2
                    : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2,
            static_cast<unsigned>(key),
            name};
}

void format_nt_name(char* out, const NtInstance& instance)
{
    const bool bf16 = instance.c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
    std::snprintf(out,
                  CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY,
                  "gfx936_w8a8_int8_nt_%s_%s",
                  bf16 ? "bf16" : "fp16",
                  instance.name);
}

struct NtProblemShape
{
    std::int32_t n;
    std::int32_t k;
    bool common;
    bool uniform;
    bool dense;
};

int validate_nt_problem(const Problem* p, NtProblemShape& shape)
{
    constexpr unsigned Empty  = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
    constexpr unsigned Ragged = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
    constexpr unsigned Dense  = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2;

    if(p->n.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       p->k.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1)
        return Unsupported;
    if(p->n.extent <= 0 || p->k.extent <= 0 ||
       p->n.extent > std::numeric_limits<int32_t>::max() ||
       p->k.extent > std::numeric_limits<int32_t>::max())
        return Unsupported;

    const int32_t n = static_cast<int32_t>(p->n.extent);
    const int32_t k = static_cast<int32_t>(p->k.extent);

    const bool common = p->m.kind == CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    const bool capacity =
        p->m.kind == CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1;
    const bool uniform = common && (p->problem_flags & (Empty | Ragged)) == 0;
    const bool dense   = (p->quant_flags & Dense) != 0;
    if((!common && !capacity) ||
       (common && (p->m.extent != p->max_m || (p->problem_flags & Ragged))) || p->max_m <= 0 ||
       p->max_m > p->m.extent || p->m.extent <= 0 || p->max_stride_a < k ||
       p->max_stride_b < k || p->max_stride_c < n || p->max_stride_a % 16 != 0 ||
       p->max_stride_b % 16 != 0 || p->max_stride_c % 4 != 0 ||
       (dense && (p->max_stride_a != k || p->max_stride_b != k || p->max_stride_c != n)))
        return Invalid;

    constexpr auto MaxSpan = std::numeric_limits<int32_t>::max();
    if(int64_t(p->max_m) * p->max_stride_a > MaxSpan ||
       int64_t(p->max_m) * p->max_stride_c > MaxSpan || int64_t(n) * p->max_stride_b > MaxSpan)
        return Unsupported;

    if(ck_tile::get_hcu_target_enum() != ck_tile::hcu_target_enum::gfx936)
        return UnsupportedArch;
    shape = {n, k, common, uniform, dense};
    return Success;
}

int select_nt_core(const Problem* p, NtInstance& instance)
{
    NtProblemShape shape{};
    const int status = validate_nt_problem(p, shape);
    if(status != Success)
        return status;

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
    (void)instance;
    return UnsupportedArch;
#else
    const auto [n, k, common, uniform, dense] = shape;
    constexpr auto MaxSpan = std::numeric_limits<std::int32_t>::max();
    ck_tile::GroupedGemmProblem summary{};
    summary.arch                     = ck_tile::GroupedGemmArch::gfx936;
    summary.layout                   = ck_tile::GroupedGemmLayout::nt;
    summary.group_count              = p->group_count;
    summary.m                        = common
                                           ? ck_tile::GroupedGemmDimensionSummary::Common(p->m.extent)
                                           : ck_tile::GroupedGemmDimensionSummary::DeviceLengthsWithCapacity(p->m.extent);
    summary.n                        = ck_tile::GroupedGemmDimensionSummary::Common(n);
    summary.k                        = ck_tile::GroupedGemmDimensionSummary::Common(k);
    summary.may_have_empty_groups =
        (p->problem_flags & CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1) != 0;
    summary.group_lengths_are_ragged =
        (p->problem_flags & CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1) != 0;
    if(!ck_tile::is_valid_w8a8_int8_nt_problem(summary))
        return Unsupported;

    const auto m       = p->max_m;
    const bool is_fp16 = p->c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;
    const bool native  = uniform && (m % 256 == 0 || m == 128 || m == 64 || m == 32) &&
                        n % 256 == 0 && k % 128 == 0 && k < 16384 &&
                        int64_t(256) * p->max_stride_a <= MaxSpan;
    ck_tile::Int8NtSelectionDomain domain{};
    domain.native_wasp          = native;
    domain.uniform_nonempty     = uniform;
    domain.raw_transposed       = p->max_stride_a < 16384;
    domain.dense_scalar_a       = dense;
    domain.fp16_output          = is_fp16;
    domain.contiguous_operands  = p->max_stride_a == k && p->max_stride_b == k &&
                                  p->max_stride_c == n;
    const auto id = ck_tile::select_int8_nt_instance(summary, m, ck_tile::get_num_cu(), domain);
    instance = find_nt_instance(id);
    return instance.id == 0 ? Unsupported : Success;
#endif
}

// ============================================================================
// Unified dispatch
// ============================================================================

struct SelectedPlan
{
    bool is_nt         = false;
    uint32_t id        = 0;
    int nn_variant     = 0;
    NtInstance nt_inst = {};
};

int validate_problem_common_v2(const Problem* p)
{
    const int status = validate(p, V2Abi);
    if(status != Success)
        return status;

    constexpr unsigned Empty  = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
    constexpr unsigned Ragged = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
    constexpr unsigned Dense  = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2;
    constexpr unsigned Packed = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_PACKED_B_AVAILABLE_V2;
    constexpr unsigned Zp     = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_ASYMMETRIC_ZERO_POINT_V2;
    constexpr unsigned Fp32Sc = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    constexpr unsigned KnownQ = Dense | Packed | Zp | Fp32Sc;

    if((p->problem_flags & ~(Empty | Ragged)) || (p->quant_flags & ~KnownQ) ||
       p->m.reserved != 0 || p->n.reserved != 0 || p->k.reserved != 0)
        return Invalid;

    if(p->a_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INVALID_V2 ||
       p->b_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INVALID_V2 ||
       p->c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INVALID_V2 ||
       p->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_INVALID_V1 ||
       p->quant_mode == CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_INVALID_V2 || p->group_count <= 0 ||
       p->k_batch <= 0 || p->group_size < 0)
        return Invalid;

    if(p->group_size != 0 && p->quant_mode != CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_GROUPWISE_K_V2)
        return Invalid;

    if((p->quant_flags & (Packed | Zp)) != 0 || p->k_batch != 1 ||
       p->a_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2 ||
       p->b_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2 ||
       (p->c_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2 &&
        p->c_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2) ||
       p->quant_mode != CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2)
        return Unsupported;

    if(p->layout != CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1 &&
       p->layout != CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1)
        return Unsupported;

    return Success;
}

int select_core(const Problem* p, SelectedPlan& plan)
{
    const int status = validate_problem_common_v2(p);
    if(status != Success)
        return status;

    if(p->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1)
    {
        plan.is_nt = false;
        return select_nn_core(p, plan.id, plan.nn_variant);
    }
    if(p->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1)
    {
        plan.is_nt     = true;
        const int rc   = select_nt_core(p, plan.nt_inst);
        plan.id        = plan.nt_inst.id;
        return rc;
    }
    return Unsupported;
}

int write_selection(const SelectedPlan& plan, Selection* out)
{
    const int status = validate_selection(out);
    if(status != Success)
        return status;
    const uint32_t out_size = out->struct_size;
    *out                    = {};
    out->struct_size        = out_size;
    out->abi_version        = V2Abi;
    out->instance_id        = plan.id;
    out->reason             = plan.is_nt ? CK_TILE_HCU_GROUPED_GEMM_SELECTION_W8A8_INT8_NT_V2
                                         : CK_TILE_HCU_GROUPED_GEMM_SELECTION_INT8_NN_V2;
    if(plan.is_nt)
        format_nt_name(out->instance_name, plan.nt_inst);
    else
        format_nn_name(out->instance_name, sizeof(out->instance_name), plan.id);
    return Success;
}

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_select_device_args_v2(const Problem* problem,
                                                              Selection* selection)
{
    try
    {
        SelectedPlan plan{};
        const int status = select_core(problem, plan);
        return status == Success ? write_selection(plan, selection) : status;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_query_instance_v2(uint32_t id, Candidate* out)
{
    try
    {
        const int status = validate(out, V2Abi);
        if(status != Success)
            return status;

        if((id & NtBase) != 0)
        {
#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
            (void)id;
            return UnsupportedArch;
#else
            const auto instance = find_nt_instance(id);
            if(instance.id == 0)
                return Unsupported;
            const uint32_t out_size = out->struct_size;
            *out                    = {};
            out->struct_size        = out_size;
            out->abi_version        = V2Abi;
            out->instance_id        = id;
            out->architecture_mask  = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
            out->a_data_type_mask   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
            out->b_data_type_mask   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
            out->c_data_type_mask =
                instance.c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
                    ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2
                    : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V2;
            out->layout_mask     = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1;
            out->quant_mode_mask = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_ROW_COL_V2;
            out->contract_flags  = 0u;
            out->workspace_bytes = 0u;
            format_nt_name(out->canonical_name, instance);
            return Success;
#endif
        }

        const bool fp16     = id >= CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2;
        const unsigned base = fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2
                                   : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2;
        if(id < base || !ck_tile::find_int8_nn_instance(id - base))
            return Unsupported;
#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
        return UnsupportedArch;
#else
        const uint32_t out_size = out->struct_size;
        *out                    = {};
        out->struct_size        = out_size;
        out->abi_version        = V2Abi;
        out->instance_id        = id;
        out->architecture_mask  = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
        out->a_data_type_mask   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
        out->b_data_type_mask   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
        out->c_data_type_mask   = fp16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V2
                                       : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2;
        out->layout_mask        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1;
        out->quant_mode_mask    = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_ROW_COL_V2;
        out->contract_flags     = CK_TILE_HCU_GROUPED_GEMM_CONTRACT_ROWCOL_SCALE_V2 |
                              CK_TILE_HCU_GROUPED_GEMM_CONTRACT_INT8_ALIGNED_V2 |
                              (fp16 ? CK_TILE_HCU_GROUPED_GEMM_CONTRACT_OUTPUT_FP16_V2
                                    : CK_TILE_HCU_GROUPED_GEMM_CONTRACT_OUTPUT_BF16_V2);
        out->workspace_bytes = 0u;
        format_nn_name(out->canonical_name, sizeof(out->canonical_name), id);
        return Success;
#endif
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_workspace_size_v2(const Problem* problem,
                                                          std::size_t* workspace_bytes)
{
    try
    {
        if(workspace_bytes == nullptr)
            return Invalid;
        SelectedPlan plan{};
        const int status = select_core(problem, plan);
        if(status != Success)
            return status;
        *workspace_bytes = 0u;
        return Success;
    }
    catch(...)
    {
        return InternalError;
    }
}

namespace {

int probe_nn_core(const Problem* p, uint32_t req_id, SelectedPlan& plan)
{
    const int status = validate_nn_problem(p);
    if(status != Success)
        return status;

    if((req_id & NtBase) != 0)
        return Unsupported;
    const bool fp16 = req_id >= CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2;
    const unsigned base = fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2
                               : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2;
    if(req_id < base || (req_id - base) >= 1000u)
        return Unsupported;
    const uint32_t variant_u32 = req_id - base;
    if(!ck_tile::find_int8_nn_instance(variant_u32))
        return Unsupported;
    const int32_t expected_c = fp16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2
                                    : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
    if(p->c_data_type != expected_c)
        return Unsupported;
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
    if(!ck_tile_hcu_grouped_gemm_int8_nn_probe_variant(static_cast<int>(variant_u32),
                                                        p->group_count,
                                                        static_cast<int>(p->m.extent),
                                                        static_cast<int>(p->n.extent),
                                                        static_cast<int>(p->k.extent)))
        return Unsupported;
    plan.is_nt      = false;
    plan.id         = req_id;
    plan.nn_variant = static_cast<int>(variant_u32);
    return Success;
#else
    return UnsupportedArch;
#endif
}

int probe_nt_core(const Problem* p, uint32_t req_id, SelectedPlan& plan)
{
    NtProblemShape shape{};
    const int status = validate_nt_problem(p, shape);
    if(status != Success)
        return status;

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
    (void)req_id;
    (void)plan;
    return UnsupportedArch;
#else
    const NtInstance inst = find_nt_instance(req_id);
    if(inst.id == 0 || inst.c_data_type != p->c_data_type)
        return Unsupported;
    const int ok = ck_tile_w8a8_int8_nt_probe_private(inst.key,
                                                      p->group_count,
                                                      static_cast<int>(p->max_m),
                                                      shape.n,
                                                      shape.k,
                                                      p->max_stride_a,
                                                      p->max_stride_b,
                                                      p->max_stride_c,
                                                      shape.uniform ? 1 : 0,
                                                      shape.dense ? 1 : 0);
    if(!ok)
        return Unsupported;
    plan.is_nt   = true;
    plan.id      = inst.id;
    plan.nt_inst = inst;
    return Success;
#endif
}

int probe_validated_plan(const Problem* p, uint32_t req_id, SelectedPlan& plan)
{
    if(p->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1)
        return probe_nn_core(p, req_id, plan);
    return probe_nt_core(p, req_id, plan);
}

int run_plan_core(const Problem* problem,
                  const Launch* launch,
                  Selection* selection,
                  const SelectedPlan& plan)
{
    if(launch->expected_instance_id != 0 && launch->expected_instance_id != plan.id)
        return Mismatch;

    if(selection != nullptr)
    {
        const int status = write_selection(plan, selection);
        if(status != Success)
            return status;
    }

    if(!plan.is_nt)
    {
        if(reinterpret_cast<uintptr_t>(launch->device_args) % 8 != 0 ||
           reinterpret_cast<uintptr_t>(launch->device_scales) %
                   alignof(ck_tile_hcu_grouped_gemm_scales_v2) !=
               0)
            return Invalid;
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
        const int legacy_out_dtype =
            problem->c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
                ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1
                : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1;
        return ck_tile_hcu_grouped_gemm_int8_nn_run_device_args(
            legacy_out_dtype,
            plan.nn_variant,
            launch->device_args,
            static_cast<const ck_tile_hcu_grouped_gemm_scales_v2*>(launch->device_scales),
            problem->group_count,
            static_cast<int>(problem->m.extent),
            static_cast<int>(problem->n.extent),
            static_cast<int>(problem->k.extent),
            launch->stream);
#else
        return UnsupportedArch;
#endif
    }

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
    (void)problem;
    return UnsupportedArch;
#else
    const auto output_type =
        plan.nt_inst.c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
            ? ck_tile::int8_output_types::Bf16
            : ck_tile::int8_output_types::Fp16;
    const auto n = static_cast<int32_t>(problem->n.extent);
    const auto k = static_cast<int32_t>(problem->k.extent);
    int status   = ck_tile_w8a8_int8_nt_launch_private(output_type,
                                                 plan.nt_inst.key,
                                                 launch->device_args,
                                                 launch->device_scales,
                                                 problem->group_count,
                                                 problem->max_m,
                                                 n,
                                                 static_cast<hipStream_t>(launch->stream));
    status       = status == 0 ? Success : InternalError;
    if(dispatch_trace_enabled() || status != Success)
    {
        char instance_name_buf[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
        format_nt_name(instance_name_buf, plan.nt_inst);
        std::fprintf(stderr,
                     "CK_W8A8_INT8_NT_GROUPED_GEMM_DISPATCH status=%d instance_id=%u "
                     "instance_name=%s c_data_type=%d group_count=%d max_m=%d n=%d k=%d "
                     "quant_flags=%u\n",
                     status,
                     plan.id,
                     instance_name_buf,
                     problem->c_data_type,
                     problem->group_count,
                     problem->max_m,
                     n,
                     k,
                     problem->quant_flags);
    }
    return status;
#endif
}

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_run_device_args_v2(const Problem* problem,
                                                          const Launch* launch,
                                                          Selection* selection)
{
    try
    {
        int status = validate_launch_v2(launch);
        if(status != Success)
            return status;

        SelectedPlan plan{};
        status = select_core(problem, plan);
        if(status != Success)
            return status;
        return run_plan_core(problem, launch, selection, plan);
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" std::size_t ck_tile_hcu_grouped_gemm_device_args_size_v2()
{
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT) || \
    defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
    return sizeof(ck_tile::GemmTransKernelArg);
#else
    return 0;
#endif
}

extern "C" int ck_tile_hcu_grouped_gemm_list_candidates_v2(
    uint32_t* instance_ids, std::size_t capacity, std::size_t* count)
{
    try
    {
        if(count == nullptr || (capacity > 0 && instance_ids == nullptr))
            return Invalid;
        std::size_t total = 0;
        auto emit_id      = [&](uint32_t id) {
            if(instance_ids != nullptr && total < capacity)
                instance_ids[total] = id;
            ++total;
        };
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
        for(const auto& inst : ck_tile::int8_nn_instances)
        {
            const uint32_t v = static_cast<uint32_t>(inst.id);
            emit_id(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2 + v);
            emit_id(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2 + v);
        }
#endif
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
        for(auto key : ck_tile::int8_nt_instance_keys)
        {
            emit_id(ck_tile::int8_nt_public_id(key, false));
            emit_id(ck_tile::int8_nt_public_id(key, true));
        }
#endif
        *count = total;
        return Success;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_probe_instance_v2(
    const Problem* problem,
    uint32_t req_id,
    ck_tile_hcu_grouped_gemm_candidate_probe_v2* probe)
{
    try
    {
        const int status = validate(probe, V2Abi);
        if(status != Success)
            return status;
        if(problem == nullptr)
            return Invalid;
        const uint32_t out_size = probe->struct_size;
        *probe                  = {};
        probe->struct_size      = out_size;
        probe->abi_version      = V2Abi;
        probe->instance_id      = req_id;
        probe->support_status   = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;

        bool found_meta = false;
        if((req_id & NtBase) != 0)
        {
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
            const NtInstance info_inst = find_nt_instance(req_id);
            if(info_inst.id != 0)
            {
                found_meta               = true;
                probe->architecture_mask = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
                probe->a_data_type_mask  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
                probe->b_data_type_mask  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
                probe->c_data_type_mask =
                    info_inst.c_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
                        ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2
                        : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V2;
                probe->layout_mask     = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1;
                probe->quant_mode_mask = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_ROW_COL_V2;
                probe->contract_flags  = 0u;
                probe->workspace_bytes = 0u;
                format_nt_name(probe->canonical_name, info_inst);
            }
#endif
        }
        else
        {
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
            const bool fp16 = req_id >= CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2;
            const unsigned base = fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2
                                       : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2;
            if(req_id >= base && (req_id - base) < 1000u &&
               ck_tile::find_int8_nn_instance(req_id - base) != nullptr)
            {
                found_meta               = true;
                probe->architecture_mask = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
                probe->a_data_type_mask  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
                probe->b_data_type_mask  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
                probe->c_data_type_mask  = fp16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V2
                                                : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2;
                probe->layout_mask     = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1;
                probe->quant_mode_mask = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_ROW_COL_V2;
                probe->contract_flags  = CK_TILE_HCU_GROUPED_GEMM_CONTRACT_ROWCOL_SCALE_V2 |
                                        CK_TILE_HCU_GROUPED_GEMM_CONTRACT_INT8_ALIGNED_V2 |
                                        (fp16 ? CK_TILE_HCU_GROUPED_GEMM_CONTRACT_OUTPUT_FP16_V2
                                              : CK_TILE_HCU_GROUPED_GEMM_CONTRACT_OUTPUT_BF16_V2);
                probe->workspace_bytes = 0u;
                format_nn_name(probe->canonical_name, sizeof(probe->canonical_name), req_id);
            }
#endif
        }

        const int vstat = validate_problem_common_v2(problem);
        if(vstat == Invalid ||
           vstat == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1 ||
           vstat == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1)
        {
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_INVALID_ARGUMENT_V1;
            return vstat == Invalid ? Success : vstat;
        }
        if(vstat != Success || !found_meta)
        {
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
            return Success;
        }

        SelectedPlan plan{};
        const int pstat = probe_validated_plan(problem, req_id, plan);
        if(pstat == Success)
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
        else if(pstat == UnsupportedArch)
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_ARCH_V1;
        else
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
        return Success;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_run_instance_v2(const Problem* problem,
                                                        uint32_t instance_id,
                                                        const Launch* launch,
                                                        Selection* selection)
{
    try
    {
        int status = validate_launch_v2(launch);
        if(status != Success)
            return status;

        status = validate_problem_common_v2(problem);
        if(status != Success)
            return status;
        SelectedPlan plan{};
        status = probe_validated_plan(problem, instance_id, plan);
        if(status != Success)
            return status;
        return run_plan_core(problem, launch, selection, plan);
    }
    catch(...)
    {
        return InternalError;
    }
}
