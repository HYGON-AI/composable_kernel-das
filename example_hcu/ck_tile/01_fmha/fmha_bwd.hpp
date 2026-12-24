// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd.

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_bwd_kernel.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "mask.hpp"
#include "bias.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_bwd_fp32_short.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_bwd_fp32_long.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_bwd_half.hpp"

#include <algorithm>
#include <functional>
#include <iostream>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>

namespace fmha_fp32 = ck_tile::fmha_fp32;
namespace fmha_half = ck_tile::fmha_half;

struct FmhaBwdFp32
{
};

struct FmhaBwdTf32 : FmhaBwdFp32
{
};

struct FmhaBwdFp16
{
};

struct FmhaBwdBf16
{
};

struct FmhaBwdBf16Fp32KV
{
};

template <typename DataType>
struct FmhaBwdTypeConfig;

template <>
struct FmhaBwdTypeConfig<FmhaBwdFp32>
{
    using QDataType             = float;
    using KDataType             = float;
    using VDataType             = float;
    using GemmDataType          = float;
    using BiasDataType          = float;
    using LSEDataType           = float;
    using AccDataType           = float; // data type for gemm accumulation
    using DDataType             = float;
    using RandValOutputDataType = uint8_t;
    using ODataType             = float;
    using OGradDataType         = float;
    using QGradDataType         = float;
    using KGradDataType         = float;
    using VGradDataType         = float;
    using BiasGradDataType      = float;
};

template <>
struct FmhaBwdTypeConfig<FmhaBwdTf32> : FmhaBwdTypeConfig<FmhaBwdFp32>
{
};

template <>
struct FmhaBwdTypeConfig<FmhaBwdFp16>
{
    using QDataType             = ck_tile::half_t;
    using KDataType             = ck_tile::half_t;
    using VDataType             = ck_tile::half_t;
    using GemmDataType          = ck_tile::half_t;
    using BiasDataType          = ck_tile::half_t;
    using LSEDataType           = float;
    using AccDataType           = float; // data type for gemm accumulation
    using DDataType             = float;
    using RandValOutputDataType = uint8_t;
    using ODataType             = ck_tile::half_t;
    using OGradDataType         = ck_tile::half_t;
    using QGradDataType         = ck_tile::half_t;
    using KGradDataType         = ck_tile::half_t;
    using VGradDataType         = ck_tile::half_t;
    using BiasGradDataType      = ck_tile::half_t;
};

template <>
struct FmhaBwdTypeConfig<FmhaBwdBf16>
{
    using QDataType             = ck_tile::bf16_t;
    using KDataType             = ck_tile::bf16_t;
    using VDataType             = ck_tile::bf16_t;
    using GemmDataType          = ck_tile::bf16_t;
    using BiasDataType          = ck_tile::bf16_t;
    using LSEDataType           = float;
    using AccDataType           = float; // data type for gemm accumulation
    using DDataType             = float;
    using RandValOutputDataType = uint8_t;
    using ODataType             = ck_tile::bf16_t;
    using OGradDataType         = ck_tile::bf16_t;
    using QGradDataType         = ck_tile::bf16_t;
    using KGradDataType         = ck_tile::bf16_t;
    using VGradDataType         = ck_tile::bf16_t;
    using BiasGradDataType      = ck_tile::bf16_t;
};

// Keep dK/dV in FP32 until the caller has reduced query-head groups.
template <>
struct FmhaBwdTypeConfig<FmhaBwdBf16Fp32KV> : FmhaBwdTypeConfig<FmhaBwdBf16>
{
    using KGradDataType = float;
    using VGradDataType = float;
};

struct FmhaMasks
{
    using NoMask      = ck_tile::GenericAttentionMask<false>;
    using GenericMask = ck_tile::GenericAttentionMask<true, true>;
    using CausalMask  = ck_tile::GenericAttentionMask<true, false>;
};

// runtime args, some will passed to karg, some will used to compute grids/blocks
struct fmha_bwd_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* bias_ptr; // bias or alibi_slope pointer
    const void* o_ptr;
    const void* lse_ptr;
    const void* do_ptr;
    void* d_ptr;
    void* rand_val_ptr;
    void* dq_ptr;
    void* dk_ptr;
    void* dv_ptr;
    void* dbias_ptr;
    void* workspace_ptr;
    const void*
        sink_ptr; // sink scores [nhead] in log-space (LSEDataType); nullptr disables sink
    void* d_sink_ptr; // [nhead] accumulator; zero before each independent call, nullptr disables it

    // Usage notes for sequence length pointer parameters:
    //
    // [Note: Define "Group mode" vs "Batch mode" here if possible, e.g., "Group mode handles
    // MQA/GQA..."]
    //
    // With padding:
    //   Group mode:
    //     - seqstart_q_ptr, seqstart_k_ptr: Record cumulative physical (including padding) sequence
    //       lengths. [array size: batch + 1]
    //     - seqlen_q_ptr/seqlen_k_ptr: Records logical (excluding padding) length for each
    //       sequence. [array size: batch]
    //     - cu_seqlen_q_ptr/cu_seqlen_k_ptr: Records cumulative logical (excluding padding)
    //       sequence lengths. [array size: batch + 1]
    //     - seqlen_q_ptr (per-sequence) and cu_seqlen_q_ptr (cumulative logical) are mutually
    //       exclusive. Use one set, not both.
    //
    //   Batch mode:
    //     - cu_seqlen_q_ptr/cu_seqlen_k_ptr: Records cumulative logical (excluding padding)
    //     sequence lengths. [array size: batch + 1]
    //     - seqstart_* and seqlen_* pointers must be nullptr.
    //
    // Without padding:
    //   (Note: Physical length equals logical length)
    //
    //   Group mode:
    //     - seqstart_q_ptr, seqstart_k_ptr: Record cumulative physical sequence lengths. [array
    //     size: batch + 1]
    //     - seqlen_q_ptr/seqlen_k_ptr and cu_seqlen_q_ptr/cu_seqlen_k_ptr must be nullptr.
    //
    //   Batch mode:
    //     - All sequence length pointers (seqstart_*, seqlen_*, cu_seqlen_*) must be nullptr.
    //
    const void* seqstart_q_ptr =
        nullptr; // Cumulative physical sequence length array [batch + 1]. (Used in Group mode)
    const void* seqstart_k_ptr =
        nullptr; // Cumulative physical sequence length array [batch + 1]. (Used in Group mode)
    const void* seqlen_q_ptr = nullptr;    // Per-sequence logical (excluding padding) length array
                                           // [batch]. (Used in Group mode with padding)
    const void* seqlen_k_ptr = nullptr;    // Per-sequence logical (excluding padding) length array
                                           // [batch]. (Used in Group mode with padding)
    const void* cu_seqlen_q_ptr = nullptr; // Cumulative logical (excluding padding) sequence length
                                           // array [batch + 1]. (Used with padding)
    const void* cu_seqlen_k_ptr = nullptr; // Cumulative logical (excluding padding) sequence length
                                           // array [batch + 1]. (Used with padding)
    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t max_seqlen_k;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;
    float scale;
    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_bias; // if alibi, b*h need set this to h, 1*h need set this to 0
    ck_tile::index_t stride_o;
    ck_tile::index_t stride_randval;
    ck_tile::index_t stride_do;
    ck_tile::index_t stride_dq;
    ck_tile::index_t stride_dk;
    ck_tile::index_t stride_dv;
    ck_tile::index_t stride_dbias;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_bias;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t nhead_stride_randval;
    ck_tile::index_t nhead_stride_do;
    ck_tile::index_t nhead_stride_lsed;
    ck_tile::index_t nhead_stride_dq;
    ck_tile::index_t nhead_stride_dk;
    ck_tile::index_t nhead_stride_dv;
    ck_tile::index_t nhead_stride_dbias;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_bias;
    ck_tile::index_t batch_stride_o;
    ck_tile::index_t batch_stride_randval;
    ck_tile::index_t batch_stride_do;
    ck_tile::index_t batch_stride_lsed;
    ck_tile::index_t batch_stride_dq;
    ck_tile::index_t batch_stride_dk;
    ck_tile::index_t batch_stride_dv;
    ck_tile::index_t batch_stride_dbias;
    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t mask_type;
    float p_drop;
    float p_undrop;
    std::variant<std::pair<uint64_t, uint64_t>, std::pair<const void*, const void*>>
        drop_seed_offset;
    ck_tile::index_t debug_dump_mode = 0;
};

inline ck_tile::FmhaBwdLengths fmha_bwd_lengths(const fmha_bwd_args& a)
{
    return {static_cast<const int32_t*>(a.seqlen_q_ptr),
            static_cast<const int32_t*>(a.seqlen_k_ptr),
            static_cast<const int32_t*>(a.cu_seqlen_q_ptr),
            static_cast<const int32_t*>(a.cu_seqlen_k_ptr)};
}

// The dot kernel already computes D = sum(O * dO) * p_undrop. One block per
// query head reduces -exp(sink - LSE) * D in a fixed order across all batches.
// A single writer per head preserves the upstream additive output contract.
template <bool Group>
struct FmhaBwdSinkGrad
{
    CK_TILE_DEVICE void operator()(const float* sink,
                                   const float* lse,
                                   const float* delta,
                                   float* grad,
                                   int batches,
                                   int sq,
                                   int batch_stride,
                                   int head_stride,
                                   const int32_t* starts,
                                   ck_tile::FmhaBwdLengths lengths) const
    {
        const int h = blockIdx.x;
        const int i = threadIdx.x;
        float sum   = 0.f;
        for(int b = 0; b < batches; ++b)
        {
            const float score = sink[h];
            if(score > -ck_tile::numeric<float>::infinity())
            {
                const auto base = (Group ? starts[b] : static_cast<ck_tile::long_index_t>(b) * batch_stride)
                                + static_cast<ck_tile::long_index_t>(h) * head_stride;
                const int n = lengths.queries(b, Group ? starts[b + 1] - starts[b] : sq);
                for(int q = i; q < n; q += 256)
                {
                    const float d = delta[base + q];
                    if(d != 0.f)
                        sum -= expf(score - lse[base + q]) * d;
                }
            }
        }
        __shared__ float partial[256];
        partial[i] = sum;
        for(int stride = 128; stride > 0; stride /= 2)
        {
            __syncthreads();
            if(i < stride)
                partial[i] += partial[i + stride];
        }
        if(i == 0)
            grad[h] += partial[0];
    }
};

template <typename FmhaBwdDQDKDVKernel>
auto fmha_bwd_dq_dk_dv_create_kargs_and_grids(fmha_bwd_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    // HCU移植: 旧 fmha_bwd_kernel.hpp 用外部 fp32 dq_acc(=workspace_ptr) + 独立 convert_dq
    //          回写 dq，其 MakeKargs 接口与上游新版 MakeKargsImpl(内核内直接管理 dq、persistent
    //          batch、sink) 不同。这里把 dq_acc 视作与 dq 同形的连续 fp32 缓冲
    //          [batch, nhead_q, seqlen_q, hdim_q]，非确定性单 split。group 模式下 args.seqlen_q
    //          已是各 batch padding 后的总长（见 launcher::init），故 nhead_stride 用它即可。
    const ck_tile::index_t stride_dq_acc       = args.hdim_q;
    const ck_tile::index_t nhead_stride_dq_acc = args.seqlen_q * args.hdim_q;
    const ck_tile::index_t batch_stride_dq_acc = args.nhead_q * args.seqlen_q * args.hdim_q;
    const ck_tile::index_t split_stride_dq_acc =
        batch_stride_dq_acc * (FmhaBwdDQDKDVKernel::kIsGroupMode ? 1 : args.batch);
    auto kargs = [&] {
        // create group mode kernel arguments
        if constexpr(FmhaBwdDQDKDVKernel::kIsGroupMode)
        {
            return FmhaBwdDQDKDVKernel::MakeKargs(args.q_ptr,
                                                  args.k_ptr,
                                                  args.v_ptr,
                                                  args.bias_ptr,
                                                  args.lse_ptr,
                                                  args.do_ptr,
                                                  args.d_ptr,
                                                  args.rand_val_ptr,
                                                  args.dk_ptr,
                                                  args.dv_ptr,
                                                  args.dbias_ptr,
                                                  args.workspace_ptr,
                                                  args.seqstart_q_ptr,
                                                  args.seqstart_k_ptr,
                                                  args.seqlen_k_ptr,
                                                  args.hdim_q,
                                                  args.hdim_v,
                                                  args.nhead_q,
                                                  args.nhead_q / args.nhead_k,
                                                  args.scale,
                                                  args.stride_q,
                                                  args.stride_k,
                                                  args.stride_v,
                                                  args.stride_bias,
                                                  args.stride_randval,
                                                  args.stride_do,
                                                  stride_dq_acc,
                                                  args.stride_dk,
                                                  args.stride_dv,
                                                  args.stride_dbias,
                                                  args.nhead_stride_q,
                                                  args.nhead_stride_k,
                                                  args.nhead_stride_v,
                                                  args.nhead_stride_bias,
                                                  args.nhead_stride_randval,
                                                  args.nhead_stride_do,
                                                  args.nhead_stride_lsed,
                                                  nhead_stride_dq_acc,
                                                  args.nhead_stride_dk,
                                                  args.nhead_stride_dv,
                                                  args.nhead_stride_dbias,
                                                  split_stride_dq_acc,
                                                  args.window_size_left,
                                                  args.window_size_right,
                                                  args.mask_type,
                                                  args.p_drop,
                                                  args.drop_seed_offset,
                                                  args.debug_dump_mode);
        }
        else
        { // create batch mode kernel arguments
            return FmhaBwdDQDKDVKernel::MakeKargs(args.q_ptr,
                                                  args.k_ptr,
                                                  args.v_ptr,
                                                  args.bias_ptr,
                                                  args.lse_ptr,
                                                  args.do_ptr,
                                                  args.d_ptr,
                                                  args.rand_val_ptr,
                                                  args.dk_ptr,
                                                  args.dv_ptr,
                                                  args.dbias_ptr,
                                                  args.workspace_ptr,
                                                  args.seqlen_q,
                                                  args.seqlen_k,
                                                  args.hdim_q,
                                                  args.hdim_v,
                                                  args.nhead_q,
                                                  args.nhead_q / args.nhead_k,
                                                  args.scale,
                                                  args.stride_q,
                                                  args.stride_k,
                                                  args.stride_v,
                                                  args.stride_bias,
                                                  args.stride_randval,
                                                  args.stride_do,
                                                  stride_dq_acc,
                                                  args.stride_dk,
                                                  args.stride_dv,
                                                  args.stride_dbias,
                                                  args.nhead_stride_q,
                                                  args.nhead_stride_k,
                                                  args.nhead_stride_v,
                                                  args.nhead_stride_bias,
                                                  args.nhead_stride_randval,
                                                  args.nhead_stride_do,
                                                  args.nhead_stride_lsed,
                                                  nhead_stride_dq_acc,
                                                  args.nhead_stride_dk,
                                                  args.nhead_stride_dv,
                                                  args.nhead_stride_dbias,
                                                  args.batch_stride_q,
                                                  args.batch_stride_k,
                                                  args.batch_stride_v,
                                                  args.batch_stride_bias,
                                                  args.batch_stride_randval,
                                                  args.batch_stride_do,
                                                  args.batch_stride_lsed,
                                                  batch_stride_dq_acc,
                                                  args.batch_stride_dk,
                                                  args.batch_stride_dv,
                                                  args.batch_stride_dbias,
                                                  split_stride_dq_acc,
                                                  args.window_size_left,
                                                  args.window_size_right,
                                                  args.mask_type,
                                                  args.p_drop,
                                                  args.drop_seed_offset,
                                                  args.debug_dump_mode);
        }
    }();

    kargs.lengths = fmha_bwd_lengths(args);
    kargs.o_ptr = args.o_ptr;
    kargs.stride_o = args.stride_o;
    kargs.nhead_stride_o = args.nhead_stride_o;
    kargs.batch_stride_o = args.batch_stride_o;
    dim3 grids = FmhaBwdDQDKDVKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_k);
    return ck_tile::make_tuple(kargs, grids);
}

template <typename FmhaBwdOGradDotOKernel>
auto fmha_bwd_dot_do_o_create_kargs_and_grids(fmha_bwd_args args)
{
    auto kargs = [&] {
        // create group mode kernel arguments
        // HCU移植: 旧 OGradDotO MakeKargs 无 lse/sink/d_sink/nhead_q/seqlen_q_ptr 等新参，
        //          D 与 LSE 共享 [nhead, seqlen_q] 布局，故 d 的 stride 复用 lsed。
        if constexpr(FmhaBwdOGradDotOKernel::kIsGroupMode)
        {
            return FmhaBwdOGradDotOKernel::MakeKargs(args.o_ptr,
                                                     args.do_ptr,
                                                     args.d_ptr,
                                                     args.p_undrop,
                                                     args.seqstart_q_ptr,
                                                     args.hdim_v,
                                                     args.stride_do,
                                                     args.stride_o,
                                                     args.nhead_stride_do,
                                                     args.nhead_stride_o,
                                                     args.nhead_stride_lsed);
        }
        else
        { // create batch mode kernel arguments
            return FmhaBwdOGradDotOKernel::MakeKargs(args.o_ptr,
                                                     args.do_ptr,
                                                     args.d_ptr,
                                                     args.p_undrop,
                                                     args.seqlen_q,
                                                     args.hdim_v,
                                                     args.stride_do,
                                                     args.stride_o,
                                                     args.nhead_stride_do,
                                                     args.nhead_stride_o,
                                                     args.nhead_stride_lsed,
                                                     args.batch_stride_do,
                                                     args.batch_stride_o,
                                                     args.batch_stride_lsed);
        }
    }();

    kargs.lengths = fmha_bwd_lengths(args);
    dim3 grids = FmhaBwdOGradDotOKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q);
    return ck_tile::make_tuple(kargs, grids);
}

template <typename FmhaBwdConvertQGradKernel>
auto fmha_bwd_convert_dq_create_kargs_and_grids(fmha_bwd_args args)
{
    auto kargs = [&] {
        // create group mode kernel arguments
        // HCU移植: dq_acc 布局须与 dq_dk_dv 写入端一致（连续 fp32，stride=hdim_q）。
        const ck_tile::index_t stride_dq_acc       = args.hdim_q;
        const ck_tile::index_t nhead_stride_dq_acc = args.seqlen_q * args.hdim_q;
        const ck_tile::index_t batch_stride_dq_acc = args.nhead_q * args.seqlen_q * args.hdim_q;
        const ck_tile::index_t split_stride_dq_acc =
            batch_stride_dq_acc * (FmhaBwdConvertQGradKernel::kIsGroupMode ? 1 : args.batch);
        if constexpr(FmhaBwdConvertQGradKernel::kIsGroupMode)
        {
            return FmhaBwdConvertQGradKernel::MakeKargs(args.workspace_ptr,
                                                        args.dq_ptr,
                                                        args.seqstart_q_ptr,
                                                        args.seqstart_k_ptr,
                                                        args.hdim_q,
                                                        args.stride_dq,
                                                        stride_dq_acc,
                                                        args.nhead_stride_dq,
                                                        nhead_stride_dq_acc,
                                                        split_stride_dq_acc);
        }
        else
        { // create batch mode kernel arguments
            return FmhaBwdConvertQGradKernel::MakeKargs(args.workspace_ptr,
                                                        args.dq_ptr,
                                                        args.seqlen_q,
                                                        args.seqlen_k,
                                                        args.hdim_q,
                                                        args.stride_dq,
                                                        stride_dq_acc,
                                                        args.nhead_stride_dq,
                                                        nhead_stride_dq_acc,
                                                        args.batch_stride_dq,
                                                        batch_stride_dq_acc,
                                                        split_stride_dq_acc);
        }
    }();

    kargs.lengths = fmha_bwd_lengths(args);
    dim3 grids = FmhaBwdConvertQGradKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q);
    return ck_tile::make_tuple(kargs, grids);
}

// this is used to pattern-match internl kernel implementation, not to instantiate kernel
template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
          typename FmhaMask_,
          typename FmhaDropout_,
          ck_tile::BlockAttentionBiasEnum BiasEnum_,
          bool kHasBiasGrad_,
          ck_tile::index_t kPadD_,
          ck_tile::index_t kPadDv_,
          bool kIsDeterministic_,
          bool kUseTrLoad_,
          ck_tile::index_t MaxSeqLenQ_,
          ck_tile::index_t kN0>
struct fmha_bwd_dq_dk_dv_traits_
{
    using FmhaDropout = FmhaDropout_;
    static constexpr bool kIsDeterministic = kIsDeterministic_;
    static constexpr bool kHasBiasGrad = kHasBiasGrad_;
    static constexpr auto BiasEnum = BiasEnum_;
    static constexpr bool kIsGroupMode = kIsGroupMode_;
};

template <typename Traits_, typename Arch = void>
float fmha_bwd_dq_dk_dv_(const ck_tile::stream_config&, fmha_bwd_args);

template <typename Traits_, typename Arch = void>
void fmha_bwd_dq_dk_dv_oneshot_(const ck_tile::stream_config&, fmha_bwd_args);

template <typename Traits_, typename Arch = void>
std::string fmha_bwd_dq_dk_dv_get_name_();
template <typename Traits_, typename Arch = void>
int fmha_bwd_dq_dk_dv_maxq_();
struct fmha_bwd_traits;
template <typename Traits_, typename Arch = void>
size_t fmha_bwd_dq_dk_dv_dq_ws_host_size_(int batch_size);
// `total_seqlen_q_padded` is total q tokens across all batches (incl. per-batch padding):
//   - batch mode: max_batch * seqlen_q
//   - group mode: seqstart_q[batch] (== varlen q tensor's first dim)
template <typename Traits_, typename Arch = void>
size_t fmha_bwd_dq_dk_dv_dq_ws_device_upper_bound_(ck_tile::index_t max_batch,
                                                   ck_tile::index_t hdim_q,
                                                   ck_tile::index_t nhead_q,
                                                   ck_tile::index_t total_seqlen_q_padded,
                                                   ck_tile::index_t max_seqlen_k);
template <typename Traits_, typename Arch = void>
size_t fmha_bwd_dq_dk_dv_dq_prepare_ws_host_(void* cpu_ws,
                                             ck_tile::index_t batch_size,
                                             ck_tile::index_t hdim_q,
                                             ck_tile::index_t nhead_q,
                                             ck_tile::index_t seqlen_q,
                                             ck_tile::index_t seqlen_k,
                                             const ck_tile::index_t* seqstart_qs,
                                             const ck_tile::index_t* seqstart_ks);
template <typename Traits_, typename Arch = void>
bool fmha_bwd_dq_dk_dv_needs_zero_dq_acc_();

template <ck_tile::index_t HDim_, typename DataType_, bool kIsGroupMode_, bool kPadS_, bool kPadDv_>
struct fmha_bwd_dot_do_o_traits_
{
    static constexpr ck_tile::index_t HDim = HDim_;
    using DataType                         = ck_tile::remove_cvref_t<DataType_>;
    static constexpr bool kIsGroupMode     = kIsGroupMode_;
    static constexpr bool kPadS            = kPadS_;
    static constexpr bool kPadDv           = kPadDv_;
};

template <typename Traits_, typename Arch = void>
float fmha_bwd_dot_do_o_(const ck_tile::stream_config&, fmha_bwd_args);

template <typename Traits_, typename Arch = void>
void fmha_bwd_dot_do_o_oneshot_(const ck_tile::stream_config&, fmha_bwd_args);

template <typename Traits_, typename Arch = void>
std::string fmha_bwd_dot_do_o_get_name_();

template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
          bool kPadS_,
          bool kPadD_,
          bool kIsDeterministic_>
struct fmha_bwd_convert_dq_traits_
{
};

template <typename Traits_, typename Arch = void>
float fmha_bwd_convert_dq_(const ck_tile::stream_config&, fmha_bwd_args);

template <typename Traits_, typename Arch = void>
void fmha_bwd_convert_dq_oneshot_(const ck_tile::stream_config&, fmha_bwd_args);

template <typename Traits_, typename Arch = void>
std::string fmha_bwd_convert_dq_get_name_();

// Traits that are used to dispatch different kernel implementations for fmha backward
struct fmha_bwd_traits
{
    int seqlen_q;
    int seqlen_k;
    int batch;
    int max_seqlen_q;
    int max_seqlen_k;
    int hdim_q;
    int hdim_v;
    int nhead_q;
    int nhead_k;
    std::string data_type;
    bool is_group_mode;
    mask_enum mask_type;
    bias_enum bias_type; // 0:no bias, 1:elementwise bias, 2:alibi. sync with BlockAttentionBiasEnum
    bool has_dbias;
    bool has_dropout;
    bool is_store_randval;
    bool is_deterministic;
    bool has_sink_grad = false; // FP32 always uses an ordered per-head reduction when requested
    // TODO: padding check is inside this api
};

template <typename T0 /*dot_do_o_trait*/,
          typename T1 /*dq_dk_dv_trait*/,
          typename T2 /*convert_dq_trait*/,
          typename Arch>
float fmha_bwd_(const ck_tile::stream_config& s,
                fmha_bwd_args a,
                size_t ds_budget = 0,
                uint8_t* debug_d_recomputed = nullptr)
{
    using Dropout = typename T1::FmhaDropout;
    if constexpr(std::is_base_of_v<FmhaBwdFp32, typename T0::DataType>)
    {
        if(a.d_sink_ptr && !a.sink_ptr)
            return -1;
    }
    else if(a.sink_ptr || a.d_sink_ptr)
    {
        std::cerr << "Backward sink arguments are only supported for FP32/TF32.\n";
        return -1;
    }
#if !defined(CK_TILE_FMHA_BWD_FP32_DEBUG_DUMP)
    if constexpr(T1::kIsGroupMode || std::is_base_of_v<FmhaBwdFp32, typename T0::DataType>)
    {
        if(a.debug_dump_mode != 0)
        {
            std::cerr << "Enable FMHA_BWD_FP32_DEBUG_DUMP to inspect FP32 or group tensors\n";
            return -1;
        }
    }
#endif
    if(!ck_tile::validate_fmha_dropout_args(
           a, T1::kIsGroupMode, Dropout::IsDropout, Dropout::IsStoreRandval, Dropout::IsLoadRandval))
    {
        std::cerr << "fmha_bwd: invalid dropout probability, seed/offset or randval layout\n";
        return -1;
    }
    // The dot kernel and replay must use the same FP32 keep probability.
    a.p_undrop = 1.f - a.p_drop;
    if constexpr(!std::is_same_v<T2, void>)
    {
        auto dot_do_o = [=](const ck_tile::stream_config& s_) {
            if(a.max_seqlen_q > 0)
                fmha_bwd_dot_do_o_oneshot_<T0, Arch>(s_, a);
        };
        using Gfx936 = std::integral_constant<ck_tile::hcu_target_enum, ck_tile::hcu_target_enum::gfx936>;
        using Gfx938 = std::integral_constant<ck_tile::hcu_target_enum, ck_tile::hcu_target_enum::gfx938>;
        if constexpr((std::is_same_v<Arch, Gfx936> || std::is_same_v<Arch, Gfx938>) &&
                     (std::is_same_v<typename T0::DataType, FmhaBwdFp16> ||
                      std::is_same_v<typename T0::DataType, FmhaBwdBf16>) &&
                     (T0::HDim == 64 || T0::HDim == 128) && T1::kIsGroupMode &&
                     T1::BiasEnum == ck_tile::BlockAttentionBiasEnum::NO_BIAS &&
                     (!Dropout::IsDropout ||
                      std::is_same_v<Dropout, ck_tile::BlockDropoutBwdReplayHcu<false>>) &&
                     !T1::kHasBiasGrad && !T1::kIsDeterministic)
        {
            constexpr int D     = T0::HDim;
            constexpr bool bf16 = std::is_same_v<typename T0::DataType, FmhaBwdBf16>;
            const bool causal   = a.mask_type == static_cast<int>(mask_enum::mask_top_left) &&
                                a.window_size_left < 0 && a.window_size_right == 0;
            // Keep byte offsets within the signed 32-bit dQ atomic range.
            const auto qh = int64_t(a.seqlen_q) * D;
            const auto kh = int64_t(a.seqlen_k) * D;
            if((causal || a.mask_type == static_cast<int>(mask_enum::no_mask)) &&
               a.hdim_q == D && a.hdim_v == D && a.nhead_q == a.nhead_k &&
               a.seqlen_q > 0 && a.seqlen_k > 0 && a.max_seqlen_k > 0 &&
               qh <= INT32_MAX / static_cast<int>(sizeof(float)) &&
               a.seqstart_q_ptr && a.seqstart_k_ptr && !a.cu_seqlen_q_ptr &&
               !a.cu_seqlen_k_ptr && !a.seqlen_q_ptr && !a.seqlen_k_ptr &&
               !a.sink_ptr && !a.d_sink_ptr && !a.debug_dump_mode && a.workspace_ptr &&
               a.lse_ptr && a.d_ptr && a.stride_q == D && a.stride_k == D && a.stride_v == D &&
               a.stride_do == D && a.stride_o == D && a.stride_dq == D && a.stride_dk == D &&
               a.stride_dv == D && a.nhead_stride_lsed == a.seqlen_q &&
               a.nhead_stride_q == qh && a.nhead_stride_do == qh && a.nhead_stride_o == qh &&
               a.nhead_stride_dq == qh && a.nhead_stride_k == kh && a.nhead_stride_v == kh &&
               a.nhead_stride_dk == kh && a.nhead_stride_dv == kh)
            {
                using Kernel = fmha_half::PackedBackward<D, bf16, Dropout::IsDropout>;
                if(s.log_level_ > 0)
                    std::cout << ", fmha_bwd_d" << D << (bf16 ? "_bf16" : "_fp16")
                              << "_group_fused_b64x16" << (Dropout::IsDropout ? "_replay" : "")
                              << std::flush;
                if(causal)
                    return Kernel::template launch<Arch, true>(s, a, debug_d_recomputed);
                return Kernel::template launch<Arch, false>(s, a, debug_d_recomputed);
            }
        }
        if constexpr((std::is_same_v<Arch, Gfx936> || std::is_same_v<Arch, Gfx938>) &&
                     std::is_base_of_v<FmhaBwdFp32, typename T0::DataType> &&
                     (T0::HDim == 64 || T0::HDim == 128) && !T1::kIsGroupMode &&
                     T1::BiasEnum == ck_tile::BlockAttentionBiasEnum::NO_BIAS && !Dropout::IsDropout)
        {
            constexpr int D       = T0::HDim;
            constexpr bool tf32   = std::is_same_v<typename T0::DataType, FmhaBwdTf32>;
            constexpr auto suffix = tf32 ? "_tf32_" : "_fp32_";
            if(a.hdim_q == D && a.hdim_v == D && a.seqlen_q > 0 && a.seqlen_k > 0 &&
               !a.cu_seqlen_q_ptr && !a.cu_seqlen_k_ptr && !a.seqlen_q_ptr &&
               !a.seqlen_k_ptr && !a.d_sink_ptr && !a.debug_dump_mode)
            {
                constexpr bool gfx936 = std::is_same_v<Arch, Gfx936>;
                const bool causal =
                    (a.mask_type == static_cast<int>(mask_enum::mask_top_left) ||
                     a.mask_type == static_cast<int>(mask_enum::mask_bottom_right)) &&
                    a.window_size_left < 0 && a.window_size_right == 0;
                if(fmha_fp32::use_vector_bwd<D, gfx936, tf32>(a, causal))
                {
                    using Full = fmha_fp32::LongBackward<D, 32, true, false, tf32>;
                    using Causal = fmha_fp32::LongBackward<D, 32, true, true, tf32>;
                    const auto dot = fmha_fp32::RowDot<D>::template make<Arch>(a);
                    if(s.log_level_ > 0)
                        std::cout << ", fmha_bwd_dot_do_o_d" << D << suffix << "row"
                                  << "@fmha_bwd_d" << D << suffix << std::flush;
                    if constexpr(D == 128 || !gfx936)
                    {
                        const int passes = a.workspace_ptr
                                               ? fmha_fp32::head_passes<gfx936, tf32, D>(
                                                     a.batch, a.nhead_q, a.seqlen_q, ds_budget, causal)
                                               : 0;
                        if(passes > 0)
                        {
                            const int heads = a.nhead_q / passes;
                            fmha_fp32::HeadSchedule schedule{passes, heads, heads, a.batch};
                            if constexpr(!gfx936 && !tf32 && D == 128)
                            {
                                if(!causal)
                                    schedule = fmha_fp32::dense_head_schedule(a, schedule);
                            }
                            if(s.log_level_ > 0)
                                std::cout << (causal ? "causal_head_b32x32_p" : "head_b32x32_p")
                                          << schedule.passes << std::flush;
                            if constexpr(!gfx936 && (tf32 || D == 128))
                            {
                                if(causal)
                                    return ck_tile::launch_kernel(
                                        s, dot,
                                        fmha_fp32::HeadBackward<tf32, true, D>::template make<Arch>(a, schedule));
                            }
                            return ck_tile::launch_kernel(
                                s, dot,
                                fmha_fp32::HeadBackward<tf32, false, D>::template make<Arch>(a, schedule));
                        }
                    }
                    if(s.log_level_ > 0)
                        std::cout << "vector_b32x" << Full::N << std::flush;
                    if(causal)
                        return ck_tile::launch_kernel(s, dot, Causal::template make<Arch>(a));
                    return ck_tile::launch_kernel(s, dot, Full::template make<Arch>(a));
                }
                const bool single_tile = a.seqlen_q <= 64 && a.seqlen_k <= 64;
                const int rows =
                    fmha_fp32::long_tile_rows<D, std::is_same_v<Arch, Gfx938>>(a);
                if(single_tile || rows != 0)
                {
                    if(s.log_level_ > 0)
                    {
                        std::cout << ", " << fmha_bwd_dot_do_o_get_name_<T0, Arch>()
                                  << "@fmha_bwd_d" << D << suffix;
                        if(single_tile)
                            std::cout << "short";
                        else
                            std::cout << "long_b" << rows << "x64";
                        std::cout << std::flush;
                    }
                    if(single_tile)
                        return ck_tile::launch_kernel(
                            s, dot_do_o, fmha_fp32::ShortBackward<D, tf32>::template make<Arch>(a));
                    if(rows == 16)
                        return ck_tile::launch_kernel(
                            s, dot_do_o, fmha_fp32::LongBackward<D, 16, false, false, tf32>::template make<Arch>(a));
                    return ck_tile::launch_kernel(
                        s, dot_do_o, fmha_fp32::LongBackward<D, 32, false, false, tf32>::template make<Arch>(a));
                }
            }
        }
        if(s.log_level_ > 0)
            std::cout << ", " << fmha_bwd_dot_do_o_get_name_<T0, Arch>() << "@"
                      << fmha_bwd_convert_dq_get_name_<T2, Arch>() << "@"
                      << fmha_bwd_dq_dk_dv_get_name_<T1, Arch>() << std::flush;
        // Every timed iteration, including a warmup, starts a new accumulation.
        // Both Batch and Group HCU kernels share the FP32 dQ workspace.
        auto zero_dq = [=](const ck_tile::stream_config& s_) {
            if constexpr(std::is_base_of_v<FmhaBwdFp32, typename T0::DataType> ||
                         std::is_same_v<Arch, Gfx936> || std::is_same_v<Arch, Gfx938>)
            {
                const auto total_q = T1::kIsGroupMode ? a.seqlen_q : a.batch * a.seqlen_q;
                const auto bytes = fmha_bwd_dq_dk_dv_dq_ws_device_upper_bound_<T1, Arch>(
                    a.batch, a.hdim_q, a.nhead_q, total_q, a.max_seqlen_k);
                if(bytes > 0)
                    HIP_CHECK_ERROR(hipMemsetAsync(a.workspace_ptr, 0, bytes, s_.stream_id_));
            }
        };
        auto dq_dk_dv = [=](const ck_tile::stream_config& s_) {
            if(a.max_seqlen_k > 0)
                fmha_bwd_dq_dk_dv_oneshot_<T1, Arch>(s_, a);
        };
        auto convert_dq = [=](const ck_tile::stream_config& s_) {
            if(a.max_seqlen_q > 0)
                fmha_bwd_convert_dq_oneshot_<T2, Arch>(s_, a);
        };
        if constexpr(std::is_base_of_v<FmhaBwdFp32, typename T0::DataType>)
        {
            if(a.d_sink_ptr && a.max_seqlen_q > 0 && a.max_seqlen_k > 0)
            {
                auto sink_grad = ck_tile::make_kernel<256, 1, Arch>(
                    FmhaBwdSinkGrad<T1::kIsGroupMode>{}, dim3(a.nhead_q), dim3(256), 0,
                    static_cast<const float*>(a.sink_ptr), static_cast<const float*>(a.lse_ptr),
                    static_cast<const float*>(a.d_ptr), static_cast<float*>(a.d_sink_ptr),
                    a.batch, a.seqlen_q, a.batch_stride_lsed, a.nhead_stride_lsed,
                    static_cast<const int32_t*>(a.seqstart_q_ptr), fmha_bwd_lengths(a));
                return ck_tile::launch_kernel(s, zero_dq, dot_do_o, dq_dk_dv, convert_dq, sink_grad);
            }
        }
        return ck_tile::launch_kernel(s, zero_dq, dot_do_o, dq_dk_dv, convert_dq);
    }
    else
    {
        if(s.log_level_ > 0)
            std::cout << ", " << fmha_bwd_dot_do_o_get_name_<T0, Arch>() << "@"
                      << fmha_bwd_dq_dk_dv_get_name_<T1, Arch>() << std::flush;
        return ck_tile::launch_kernel(
            s,
            [=](const ck_tile::stream_config& s_) { fmha_bwd_dot_do_o_oneshot_<T0, Arch>(s_, a); },
            [=](const ck_tile::stream_config& s_) { fmha_bwd_dq_dk_dv_oneshot_<T1, Arch>(s_, a); });
    }
}

template <int Version = 2>
float fmha_bwd(const fmha_bwd_traits&, fmha_bwd_args, const ck_tile::stream_config&);

// The example's direct dispatch can record packed half D recomputations.
// Zero-initialize one device byte per [head, packed query] for fallback rows.
float fmha_bwd_dispatch(const fmha_bwd_traits&,
                        fmha_bwd_args,
                        const ck_tile::stream_config&,
                        uint8_t* debug_d_recomputed);

struct fmha_bwd_launcher
{
    std::function<float(fmha_bwd_args, const ck_tile::stream_config&)> run{
        [](fmha_bwd_args, const ck_tile::stream_config&) {
            std::cerr << "fmha_bwd: no kernel found for given traits, skipping run\n";
            return -1.0f;
        }};
    // Layout: [host-prepared metadata][device scratch for dq_acc or dS]
    size_t workspace_size = 0;

    // The generated instance determines how backward obtains its random bytes.
    enum class dropout_policy { none, load, replay };
    dropout_policy dropout() const { return dropout_; }

    fmha_bwd_launcher(const fmha_bwd_traits&);
    // Optional FP32/TF32 dS budget in bytes (default 256 MiB). Zero keeps the
    // original dQ allocation. Always allocate workspace_size bytes.
    fmha_bwd_launcher(const fmha_bwd_traits&, size_t fp32_ds_budget);
    fmha_bwd_launcher(fmha_bwd_launcher&&)            = delete;
    fmha_bwd_launcher& operator=(fmha_bwd_launcher&&) = delete;

    ~fmha_bwd_launcher() noexcept { schedule_pin_staging_release(); }

    // Stream-async: zero dq_acc, D2H seqstart, host-pack metadata, H2D into device_ws.
    // `pinned_host_alloc` returns a shared_ptr to a pinned host buffer; its deleter
    // is invoked on the stream tail after the H2D completes.
    void prepare_workspace_async( //
        void* device_ws_ptr,
        const int* seqstart_q_dev,
        const int* seqstart_k_dev,
        const ck_tile::stream_config& s,
        const std::function<std::shared_ptr<void>(size_t)>& pinned_host_alloc)
    {
        hipStream_t stream = s.stream_id_;

        // Fast path: no host-side metadata to stage; just zero dq_acc if needed.
        if(host_ws_size_ == 0)
        {
            if(needs_zero_dq_acc_ && workspace_size > 0)
                HIP_CHECK_ERROR(hipMemsetAsync(device_ws_ptr, 0, workspace_size, stream));
            return;
        }

        if(!pinned_host_alloc)
            throw std::runtime_error(
                "fmha_bwd_launcher::prepare_workspace_async: pinned_host_alloc is required");

        // Allocate pinned host staging first: if it throws we haven't issued any
        // stream work yet, leaving the workspace cleanly un-prepared.
        // 16-align each section: pin_w stores alignas(16) FmhaBwdGroupPersistentCuState
        // written via x86 SIMD; misaligned destinations fault.
        const size_t seqstart_bytes = traits_.is_group_mode ? sizeof(int) * (traits_.batch + 1) : 0;
        const size_t seqstart_stride =
            ck_tile::integer_least_multiple(seqstart_bytes, static_cast<size_t>(16));
        const size_t pin_w_offset = 2 * seqstart_stride;
        const size_t total_bytes  = pin_w_offset + host_ws_size_;
        auto pin_base             = pinned_host_alloc(total_bytes);

        if(needs_zero_dq_acc_ && workspace_size > host_ws_size_)
            HIP_CHECK_ERROR(hipMemsetAsync(static_cast<char*>(device_ws_ptr) + host_ws_size_,
                                           0,
                                           workspace_size - host_ws_size_,
                                           stream));

        char* base                   = static_cast<char*>(pin_base.get());
        int* pin_q                   = reinterpret_cast<int*>(base);
        int* pin_k                   = reinterpret_cast<int*>(base + seqstart_stride);
        void* pin_w                  = base + pin_w_offset;
        const int* seqstart_q_pinned = traits_.is_group_mode ? pin_q : nullptr;
        const int* seqstart_k_pinned = traits_.is_group_mode ? pin_k : nullptr;

        if(traits_.is_group_mode)
        {
            if(!seqstart_q_dev || !seqstart_k_dev)
                throw std::runtime_error("fmha_bwd_launcher::prepare_workspace_async: "
                                         "seqstart_q_dev and seqstart_k_dev are required in "
                                         "group mode");
            HIP_CHECK_ERROR(hipMemcpyAsync(
                pin_q, seqstart_q_dev, seqstart_bytes, hipMemcpyDeviceToHost, stream));
            HIP_CHECK_ERROR(hipMemcpyAsync(
                pin_k, seqstart_k_dev, seqstart_bytes, hipMemcpyDeviceToHost, stream));
        }

        auto pack_closure = std::make_unique<std::function<void()>>(
            [=, fn = pack_workspace_host_]() { fn(pin_w, seqstart_q_pinned, seqstart_k_pinned); });
        // Callback runs on the HIP driver helper thread across a C ABI boundary;
        // any exception escaping it would call std::terminate.
        HIP_CHECK_ERROR(hipLaunchHostFunc(
            stream,
            [](void* ud) {
                std::unique_ptr<std::function<void()>> c{static_cast<std::function<void()>*>(ud)};
                try
                {
                    (*c)();
                }
                catch(const std::exception& e)
                {
                    // The H2D queued after this callback will copy indeterminate
                    // metadata to device and the kernel will produce wrong results;
                    // unlikely in practice since pack_workspace_host_ only throws on
                    // precondition violations.
                    std::cerr << "fmha_bwd_launcher: pack_workspace_host threw: " << e.what()
                              << '\n';
                }
                catch(...)
                {
                    std::cerr << "fmha_bwd_launcher: pack_workspace_host threw unknown\n";
                }
            },
            pack_closure.get()));
        // Ownership transferred to the callback only after a successful launch.
        pack_closure.release();

        HIP_CHECK_ERROR(
            hipMemcpyAsync(device_ws_ptr, pin_w, host_ws_size_, hipMemcpyHostToDevice, stream));

        // Release any previous in-flight buffer before taking a new one.
        schedule_pin_staging_release();
        pin_staging_    = std::move(pin_base);
        release_stream_ = stream;
    }

    private:
    fmha_bwd_traits traits_{};
    dropout_policy dropout_ = dropout_policy::none;
    size_t host_ws_size_    = 0;
    bool needs_zero_dq_acc_ = false;
    // Pure CPU; safe to invoke from a hipLaunchHostFunc callback.
    std::function<void(void* host_ws, const int* seqstart_q, const int* seqstart_k)>
        pack_workspace_host_{[](void*, const int*, const int*) {
            std::cerr
                << "fmha_bwd: no kernel found for given traits, skipping pack_workspace_host\n";
        }};
    std::shared_ptr<void> pin_staging_;
    hipStream_t release_stream_ = nullptr;

    // The pin_staging_ deleter MUST NOT call any HIP API: it fires from the
    // hipLaunchHostFunc callback on the driver helper thread, which holds
    // runtime locks (would deadlock against main-thread hipFree). PyTorch's
    // CachingHostAllocator is safe; bare hipHostMalloc users should defer
    // hipHostFree via ck_tile::pinned_host_releaser.
    void schedule_pin_staging_release() noexcept
    {
        if(!pin_staging_)
            return;
        auto* heap_ref       = new std::shared_ptr<void>(std::move(pin_staging_));
        const hipError_t err = hipLaunchHostFunc(
            release_stream_,
            [](void* ud) { delete static_cast<std::shared_ptr<void>*>(ud); },
            heap_ref);
        if(err != hipSuccess)
        {
            std::cerr << "fmha_bwd_launcher: hipLaunchHostFunc failed: " << hipGetErrorString(err)
                      << "; releasing eagerly\n";
            delete heap_ref;
        }
    }

    template <typename T0 /*dot_do_o_trait*/,
              typename T1 /*dq_dk_dv_trait*/,
              typename T2 /*convert_dq_trait*/,
              typename Arch>
    void init(const fmha_bwd_traits& t, size_t fp32_ds_budget)
    {
        traits_ = t;
        using Dropout = typename T1::FmhaDropout;
        if constexpr(Dropout::IsDropout)
            dropout_ = Dropout::IsLoadRandval ? dropout_policy::load : dropout_policy::replay;
        host_ws_size_         = fmha_bwd_dq_dk_dv_dq_ws_host_size_<T1, Arch>(t.batch);
        // [HCU移植] workspace 尺寸修复：上游代码仅在 host_ws_size_ > 0 时计算
        // device_ws_size，导致旧内核（host_ws_size_=0，仅需要 device dq_acc）的
        // device workspace 不被计算，进而 workspace_ptr=null，dq_dk_dv kernel
        // VMFault。HCU 改为无条件计算 device_ws_size（使用
        // fmha_bwd_dq_dk_dv_dq_ws_device_upper_bound_），即使 host_ws_size_=0 也能正确
        // 分配 device dq_acc workspace。
        const ck_tile::index_t total_seqlen_q_padded =
            t.is_group_mode ? t.seqlen_q : t.batch * t.seqlen_q;
        size_t device_ws_size = fmha_bwd_dq_dk_dv_dq_ws_device_upper_bound_<T1, Arch>(
            t.batch, t.hdim_q, t.nhead_q, total_seqlen_q_padded, t.max_seqlen_k);
        if(host_ws_size_ > 0)
        {
            pack_workspace_host_ = [batch    = t.batch,
                                    hdim_q   = t.hdim_q,
                                    nhead_q  = t.nhead_q,
                                    seqlen_q = t.seqlen_q,
                                    seqlen_k = t.seqlen_k //
            ](void* host_ws, const int* seqstart_q, const int* seqstart_k) {
                fmha_bwd_dq_dk_dv_dq_prepare_ws_host_<T1, Arch>(
                    host_ws, batch, hdim_q, nhead_q, seqlen_q, seqlen_k, seqstart_q, seqstart_k);
            };
        }
        // Strides are only known at launch. Reserve dS for eligible shapes,
        // then let use_vector_bwd validate the actual layout before using it.
        size_t ds_bytes = 0;
        using Gfx936 = std::integral_constant<ck_tile::hcu_target_enum, ck_tile::hcu_target_enum::gfx936>;
        using Gfx938 = std::integral_constant<ck_tile::hcu_target_enum, ck_tile::hcu_target_enum::gfx938>;
        constexpr int D     = T0::HDim;
        constexpr bool tf32 = std::is_same_v<typename T0::DataType, FmhaBwdTf32>;
        if constexpr(std::is_base_of_v<FmhaBwdFp32, typename T0::DataType> &&
                     (D == 128 || (D == 64 && std::is_same_v<Arch, Gfx938>)) &&
                     !std::is_same_v<T2, void> && !T1::kIsGroupMode &&
                     (std::is_same_v<Arch, Gfx936> || std::is_same_v<Arch, Gfx938>))
        {
            if(t.hdim_q == D && t.hdim_v == D && t.nhead_q == t.nhead_k &&
               t.seqlen_q == t.seqlen_k &&
               (t.mask_type == mask_enum::no_mask || t.mask_type == mask_enum::mask_top_left ||
                t.mask_type == mask_enum::mask_bottom_right) &&
               t.bias_type == bias_enum::no_bias && !t.has_dropout && !t.has_sink_grad)
            {
                constexpr bool gfx936 = std::is_same_v<Arch, Gfx936>;
                const bool causal = t.mask_type != mask_enum::no_mask;
                const int passes = fmha_fp32::head_passes<gfx936, tf32, D>(
                    t.batch, t.nhead_q, t.seqlen_q, fp32_ds_budget, causal);
                if(passes > 0)
                {
                    ds_bytes = static_cast<size_t>(t.batch) * (t.nhead_q / passes) *
                               fmha_fp32::ds_head_size(t.seqlen_q, causal) * sizeof(float);
                    device_ws_size = std::max(device_ws_size, ds_bytes);
                }
            }
        }
        run = [ds_bytes](fmha_bwd_args a, const ck_tile::stream_config& s) {
            return fmha_bwd_<T0, T1, T2, Arch>(s, a, ds_bytes);
        };
        workspace_size     = host_ws_size_ + device_ws_size;
        needs_zero_dq_acc_ = (std::is_same_v<T2, void> ||
                              !(std::is_same_v<Arch, Gfx936> || std::is_same_v<Arch, Gfx938>)) &&
                             fmha_bwd_dq_dk_dv_needs_zero_dq_acc_<T1, Arch>();
    }

    public:
    template <typename... Args>
    float operator()(Args&&... args) const
    {
        return run(std::forward<Args>(args)...);
    }
};
