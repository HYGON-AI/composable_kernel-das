// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_problem.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w8a8_int8_nt_epilogue.hpp"

namespace ck_tile {

// -----------------------------------------------------------------------------
// Unified Scaled WASP Kernel (BF16 / FP16)
// -----------------------------------------------------------------------------
template <class E>
struct Int8NtHasSmemEpi : std::false_type
{
};

template <class P, bool BF, bool PB>
struct Int8NtHasSmemEpi<GroupedInt8NtPairedStoreEpilogue<P, BF, PB>> : std::true_type
{
};

template <class P, class = void>
struct Int8NtTransposedSnake : std::false_type
{
};

template <class P>
struct Int8NtTransposedSnake<P, std::void_t<decltype(P::TransposedSnake)>>
    : std::bool_constant<P::TransposedSnake>
{
};

template <class P, class = void>
struct Int8NtDisableSnake : std::false_type
{
};

template <class P>
struct Int8NtDisableSnake<P, std::void_t<decltype(P::DisableSnake)>>
    : std::bool_constant<P::DisableSnake>
{
};

template <class P, bool BFloat = false, class Epilogue = GroupedInt8NtScaledWaspEpilogue<P, BFloat>>
struct GroupedInt8NtWaspKernel
{
    template <bool AllowTransposedMTail = false>
    CK_TILE_DEVICE static bool is_native(const UniversalGemmKernelArgs<>& a, index_t nb)
    {
        constexpr index_t m_align =
            (AllowTransposedMTail && P::Transpose && P::Pipeline::MasksInactiveN) ? 16 : P::BM;
        constexpr index_t n_align = (P::BN == 384 || P::Pipeline::MasksInactiveN) ? 32 : P::BN;
        return a.M % m_align == 0 && a.N % n_align == 0 && a.K % 128 == 0 && a.stride_Bs[0] > 0 &&
               (P::Pipeline::BAddressMode != 0 || a.stride_Bs[0] < 16384) &&
               static_cast<long long>(min(index_t(P::BM), a.M)) * a.stride_As[0] <= 0x7fffffffLL &&
               static_cast<long long>(a.N - nb) * a.stride_Bs[0] <= 0x7fffffffLL;
    }

    template <class StoreFn>
    CK_TILE_DEVICE static void
    scalar_fallback(const UniversalGemmKernelArgs<>& a, index_t mb, index_t nb, StoreFn&& store_fn)
    {
        const index_t vm = min(index_t(P::BM), a.M - mb), vn = min(index_t(P::BN), a.N - nb);
        for(index_t t = get_thread_id(); t < vm * vn; t += P::Threads)
        {
            const index_t row = mb + t / vn, col = nb + t % vn;
            int32_t sum    = 0;
            const auto* ap = static_cast<const int8_t*>(a.as_ptr[0]) +
                             static_cast<long long>(row) * a.stride_As[0];
            const auto* bp = static_cast<const int8_t*>(a.bs_ptr[0]);
            for(index_t k = 0; k < a.K; ++k)
            {
                const long long bo = static_cast<long long>(col) * a.stride_Bs[0] + k;
                sum += int32_t(ap[k]) * int32_t(bp[bo]);
            }
            store_fn(row, col, sum);
        }
    }

    template <bool AllowTransposedMTail, class FallbackFn, class EpiFn>
    CK_TILE_DEVICE static void
    run_tile(const GemmTransKernelArg* args, FallbackFn&& fallback_fn, EpiFn&& epi_fn)
    {
        const auto o = args[blockIdx.z].group_karg;
        if(o.M <= 0 || o.N <= 0 || o.K <= 0)
            return;
        const UniversalGemmKernelArgs<> a{P::Transpose ? o.bs_ptr : o.as_ptr,
                                          P::Transpose ? o.as_ptr : o.bs_ptr,
                                          o.ds_ptr,
                                          o.e_ptr,
                                          P::Transpose ? o.N : o.M,
                                          P::Transpose ? o.M : o.N,
                                          o.K,
                                          P::Transpose ? o.stride_Bs : o.stride_As,
                                          P::Transpose ? o.stride_As : o.stride_Bs,
                                          o.stride_Ds,
                                          o.stride_E,
                                          o.k_batch};
        const index_t mt = (a.M + P::BM - 1) / P::BM, nt = (a.N + P::BN - 1) / P::BN;
        if(blockIdx.x >= mt * nt)
            return;
        const index_t cluster = blockIdx.x / (P::MGroup * nt);
        const index_t inner   = blockIdx.x % (P::MGroup * nt);
        index_t local_m;
        index_t local_n;
        if((mt % P::MGroup) == 0 || cluster < mt / P::MGroup)
        {
            // Full clusters use compile-time divisors. Only the last partial
            // cluster requires division by its runtime row count.
            local_m = inner % P::MGroup;
            local_n = inner / P::MGroup;
        }
        else
        {
            const index_t rows = mt % P::MGroup;
            local_m            = inner % rows;
            local_n            = inner / rows;
        }
        if constexpr(P::Pipeline::MasksInactiveN && !Int8NtDisableSnake<P>::value &&
                     (!P::Transpose || Int8NtTransposedSnake<P>::value))
        {
            if(cluster & 1)
                local_n = nt - 1 - local_n;
        }
        const index_t mb = (cluster * P::MGroup + local_m) * P::BM;
        const index_t nb = local_n * P::BN;
        if(mb >= a.M || nb >= a.N)
            return;
        __shared__ __align__(16) int8_t smem[P::Pipeline::kWaspLdsBytes];
        if(!is_native<AllowTransposedMTail>(a, nb))
        {
            fallback_fn(o, a, mb, nb, smem);
            return;
        }
        typename P::Pipeline::AccTile acc;
        const auto* ap =
            static_cast<const int8_t*>(a.as_ptr[0]) + static_cast<long long>(mb) * a.stride_As[0];
        const auto* bp = static_cast<const int8_t*>(a.bs_ptr[0]) +
                         static_cast<long long>(nb) * a.stride_Bs[0];
        constexpr bool has_m_tail = P::Transpose && P::Pipeline::MasksInactiveN;
        const index_t m_valid     = has_m_tail ? min(index_t(P::BM), a.M - mb) : P::BM;
        typename P::Pipeline{}.run_raw_into(
            ap, a.stride_As[0], m_valid, bp, a.stride_Bs[0], a.N, nb, a.K / 128, acc, smem);
        if constexpr(P::Pipeline::MasksInactiveN &&
                     !(Int8NtLdsEpiTrait<P>::value && Int8NtHasSmemEpi<Epilogue>::value))
        {
            const index_t wave = get_warp_id();
            if(wave < P::ProducerWaves || nb + (wave - P::ProducerWaves) * 32 >= a.N)
                return;
        }
        epi_fn(o, a, mb, nb, acc, smem);
    }

    // Fused Scaled (BF16 / FP16) entry point
    CK_TILE_DEVICE void operator()(const GemmTransKernelArg* args,
                                   const Int8NtScaleArgs* scales) const
    {
        run_tile<true>(
            args,
            [scales](const auto& o, const auto& a, index_t mb, index_t nb, int8_t*) {
                scalar_fallback(a, mb, nb, [&](index_t row, index_t col, int32_t sum) {
                    Int8NtDequantStore<BFloat>{scales[blockIdx.z]}.one(
                        o, P::Transpose ? col : row, P::Transpose ? row : col, sum);
                });
            },
            [scales](const auto& o, const auto&, index_t mb, index_t nb, const auto& acc, int8_t* smem) {
                if constexpr(Int8NtLdsEpiTrait<P>::value && Int8NtHasSmemEpi<Epilogue>::value)
                    Epilogue{}(o, mb, nb, acc, scales[blockIdx.z], smem);
                else
                    Epilogue{}(o, mb, nb, acc, scales[blockIdx.z]);
            });
    }
};

template <class P, bool BFloat, class Epilogue = GroupedInt8NtScaledWaspEpilogue<P, BFloat>>
using GroupedInt8NtScaledWaspKernel = GroupedInt8NtWaspKernel<P, BFloat, Epilogue>;

} // namespace ck_tile
