// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <cstdint>

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"

namespace ck_tile {

namespace int8_tuning_config {
constexpr int GFX936_DEFAULT_NUM_CU = 80;
} // namespace int8_tuning_config

// Vectorized WASP NT alignment envelope on gfx936.
constexpr bool int8_nt_vector_domain(int n, int k)
{
    return n % 256 == 0 && k % 128 == 0 && k >= 512 && k < 16384;
}

// Host-side layout and scale guarantees for the supplied device arguments.
struct Int8NtSelectionDomain
{
    bool native_wasp;
    bool uniform_nonempty;
    bool raw_transposed;
    bool dense_scalar_a;
    bool fp16_output         = false;
    bool contiguous_operands = false;
};

// Compares CU scheduling batches between BN=384 and BN=256 (both run 1 CTA/CU at 64 KiB LDS).
constexpr bool int8_nt_bn384_beats_bn256(
    int m,
    int n,
    int k,
    int groups,
    int compute_units)
{
    if(compute_units <= 0 || m < 2048 || k < 1024)
        return false;
    constexpr unsigned wave_efficiency_ratio_pct = 147u;
    constexpr std::uint64_t tile_m          = 256;
    constexpr std::uint64_t standard_tile_n = 256;
    constexpr std::uint64_t wide_tile_n     = 384;
    constexpr std::uint64_t m_cluster       = 4;
    const std::uint64_t mt                  = (std::uint64_t(m) + tile_m - 1u) / tile_m;
    const std::uint64_t padded_m            = (mt + m_cluster - 1u) / m_cluster * m_cluster;
    const std::uint64_t standard_ctas =
        padded_m * ((std::uint64_t(n) + standard_tile_n - 1u) / standard_tile_n) * groups;
    const std::uint64_t wide_ctas =
        padded_m * ((std::uint64_t(n) + wide_tile_n - 1u) / wide_tile_n) * groups;
    const std::uint64_t standard_batches = (standard_ctas + compute_units - 1u) / compute_units;
    const std::uint64_t wide_batches     = (wide_ctas + compute_units - 1u) / compute_units;
    return standard_batches * 100u >= wide_batches * wave_efficiency_ratio_pct;
}

// Upgrades standard WASP routes to paired-store epilogues within the dense 80-CU domain.
constexpr Int8NtInstanceKey select_int8_nt_paired_store(Int8NtInstanceKey instance,
                                                        int m,
                                                        int n,
                                                        int k,
                                                        int groups,
                                                        int compute_units,
                                                        bool eligible_scales)
{
    using Instance = Int8NtInstanceKey;
    if(!eligible_scales || compute_units != int8_tuning_config::GFX936_DEFAULT_NUM_CU ||
       m < 2048 || m > 16384 || n < 256 || n > 8192 || k < 512 || k > 8192 || groups < 4 ||
       groups > 224)
        return instance;

    struct StoreVariant
    {
        Instance native;
        Instance paired;
    };
    constexpr StoreVariant variants[] = {
        {Instance::NativeM256N256, Instance::PairedM256N256},
        {Instance::NativeM128N256, Instance::PairedM128N256},
        {Instance::NativeM256N384, Instance::PairedM256N384},
        {Instance::NativeM256N384MaskedM4, Instance::PairedM256N384MaskedM4},
    };
    for(const auto& v : variants)
        if(instance == v.native)
            return v.paired;
    return instance;
}

// Common problem validity requirements for W8A8 INT8 NT on gfx936.
constexpr bool is_valid_w8a8_int8_nt_problem(const GroupedGemmProblem& problem)
{
    return problem.arch == GroupedGemmArch::gfx936 && problem.layout == GroupedGemmLayout::nt &&
           problem.group_count > 0 && problem.group_count <= 65535 &&
           problem.n.kind == GroupedGemmDimensionKind::common &&
           problem.k.kind == GroupedGemmDimensionKind::common &&
           problem.k.extent >= 256 && problem.k.extent <= 131056 && problem.k.extent % 16 == 0 &&
           problem.m.extent > 0 && problem.m.extent <= 1048560 &&
           problem.n.extent > 0 && problem.n.extent <= 1048576 && problem.n.extent % 4 == 0;
}

namespace int8_selector_detail {

using Instance = Int8NtInstanceKey;

constexpr bool between(int value, int lower, int upper)
{
    return value >= lower && value <= upper;
}

constexpr bool power_of_two(int value) { return (value & (value - 1)) == 0; }

struct Selection
{
    int m, n, k, groups;
    int compute_units;
    bool vector_aligned;
    const Int8NtSelectionDomain& domain;

    constexpr bool has_80_cu() const
    {
        return compute_units == int8_tuning_config::GFX936_DEFAULT_NUM_CU;
    }
    constexpr bool dense_or_contiguous() const
    {
        return domain.dense_scalar_a || domain.contiguous_operands;
    }
    constexpr bool tuned_dense() const { return has_80_cu() && dense_or_contiguous(); }
};

constexpr Instance select_linear_transposed(const Selection& s)
{
    if(!s.domain.raw_transposed)
        return Instance::none;
    return power_of_two(s.k) ? Instance::LinearTransposedRaw
                             : Instance::LinearTransposedRecord1024;
}

// 1. Decode tier (M <= 16)
constexpr Instance select_decode(const Selection& s)
{
    if(!s.tuned_dense())
        return Instance::none;
    if(s.m <= 2 && s.vector_aligned && (s.m == 1 ? s.k >= 4096 : s.k >= 7168))
        return s.m == 1 ? Instance::KParallelDecode_m1 : Instance::KParallelDecode_m2;
    if(s.m <= 8)
        return s.vector_aligned && s.n == 4096 && s.k >= 6144 && s.groups <= 8
                   ? Instance::RawSmallM16N32K512
                   : Instance::none;
    return s.m == 16 && s.n % 32 == 0 && s.k >= 1024 && s.k % 512 == 0
               ? Instance::RawAlignedM16N32K512
               : Instance::none;
}

// 2. Medium-M tier (M == 256)
constexpr Instance select_m256(const Selection& s)
{
    if(!s.domain.native_wasp)
        return Instance::none;
    if(!s.vector_aligned || !s.tuned_dense())
        return select_linear_transposed(s);

    if(s.n >= 3072 && s.k >= 3072)
    {
        const int ctas_384 = ((s.n + 383) / 384) * s.groups;
        return (ctas_384 >= 128 || between(ctas_384, 64, s.compute_units))
                   ? Instance::PairedM256N384
                   : select_linear_transposed(s);
    }

    const int ctas_128 = 2 * ((s.n + 255) / 256) * s.groups;
    return between(ctas_128, s.compute_units + 1, s.compute_units + 16)
               ? select_linear_transposed(s)
               : Instance::PairedM128N256;
}

// 3. Prefill tier (M >= 512)
constexpr Instance select_large_m(const Selection& s)
{
    if(!s.domain.native_wasp)
        return Instance::none;
    if(!s.vector_aligned)
        return s.k < 1024 ? select_linear_transposed(s) : Instance::none;

    const bool tuned = s.tuned_dense();
    if(tuned && !s.domain.dense_scalar_a && between(s.m, 4096, 8192) &&
       between(s.groups, 8, 16))
    {
        // Narrow N still benefits from the masked wide tile with per-row A scales.
        if(s.n == 1024 && s.k == 2048)
            return Instance::PairedM256N384MaskedM4;

        // On narrow output panels, a 256-row M tail favors the transposed M384 tile.
        if(!s.domain.fp16_output && s.domain.raw_transposed &&
           between(s.n, 1536, 2048) && s.k == 4096 && s.m % 384 == 256)
            return Instance::TransM384N256;
    }

    // Short-K or narrow-N: smaller M128xN256 tiles expose more concurrent output CTAs.
    if(s.k <= 768 || (s.k <= 2048 && s.n <= 1024))
        return s.m <= 1024 && s.n == 256 ? Instance::NativeM64N256 : Instance::NativeM128N256;

    // Large-M BF16 logical-transpose M384xN256 tiles reuse weight stripes across output rows.
    if(tuned && !s.domain.fp16_output && s.domain.raw_transposed && s.m >= 8192 && s.m % 32 == 0)
    {
        if(s.n % 384 == 0 && s.k <= 4096)
            return (s.m == 8192 && s.n == 3072 && s.k == 4096 && s.groups == 4)
                       ? Instance::PairedM256N384MaskedM4NoSnake
                       : Instance::TransM384N256;
        if(s.m % 384 == 256 && s.n == 4096 && s.k >= 7168)
            return Instance::TransM384N256Snake;
    }

    // Wide M256xN384 (masked tail or full tile) vs standard M256xN256.
    constexpr int WideN = 384;
    const bool wide_m   = s.m >= 2048 && s.m % 256 == 0;
    const bool full_n   = s.n % WideN == 0;
    if(wide_m && !full_n && between(s.n, 3584, 8192) && s.k >= 1024 && s.has_80_cu())
        return tuned && s.k >= 4096 ? Instance::PairedM256N384MaskedM16
                                    : Instance::NativeM256N384MaskedM4;

    if(wide_m && full_n && s.n >= 3072 && s.k >= 4096 && tuned &&
       std::int64_t(s.m / 256) * (s.n / WideN) * s.groups > 4 * std::int64_t(s.compute_units))
        return s.domain.fp16_output ? Instance::PairedM256N384MaskedM4Lds
                                    : Instance::PairedM256N384;

    return int8_nt_bn384_beats_bn256(s.m, s.n, s.k, s.groups, s.compute_units)
               ? Instance::NativeM256N384
               : Instance::NativeM256N256;
}

constexpr Instance select_optimized_instance(int m,
                                             int n,
                                             int k,
                                             int groups,
                                             bool vector_aligned,
                                             int compute_units,
                                             const Int8NtSelectionDomain& domain)
{
    if(!domain.uniform_nonempty || m <= 0 || n <= 0 || k <= 0 || groups <= 0)
        return Instance::none;

    const Selection s{m, n, k, groups, compute_units, vector_aligned, domain};
    if(m <= 16)
        return select_decode(s);
    if(m == 32)
    {
        if(s.tuned_dense() && n >= 1024 && n % 64 == 0 && k >= 1024 && k % 256 == 0)
            return Instance::RawM32N64K256W4;
        return s.tuned_dense() && domain.native_wasp && vector_aligned && k < 1024
                   ? Instance::NativeM32N64
                   : Instance::none;
    }
    if(m == 64)
        return domain.native_wasp && vector_aligned && k < 2048 ? Instance::NativeM64N64
                                                                : Instance::none;
    if(m == 128)
    {
        if(!domain.native_wasp || !vector_aligned)
            return Instance::none;
        const bool prefer_paired =
            (n >= 2048 && k <= 768) || (n >= 3072 && k >= 4096 && groups <= 12);
        return s.tuned_dense() && prefer_paired ? Instance::PairedM128N256
                                                : Instance::NativeM128N128;
    }
    if(m == 256)
        return select_m256(s);

    return select_int8_nt_paired_store(
        select_large_m(s), m, n, k, groups, compute_units, s.dense_or_contiguous());
}

} // namespace int8_selector_detail

// Base fallback selection covering ragged, non-80-CU, strided, and unaligned problems.
constexpr Int8NtInstanceKey select_int8_nt_base_instance(const GroupedGemmProblem& problem,
                                                         bool dense_or_contiguous = true)
{
    using Instance    = Int8NtInstanceKey;
    const auto m      = grouped_gemm_selector_m_extent(problem);
    const int n       = problem.n.extent;
    const int k       = problem.k.extent;
    const int groups  = problem.group_count;
    const bool uniform = problem.m.kind == GroupedGemmDimensionKind::common &&
                         problem.n.kind == GroupedGemmDimensionKind::common &&
                         !problem.may_have_empty_groups && !problem.group_lengths_are_ragged;
    if(!uniform)
    {
        if(m <= 16)
            return Instance::int8_nt_direct_m16;
        if(m <= 32)
            return Instance::int8_nt_m32;
        return m <= 64 ? Instance::int8_nt_m64 : Instance::int8_nt_m128;
    }
    if(m <= 16)
    {
        if(k >= 4096)
            return Instance::int8_nt_small_m_n32_k512_direct;
        if(k < 1024)
            return Instance::int8_nt_small_m_n64_k128;
        return groups <= 16 ? Instance::int8_nt_small_m_n64_k256
                            : Instance::int8_nt_small_m_n128_k256;
    }
    if(m <= 32)
    {
        if(k < 1024 || groups <= 4)
            return Instance::int8_nt_m32_n64_k128;
        return groups <= 32 ? Instance::int8_nt_m32_n64_k256 : Instance::int8_nt_m32_n128_k256;
    }
    if(m <= 64)
    {
        const bool full_k256_tile =
            dense_or_contiguous && m % 64 == 0 && n % 128 == 0 && k >= 2048 && k % 256 == 0;
        return full_k256_tile ? Instance::int8_nt_m64_n128_k256 : Instance::int8_nt_m64_n128_k128;
    }

    const bool power_of_two_k = int8_selector_detail::power_of_two(k);
    if(m % 128 == 0 && n % 32 == 0 && k % 128 == 0 && k < 16384)
    {
        if(m >= 256 && m % 256 == 0)
        {
            if(!power_of_two_k)
                return m <= 256 || k < 1024 ? Instance::int8_nt_wasp_record1024_a4_transposed
                                            : Instance::int8_nt_wasp_record1024_a4;
            if(m <= 2048 || k <= 768)
                return m <= 2048 ? Instance::int8_nt_wasp_a4_transposed
                                 : Instance::int8_nt_wasp_a8_transposed;
            return Instance::int8_nt_wasp_a4;
        }
        return power_of_two_k ? Instance::int8_nt_wasp_m128_a2
                              : Instance::int8_nt_wasp_m128_record1024_a2;
    }

    if(!dense_or_contiguous || m % 128 != 0 || n % 128 != 0 || k % 64 != 0)
    {
        if(k >= 2048)
            return Instance::int8_nt_m256_n256_padded;
        return m >= 4096 ? Instance::int8_nt_m128_padded_mgroup8 : Instance::int8_nt_m128_padded;
    }
    const bool wide = m % 256 == 0 && n % 256 == 0;
    if(m >= 4096 && (k <= 2048 || wide))
        return k <= 2048 ? Instance::int8_nt_m128_mgroup8 : Instance::int8_nt_m256_n256_ngroup;
    if(k < 2048)
        return Instance::int8_nt_m128_aligned;
    if(wide)
        return Instance::int8_nt_m256_n256_aligned;
    return n % 256 == 0 ? Instance::int8_nt_m128_n256_aligned : Instance::int8_nt_m128;
}

inline std::uint32_t select_int8_nt_instance(const GroupedGemmProblem& problem,
                                             int max_m,
                                             int compute_units,
                                             const Int8NtSelectionDomain& domain)
{
    const int n         = problem.n.extent;
    const int k         = problem.k.extent;
    const bool eligible = domain.dense_scalar_a || domain.contiguous_operands;
    const auto optimized = int8_selector_detail::select_optimized_instance(
        max_m, n, k, problem.group_count, int8_nt_vector_domain(n, k), compute_units, domain);
    const auto selected = optimized == Int8NtInstanceKey::none
                              ? select_int8_nt_base_instance(problem, eligible)
                              : optimized;
    return int8_nt_public_id(selected, domain.fp16_output);
}

} // namespace ck_tile
