// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_selector.hpp"
#include <cstdlib>
#include <iostream>

namespace {
void require_policy(bool cond, const char* expr, int line)
{
    if(!cond)
    {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}
} // namespace
#define CHECK_POLICY(cond) require_policy((cond), #cond, __LINE__)

int main()
{
    using Instance = ck_tile::Int8NtInstanceKey;
    using ck_tile::Int8NtSelectionDomain;
    using ck_tile::int8_nt_bn384_beats_bn256;
    using ck_tile::int8_nt_public_id;
    using ck_tile::int8_selector_detail::select_optimized_instance;
    using ck_tile::select_int8_nt_base_instance;
    using ck_tile::select_int8_nt_instance;
    using ck_tile::select_int8_nt_paired_store;

    constexpr Int8NtSelectionDomain dense{true, true, true, true, false, false};
    constexpr Int8NtSelectionDomain dense_fp16{true, true, true, true, true, false};
    constexpr Int8NtSelectionDomain row_scale{true, true, true, false, false, true};
    constexpr Int8NtSelectionDomain row_scale_fp16{true, true, true, false, true, true};
    constexpr Int8NtSelectionDomain non_dense{true, true, true, false, false, false};
    constexpr Int8NtSelectionDomain padded_a{true, true, false, false, false, false};
    constexpr Int8NtSelectionDomain ragged{false, false, true, true, false, false};

    // 1. Decode tier (M <= 16)
    CHECK_POLICY(select_optimized_instance(1, 4608, 5120, 96, true, 80, dense) ==
                 Instance::KParallelDecode_m1);
    CHECK_POLICY(select_optimized_instance(1, 2048, 4096, 16, true, 80, row_scale) ==
                 Instance::KParallelDecode_m1);
    CHECK_POLICY(select_optimized_instance(2, 4608, 5120, 96, true, 80, dense) == Instance::none);
    CHECK_POLICY(select_optimized_instance(2, 4096, 7168, 8, true, 80, dense) ==
                 Instance::KParallelDecode_m2);
    CHECK_POLICY(select_optimized_instance(2, 4096, 7168, 16, true, 80, row_scale) ==
                 Instance::KParallelDecode_m2);
    CHECK_POLICY(select_optimized_instance(2, 4096, 7168, 16, true, 80, non_dense) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(1, 4096, 6144, 8, true, 96, dense) == Instance::none);

    CHECK_POLICY(select_optimized_instance(4, 4096, 6144, 8, true, 80, row_scale) ==
                 Instance::RawSmallM16N32K512);
    CHECK_POLICY(select_optimized_instance(4, 2048, 512, 16, true, 80, row_scale) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(4, 4096, 1152, 8, false, 80, dense) == Instance::none);

    CHECK_POLICY(select_optimized_instance(16, 8192, 2048, 128, true, 80, dense) ==
                 Instance::RawAlignedM16N32K512);
    CHECK_POLICY(select_optimized_instance(16, 6144, 3584, 112, true, 80, row_scale) ==
                 Instance::RawAlignedM16N32K512);
    CHECK_POLICY(select_optimized_instance(16, 2048, 512, 32, true, 80, row_scale) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(16, 1232, 1536, 196, false, 80, row_scale) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(16, 4096, 7168, 8, true, 80, non_dense) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(15, 4096, 6144, 8, true, 80, dense) == Instance::none);

    // 2. Small-M tier (M == 32, 64)
    CHECK_POLICY(select_optimized_instance(32, 8192, 2048, 128, true, 80, dense) ==
                 Instance::RawM32N64K256W4);
    CHECK_POLICY(select_optimized_instance(32, 4096, 7168, 48, true, 80, row_scale) ==
                 Instance::RawM32N64K256W4);
    CHECK_POLICY(select_optimized_instance(32, 1216, 1536, 196, false, 80, dense) ==
                 Instance::RawM32N64K256W4);
    CHECK_POLICY(select_optimized_instance(32, 1232, 1536, 196, false, 80, dense) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(32, 2048, 512, 16, true, 80, row_scale) ==
                 Instance::NativeM32N64);
    CHECK_POLICY(select_optimized_instance(32, 8192, 2048, 128, true, 80, ragged) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(32, 8192, 2048, 128, true, 96, dense) == Instance::none);
    CHECK_POLICY(select_optimized_instance(64, 4096, 4096, 8, true, 80, row_scale) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(64, 2048, 1536, 8, true, 80, row_scale) ==
                 Instance::NativeM64N64);

    // 3. Medium-M tier (M == 128, 256)
    CHECK_POLICY(select_optimized_instance(128, 4096, 4096, 8, true, 80, dense) ==
                 Instance::PairedM128N256);
    CHECK_POLICY(select_optimized_instance(128, 2048, 512, 32, true, 80, row_scale) ==
                 Instance::PairedM128N256);
    CHECK_POLICY(select_optimized_instance(128, 3072, 4096, 4, true, 80, row_scale) ==
                 Instance::PairedM128N256);
    CHECK_POLICY(select_optimized_instance(128, 4096, 1536, 48, true, 80, row_scale) ==
                 Instance::NativeM128N128);
    CHECK_POLICY(select_optimized_instance(128, 256, 512, 64, true, 80, non_dense) ==
                 Instance::NativeM128N128);

    CHECK_POLICY(select_optimized_instance(256, 3072, 4096, 8, true, 80, row_scale) ==
                 Instance::PairedM256N384);
    CHECK_POLICY(select_optimized_instance(256, 3072, 4096, 12, true, 80, row_scale) ==
                 Instance::LinearTransposedRaw);
    CHECK_POLICY(select_optimized_instance(256, 3072, 4096, 32, true, 80, row_scale) ==
                 Instance::PairedM256N384);
    CHECK_POLICY(select_optimized_instance(256, 4096, 7168, 8, true, 80, row_scale) ==
                 Instance::LinearTransposedRecord1024);
    CHECK_POLICY(select_optimized_instance(256, 4096, 7168, 12, true, 80, row_scale) ==
                 Instance::PairedM256N384);
    CHECK_POLICY(select_optimized_instance(256, 1536, 2048, 8, true, 80, row_scale) ==
                 Instance::LinearTransposedRaw);
    CHECK_POLICY(select_optimized_instance(256, 3072, 1536, 32, true, 80, row_scale) ==
                 Instance::PairedM128N256);
    CHECK_POLICY(select_optimized_instance(256, 256, 512, 64, true, 80, non_dense) ==
                 Instance::LinearTransposedRaw);
    CHECK_POLICY(select_optimized_instance(256, 256, 512, 64, false, 80, padded_a) ==
                 Instance::none);

    // 4. BN384 vs BN256 scheduling cost & paired-store epilogue upgrades
    CHECK_POLICY(int8_nt_bn384_beats_bn256(2048, 1536, 2048, 4, 80));
    CHECK_POLICY(!int8_nt_bn384_beats_bn256(2048, 1536, 2048, 4, 96));
    CHECK_POLICY(!int8_nt_bn384_beats_bn256(2048, 3072, 4096, 4, 80));
    CHECK_POLICY(int8_nt_bn384_beats_bn256(2048, 3072, 4096, 6, 80));
    CHECK_POLICY(select_int8_nt_paired_store(
                     Instance::NativeM256N384, 2048, 1536, 2048, 4, 80, true) ==
                 Instance::PairedM256N384);
    CHECK_POLICY(select_int8_nt_paired_store(
                     Instance::NativeM256N256, 4096, 1536, 2048, 8, 80, true) ==
                 Instance::PairedM256N256);
    CHECK_POLICY(select_int8_nt_paired_store(
                     Instance::NativeM256N256, 8192, 1536, 2048, 4, 80, false) ==
                 Instance::NativeM256N256);

    // 5. Prefill tier (M >= 512)
    CHECK_POLICY(select_optimized_instance(4096, 2048, 512, 64, true, 80, row_scale) ==
                 Instance::PairedM128N256);
    CHECK_POLICY(select_optimized_instance(4096, 2048, 768, 32, true, 80, row_scale) ==
                 Instance::PairedM128N256);
    CHECK_POLICY(select_optimized_instance(4096, 1024, 2048, 16, true, 80, row_scale) ==
                 Instance::PairedM256N384MaskedM4);
    CHECK_POLICY(select_optimized_instance(8192, 1024, 2048, 8, true, 80, row_scale_fp16) ==
                 Instance::PairedM256N384MaskedM4);
    CHECK_POLICY(select_optimized_instance(4096, 2048, 4096, 16, true, 80, row_scale) ==
                 Instance::TransM384N256);
    CHECK_POLICY(select_optimized_instance(8192, 2048, 4096, 16, true, 80, row_scale) ==
                 Instance::PairedM256N256);
    CHECK_POLICY(select_optimized_instance(2048, 4096, 1536, 4, true, 80, row_scale) ==
                 Instance::PairedM256N384MaskedM4);
    CHECK_POLICY(select_optimized_instance(2048, 4096, 1536, 4, true, 80, non_dense) ==
                 Instance::NativeM256N384MaskedM4);

    // BF16 large-M wide transposed routes (and g=4 NoSnake exception)
    CHECK_POLICY(select_optimized_instance(8192, 3072, 4096, 4, true, 80, row_scale) ==
                 Instance::PairedM256N384MaskedM4NoSnake);
    CHECK_POLICY(select_optimized_instance(8192, 3072, 4096, 8, true, 80, row_scale) ==
                 Instance::TransM384N256);
    CHECK_POLICY(select_optimized_instance(16384, 4096, 7168, 8, true, 80, row_scale) ==
                 Instance::TransM384N256Snake);

    // FP16 keeps paired-store routes instead of BF16-only TransM384N256
    CHECK_POLICY(select_optimized_instance(8192, 3072, 4096, 8, true, 80, row_scale_fp16) ==
                 Instance::PairedM256N384MaskedM4Lds);
    CHECK_POLICY(select_optimized_instance(4096, 6144, 7168, 12, true, 80, row_scale) ==
                 Instance::PairedM256N384);
    CHECK_POLICY(select_optimized_instance(4096, 6144, 7168, 12, true, 80, row_scale_fp16) ==
                 Instance::PairedM256N384MaskedM4Lds);
    CHECK_POLICY(select_optimized_instance(2048, 3072, 4096, 4, true, 80, row_scale) ==
                 Instance::PairedM256N256);
    for(int m_tail : {2048, 4096, 8192})
    {
        CHECK_POLICY(select_optimized_instance(m_tail, 4096, 7168, 8, true, 80, dense) ==
                     Instance::PairedM256N384MaskedM16);
        CHECK_POLICY(select_optimized_instance(m_tail, 4096, 7168, 8, true, 80, dense_fp16) ==
                     Instance::PairedM256N384MaskedM16);
    }
    CHECK_POLICY(select_optimized_instance(16384, 1536, 2048, 4, true, 80, non_dense) ==
                 Instance::NativeM256N384);
    CHECK_POLICY(select_optimized_instance(16384, 4096, 7168, 8, false, 80, dense) ==
                 Instance::none);
    CHECK_POLICY(select_optimized_instance(2048, 256, 512, 64, true, 80, non_dense) ==
                 Instance::NativeM128N256);
    CHECK_POLICY(select_optimized_instance(1024, 256, 512, 64, true, 80, non_dense) ==
                 Instance::NativeM64N256);

    // Base fallback respects non-contiguous strided operands on M=64
    ck_tile::GroupedGemmProblem m64_prob{};
    m64_prob.arch        = ck_tile::GroupedGemmArch::gfx936;
    m64_prob.layout      = ck_tile::GroupedGemmLayout::nt;
    m64_prob.m           = ck_tile::GroupedGemmDimensionSummary::Common(64);
    m64_prob.n           = ck_tile::GroupedGemmDimensionSummary::Common(2048);
    m64_prob.k           = ck_tile::GroupedGemmDimensionSummary::Common(2048);
    m64_prob.group_count = 8;
    CHECK_POLICY(select_int8_nt_base_instance(m64_prob, true) ==
                 Instance::int8_nt_m64_n128_k256);
    CHECK_POLICY(select_int8_nt_base_instance(m64_prob, false) ==
                 Instance::int8_nt_m64_n128_k128);

    // Public selection preserves format bit and base fallback
    ck_tile::GroupedGemmProblem small{};
    small.arch        = ck_tile::GroupedGemmArch::gfx936;
    small.layout      = ck_tile::GroupedGemmLayout::nt;
    small.m           = ck_tile::GroupedGemmDimensionSummary::Common(4);
    small.n           = ck_tile::GroupedGemmDimensionSummary::Common(4096);
    small.k           = ck_tile::GroupedGemmDimensionSummary::Common(6144);
    small.group_count = 8;
    CHECK_POLICY(select_int8_nt_instance(small, 4, 80, dense) ==
                 int8_nt_public_id(Instance::RawSmallM16N32K512, false));
    CHECK_POLICY(select_int8_nt_instance(small, 4, 80, dense_fp16) ==
                 int8_nt_public_id(Instance::RawSmallM16N32K512, true));
    CHECK_POLICY(select_int8_nt_instance(small, 4, 96, dense) ==
                 int8_nt_public_id(Instance::int8_nt_small_m_n32_k512_direct, false));
    small.m           = ck_tile::GroupedGemmDimensionSummary::Common(2);
    small.n           = ck_tile::GroupedGemmDimensionSummary::Common(4096);
    small.k           = ck_tile::GroupedGemmDimensionSummary::Common(7168);
    small.group_count = 8;
    CHECK_POLICY(select_int8_nt_instance(small, 2, 80, dense) ==
                 int8_nt_public_id(Instance::KParallelDecode_m2, false));
    static_assert(int8_nt_public_id(Instance::KParallelDecode_m1, false) == 0x01010019);
    static_assert(int8_nt_public_id(Instance::KParallelDecode_m2, true) == 0x01130019);

    std::cout << "SCALED_TAIL_POLICY_PASS\n";
}
