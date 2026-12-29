// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_problem.hpp"

namespace ck_tile::int8_nt_instances {

// Kernel problem types used by the INT8 NT instance list.
using RawAlignedM16N32K512 = GroupedInt8NtTileProblem<
    /* BlockM = */ 16,
    /* BlockN = */ 32,
    /* BlockK = */ 512,
    /* WavesM = */ 1,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ true,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;
using RawM32N64K256W4 = GroupedInt8NtTileProblem<
    /* BlockM = */ 32,
    /* BlockN = */ 64,
    /* BlockK = */ 256,
    /* WavesM = */ 2,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ true,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;
// Stable route handles identify precompiled geometry/policy, never workload IDs.
using RawTransposeM256N256 = GroupedInt8NtWaspCachedProblem<
    /* Transpose = */ true,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset>;
using RawTransposeM256N256Record1024 = GroupedInt8NtWaspCachedProblem<
    /* Transpose = */ true,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 1024,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset>;
// Original NT weights with byte-offset addressing and cache swizzle.
using RawM256N256 = GroupedInt8NtWaspCachedProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset>;

using RawM128N256 = GroupedInt8NtWaspSplitMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 8>;

using RawM128N128 = GroupedInt8NtWaspSplitMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 4,
    /* MGroup = */ 1,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 4>;

using RawM64N256 = GroupedInt8NtWaspSmallMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 1,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 8>;

using RawM64N64 = GroupedInt8NtWaspSmallMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 2,
    /* MGroup = */ 1,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 2>;

using RawM32N256 = GroupedInt8NtWaspM32Problem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 1,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 8>;

using RawM32N64 = GroupedInt8NtWaspM32Problem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 2,
    /* MGroup = */ 1,
    /* AReadBatch = */ 1,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 2>;

using RawM256N384 = GroupedInt8NtWaspPublicWideNProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 12,
    /* MGroup = */ 4,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 12>;

template <bool BFloat>
using RawPairedM256N384Problem =
    std::conditional_t<BFloat,
                       GroupedInt8NtWaspRawMaskedPrefetchProblem<2, false, false, false>,
                       RawM256N384>;

using ScaledRawM256N384MaskedM4 = GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false>;
using ScaledRawM256N384MaskedM4Lds = GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false, true>;
using ScaledRawM256N384MaskedM8 = GroupedInt8NtWaspRawMaskedPrefetchProblem<8, true, true>;
using ScaledRawM256N384MaskedM16 = GroupedInt8NtWaspRawMaskedPrefetchProblem<8, false, false, true>;
using ScaledRawM256N384MaskedM4NoSnake =
    GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false, true, true>;
using RawTransM384N256 = GroupedInt8NtWaspTransWideProblem<8, true>;
using RawTransM384N256Snake = GroupedInt8NtWaspTransWideProblem<8, true, true>;

// -----------------------------------------------------------------------------
// 2. Shared tile instance definitions
// -----------------------------------------------------------------------------
using DefaultFallbackTileProblem = GroupedInt8NtTileProblem<
    /* BlockM = */ 16,
    /* BlockN = */ 64,
    /* BlockK = */ 128,
    /* WavesM = */ 1,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ false,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;
using DirectSmallMTileProblem = GroupedInt8NtTileProblem<
    /* BlockM = */ 16,
    /* BlockN = */ 32,
    /* BlockK = */ 512,
    /* WavesM = */ 1,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ false,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;

} // namespace ck_tile::int8_nt_instances
