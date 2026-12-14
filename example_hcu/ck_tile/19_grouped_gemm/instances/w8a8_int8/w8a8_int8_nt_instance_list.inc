// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Instance name, stable provider key, launch kind, kernel parameters.
// Keep the entry order and key values for existing public IDs and tuning tables.
CK_INT8_NT_INSTANCE(LinearTransposedRaw, 0x10003, WASP, RawTransposeM256N256)
CK_INT8_NT_INSTANCE(LinearTransposedRecord1024, 0x10004, WASP, RawTransposeM256N256Record1024)
CK_INT8_NT_INSTANCE(NativeM256N256, 0x10005, WASP, RawM256N256)
CK_INT8_NT_INSTANCE(NativeM128N256, 0x10006, WASP, RawM128N256)
CK_INT8_NT_INSTANCE(NativeM128N128, 0x10007, WASP, RawM128N128)
CK_INT8_NT_INSTANCE(NativeM64N256, 0x10008, WASP, RawM64N256)
CK_INT8_NT_INSTANCE(NativeM64N64, 0x10009, WASP, RawM64N64)
CK_INT8_NT_INSTANCE(NativeM32N256, 0x1000a, WASP, RawM32N256)
CK_INT8_NT_INSTANCE(NativeM32N64, 0x1000b, WASP, RawM32N64)
CK_INT8_NT_INSTANCE(NativeM256N384, 0x1000c, WASP, RawM256N384)
CK_INT8_NT_INSTANCE(RawAlignedM16N32K512, 0x1001f, COOPERATIVE, RawAlignedM16N32K512)
CK_INT8_NT_INSTANCE(RawM32N64K256W4, 0x10020, COOPERATIVE, RawM32N64K256W4)
CK_INT8_NT_INSTANCE(KParallelDecode_m1, 0x10019, K_PARALLEL, 1)
CK_INT8_NT_INSTANCE(KParallelDecode_m2, 0x30019, K_PARALLEL, 2)
CK_INT8_NT_INSTANCE(RawSmallM16N32K512, 0x10018, COOPERATIVE, DirectSmallMTileProblem)
CK_INT8_NT_INSTANCE(NativeM256N384MaskedM4, 0x10016, WASP, ScaledRawM256N384MaskedM4)
CK_INT8_NT_INSTANCE(NativeM256N384MaskedM8, 0x10017, WASP, ScaledRawM256N384MaskedM8)
CK_INT8_NT_INSTANCE(PairedM256N256, 0x1001a, PAIRED_WASP, RawM256N256)
CK_INT8_NT_INSTANCE(PairedM256N384, 0x1001b, PAIRED_WASP, RawPairedM256N384Problem<BF>)
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM4, 0x1001c, PAIRED_WASP, ScaledRawM256N384MaskedM4)
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM4Lds, 0x10023, PAIRED_WASP, ScaledRawM256N384MaskedM4Lds)
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM8, 0x1001d, PAIRED_WASP, ScaledRawM256N384MaskedM8)
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM16, 0x10022, PAIRED_WASP, ScaledRawM256N384MaskedM16)
CK_INT8_NT_INSTANCE(PairedM128N256, 0x1001e, PAIRED_WASP, RawM128N256)
CK_INT8_NT_INSTANCE(TransM384N256, 0x10024, WASP, RawTransM384N256)
CK_INT8_NT_INSTANCE(TransM384N256Snake, 0x10025, WASP, RawTransM384N256Snake)
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM4NoSnake, 0x10026, PAIRED_WASP, ScaledRawM256N384MaskedM4NoSnake)

CK_INT8_NT_INSTANCE(int8_nt_direct_m16, 6004, COOPERATIVE, DefaultFallbackTileProblem)
CK_INT8_NT_INSTANCE(int8_nt_m32, 6005, COOPERATIVE, GroupedInt8NtTileProblem<32, 128>)
CK_INT8_NT_INSTANCE(int8_nt_m64, 6006, COOPERATIVE, GroupedInt8NtTileProblem<64, 128>)
CK_INT8_NT_INSTANCE(int8_nt_m128, 6007, COOPERATIVE, GroupedInt8NtTileProblem<128, 128>)
CK_INT8_NT_INSTANCE(int8_nt_m128_aligned, 6035, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ false>)
CK_INT8_NT_INSTANCE(int8_nt_m256_n256_aligned, 6041, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 256,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 4,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m128_n256_aligned, 6042, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 4,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 2,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m256_n256_padded, 6043, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 256,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 4,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m128_padded, 6044, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m256_n256_ngroup, 6048, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 256,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 4,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true,
                        /* MGroup = */ 1>)
CK_INT8_NT_INSTANCE(int8_nt_m128_mgroup8, 6049, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ false,
                        /* MGroup = */ 8>)
CK_INT8_NT_INSTANCE(int8_nt_m128_padded_mgroup8, 6050, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true,
                        /* MGroup = */ 8>)
CK_INT8_NT_INSTANCE(int8_nt_small_m_n64_k128, 6401, COOPERATIVE, DefaultFallbackTileProblem)
CK_INT8_NT_INSTANCE(int8_nt_small_m_n64_k256, 6403, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 16,
                        /* BlockN = */ 64,
                        /* BlockK = */ 256,
                        /* WavesM = */ 1,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_small_m_n128_k256, 6404, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 16,
                        /* BlockN = */ 128,
                        /* BlockK = */ 256,
                        /* WavesM = */ 1,
                        /* WavesN = */ 4,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_small_g_n32_k512, 6505, COOPERATIVE, DirectSmallMTileProblem)
CK_INT8_NT_INSTANCE(int8_nt_m32_n64_k128, 7501, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 32,
                        /* BlockN = */ 64,
                        /* BlockK = */ 128,
                        /* WavesM = */ 1,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m32_n64_k256, 7502, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 32,
                        /* BlockN = */ 64,
                        /* BlockK = */ 256,
                        /* WavesM = */ 1,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m32_n128_k256, 7504, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 32,
                        /* BlockN = */ 128,
                        /* BlockK = */ 256,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m64_n128_k128, 7603, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 64,
                        /* BlockN = */ 128,
                        /* BlockK = */ 128,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_m64_n128_k256, 7604, COOPERATIVE,
                    GroupedInt8NtTileProblem<
                        /* BlockM = */ 64,
                        /* BlockN = */ 128,
                        /* BlockK = */ 256,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_small_m_n32_k512_direct, 8734, COOPERATIVE, DirectSmallMTileProblem)
CK_INT8_NT_INSTANCE(int8_nt_wasp_a4_transposed, 19001, WASP,
                    GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ true,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_wasp_a8_transposed, 19002, WASP,
                    GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ true,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 8,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_wasp_a4, 19003, WASP,
                    GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_wasp_record1024_a4, 19004, WASP,
                    GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 1024,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_wasp_record1024_a4_transposed, 19005, WASP,
                    GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ true,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 1024,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_wasp_m128_a2, 19006, WASP,
                    GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 128,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 1,
                        /* AReadBatch = */ 2,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>)
CK_INT8_NT_INSTANCE(int8_nt_wasp_m128_record1024_a2, 19007, WASP,
                    GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 128,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 1,
                        /* AReadBatch = */ 2,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 1024,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>)
