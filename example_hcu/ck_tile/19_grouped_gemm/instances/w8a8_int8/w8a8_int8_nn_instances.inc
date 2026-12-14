// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Instance ID, legacy trace name and the corresponding launcher.
// Numeric IDs are stable; retired IDs remain reserved.
CK_TILE_INT8_NN_INSTANCE(fallback, 0, "invalid",
    return launch_int8_nn_mmac<OutDataType>(args, s);)

CK_TILE_INT8_NN_INSTANCE(prefill_ring, 58, "v32_pf_256_noslc_b1",
    using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
    using Config = Int8NNMatrixOptions<true, 1, false,
                                      Int8NNMatrixSchedule::Ring4,
                                      Int8NNMatrixWriteback::RingCompatible>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(prefill_n_band, 63, "v32_pf_256_noslc_nb8",
    using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
    using Config = Int8NNMatrixOptions<true, -8, false,
                                      Int8NNMatrixSchedule::Ring4,
                                      Int8NNMatrixWriteback::RingCompatible>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(prefill_slc_a, 66, "v32_pf_256_slca_b2",
    using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
    using Config = Int8NNMatrixOptions<true, 2, false,
                                      Int8NNMatrixSchedule::Ring4SlcA,
                                      Int8NNMatrixWriteback::RingCompatible>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(matrix_128x128, 67, "v32_pf_128_noslc_b1",
    using Tile = Int8NNTileShape<128, 128, 32, 2, 2>;
    using Config = Int8NNMatrixOptions<true, 1, false,
                                      Int8NNMatrixSchedule::Ring4Priority,
                                      Int8NNMatrixWriteback::RingCompatible>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(matrix_128x256, 69, "v32_dec_128x256_b8",
    using Tile = Int8NNTileShape<128, 256, 32, 2, 2>;
    using Config = Int8NNMatrixOptions<true, 8, false,
                                      Int8NNMatrixSchedule::Ring4Priority,
                                      Int8NNMatrixWriteback::RingCompatible>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode_bk64, 70, "v32_dec_64x128x64_b1",
    using Tile = Int8NNTileShape<64, 128, 64, 2, 2>;
    using Config = Int8NNDecode64Options<1, 0>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode_128_bk64, 72, "v32_dec_128x128x64_b1",
    using Tile = Int8NNTileShape<128, 128, 64, 2, 2>;
    using Config = Int8NNDecode64Options<1, 0>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave16_n128, 73, "v32_wp_16x128_lsu2",
    return launch_int8_nn_wave_private_lsu<Int8NNWaveInstance<OutDataType, 16, 128, 2, 2, 1>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave16_n64, 76, "v32_wp_16x64_lsu4",
    return launch_int8_nn_wave_private_lsu<Int8NNWaveInstance<OutDataType, 16, 64, 1, 4, 1>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave32_n64_slc_b, 78, "v32_wp_32x64_lsu4_slcb",
    return launch_int8_nn_wave_private_lsu<Int8NNWaveInstance<OutDataType, 32, 64, 1, 4, 1, true>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(matrix_128_pad, 92, "matrix_128x128_w4_pad",
    using Tile = Int8NNTileShape<128, 128, 32, 2, 2>;
    using Config = Int8NNMatrixOptions<false, 1, true,
                                      Int8NNMatrixSchedule::Standard,
                                      Int8NNMatrixWriteback::Shuffle2>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(matrix_64_pad, 93, "matrix_64x128_w4_pad",
    using Tile = Int8NNTileShape<64, 128, 32, 2, 2>;
    using Config = Int8NNMatrixOptions<false, 1, true,
                                      Int8NNMatrixSchedule::Standard,
                                      Int8NNMatrixWriteback::Shuffle2>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode_bk64_vector_store, 109, "rowcol_decode_tile4",
    using Tile = Int8NNTileShape<64, 128, 64, 2, 2>;
    using Config = Int8NNDecode64Options<1, 4>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave32_pair_scale, 183, "scaled_wp_32x64_pair16",
    return launch_int8_nn_scaled_pair_decode<OutDataType>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave32_vector_a, 189, "vector_a_epilogue_slc",
    return launch_int8_nn_vector_a_decode<OutDataType, false, true, false>(args, s);)

CK_TILE_INT8_NN_INSTANCE(matrix_128_pad_8wave, 208, "matrix_128x128_w2x4_s4",
    using Tile = Int8NNTileShape<128, 128, 32, 2, 4>;
    using Config = Int8NNMatrixOptions<false, 2, true,
                                      Int8NNMatrixSchedule::Standard,
                                      Int8NNMatrixWriteback::Shuffle2>;
    return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave32_n128_full_output, 209, "wave32_n128_full_output",
    using Pipeline = Int8NNWaveInstance<OutDataType, 32, 128, 2, 2, 1, false,
                                       FullTileWavePrivateOptions>;
    using Tile = typename Pipeline::Tile;
    for (const auto& arg : args)
        if (arg.m % Tile::kM || arg.n % Tile::kN)
            return launch_int8_nn_mmac<OutDataType>(args, s);
    return launch_int8_nn_wave_private_lsu<Pipeline>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave16_n128_aligned_slc_b, 224, "wave16_n128_aligned_slc_b",
    using Pipeline = Int8NNWaveInstance<OutDataType, 16, 128, 2, 2, 1, true,
                                       AlignedFullTileWaveOptions>;
    using Tile = typename Pipeline::Tile;
    for (const auto& arg : args)
        if (arg.m % Tile::kM || arg.n % Tile::kN || arg.k % (Tile::kK * Tile::kWK))
            return launch_int8_nn_wave_private_lsu<
                Int8NNWaveInstance<OutDataType, 16, 128, 2, 2, 1>>(args, s);
    return launch_int8_nn_wave_private_lsu<Pipeline>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode32_bk64, 244, "decode32_bk64",
    using Tile = Int8NNTileShape<32, 128, 64, 2, 2>;
    using Config = Int8NNDecode64Options<1, 0>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode32_bk64_no_priority, 246, "decode32_bk64_no_priority",
    using Tile = Int8NNTileShape<32, 128, 64, 2, 2>;
    using Config = Int8NNDecode64NoPriorityOptions<1, 0>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave16_n128_three_slots_slc_b, 256, "wave16_n128_three_slots_slc_b",
    using Pipeline = Int8NNWaveInstance<OutDataType, 16, 128, 2, 2, 1, true,
                                       CompactDecodeWaveOptions<3>>;
    return launch_int8_nn_wave_private_lsu<Pipeline>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode32_bk64_two_slots, 263, "decode32_bk64_two_slots",
    using Tile = Int8NNTileShape<32, 128, 64, 2, 2>;
    using Config = CompactDecode64Options<4, true>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode64_bk64_two_slots, 265, "decode64_bk64_two_slots",
    using Tile = Int8NNTileShape<64, 128, 64, 2, 2>;
    using Config = CompactDecode64Options<4, true>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(decode64_bk64_two_slots_no_priority, 266,
                         "decode64_bk64_two_slots_no_priority",
    using Tile = Int8NNTileShape<64, 128, 64, 2, 2>;
    using Config = CompactDecode64Options<4, false>;
    return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave32_pair_scale_reverse_n, 311, "wave32_pair_scale_reverse_n",
    return launch_int8_nn_scaled_pair_decode<OutDataType, ReverseNPairedReductionOptions>(args, s);)

CK_TILE_INT8_NN_INSTANCE(wave32_n128_vector_a_first, 314, "wave32_n128_vector_a_first",
    using Pipeline = Int8NNWaveInstance<OutDataType, 32, 128, 2, 2, 1, false,
                                       FullTileVectorAFirstWaveOptions>;
    return launch_int8_nn_full_tile_vector_wave<Pipeline>(args, s);)
