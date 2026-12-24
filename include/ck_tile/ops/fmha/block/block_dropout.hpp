// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2024, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 Hygon Info Technologies Ltd.
// Modified by Hygon Information Technology Co., Ltd.

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/core/utility/philox_rand.hpp"
// [HCU移植] 由上游 MFMA 头改为 HCU MMAC 头。dropout 随机数布局不再硬编码 MFMA SwizzleA 编码，
// 改为从实际 warp gemm 的 WG::CWarpDstrEncoding 通用推导（见下方 RandValBlockInnerPartDstrEncoding），
// 以保证 fwd/bwd 随机数布局与所用 MMAC warp gemm 一致。
#include "ck_tile/ops/gemm/warp/warp_mmac_gemm.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <variant>

namespace ck_tile {

// One byte per logical key. Group rows are indexed by physical query offset;
// the key coordinate is local to each sequence, including padded batches.
template <typename Args>
bool validate_fmha_dropout_args(const Args& a,
                                bool group,
                                bool enabled,
                                bool store,
                                bool load = false)
{
    // All regular FWD/BWD paths use the head ratio and Group offsets,
    // including launches without dropout or stored random bytes.
    if(a.batch <= 0 || a.nhead_q <= 0 || a.nhead_k <= 0 || a.nhead_q % a.nhead_k != 0 ||
       (group && (!a.seqstart_q_ptr || !a.seqstart_k_ptr)))
        return false;
    if(!(a.p_drop >= 0.f && a.p_drop < 1.f) || enabled != (a.p_drop > 0.f))
        return false;
    if(!enabled)
        return !store && !load;
    if(!load && a.drop_seed_offset.index() == 1)
    {
        const auto& [seed, offset] = std::get<1>(a.drop_seed_offset);
        if(!seed || !offset)
            return false;
    }
    if(!store && !load)
        return true;

    const auto columns = group && a.max_seqlen_k != -1 ? a.max_seqlen_k : a.seqlen_k;
    if(!a.rand_val_ptr || a.seqlen_q <= 0 || columns <= 0 || a.stride_randval < columns)
        return false;
    if(group && !a.seqlen_k_ptr && !a.cu_seqlen_k_ptr &&
       long_index_t(columns) * a.batch < a.seqlen_k)
        return false;

    // Tile views have 32-bit offsets within one sequence. Head and batch
    // bases are computed separately in 64 bits. Check in stride order to
    // allow both [B,H,Q,K] and interleaved [B,Q,H,K], including padding.
    const auto rows = group ? a.max_seqlen_q : a.seqlen_q;
    if(rows <= 0 || long_index_t(rows - 1) * a.stride_randval + columns >
                        std::numeric_limits<index_t>::max())
        return false;
    using Axis = std::pair<index_t, index_t>; // stride, extent
    std::array<Axis, 3> axes{{{a.stride_randval, a.seqlen_q},
                              {a.nhead_q > 1 ? a.nhead_stride_randval : 0, a.nhead_q},
                              {group || a.batch == 1 ? 0 : a.batch_stride_randval,
                               group ? 1 : a.batch}}};
    std::sort(axes.begin(), axes.end());
    long_index_t span = columns;
    for(const auto& [stride, extent] : axes)
    {
        if(extent == 1)
            continue;
        if(stride < span)
            return false;
        span += long_index_t(extent - 1) * stride;
    }
    return true;
}

struct NullBlockDropout
{
    template <typename BlockGemm, bool IsFwd = true, typename RandValDramBlockWindowTmp>
    __host__ __device__ static constexpr auto
    MakeRandvalDramWindow(RandValDramBlockWindowTmp& randval_dram_block_window_tmp,
                          index_t seqlen_qk_start)
    {
        (void)randval_dram_block_window_tmp;
        (void)seqlen_qk_start;

        return make_null_tile_window(make_tuple(number<0>{}, number<0>{}));
    }
};

struct LogicalDropoutRandomGenerator
{
    CK_TILE_HOST_DEVICE static uint8_t randval(uint64_t seed,
                                               uint64_t offset,
                                               index_t batch_head,
                                               index_t m,
                                               index_t n)
    {
        const uint64_t lane = static_cast<uint64_t>((m % 32) * 2 + ((n % 32) / 16));
        philox ph(seed, offset + static_cast<uint64_t>(batch_head) * 64 + lane);
        unsigned long long subsequence = static_cast<unsigned long long>(
            static_cast<uint64_t>(m / 32) | (static_cast<uint64_t>(n / 32) << 32));
        uint8_t random_uint8_t[16];
        ph.get_random_16x8(random_uint8_t, reinterpret_cast<unsigned long long&>(subsequence));
        return random_uint8_t[n % 16];
    }
};

// Keep the byte comparison used by stored-mask consumers. The
// byte straddling the requested keep probability also needs 16 fractional bits.
struct DropoutThreshold
{
    uint8_t byte   = 255;
    uint32_t count = 0;

    static DropoutThreshold make(float keep)
    {
        return {static_cast<uint8_t>(keep * 255.f), static_cast<uint32_t>(keep * 0x1p24f)};
    }

    using Samples = ext_vector_t<uint8_t, 16>;
    using Words   = ext_vector_t<uint32_t, 4>;

    CK_TILE_HOST_DEVICE Samples sample(const philox& ph, uint64_t tile) const
    {
        const auto raw = ph.get_philox_4x32(tile);
        const uint32_t fraction = count & 0xffff;
        if(fraction == 0)
            return bit_cast<Samples>(raw);

        // One independent suffix per pair suffices unless both high bytes are
        // on the boundary. Tile coordinates never use the two top bits.
        const uint32_t boundary = count >> 16;
        auto words = bit_cast<Words>(raw);
        Words matches; // One low bit per boundary byte.
        uint32_t collision = 0;
#pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            const uint32_t x = words[i] ^ (boundary * 0x01010101u);
            // Add 127 to each low seven bits; zero bytes alone leave bit 7 clear.
            const uint32_t high = ((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x;
            matches[i] = (~high & 0x80808080u) >> 7;
            collision |= matches[i] & (matches[i] >> 8);
        }
        const auto even = bit_cast<Words>(ph.get_philox_4x32(tile | (1ull << 63)));
        Words replacements;
#pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            replacements[i] = ((even[i] & 0xffffu) >= fraction ? 0x0101u : 0) |
                              ((even[i] >> 16) >= fraction ? 0x01010000u : 0);
        }
        // If any pair hits twice, replace the odd suffixes for the entire tile.
        if(collision & 0x00010001u)
        {
            const auto odd = bit_cast<Words>(ph.get_philox_4x32(tile | (1ull << 62)));
#pragma unroll
            for(int i = 0; i < 4; ++i)
                replacements[i] = (replacements[i] & 0x00010001u) |
                                  ((odd[i] & 0xffffu) >= fraction ? 0x0100u : 0) |
                                  ((odd[i] >> 16) >= fraction ? 0x01000000u : 0);
        }
        // Each matching byte changes from boundary to byte or byte + 1.
        // Both results fit in a byte, so neighboring bytes cannot change.
#pragma unroll
        for(int i = 0; i < 4; ++i)
            words[i] += (replacements[i] & matches[i]) + (byte - boundary) * matches[i];
        return bit_cast<Samples>(words);
    }

    template <typename T>
    CK_TILE_HOST_DEVICE Samples generate(const philox& ph, uint64_t tile) const
    {
#if defined(__gfx936__) || defined(__gfx938__)
        if constexpr(std::is_same_v<T, fp16_t> || std::is_same_v<T, bf16_t> ||
                     std::is_same_v<T, float>)
            return sample(ph, tile);
#endif
        return bit_cast<Samples>(ph.get_philox_4x32(tile));
    }
};

struct BlockDropout
{
    CK_TILE_HOST_DEVICE BlockDropout(index_t i_batch,
                                     index_t i_head,
                                     index_t nheads,
                                     unsigned long long seed,
                                     unsigned long long offset,
                                     float rp_undrop_,
                                     DropoutThreshold threshold_,
                                     bool is_store_randval_)
        : ph(seed, offset + (uint64_t(i_batch) * nheads + i_head) * get_warp_size() + get_lane_id()),
          rp_undrop(rp_undrop_),
          threshold(threshold_),
          is_store_randval(is_store_randval_)
    {
    }

    template <typename BlockGemm, bool IsFwd = true, typename RandValDramBlockWindowTmp>
    CK_TILE_HOST_DEVICE static constexpr auto
    MakeRandvalDramWindow(RandValDramBlockWindowTmp& randval_dram_block_window_tmp,
                          index_t seqlen_qk_start)
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                    = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp     = config.template at<1>();
        constexpr index_t NWarp     = config.template at<2>();
        constexpr index_t kMPerStep = MWarp * WG::kM;
        constexpr index_t kNPerStep = NWarp * WG::kN;

        const auto block_origin  = randval_dram_block_window_tmp.get_window_origin();
        auto randval_dram_window = [&]() {
            if constexpr(IsFwd)
            {
                return make_tile_window(
                    randval_dram_block_window_tmp.get_bottom_tensor_view(),
                    ck_tile::make_tuple(number<kMPerStep>{}, number<kNPerStep>{}),
                    {block_origin.at(number<0>{}), seqlen_qk_start}); // M/N
            }
            else
            {
                return make_tile_window(
                    randval_dram_block_window_tmp.get_bottom_tensor_view(),
                    ck_tile::make_tuple(number<kMPerStep>{}, number<kNPerStep>{}),
                    {seqlen_qk_start, block_origin.at(number<1>{})}); // M/N
            }
        }();

        return randval_dram_window;
    }

    template <typename BlockGemm>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRandValLdsBlockDescriptor()
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                    = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp     = config.template at<1>();
        constexpr index_t kMPerStep = MWarp * WG::kM;
        constexpr index_t kNPerStep = WG::kN;
        constexpr index_t kN1       = 8;
        constexpr index_t kN0       = kNPerStep / kN1;

        constexpr auto randval_lds_block_desc_0 = make_naive_tensor_descriptor(
            ck_tile::make_tuple(number<kN0>{}, number<kMPerStep>{}, number<kN1>{}),
            ck_tile::make_tuple(number<(kMPerStep + 1) * kN1>{}, number<kN1>{}, number<1>{}),
            number<kN1>{},
            number<1>{});

        constexpr auto randval_lds_block_desc = transform_tensor_descriptor(
            randval_lds_block_desc_0,
            ck_tile::make_tuple(
                make_pass_through_transform(number<kMPerStep>{}),
                make_merge_transform(ck_tile::make_tuple(number<kN0>{}, number<kN1>{}))),
            ck_tile::make_tuple(sequence<1>{}, sequence<0, 2>{}),
            ck_tile::make_tuple(sequence<0>{}, sequence<1>{}));

        return randval_lds_block_desc;
    }

    template <typename BlockGemm>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRandValTileDistribution()
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp = config.template at<1>();
        constexpr index_t NWarp = config.template at<2>();

        constexpr index_t MIterPerWarp = 1;
        constexpr index_t NIterPerWarp = 1;

        constexpr auto randval_block_outer_part_dstr_encoding = tile_distribution_encoding<
            sequence<>,
            tuple<sequence<MIterPerWarp, MWarp>, sequence<NIterPerWarp, NWarp>>,
            tuple<sequence<1, 2>>,
            tuple<sequence<1, 1>>,
            sequence<1, 2>,
            sequence<0, 0>>{};

        using RandValBlockInnerPartDstrEncoding = typename WG::CWarpDstrEncoding;
        constexpr auto randval_block_inner_part_dstr_encoding =
            RandValBlockInnerPartDstrEncoding{};

        constexpr auto randval_block_part_dstr_encode =
            detail::make_embed_tile_distribution_encoding(randval_block_outer_part_dstr_encoding,
                                                          randval_block_inner_part_dstr_encoding);

        return make_static_tile_distribution(randval_block_part_dstr_encode);
    }

    template <typename BlockGemm>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRandValLdsShuffleTileDistribution()
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp = config.template at<1>();
        constexpr index_t NWarp = config.template at<2>();

        constexpr index_t MIterPerWarp = 1;
        constexpr index_t NIterPerWarp = 1;

        constexpr auto randval_block_outer_part_dstr_encoding = tile_distribution_encoding<
            sequence<>,
            tuple<sequence<MIterPerWarp, MWarp>, sequence<NIterPerWarp, NWarp>>,
            tuple<sequence<1, 2>>,
            tuple<sequence<1, 1>>,
            sequence<1, 2>,
            sequence<0, 0>>{};

        constexpr auto randval_block_part_dstr_encode =
            detail::make_embed_tile_distribution_encoding(randval_block_outer_part_dstr_encoding,
                                                          typename WG::CWarpDstrEncoding{});

        return make_static_tile_distribution(randval_block_part_dstr_encode);
    }

    template <typename BlockGemm,
              typename PComputeDataType,
              typename RandValOutputDataType,
              typename PComputeWindow,
              typename RandValDramWindow>
    CK_TILE_HOST_DEVICE void Run(void* randval_ptr,
                                 const index_t start_n0_idx,
                                 PComputeWindow& p_compute,
                                 RandValDramWindow& randval_dram_window,
                                 bool scale_weights = true) const
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                     = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp      = config.template at<1>();
        constexpr index_t NWarp      = config.template at<2>();
        using BlockGemmShape         = remove_cvref_t<typename BlockGemm::BlockGemmShape>;
        constexpr index_t kMPerBlock = BlockGemmShape::kM;
        constexpr index_t kNPerBlock = BlockGemmShape::kN;
        constexpr index_t kMPerStep  = MWarp * WG::kM;
        constexpr index_t kNPerStep  = NWarp * WG::kN;

        // randval tile in LDS
        auto randval_lds = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<uint8_t*>(randval_ptr), MakeRandValLdsBlockDescriptor<BlockGemm>());

        auto randval_lds_window = make_tile_window(
            randval_lds, MakeRandValLdsBlockDescriptor<BlockGemm>().get_lengths(), {0, 0});

        // register distribute
        auto randval_dist_generated =
            make_static_distributed_tensor<uint8_t>(MakeRandValTileDistribution<BlockGemm>());
        static_assert(randval_dist_generated.kThreadElementSpaceSize == 16);

        static_assert(kMPerBlock == kMPerStep && kNPerBlock == kNPerStep,
                      "dropout randval assumes the block gemm covers the P tile in one step");

        auto randval_lds_read_window =
            make_tile_window(randval_lds_window.get_bottom_tensor_view(),
                             randval_lds_window.get_window_lengths(),
                             randval_lds_window.get_window_origin(),
                             p_compute.get_tile_distribution());

        const int start_m0_idx = randval_dram_window.get_window_origin().at(number<0>{});
        if(is_store_randval)
        {
            static_for<0, kMPerBlock / kMPerStep, 1>{}([&](auto i_m0) {
                static_for<0, kNPerBlock / kNPerStep, 1>{}([&](auto i_n0) {
                    //TODO: support get_sub_warp_id for WASP
                    int block_row_start = (start_m0_idx / WG::kM) + (i_m0 * MWarp) + get_warp_id();
                    int block_col_start = (start_n0_idx / WG::kN) + i_n0;
                    uint2 rowcol        = make_uint2(block_row_start, block_col_start);

                    // generate random number
                    const auto random_uint8_t = threshold.generate<typename BlockGemm::ADataType>(
                        ph, bit_cast<uint64_t>(rowcol));

                    constexpr auto randval_dist_generated_spans =
                        decltype(randval_dist_generated)::get_distributed_spans();
                    int i_random_idx = 0;
                    sweep_tile_span(randval_dist_generated_spans[number<0>{}], [&](auto idx0) {
                        sweep_tile_span(randval_dist_generated_spans[number<1>{}], [&](auto idx1) {
                            constexpr auto i_j_idx          = ck_tile::make_tuple(idx0, idx1);
                            randval_dist_generated(i_j_idx) = random_uint8_t[i_random_idx++];
                        });
                    });
                    // save to LDS
                    store_tile(randval_lds_window, randval_dist_generated);
                    block_sync_lds();
                    // read from LDS to register
                    auto randval = load_tile(randval_lds_read_window);
                    // save to Global
                    const auto randval_store = cast_tile<RandValOutputDataType>(randval);
                    store_tile(randval_dram_window, randval_store);
                    move_tile_window(randval_dram_window, {0, kNPerStep});
                });
                move_tile_window(randval_dram_window, {kMPerStep, -kNPerBlock});
            });
            move_tile_window(randval_dram_window, {-kMPerBlock, kNPerBlock});
        };
        static_for<0, kMPerBlock / kMPerStep, 1>{}([&](auto i_m0) {
            static_for<0, kNPerBlock / kNPerStep, 1>{}([&](auto i_n0) {
                //TODO: support get_sub_warp_id for WASP
                int block_row_start = (start_m0_idx / WG::kM) + (i_m0 * MWarp) + get_warp_id();
                int block_col_start = (start_n0_idx / WG::kN) + i_n0;
                uint2 rowcol        = make_uint2(block_row_start, block_col_start);

                // generate random number
                const auto random_uint8_t = threshold.generate<typename BlockGemm::ADataType>(
                    ph, bit_cast<uint64_t>(rowcol));

                constexpr auto randval_dist_generated_spans =
                    decltype(randval_dist_generated)::get_distributed_spans();
                int i_random_idx = 0;
                sweep_tile_span(randval_dist_generated_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(randval_dist_generated_spans[number<1>{}], [&](auto idx1) {
                        constexpr auto i_j_idx          = ck_tile::make_tuple(idx0, idx1);
                        randval_dist_generated(i_j_idx) = random_uint8_t[i_random_idx++];
                    });
                });
                // save to LDS
                store_tile(randval_lds_window, randval_dist_generated);
                block_sync_lds();
                // read from LDS to register
                auto randval                 = load_tile(randval_lds_read_window);
                constexpr auto randval_spans = decltype(randval)::get_distributed_spans();
                sweep_tile_span(randval_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(randval_spans[number<1>{}], [&](auto idx1) {
                        constexpr auto p_idx = ck_tile::make_tuple(idx0, idx1);
                        p_compute(p_idx)     = randval[p_idx] <= threshold.byte
                                                   ? p_compute[p_idx] * (scale_weights ? rp_undrop : 1.f)
                                                   : PComputeDataType(0);
                    });
                });
            });
        });
    }

    ck_tile::philox ph;
    const float rp_undrop;
    const DropoutThreshold threshold;
    const bool is_store_randval;
};

template <bool IsDropout_, bool IsWG32_, bool IsStoreRandval_>
struct BlockDropoutBwd;

template <bool IsWG32_, bool IsStoreRandval_>
struct BlockDropoutBwd<false, IsWG32_, IsStoreRandval_>
{
    static constexpr bool IsDropout      = false;
    static constexpr bool IsLoadRandval  = false;
    static constexpr bool IsStoreRandval = IsStoreRandval_;

    template <typename BlockGemm, bool IsFwd = true, typename RandValDramBlockWindowTmp>
    __host__ __device__ static constexpr auto
    MakeRandvalDramWindow(RandValDramBlockWindowTmp& randval_dram_block_window_tmp,
                          index_t seqlen_qk_start)
    {
        (void)randval_dram_block_window_tmp;
        (void)seqlen_qk_start;

        return make_null_tile_window(make_tuple(number<0>{}, number<0>{}));
    }
};

template <bool IsWG32_, bool IsStoreRandval_>
struct BlockDropoutBwd<true, IsWG32_, IsStoreRandval_>
{
    static constexpr bool IsDropout = true;
    static constexpr bool IsLoadRandval = false;
    // true:  32*32 warp gemm
    // false: 16*16 warp gemm
    static constexpr bool IsWG32         = IsWG32_;
    static constexpr bool IsStoreRandval = IsStoreRandval_;
    //TODO: support get_sub_warp_id for WASP

    CK_TILE_HOST_DEVICE BlockDropoutBwd(index_t i_batch,
                                        index_t i_head,
                                        index_t nheads,
                                        unsigned long long seed,
                                        unsigned long long offset,
                                        float rp_undrop_,
                                        uint8_t p_undrop_in_uint8_t_)
        : ph(seed,
             offset + (uint64_t(i_batch) * nheads + i_head) * get_warp_size() +
                 (IsWG32 ? get_lane_id() : ((get_lane_id() & 47) + ((get_warp_id() & 1) << 4)))),
          rp_undrop(rp_undrop_),
          p_undrop_in_uint8_t(p_undrop_in_uint8_t_)
    {
    }

    template <typename BlockGemm, bool IsFwd = true, typename RandValDramBlockWindowTmp>
    CK_TILE_HOST_DEVICE static constexpr auto
    MakeRandvalDramWindow(RandValDramBlockWindowTmp& randval_dram_block_window_tmp,
                          index_t seqlen_qk_start)
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                              = remove_cvref_t<decltype(config.template at<0>())>;
        using BlockGemmShape                  = remove_cvref_t<typename BlockGemm::BlockGemmShape>;
        using WG                              = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t kMPerBlock          = BlockGemmShape::kM;
        constexpr index_t MWarp               = config.template at<1>();
        constexpr index_t NWarp               = config.template at<2>();
        constexpr bool MBwdWG16MultiIterCheck = (!IsFwd) && (!IsWG32) && (kMPerBlock > 16);
        constexpr index_t kMPerStep           = [&]() {
            if constexpr(MBwdWG16MultiIterCheck)
            {
                return MWarp * WG::kM * 2;
            }
            else
            {
                return MWarp * WG::kM;
            }
        }();
        constexpr index_t kNPerStep = NWarp * WG::kN;

        const auto block_origin  = randval_dram_block_window_tmp.get_window_origin();
        auto randval_dram_window = [&]() {
            if constexpr(IsFwd)
            {
                return make_tile_window(
                    randval_dram_block_window_tmp.get_bottom_tensor_view(),
                    ck_tile::make_tuple(number<kMPerStep>{}, number<kNPerStep>{}),
                    {block_origin.at(number<0>{}), seqlen_qk_start}); // M/N
            }
            else
            {
                return make_tile_window(
                    randval_dram_block_window_tmp.get_bottom_tensor_view(),
                    ck_tile::make_tuple(number<kMPerStep>{}, number<kNPerStep>{}),
                    {seqlen_qk_start, block_origin.at(number<1>{})}); // M/N
            }
        }();

        return randval_dram_window;
    }

    template <typename BlockGemm>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRandValLdsBlockDescriptor()
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                    = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp     = config.template at<1>();
        constexpr index_t kMPerStep = MWarp * WG::kM;
        constexpr index_t kNPerStep = WG::kN;
        constexpr index_t kN1       = 8;
        constexpr index_t kN0       = kNPerStep / kN1;

        constexpr auto randval_lds_block_desc_0 = make_naive_tensor_descriptor(
            ck_tile::make_tuple(number<kN0>{}, number<kMPerStep>{}, number<kN1>{}),
            ck_tile::make_tuple(number<(kMPerStep + 1) * kN1>{}, number<kN1>{}, number<1>{}),
            number<kN1>{},
            number<1>{});

        constexpr auto randval_lds_block_desc = transform_tensor_descriptor(
            randval_lds_block_desc_0,
            ck_tile::make_tuple(
                make_pass_through_transform(number<kMPerStep>{}),
                make_merge_transform(ck_tile::make_tuple(number<kN0>{}, number<kN1>{}))),
            ck_tile::make_tuple(sequence<1>{}, sequence<0, 2>{}),
            ck_tile::make_tuple(sequence<0>{}, sequence<1>{}));

        return randval_lds_block_desc;
    }

    template <typename BlockGemm, bool IsFwd = true>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRandValTileDistribution()
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                              = remove_cvref_t<decltype(config.template at<0>())>;
        using BlockGemmShape                  = remove_cvref_t<typename BlockGemm::BlockGemmShape>;
        constexpr index_t kMPerBlock          = BlockGemmShape::kM;
        constexpr index_t MWarp               = config.template at<1>();
        constexpr index_t NWarp               = config.template at<2>();
        constexpr bool MBwdWG16MultiIterCheck = (!IsFwd) && (!IsWG32) && (kMPerBlock > 16);

        constexpr index_t MIterPerWarp = [&]() {
            if constexpr(MBwdWG16MultiIterCheck)
            {
                return 2;
            }
            else
            {
                return 1;
            }
        }();
        constexpr index_t NIterPerWarp = 1;

        constexpr auto randval_block_outer_part_dstr_encoding = tile_distribution_encoding<
            sequence<>,
            tuple<sequence<MIterPerWarp, MWarp>, sequence<NIterPerWarp, NWarp>>,
            tuple<sequence<1, 2>>,
            tuple<sequence<1, 1>>,
            sequence<1, 2>,
            sequence<0, 0>>{};

        using RandValBlockInnerPartDstrEncoding = typename WG::CWarpDstrEncoding;
        constexpr auto randval_block_inner_part_dstr_encoding =
            RandValBlockInnerPartDstrEncoding{};

        constexpr auto randval_block_part_dstr_encode =
            detail::make_embed_tile_distribution_encoding(randval_block_outer_part_dstr_encoding,
                                                          randval_block_inner_part_dstr_encoding);

        return make_static_tile_distribution(randval_block_part_dstr_encode);
    }

    template <typename BlockGemm>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRandValLdsShuffleTileDistribution()
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp = config.template at<1>();
        constexpr index_t NWarp = config.template at<2>();

        constexpr index_t MIterPerWarp = 1;
        constexpr index_t NIterPerWarp = 1;

        constexpr auto randval_block_outer_part_dstr_encoding = tile_distribution_encoding<
            sequence<>,
            tuple<sequence<MIterPerWarp, MWarp>, sequence<NIterPerWarp, NWarp>>,
            tuple<sequence<1, 2>>,
            tuple<sequence<1, 1>>,
            sequence<1, 2>,
            sequence<0, 0>>{};

        constexpr auto randval_block_part_dstr_encode =
            detail::make_embed_tile_distribution_encoding(randval_block_outer_part_dstr_encoding,
                                                          typename WG::CWarpDstrEncoding{});

        return make_static_tile_distribution(randval_block_part_dstr_encode);
    }

    template <typename BlockGemm,
              typename PComputeDataType,
              typename RandValOutputDataType,
              typename PComputeWindow,
              typename RandValDramWindow>
    CK_TILE_HOST_DEVICE void Run(void* randval_ptr,
                                 const index_t start_m0_idx,
                                 const index_t start_n0_idx,
                                 PComputeWindow& p_compute,
                                 RandValDramWindow& randval_dram_window) const
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                     = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp      = config.template at<1>();
        constexpr index_t NWarp      = config.template at<2>();
        using BlockGemmShape         = remove_cvref_t<typename BlockGemm::BlockGemmShape>;
        constexpr index_t kMPerBlock = BlockGemmShape::kM;
        constexpr index_t kNPerBlock = BlockGemmShape::kN;
        constexpr index_t kMPerStep  = MWarp * WG::kM;
        constexpr index_t kNPerStep  = NWarp * WG::kN;

        // randval tile in LDS
        auto randval_lds = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<uint8_t*>(randval_ptr), MakeRandValLdsBlockDescriptor<BlockGemm>());

        auto randval_lds_window = make_tile_window(
            randval_lds, MakeRandValLdsBlockDescriptor<BlockGemm>().get_lengths(), {0, 0});

        // register distribute
        auto randval_dist_generated =
            make_static_distributed_tensor<uint8_t>(MakeRandValTileDistribution<BlockGemm>());
        static_assert(randval_dist_generated.kThreadElementSpaceSize == 16);

        static_assert(kMPerBlock == kMPerStep && kNPerBlock == kNPerStep,
                      "dropout randval assumes the block gemm covers the P tile in one step");

        auto randval_lds_read_window =
            make_tile_window(randval_lds_window.get_bottom_tensor_view(),
                             randval_lds_window.get_window_lengths(),
                             randval_lds_window.get_window_origin(),
                             p_compute.get_tile_distribution());
        //TODO: support get_sub_warp_id for WASP
        static_for<0, kMPerBlock / kMPerStep, 1>{}([&](auto i_m0) {
            static_for<0, kNPerBlock / kNPerStep, 1>{}([&](auto i_n0) {
                int block_row_start = (start_m0_idx / WG::kM) + (i_m0 * MWarp) + get_warp_id();
                int block_col_start = (start_n0_idx / WG::kN) + i_n0;
                uint2 rowcol        = make_uint2(block_row_start, block_col_start);

                // generate random number
                uint8_t random_uint8_t[16];
                ph.get_random_16x8(random_uint8_t, reinterpret_cast<unsigned long long&>(rowcol));

                constexpr auto randval_dist_generated_spans =
                    decltype(randval_dist_generated)::get_distributed_spans();
                int i_random_idx = 0;
                sweep_tile_span(randval_dist_generated_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(randval_dist_generated_spans[number<1>{}], [&](auto idx1) {
                        constexpr auto i_j_idx          = ck_tile::make_tuple(idx0, idx1);
                        randval_dist_generated(i_j_idx) = random_uint8_t[i_random_idx++];
                    });
                });
                // save to LDS
                store_tile(randval_lds_window, randval_dist_generated);
                block_sync_lds();
                // read from LDS to register
                auto randval                 = load_tile(randval_lds_read_window);
                constexpr auto randval_spans = decltype(randval)::get_distributed_spans();
                sweep_tile_span(randval_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(randval_spans[number<1>{}], [&](auto idx1) {
                        constexpr auto p_idx = ck_tile::make_tuple(idx0, idx1);
                        p_compute(p_idx)     = randval[p_idx] <= p_undrop_in_uint8_t
                                                   ? p_compute[p_idx] * rp_undrop
                                                   : PComputeDataType(0);
                    });
                });
                // save to Global
                if constexpr(IsStoreRandval)
                {
                    const auto randval_store = cast_tile<RandValOutputDataType>(randval);
                    store_tile(randval_dram_window, randval_store);
                    move_tile_window(randval_dram_window, {0, kNPerStep});
                }
            });
            if constexpr(IsStoreRandval)
            {
                move_tile_window(randval_dram_window, {kMPerStep, -kNPerBlock});
            }
        });
        if constexpr(IsStoreRandval)
        {
            move_tile_window(randval_dram_window, {-kMPerBlock, kNPerBlock});
        }
    }

    template <typename BlockGemm,
              typename RandValOutputDataType,
              typename PComputeWindow,
              typename RandValDramWindow>
    CK_TILE_HOST_DEVICE void Run(const index_t start_m0_idx,
                                 const index_t start_n0_idx,
                                 PComputeWindow& p_compute,
                                 RandValDramWindow& randval_dram_window) const
    {
        constexpr auto config =
            BlockGemm::Policy::template GetWarpGemmMWarpNWarp<typename BlockGemm::Problem>();
        using WG                               = remove_cvref_t<decltype(config.template at<0>())>;
        constexpr index_t MWarp                = config.template at<1>();
        constexpr index_t NWarp                = config.template at<2>();
        using BlockGemmShape                   = remove_cvref_t<typename BlockGemm::BlockGemmShape>;
        constexpr index_t kMPerBlock           = BlockGemmShape::kM;
        constexpr index_t kNPerBlock           = BlockGemmShape::kN;
        constexpr bool MBwdWG16MultiIterCheck  = (!IsWG32) && (kMPerBlock > 16);
        constexpr bool MBwdWG16SingleIterCheck = (!IsWG32) && (kMPerBlock == 16);
        constexpr index_t kMPerStep            = [&]() {
            if constexpr(MBwdWG16MultiIterCheck)
            {
                return MWarp * WG::kM * 2;
            }
            else
            {
                return MWarp * WG::kM;
            }
        }();
        constexpr index_t kNPerStep = NWarp * WG::kN;

        // register distribute
        auto randval = make_static_distributed_tensor<uint8_t>(
            MakeRandValTileDistribution<BlockGemm, false>());
        if constexpr(IsWG32)
            static_assert(randval.kThreadElementSpaceSize == 16);
        else
            static_assert(randval.kThreadElementSpaceSize == 4 ||
                          randval.kThreadElementSpaceSize == 8);

        static_for<0, kNPerBlock / kNPerStep, 1>{}([&](auto i_n0) {
            static_for<0, kMPerBlock / kMPerStep, 1>{}([&](auto i_m0) {
                int block_row_start, block_col_start;
                //TODO: support get_sub_warp_id for WASP
                if constexpr(IsWG32)
                {
                    block_row_start = (start_m0_idx / WG::kM) + i_m0;
                    block_col_start = (start_n0_idx / WG::kN) + (i_n0 * NWarp) + get_warp_id();
                }
                else
                {
                    block_row_start = start_m0_idx / 32 + i_m0;
                    block_col_start = (start_n0_idx / 32) + get_warp_id() / 2 + i_n0 * 2;
                }
                uint2 rowcol = make_uint2(block_row_start, block_col_start);

                // generate random number
                uint8_t random_uint8_t[16];
                if constexpr(MBwdWG16SingleIterCheck)
                {
                    // m0t0 ~m0t15/m0t32~m0t47: 0
                    // m0t16~m0t31/m0t48~m0t63: 1
                    // m1t0 ~m1t15/m1t32~m1t47: 2
                    // m1t16~m1t31/m1t48~m1t63: 3
                    const index_t start_idx =
                        ((get_lane_id() >> 4) & 1) + (((start_m0_idx >> 4) & 1) << 1);
                    ph.get_random_4x8(
                        random_uint8_t, reinterpret_cast<unsigned long long&>(rowcol), start_idx);
                }
                else if constexpr(MBwdWG16MultiIterCheck)
                {
                    // t0 ~t15/t32~t47: 0
                    // t16~t31/t48~t63: 1
                    const index_t start_idx = (get_lane_id() >> 4) & 1;
                    ph.get_random_8x8(
                        random_uint8_t, reinterpret_cast<unsigned long long&>(rowcol), start_idx);
                }
                else
                {
                    ph.get_random_16x8(random_uint8_t,
                                       reinterpret_cast<unsigned long long&>(rowcol));
                }

                constexpr auto randval_spans = decltype(randval)::get_distributed_spans();
                int i_random_idx             = 0;
                sweep_tile_span(randval_spans[number<0>{}], [&](auto idx0) {
                    sweep_tile_span(randval_spans[number<1>{}], [&](auto idx1) {
                        constexpr auto r_idx  = ck_tile::make_tuple(idx0, idx1);
                        randval(r_idx)        = random_uint8_t[i_random_idx++];
                        constexpr auto p_idx0 = tile_distributed_index<i_m0 + idx0.impl_.at(0),
                                                                       idx0.impl_.at(1),
                                                                       idx0.impl_.at(2)>{};
                        constexpr auto p_idx1 = tile_distributed_index<i_n0>{};
                        constexpr auto p_idx  = ck_tile::make_tuple(p_idx0, p_idx1);
                        p_compute(p_idx)      = randval[r_idx] <= p_undrop_in_uint8_t
                                                    ? p_compute[p_idx]
                                                    : -p_compute[p_idx];
                    });
                });
                // save to Global
                if constexpr(IsStoreRandval)
                {
                    const auto randval_store = cast_tile<RandValOutputDataType>(randval);
                    store_tile(randval_dram_window, randval_store);
                    move_tile_window(randval_dram_window, {kMPerStep, 0});
                }
            });
            if constexpr(IsStoreRandval)
            {
                move_tile_window(randval_dram_window, {-kMPerBlock, kNPerStep});
            }
        });
        if constexpr(IsStoreRandval)
        {
            move_tile_window(randval_dram_window, {kMPerBlock, -kNPerBlock});
        }
    }

    ck_tile::philox ph;
    const float rp_undrop;
    const uint8_t p_undrop_in_uint8_t;
};

template <bool IsStoreRandval_>
struct BlockDropoutBwdLoadRandval
{
    static constexpr bool IsDropout      = true;
    static constexpr bool IsLoadRandval  = true;
    static constexpr bool IsStoreRandval = IsStoreRandval_;

    CK_TILE_HOST_DEVICE BlockDropoutBwdLoadRandval(index_t i_batch,
                                                   index_t i_head,
                                                   index_t nheads,
                                                   unsigned long long seed,
                                                   unsigned long long offset,
                                                   float rp_undrop_,
                                                   uint8_t p_undrop_in_uint8_t_)
        : p_undrop_in_uint8_t(p_undrop_in_uint8_t_)
    {
        (void)i_batch;
        (void)i_head;
        (void)nheads;
        (void)seed;
        (void)offset;
        (void)rp_undrop_;
    }

    template <typename BlockGemm, bool IsFwd = true, typename RandValDramBlockWindowTmp>
    CK_TILE_HOST_DEVICE static constexpr auto
    MakeRandvalDramWindow(RandValDramBlockWindowTmp& randval_dram_block_window_tmp,
                          index_t seqlen_qk_start)
    {
        static_assert(!IsFwd, "BlockDropoutBwdLoadRandval is bwd-only");
        const auto block_origin = randval_dram_block_window_tmp.get_window_origin();
        return make_tile_window(randval_dram_block_window_tmp.get_bottom_tensor_view(),
                                randval_dram_block_window_tmp.get_window_lengths(),
                                {seqlen_qk_start, block_origin.at(number<1>{})}); // M/N
    }

    template <typename BlockGemm,
              typename RandValOutputDataType,
              typename PComputeWindow,
              typename RandValDramWindow>
    CK_TILE_HOST_DEVICE void Run(const index_t start_m0_idx,
                                 const index_t start_n0_idx,
                                 PComputeWindow& p,
                                 RandValDramWindow& randval_dram_window) const
    {
        auto load_window = make_tile_window(randval_dram_window.get_bottom_tensor_view(),
                                            randval_dram_window.get_window_lengths(),
                                            {start_m0_idx, start_n0_idx},
                                            p.get_tile_distribution());
        const auto randval = load_tile(load_window);

        constexpr auto p_spans = remove_cvref_t<decltype(p)>::get_distributed_spans();
        sweep_tile_span(p_spans[number<0>{}], [&](auto idx0) {
            sweep_tile_span(p_spans[number<1>{}], [&](auto idx1) {
                constexpr auto i_j_idx = ck_tile::make_tuple(idx0, idx1);
                p(i_j_idx)             = static_cast<uint8_t>(randval[i_j_idx]) <= p_undrop_in_uint8_t
                                             ? p[i_j_idx]
                                             : -p[i_j_idx];
            });
        });
    }

    const uint8_t p_undrop_in_uint8_t;
};

// Replays the random bytes used by the 16x64 QK tiles in qr_async.
template <bool IsStoreRandval_>
struct BlockDropoutBwdReplayHcu
{
    static constexpr bool IsDropout      = true;
    static constexpr bool IsLoadRandval  = false;
    static constexpr bool IsStoreRandval = IsStoreRandval_;

    CK_TILE_HOST_DEVICE BlockDropoutBwdReplayHcu(index_t i_batch,
                                                index_t i_head,
                                                index_t nheads,
                                                unsigned long long seed,
                                                unsigned long long offset,
                                                float,
                                                DropoutThreshold threshold)
        : seed_(seed),
          offset_(offset + (static_cast<unsigned long long>(i_batch) * nheads + i_head) * 64),
          threshold_(threshold)
    {
    }

    template <typename BlockGemm, bool IsFwd = true, typename Window>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRandvalDramWindow(Window& window,
                                                                   index_t start_m)
    {
        static_assert(!IsFwd, "BlockDropoutBwdReplayHcu is bwd-only");
        if constexpr(IsStoreRandval)
            return make_tile_window(window.get_bottom_tensor_view(),
                                    window.get_window_lengths(),
                                    {start_m, window.get_window_origin().at(number<1>{})});
        else
            return make_null_tile_window(window.get_window_lengths());
    }

    template <typename BlockGemm, typename RandValOutputDataType, typename P, typename Window>
    CK_TILE_HOST_DEVICE void Run(index_t start_m, index_t start_n, P& p, Window& window) const
    {
        auto random_tile = make_static_distributed_tensor<uint8_t>(p.get_tile_distribution());
        constexpr auto spans = remove_cvref_t<P>::get_distributed_spans();
        sweep_tile_span(spans[number<0>{}], [&](auto mi) {
            sweep_tile_span(spans[number<1>{}], [&](auto ni) {
                constexpr auto idx = make_tuple(mi, ni);
                const auto coord =
                    get_x_indices_from_distributed_indices(p.get_tile_distribution(), idx);
                const auto m = start_m + coord.at(number<0>{});
                const auto n = start_n + coord.at(number<1>{});
                // Only gfx938 replays the 16-bit LitLts layout. FP32/TF32 use basic MMAC.
#if defined(__gfx938__)
                constexpr bool lit_lts = !std::is_same_v<typename BlockGemm::ADataType, float>;
#else
                constexpr bool lit_lts = false;
#endif
                const auto lane = lit_lts ? n % 16 + 16 * ((m % 16) / 4) : m % 16 + 16 * (n % 4);
                const auto byte = lit_lts ? (m % 4) * 4 + (n % 64) / 16 : (n % 64) / 4;
                const unsigned long long subsequence =
                    static_cast<unsigned long long>(m / 16) |
                    (static_cast<unsigned long long>(n / 64) << 32);
                philox generator(seed_, offset_ + lane);
                const auto values = threshold_.generate<typename BlockGemm::ADataType>(
                    generator, subsequence);
                random_tile(idx) = values[byte];
                p(idx) = values[byte] <= threshold_.byte ? p[idx] : -p[idx];
            });
        });
        if constexpr(IsStoreRandval)
        {
            auto output = make_tile_window(window.get_bottom_tensor_view(),
                                           window.get_window_lengths(),
                                           {start_m, start_n}, p.get_tile_distribution());
            store_tile(output, cast_tile<int8_t>(random_tile));
        }
    }

    const unsigned long long seed_;
    const unsigned long long offset_;
    const DropoutThreshold threshold_;
};

// The packed FP16/BF16 kernels generate and replay the same mask without storing it.
namespace fmha_half {

// Both packed passes must round the scaled logit before subtracting a
// maximum or LSE. An FMA would leave a residual even for identical logits.
CK_TILE_DEVICE float scaled_logit(float x, float scale)
{
    float z = x * scale;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(z));
#endif
    return z;
}

// Softmax weights are in [0, 1] before inverted dropout. Use the largest
// power of two representable in FP16 to preserve small weights through MMAC.
// Undo this factor in FP32 together with the reciprocal keep probability.
template <typename T>
inline constexpr float kDropoutWeightScale = std::is_same_v<T, fp16_t> ? 0x1p15f : 1.f;

// Match the qr_async 16x64 Philox tile. For each lane gfx936 assigns one
// query and 16 keys, while gfx938 assigns four queries and four keys.
struct DropoutRng
{
    using Words = ck_tile::ext_vector_t<uint32_t, 4>;
    using Bytes = ck_tile::ext_vector_t<uint8_t, 4>;
    ck_tile::philox ph;
    DropoutThreshold threshold;

    CK_TILE_DEVICE Words tile(int m, int n) const
    {
        return bit_cast<Words>(threshold.sample(ph, uint64_t(m / 16) | (uint64_t(n / 64) << 32)));
    }

    // Forward lane (g, l) needs row l and keys g + 4*j in each 16-key step.
    CK_TILE_DEVICE static Bytes forward(Words words, int step)
    {
#if defined(__gfx938__)
        const int l = threadIdx.x % 16;
        const int g = threadIdx.x / 16 % 4;
        uint32_t pack = 0;
#pragma unroll
        for(int j = 0; j < 4; ++j)
            pack |= ((words[j] >> (8 * step)) & 255u) << (8 * j);
        Bytes bytes{};
#pragma unroll
        for(int j = 0; j < 4; ++j)
            bytes[j] = __shfl(pack, 16 * (l / 4) + g + 4 * j, 64) >> (8 * (l % 4));
        return bytes;
#else
        return ck_tile::bit_cast<Bytes>(words[step]);
#endif
    }

    // Backward lane (g, l) owns rows 4*g + j and key 16*wave + l.
    CK_TILE_DEVICE static Bytes backward(Words words, int wave)
    {
        Bytes bytes{};
#if defined(__gfx938__)
#pragma unroll
        for(int j = 0; j < 4; ++j)
            bytes[j] = words[j] >> (8 * wave);
#else
        const int l = threadIdx.x % 16;
        const int g = threadIdx.x / 16 % 4;
#pragma unroll
        for(int j = 0; j < 4; ++j)
            bytes[j] = __shfl(words[wave], 16 * (l % 4) + 4 * g + j, 64) >> (8 * (l / 4));
#endif
        return bytes;
    }
};

struct DropoutArgs
{
    uint64_t seed, offset;
    const uint64_t *seed_ptr, *offset_ptr;
    int nheads;
    float inv_keep;
    uint8_t threshold;
    uint32_t keep_count;

    template <typename A>
    static DropoutArgs make(const A& a)
    {
        DropoutArgs d{};
        const float keep = 1.f - a.p_drop;
        d.inv_keep       = 1.f / keep;
        const auto cut   = DropoutThreshold::make(keep);
        d.threshold      = cut.byte;
        d.keep_count     = cut.count;
        d.nheads         = a.nhead_q;
        if(a.drop_seed_offset.index() == 0)
        {
            const auto& pair = std::get<0>(a.drop_seed_offset);
            d.seed           = pair.first;
            d.offset         = pair.second;
        }
        else
        {
            const auto& pair = std::get<1>(a.drop_seed_offset);
            d.seed_ptr       = static_cast<const uint64_t*>(pair.first);
            d.offset_ptr     = static_cast<const uint64_t*>(pair.second);
        }
        return d;
    }

    CK_TILE_DEVICE DropoutRng rng(int batch, int head) const
    {
        const auto s = seed_ptr ? *seed_ptr : seed;
        const auto o = offset_ptr ? *offset_ptr : offset;
        const auto lane_offset = (uint64_t(batch) * nheads + head) * 64 + threadIdx.x % 64;
        return {ck_tile::philox(s, o + lane_offset), {threshold, keep_count}};
    }
};

} // namespace fmha_half

} // namespace ck_tile
