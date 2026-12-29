// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/group_gemm/epilogue/w16a16_nn_v7_epilogue.hpp"

namespace ck_tile {
namespace v7u_epi_detail {
CK_TILE_DEVICE uint32_t rounded_bf16_bits(float value)
{
    const uint32_t bits = bit_cast<uint32_t>(value);
    return bits + 0x7fffu + ((bits >> 16) & 1u);
}
} // namespace v7u_epi_detail

// Packed writeback for full tiles after the fixed K tail releases the input ring.
template <typename G, typename AccTile>
struct GroupedGemmV7DecodePackedBf16Epilogue
{
    using ODataType = bf16_t;
    using DsDataType = tuple<>;
    using DsLayout = tuple<>;
    using StoreVector = v7u_epi_detail::u32x4;
    static constexpr index_t NumDTensor = 0;
    static constexpr auto MemoryOperation = memory_operation_enum::set;

    static constexpr unsigned kVectorBytes = 16;
    static constexpr unsigned kRowBytes = G::kWaveTileN * sizeof(bf16_t);
    static constexpr unsigned kRowPitch = kRowBytes + kVectorBytes;
    static constexpr unsigned kSliceBytes = 16 * kRowPitch;
    static constexpr unsigned kUnitsPerRow = kRowBytes / kVectorBytes;
    static constexpr unsigned kRowsPerRead = G::kWaveSize / kUnitsPerRow;
    static constexpr unsigned kReadsPerLane = 16 / kRowsPerRead;
    static constexpr unsigned kWaveColumns = G::kBlockN / G::kWaveTileN;
    static constexpr unsigned kSlicesPerBatch = 2;
    static_assert(16 % kRowsPerRead == 0 && G::kWaveSize % kUnitsPerRow == 0);
    static_assert(G::kMTilesPerWave % kSlicesPerBatch == 0);
    static_assert(kSlicesPerBatch * kSliceBytes * G::kWaves <=
                  static_cast<unsigned>(G::kLdsBytes));

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE static uint32_t pack(float first, float second)
    {
        return __builtin_amdgcn_perm(v7u_epi_detail::rounded_bf16_bits(second),
                                     v7u_epi_detail::rounded_bf16_bits(first), 0x07060302);
    }

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void*)
    {
        const unsigned wave = threadIdx.x / G::kWaveSize;
        const unsigned lane = threadIdx.x % G::kWaveSize;
        const unsigned slab = wave * kSlicesPerBatch * kSliceBytes;
        const unsigned write_base = slab + (lane % 16) * kRowPitch + (lane / 16) * 4;
        const index_t wave_row = p.m_start + static_cast<index_t>(wave / kWaveColumns) * G::kWaveTileM;
        const index_t wave_col = p.n_start + static_cast<index_t>(wave % kWaveColumns) * G::kWaveTileN;
        auto* const out = static_cast<bf16_t*>(p.d_ptr);

#pragma unroll
        for(index_t m = 0; m < G::kMTilesPerWave; m += kSlicesPerBatch)
        {
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(index_t n = 0; n < G::kNTilesPerWave; ++n)
                {
                    const auto values = acc.v[(m + slice) * G::kNTilesPerWave + n];
                    const uint32_t first = pack(values[0], values[1]);
                    const uint32_t second = pack(values[2], values[3]);
                    const unsigned addr =
                        write_base + slice * kSliceBytes + static_cast<unsigned>(n) * 32;
                    asm volatile("ds_write2_b32 %0, %1, %2 offset1:4"
                                 ::"v"(addr), "v"(first), "v"(second) : "memory");
                }
            }
            v7u::wait_lds_data_arrived<false>(0);

            StoreVector segments[kSlicesPerBatch][kReadsPerLane];
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(unsigned j = 0; j < kReadsPerLane; ++j)
                {
                    const unsigned row = lane / kUnitsPerRow + kRowsPerRead * j;
                    const unsigned column = lane % kUnitsPerRow;
                    segments[slice][j] = v7u_epi_detail::ds_read_b128(
                        slab + slice * kSliceBytes + row * kRowPitch + column * kVectorBytes);
                }
            }
            // The register permutes must remain behind the wait for the inline LDS reads.
            v7u::wait_lds_data_arrived<false>(0);
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(unsigned j = 0; j < kReadsPerLane; ++j)
                {
                    const auto v = segments[slice][j];
                    const StoreVector contiguous{
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x05040100)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x05040100)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x07060302)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x07060302))};
                    const index_t row =
                        wave_row + (m + static_cast<index_t>(slice)) * 16 +
                        static_cast<index_t>(lane / kUnitsPerRow + kRowsPerRead * j);
                    const index_t column = wave_col + static_cast<index_t>(lane % kUnitsPerRow) * 8;
                    auto* const dst = &out[row * p.d_stride + column];
                    __builtin_memcpy(__builtin_assume_aligned(dst, kVectorBytes),
                                     &contiguous, sizeof(contiguous));
                }
            }
        }
    }
};

// With reversed MMAC operands, lane % 16 owns contiguous output columns.
template <typename G, typename AccTile>
struct GroupedGemmV7TransposedBf16Epilogue
{
    using ODataType = bf16_t;
    using DsDataType = tuple<>;
    using DsLayout = tuple<>;
    static constexpr index_t NumDTensor = 0;
    static constexpr auto MemoryOperation = memory_operation_enum::set;
    static constexpr int kWaveColumns = G::kBlockN / G::kWaveTileN;
    static_assert(G::kBlockN % G::kWaveTileN == 0 && G::kWaves % kWaveColumns == 0);
    static_assert(G::kWaveTileM * (G::kWaves / kWaveColumns) == G::kBlockM);

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void*)
    {
        const index_t wave = threadIdx.x / G::kWaveSize;
        const index_t lane = threadIdx.x % G::kWaveSize;
        const index_t first_row = p.m_start + (wave / kWaveColumns) * G::kWaveTileM + lane / 16;
        const index_t column = p.n_start + (wave % kWaveColumns) * G::kWaveTileN + lane % 16;
        auto* const out = static_cast<bf16_t*>(p.d_ptr);

        static_for<0, G::kMmacPerStage * 4, 1>{}([&](auto vi) {
            constexpr int v = decltype(vi)::value;
            constexpr int n = v % G::kNTilesPerWave;
            constexpr int component = (v / G::kNTilesPerWave) % 4;
            constexpr int m = v / (4 * G::kNTilesPerWave);
            const index_t row = first_row + 16 * m + 4 * component;
            auto* dst = out + static_cast<long_index_t>(row) * p.d_stride + column;
            const auto bits = v7u_epi_detail::rounded_bf16_bits(
                acc.v[m * G::kNTilesPerWave + n][component]);
            asm volatile("global_store_short_d16_hi %0, %1, off offset:%2"
                         :: "v"(dst), "v"(bits), "n"(16 * sizeof(bf16_t) * n) : "memory");
        });
    }
};

} // namespace ck_tile
