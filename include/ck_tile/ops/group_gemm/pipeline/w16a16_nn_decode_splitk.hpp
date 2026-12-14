// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"

namespace ck_tile {
namespace decode_nn_splitk {
using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));
using Bf16x8 = uint16_t __attribute__((ext_vector_type(8)));
using F32x4 = float __attribute__((ext_vector_type(4)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using Srd = int32_t __attribute__((ext_vector_type(4)));

struct Params
{
    const uint16_t* a;
    const uint16_t* b;
    uint16_t* c;
    int m, n, k, lda, ldb, ldc, m0, n0;
};

CK_TILE_DEVICE Srd descriptor(const void* ptr, uint32_t bytes)
{
    const auto address = reinterpret_cast<uint64_t>(ptr);
    // Raw byte addressing, no structured stride or cache-swizzle semantics.
    return Srd{(int32_t)address, (int32_t)(address >> 32), (int32_t)bytes, 0x00020000};
}

CK_TILE_DEVICE Bf16x4 load_a(Srd srd, uint64_t pair, uint32_t stage_offset)
{
    Bf16x4 value;
    asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 idxen offen\n"
                 : "=v"(value) : "v"(pair), "s"(srd), "s"(stage_offset) : "memory");
    return value;
}

CK_TILE_DEVICE void load_b(Srd srd, uint32_t offset, uint32_t stage_offset,
                           uint32_t lds_base)
{
    asm volatile("s_mov_b32 m0, %3\n\t"
                 "buffer_load_dwordx4 %0, %1, %2 offen lds\n"
                 :: "v"(offset), "s"(srd), "s"(stage_offset), "s"(lds_base)
                 : "memory");
}

CK_TILE_DEVICE Bf16x8 read_b(uint32_t address)
{
    Bf16x8 value;
    asm volatile("ds_read_m32x16_b16 %0, %1\n" : "=v"(value) : "v"(address) : "memory");
    return value;
}
CK_TILE_DEVICE uint16_t to_bf16(float value)
{
    uint32_t bits = __builtin_bit_cast(uint32_t, value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}


template <bool SlcB>
CK_TILE_DEVICE void load_b_opt(Srd srd, uint32_t offset, uint32_t stage_offset, uint32_t lds_base)
{
    if constexpr(SlcB)
    {
        asm volatile("s_mov_b32 m0, %3\n\t"
                     "buffer_load_dwordx4 %0, %1, %2 offen slc lds\n"
                     :: "v"(offset), "s"(srd), "s"(stage_offset), "s"(lds_base)
                     : "memory");
    }
    else
    {
        load_b(srd, offset, stage_offset, lds_base);
    }
}

CK_TILE_DEVICE U32x4 load_a16(Srd srd, uint64_t pair, uint32_t stage_offset)
{
    U32x4 value;
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 idxen offen\n"
                 : "=v"(value) : "v"(pair), "s"(srd), "s"(stage_offset) : "memory");
    return value;
}

template <bool SlcC>
CK_TILE_DEVICE void store_c64(uint16_t* destination, uint64_t packed)
{
    if constexpr(SlcC)
    {
        asm volatile("global_store_dwordx2 %0, %1, off slc\n"
                     :: "v"(destination), "v"(packed)
                     : "memory");
    }
    else
    {
        __builtin_memcpy(__builtin_assume_aligned(destination, 8), &packed, sizeof(packed));
    }
}

// Waves = LSU * WN split K within one CTA. WN selects one or two N partitions;
// each wave consumes K16 panels with A in registers and B in private LDS slots.
// After retiring operand reads, the same LDS allocation holds FP32 partials.
template <int Rows,
          int Depth      = 4,
          int WN         = 2,
          bool SlcB      = false,
          bool VectorA   = false,
          int LSU        = 4 / WN,
          bool SlcC      = false,
          int FixedIters = 0,
          bool FullTile  = false>
CK_TILE_DEVICE void run(const Params& p)
{
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    static_assert(WN == 1 || WN == 2);
    static_assert(LSU == 2 || LSU == 4 || LSU == 8);
    static_assert(LSU * WN == 4 || LSU * WN == 8);
    static_assert(!VectorA || (Rows == 2 || Rows == 4));
    static_assert(Depth == 2 || Depth == 4 || Depth == 8);
    constexpr int Waves         = LSU * WN;
    constexpr int BN            = WN * 64;
    constexpr int ALoads        = VectorA ? (Rows / 2) : Rows;
    constexpr int LoadsPerStage = ALoads + 2;
    const int tid               = static_cast<int>(threadIdx.x);
    const int lane              = tid & 63;
    const int wave              = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int wn                = wave % WN;
    const int lk                = wave / WN;
    const uint32_t wave_base    = static_cast<uint32_t>(wave) * (Depth * 2048u);
    auto ar                     = descriptor(p.a, static_cast<uint32_t>(static_cast<int64_t>(p.m) * p.lda * 2));
    const auto br               = descriptor(p.b, static_cast<uint32_t>(static_cast<int64_t>(p.k) * p.ldb * 2));
    const uint32_t pitch        = static_cast<uint32_t>(p.lda) * 2u;
    const uint32_t stride       = pitch < 128u ? 64u : ((1u << (31u - static_cast<uint32_t>(__builtin_clz(pitch)))) > 8192u ? 8192u : (1u << (31u - static_cast<uint32_t>(__builtin_clz(pitch)))));
    ar[1] |= static_cast<int32_t>((stride << 16) | (1u << 30));
    uint64_t pair[ALoads];
    if constexpr(VectorA)
    {
        static_for<0, ALoads, 1>{}([&](auto g) {
            const int row           = p.m0 + g * 32 + (lane & 15) + ((lane & 16) ? 16 : 0);
            const uint32_t index    = (FullTile || row < p.m) ? static_cast<uint32_t>(row) : 0xffffffffu;
            const uint32_t offset   = static_cast<uint32_t>(row) * (pitch - stride) +
                                      static_cast<uint32_t>(lane >> 5) * 16u;
            pair[g] = static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
        });
    }
    else
    {
        static_for<0, Rows, 1>{}([&](auto r) {
            const int row           = p.m0 + (lane & 15) + r * 16;
            const uint32_t index    = (FullTile || row < p.m) ? static_cast<uint32_t>(row) : 0xffffffffu;
            const uint32_t offset   = static_cast<uint32_t>(row) * (pitch - stride) +
                                      static_cast<uint32_t>(lane >> 4) * 8u;
            pair[r] = static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
        });
    }
    const int bk           = lane >> 2;
    const int octet        = (lane & 3) ^ ((bk & 1) * 2);
    const uint32_t b_offset = static_cast<uint32_t>(
        (static_cast<int64_t>(bk) * p.ldb + p.n0 + wn * 64 + octet * 8) * 2);
    const uint32_t b_read = static_cast<uint32_t>(bk * 64 + octet * 16);
    Bf16x4 a_reg[Depth][VectorA ? 1 : Rows];
    U32x4 a_wide[Depth][VectorA ? ALoads : 1];
    F32x4 accum[Rows][4]{};
    auto prefetch = [&](int iteration, auto slot) {
        constexpr int s       = decltype(slot)::value;
        const uint32_t stage  = static_cast<uint32_t>(iteration * LSU + lk);
        if constexpr(VectorA)
        {
            static_for<0, ALoads, 1>{}([&](auto g) {
                a_wide[s][g] = load_a16(ar, pair[g], stage * 32u);
            });
        }
        else
        {
            static_for<0, Rows, 1>{}([&](auto r) {
                a_reg[s][r] = load_a(ar, pair[r], stage * 32u);
            });
        }
        const uint32_t base   = wave_base + s * 2048u;
        const uint32_t offset = stage * 32u * static_cast<uint32_t>(p.ldb);
        load_b_opt<SlcB>(br, b_offset, offset, base);
        load_b_opt<SlcB>(br, b_offset + 64u, offset, base + 1024u);
    };
    auto consume_slot = [&](auto slot, auto pending) {
        constexpr int s = decltype(slot)::value;
        if constexpr(VectorA)
        {
            if constexpr(ALoads == 1)
                asm volatile("s_waitcnt vmcnt(%1)\n"
                             : "+v"(a_wide[s][0]) : "n"(decltype(pending)::value) : "memory");
            else
                asm volatile("s_waitcnt vmcnt(%2)\n"
                             : "+v"(a_wide[s][0]), "+v"(a_wide[s][1])
                             : "n"(decltype(pending)::value) : "memory");
        }
        else if constexpr(Rows == 1)
            asm volatile("s_waitcnt vmcnt(%1)\n"
                         : "+v"(a_reg[s][0]) : "n"(decltype(pending)::value) : "memory");
        else if constexpr(Rows == 2)
            asm volatile("s_waitcnt vmcnt(%2)\n"
                         : "+v"(a_reg[s][0]), "+v"(a_reg[s][1])
                         : "n"(decltype(pending)::value) : "memory");
        else
            asm volatile("s_waitcnt vmcnt(%4)\n"
                         : "+v"(a_reg[s][0]), "+v"(a_reg[s][1]), "+v"(a_reg[s][2]), "+v"(a_reg[s][3])
                         : "n"(decltype(pending)::value) : "memory");
        auto b0 = read_b(wave_base + s * 2048u + b_read);
        auto b1 = read_b(wave_base + s * 2048u + b_read + 1024u);
        __builtin_amdgcn_sched_barrier(0);
        Bf16x4 av[Rows];
        if constexpr(VectorA)
        {
            const bool high = (lane & 16) != 0;
            static_for<0, ALoads, 1>{}([&](auto g) {
                constexpr int gi  = decltype(g)::value;
                const U32x4 data  = a_wide[s][gi];
                const uint32_t x  = __shfl_xor(high ? data[0] : data[2], 16, 64);
                const uint32_t y  = __shfl_xor(high ? data[1] : data[3], 16, 64);
                const uint64_t lo = high ? (static_cast<uint64_t>(x) | (static_cast<uint64_t>(y) << 32))
                                         : (static_cast<uint64_t>(data[0]) | (static_cast<uint64_t>(data[1]) << 32));
                const uint64_t hi = high ? (static_cast<uint64_t>(data[2]) | (static_cast<uint64_t>(data[3]) << 32))
                                         : (static_cast<uint64_t>(x) | (static_cast<uint64_t>(y) << 32));
                av[gi * 2]     = __builtin_bit_cast(Bf16x4, lo);
                av[gi * 2 + 1] = __builtin_bit_cast(Bf16x4, hi);
            });
        }
        else
        {
            static_for<0, Rows, 1>{}([&](auto r) { av[r] = a_reg[s][r]; });
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(1)\n" : "+v"(b0) :: "memory");
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, Rows, 1>{}([&](auto r) {
            accum[r][0] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                av[r], __builtin_shufflevector(b0, b0, 0, 1, 2, 3), accum[r][0]);
            accum[r][1] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                av[r], __builtin_shufflevector(b0, b0, 4, 5, 6, 7), accum[r][1]);
        });
        asm volatile("s_waitcnt lgkmcnt(0)\n" : "+v"(b1) :: "memory");
        static_for<0, Rows, 1>{}([&](auto r) {
            accum[r][2] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                av[r], __builtin_shufflevector(b1, b1, 0, 1, 2, 3), accum[r][2]);
            accum[r][3] = __builtin_hcu_mmac_f32_16x16x16_bf16(
                av[r], __builtin_shufflevector(b1, b1, 4, 5, 6, 7), accum[r][3]);
        });
        __builtin_amdgcn_sched_barrier(0);
    };
    static_for<0, Depth, 1>{}([&](auto s) { prefetch(s, s); });
    if constexpr(FixedIters > 0)
    {
        static_assert(FixedIters >= Depth && (FixedIters % Depth == 0));
        static_for<0, FixedIters - Depth, Depth>{}([&](auto base_it) {
            constexpr int it = decltype(base_it)::value;
            static_for<0, Depth, 1>{}([&](auto s) {
                consume_slot(s, number<LoadsPerStage * (Depth - 1)>{});
                prefetch(it + Depth + s, s);
            });
        });
    }
    else
    {
        const int iterations = p.k / (16 * LSU);
        int it = 0;
        for(; it + Depth < iterations; it += Depth)
        {
            static_for<0, Depth, 1>{}([&](auto s) {
                consume_slot(s, number<LoadsPerStage * (Depth - 1)>{});
                prefetch(it + Depth + s, s);
            });
        }
    }
    static_for<0, Depth, 1>{}([&](auto s) {
        consume_slot(s, number<LoadsPerStage * (Depth - 1 - decltype(s)::value)>{});
    });
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    constexpr int LdsTotalBytes  = Waves * Depth * 2048;
    constexpr int MaxChunkRows   = LdsTotalBytes / (LSU * 16 * BN * 4);
    constexpr int ChunkRows      = (Rows <= MaxChunkRows) ? Rows : (MaxChunkRows >= 1 ? MaxChunkRows : 1);
    constexpr int EpilogueChunks = Rows / ChunkRows;
    constexpr int ChunkBytes     = ChunkRows * 16 * BN * 4;
    constexpr int ChunkElems     = ChunkRows * 16 * BN;
    constexpr int ElemsPerPass   = Waves * 256;
    constexpr int NumPasses      = (ChunkElems + ElemsPerPass - 1) / ElemsPerPass;
#pragma unroll
    for(int chunk = 0; chunk < EpilogueChunks; ++chunk)
    {
        const int r_base = chunk * ChunkRows;
        if(chunk > 0)
            asm volatile("s_barrier\n" ::: "memory");
#pragma unroll
        for(int rc = 0; rc < ChunkRows; ++rc)
        {
            const int r                    = r_base + rc;
            const uint32_t row_in_chunk    = static_cast<uint32_t>((lane & 15) + rc * 16);
#pragma unroll
            for(int c = 0; c < 4; ++c)
            {
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const uint32_t col     = static_cast<uint32_t>(wn * 64 + c * 16 + (lane >> 4) + j * 4);
                    const uint32_t address = (static_cast<uint32_t>(lk) * (ChunkRows * 16u * BN) +
                        row_in_chunk * BN + (col ^ ((row_in_chunk & 7u) * 4u))) * 4u;
                    const float value      = accum[r][c][j];
                    asm volatile("ds_write_b32 %0, %1\n" :: "v"(address), "v"(value) : "memory");
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
#pragma unroll
        for(int pass = 0; pass < NumPasses; ++pass)
        {
            const uint32_t index = static_cast<uint32_t>(tid * 4 + pass * ElemsPerPass);
            if(index < static_cast<uint32_t>(ChunkElems))
            {
                const int row_in_chunk = static_cast<int>(index / static_cast<uint32_t>(BN));
                const int col          = static_cast<int>(index % static_cast<uint32_t>(BN));
                const int global_row   = p.m0 + r_base * 16 + row_in_chunk;
                if(FullTile || global_row < p.m)
                {
                    F32x4 terms[LSU];
                    const uint32_t address = (static_cast<uint32_t>(row_in_chunk) * BN +
                        (static_cast<uint32_t>(col) ^ ((static_cast<uint32_t>(row_in_chunk) & 7u) * 4u))) * 4u;
                    asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                 : "=&v"(terms[0]) : "v"(address), "n"(0) : "memory");
                    asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                 : "=&v"(terms[1]) : "v"(address), "n"(ChunkBytes) : "memory");
                    if constexpr(LSU >= 4)
                    {
                        asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                     : "=&v"(terms[2]) : "v"(address), "n"(2 * ChunkBytes) : "memory");
                        asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                     : "=&v"(terms[3]) : "v"(address), "n"(3 * ChunkBytes) : "memory");
                    }
                    if constexpr(LSU == 8)
                    {
                        asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                     : "=&v"(terms[4]) : "v"(address), "n"(4 * ChunkBytes) : "memory");
                        asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                     : "=&v"(terms[5]) : "v"(address), "n"(5 * ChunkBytes) : "memory");
                        asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                     : "=&v"(terms[6]) : "v"(address), "n"(6 * ChunkBytes) : "memory");
                        asm volatile("ds_read_b128 %0, %1 offset:%2\n"
                                     : "=&v"(terms[7]) : "v"(address), "n"(7 * ChunkBytes) : "memory");
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    uint64_t packed = 0;
#pragma unroll
                    for(int j = 0; j < 4; ++j)
                    {
                        float value = 0.0f;
#pragma unroll
                        for(int l = 0; l < LSU; ++l)
                            value += terms[l][j];
                        packed |= static_cast<uint64_t>(to_bf16(value)) << (16 * j);
                    }
                    auto* destination = p.c + static_cast<int64_t>(global_row) * p.ldc + p.n0 + col;
                    store_c64<SlcC>(destination, packed);
                }
            }
        }
    }
}
} // namespace decode_nn_splitk
} // namespace ck_tile
#pragma clang diagnostic pop
