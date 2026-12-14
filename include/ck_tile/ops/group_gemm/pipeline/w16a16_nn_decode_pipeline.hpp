// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/core.hpp"

// Independent dense NN decode dataflow. A CTA owns every row (M<=64).
// N waves own disjoint 32-column strips, reusing each B panel across all M
// fragments. A is in registers; B uses wave-private LDS. The global ring and
// the optional two-bank LDS operand lookahead are separate scheduling levels.
// No CTA barrier, M split, K split, or partial-output reduction is needed.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
namespace ck_tile {
namespace decode_nn_mainline {
using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));
using Bf16x8 = uint16_t __attribute__((ext_vector_type(8)));
using F32x4  = float __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));
using Srd    = int32_t __attribute__((ext_vector_type(4)));

struct Params
{
    const uint16_t* a;
    const uint16_t* b;
    uint16_t* c;
    int m, n, k, lda, ldb, ldc, n0;
};

CK_TILE_DEVICE Srd descriptor(const void* pointer, uint32_t bytes)
{
    const auto address = reinterpret_cast<uint64_t>(pointer);
    return Srd{(int32_t)address, (int32_t)(address >> 32), (int32_t)bytes, 0x00020000};
}

CK_TILE_DEVICE Bf16x4 load_a(Srd srd, uint64_t pair, uint32_t offset)
{
    Bf16x4 value;
    asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 idxen offen\n"
                 : "=v"(value) : "v"(pair), "s"(srd), "s"(offset) : "memory");
    return value;
}

CK_TILE_DEVICE void load_b(Srd srd, uint32_t offset, uint32_t stage, uint32_t base)
{
    asm volatile("s_mov_b32 m0, %3\n\t"
                 "buffer_load_dwordx4 %0, %1, %2 offen lds\n"
                 :: "v"(offset), "s"(srd), "s"(stage), "s"(base) : "memory");
}

// Tie the asynchronously loaded A fragments to the wait. Their consumers
// cannot be scheduled before this definition of the operand registers.
template<int Pending, int Rows>
CK_TILE_DEVICE void wait_global(Bf16x4 (&a)[Rows])
{
    static_assert(Pending >= 0 && Pending <= 63);
    if constexpr(Rows == 1)
        asm volatile("s_waitcnt vmcnt(%1)\n" : "+v"(a[0]) : "n"(Pending) : "memory");
    else if constexpr(Rows == 2)
        asm volatile("s_waitcnt vmcnt(%2)\n" : "+v"(a[0]), "+v"(a[1])
                     : "n"(Pending) : "memory");
    else
        asm volatile("s_waitcnt vmcnt(%4)\n"
                     : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3])
                     : "n"(Pending) : "memory");
}

CK_TILE_DEVICE Bf16x8 read_b(uint32_t address)
{
    Bf16x8 value;
    asm volatile("ds_read_m32x16_b16 %0, %1\n"
                 : "=v"(value) : "v"(address) : "memory");
    return value;
}

template<int Pending>
CK_TILE_DEVICE void wait_operand(Bf16x8& value)
{
    asm volatile("s_waitcnt lgkmcnt(%1)\n" : "+v"(value) : "n"(Pending) : "memory");
}

// Volatile MMAC and tied outputs keep the intended issue/read/wait/compute
// order visible to LLVM, including the ordering between adjacent iterations.
CK_TILE_DEVICE void mmac(F32x4& c, const Bf16x4& a, const Bf16x4& b)
{
    asm volatile("v_mmac_f32_16x16x16_bf16 %0, %1, %2, %0\n"
                 : "+v"(c) : "v"(a), "v"(b) : "memory");
}

template<int Rows>
CK_TILE_DEVICE void compute(const Bf16x4 (&a)[Rows], const Bf16x8& b,
                            F32x4 (&c)[Rows][2])
{
    const Bf16x4 b0 = __builtin_shufflevector(b, b, 0, 1, 2, 3);
    const Bf16x4 b1 = __builtin_shufflevector(b, b, 4, 5, 6, 7);
    static_for<0, Rows, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        mmac(c[m][0], a[m], b0);
        mmac(c[m][1], a[m], b1);
    });
}

template<int Rows, int Slot>
CK_TILE_DEVICE void prefetch(Srd a_srd, const uint64_t (&pairs)[Rows], Srd b_srd,
                             uint32_t b_offset, uint32_t wave_base, int ldb,
                             int k, Bf16x4 (&a)[Rows])
{
    static_for<0, Rows, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        a[m] = load_a(a_srd, pairs[m], (uint32_t)k * 2u);
    });
    load_b(b_srd, b_offset, (uint32_t)k * (uint32_t)ldb * 2u,
           wave_base + Slot * 1024u);
}

CK_TILE_DEVICE uint16_t to_bf16(float value)
{
    uint32_t bits = __builtin_bit_cast(uint32_t, value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

template<int Rows, int Depth, bool OperandLookahead>
CK_TILE_DEVICE void run(const Params& p)
{
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    static_assert(Depth == 2 || Depth == 4 || Depth == 8);
    static_assert(!OperandLookahead || Depth >= 4);
    constexpr int Requests = Rows + 1;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    const uint32_t wave_base = (uint32_t)wave * Depth * 1024u;
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * p.lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)p.k * p.ldb * 2));
    const uint32_t pitch = (uint32_t)p.lda * 2u;
    uint32_t stride = 64u;
    while(stride * 2u <= pitch && stride * 2u <= 0x3fffu) stride *= 2u;
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    uint64_t pairs[Rows];
    static_for<0, Rows, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        const uint32_t row = m * 16u + (lane & 15u);
        const uint32_t index = row < (uint32_t)p.m ? row : 0xffffffffu;
        const uint32_t offset = row * (pitch - stride) + (lane >> 4) * 8u;
        pairs[m] = (uint64_t)index | ((uint64_t)offset << 32);
    });
    const uint32_t bk = lane >> 2;
    const uint32_t octet = (lane & 3u) ^ ((bk & 1u) * 2u);
    const uint32_t b_offset = (bk * (uint32_t)p.ldb + (uint32_t)p.n0 +
                               (uint32_t)wave * 32u + octet * 8u) * 2u;
    const uint32_t read_offset = bk * 64u + octet * 16u;
    Bf16x4 a[Depth][Rows];
    F32x4 c[Rows][2];
    static_for<0, Rows * 2, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        c[i / 2][i % 2] = F32x4{0, 0, 0, 0};
    });
    static_for<0, Depth, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        prefetch<Rows, j>(a_srd, pairs, b_srd, b_offset, wave_base, p.ldb, j * 16, a[j]);
    });

    // Host contract requires K%(Depth*16)==0 and K>=Depth*16. Every initial
    // and steady prefetch is necessary; the final window is drained without
    // issuing global requests. All ring indices are compile-time constants.
    if constexpr(OperandLookahead)
    {
        Bf16x8 operands[2];
        wait_global<Requests * (Depth - 1)>(a[0]);
        operands[0] = read_b(wave_base + read_offset);
        for(int k = 0; k + Depth * 16 < p.k; k += Depth * 16)
        {
            static_for<0, Depth, 1>{}([&](auto si) {
                constexpr int j = decltype(si)::value;
                constexpr int next = (j + 1) % Depth;
                wait_global<Requests * (Depth - 2)>(a[j]);
                operands[(j + 1) % 2] = read_b(wave_base + next * 1024u + read_offset);
                wait_operand<1>(operands[j % 2]);
                compute(a[j], operands[j % 2], c);
                prefetch<Rows, j>(a_srd, pairs, b_srd, b_offset, wave_base, p.ldb,
                                   k + (Depth + j) * 16, a[j]);
            });
        }
        static_for<0, Depth, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            if constexpr(j + 1 < Depth)
            {
                wait_global<Requests * (Depth - 2 - j)>(a[j]);
                operands[(j + 1) % 2] = read_b(wave_base + (j + 1) * 1024u + read_offset);
                wait_operand<1>(operands[j % 2]);
            }
            else
            {
                wait_global<0>(a[j]);
                wait_operand<0>(operands[j % 2]);
            }
            compute(a[j], operands[j % 2], c);
        });
    }
    else
    {
        for(int k = 0; k + Depth * 16 < p.k; k += Depth * 16)
        {
            static_for<0, Depth, 1>{}([&](auto si) {
                constexpr int j = decltype(si)::value;
                wait_global<Requests * (Depth - 1)>(a[j]);
                auto b = read_b(wave_base + j * 1024u + read_offset);
                wait_operand<0>(b);
                compute(a[j], b, c);
                prefetch<Rows, j>(a_srd, pairs, b_srd, b_offset, wave_base, p.ldb,
                                   k + (Depth + j) * 16, a[j]);
            });
        }
        static_for<0, Depth, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            wait_global<Requests * (Depth - 1 - j)>(a[j]);
            auto b = read_b(wave_base + j * 1024u + read_offset);
            wait_operand<0>(b);
            compute(a[j], b, c);
        });
    }

    // The retired B ring supplies 1KiB per wave for a BF16 output transpose.
    // Each M fragment is written and read before that same private area is
    // reused. There is no communication or reduction between waves.
    const uint32_t row_lane = lane & 15u;
    const uint32_t q = lane >> 4;
    static_for<0, Rows, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        static_for<0, 8, 1>{}([&](auto ei) {
            constexpr int e = decltype(ei)::value;
            const uint32_t byte = (q + (uint32_t)((e / 4) * 16 + (e % 4) * 4)) * 2u;
            const uint32_t address = wave_base + row_lane * 64u +
                (((byte >> 4) ^ (row_lane & 3u)) << 4) + (byte & 15u);
            const uint32_t value = to_bf16(c[m][e / 4][e % 4]);
            asm volatile("ds_write_b16 %0, %1\n" :: "v"(address), "v"(value) : "memory");
        });
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        const uint32_t row = lane >> 2;
        const uint32_t unit = lane & 3u;
        const uint32_t address = wave_base + row * 64u + ((unit ^ (row & 3u)) << 4);
        U32x4 packed;
        asm volatile("ds_read_b128 %0, %1\n" : "=v"(packed) : "v"(address) : "memory");
        asm volatile("s_waitcnt lgkmcnt(0)\n" : "+v"(packed) :: "memory");
        if(m * 16u + row < (uint32_t)p.m)
            *reinterpret_cast<U32x4*>(p.c + (int64_t)(m * 16u + row) * p.ldc +
                                      p.n0 + wave * 32 + unit * 8u) = packed;
    });
}
} // namespace decode_nn_mainline
} // namespace ck_tile
#pragma clang diagnostic pop


// Independent complete-M decode pipeline. A is loaded cooperatively once per
// CTA; N waves each load their own B panel and reuse it for every M fragment.
// Global-to-LDS rings and two banks of MMAC operands overlap separately.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
namespace ck_tile {
namespace decode_nn_shared {
using namespace decode_nn_mainline;

template<int Rows, int BlockK, int Depth>
struct Geometry
{
    static constexpr int Halves = BlockK / 16;
    static constexpr int ALoadRows = 512 / BlockK;
    static constexpr int ALoadWaves = (Rows * 16 + ALoadRows - 1) / ALoadRows;
    static constexpr int ABytes = ALoadWaves * 1024;
    static constexpr int BWaveBytes = BlockK * 64;
    static constexpr int StageBytes = ABytes + 4 * BWaveBytes;
    static constexpr int LdsBytes = Depth * StageBytes;
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    static_assert(BlockK == 16 || BlockK == 32);
    static_assert(Depth == 3 || Depth == 4 || Depth == 5 || Depth == 6 || Depth == 8);
    static_assert(LdsBytes <= 65536);
};

template<int Rows, int BlockK>
struct Operands
{
    Bf16x4 a[BlockK / 16][Rows];
    Bf16x8 b[BlockK / 16];
};

CK_TILE_DEVICE void load_a_lds(Srd srd, uint64_t pair, uint32_t offset, uint32_t base)
{
    asm volatile("s_mov_b32 m0, %3\n\t"
                 "buffer_load_dwordx4 %0, %1, %2 idxen offen slc lds\n"
                 :: "v"(pair), "s"(srd), "s"(offset), "s"(base) : "memory");
}

CK_TILE_DEVICE Bf16x4 read_a(uint32_t address)
{
    Bf16x4 value;
    asm volatile("ds_read_b64 %0, %1\n" : "=v"(value) : "v"(address) : "memory");
    return value;
}

template<int Rows, int BlockK, int Depth, int PendingStages>
CK_TILE_DEVICE void ready(int wave)
{
    using G = Geometry<Rows, BlockK, Depth>;
    constexpr int BRequests = BlockK / 16;
    if(wave < G::ALoadWaves)
        asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"((BRequests + 1) * PendingStages) : "memory");
    else
        asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(BRequests * PendingStages) : "memory");
}

template<int Rows, int BlockK>
CK_TILE_DEVICE void readers_retired(Operands<Rows, BlockK>& current)
{
    // Retire current register loads before all waves release this LDS slot.
    // The barrier also publishes the next global-to-LDS panel across waves.
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n"
                 : "+v"(current.a[0][0]), "+v"(current.b[0]) :: "memory");
}

template<int Rows, int BlockK, int Depth, int Slot>
CK_TILE_DEVICE void prefetch(Srd a_srd, uint64_t a_pair, Srd b_srd,
                            uint32_t b_offset, int wave, int ldb, int k)
{
    using G = Geometry<Rows, BlockK, Depth>;
    if(wave < G::ALoadWaves)
        load_a_lds(a_srd, a_pair, (uint32_t)k * 2u,
                   Slot * G::StageBytes + (uint32_t)wave * 1024u);
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        load_b(b_srd, b_offset, (uint32_t)(k + h * 16) * (uint32_t)ldb * 2u,
               Slot * G::StageBytes + G::ABytes + (uint32_t)wave * G::BWaveBytes + h * 1024u);
    });
}

template<int Rows, int BlockK, int Depth, int Slot>
CK_TILE_DEVICE void read(Operands<Rows, BlockK>& operand,
                        uint32_t lane, int wave, uint32_t b_read)
{
    using G = Geometry<Rows, BlockK, Depth>;
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, Rows, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            operand.a[h][m] = read_a(Slot * G::StageBytes +
                (m * 16u + (lane & 15u)) * BlockK * 2u + h * 32u + (lane >> 4) * 8u);
        });
        operand.b[h] = read_b(Slot * G::StageBytes + G::ABytes +
                               (uint32_t)wave * G::BWaveBytes + h * 1024u + b_read);
    });
}

template<int Rows, int BlockK>
CK_TILE_DEVICE void calculate(const Operands<Rows, BlockK>& operand, F32x4 (&c)[Rows][2])
{
    static_for<0, BlockK / 16, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        compute(operand.a[h], operand.b[h], c);
    });
}

template<int Rows>
CK_TILE_DEVICE void store(const Params& p, F32x4 (&c)[Rows][2], uint32_t lane, int wave)
{
    const uint32_t base = (uint32_t)wave * 1024u;
    const uint32_t row_lane = lane & 15u;
    const uint32_t q = lane >> 4;
    static_for<0, Rows, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        static_for<0, 8, 1>{}([&](auto ei) {
            constexpr int e = decltype(ei)::value;
            const uint32_t byte = (q + (uint32_t)((e / 4) * 16 + (e % 4) * 4)) * 2u;
            const uint32_t address = base + row_lane * 64u +
                (((byte >> 4) ^ (row_lane & 3u)) << 4) + (byte & 15u);
            const uint32_t value = to_bf16(c[m][e / 4][e % 4]);
            asm volatile("ds_write_b16 %0, %1\n" :: "v"(address), "v"(value) : "memory");
        });
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        const uint32_t row = lane >> 2;
        const uint32_t unit = lane & 3u;
        const uint32_t address = base + row * 64u + ((unit ^ (row & 3u)) << 4);
        U32x4 packed;
        asm volatile("ds_read_b128 %0, %1\n" : "=v"(packed) : "v"(address) : "memory");
        asm volatile("s_waitcnt lgkmcnt(0)\n" : "+v"(packed) :: "memory");
        if(m * 16u + row < (uint32_t)p.m)
            *reinterpret_cast<U32x4*>(p.c + (int64_t)(m * 16u + row) * p.ldc +
                                      p.n0 + wave * 32 + unit * 8u) = packed;
    });
}

template<int Rows, int BlockK, int Depth>
CK_TILE_DEVICE void run(const Params& p)
{
    using G = Geometry<Rows, BlockK, Depth>;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * p.lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)p.k * p.ldb * 2));
    const uint32_t pitch = (uint32_t)p.lda * 2u;
    uint32_t stride = 64u;
    while(stride * 2u <= pitch && stride * 2u <= 0x3fffu) stride *= 2u;
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    constexpr int Chunks = BlockK / 8;
    const uint32_t a_row = (uint32_t)wave * G::ALoadRows + lane / Chunks;
    const uint32_t a_index = a_row < (uint32_t)p.m ? a_row : 0xffffffffu;
    const uint32_t a_offset = a_row * (pitch - stride) + (lane % Chunks) * 16u;
    const uint64_t a_pair = (uint64_t)a_index | ((uint64_t)a_offset << 32);
    const uint32_t bk = lane >> 2;
    const uint32_t octet = (lane & 3u) ^ ((bk & 1u) * 2u);
    const uint32_t b_offset = (bk * (uint32_t)p.ldb + (uint32_t)p.n0 +
                               (uint32_t)wave * 32u + octet * 8u) * 2u;
    const uint32_t b_read = bk * 64u + octet * 16u;
    F32x4 c[Rows][2];
    static_for<0, Rows * 2, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        c[i / 2][i % 2] = F32x4{0, 0, 0, 0};
    });
    static_for<0, Depth, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        prefetch<Rows, BlockK, Depth, j>(a_srd, a_pair, b_srd, b_offset, wave, p.ldb, j * BlockK);
    });
    ready<Rows, BlockK, Depth, Depth - 1>(wave);
    asm volatile("s_barrier\n" ::: "memory");
    Operands<Rows, BlockK> operands[2];
    read<Rows, BlockK, Depth, 0>(operands[0], lane, wave, b_read);
    for(int k = 0; k + Depth * BlockK < p.k; k += Depth * BlockK)
    {
        static_for<0, Depth, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            constexpr int next = (j + 1) % Depth;
            ready<Rows, BlockK, Depth, Depth - 2>(wave);
            readers_retired(operands[j % 2]);
            read<Rows, BlockK, Depth, next>(operands[(j + 1) % 2], lane, wave, b_read);
            prefetch<Rows, BlockK, Depth, j>(a_srd, a_pair, b_srd, b_offset, wave,
                                             p.ldb, k + (Depth + j) * BlockK);
            calculate(operands[j % 2], c);
        });
    }
    static_for<0, Depth, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        if constexpr(j + 1 < Depth)
        {
            ready<Rows, BlockK, Depth, Depth - 2 - j>(wave);
            readers_retired(operands[j % 2]);
            read<Rows, BlockK, Depth, j + 1>(operands[(j + 1) % 2], lane, wave, b_read);
        }
        else
        {
            ready<Rows, BlockK, Depth, 0>(wave);
            readers_retired(operands[j % 2]);
        }
        calculate(operands[j % 2], c);
    });
    // All global requests and LDS reads have retired before output reuses LDS.
    store(p, c, lane, wave);
}
} // namespace decode_nn_shared
} // namespace ck_tile
#pragma clang diagnostic pop

// Complete-M CTA ownership, cooperative contiguous B rows and three banks of
// operands. The global LDS ring and the two-stage operand lookahead are separate.
// Waves = 4 (default) or 8 (wide, for M32/M64 higher occupancy without shortening ring).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
namespace ck_tile {
namespace decode_nn_cooperative {
using namespace decode_nn_mainline;

template<int Rows, int BlockK, int Depth, int Waves = 4>
struct Geometry : decode_nn_shared::Geometry<Rows, BlockK, Depth>
{
    static_assert(Waves == 4 || Waves == 8);
    static constexpr int MGroups = (Waves == 8) ? Rows : (Rows == 4 ? 2 : 1);
    static constexpr int NGroups = Waves / MGroups;
    static constexpr int MFragments = Rows / MGroups;
    static constexpr int WaveM = MFragments * 16;
    static constexpr int WaveN = 128 / NGroups;
    static constexpr int NFragments = WaveN / 16;
    static constexpr int BReads = NFragments / 2;
};

template<int Rows, int BlockK, int Depth, int Waves = 4>
struct Operands
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    Bf16x4 a[G::Halves][G::MFragments];
    Bf16x8 b[G::Halves][G::BReads];
};

template<int Rows, int BlockK, int Depth, int Waves = 4>
struct HalfOperands
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    Bf16x4 a[G::MFragments];
    Bf16x8 b[G::BReads];
};

template<bool SlcA>
CK_TILE_DEVICE void load_a_opt(Srd srd, uint64_t pair, uint32_t offset, uint32_t base)
{
    if constexpr(SlcA)
        decode_nn_shared::load_a_lds(srd, pair, offset, base);
    else
        asm volatile("s_mov_b32 m0, %3\n\t"
                     "buffer_load_dwordx4 %0, %1, %2 idxen offen lds\n"
                     :: "v"(pair), "s"(srd), "s"(offset), "s"(base) : "memory");
}

template<bool SlcB>
CK_TILE_DEVICE void load_b_opt(Srd srd, uint32_t offset, uint32_t stage, uint32_t base)
{
    if constexpr(SlcB)
        asm volatile("s_mov_b32 m0, %3\n\t"
                     "buffer_load_dwordx4 %0, %1, %2 offen slc lds\n"
                     :: "v"(offset), "s"(srd), "s"(stage), "s"(base) : "memory");
    else
        load_b(srd, offset, stage, base);
}

template<int Rows, int BlockK, int Depth, int PendingStages, int Waves = 4>
CK_TILE_DEVICE void ready(int wave)
{
    if constexpr(Waves == 4)
    {
        decode_nn_shared::ready<Rows, BlockK, Depth, PendingStages>(wave);
    }
    else
    {
        if(wave < Geometry<Rows, BlockK, Depth, Waves>::ALoadWaves)
            asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(2 * PendingStages) : "memory");
        else
            asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(PendingStages) : "memory");
    }
}

template<int Rows, int BlockK, int Depth, int Slot, bool SlcA = true, bool SlcB = false, int Waves = 4>
CK_TILE_DEVICE void prefetch(Srd a_srd, uint64_t a_pair, Srd b_srd,
                            uint32_t b_offset, int wave, int ldb, int k)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    if(wave < G::ALoadWaves)
        load_a_opt<SlcA>(a_srd, a_pair, (uint32_t)k * 2u,
            Slot * G::StageBytes + (uint32_t)wave * 1024u);
    if constexpr(Waves == 8)
    {
        static_assert(G::Halves == 2);
        load_b_opt<SlcB>(b_srd, b_offset, (uint32_t)k * (uint32_t)ldb * 2u,
            Slot * G::StageBytes + G::ABytes + (uint32_t)wave * 1024u);
    }
    else
    {
        static_for<0, G::Halves, 1>{}([&](auto hi) {
            constexpr int h = decltype(hi)::value;
            load_b_opt<SlcB>(b_srd, b_offset, (uint32_t)(k + h * 16) * (uint32_t)ldb * 2u,
                Slot * G::StageBytes + G::ABytes + h * 4096u + (uint32_t)wave * 1024u);
        });
    }
}

template<int Rows, int BlockK, int Depth, int Slot, int Waves = 4>
CK_TILE_DEVICE void read(Operands<Rows, BlockK, Depth, Waves>& operand,
                         uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    constexpr int Chunks = BlockK / 8;
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, G::MFragments, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            const uint32_t row = wave_m * G::WaveM + m * 16u + (lane & 15u);
            const uint32_t byte = (h * 32u + (lane >> 4) * 8u) ^
                                  (((row >> 2) & (Chunks - 1u)) * 16u);
            operand.a[h][m] = decode_nn_shared::read_a(
                Slot * G::StageBytes + row * BlockK * 2u + byte);
        });
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            const uint32_t row = lane >> 2;
            const uint32_t octet = wave_n * (G::WaveN / 8u) + r * 4u + (lane & 3u);
            operand.b[h][r] = read_b(Slot * G::StageBytes + G::ABytes + h * 4096u +
                row * 256u + ((octet ^ ((row & 1u) * 4u)) * 16u));
        });
    });
}

template<int Rows, int BlockK, int Depth, int Slot, int Half, int Waves = 4>
CK_TILE_DEVICE void read_half(HalfOperands<Rows, BlockK, Depth, Waves>& operand,
                              uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    constexpr int Chunks = BlockK / 8;
    static_for<0, G::MFragments, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        const uint32_t row = wave_m * G::WaveM + m * 16u + (lane & 15u);
        const uint32_t byte = (Half * 32u + (lane >> 4) * 8u) ^
                              (((row >> 2) & (Chunks - 1u)) * 16u);
        operand.a[m] = decode_nn_shared::read_a(
            Slot * G::StageBytes + row * BlockK * 2u + byte);
    });
    static_for<0, G::BReads, 1>{}([&](auto ri) {
        constexpr int r = decltype(ri)::value;
        const uint32_t row = lane >> 2;
        const uint32_t octet = wave_n * (G::WaveN / 8u) + r * 4u + (lane & 3u);
        operand.b[r] = read_b(Slot * G::StageBytes + G::ABytes + Half * 4096u +
            row * 256u + ((octet ^ ((row & 1u) * 4u)) * 16u));
    });
}

template<int Rows, int BlockK, int Depth, int Waves = 4>
CK_TILE_DEVICE void calculate_half(const HalfOperands<Rows, BlockK, Depth, Waves>& operand,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, Waves>::MFragments]
               [Geometry<Rows, BlockK, Depth, Waves>::NFragments])
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    static_for<0, G::MFragments, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            const auto b = operand.b[r];
            const Bf16x4 b0{b[0], b[1], b[2], b[3]};
            const Bf16x4 b1{b[4], b[5], b[6], b[7]};
            mmac(c[m][2 * r], operand.a[m], b0);
            mmac(c[m][2 * r + 1], operand.a[m], b1);
        });
    });
}

template<int Rows, int BlockK, int Depth, int Waves = 4>
CK_TILE_DEVICE void calculate(const Operands<Rows, BlockK, Depth, Waves>& operand,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, Waves>::MFragments]
               [Geometry<Rows, BlockK, Depth, Waves>::NFragments])
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, G::MFragments, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            static_for<0, G::BReads, 1>{}([&](auto ri) {
                constexpr int r = decltype(ri)::value;
                const auto b = operand.b[h][r];
                const Bf16x4 b0{b[0], b[1], b[2], b[3]};
                const Bf16x4 b1{b[4], b[5], b[6], b[7]};
                mmac(c[m][2 * r], operand.a[h][m], b0);
                mmac(c[m][2 * r + 1], operand.a[h][m], b1);
            });
        });
    });
}

template<int Rows, int BlockK, int Depth, int Waves = 4>
CK_TILE_DEVICE void store(const Params& p,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, Waves>::MFragments]
               [Geometry<Rows, BlockK, Depth, Waves>::NFragments], uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    const uint32_t base = (uint32_t)wave * 1024u;
    const uint32_t row_lane = lane & 15u;
    const uint32_t q = lane >> 4;
    static_for<0, G::MFragments, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            static_for<0, 8, 1>{}([&](auto ei) {
                constexpr int e = decltype(ei)::value;
                const uint32_t byte = (q + (uint32_t)((e / 4) * 16 + (e % 4) * 4)) * 2u;
                const uint32_t address = base + row_lane * 64u +
                    (((byte >> 4) ^ (row_lane & 3u)) << 4) + (byte & 15u);
                const uint32_t value = to_bf16(c[m][2 * r + e / 4][e % 4]);
                asm volatile("ds_write_b16 %0, %1\n" :: "v"(address), "v"(value) : "memory");
            });
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            const uint32_t row = lane >> 2;
            const uint32_t unit = lane & 3u;
            const uint32_t address = base + row * 64u + ((unit ^ (row & 3u)) << 4);
            U32x4 packed;
            asm volatile("ds_read_b128 %0, %1\n" : "=v"(packed) : "v"(address) : "memory");
            asm volatile("s_waitcnt lgkmcnt(0)\n" : "+v"(packed) :: "memory");
            const uint32_t output_m = wave_m * G::WaveM + m * 16u + row;
            if(output_m < (uint32_t)p.m)
                *reinterpret_cast<U32x4*>(p.c + (int64_t)output_m * p.ldc + p.n0 +
                    wave_n * G::WaveN + r * 32u + unit * 8u) = packed;
        });
    });
}

template<int Rows, int BlockK, int Depth, int Waves = 4>
CK_TILE_DEVICE void store_batched(const Params& p,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, Waves>::MFragments]
               [Geometry<Rows, BlockK, Depth, Waves>::NFragments], uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    const uint32_t base = (uint32_t)wave * (1024u * G::BReads);
    const uint32_t row_lane = lane & 15u;
    const uint32_t q = lane >> 4;
    static_for<0, G::MFragments, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            static_for<0, 8, 1>{}([&](auto ei) {
                constexpr int e = decltype(ei)::value;
                const uint32_t byte = (q + (uint32_t)((e / 4) * 16 + (e % 4) * 4)) * 2u;
                const uint32_t address = base + r * 1024u + row_lane * 64u +
                    (((byte >> 4) ^ (row_lane & 3u)) << 4) + (byte & 15u);
                const uint32_t value = to_bf16(c[m][2 * r + e / 4][e % 4]);
                asm volatile("ds_write_b16 %0, %1\n" :: "v"(address), "v"(value) : "memory");
            });
        });
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        U32x4 packed_values[G::BReads];
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            const uint32_t row = lane >> 2;
            const uint32_t unit = lane & 3u;
            const uint32_t address = base + r * 1024u + row * 64u + ((unit ^ (row & 3u)) << 4);
            U32x4& packed = packed_values[r];
            asm volatile("ds_read_b128 %0, %1\n" : "=v"(packed) : "v"(address) : "memory");
        });
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            const uint32_t row = lane >> 2;
            const uint32_t unit = lane & 3u;
            const U32x4 packed = packed_values[r];
            const uint32_t output_m = wave_m * G::WaveM + m * 16u + row;
            if(output_m < (uint32_t)p.m)
                *reinterpret_cast<U32x4*>(p.c + (int64_t)output_m * p.ldc + p.n0 +
                    wave_n * G::WaveN + r * 32u + unit * 8u) = packed;
        });
    });
}

template<int Rows, int BlockK, int Depth, int Waves = 4>
CK_TILE_DEVICE void store_direct(const Params& p,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, Waves>::MFragments]
               [Geometry<Rows, BlockK, Depth, Waves>::NFragments], uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    const uint32_t row_lane = lane & 15u;
    const uint32_t q = lane >> 4;
    static_for<0, G::MFragments, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        const uint32_t output_m = wave_m * G::WaveM + m * 16u + row_lane;
        if(output_m < (uint32_t)p.m)
        {
            uint16_t* dst_row = p.c + (int64_t)output_m * p.ldc + p.n0 + wave_n * G::WaveN;
            static_for<0, G::BReads, 1>{}([&](auto ri) {
                constexpr int r = decltype(ri)::value;
                static_for<0, 8, 1>{}([&](auto ei) {
                    constexpr int e = decltype(ei)::value;
                    const uint32_t col = r * 32u + q + (uint32_t)((e / 4) * 16 + (e % 4) * 4);
                    dst_row[col] = to_bf16(c[m][2 * r + e / 4][e % 4]);
                });
            });
        }
    });
}

template<int Rows, int BlockK, int Depth, int Pending, int Waves = 4>
CK_TILE_DEVICE void tail_ready(int wave, int pending)
{
    if(pending == Pending)
        ready<Rows, BlockK, Depth, Pending, Waves>(wave);
    else if constexpr(Pending > 0)
        tail_ready<Rows, BlockK, Depth, Pending - 1, Waves>(wave, pending);
}

CK_TILE_HOST_DEVICE constexpr uint32_t fixed_a_srd_stride(uint32_t pitch_bytes)
{
    uint32_t s = 64u;
    while(s * 2u <= pitch_bytes && s * 2u <= 0x3fffu) s *= 2u;
    return s;
}

CK_TILE_DEVICE uint32_t fast_a_srd_stride(uint32_t pitch_bytes)
{
    if(pitch_bytes < 128u)
        return 64u;
    const uint32_t p2 = 1u << (31u - (uint32_t)__builtin_clz(pitch_bytes));
    return p2 > 8192u ? 8192u : p2;
}

template<int Rows, int BlockK, int Depth, bool SlcA = true, bool SlcB = false, int Waves = 4, bool DirectStore = false, int FixedStages = 0, int FixedLda = 0, int FixedLdb = 0>
CK_TILE_DEVICE void run(const Params& p)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    const int lda = p.lda;
    const int ldb = p.ldb;
    const int k_extent = FixedStages > 0 ? (FixedStages * BlockK) : p.k;
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)k_extent * ldb * 2));
    const uint32_t pitch = (uint32_t)lda * 2u;
    uint32_t stride = 64u;
    if constexpr(FixedLda > 0)
    {
        if(__builtin_expect(pitch == (uint32_t)FixedLda * 2u, 1))
        {
            constexpr uint32_t kFixedStride = fixed_a_srd_stride((uint32_t)FixedLda * 2u);
            stride = kFixedStride;
        }
        else
        {
            stride = fast_a_srd_stride(pitch);
        }
    }
    else
    {
        stride = fast_a_srd_stride(pitch);
    }
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    constexpr int Chunks = BlockK / 8;
    const uint32_t a_row = (uint32_t)wave * G::ALoadRows + lane / Chunks;
    const uint32_t a_index = a_row < (uint32_t)p.m ? a_row : 0xffffffffu;
    const uint32_t chunk = (lane % Chunks) ^ ((a_row >> 2) & (Chunks - 1u));
    const uint32_t a_offset = a_row * (pitch - stride) + chunk * 16u;
    const uint64_t a_pair = (uint64_t)a_index | ((uint64_t)a_offset << 32);
    const uint32_t b_row = (uint32_t)threadIdx.x >> 4;
    const uint32_t b_octet = (lane & 15u) ^ ((b_row & 1u) * 4u);
    const uint32_t b_offset = (b_row * (uint32_t)ldb + (uint32_t)p.n0 + b_octet * 8u) * 2u;
    F32x4 c[G::MFragments][G::NFragments];
    static_for<0, G::MFragments * G::NFragments, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        c[i / G::NFragments][i % G::NFragments] = F32x4{0, 0, 0, 0};
    });
    static_for<0, Depth, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        prefetch<Rows, BlockK, Depth, j, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd, b_offset, wave, ldb, j * BlockK);
    });
    ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave);
    asm volatile("s_barrier\n" ::: "memory");
    if constexpr(FixedStages > 0 && (Rows == 4 || (Rows == 2 && FixedStages == 24)) && BlockK == 32 && (Depth == 4 || Depth == 5 || Depth == 6) && Waves == 4)
    {
        HalfOperands<Rows, BlockK, Depth, Waves> half_op[3];
        read_half<Rows, BlockK, Depth, 0, 0, Waves>(half_op[0], lane, wave);
        if constexpr(Rows == 2)
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        read_half<Rows, BlockK, Depth, 0, 1, Waves>(half_op[1], lane, wave);
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
        prefetch<Rows, BlockK, Depth, 0, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd, b_offset, wave, ldb, Depth * BlockK);
        constexpr int Cycle = 3 * Depth;
        constexpr int kTailBase = ((FixedStages - Depth - 1) > 0)
            ? (((FixedStages - Depth - 1) / Cycle) * Cycle)
            : 0;
        for(int base = 0; base < kTailBase; base += Cycle)
        {
            static_for<0, Cycle, 1>{}([&](auto si) {
                constexpr int j = decltype(si)::value;
                constexpr int op0 = (2 * j) % 3;
                constexpr int op1 = (2 * j + 1) % 3;
                constexpr int op2 = (2 * j + 2) % 3;
                read_half<Rows, BlockK, Depth, (j + 1) % Depth, 0, Waves>(half_op[op2], lane, wave);
                calculate_half<Rows, BlockK, Depth, Waves>(half_op[op0], c);
                read_half<Rows, BlockK, Depth, (j + 1) % Depth, 1, Waves>(half_op[op0], lane, wave);
                calculate_half<Rows, BlockK, Depth, Waves>(half_op[op1], c);
                ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd,
                    b_offset, wave, ldb, (base + j + Depth + 1) * BlockK);
            });
        }
        static_for<0, FixedStages - kTailBase - 1, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            constexpr int t = kTailBase + j;
            constexpr int op0 = (2 * j) % 3;
            constexpr int op1 = (2 * j + 1) % 3;
            constexpr int op2 = (2 * j + 2) % 3;
            read_half<Rows, BlockK, Depth, (j + 1) % Depth, 0, Waves>(half_op[op2], lane, wave);
            calculate_half<Rows, BlockK, Depth, Waves>(half_op[op0], c);
            read_half<Rows, BlockK, Depth, (j + 1) % Depth, 1, Waves>(half_op[op0], lane, wave);
            calculate_half<Rows, BlockK, Depth, Waves>(half_op[op1], c);
            if constexpr(t + 2 < FixedStages)
            {
                constexpr int remaining = FixedStages - t - 3;
                constexpr int pending = remaining < Depth - 2 ? remaining : Depth - 2;
                ready<Rows, BlockK, Depth, pending, Waves>(wave);
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            if constexpr(t + 2 < FixedStages)
                asm volatile("s_barrier\n" ::: "memory");
            if constexpr(t + Depth + 1 < FixedStages)
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd,
                    b_offset, wave, ldb, (t + Depth + 1) * BlockK);
        });
        constexpr int last_j = FixedStages - kTailBase - 1;
        calculate_half<Rows, BlockK, Depth, Waves>(half_op[(2 * last_j) % 3], c);
        calculate_half<Rows, BlockK, Depth, Waves>(half_op[(2 * last_j + 1) % 3], c);
        if constexpr(DirectStore)
            store_direct<Rows, BlockK, Depth, Waves>(p, c, lane, wave);
        else if constexpr(FixedStages == 24 && (Depth == 4 || Depth == 5 || Depth == 6) && Waves == 4)
            store_batched<Rows, BlockK, Depth, Waves>(p, c, lane, wave);
        else
            store<Rows, BlockK, Depth, Waves>(p, c, lane, wave);
        return;
    }
    Operands<Rows, BlockK, Depth, Waves> operand[3];
    read<Rows, BlockK, Depth, 0, Waves>(operand[0], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    read<Rows, BlockK, Depth, 1, Waves>(operand[1], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    prefetch<Rows, BlockK, Depth, 0, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd, b_offset, wave, ldb, Depth * BlockK);
    constexpr int Cycle = 3 * Depth;
    if constexpr(FixedStages > 0)
    {
        static_assert(FixedStages > Depth);
        constexpr int kTailBase = ((FixedStages - Depth - 1) > 0)
            ? (((FixedStages - Depth - 1) / Cycle) * Cycle)
            : 0;
        for(int base = 0; base < kTailBase; base += Cycle)
        {
            static_for<0, Cycle, 1>{}([&](auto si) {
                constexpr int j = decltype(si)::value;
                ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                read<Rows, BlockK, Depth, (j + 2) % Depth, Waves>(operand[(j + 2) % 3], lane, wave);
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd,
                    b_offset, wave, ldb, (base + j + Depth + 1) * BlockK);
                calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
            });
        }
        static_for<0, FixedStages - kTailBase, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            constexpr int t = kTailBase + j;
            if constexpr(t + 2 < FixedStages)
            {
                constexpr int remaining = FixedStages - t - 3;
                constexpr int pending = remaining < Depth - 2 ? remaining : Depth - 2;
                ready<Rows, BlockK, Depth, pending, Waves>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                read<Rows, BlockK, Depth, (j + 2) % Depth, Waves>(operand[(j + 2) % 3], lane, wave);
            }
            else
            {
                ready<Rows, BlockK, Depth, 0, Waves>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            }
            if constexpr(t + Depth + 1 < FixedStages)
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd,
                    b_offset, wave, ldb, (t + Depth + 1) * BlockK);
            calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
        });
    }
    else
    {
        const int stages = p.k / BlockK;
        int base = 0;
        for(; base + Cycle + Depth < stages; base += Cycle)
        {
            static_for<0, Cycle, 1>{}([&](auto si) {
                constexpr int j = decltype(si)::value;
                ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                read<Rows, BlockK, Depth, (j + 2) % Depth, Waves>(operand[(j + 2) % 3], lane, wave);
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd,
                    b_offset, wave, ldb, (base + j + Depth + 1) * BlockK);
                calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
            });
        }
        // Tail is bounded by Cycle+Depth. Publish only real stages, never an OOB
        // speculative panel, and drain every reader before LDS becomes scratch.
        static_for<0, Cycle + Depth + 1, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            const int t = base + j;
            if(t < stages)
            {
                if(t + 2 < stages)
                {
                    const int remaining = stages - t - 3;
                    const int pending = remaining < Depth - 2 ? remaining : Depth - 2;
                    tail_ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave, pending);
                    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                    read<Rows, BlockK, Depth, (j + 2) % Depth, Waves>(operand[(j + 2) % 3], lane, wave);
                }
                else
                {
                    ready<Rows, BlockK, Depth, 0, Waves>(wave);
                    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                }
                if(t + Depth + 1 < stages)
                    prefetch<Rows, BlockK, Depth, (j + 1) % Depth, SlcA, SlcB, Waves>(a_srd, a_pair, b_srd,
                        b_offset, wave, ldb, (t + Depth + 1) * BlockK);
                calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
            }
        });
    }
    if constexpr(DirectStore)
        store_direct<Rows, BlockK, Depth, Waves>(p, c, lane, wave);
    else if constexpr(Rows == 4 && FixedStages == 24 && Depth == 4 && Waves == 4)
        store_batched<Rows, BlockK, Depth, Waves>(p, c, lane, wave);
    else
        store<Rows, BlockK, Depth, Waves>(p, c, lane, wave);
}
} // namespace decode_nn_cooperative
} // namespace ck_tile
#pragma clang diagnostic pop


// Experimental resource factor; selected only through explicit decode policy.
// Preserve cooperative complete-M ownership, K32/N128, four waves, and three
// operand banks. Only the global LDS ring changes: two A panels, three B panels.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
namespace ck_tile {
namespace decode_nn_cooperative_compact {
using namespace decode_nn_mainline;
namespace coop = decode_nn_cooperative;

template<int Rows>
struct Geometry : coop::Geometry<Rows, 32, 4>
{
    using Base = coop::Geometry<Rows, 32, 4>;
    static constexpr int ADepth = 2;
    static constexpr int BDepth = 3;
    static constexpr int BBytes = 8192;
    static constexpr int BBase = ADepth * Base::ABytes;
    static constexpr int LdsBytes = BBase + BDepth * BBytes;
    static constexpr int Cycle = 6;
    static_assert(LdsBytes <= 32768);
};

template<int Rows>
using Operands = coop::Operands<Rows, 32, 4>;

template<int Rows, int Slot>
CK_TILE_DEVICE void prefetch_a(Srd srd, uint64_t pair, int wave, int k)
{
    using G = Geometry<Rows>;
    static_assert(Slot >= 0 && Slot < G::ADepth);
    if(wave < G::ALoadWaves)
        decode_nn_shared::load_a_lds(srd, pair, (uint32_t)k * 2u,
            Slot * G::ABytes + (uint32_t)wave * 1024u);
}

template<int Rows, int Slot>
CK_TILE_DEVICE void prefetch_b(Srd srd, uint32_t offset, int wave, int ldb, int k)
{
    using G = Geometry<Rows>;
    static_assert(Slot >= 0 && Slot < G::BDepth);
    static_for<0, 2, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        load_b(srd, offset, (uint32_t)(k + h * 16) * (uint32_t)ldb * 2u,
            G::BBase + Slot * G::BBytes + h * 4096u + (uint32_t)wave * 1024u);
    });
}

template<int Rows, int ASlot, int BSlot>
CK_TILE_DEVICE void read(Operands<Rows>& operand, uint32_t lane, int wave)
{
    using G = Geometry<Rows>;
    static_assert(ASlot >= 0 && ASlot < G::ADepth);
    static_assert(BSlot >= 0 && BSlot < G::BDepth);
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    static_for<0, 2, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, G::MFragments, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            const uint32_t row = wave_m * G::WaveM + m * 16u + (lane & 15u);
            const uint32_t byte = (h * 32u + (lane >> 4) * 8u) ^
                                  (((row >> 2) & 3u) * 16u);
            operand.a[h][m] = decode_nn_shared::read_a(
                ASlot * G::ABytes + row * 64u + byte);
        });
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            const uint32_t row = lane >> 2;
            const uint32_t octet = wave_n * (G::WaveN / 8u) + r * 4u + (lane & 3u);
            operand.b[h][r] = read_b(G::BBase + BSlot * G::BBytes + h * 4096u +
                row * 256u + ((octet ^ ((row & 1u) * 4u)) * 16u));
        });
    });
}

template<int Pending>
CK_TILE_DEVICE void ready()
{
    static_assert(Pending == 0 || Pending == 2);
    // The youngest future B panel is exactly two VMEM instructions per wave.
    // A is issued before that B panel. Retaining only those two instructions
    // retires all required older A/B producers, including waves not loading A.
    // Real ISA order and GPU correctness still require validation.
    asm volatile("s_waitcnt vmcnt(%0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier\n"
                 :: "n"(Pending) : "memory");
}

template<int Rows>
CK_TILE_DEVICE void run(const Params& p)
{
    using G = Geometry<Rows>;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * p.lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)p.k * p.ldb * 2));
    const uint32_t pitch = (uint32_t)p.lda * 2u;
    uint32_t stride = 64u;
    while(stride * 2u <= pitch && stride * 2u <= 0x3fffu) stride *= 2u;
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    const uint32_t a_row = (uint32_t)wave * 16u + lane / 4u;
    const uint32_t a_index = a_row < (uint32_t)p.m ? a_row : 0xffffffffu;
    const uint32_t chunk = (lane % 4u) ^ ((a_row >> 2) & 3u);
    const uint32_t a_offset = a_row * (pitch - stride) + chunk * 16u;
    const uint64_t a_pair = (uint64_t)a_index | ((uint64_t)a_offset << 32);
    const uint32_t b_row = (uint32_t)threadIdx.x >> 4;
    const uint32_t b_octet = (lane & 15u) ^ ((b_row & 1u) * 4u);
    const uint32_t b_offset =
        (b_row * (uint32_t)p.ldb + (uint32_t)p.n0 + b_octet * 8u) * 2u;
    F32x4 c[G::MFragments][G::NFragments];
    static_for<0, G::MFragments * G::NFragments, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        c[i / G::NFragments][i % G::NFragments] = F32x4{0, 0, 0, 0};
    });

    // Publish/read operands zero and one before either plane is reused.
    prefetch_a<Rows, 0>(a_srd, a_pair, wave, 0);
    prefetch_b<Rows, 0>(b_srd, b_offset, wave, p.ldb, 0);
    prefetch_a<Rows, 1>(a_srd, a_pair, wave, 32);
    prefetch_b<Rows, 1>(b_srd, b_offset, wave, p.ldb, 32);
    prefetch_b<Rows, 2>(b_srd, b_offset, wave, p.ldb, 64);
    asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");
    Operands<Rows> operand[3];
    read<Rows, 0, 0>(operand[0], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    read<Rows, 1, 1>(operand[1], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    prefetch_a<Rows, 0>(a_srd, a_pair, wave, 64);
    prefetch_b<Rows, 0>(b_srd, b_offset, wave, p.ldb, 96);

    const int stages = p.k / 32;
    int base = 0;
    for(; base + G::Cycle + 4 < stages; base += G::Cycle)
    {
        static_for<0, G::Cycle, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            ready<2>();
            read<Rows, (j + 2) % 2, (j + 2) % 3>(operand[(j + 2) % 3], lane, wave);
            prefetch_a<Rows, (j + 3) % 2>(a_srd, a_pair, wave, (base + j + 3) * 32);
            prefetch_b<Rows, (j + 4) % 3>(b_srd, b_offset, wave, p.ldb,
                                        (base + j + 4) * 32);
            coop::calculate(operand[j % 3], c);
        });
    }
    // At most Cycle+4 real stages remain. Never prefetch beyond the actual K.
    static_for<0, G::Cycle + 5, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        const int t = base + j;
        if(t < stages)
        {
            if(t + 3 < stages) ready<2>();
            else ready<0>();
            if(t + 2 < stages)
                read<Rows, (j + 2) % 2, (j + 2) % 3>(operand[(j + 2) % 3], lane, wave);
            if(t + 3 < stages)
                prefetch_a<Rows, (j + 3) % 2>(a_srd, a_pair, wave, (t + 3) * 32);
            if(t + 4 < stages)
                prefetch_b<Rows, (j + 4) % 3>(b_srd, b_offset, wave, p.ldb, (t + 4) * 32);
            coop::calculate(operand[j % 3], c);
        }
    });
    // Last real stage executed ready<0> before computing. All global producers
    // and LDS readers are retired and every wave crossed the reuse barrier.
    // C owns the full K dimension; the existing store only rearranges output.
    coop::store<Rows, 32, 4>(p, c, lane, wave);
}
} // namespace decode_nn_cooperative_compact
} // namespace ck_tile
#pragma clang diagnostic pop

// SPDX-License-Identifier: MIT
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
namespace ck_tile { namespace decode_nn_cooperative_k64 {
using namespace decode_nn_mainline;
using decode_nn_shared::load_a_lds;
using decode_nn_shared::read_a;

template<int Rows, int BlockK, int Depth, int Waves = 4>
struct Geometry
{
    static_assert(Waves == 4 || Waves == 8);
    static_assert((Waves == 4 && (Rows == 1 || Rows == 2 || Rows == 4)) ||
                  (Waves == 8 && (Rows == 2 || Rows == 4)));
    static_assert(BlockK == 64 && Depth == 2);
    static constexpr int Halves = 4, ALoadRows = 8, APanels = Rows * 2;
    static constexpr int APanelsPerWave = (APanels + Waves - 1) / Waves;
    static constexpr int ABytes = APanels * 1024;
    static constexpr int StageBytes = ABytes + 16384, LdsBytes = 2 * StageBytes;
    static constexpr int MGroups = (Waves == 8) ? Rows : (Rows == 4 ? 2 : 1);
    static constexpr int NGroups = Waves / MGroups;
    static constexpr int MFragments = Rows / MGroups, WaveM = MFragments * 16;
    static constexpr int WaveN = 128 / NGroups, NFragments = WaveN / 16, BReads = NFragments / 2;
    static_assert(LdsBytes <= 65536);
};

template<int Rows, int BlockK, int Depth, int Waves = 4>
struct Operands
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    Bf16x4 a[G::Halves][G::MFragments];
    Bf16x8 b[G::Halves][G::BReads];
};

template<int Rows, int BlockK, int Depth, int Slot, int Waves = 4>
CK_TILE_DEVICE void prefetch(Srd as,
                             const uint64_t (&pairs)[Geometry<Rows, BlockK, Depth, Waves>::APanelsPerWave],
                             Srd bs, uint32_t bo, int wave, int ldb, int k)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    static_for<0, G::APanelsPerWave, 1>{}([&](auto ai) {
        constexpr int i = decltype(ai)::value;
        if(wave + i * Waves < G::APanels)
            load_a_lds(as, pairs[i], (uint32_t)k * 2u, Slot * G::StageBytes + (uint32_t)(wave + i * Waves) * 1024u);
    });
    constexpr int BSteps = 16 / Waves;
    static_for<0, BSteps, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        load_b(bs, bo, (uint32_t)(k + h * (Waves * 4)) * (uint32_t)ldb * 2u,
               Slot * G::StageBytes + G::ABytes + h * (Waves * 1024u) + (uint32_t)wave * 1024u);
    });
}

template<int Rows, int BlockK, int Depth, int Pending, int Waves = 4>
CK_TILE_DEVICE void ready(int wave)
{
    static_assert(Pending == 0);
    (void)wave;
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
}

template<int Rows, int BlockK, int Depth, int Pending, int Waves = 4>
CK_TILE_DEVICE void tail_ready(int wave, int pending)
{
    (void)pending;
    ready<Rows, BlockK, Depth, Pending, Waves>(wave);
}

template<int Rows, int BlockK, int Depth, int Slot, int Waves = 4>
CK_TILE_DEVICE void read(Operands<Rows, BlockK, Depth, Waves>& operand,
                         uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    constexpr int Chunks = BlockK / 8;
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, G::MFragments, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            const uint32_t row = wave_m * G::WaveM + m * 16u + (lane & 15u);
            const uint32_t byte = (h * 32u + (lane >> 4) * 8u) ^
                                  (((row >> 2) & (Chunks - 1u)) * 16u);
            operand.a[h][m] = decode_nn_shared::read_a(
                Slot * G::StageBytes + row * BlockK * 2u + byte);
        });
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            const uint32_t row = lane >> 2;
            const uint32_t octet = wave_n * (G::WaveN / 8u) + r * 4u + (lane & 3u);
            operand.b[h][r] = read_b(Slot * G::StageBytes + G::ABytes + h * 4096u +
                row * 256u + ((octet ^ ((row & 1u) * 4u)) * 16u));
        });
    });
}

template<int Rows, int BlockK, int Depth, int Waves = 4>
CK_TILE_DEVICE void calculate(const Operands<Rows, BlockK, Depth, Waves>& operand,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, Waves>::MFragments]
               [Geometry<Rows, BlockK, Depth, Waves>::NFragments])
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, G::MFragments, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            static_for<0, G::BReads, 1>{}([&](auto ri) {
                constexpr int r = decltype(ri)::value;
                const auto b = operand.b[h][r];
                const Bf16x4 b0{b[0], b[1], b[2], b[3]};
                const Bf16x4 b1{b[4], b[5], b[6], b[7]};
                mmac(c[m][2 * r], operand.a[h][m], b0);
                mmac(c[m][2 * r + 1], operand.a[h][m], b1);
            });
        });
    });
}

template<int Rows, int BlockK, int Depth, bool ComputeFirst, int Waves = 4>
CK_TILE_DEVICE void run(const Params& p)
{
    using G = Geometry<Rows, BlockK, Depth, Waves>;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * p.lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)p.k * p.ldb * 2));
    const uint32_t pitch = (uint32_t)p.lda * 2u;
    uint32_t stride = 64u;
    while(stride * 2u <= pitch && stride * 2u <= 0x3fffu) stride *= 2u;
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    uint64_t a_pair[G::APanelsPerWave];
    static_for<0, G::APanelsPerWave, 1>{}([&](auto ai) {
        constexpr int i = decltype(ai)::value;
        const uint32_t row = ((uint32_t)wave + i * (uint32_t)Waves) * 8u + lane / 8u;
        const uint32_t index = row < (uint32_t)p.m ? row : 0xffffffffu;
        const uint32_t chunk = (lane % 8u) ^ ((row >> 2) & 7u);
        const uint32_t offset = row * (pitch - stride) + chunk * 16u;
        a_pair[i] = (uint64_t)index | ((uint64_t)offset << 32);
    });
    const uint32_t b_row = (uint32_t)threadIdx.x >> 4;
    const uint32_t b_octet = (lane & 15u) ^ ((b_row & 1u) * 4u);
    const uint32_t b_offset = (b_row * (uint32_t)p.ldb + (uint32_t)p.n0 + b_octet * 8u) * 2u;
    F32x4 c[G::MFragments][G::NFragments];
    static_for<0, G::MFragments * G::NFragments, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        c[i / G::NFragments][i % G::NFragments] = F32x4{0, 0, 0, 0};
    });
    static_for<0, Depth, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        prefetch<Rows, BlockK, Depth, j, Waves>(a_srd, a_pair, b_srd, b_offset, wave, p.ldb, j * BlockK);
    });
    ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave);
    asm volatile("s_barrier\n" ::: "memory");
    Operands<Rows, BlockK, Depth, Waves> operand[3];
    read<Rows, BlockK, Depth, 0, Waves>(operand[0], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    read<Rows, BlockK, Depth, 1, Waves>(operand[1], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    prefetch<Rows, BlockK, Depth, 0, Waves>(a_srd, a_pair, b_srd, b_offset, wave, p.ldb, Depth * BlockK);
    constexpr int Cycle = 3 * Depth;
    const int stages = p.k / BlockK;
    int base = 0;
    for(; base + Cycle + Depth < stages; base += Cycle)
    {
        static_for<0, Cycle, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            if constexpr(ComputeFirst) calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
            ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            read<Rows, BlockK, Depth, (j + 2) % Depth, Waves>(operand[(j + 2) % 3], lane, wave);
            prefetch<Rows, BlockK, Depth, (j + 1) % Depth, Waves>(a_srd, a_pair, b_srd,
                b_offset, wave, p.ldb, (base + j + Depth + 1) * BlockK);
            if constexpr(!ComputeFirst) calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
        });
    }
    // Tail is bounded by Cycle+Depth. Publish only real stages, never an OOB
    // speculative panel, and drain every reader before LDS becomes scratch.
    static_for<0, Cycle + Depth + 1, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        const int t = base + j;
        if(t < stages)
        {
            if constexpr(ComputeFirst) calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
            if(t + 2 < stages)
            {
                const int remaining = stages - t - 3;
                const int pending = remaining < Depth - 2 ? remaining : Depth - 2;
                tail_ready<Rows, BlockK, Depth, Depth - 2, Waves>(wave, pending);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                read<Rows, BlockK, Depth, (j + 2) % Depth, Waves>(operand[(j + 2) % 3], lane, wave);
            }
            else
            {
                ready<Rows, BlockK, Depth, 0, Waves>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            }
            if(t + Depth + 1 < stages)
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth, Waves>(a_srd, a_pair, b_srd,
                    b_offset, wave, p.ldb, (t + Depth + 1) * BlockK);
            if constexpr(!ComputeFirst) calculate<Rows, BlockK, Depth, Waves>(operand[j % 3], c);
        }
    });
    decode_nn_cooperative::store<Rows, 32, 4, Waves>(p, c, lane, wave);
}

template<int Rows, int Waves = 4>
CK_TILE_DEVICE void run(const Params& p)
{
    run<Rows, 64, 2, true, Waves>(p);
}
} }
#pragma clang diagnostic pop


// Unified into decode_nn_cooperative with Waves = 8; forwarding aliases kept for compatibility.
namespace ck_tile {
namespace decode_nn_cooperative_wide {
using namespace decode_nn_mainline;

template<int Rows, int BlockK, int Depth>
using Geometry = decode_nn_cooperative::Geometry<Rows, BlockK, Depth, 8>;

template<int Rows, int BlockK, int Depth>
using Operands = decode_nn_cooperative::Operands<Rows, BlockK, Depth, 8>;

template<int Rows, int BlockK, int Depth, int PendingStages>
CK_TILE_DEVICE void ready(int wave)
{
    decode_nn_cooperative::ready<Rows, BlockK, Depth, PendingStages, 8>(wave);
}

template<int Rows, int BlockK, int Depth, int Pending>
CK_TILE_DEVICE void tail_ready(int wave, int pending)
{
    decode_nn_cooperative::tail_ready<Rows, BlockK, Depth, Pending, 8>(wave, pending);
}

template<int Rows, int BlockK, int Depth, int Slot>
CK_TILE_DEVICE void prefetch(Srd a_srd, uint64_t a_pair, Srd b_srd,
                            uint32_t b_offset, int wave, int ldb, int k)
{
    decode_nn_cooperative::prefetch<Rows, BlockK, Depth, Slot, true, false, 8>(
        a_srd, a_pair, b_srd, b_offset, wave, ldb, k);
}

template<int Rows, int BlockK, int Depth, int Slot>
CK_TILE_DEVICE void read(Operands<Rows, BlockK, Depth>& operand, uint32_t lane, int wave)
{
    decode_nn_cooperative::read<Rows, BlockK, Depth, Slot, 8>(operand, lane, wave);
}

template<int Rows, int BlockK, int Depth>
CK_TILE_DEVICE void calculate(const Operands<Rows, BlockK, Depth>& operand,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth>::MFragments]
               [Geometry<Rows, BlockK, Depth>::NFragments])
{
    decode_nn_cooperative::calculate<Rows, BlockK, Depth, 8>(operand, c);
}

template<int Rows, int BlockK, int Depth>
CK_TILE_DEVICE void store(const Params& p,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth>::MFragments]
               [Geometry<Rows, BlockK, Depth>::NFragments], uint32_t lane, int wave)
{
    decode_nn_cooperative::store<Rows, BlockK, Depth, 8>(p, c, lane, wave);
}

template<int Rows, int BlockK, int Depth>
CK_TILE_DEVICE void run(const Params& p)
{
    decode_nn_cooperative::run<Rows, BlockK, Depth, true, false, 8>(p);
}
} // namespace decode_nn_cooperative_wide
} // namespace ck_tile

// Experimental H3 phase-order factor: compute current MMAC before ready.
// Resource buffers and every VM/LG wait, producer/read and barrier order remain unchanged.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
namespace ck_tile {
namespace decode_nn_resource_phase {

namespace compact_detail {
using namespace decode_nn_cooperative_compact;
template<int Rows, bool ComputeFirst>
CK_TILE_DEVICE void run(const Params& p)
{
    using G = Geometry<Rows>;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * p.lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)p.k * p.ldb * 2));
    const uint32_t pitch = (uint32_t)p.lda * 2u;
    uint32_t stride = 64u;
    while(stride * 2u <= pitch && stride * 2u <= 0x3fffu) stride *= 2u;
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    const uint32_t a_row = (uint32_t)wave * 16u + lane / 4u;
    const uint32_t a_index = a_row < (uint32_t)p.m ? a_row : 0xffffffffu;
    const uint32_t chunk = (lane % 4u) ^ ((a_row >> 2) & 3u);
    const uint32_t a_offset = a_row * (pitch - stride) + chunk * 16u;
    const uint64_t a_pair = (uint64_t)a_index | ((uint64_t)a_offset << 32);
    const uint32_t b_row = (uint32_t)threadIdx.x >> 4;
    const uint32_t b_octet = (lane & 15u) ^ ((b_row & 1u) * 4u);
    const uint32_t b_offset =
        (b_row * (uint32_t)p.ldb + (uint32_t)p.n0 + b_octet * 8u) * 2u;
    F32x4 c[G::MFragments][G::NFragments];
    static_for<0, G::MFragments * G::NFragments, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        c[i / G::NFragments][i % G::NFragments] = F32x4{0, 0, 0, 0};
    });

    // Publish/read operands zero and one before either plane is reused.
    prefetch_a<Rows, 0>(a_srd, a_pair, wave, 0);
    prefetch_b<Rows, 0>(b_srd, b_offset, wave, p.ldb, 0);
    prefetch_a<Rows, 1>(a_srd, a_pair, wave, 32);
    prefetch_b<Rows, 1>(b_srd, b_offset, wave, p.ldb, 32);
    prefetch_b<Rows, 2>(b_srd, b_offset, wave, p.ldb, 64);
    asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");
    Operands<Rows> operand[3];
    read<Rows, 0, 0>(operand[0], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    read<Rows, 1, 1>(operand[1], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    prefetch_a<Rows, 0>(a_srd, a_pair, wave, 64);
    prefetch_b<Rows, 0>(b_srd, b_offset, wave, p.ldb, 96);

    const int stages = p.k / 32;
    int base = 0;
    for(; base + G::Cycle + 4 < stages; base += G::Cycle)
    {
        static_for<0, G::Cycle, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            if constexpr(ComputeFirst) coop::calculate(operand[j % 3], c);
            ready<2>();
            read<Rows, (j + 2) % 2, (j + 2) % 3>(operand[(j + 2) % 3], lane, wave);
            prefetch_a<Rows, (j + 3) % 2>(a_srd, a_pair, wave, (base + j + 3) * 32);
            prefetch_b<Rows, (j + 4) % 3>(b_srd, b_offset, wave, p.ldb,
                                        (base + j + 4) * 32);
            if constexpr(!ComputeFirst) coop::calculate(operand[j % 3], c);
        });
    }
    // At most Cycle+4 real stages remain. Never prefetch beyond the actual K.
    static_for<0, G::Cycle + 5, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        const int t = base + j;
        if(t < stages)
        {
            if constexpr(ComputeFirst) coop::calculate(operand[j % 3], c);
            if(t + 3 < stages) ready<2>();
            else ready<0>();
            if(t + 2 < stages)
                read<Rows, (j + 2) % 2, (j + 2) % 3>(operand[(j + 2) % 3], lane, wave);
            if(t + 3 < stages)
                prefetch_a<Rows, (j + 3) % 2>(a_srd, a_pair, wave, (t + 3) * 32);
            if(t + 4 < stages)
                prefetch_b<Rows, (j + 4) % 3>(b_srd, b_offset, wave, p.ldb, (t + 4) * 32);
            if constexpr(!ComputeFirst) coop::calculate(operand[j % 3], c);
        }
    });
    // Last real stage executed ready<0> before computing. All global producers
    // and LDS readers are retired and every wave crossed the reuse barrier.
    // C owns the full K dimension; the existing store only rearranges output.
    coop::store<Rows, 32, 4>(p, c, lane, wave);
}
} // namespace compact_detail

namespace wide_detail {
using namespace decode_nn_cooperative_wide;
template<int Rows, int BlockK, int Depth, bool ComputeFirst>
CK_TILE_DEVICE void run(const Params& p)
{
    using G = Geometry<Rows, BlockK, Depth>;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * p.lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)p.k * p.ldb * 2));
    const uint32_t pitch = (uint32_t)p.lda * 2u;
    uint32_t stride = 64u;
    while(stride * 2u <= pitch && stride * 2u <= 0x3fffu) stride *= 2u;
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    constexpr int Chunks = BlockK / 8;
    const uint32_t a_row = (uint32_t)wave * G::ALoadRows + lane / Chunks;
    const uint32_t a_index = a_row < (uint32_t)p.m ? a_row : 0xffffffffu;
    const uint32_t chunk = (lane % Chunks) ^ ((a_row >> 2) & (Chunks - 1u));
    const uint32_t a_offset = a_row * (pitch - stride) + chunk * 16u;
    const uint64_t a_pair = (uint64_t)a_index | ((uint64_t)a_offset << 32);
    const uint32_t b_row = (uint32_t)threadIdx.x >> 4;
    const uint32_t b_octet = (lane & 15u) ^ ((b_row & 1u) * 4u);
    const uint32_t b_offset = (b_row * (uint32_t)p.ldb + (uint32_t)p.n0 + b_octet * 8u) * 2u;
    F32x4 c[G::MFragments][G::NFragments];
    static_for<0, G::MFragments * G::NFragments, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        c[i / G::NFragments][i % G::NFragments] = F32x4{0, 0, 0, 0};
    });
    static_for<0, Depth, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        prefetch<Rows, BlockK, Depth, j>(a_srd, a_pair, b_srd, b_offset, wave, p.ldb, j * BlockK);
    });
    decode_nn_cooperative_wide::ready<Rows, BlockK, Depth, Depth - 2>(wave);
    asm volatile("s_barrier\n" ::: "memory");
    Operands<Rows, BlockK, Depth> operand[3];
    read<Rows, BlockK, Depth, 0>(operand[0], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    read<Rows, BlockK, Depth, 1>(operand[1], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    prefetch<Rows, BlockK, Depth, 0>(a_srd, a_pair, b_srd, b_offset, wave, p.ldb, Depth * BlockK);
    constexpr int Cycle = 3 * Depth;
    const int stages = p.k / BlockK;
    int base = 0;
    for(; base + Cycle + Depth < stages; base += Cycle)
    {
        static_for<0, Cycle, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            if constexpr(ComputeFirst) calculate(operand[j % 3], c);
            decode_nn_cooperative_wide::ready<Rows, BlockK, Depth, Depth - 2>(wave);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            read<Rows, BlockK, Depth, (j + 2) % Depth>(operand[(j + 2) % 3], lane, wave);
            prefetch<Rows, BlockK, Depth, (j + 1) % Depth>(a_srd, a_pair, b_srd,
                b_offset, wave, p.ldb, (base + j + Depth + 1) * BlockK);
            if constexpr(!ComputeFirst) calculate(operand[j % 3], c);
        });
    }
    // Tail is bounded by Cycle+Depth. Publish only real stages, never an OOB
    // speculative panel, and drain every reader before LDS becomes scratch.
    static_for<0, Cycle + Depth + 1, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        const int t = base + j;
        if(t < stages)
        {
            if constexpr(ComputeFirst) calculate(operand[j % 3], c);
            if(t + 2 < stages)
            {
                const int remaining = stages - t - 3;
                const int pending = remaining < Depth - 2 ? remaining : Depth - 2;
                tail_ready<Rows, BlockK, Depth, Depth - 2>(wave, pending);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                read<Rows, BlockK, Depth, (j + 2) % Depth>(operand[(j + 2) % 3], lane, wave);
            }
            else
            {
                decode_nn_cooperative_wide::ready<Rows, BlockK, Depth, 0>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            }
            if(t + Depth + 1 < stages)
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth>(a_srd, a_pair, b_srd,
                    b_offset, wave, p.ldb, (t + Depth + 1) * BlockK);
            if constexpr(!ComputeFirst) calculate(operand[j % 3], c);
        }
    });
    store<Rows, BlockK, Depth>(p, c, lane, wave);
}
} // namespace wide_detail

template<int Rows>
CK_TILE_DEVICE void run_compact(const decode_nn_mainline::Params& p)
{
    compact_detail::run<Rows, true>(p);
}
template<int Rows>
CK_TILE_DEVICE void run_wide(const decode_nn_mainline::Params& p)
{
    wide_detail::run<Rows, 32, 4, true>(p);
}
} // namespace decode_nn_resource_phase
 namespace decode_nn_cooperative_n256 {
using namespace decode_nn_mainline;
template<bool UseASlc>
CK_TILE_DEVICE void load_a_lds_opt(Srd srd, uint64_t pair, uint32_t offset, uint32_t base)
{
    if constexpr(UseASlc)
        decode_nn_shared::load_a_lds(srd, pair, offset, base);
    else
        asm volatile("s_mov_b32 m0, %3\n\t"
                     "buffer_load_dwordx4 %0, %1, %2 idxen offen lds\n"
                     :: "v"(pair), "s"(srd), "s"(offset), "s"(base) : "memory");
}
using decode_nn_shared::read_a;
template<int Rows,int BlockK,int Depth,bool BReuse=false,int NTile=256,bool UniformWaves=false> struct Geometry {
 static_assert(Rows==1||Rows==2||Rows==4);
 static_assert(BlockK==32&&(Depth==2||Depth==3));
 static_assert(NTile==256 || (NTile==128 && Depth==2));
 static_assert(!UniformWaves || NTile==128);
 static constexpr int TileN=NTile,Waves=NTile==128?((UniformWaves||Rows==1)?4:8):8;
 static constexpr int Halves=2,ALoadRows=16,APanels=Rows;
 static constexpr int APanelsPerWave=(APanels+Waves-1)/Waves;
 static constexpr int ABytes=APanels*1024;
 static constexpr int StageBytes=ABytes+TileN*64,LdsBytes=Depth*StageBytes;
 // The original partition stays the default for every existing instance.
 static constexpr int MGroups=NTile==128?((UniformWaves||Rows==1)?1:2):((BReuse && Rows>1)?Rows/2:Rows),NGroups=Waves/MGroups;
 static constexpr int BLoadsPerWave=TileN*64/(Waves*1024),BRowsPerLoad=Waves*1024/(TileN*2);
 static constexpr int MFragments=Rows/MGroups,WaveM=MFragments*16;
 static constexpr int WaveN=TileN/NGroups,NFragments=WaveN/16,BReads=NFragments/2;
 static_assert(LdsBytes<=65536 && NFragments>=2 && NFragments%2==0);
};
template<int Rows,int BlockK,int Depth,bool BReuse=false,int NTile=256,bool UniformWaves=false> struct Operands {
 using G=Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>;
 Bf16x4 a[G::Halves][G::MFragments];
 Bf16x8 b[G::Halves][G::BReads];
};
template<int Rows,int BlockK,int Depth,int Slot,bool BReuse=false,int NTile=256,bool UniformWaves=false,bool UseASlc=true>
CK_TILE_DEVICE void prefetch(Srd as,const uint64_t (&pairs)[Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>::APanelsPerWave],Srd bs,uint32_t bo,int wave,int ldb,int k) {
 using G=Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>;
 static_for<0,G::APanelsPerWave,1>{}([&](auto ai) {
  constexpr int i=decltype(ai)::value;
  if(wave+i*G::Waves<G::APanels)
   load_a_lds_opt<UseASlc>(as,pairs[i],(uint32_t)k*2u,Slot*G::StageBytes+(uint32_t)(wave+i*G::Waves)*1024u);
 });
 static_for<0,G::BLoadsPerWave,1>{}([&](auto hi) {
  constexpr int h=decltype(hi)::value;
  load_b(bs,bo,(uint32_t)(k+h*G::BRowsPerLoad)*(uint32_t)ldb*2u,Slot*G::StageBytes+G::ABytes+h*G::Waves*1024u+(uint32_t)wave*1024u);
 });
}
template<int Rows,int BlockK,int Depth,int Pending,bool BReuse=false,int NTile=256,bool UniformWaves=false>
CK_TILE_DEVICE void ready(int wave) {
 static_assert(Pending>=0 && Pending<=Depth-2);
 if constexpr(Pending==0)
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
 else if(wave<Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>::APanels)
  asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"((Geometry<Rows,BlockK,Depth,BReuse,NTile,UniformWaves>::BLoadsPerWave+1)*Pending) : "memory");
 else
  asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(Geometry<Rows,BlockK,Depth,BReuse,NTile,UniformWaves>::BLoadsPerWave*Pending) : "memory");
}
template<int Rows, int BlockK, int Depth, bool BReuse=false,int NTile=256,bool UniformWaves=false>
CK_TILE_DEVICE void store(const Params& p,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>::MFragments]
               [Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>::NFragments], uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    const uint32_t base = (uint32_t)wave * 1024u;
    const uint32_t row_lane = lane & 15u;
    const uint32_t q = lane >> 4;
    static_for<0, G::MFragments, 1>{}([&](auto mi) {
        constexpr int m = decltype(mi)::value;
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            static_for<0, 8, 1>{}([&](auto ei) {
                constexpr int e = decltype(ei)::value;
                const uint32_t byte = (q + (uint32_t)((e / 4) * 16 + (e % 4) * 4)) * 2u;
                const uint32_t address = base + row_lane * 64u +
                    (((byte >> 4) ^ (row_lane & 3u)) << 4) + (byte & 15u);
                const uint32_t value = to_bf16(c[m][2 * r + e / 4][e % 4]);
                asm volatile("ds_write_b16 %0, %1\n" :: "v"(address), "v"(value) : "memory");
            });
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            const uint32_t row = lane >> 2;
            const uint32_t unit = lane & 3u;
            const uint32_t address = base + row * 64u + ((unit ^ (row & 3u)) << 4);
            U32x4 packed;
            asm volatile("ds_read_b128 %0, %1\n" : "=v"(packed) : "v"(address) : "memory");
            asm volatile("s_waitcnt lgkmcnt(0)\n" : "+v"(packed) :: "memory");
            const uint32_t output_m = wave_m * G::WaveM + m * 16u + row;
            if(output_m < (uint32_t)p.m)
                *reinterpret_cast<U32x4*>(p.c + (int64_t)output_m * p.ldc + p.n0 +
                    wave_n * G::WaveN + r * 32u + unit * 8u) = packed;
        });
    });
}

template<int Rows,int BlockK,int Depth,int Pending,bool BReuse=false,int NTile=256,bool UniformWaves=false>
CK_TILE_DEVICE void tail_ready(int wave,int pending) {
 if constexpr(Pending==0) ready<Rows,BlockK,Depth,0,BReuse,NTile,UniformWaves>(wave);
 else if(pending==0) ready<Rows,BlockK,Depth,0,BReuse,NTile,UniformWaves>(wave);
 else ready<Rows,BlockK,Depth,Pending,BReuse,NTile,UniformWaves>(wave);
}
template<int Rows, int BlockK, int Depth, int Slot, bool BReuse=false,int NTile=256,bool UniformWaves=false>
CK_TILE_DEVICE void read(Operands<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>& operand,
                         uint32_t lane, int wave)
{
    using G = Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>;
    const uint32_t wave_m = (uint32_t)wave / G::NGroups;
    const uint32_t wave_n = (uint32_t)wave % G::NGroups;
    constexpr int Chunks = BlockK / 8;
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, G::MFragments, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            const uint32_t row = wave_m * G::WaveM + m * 16u + (lane & 15u);
            const uint32_t byte = (h * 32u + (lane >> 4) * 8u) ^
                                  (((row >> 2) & (Chunks - 1u)) * 16u);
            operand.a[h][m] = decode_nn_shared::read_a(
                Slot * G::StageBytes + row * BlockK * 2u + byte);
        });
        static_for<0, G::BReads, 1>{}([&](auto ri) {
            constexpr int r = decltype(ri)::value;
            const uint32_t row = lane >> 2;
            const uint32_t octet = wave_n * (G::WaveN / 8u) + r * 4u + (lane & 3u);
            operand.b[h][r] = read_b(Slot * G::StageBytes + G::ABytes + h * G::TileN * 32u +
                row * G::TileN * 2u + ((octet ^ ((row & 1u) * 4u)) * 16u));
        });
    });
}

template<int Rows, int BlockK, int Depth, bool BReuse=false,int NTile=256,bool UniformWaves=false>
CK_TILE_DEVICE void calculate(const Operands<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>& operand,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>::MFragments]
               [Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>::NFragments])
{
    using G = Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>;
    static_for<0, G::Halves, 1>{}([&](auto hi) {
        constexpr int h = decltype(hi)::value;
        static_for<0, G::MFragments, 1>{}([&](auto mi) {
            constexpr int m = decltype(mi)::value;
            static_for<0, G::BReads, 1>{}([&](auto ri) {
                constexpr int r = decltype(ri)::value;
                const auto b = operand.b[h][r];
                const Bf16x4 b0{b[0], b[1], b[2], b[3]};
                const Bf16x4 b1{b[4], b[5], b[6], b[7]};
                mmac(c[m][2 * r], operand.a[h][m], b0);
                mmac(c[m][2 * r + 1], operand.a[h][m], b1);
            });
        });
    });
}

template<int Rows, int BlockK, int Depth, bool ComputeFirst, bool BReuse=false,int NTile=256,bool UniformWaves=false,bool UseASlc=true,bool SplitAcc=false>
CK_TILE_DEVICE void run_impl(const Params& p)
{
    using G = Geometry<Rows, BlockK, Depth, BReuse,NTile,UniformWaves>;
    const uint32_t lane = (uint32_t)threadIdx.x & 63u;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    auto a_srd = descriptor(p.a, (uint32_t)((int64_t)p.m * p.lda * 2));
    const auto b_srd = descriptor(p.b, (uint32_t)((int64_t)p.k * p.ldb * 2));
    const uint32_t pitch = (uint32_t)p.lda * 2u;
    uint32_t stride = 64u;
    while(stride * 2u <= pitch && stride * 2u <= 0x3fffu) stride *= 2u;
    a_srd[1] |= (int32_t)(stride << 16);
#if defined(__gfx936__) || defined(__gfx938__)
    a_srd[1] |= (int32_t)(1u << 30);
#endif
    uint64_t a_pair[G::APanelsPerWave];
    static_for<0,G::APanelsPerWave,1>{}([&](auto ai) {
        constexpr int i=decltype(ai)::value;
        const uint32_t row=((uint32_t)wave+i*G::Waves)*16u+lane/4u;
        const uint32_t index=row<(uint32_t)p.m?row:0xffffffffu;
        const uint32_t chunk=(lane%4u)^((row>>2)&3u);
        const uint32_t offset=row*(pitch-stride)+chunk*16u;
        a_pair[i]=(uint64_t)index|((uint64_t)offset<<32);
    });
    const uint32_t b_row = (uint32_t)threadIdx.x / (G::TileN/8u);
    const uint32_t b_octet = (lane & (G::TileN/8u-1u)) ^ ((b_row & 1u) * 4u);
    const uint32_t b_offset = (b_row * (uint32_t)p.ldb + (uint32_t)p.n0 + b_octet * 8u) * 2u;
    F32x4 c_arr[SplitAcc ? 2 : 1][G::MFragments][G::NFragments];
    static_for<0, (SplitAcc ? 2 : 1) * G::MFragments * G::NFragments, 1>{}([&](auto ci) {
        constexpr int i = decltype(ci)::value;
        constexpr int acc = i / (G::MFragments * G::NFragments);
        constexpr int rem = i % (G::MFragments * G::NFragments);
        c_arr[acc][rem / G::NFragments][rem % G::NFragments] = F32x4{0, 0, 0, 0};
    });
    static_for<0, Depth, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        prefetch<Rows, BlockK, Depth, j,BReuse,NTile,UniformWaves,UseASlc>(a_srd, a_pair, b_srd, b_offset, wave, p.ldb, j * BlockK);
    });
    ready<Rows, BlockK, Depth, Depth - 2,BReuse,NTile,UniformWaves>(wave);
    asm volatile("s_barrier\n" ::: "memory");
    Operands<Rows, BlockK, Depth, BReuse,NTile,UniformWaves> operand[3];
    read<Rows, BlockK, Depth, 0,BReuse,NTile,UniformWaves>(operand[0], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    read<Rows, BlockK, Depth, 1,BReuse,NTile,UniformWaves>(operand[1], lane, wave);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    prefetch<Rows, BlockK, Depth, 0,BReuse,NTile,UniformWaves>(a_srd, a_pair, b_srd, b_offset, wave, p.ldb, Depth * BlockK);
    constexpr int Cycle = 3 * Depth;
    const int stages = p.k / BlockK;
    int base = 0;
    for(; base + Cycle + Depth < stages; base += Cycle)
    {
        static_for<0, Cycle, 1>{}([&](auto si) {
            constexpr int j = decltype(si)::value;
            if constexpr(ComputeFirst) calculate(operand[j % 3], c_arr[SplitAcc ? (j % 2) : 0]);
            ready<Rows, BlockK, Depth, Depth - 2,BReuse,NTile,UniformWaves>(wave);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            read<Rows, BlockK, Depth, (j + 2) % Depth,BReuse,NTile,UniformWaves>(operand[(j + 2) % 3], lane, wave);
            prefetch<Rows, BlockK, Depth, (j + 1) % Depth,BReuse,NTile,UniformWaves,UseASlc>(a_srd, a_pair, b_srd,
                b_offset, wave, p.ldb, (base + j + Depth + 1) * BlockK);
            if constexpr(!ComputeFirst) calculate(operand[j % 3], c_arr[SplitAcc ? (j % 2) : 0]);
        });
    }
    // Tail is bounded by Cycle+Depth. Publish only real stages, never an OOB
    // speculative panel, and drain every reader before LDS becomes scratch.
    static_for<0, Cycle + Depth + 1, 1>{}([&](auto si) {
        constexpr int j = decltype(si)::value;
        const int t = base + j;
        if(t < stages)
        {
            if constexpr(ComputeFirst) calculate(operand[j % 3], c_arr[SplitAcc ? (j % 2) : 0]);
            if(t + 2 < stages)
            {
                const int remaining = stages - t - 3;
                const int pending = remaining < Depth - 2 ? remaining : Depth - 2;
                tail_ready<Rows, BlockK, Depth, Depth - 2,BReuse,NTile,UniformWaves>(wave, pending);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
                read<Rows, BlockK, Depth, (j + 2) % Depth,BReuse,NTile,UniformWaves>(operand[(j + 2) % 3], lane, wave);
            }
            else
            {
                ready<Rows, BlockK, Depth, 0,BReuse,NTile,UniformWaves>(wave);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            }
            if(t + Depth + 1 < stages)
                prefetch<Rows, BlockK, Depth, (j + 1) % Depth,BReuse,NTile,UniformWaves,UseASlc>(a_srd, a_pair, b_srd,
                    b_offset, wave, p.ldb, (t + Depth + 1) * BlockK);
            if constexpr(!ComputeFirst) calculate(operand[j % 3], c_arr[SplitAcc ? (j % 2) : 0]);
        }
    });
    if constexpr(SplitAcc)
    {
        static_for<0, G::MFragments * G::NFragments, 1>{}([&](auto ci) {
            constexpr int i = decltype(ci)::value;
            c_arr[0][i / G::NFragments][i % G::NFragments] +=
                c_arr[1][i / G::NFragments][i % G::NFragments];
        });
    }
    store<Rows,BlockK,Depth,BReuse,NTile,UniformWaves>(p,c_arr[0],lane,wave);
}

template<int Rows,int Depth=2,bool BReuse=false,int NTile=256,bool UniformWaves=false,bool UseASlc=true,bool SplitAcc=false> CK_TILE_DEVICE void run(const Params& p) {run_impl<Rows,32,Depth,true,BReuse,NTile,UniformWaves,UseASlc,SplitAcc>(p);}
} }
#pragma clang diagnostic pop
