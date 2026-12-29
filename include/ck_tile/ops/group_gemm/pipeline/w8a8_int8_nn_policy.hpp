// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/ops/group_gemm/pipeline/bf16_convert.hpp"
#include <cstdint>
#include <type_traits>

namespace ck_tile {

constexpr unsigned Int8NNHalfwordBits = group_gemm_bf16_bits::DiscardedBits;
constexpr uint32_t Int8NNBf16RoundingBias = group_gemm_bf16_bits::RoundToNearestEvenBias;

// Convert float to OutDataType (bf16_t or fp16_t/half_t).
// Preserve STANDARD BF16 RNE without splitting and restoring EXEC per element.
template <typename OutDataType>
CK_TILE_DEVICE OutDataType int8_nn_scale_out(float value)
{
    if constexpr (std::is_same_v<OutDataType, bf16_t>)
    {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__)) && \
    CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT == CK_TILE_FLOAT_TO_BFLOAT16_STANDARD
        uint32_t bits = bit_cast<uint32_t>(value);
        bits += Int8NNBf16RoundingBias + ((bits >> Int8NNHalfwordBits) & 1U);
        return bit_cast<bf16_t>(static_cast<uint16_t>(bits >> Int8NNHalfwordBits));
#else
        return type_convert<bf16_t>(value);
#endif
    }
    else
    {
        return type_convert<OutDataType>(value);
    }
}

// 1. Scalar scale multiply & fast conversion to OutDataType (raw uint16_t bit pattern)
template <typename OutDataType>
CK_TILE_DEVICE uint16_t scale_elem_to_u16(int32_t acc, float sa, float sb)
{
    const float f = static_cast<float>(acc) * (sa * sb);
    return bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
}

// 2. 2-element 16-bit output packed to uint32 (4 bytes)
CK_TILE_DEVICE uint32_t pack_2x_u16(uint16_t b0, uint16_t b1)
{
    return (static_cast<uint32_t>(b1) << Int8NNHalfwordBits) | static_cast<uint32_t>(b0);
}

// 3. 4-element 16-bit output packed to uint64 (8 bytes)
CK_TILE_DEVICE uint64_t pack_4x_u16(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3)
{
    const uint32_t p0 = pack_2x_u16(b0, b1);
    const uint32_t p1 = pack_2x_u16(b2, b3);
    return (static_cast<uint64_t>(p1) << 32) | static_cast<uint64_t>(p0);
}

// 4. Vectorized 4-element scale multiply and pack to uint64 (64-bit store)
template <typename OutDataType, typename V4Type>
CK_TILE_DEVICE uint64_t scale_vec4_to_u16x4_packed(
    const V4Type& v, float sa, const ext_vector_t<float, 4>& sb4)
{
    const float c0 = sa * sb4[0];
    const float c1 = sa * sb4[1];
    const float c2 = sa * sb4[2];
    const float c3 = sa * sb4[3];

    const float f0 = static_cast<float>(v[0]) * c0;
    const float f1 = static_cast<float>(v[1]) * c1;
    const float f2 = static_cast<float>(v[2]) * c2;
    const float f3 = static_cast<float>(v[3]) * c3;

    if constexpr (std::is_same_v<OutDataType, bf16_t>)
    {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__)) && \
    CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT == CK_TILE_FLOAT_TO_BFLOAT16_STANDARD
        uint32_t u0 = bit_cast<uint32_t>(f0);
        uint32_t u1 = bit_cast<uint32_t>(f1);
        uint32_t u2 = bit_cast<uint32_t>(f2);
        uint32_t u3 = bit_cast<uint32_t>(f3);
        u0 += Int8NNBf16RoundingBias + ((u0 >> Int8NNHalfwordBits) & 1U);
        u1 += Int8NNBf16RoundingBias + ((u1 >> Int8NNHalfwordBits) & 1U);
        u2 += Int8NNBf16RoundingBias + ((u2 >> Int8NNHalfwordBits) & 1U);
        u3 += Int8NNBf16RoundingBias + ((u3 >> Int8NNHalfwordBits) & 1U);
        return pack_4x_u16(static_cast<uint16_t>(u0 >> Int8NNHalfwordBits),
                           static_cast<uint16_t>(u1 >> Int8NNHalfwordBits),
                           static_cast<uint16_t>(u2 >> Int8NNHalfwordBits),
                           static_cast<uint16_t>(u3 >> Int8NNHalfwordBits));
#else
        return pack_4x_u16(bit_cast<uint16_t>(type_convert<bf16_t>(f0)),
                           bit_cast<uint16_t>(type_convert<bf16_t>(f1)),
                           bit_cast<uint16_t>(type_convert<bf16_t>(f2)),
                           bit_cast<uint16_t>(type_convert<bf16_t>(f3)));
#endif
    }
    else
    {
        return pack_4x_u16(bit_cast<uint16_t>(type_convert<OutDataType>(f0)),
                           bit_cast<uint16_t>(type_convert<OutDataType>(f1)),
                           bit_cast<uint16_t>(type_convert<OutDataType>(f2)),
                           bit_cast<uint16_t>(type_convert<OutDataType>(f3)));
    }
}

// 5. Sliced Scale Tile Policy
template <int TileSize>
struct SlicedScaleTilePolicy
{
    using ScaleVec = ext_vector_t<float, TileSize>;

    CK_TILE_DEVICE static ScaleVec
    load_scale_b_vector(const float* scale_b, int n_base, int n_max)
    {
        ScaleVec sb{};
        if (n_base + TileSize <= n_max)
        {
            __builtin_memcpy(&sb, scale_b + n_base, sizeof(ScaleVec));
        }
        else
        {
#pragma unroll
            for (int k = 0; k < TileSize; ++k)
                sb[k] = (n_base + k < n_max) ? scale_b[n_base + k] : 0.0f;
        }
        return sb;
    }
};

// 6. Hardware block primitive policy for gfx936 INT8 NN GEMM pipelines:
// SRD resource descriptors, Direct-to-LDS loads, matrix LDS reads, and buffer stores.
struct Int8NNBlockPolicy
{
    using U4 = ext_vector_t<unsigned, 4>;
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;

    template <int BSwizzleMask, bool V7Schedule>
    CK_TILE_DEVICE static int b_xor(int k)
    {
        const int p = k & BSwizzleMask;
        if constexpr (V7Schedule)
            return (((p & 3) << 1) | ((p >> 2) & 1)) * 16;
        else
            return p * 16;
    }

    CK_TILE_DEVICE static V4 matrix_read(const unsigned char* p)
    {
        V4 v;
        const unsigned address = static_cast<unsigned>(reinterpret_cast<uintptr_t>(p));
        asm volatile("ds_read_m32x32_b8 %0, %1" : "=v"(v) : "v"(address) : "memory");
        return v;
    }

    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes)
    {
        const auto address = reinterpret_cast<uintptr_t>(p);
        return V4{static_cast<int>(address),
                  static_cast<int>(address >> 32),
                  static_cast<int>(bytes),
                  0x00020000};
    }

    CK_TILE_DEVICE static void direct_load(V4 r, unsigned vaddr, unsigned base)
    {
        asm volatile("s_mov_b32 m0, %2\n\tbuffer_load_dwordx4 %0, %1, 0 offen lds"
                     :
                     : "v"(vaddr), "s"(r), "s"(base)
                     : "memory");
    }

    CK_TILE_DEVICE static void direct_load_indexed(V4 r, uint64_t pair, unsigned base)
    {
        const unsigned soff = static_cast<unsigned>(pair >> 32);
        const unsigned voff = static_cast<unsigned>(pair);
        asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                     :
                     : "v"(voff), "s"(r), "s"(soff), "s"(base)
                     : "memory");
    }

    template <bool Slc = false>
    CK_TILE_DEVICE static void
    direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds"
                         :
                         : "v"(vaddr), "s"(r), "s"(soffset), "s"(base)
                         : "memory");
        }
        else
        {
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                         :
                         : "v"(vaddr), "s"(r), "s"(soffset), "s"(base)
                         : "memory");
        }
    }

    template <bool Slc = true>
    CK_TILE_DEVICE static void
    direct_load_indexed_ring4(V4 r, uint64_t pair, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            const unsigned soff = static_cast<unsigned>(pair >> 32) + soffset;
            const unsigned voff = static_cast<unsigned>(pair);
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds"
                         :
                         : "v"(voff), "s"(r), "s"(soff), "s"(base)
                         : "memory");
        }
        else
        {
            const unsigned soff = static_cast<unsigned>(pair >> 32) + soffset;
            const unsigned voff = static_cast<unsigned>(pair);
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                         :
                         : "v"(voff), "s"(r), "s"(soff), "s"(base)
                         : "memory");
        }
    }

    CK_TILE_DEVICE static void load_a_vgpr(V2& dst, V4 r, unsigned vaddr, unsigned soffset)
    {
        asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen"
                     : "=v"(dst)
                     : "v"(vaddr), "s"(r), "s"(soffset)
                     : "memory");
    }

    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void
    buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
        else
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
    }

    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void
    buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_short %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
        else
        {
            if constexpr (ImmOffset == 0)
                asm volatile("buffer_store_short %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            else
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
        }
    }
};

} // namespace ck_tile
