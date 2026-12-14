// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <cstdint>

namespace ck_tile {

enum class Int8NtInstanceKey : std::uint32_t
{
    none = 0,
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) name = value,
#include "instances/w8a8_int8/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
};

constexpr std::uint32_t Int8NtInstanceBase = 0x01000000;
constexpr std::uint32_t Int8NtFp16Bit      = 0x00100000;
constexpr std::uint32_t Int8NtKeyMask      = 0x0003ffff;

constexpr std::uint32_t int8_nt_public_id(Int8NtInstanceKey key, bool fp16)
{
    return key == Int8NtInstanceKey::none
               ? 0
               : Int8NtInstanceBase | (fp16 ? Int8NtFp16Bit : 0) |
                     static_cast<std::uint32_t>(key);
}

constexpr Int8NtInstanceKey int8_nt_instance_key(std::uint32_t id)
{
    constexpr auto valid_bits = Int8NtInstanceBase | Int8NtFp16Bit | Int8NtKeyMask;
    if((id & Int8NtInstanceBase) == 0 || (id & ~valid_bits) != 0)
        return Int8NtInstanceKey::none;
    return static_cast<Int8NtInstanceKey>(id & Int8NtKeyMask);
}

constexpr const char* int8_nt_instance_name(Int8NtInstanceKey key)
{
    switch(key)
    {
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) case Int8NtInstanceKey::name: return #name;
#include "instances/w8a8_int8/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
    case Int8NtInstanceKey::none:
    default: return nullptr;
    }
}

constexpr Int8NtInstanceKey int8_nt_instance_keys[] = {
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) Int8NtInstanceKey::name,
#include "instances/w8a8_int8/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
};

namespace int8_output_types {
constexpr unsigned Bf16 = 1u;
constexpr unsigned Fp16 = 2u;
} // namespace int8_output_types

} // namespace ck_tile
