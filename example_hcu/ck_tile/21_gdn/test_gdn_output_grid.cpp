// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gdn/kernel/gdn_fwd_output_kernel.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

template <typename DataType, int GroupSize, int ValueSplit = 1>
bool check_output(int h_qk, int h_v)
{
    using Default = gdn::GdnOutputTiledMmacFwdKernel<
        DataType, GroupSize, ValueSplit, false, GroupSize == 1>;
    using HeadFirst = gdn::GdnOutputTiledMmacFwdKernel<
        DataType, GroupSize, ValueSplit, false, GroupSize == 1, false, true>;
    // A one-token tail and asymmetric axes make missing groups easy to detect.
    constexpr int chunks = 3;
    constexpr int tokens = (chunks - 1) * Default::kChunkSize + 1;
    constexpr int dim    = 128;
    ck_tile::HostTensor<DataType> q({tokens, h_qk, dim}), k({tokens, h_qk, dim});
    ck_tile::HostTensor<DataType> v({tokens, h_v, dim}), h({chunks, h_v, dim, dim});
    ck_tile::FillUniformDistribution<DataType>{-0.1f, 0.1f, 42, true}(q);
    ck_tile::FillUniformDistribution<DataType>{-0.1f, 0.1f, 43, true}(k);
    ck_tile::FillUniformDistribution<DataType>{-0.1f, 0.1f, 44, true}(v);
    ck_tile::FillUniformDistribution<DataType>{-0.1f, 0.1f, 45, true}(h);
    ck_tile::DeviceMem dq(q), dk(k), dv(v), dh(h);
    ck_tile::DeviceMem gate(tokens * h_v * sizeof(float)), out(v.get_element_space_size_in_bytes());
    gate.SetZero();
    const typename Default::Kargs args{static_cast<const DataType*>(dq.GetDeviceBuffer()),
                                       static_cast<const DataType*>(dk.GetDeviceBuffer()),
                                       static_cast<const DataType*>(dv.GetDeviceBuffer()),
                                       static_cast<const DataType*>(dh.GetDeviceBuffer()),
                                       static_cast<const float*>(gate.GetDeviceBuffer()),
                                       nullptr, nullptr,
                                       static_cast<DataType*>(out.GetDeviceBuffer()),
                                       1.0f, tokens, chunks, 1, h_qk, h_v, false};
    const auto run = [&](auto kernel, int sentinel) {
        using Kernel = decltype(kernel);
        HIP_CHECK_ERROR(hipMemset(args.o, sentinel, out.GetBufferSize()));
        auto op = ck_tile::make_kernel<Kernel::kBlockSize, 1>(
            kernel, Kernel::GridSize(args), dim3(Kernel::kBlockSize), 0, args);
        op(ck_tile::stream_config{nullptr, false});
        HIP_CHECK_ERROR(hipGetLastError());
        std::vector<DataType> result(tokens * h_v * dim);
        out.FromDevice(result.data());
        return result;
    };
    const auto fail = [&](const char* reason) {
        std::cerr << "GDN output " << reason << " (Q=" << h_qk << ", V=" << h_v
                  << ", group=" << GroupSize << ", split=" << ValueSplit << ")\n";
        return false;
    };
    const auto normal  = Default::GridSize(args);
    const auto swapped = HeadFirst::GridSize(args);
    const auto groups  = static_cast<unsigned int>(h_v / GroupSize);
    if(normal.x != chunks || normal.y != groups || normal.z != ValueSplit ||
       swapped.x != groups || swapped.y != chunks || swapped.z != ValueSplit)
        return fail("grid mismatch");

    // Different initial bytes prevent two incomplete launches from comparing equal.
    const auto expected = run(Default{}, 0xff);
    const auto actual   = run(HeadFirst{}, 0);
    for(auto x : expected)
        if(!std::isfinite(ck_tile::type_convert<float>(x)))
            return fail("non-finite reference");
    if(std::memcmp(expected.data(), actual.data(), out.GetBufferSize()) != 0)
        return fail("output mismatch");
    return true;
}

bool check_grid_contract()
{
    using Single  = gdn::GdnOutputTiledMmacFwdKernel<ck_tile::bf16_t, 1, 2>;
    using Grouped = gdn::GdnOutputTiledMmacFwdKernel<ck_tile::bf16_t, 2>;
    Single::Kargs args{};
    args.num_chunks      = 3;
    args.num_qk_heads    = 2;
    args.num_value_heads = 8;
    const auto grid = Single::GridSize(args);
    if(grid.x != 6 || grid.y != 8 || grid.z != 2)
        return false;

    // Reject incomplete groups and groups that cannot be shared evenly by Q heads.
    for(int heads : {0, 5, 6})
    {
        args.num_value_heads = heads;
        try
        {
            Grouped::GridSize(args);
            std::cerr << "GDN output accepted invalid V head count " << heads << '\n';
            return false;
        }
        catch(const std::invalid_argument&)
        {
            continue;
        }
    }
    return true;
}

} // namespace

int main()
{
    const bool pass = check_grid_contract() &&
                      check_output<ck_tile::bf16_t, 1>(2, 8) &&
                      check_output<ck_tile::bf16_t, 2>(3, 12) &&
                      check_output<ck_tile::bf16_t, 2>(16, 32) &&
                      check_output<ck_tile::fp16_t, 3>(5, 15) &&
                      check_output<ck_tile::fp16_t, 4, 2>(2, 8);
    std::cout << "GDN output grid: " << (pass ? "pass" : "fail") << '\n';
    return pass ? 0 : 1;
}
