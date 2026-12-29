// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

#include "ck/ck.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_gemm_multiple_d_xdl_cshuffle_v3_b_preshuffle.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"
#include "ck/library/utility/check_err.hpp"
#include "ck/library/utility/device_memory.hpp"

namespace {

using Row              = ck::tensor_layout::gemm::RowMajor;
using Col              = ck::tensor_layout::gemm::ColumnMajor;
using PassThrough      = ck::tensor_operation::element_wise::PassThrough;
using MultiplyMultiply = ck::tensor_operation::element_wise::MultiplyMultiply;
using Version          = ck::BlockGemmPipelineVersion;
template <ck::index_t... Is>
using S = ck::Sequence<Is...>;

template <Version Pipeline, typename Input, typename Output = Input>
bool run(int k_blocks, int k_batch = 1)
{
    constexpr int pack        = 16 / sizeof(Input);
    constexpr int k_per_block = 8 * pack;
    // clang-format off
    using Gemm = ck::tensor_operation::device::DeviceGemmMultiD_Xdl_CShuffle_V3_BPreshuffle<
        Row, Col, ck::Tuple<Row, Col>, Row, Input, Input, ck::Tuple<float, float>, Output,
        float, float, PassThrough, PassThrough, MultiplyMultiply,
        ck::tensor_operation::device::GemmSpecialization::Default,
        256, 128, 128, k_per_block, pack, pack, 16, 16, 4, 4,
        S<8, 32, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, pack, pack, false,
        S<8, 32, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, pack, pack, false,
        1, 1, S<1, 32, 1, 8>, S<4, 4, 1>,
        ck::BlockGemmPipelineScheduler::Intrawave, Pipeline, Input>;
    // clang-format on
    Gemm gemm;
    constexpr int M      = 256;
    constexpr int N      = 256;
    const int K          = k_blocks * k_per_block;
    constexpr auto dtype = std::is_same_v<Input, ck::half_t>    ? "FP16"
                           : std::is_same_v<Input, ck::bhalf_t> ? "BF16"
                                                                : "FP8/BF16";
    std::cout << gemm.GetTypeString() << " " << dtype << " M=" << M << " N=" << N << " K=" << K
              << " KBatch=" << k_batch << std::endl;

    std::vector<Input> a(M * K), b(N * K), packed_b(N * K);
    std::vector<float> d0(N), d1(M);
    std::vector<Output> result(M * N), reference(M * N);
    std::mt19937 rng(46);
    std::uniform_int_distribution<int> value(-1, 1);
    // Keep the CPU inputs independent of the device storage representation.
    // f8_t is a signed byte. An integer cast of -1 would encode an E4M3FN NaN.
    std::vector<float> a_ref(a.size()), b_ref(b.size());
    auto fill_input = [&](std::vector<Input>& data, std::vector<float>& host) {
        for(std::size_t i = 0; i < data.size(); ++i)
        {
            const int x = value(rng);
            host[i]     = static_cast<float>(x);
            if constexpr(std::is_same_v<Input, ck::f8_t>)
            {
                constexpr unsigned char e4m3[] = {0xb8, 0x00, 0x38}; // -1, 0, +1
                data[i]                        = ck::bit_cast<Input>(e4m3[x + 1]);
            }
            else
                data[i] = ck::type_convert<Input>(host[i]);
        }
    };
    fill_input(a, a_ref);
    fill_input(b, b_ref);
    for(int n = 0; n < N; ++n)
        d0[n] = (1 << (n % 5)) * 0.25f;
    for(int m = 0; m < M; ++m)
        d1[m] = (1 << (m % 3)) * 0.5f;

    // B is column-major [K,N]. Write [N0,K0,KLane,NLane,pack] in wave read order.
    const int n_lane = gemm.GetPreShuffleParameters();
    if(n_lane != 16)
        return false;
    const int k_lane = ck::get_warp_size() / n_lane;
    auto out         = packed_b.begin();
    for(int n0 = 0; n0 < N; n0 += n_lane)
        for(int k0 = 0; k0 < K; k0 += pack * k_lane)
            for(int kl = 0; kl < k_lane; ++kl)
                for(int nl = 0; nl < n_lane; ++nl)
                    out = std::copy_n(b.begin() + (n0 + nl) * K + k0 + kl * pack, pack, out);

    DeviceMem da(a.size() * sizeof(Input)), db(packed_b.size() * sizeof(Input));
    DeviceMem dd0(N * sizeof(float)), dd1(M * sizeof(float)), de(result.size() * sizeof(Output));
    da.ToDevice(a.data());
    db.ToDevice(packed_b.data());
    dd0.ToDevice(d0.data());
    dd1.ToDevice(d1.data());
    // Start split-K with nonzero data to check that the invoker resets the output.
    if(k_batch > 1)
    {
        std::fill(result.begin(), result.end(), ck::type_convert<Output>(1.0f));
        de.ToDevice(result.data());
    }
    else
        de.SetZero();
    // Zero leading dimensions broadcast D0 over rows and D1 over columns.
    auto make_argument = [&](int n, int k, int stride_b) {
        return gemm.MakeArgument(da.GetDeviceBuffer(),
                                 db.GetDeviceBuffer(),
                                 {dd0.GetDeviceBuffer(), dd1.GetDeviceBuffer()},
                                 de.GetDeviceBuffer(),
                                 M,
                                 n,
                                 k,
                                 K,
                                 stride_b,
                                 {0, 0},
                                 N,
                                 k_batch,
                                 PassThrough{},
                                 PassThrough{},
                                 MultiplyMultiply{});
    };
    // Each K slice must fill the pipeline and B must contain complete, contiguous tiles.
    constexpr int prefetch = Pipeline == Version::v2 ? 3 : 2;
    const int short_k      = prefetch * k_per_block * k_batch;
    if(gemm.IsSupportedArgument(make_argument(N - 8, K, K)) ||
       gemm.IsSupportedArgument(make_argument(N, K - pack, K - pack)) ||
       gemm.IsSupportedArgument(make_argument(N, K, K + pack)) ||
       gemm.IsSupportedArgument(make_argument(N, short_k, short_k)))
    {
        std::cerr << "Unexpected support for an invalid B-preshuffle problem\n";
        return false;
    }
    auto arg = make_argument(N, K, K);
    if(!gemm.IsSupportedArgument(arg))
    {
        std::cerr << "Unexpected unsupported argument\n";
        return false;
    }
    gemm.MakeInvoker().Run(arg, StreamConfig{nullptr, false});
    de.FromDevice(result.data());

    // Small integers and powers of two keep the reference and FP16 split-K sums exact.
    for(int m = 0; m < M; ++m)
        for(int n = 0; n < N; ++n)
        {
            float acc = 0;
            for(int k = 0; k < K; ++k)
                acc += a_ref[m * K + k] * b_ref[n * K + k];
            reference[m * N + n] = ck::type_convert<Output>(acc * d0[n] * d1[m]);
        }
    return ck::utils::check_err(result, reference, "Incorrect B preshuffle result", 0, 0);
}

} // namespace

int main()
{
    bool pass = true;
    for(int k_blocks : {4, 5}) // even and odd pipeline tails
    {
#ifdef CK_ENABLE_HCU_GFX946_INSTANCES
        // gfx946 has BF16 and FP8 MMAC, but no FP16 MMAC.
        pass &= run<Version::v1, ck::bhalf_t>(k_blocks);
        pass &= run<Version::v2, ck::bhalf_t>(k_blocks);
#else
        pass &= run<Version::v1, ck::half_t>(k_blocks);
        pass &= run<Version::v2, ck::half_t>(k_blocks);
        pass &= run<Version::v3, ck::half_t>(k_blocks);
#endif
        pass &= run<Version::v3, ck::bhalf_t>(k_blocks);
#ifdef CK_TEST_FP8_MMAC
        pass &= run<Version::v1, ck::f8_t, ck::bhalf_t>(k_blocks);
        pass &= run<Version::v2, ck::f8_t, ck::bhalf_t>(k_blocks);
        pass &= run<Version::v3, ck::f8_t, ck::bhalf_t>(k_blocks);
#endif
    }
#ifndef CK_ENABLE_HCU_GFX946_INSTANCES
    pass &= run<Version::v1, ck::half_t>(8, 2);
#endif
    std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    return pass ? 0 : 1;
}
