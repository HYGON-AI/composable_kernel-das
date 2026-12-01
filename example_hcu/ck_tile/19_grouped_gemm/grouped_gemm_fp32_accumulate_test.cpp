// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "grouped_gemm.hpp"

namespace {

CK_TILE_HOST_DEVICE float input_value(int k, int feature, bool a, bool large)
{
    if(large)
        return static_cast<float>((k % 2 ? -1 : 1) * (feature % (a ? 7 : 5) - (a ? 3 : 2))) /
               (a ? 4.0f : 8.0f);
    return static_cast<float>((k * (a ? 3 : 7) + feature * (a ? 5 : 3)) % 13 - 6) / 8.0f;
}

CK_TILE_HOST_DEVICE float old_value(std::size_t i)
{ return static_cast<float>(static_cast<int>(i % 13) - 6) / 8.0f; }

template <typename T>
__global__ void initialize_inputs(T* a,
                                 T* b,
                                 float* c,
                                 int m,
                                 int n,
                                 int capacity,
                                 std::size_t c_size,
                                 bool large)
{
    const std::size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t step  = gridDim.x * blockDim.x;
    for(std::size_t i = start; i < static_cast<std::size_t>(capacity) * m; i += step)
        a[i] = ck_tile::type_convert<T>(
            input_value(static_cast<int>(i / m), static_cast<int>(i % m), true, large));
    for(std::size_t i = start; i < static_cast<std::size_t>(capacity) * n; i += step)
        b[i] = ck_tile::type_convert<T>(
            input_value(static_cast<int>(i / n), static_cast<int>(i % n), false, large));
    for(std::size_t i = start; i < c_size; i += step)
        c[i] = old_value(i);
}

// This is the consumer-side descriptor construction contract. Lengths and
// offsets stay on the device; no host readback is needed before CK launches.
template <typename T>
__global__ void build_accumulate_args(ck_tile::GemmTransKernelArg* args,
                                      const T* a,
                                      const T* b,
                                      float* c,
                                      const std::int64_t* lengths,
                                      const std::int64_t* offsets,
                                      int groups,
                                      int m,
                                      int n,
                                      int stride_c)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= groups)
        return;
    auto& arg                                              = args[g].group_karg;
    const_cast<std::array<const void*, 1>&>(arg.as_ptr)[0] = b + offsets[g] * n;
    const_cast<std::array<const void*, 1>&>(arg.bs_ptr)[0] = a + offsets[g] * m;
    arg.e_ptr        = c + static_cast<std::size_t>(g) * n * stride_c;
    arg.M            = n;
    arg.N            = m;
    arg.K            = static_cast<int>(lengths[g]);
    arg.stride_As[0] = n;
    arg.stride_Bs[0] = m;
    arg.stride_E     = stride_c;
    arg.k_batch      = 1;
}

void require(bool condition, const char* message)
{
    if(!condition)
        throw std::runtime_error(message);
}

template <typename T>
void run_case(int m, int n, const std::vector<std::int64_t>& lengths, bool large = false)
{
    static_assert(std::is_same_v<T, ck_tile::bf16_t> || std::is_same_v<T, ck_tile::half_t>);
    constexpr bool is_bf16 = std::is_same_v<T, ck_tile::bf16_t>;
    constexpr auto dtype  = is_bf16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1
                                    : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1;
    constexpr auto instance =
        is_bf16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_TN_FP32_TRANSPOSED_ACCUMULATE_V1
                : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_TN_FP32_TRANSPOSED_ACCUMULATE_V1;
    const int groups = static_cast<int>(lengths.size());
    std::vector<std::int64_t> offsets(groups + 1, 0);
    std::partial_sum(lengths.begin(), lengths.end(), offsets.begin() + 1);
    // Also exercise a nonzero backing capacity when all groups are empty.
    const int capacity          = static_cast<int>(std::max<std::int64_t>(offsets.back(), 1));
    const int stride_c          = m + (large ? 0 : 2);
    constexpr std::size_t guard = 16;
    const std::size_t c_size    = 2 * guard + static_cast<std::size_t>(groups) * n * stride_c;
    ck_tile::DeviceMem a_mem(static_cast<std::size_t>(capacity) * m * sizeof(T));
    ck_tile::DeviceMem b_mem(static_cast<std::size_t>(capacity) * n * sizeof(T));
    ck_tile::DeviceMem c_mem(c_size * sizeof(float));
    ck_tile::DeviceMem lengths_mem(groups * sizeof(std::int64_t));
    ck_tile::DeviceMem offsets_mem((groups + 1) * sizeof(std::int64_t));
    ck_tile::DeviceMem args_mem(groups * sizeof(ck_tile::GemmTransKernelArg));
    lengths_mem.ToDevice(lengths.data());
    offsets_mem.ToDevice(offsets.data());

    hipStream_t stream;
    HIP_CHECK_ERROR(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    auto* a    = static_cast<T*>(a_mem.GetDeviceBuffer());
    auto* b    = static_cast<T*>(b_mem.GetDeviceBuffer());
    auto* c    = static_cast<float*>(c_mem.GetDeviceBuffer());
    auto* args = static_cast<ck_tile::GemmTransKernelArg*>(args_mem.GetDeviceBuffer());
    initialize_inputs<<<64, 256, 0, stream>>>(a, b, c, m, n, capacity, c_size, large);

    ck_tile_hcu_grouped_gemm_problem_v1 problem{};
    problem.struct_size   = sizeof(problem);
    problem.abi_version   = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    problem.data_type     = dtype;
    problem.layout        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1;
    problem.group_count   = groups;
    problem.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_FP32_TRANSPOSED_ACCUMULATE_V1 |
                            CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1 |
                            CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
    problem.m = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, m};
    problem.n = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, n};
    problem.k = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1, 0, capacity};
    ck_tile_hcu_grouped_gemm_selection_v1 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    require(ck_tile_hcu_grouped_gemm_select_device_args_v1(&problem, &selection) == 0 &&
                selection.instance_id == instance,
            "FP32 accumulate selection failed");

    ck_tile_hcu_grouped_gemm_launch_v1 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    launch.device_args          = args;
    launch.expected_instance_id = selection.instance_id;
    launch.stream               = stream;
    const auto enqueue          = [&] {
        build_accumulate_args<<<1, 256, 0, stream>>>(
            args,
            a,
            b,
            c + guard,
            static_cast<const std::int64_t*>(lengths_mem.GetDeviceBuffer()),
            static_cast<const std::int64_t*>(offsets_mem.GetDeviceBuffer()),
            groups,
            m,
            n,
            stride_c);
        require(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &launch, nullptr) == 0,
                "FP32 accumulate launch failed");
    };

    // Ordinary launches warm up occupancy before capturing the same stream.
    launch.num_cu = 1;
    enqueue();
    launch.num_cu = 0;
    enqueue();
    HIP_CHECK_ERROR(hipStreamSynchronize(stream));
    hipGraph_t graph;
    hipGraphExec_t executable;
    HIP_CHECK_ERROR(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    enqueue();
    HIP_CHECK_ERROR(hipStreamEndCapture(stream, &graph));
    HIP_CHECK_ERROR(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

    std::vector<float> actual(c_size);
    for(int repeats = 2; repeats <= 4; ++repeats)
    {
        if(repeats > 2)
            HIP_CHECK_ERROR(hipGraphLaunch(executable, stream));
        HIP_CHECK_ERROR(hipMemcpyAsync(
            actual.data(), c, c_size * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK_ERROR(hipStreamSynchronize(stream));
        for(std::size_t i = 0; i < c_size; ++i)
        {
            float expected = old_value(i);
            if(i >= guard && i < c_size - guard)
            {
                const std::size_t offset = i - guard;
                const int col            = static_cast<int>(offset % stride_c);
                const int row            = static_cast<int>(offset / stride_c % n);
                const int g              = static_cast<int>(offset / stride_c / n);
                if(col < m)
                {
                    float dot = 0;
                    if(large)
                        dot = static_cast<float>(lengths[g]) * input_value(0, col, true, true) *
                              input_value(0, row, false, true);
                    else
                        for(auto k = offsets[g]; k < offsets[g + 1]; ++k)
                            dot += input_value(static_cast<int>(k), col, true, false) *
                                   input_value(static_cast<int>(k), row, false, false);
                    expected += static_cast<float>(repeats) * dot;
                }
            }
            // The inputs have exact FP32 results; zero tolerance also rejects NaN.
            if(!(std::abs(actual[i] - expected) <= 0.0f))
            {
                std::cerr << "dtype=" << dtype << " m=" << m << " n=" << n
                          << " repeats=" << repeats << " offset=" << i
                          << " actual=" << actual[i] << " expected=" << expected << '\n';
                throw std::runtime_error("FP32 accumulate output/guard mismatch");
            }
        }
    }
    HIP_CHECK_ERROR(hipGraphExecDestroy(executable));
    HIP_CHECK_ERROR(hipGraphDestroy(graph));
    HIP_CHECK_ERROR(hipStreamDestroy(stream));
    std::cout << "FP32_ACCUMULATE_PASS dtype=" << dtype << " m=" << m << " n=" << n
              << " capacity=" << capacity
              << " groups=" << groups << '\n';
}

template <typename T>
void run_overwrite_case(int dtype)
{
    constexpr int m = 128;
    constexpr int n = 128;
    constexpr int k = 256;
    std::vector<T> a(m * k, ck_tile::type_convert<T>(0.5f));
    std::vector<T> b(k * n, ck_tile::type_convert<T>(0.25f));
    std::vector<T> c(m * n, ck_tile::type_convert<T>(7.0f));
    ck_tile::DeviceMem a_mem(a.size() * sizeof(T));
    ck_tile::DeviceMem b_mem(b.size() * sizeof(T));
    ck_tile::DeviceMem c_mem(c.size() * sizeof(T));
    ck_tile::DeviceMem args_mem(sizeof(ck_tile::GemmTransKernelArg));
    a_mem.ToDevice(a.data());
    b_mem.ToDevice(b.data());
    c_mem.ToDevice(c.data());
    const ck_tile::GemmTransKernelArg args{
        ck_tile::UniversalGemmKernelArgs<>{{a_mem.GetDeviceBuffer()},
                                           {b_mem.GetDeviceBuffer()},
                                           {},
                                           c_mem.GetDeviceBuffer(),
                                           m,
                                           n,
                                           k,
                                           {m},
                                           {n},
                                           {},
                                           n,
                                           1}};
    args_mem.ToDevice(&args);
    ck_tile_hcu_grouped_gemm_problem_v1 problem{};
    problem.struct_size = sizeof(problem);
    problem.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    problem.data_type   = dtype;
    problem.layout      = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1;
    problem.group_count = 1;
    problem.m           = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, m};
    problem.n           = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, n};
    problem.k = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1, 0, k};
    ck_tile_hcu_grouped_gemm_launch_v1 launch{};
    launch.struct_size = sizeof(launch);
    launch.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    launch.device_args = args_mem.GetDeviceBuffer();
    for(int repeat = 0; repeat < 2; ++repeat)
    {
        require(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &launch, nullptr) == 0,
                "Legacy overwrite launch failed");
        c_mem.FromDevice(c.data());
        for(const auto value : c)
            require(std::abs(ck_tile::type_convert<float>(value) - 32.0f) <= 0.0f,
                    "Legacy overwrite changed to accumulation");
    }
    std::cout << "LEGACY_OVERWRITE_PASS dtype=" << dtype << '\n';
}

} // namespace

int main()
{
    try
    {
        run_case<ck_tile::bf16_t>(2, 2, {1, 65});
        run_case<ck_tile::bf16_t>(130, 258, {0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 257});
        run_case<ck_tile::bf16_t>(32, 64, {0, 0, 0, 0});
        run_case<ck_tile::bf16_t>(2048, 4096, {16384, 16384, 16384, 16384}, true);
        run_case<ck_tile::half_t>(2, 2, {1, 65});
        run_case<ck_tile::half_t>(130, 258, {0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 257});
        run_case<ck_tile::half_t>(32, 64, {0, 0, 0, 0});
        run_case<ck_tile::half_t>(2048, 4096, {16384, 16384, 16384, 16384}, true);
        run_overwrite_case<ck_tile::bf16_t>(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1);
        run_overwrite_case<ck_tile::half_t>(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1);
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << "FP32_ACCUMULATE_FAIL " << error.what() << '\n';
        return 1;
    }
}
