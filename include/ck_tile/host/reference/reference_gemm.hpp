// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2024, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <cstdint>
#include <cstdlib>
#include <thread>

#include "ck_tile/core.hpp"
#include "ck_tile/host/host_tensor.hpp"

namespace ck_tile {

template <typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          typename AElementOp   = ck_tile::identity,
          typename BElementOp   = ck_tile::identity,
          typename ACCElementOp = ck_tile::identity>
CK_TILE_HOST void reference_gemm(const HostTensor<ADataType>& a_m_k,
                                 const HostTensor<BDataType>& b_k_n,
                                 HostTensor<CDataType>& c_m_n,
                                 const AElementOp& a_element_op     = {},
                                 const BElementOp& b_element_op     = {},
                                 const ACCElementOp& acc_element_op = {})
{
    const std::size_t M = a_m_k.get_length(0);
    const std::size_t N = b_k_n.get_length(1);
    const std::size_t K = a_m_k.get_length(1);

    auto f_mn = [&](auto m, auto n) {
        AccDataType v_acc = 0;

        for(std::size_t k = 0; k < K; ++k)
        {
            ADataType v_a = a_element_op(a_m_k(m, k));
            BDataType v_b = b_element_op(b_k_n(k, n));

            v_acc +=
                ck_tile::type_convert<AccDataType>(v_a) * ck_tile::type_convert<AccDataType>(v_b);
        }

        c_m_n(m, n) = ck_tile::type_convert<CDataType>(acc_element_op(v_acc));
    };

    make_ParallelTensorFunctor(f_mn, M, N)(std::thread::hardware_concurrency());
}

template <typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          typename LayoutA,
          typename LayoutB,
          typename LayoutC>
__global__ void naive_gemm_kernel(ADataType* A,
                                  BDataType* B,
                                  CDataType* C,
                                  ck_tile::index_t M,
                                  ck_tile::index_t N,
                                  ck_tile::index_t K,
                                  ck_tile::index_t strideA,
                                  ck_tile::index_t strideB,
                                  ck_tile::index_t strideC)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = idx / N; // Compute row index
    int col = idx % N; // Compute column index

    if(row < M && col < N)
    {
        AccDataType acc = 0.0;
        for(int k = 0; k < K; ++k)
        {
            // Adjust indexing based on matrix layout
            int a_index = (std::is_same_v<LayoutA, tensor_layout::gemm::RowMajor>)
                              ? row * strideA + k
                              : k * strideA + row;
            int b_index = (std::is_same_v<LayoutB, tensor_layout::gemm::ColumnMajor>)
                              ? col * strideB + k
                              : k * strideB + col;
            acc += static_cast<AccDataType>(A[a_index]) * static_cast<AccDataType>(B[b_index]);
        }

        int c_index = (std::is_same_v<LayoutC, tensor_layout::gemm::RowMajor>)
                          ? row * strideC + col
                          : col * strideC + row;
        C[c_index]  = acc;
    }
}

template <typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          typename LayoutA,
          typename LayoutB,
          typename LayoutC>
void reference_gemm_gpu(DeviceMem& a_device,
                        DeviceMem& b_device,
                        DeviceMem& c_device,
                        index_t M,
                        index_t N,
                        index_t K,
                        index_t stride_a,
                        index_t stride_b,
                        index_t stride_c)
{

    ADataType* d_A;
    BDataType* d_B;
    CDataType* d_C;

    hipError_t errA = hipMalloc(&d_A, M * K * sizeof(ADataType));
    hipError_t errB = hipMalloc(&d_B, N * K * sizeof(BDataType));
    hipError_t errC = hipMalloc(&d_C, M * N * sizeof(CDataType));
    if(errA != hipSuccess)
    {
        std::cerr << "Error allocating device memory for A: " << hipGetErrorString(errA)
                  << std::endl;
        return; // Early exit on error
    }

    if(errB != hipSuccess)
    {
        std::cerr << "Error allocating device memory for B: " << hipGetErrorString(errB)
                  << std::endl;
        return; // Early exit on error
    }

    if(errC != hipSuccess)
    {
        std::cerr << "Error allocating device memory for C: " << hipGetErrorString(errC)
                  << std::endl;
        return; // Early exit on error
    }

    errA = hipMemcpy(
        d_A, a_device.GetDeviceBuffer(), M * K * sizeof(ADataType), hipMemcpyHostToDevice);
    if(errA != hipSuccess)
    {
        std::cerr << "Error copying A to device: " << hipGetErrorString(errA) << std::endl;
    }

    errB = hipMemcpy(
        d_B, b_device.GetDeviceBuffer(), N * K * sizeof(BDataType), hipMemcpyHostToDevice);
    if(errB != hipSuccess)
    {
        std::cerr << "Error copying B to device: " << hipGetErrorString(errB) << std::endl;
    }

    int totalElements      = M * N;
    int numThreadsPerBlock = 256; // Common choice for threads per block
    int numBlocks          = (totalElements + numThreadsPerBlock - 1) / numThreadsPerBlock;

    naive_gemm_kernel<ADataType, BDataType, AccDataType, CDataType, LayoutA, LayoutB, LayoutC>
        <<<numBlocks, numThreadsPerBlock>>>(d_A, d_B, d_C, M, N, K, stride_a, stride_b, stride_c);
    errC = hipMemcpy(
        c_device.GetDeviceBuffer(), d_C, M * N * sizeof(CDataType), hipMemcpyDeviceToHost);
    if(errC != hipSuccess)
    {
        std::cerr << "Error copying C to device: " << hipGetErrorString(errC) << std::endl;
    }

    errA = hipFree(d_A);
    if(errA != hipSuccess)
    {
        std::cerr << "Error free the A memory: " << hipGetErrorString(errA) << std::endl;
    }

    errB = hipFree(d_B);
    if(errB != hipSuccess)
    {
        std::cerr << "Error free the B memory: " << hipGetErrorString(errB) << std::endl;
    }

    errC = hipFree(d_C);
    if(errC != hipSuccess)
    {
        std::cerr << "Error free the C memory: " << hipGetErrorString(errC) << std::endl;
    }

    return;
}
// Sampled GPU reference for equal-size grouped GEMMs with packed A/B rows.
namespace grouped_gemm_reference {

__host__ __device__ inline uint16_t reference_fp16_rne(float value)
{
    const uint32_t bits     = ck_tile::bit_cast<uint32_t>(value);
    const uint16_t sign     = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const unsigned exponent = (bits >> 23) & 0xffu;
    const unsigned mantissa = bits & 0x7fffffu;
    if(exponent == 0xffu)
        return sign | 0x7c00u | (mantissa ? 0x200u | (mantissa >> 13) : 0u);
    const int e = static_cast<int>(exponent) - 127 + 15;
    if(e >= 31)
        return sign | 0x7c00u;
    if(e <= 0)
    {
        if(e < -10)
            return sign;
        const unsigned significand = mantissa | 0x800000u;
        const unsigned shift       = 14 - e;
        unsigned rounded           = significand >> shift;
        const unsigned discarded   = significand & ((1u << shift) - 1u);
        const unsigned halfway     = 1u << (shift - 1u);
        rounded += discarded > halfway || (discarded == halfway && (rounded & 1u));
        return sign | static_cast<uint16_t>(rounded);
    }
    const unsigned rounded = (mantissa + 0xfffu + ((mantissa >> 13) & 1u)) >> 13;
    return sign | static_cast<uint16_t>((static_cast<unsigned>(e) << 10) + rounded);
}

template <typename T>
__global__ void gpu_ref_w16a16_kernel(const T* a,
                                      const T* b,
                                      float* dref,
                                      size_t a_stride,
                                      size_t b_stride,
                                      size_t elements,
                                      size_t checks,
                                      int m,
                                      int n,
                                      int k,
                                      bool b_col)
{
    const size_t t = blockIdx.x;
    if(t >= checks)
        return;
    const size_t index =
        checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
    const size_t mn    = static_cast<size_t>(m) * n;
    const size_t group = index / mn;
    const size_t row   = (index / n) % m;
    const size_t col   = index % n;
    const T* ag        = a + group * a_stride + row * k;
    const T* bg        = b + group * b_stride;

    float partial = 0.0f;
    for(int kk = threadIdx.x; kk < k; kk += blockDim.x)
    {
        const float av = ck_tile::type_convert<float>(ag[kk]);
        const float bv = ck_tile::type_convert<float>(
            bg[b_col ? col * k + kk : static_cast<size_t>(kk) * n + col]);
        partial += av * bv;
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = partial;
    __syncthreads();
    for(unsigned s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if(threadIdx.x < s)
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if(threadIdx.x == 0)
        dref[t] = sdata[0];
}

template <typename T>
__global__ void gpu_check_w16a16_kernel(const uint16_t* c,
                                        const float* dref,
                                        unsigned int* d_fail,
                                        size_t elements,
                                        size_t checks,
                                        size_t c_stride,
                                        size_t guard,
                                        int m,
                                        int n)
{
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(t >= checks)
        return;
    const size_t index =
        checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
    const size_t mn    = static_cast<size_t>(m) * n;
    const size_t group = index / mn;
    const size_t row   = (index / n) % m;
    const size_t col   = index % n;
    const float sum    = dref[t];
    const float got    = ck_tile::type_convert<float>(
        ck_tile::bit_cast<T>(c[group * c_stride + guard + row * n + col]));
    const float tol = fmaxf(1e-2f, fabsf(sum) * 2e-2f);
    if(!(fabsf(got - sum) <= tol))
        atomicAdd(d_fail, 1u);
}

template <typename Output>
__global__ void gpu_ref_int8_kernel(const signed char* a,
                                    const signed char* b,
                                    const float* sa,
                                    const float* sb,
                                    uint16_t* dref,
                                    size_t a_stride,
                                    size_t b_stride,
                                    size_t sa_stride,
                                    size_t sb_stride,
                                    size_t elements,
                                    size_t checks,
                                    int m,
                                    int n,
                                    int k,
                                    bool b_col)
{
    const size_t t = blockIdx.x;
    if(t >= checks)
        return;
    const size_t index =
        checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
    const size_t mn    = static_cast<size_t>(m) * n;
    const size_t group = index / mn;
    const size_t row   = (index / n) % m;
    const size_t col   = index % n;
    const signed char* ag = a + group * a_stride + row * k;
    const signed char* bg = b + group * b_stride;

    int64_t partial = 0;
    for(int kk = threadIdx.x; kk < k; kk += blockDim.x)
    {
        partial += static_cast<int64_t>(ag[kk]) *
                   static_cast<int64_t>(bg[b_col ? col * k + kk : static_cast<size_t>(kk) * n + col]);
    }
    __shared__ int64_t sdata[256];
    sdata[threadIdx.x] = partial;
    __syncthreads();
    for(unsigned s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if(threadIdx.x < s)
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if(threadIdx.x == 0)
    {
        const float value = static_cast<float>(static_cast<int32_t>(sdata[0])) *
                            (sa[group * sa_stride + row] * sb[group * sb_stride + col]);
        if constexpr(std::is_same_v<Output, ck_tile::bf16_t>)
            dref[t] = ck_tile::bit_cast<uint16_t>(ck_tile::type_convert<Output>(value));
        else
            dref[t] = reference_fp16_rne(value);
    }
}

template <typename = void>
__global__ void gpu_check_int8_kernel(const uint16_t* c,
                                      const uint16_t* dref,
                                      unsigned int* d_fail,
                                      size_t elements,
                                      size_t checks,
                                      size_t c_stride,
                                      size_t guard,
                                      int m,
                                      int n)
{
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(t >= checks)
        return;
    const size_t index =
        checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
    const size_t mn    = static_cast<size_t>(m) * n;
    const size_t group = index / mn;
    const size_t row   = (index / n) % m;
    const size_t col   = index % n;
    if(c[group * c_stride + guard + row * n + col] != dref[t])
        atomicAdd(d_fail, 1u);
}

template <typename = void>
__global__ void gpu_redzone_kernel(uint16_t* c,
                                   unsigned int* d_rz_fail,
                                   int groups,
                                   size_t c_stride,
                                   size_t guard,
                                   size_t mn,
                                   uint16_t sentinel,
                                   bool reset_only)
{
    const int group = blockIdx.x;
    if(group >= groups || guard == 0)
        return;
    uint16_t* base = c + static_cast<size_t>(group) * c_stride;
    for(size_t i = threadIdx.x; i < guard; i += blockDim.x)
    {
        if(reset_only)
            base[i] = sentinel;
        else if(base[i] != sentinel)
            atomicAdd(d_rz_fail, 1u);
    }
    for(size_t i = guard + mn + threadIdx.x; i < c_stride; i += blockDim.x)
    {
        if(reset_only)
            base[i] = sentinel;
        else if(base[i] != sentinel)
            atomicAdd(d_rz_fail, 1u);
    }
}

} // namespace grouped_gemm_reference

} // namespace ck_tile
