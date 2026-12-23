// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Device side of benchmark_fp32.py. Only fixed-length, contiguous BHSD MHA is measured.
#include "fmha_fwd.hpp"
// Both standalone example headers define the same FmhaMasks helper.
#define FmhaMasks FmhaBwdMasks
#include "fmha_bwd.hpp"
#undef FmhaMasks
#include "ck_tile/host/device_memory.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void benchmark(int batch,
               int heads,
               int s,
               int d,
               bool causal,
               int warmup,
               int repeat,
               int rounds,
               const char* path,
               const std::string& precision)
{
    using ck_tile::DeviceMem;
    const auto mask         = causal ? mask_enum::mask_top_left : mask_enum::no_mask;
    const auto scale        = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d)));
    const int head_stride   = s * d;
    const int batch_stride  = heads * head_stride;
    const std::size_t rows  = static_cast<std::size_t>(batch) * heads * s;
    const std::size_t bytes = rows * d * sizeof(float);

    DeviceMem dq(bytes), dk(bytes), dv(bytes), dout(bytes);
    DeviceMem q(bytes), k(bytes), v(bytes), o(bytes);
    DeviceMem lse(rows * sizeof(float)), delta(rows * sizeof(float));
    std::vector<float> buffer(rows * d);
    for(auto* tensor : {&q, &k, &v, &dout})
    {
        if(!std::cin.read(reinterpret_cast<char*>(buffer.data()), bytes))
            throw std::runtime_error("Incomplete Q/K/V/dO input");
        tensor->ToDevice(buffer.data());
    }
    for(auto* tensor : {&dq, &dk, &dv, &delta})
        tensor->SetZero();

    fmha_fwd_traits traits{d,
                           d,
                           precision,
                           false,
                           true,
                           false,
                           mask,
                           bias_enum::no_bias,
                           true,
                           false,
                           quant_scale_enum::no_scale};
    fmha_fwd_args f{};
    f.q_ptr    = q.GetDeviceBuffer();
    f.k_ptr    = k.GetDeviceBuffer();
    f.v_ptr    = v.GetDeviceBuffer();
    f.o_ptr    = o.GetDeviceBuffer();
    f.lse_ptr  = lse.GetDeviceBuffer();
    f.batch    = batch;
    f.seqlen_q = f.seqlen_k = f.max_seqlen_q = s;
    f.hdim_q = f.hdim_v = d;
    f.nhead_q = f.nhead_k = heads;
    f.scale_s             = scale;
    f.stride_q = f.stride_k = f.stride_v = f.stride_o = d;
    f.nhead_stride_q = f.nhead_stride_k = f.nhead_stride_v = f.nhead_stride_o = head_stride;
    f.batch_stride_q = f.batch_stride_k = f.batch_stride_v = f.batch_stride_o = batch_stride;
    f.nhead_stride_lse                                                        = s;
    f.batch_stride_lse                                                        = heads * s;
    f.mask_type         = static_cast<int>(mask);
    f.window_size_left  = -1;
    f.window_size_right = 0;

    // Log the selected kernels once. BWD consumes the actual O and LSE from FWD.
    ck_tile::stream_config stream{};
    stream.log_level_ = 1;
    if(fmha_fwd(traits, f, stream) < 0)
        throw std::runtime_error("No matching " + precision + " forward kernel");
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    fmha_bwd_launcher launcher({s,
                                s,
                                batch,
                                s,
                                s,
                                d,
                                d,
                                heads,
                                heads,
                                precision,
                                false,
                                mask,
                                bias_enum::no_bias,
                                false,
                                false,
                                false,
                                false});
    DeviceMem workspace(launcher.workspace_size);
    // Fixed-length HCU FP32 and TF32 instances have no host metadata to stage.
    launcher.prepare_workspace_async(workspace.GetDeviceBuffer(), nullptr, nullptr, stream, {});
    fmha_bwd_args b{};
    b.q_ptr         = f.q_ptr;
    b.k_ptr         = f.k_ptr;
    b.v_ptr         = f.v_ptr;
    b.o_ptr         = f.o_ptr;
    b.lse_ptr       = f.lse_ptr;
    b.do_ptr        = dout.GetDeviceBuffer();
    b.d_ptr         = delta.GetDeviceBuffer();
    b.dq_ptr        = dq.GetDeviceBuffer();
    b.dk_ptr        = dk.GetDeviceBuffer();
    b.dv_ptr        = dv.GetDeviceBuffer();
    b.workspace_ptr = workspace.GetDeviceBuffer();
    b.batch         = batch;
    b.seqlen_q = b.seqlen_k = b.max_seqlen_q = b.max_seqlen_k = s;
    b.hdim_q = b.hdim_v = d;
    b.nhead_q = b.nhead_k = heads;
    b.scale               = scale;
    b.stride_q = b.stride_k = b.stride_v = b.stride_o = d;
    b.stride_do = b.stride_dq = b.stride_dk = b.stride_dv = d;
    b.nhead_stride_q = b.nhead_stride_k = b.nhead_stride_v = b.nhead_stride_o = head_stride;
    b.nhead_stride_do = b.nhead_stride_dq = b.nhead_stride_dk = b.nhead_stride_dv = head_stride;
    b.batch_stride_q = b.batch_stride_k = b.batch_stride_v = b.batch_stride_o = batch_stride;
    b.batch_stride_do = b.batch_stride_dq = b.batch_stride_dk = b.batch_stride_dv = batch_stride;
    b.nhead_stride_lsed                                                           = s;
    b.batch_stride_lsed                                                           = heads * s;
    b.mask_type                                                                   = f.mask_type;
    b.window_size_left  = f.window_size_left;
    b.window_size_right = f.window_size_right;
    b.p_undrop          = 1;
    if(launcher.run(b, stream) < 0)
        throw std::runtime_error("No matching " + precision + " backward kernel");
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    std::cout << '\n' << std::fixed << std::setprecision(9);
    stream.time_kernel_  = true;
    stream.log_level_    = 0;
    stream.cold_niters_  = warmup;
    stream.nrepeat_      = repeat;
    stream.is_gpu_timer_ = true;
    for(int i = 0; i < rounds; ++i)
    {
        const float fwd_ms = fmha_fwd(traits, f, stream);
        const float bwd_ms = launcher.run(b, stream);
        std::cout << "ck_sample_ms " << fwd_ms << " " << bwd_ms << '\n';
    }
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    for(auto* tensor : {&o, &lse, &dq, &dk, &dv})
    {
        tensor->FromDevice(buffer.data());
        output.write(reinterpret_cast<const char*>(buffer.data()), tensor->GetBufferSize());
    }
    output.close();
}

} // namespace

int main(int argc, char** argv)
try
{
    if(argc != 10 && argc != 11)
        throw std::invalid_argument("Expected B H S D causal warmup repeat rounds output_file [fp32|tf32]");
    const std::string precision = argc == 11 ? argv[10] : "fp32";
    if(precision != "fp32" && precision != "tf32")
        throw std::invalid_argument("Expected fp32 or tf32");
    const int batch = std::stoi(argv[1]), heads = std::stoi(argv[2]), s = std::stoi(argv[3]),
              d = std::stoi(argv[4]), causal = std::stoi(argv[5]), warmup = std::stoi(argv[6]),
              repeat = std::stoi(argv[7]), rounds = std::stoi(argv[8]);
    if(batch <= 0 || batch > 8 || heads <= 0 || heads > 32 || s <= 0 || s > 2048 ||
       (d != 64 && d != 128) || (causal != 0 && causal != 1) || warmup < 0 || repeat <= 0 ||
       rounds <= 0)
        throw std::invalid_argument("Invalid FMHA benchmark parameters");
    const auto arch = ck_tile::get_device_name();
    if(arch != "gfx936" && arch != "gfx938")
        throw std::runtime_error("This benchmark requires gfx936 or gfx938");
    benchmark(batch, heads, s, d, causal != 0, warmup, repeat, rounds, argv[9], precision);
    return 0;
}
catch(const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
