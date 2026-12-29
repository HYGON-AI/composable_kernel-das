// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Device side of benchmark_fp16_bf16.py. A process handles one packed MHA case per line.
#include "fmha_fwd.hpp"
// Both standalone example headers define the same FmhaMasks helper.
#define FmhaMasks FmhaBwdMasks
#include "fmha_bwd.hpp"
#undef FmhaMasks
#include "ck_tile/host/device_memory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

float median(std::vector<float>& times)
{
    std::sort(times.begin(), times.end());
    return (times[(times.size() - 1) / 2] + times[times.size() / 2]) * 0.5f;
}

// Exercise the public API with a full allocation even for invalid strides.
// An erroneous launch must not silently overwrite an adjacent randval row.
void check_dropout_args(const std::string& precision)
{
    using ck_tile::DeviceMem;
    constexpr int n = 4, d = 64, h = 2;
    const int starts[] = {0, n};
    DeviceMem offsets(sizeof(starts)), input(h * n * d * 2), output(input.GetBufferSize());
    DeviceMem lse(h * n * sizeof(float));
    offsets.ToDevice(starts);
    input.SetZero();
    std::array<uint8_t, 64> guard{}, observed{};
    guard.fill(0xad);
    DeviceMem random(guard.size());
    random.ToDevice(guard.data());

    fmha_fwd_traits traits{d, d, precision, true, true, false, mask_enum::no_mask,
                           bias_enum::no_bias, true, true, quant_scale_enum::no_scale};
    fmha_fwd_args f{};
    f.q_ptr = f.k_ptr = f.v_ptr = input.GetDeviceBuffer();
    f.o_ptr = output.GetDeviceBuffer();
    f.lse_ptr = lse.GetDeviceBuffer();
    f.seqstart_q_ptr = f.seqstart_k_ptr = offsets.GetDeviceBuffer();
    f.batch = f.nhead_q = f.nhead_k = f.num_head_q_total = 1;
    f.seqlen_q = f.seqlen_k = f.max_seqlen_q = f.max_seqlen_k = n;
    f.hdim_q = f.hdim_v = d;
    f.stride_q = f.stride_k = f.stride_v = f.stride_o = d;
    f.nhead_stride_q = f.nhead_stride_k = f.nhead_stride_v = f.nhead_stride_o = n * d;
    f.nhead_stride_lse = n;
    f.scale_s = 0.125f;
    f.p_drop = 0.22f;
    f.s_randval = true;
    f.rand_val_ptr = static_cast<uint8_t*>(random.GetDeviceBuffer()) + 16;
    f.stride_randval = n;
    f.nhead_stride_randval = n * n;
    const auto reject = [&](fmha_fwd_args a, const char* name) {
        const auto status = fmha_fwd(traits, a, {});
        random.FromDevice(observed.data());
        if(!(status < 0) || observed != guard)
            throw std::runtime_error(precision + ": failed dropout guard: " + name);
    };
    auto bad = f;
    bad.stride_randval = 1;
    reject(bad, "overlapping rows");
    bad.seqlen_q_ptr = static_cast<const int*>(f.seqstart_q_ptr) + 1;
    reject(bad, "overlapping rows with padding");
    bad = f;
    bad.nhead_q = bad.nhead_k = bad.num_head_q_total = h;
    bad.nhead_stride_randval = n * n - 1;
    reject(bad, "overlapping heads");
    bad = f;
    bad.rand_val_ptr = nullptr;
    reject(bad, "missing output");
    bad = f;
    bad.s_randval = false;
    bad.drop_seed_offset = std::pair<const void*, const void*>{nullptr, input.GetDeviceBuffer()};
    reject(bad, "missing device seed");
    bad.drop_seed_offset = std::pair<const void*, const void*>{input.GetDeviceBuffer(), nullptr};
    reject(bad, "missing device offset");
    bad = f;
    bad.s_randval = false;
    for(float p : {-0.1f, 0.f, 1.f, std::numeric_limits<float>::quiet_NaN()})
    {
        bad.p_drop = p;
        reject(bad, "invalid probability or disabled dropout");
    }
    traits.has_dropout = false;
    bad.p_drop = f.p_drop;
    reject(bad, "trait mismatch");

    // Neither no-dropout nor replay without storage may bypass Group checks.
    for(bool enabled : {false, true})
    {
        traits.has_dropout = enabled;
        auto base = f;
        base.p_drop = enabled ? f.p_drop : 0.f;
        base.s_randval = false;
        base.rand_val_ptr = nullptr;
        base.stride_randval = base.nhead_stride_randval = 0;
        bad = base;
        bad.seqstart_q_ptr = nullptr;
        reject(bad, "missing query offsets");
        bad = base;
        bad.seqstart_k_ptr = nullptr;
        reject(bad, "missing key offsets");
        bad = base;
        bad.batch = 0;
        reject(bad, "zero batch");
        bad = base;
        bad.nhead_q = 0;
        reject(bad, "zero query heads");
        bad = base;
        bad.nhead_k = 0;
        reject(bad, "zero key heads");
        bad.nhead_k = h;
        reject(bad, "non-integral head ratio");
    }

    // Compare both legal layouts. Also check the untouched prefix and suffix.
    traits.has_dropout = true;
    f.nhead_q = f.nhead_k = f.num_head_q_total = h;
    if(fmha_fwd(traits, f, {}) < 0)
        throw std::runtime_error(precision + ": rejected contiguous randval");
    random.FromDevice(observed.data());
    auto expected = guard;
    for(int i = 0; i < n; ++i)
        for(int j = 0; j < h; ++j)
            std::copy_n(observed.begin() + 16 + (j * n + i) * n, n,
                        expected.begin() + 16 + (i * h + j) * n);
    random.ToDevice(guard.data());
    f.stride_randval = h * n;
    f.nhead_stride_randval = n;
    if(fmha_fwd(traits, f, {}) < 0)
        throw std::runtime_error(precision + ": rejected interleaved randval");
    random.FromDevice(observed.data());
    if(observed != expected || observed == guard)
        throw std::runtime_error(precision + ": incorrect interleaved randval output");
}

void benchmark(const std::string& line, bool group, bool logical_lengths)
{
    using ck_tile::DeviceMem;
    std::istringstream request(line);
    std::string precision, lengths, input_path, output_path;
    int heads, d, causal, warmup, repeat, rounds;
    float p_drop;
    std::uint64_t seed = 142, offset = 17;
    if(!(request >> precision >> heads >> d >> causal >> p_drop >> warmup >> repeat >> rounds >> lengths >>
         std::quoted(input_path) >> std::quoted(output_path)) ||
       (precision != "fp16" && precision != "bf16") ||
       heads <= 0 || heads > 32 || (d != 64 && d != 128) || (causal != 0 && causal != 1) ||
       !(p_drop >= 0 && p_drop < 1) || warmup < 0 || repeat <= 0 || rounds <= 0)
        throw std::invalid_argument("Invalid packed FMHA benchmark request");
    // Numerical regressions can override both Philox inputs without changing the timed suite.
    if(!(request >> std::ws).eof() &&
       (!(request >> seed >> offset) || !(request >> std::ws).eof()))
        throw std::invalid_argument("Expected a dropout seed and offset");
    const bool dropout = p_drop > 0;
    if(dropout && (CK_TILE_FMHA_FWD_RECEIPT != 4 || CK_TILE_FMHA_BWD_RECEIPT != 4))
        throw std::invalid_argument("Build both directions with receipt 4 for dropout replay");

    std::istringstream sizes(lengths);
    std::vector<int> starts{0};
    int longest = 0;
    for(;;)
    {
        int length;
        if(!(sizes >> length) || length <= 0 || length > 2048 || starts.size() > 8)
            throw std::invalid_argument("Expected 1-8 sequence lengths in [1, 2048]");
        starts.push_back(starts.back() + length);
        longest = std::max(longest, length);
        if(sizes.eof())
            break;
        if(sizes.get() != ',')
            throw std::invalid_argument("Expected comma-separated sequence lengths");
    }

    const int batch        = static_cast<int>(starts.size()) - 1;
    // A single sequence has the same storage layout in Batch and Group.
    if(!group && (batch != 1 || dropout))
        throw std::invalid_argument("--batch expects one sequence without dropout");
    const int total        = starts.back();
    const int head_stride  = total * d;
    const auto mask        = causal ? mask_enum::mask_top_left : mask_enum::no_mask;
    const auto scale       = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d)));
    const std::size_t rows = static_cast<std::size_t>(heads) * total;
    // FP16 and BF16 both use 16-bit storage. O/dQ/dK/dV are [H,T,D], LSE and D are [H,T].
    const std::size_t bytes = rows * d * sizeof(std::uint16_t);
    DeviceMem q(bytes), k(bytes), v(bytes), o(bytes), dout(bytes), dq(bytes), dk(bytes), dv(bytes);
    DeviceMem lse(rows * sizeof(float)), delta(rows * sizeof(float));
    DeviceMem offsets(starts.size() * sizeof(int));
    offsets.ToDevice(starts.data());
    const auto* seqstart = group ? static_cast<const int*>(offsets.GetDeviceBuffer()) : nullptr;

    std::vector<char> buffer(bytes);
    std::ifstream input(input_path, std::ios::binary);
    for(auto* tensor : {&q, &k, &v, &dout})
    {
        if(!input.read(buffer.data(), bytes))
            throw std::runtime_error("Incomplete Q/K/V/dO input");
        tensor->ToDevice(buffer.data());
    }
    if(input.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("Unexpected trailing Q/K/V/dO bytes");

    fmha_fwd_traits traits{d,
                           d,
                           precision,
                           group,
                           true,
                           false,
                           mask,
                           bias_enum::no_bias,
                           true,
                           dropout,
                           quant_scale_enum::no_scale};
    fmha_fwd_args f{};
    f.q_ptr = q.GetDeviceBuffer();
    f.k_ptr = k.GetDeviceBuffer();
    f.v_ptr = v.GetDeviceBuffer();
    f.o_ptr = o.GetDeviceBuffer();
    f.lse_ptr = lse.GetDeviceBuffer();
    f.seqstart_q_ptr = f.seqstart_k_ptr = seqstart;
    // Explicit logical lengths select the general Group path with the same
    // inputs and physical offsets as the packed fast path.
    if(logical_lengths)
        f.cu_seqlen_q_ptr = f.cu_seqlen_k_ptr = seqstart;
    f.batch = batch;
    f.seqlen_q = f.seqlen_k = total;
    f.max_seqlen_q = f.max_seqlen_k = longest;
    f.hdim_q = f.hdim_v = d;
    f.nhead_q = f.nhead_k = f.num_head_q_total = heads;
    f.scale_s = scale;
    f.stride_q = f.stride_k = f.stride_v = f.stride_o = d;
    f.nhead_stride_q = f.nhead_stride_k = f.nhead_stride_v = f.nhead_stride_o = head_stride;
    f.nhead_stride_lse = total;
    f.mask_type = static_cast<int>(mask);
    f.window_size_left = -1;
    f.window_size_right = 0;
    f.p_drop = p_drop;
    f.drop_seed_offset = std::make_pair(seed, offset);

    fmha_bwd_launcher launcher({total,
                                total,
                                batch,
                                longest,
                                longest,
                                d,
                                d,
                                heads,
                                heads,
                                precision,
                                group,
                                mask,
                                bias_enum::no_bias,
                                false,
                                dropout,
                                false,
                                false});
    DeviceMem workspace(launcher.workspace_size);
    fmha_bwd_args b{};
    b.q_ptr = f.q_ptr;
    b.k_ptr = f.k_ptr;
    b.v_ptr = f.v_ptr;
    b.o_ptr = f.o_ptr;
    b.lse_ptr = f.lse_ptr;
    b.do_ptr = dout.GetDeviceBuffer();
    b.d_ptr = delta.GetDeviceBuffer();
    b.dq_ptr = dq.GetDeviceBuffer();
    b.dk_ptr = dk.GetDeviceBuffer();
    b.dv_ptr = dv.GetDeviceBuffer();
    b.workspace_ptr = workspace.GetDeviceBuffer();
    b.seqstart_q_ptr = b.seqstart_k_ptr = seqstart;
    b.cu_seqlen_q_ptr = f.cu_seqlen_q_ptr;
    b.cu_seqlen_k_ptr = f.cu_seqlen_k_ptr;
    b.batch = batch;
    b.seqlen_q = b.seqlen_k = total;
    b.max_seqlen_q = b.max_seqlen_k = longest;
    b.hdim_q = b.hdim_v = d;
    b.nhead_q = b.nhead_k = heads;
    b.scale = scale;
    b.stride_q = b.stride_k = b.stride_v = b.stride_o = d;
    b.stride_do = b.stride_dq = b.stride_dk = b.stride_dv = d;
    b.nhead_stride_q = b.nhead_stride_k = b.nhead_stride_v = b.nhead_stride_o = head_stride;
    b.nhead_stride_do = b.nhead_stride_dq = b.nhead_stride_dk = b.nhead_stride_dv = head_stride;
    b.nhead_stride_lsed = total;
    b.mask_type = f.mask_type;
    b.window_size_left = f.window_size_left;
    b.window_size_right = f.window_size_right;
    b.p_drop = p_drop;
    b.p_undrop = 1.f - p_drop;
    b.drop_seed_offset = f.drop_seed_offset;

    // Each timed backward iteration must reset dQ even when the workspace is reused.
    // Backward consumes the actual O and LSE from the preceding forward pass.
    const ck_tile::stream_config stream{nullptr, true, 0, warmup, repeat, true};
    launcher.prepare_workspace_async(b.workspace_ptr, seqstart, seqstart, stream, {});
    std::vector<float> forward_times, backward_times;
    for(int i = 0; i < rounds; ++i)
    {
        const float fwd_ms = fmha_fwd(traits, f, stream);
        if(!(fwd_ms > 0))
            throw std::runtime_error("No valid " + precision + " forward timing");
        const float bwd_ms = launcher.run(b, stream);
        if(!(bwd_ms > 0))
            throw std::runtime_error("No valid " + precision + " backward timing");
        forward_times.push_back(fwd_ms);
        backward_times.push_back(bwd_ms);
    }

    std::ofstream output(output_path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    for(auto* tensor : {&o, &dq, &dk, &dv, &lse})
    {
        tensor->FromDevice(buffer.data());
        output.write(buffer.data(), tensor->GetBufferSize());
    }
    if(dropout)
    {
        // Only the untimed reference pass exports the mask. The timed kernels
        // use identical Philox inputs and never allocate or read this buffer.
        DeviceMem random(rows * longest);
        random.SetZero();
        f.rand_val_ptr = random.GetDeviceBuffer();
        f.s_randval = true;
        f.stride_randval = longest;
        f.nhead_stride_randval = total * longest;
        if(fmha_fwd(traits, f, ck_tile::stream_config{}) < 0)
            throw std::runtime_error("No forward kernel for dropout validation");
        buffer.resize(random.GetBufferSize());
        random.FromDevice(buffer.data());
        output.write(buffer.data(), buffer.size());
    }
    output.close();
    std::cout << "RESULT " << std::fixed << std::setprecision(9) << median(forward_times) << ' '
              << median(backward_times) << std::endl;
}

} // namespace

int main(int argc, char** argv)
try
{
    const auto arch = ck_tile::get_device_name();
    if(arch != "gfx936" && arch != "gfx938")
        throw std::runtime_error("This benchmark requires gfx936 or gfx938");
    if(argc == 2 && std::string(argv[1]) == "--check-dropout-args")
    {
        check_dropout_args("fp16");
        check_dropout_args("bf16");
        std::cout << "PASS dropout arguments" << std::endl;
        return 0;
    }
    const bool batch = argc == 2 && std::string(argv[1]) == "--batch";
    const bool logical_lengths = argc == 2 && std::string(argv[1]) == "--logical-lengths";
    if(argc != 1 && !batch && !logical_lengths)
        throw std::invalid_argument(
            "Expected no arguments, --batch, --logical-lengths or --check-dropout-args");
    std::cout << "CK " << arch << " fwd_receipt=" << CK_TILE_FMHA_FWD_RECEIPT
              << " bwd_receipt=" << CK_TILE_FMHA_BWD_RECEIPT << std::endl;
    std::string line;
    while(std::getline(std::cin, line))
        benchmark(line, !batch, logical_lengths);
    return 0;
}
catch(const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
