// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
// Modified by Hygon Information Technology Co., Ltd.

#pragma once

#include "ck_tile/host.hpp"
#include "fmha_bwd.hpp"
#include "utils.hpp"
#include "ck_tile/utility/json_dump.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

enum class bwd_result
{
    success,
    failure,
    invalid_args,
    no_instance,
};

// different threshold for different dtype
template <typename DataTypeConfig>
auto get_elimit(ck_tile::index_t /*hdim_q*/, ck_tile::index_t /*hdim_v*/)
{
    double rtol = 1e-2;
    double atol = 1e-2;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaBwdFp32>(ck_tile::index_t /*hdim_q*/, ck_tile::index_t /*hdim_v*/)
{
    double rtol = 1e-4;
    double atol = 1e-4;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaBwdBf16>(ck_tile::index_t hdim_q, ck_tile::index_t hdim_v)
{
    double rtol = 1e-2;
    double atol = 1e-2;
    if(hdim_q > 128 && hdim_v > 128) // 3.2 for RTZ/1.5 for RTN
    {
        rtol = 3.2e-2;
        atol = 3.2e-2;
    }
    return ck_tile::make_tuple(rtol, atol);
}

template <typename DataTypeConfig>
bwd_result fmha_bwd_run(mode_enum mode,
                        ck_tile::index_t batch,
                        ck_tile::index_t nhead,
                        ck_tile::index_t nhead_k,
                        std::vector<ck_tile::index_t> seqlen_qs,
                        std::vector<ck_tile::index_t> seqlen_ks,
                        std::vector<ck_tile::index_t> seqlen_qpads,
                        std::vector<ck_tile::index_t> seqlen_kpads,
                        ck_tile::index_t hdim_q,
                        ck_tile::index_t hdim_v,
                        bool i_perm,
                        bool o_perm,
                        float scale,
                        std::string bias_str,
                        bool use_dbias,
                        float p_drop,
                        uint64_t drop_seed,
                        uint64_t drop_offset,
                        bool drop_prefs,
                        std::string mask_str,
                        bool sink_grad, // if true, compute and validate sink gradient
                        bool deterministic,
                        std::string init_method,
                        uint32_t seed,
                        int do_validation,
                        const ck_tile::stream_config& stream_config,
                        std::optional<std::string> json = std::nullopt,
                        std::string sink_regime = "sensitive",
                        std::optional<bool> store_randval = std::nullopt,
                        bool use_tf32 = false)
{
    // TF32 changes GEMM operands only. Storage and accumulators stay FP32.
    constexpr bool is_fp32 = std::is_same_v<DataTypeConfig, FmhaBwdFp32>;
    if(use_tf32 && !is_fp32)
        return bwd_result::invalid_args;
    if(sink_grad && !is_fp32)
    {
        std::cerr << "Sink gradients are only supported for FP32/TF32 backward.\n";
        return bwd_result::invalid_args;
    }
    const std::string data_type = [&]() {
        if constexpr(std::is_same_v<DataTypeConfig, FmhaBwdFp32>)
            return use_tf32 ? "tf32" : "fp32";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaBwdFp16>)
            return "fp16";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaBwdBf16>)
            return "bf16";
        else
            static_assert(false);
    }();

    if(nhead_k < 0)
        nhead_k = nhead;
    if(nhead <= 0 || nhead_k <= 0 || nhead % nhead_k != 0)
    {
        std::cerr << "nhead:" << nhead << " must be multiple of nhead_k:" << nhead_k << std::endl;
        return bwd_result::invalid_args;
    }

    std::mt19937 random_engine(seed != 0 ? seed : std::random_device{}());
    auto next_seed = [&random_engine]() { return static_cast<unsigned int>(random_engine()); };

    if(hdim_v < 0)
        hdim_v = hdim_q;

    if(batch <= 0 || hdim_q <= 0 || hdim_v <= 0)
    {
        std::cerr << "Batch size and head dimensions must be positive\n";
        return bwd_result::invalid_args;
    }

    if(scale == .0f)
        scale = 1.0 / ck_tile::sqrt(static_cast<float>(hdim_q));

    bias_info bias = bias_info::decode(bias_str);

    if(use_dbias && bias.type != bias_enum::elementwise_bias)
    {
        std::cerr << "dbias only exists when bias type is elementwise" << std::endl;
        return bwd_result::invalid_args;
    }

    std::tie(seqlen_qs, seqlen_ks, seqlen_qpads, seqlen_kpads) = generate_missing_seqlens(
        mode, batch, seqlen_qs, seqlen_ks, seqlen_qpads, seqlen_kpads, 0, false, random_engine);

    bool use_qpadding =
        mode == mode_enum::group && (!seqlen_qpads.empty() && seqlen_qpads[0] != -1);
    bool use_kpadding =
        mode == mode_enum::group && (!seqlen_kpads.empty() && seqlen_kpads[0] != -1);
    for(int b = 0; b < batch; ++b)
    {
        if(seqlen_qs[b] < 0 || seqlen_ks[b] < 0 ||
           (use_qpadding && seqlen_qpads[b] < seqlen_qs[b]) ||
           (use_kpadding && seqlen_kpads[b] < seqlen_ks[b]))
        {
            std::cerr << "Logical lengths must be nonnegative and fit the padded sequence\n";
            return bwd_result::invalid_args;
        }
    }

#if 0
    std::cout << "use_qpadding: " << use_qpadding << std::endl;
    std::cout << "use_kpadding: " << use_kpadding << std::endl;
    std::cout << "seqlen_qs: " << seqlen_qs << std::endl;
    std::cout << "seqlen_ks: " << seqlen_ks << std::endl;
    if (use_qpadding) {
        std::cout << "seqlen_qpads: " << seqlen_qpads << std::endl;
    }
    if (use_kpadding) {
        std::cout << "seqlen_kpads: " << seqlen_kpads << std::endl;
    }
#endif

    mask_info mask = mask_info::decode(mask_str, seqlen_qs[0], seqlen_ks[0]);

    if(!(p_drop >= 0.0f && p_drop < 1.0f))
    {
        std::cerr << "p_drop must be in [0, 1)" << std::endl;
        return bwd_result::invalid_args;
    }
    float p_undrop = 1.0 - p_drop;
    uint8_t p_undrop_in_uint8_t =
        uint8_t(std::floor(p_undrop * std::numeric_limits<uint8_t>::max()));
    float rp_undrop = 1.0 / p_undrop;

    const auto arch = ck_tile::get_hcu_target_enum();
    const bool replay_hcu = arch == ck_tile::hcu_target_enum::gfx936 ||
                            arch == ck_tile::hcu_target_enum::gfx938;
    const bool hcu_half = !is_fp32 && replay_hcu;
    const auto seqstart_q_host =
        (use_qpadding ? to_seqstarts(seqlen_qpads) : to_seqstarts(seqlen_qs));
    const auto seqstart_k_host =
        (use_kpadding ? to_seqstarts(seqlen_kpads) : to_seqstarts(seqlen_ks));

    using TypeConfig = FmhaBwdTypeConfig<DataTypeConfig>;

    using QDataType             = typename TypeConfig::QDataType;
    using KDataType             = typename TypeConfig::KDataType;
    using VDataType             = typename TypeConfig::VDataType;
    using GemmDataType          = typename TypeConfig::GemmDataType;
    using BiasDataType          = typename TypeConfig::BiasDataType;
    using LSEDataType           = typename TypeConfig::LSEDataType;
    using AccDataType           = typename TypeConfig::AccDataType;
    using DDataType             = typename TypeConfig::DDataType;
    using RandValOutputDataType = typename TypeConfig::RandValOutputDataType;
    using ODataType             = typename TypeConfig::ODataType;
    using OGradDataType         = typename TypeConfig::OGradDataType;
    using QGradDataType         = typename TypeConfig::QGradDataType;
    using KGradDataType         = typename TypeConfig::KGradDataType;
    using VGradDataType         = typename TypeConfig::VGradDataType;
    using BiasGradDataType      = typename TypeConfig::BiasGradDataType;

    // accumulation numbers for performance evaluation
    std::size_t flop = 0, num_byte = 0;
    auto max_seqlen_q =
        std::numeric_limits<int32_t>::min(); // we will use max seqlen to decide grid size
    auto max_seqlen_k =
        std::numeric_limits<int32_t>::min(); // we will use max seqlen to decide grid size
    {
        for(ck_tile::index_t wb = 0; wb < batch; ++wb)
        {
            // When padding is enabled, use logical lengths for flop/bandwidth calculation
            const int32_t real_seqlen_q =
                use_qpadding ? seqlen_qs[wb] : (seqstart_q_host[wb + 1] - seqstart_q_host[wb]);
            const int32_t real_seqlen_k =
                use_kpadding ? seqlen_ks[wb] : (seqstart_k_host[wb + 1] - seqstart_k_host[wb]);

            if(max_seqlen_q < real_seqlen_q)
            {
                max_seqlen_q = real_seqlen_q;
            }

            if(max_seqlen_k < real_seqlen_k)
            {
                max_seqlen_k = real_seqlen_k;
            }

            flop += nhead * (static_cast<std::size_t>(3) * static_cast<std::size_t>(2) *
                                 real_seqlen_q * real_seqlen_k * hdim_q + // Q@K^T, dS^T@Q, dS@K
                             static_cast<std::size_t>(2) * static_cast<std::size_t>(2) *
                                 real_seqlen_q * real_seqlen_k * hdim_v); // dO@V^T, P^T@dO

            num_byte += nhead * (sizeof(QDataType) * real_seqlen_q * hdim_q +
                                 sizeof(KDataType) * real_seqlen_k * hdim_q +
                                 sizeof(VDataType) * real_seqlen_k * hdim_v +
                                 sizeof(ODataType) * real_seqlen_q * hdim_v +
                                 sizeof(OGradDataType) * real_seqlen_q * hdim_v +
                                 sizeof(QGradDataType) * real_seqlen_q * hdim_q +
                                 sizeof(KGradDataType) * real_seqlen_k * hdim_q +
                                 sizeof(VGradDataType) * real_seqlen_k * hdim_v +
                                 sizeof(LSEDataType) * real_seqlen_q);
        }
    }

    auto get_lengths = [&](bool permute,
                           ck_tile::index_t b /*batch*/,
                           ck_tile::index_t h /*nhead*/,
                           ck_tile::index_t s /*seqlen*/,
                           ck_tile::index_t d /*hdim*/) {
        if(permute)
            return std::array<ck_tile::index_t, 4>{b, h, s, d};
        else
            return std::array<ck_tile::index_t, 4>{b, s, h, d};
    };

    // host memory for storing all the tensor elements
    const ck_tile::index_t shape_batch = (mode == mode_enum::batch ? batch : 1);
    const ck_tile::index_t shape_seqlen_q =
        (mode == mode_enum::batch ? seqlen_qs[0] : seqstart_q_host.back());
    const ck_tile::index_t shape_seqlen_k =
        (mode == mode_enum::batch ? seqlen_ks[0] : seqstart_k_host.back());

    const auto t0_launcher = std::chrono::high_resolution_clock::now();
    fmha_bwd_traits traits{
        shape_seqlen_q,
        shape_seqlen_k,
        batch,
        max_seqlen_q,
        max_seqlen_k,
        hdim_q,
        hdim_v,
        nhead,
        nhead_k,
        data_type,
        mode == mode_enum::group,
        mask.type,
        bias.type,
        use_dbias,
        p_drop > 0.0f,
        p_drop > 0.0f && do_validation && store_randval.value_or(true),
        deterministic,
        sink_grad,
    };

    // Probe the generated instances. Some builds only provide replay without
    // storing random bytes. Honor an explicit request for a particular policy.
    using Policy = fmha_bwd_launcher::dropout_policy;
    std::optional<fmha_bwd_launcher> selected(std::in_place, traits);
    if(traits.is_store_randval && selected->dropout() == Policy::none)
    {
        if(store_randval.has_value())
        {
            std::cerr << "No matching backward instance stores random bytes. Try -s_randval=0.\n";
            return bwd_result::no_instance;
        }
        traits.is_store_randval = false;
        selected.emplace(traits);
    }
    auto& launcher          = *selected;
    const bool s_randval    = traits.is_store_randval;
    const auto threshold = replay_hcu ? ck_tile::DropoutThreshold::make(p_undrop)
                                      : ck_tile::DropoutThreshold{};
    const bool load_randval = launcher.dropout() == Policy::load;
    const bool need_randval = s_randval || load_randval;
    const auto randval_strides =
        get_randval_strides(need_randval, shape_batch, nhead, shape_seqlen_q, max_seqlen_k);
    if(!randval_strides)
    {
        std::cerr << "Randval strides exceed the 32-bit index range\n";
        return bwd_result::invalid_args;
    }
    const auto t1_launcher = std::chrono::high_resolution_clock::now();
    const double launcher_ctor_ms =
        std::chrono::duration<double, std::milli>(t1_launcher - t0_launcher).count();

    ck_tile::HostTensor<QDataType> q_host(
        get_lengths(i_perm, shape_batch, nhead, shape_seqlen_q, hdim_q));
    ck_tile::HostTensor<KDataType> k_host(
        get_lengths(i_perm, shape_batch, nhead_k, shape_seqlen_k, hdim_q));
    ck_tile::HostTensor<VDataType> v_host(
        get_lengths(i_perm, shape_batch, nhead_k, shape_seqlen_k, hdim_v));
    const ck_tile::index_t bias_heads =
        bias.type == bias_enum::elementwise_bias && bias.rank_info > 0 ? nhead : 1;
    const ck_tile::index_t bias_batch =
        bias.type == bias_enum::elementwise_bias && bias.rank_info == 2 ? shape_batch : 1;
    ck_tile::HostTensor<BiasDataType> bias_host(
        bias.type == bias_enum::elementwise_bias
            ? get_lengths(i_perm, bias_batch, bias_heads, shape_seqlen_q, max_seqlen_k)
            : std::array<ck_tile::index_t, 4>{1, 1, 1, 1} /* dummy shape for simplifying code */);
    ck_tile::HostTensor<AccDataType> alibi_slope_host(
        bias.type == bias_enum::alibi
            ? (bias.rank_info == 0 ? std::array<ck_tile::index_t, 2>{1, nhead}
                                   : std::array<ck_tile::index_t, 2>{batch, nhead})
            : std::array<ck_tile::index_t, 2>{1, 1});
    ck_tile::HostTensor<ODataType> o_host(
        get_lengths(o_perm, shape_batch, nhead, shape_seqlen_q, hdim_v));
    ck_tile::HostTensor<LSEDataType> lse_host(
        std::array<ck_tile::index_t, 3>{shape_batch, nhead, shape_seqlen_q});
    // Match FWD: one logit per query head, shared across all sequences.
    ck_tile::HostTensor<LSEDataType> sink_host({sink_grad ? nhead : 1});
    if(sink_grad)
    {
        if(sink_regime != "sensitive" && sink_regime != "neutral" && sink_regime != "saturated")
        {
            std::cerr << "Expected -sink_regime=sensitive, neutral or saturated\n";
            return bwd_result::invalid_args;
        }
        const bool saturated = sink_regime == "saturated";
        std::uniform_real_distribution<float> sink_dist(saturated ? 30.f : -1.f,
                                                        saturated ? 60.f : 1.f);
        for(int h = 0; h < nhead; ++h)
            sink_host(h) = sink_regime == "neutral" && h % 2 == 0
                               ? -std::numeric_limits<LSEDataType>::infinity()
                               : sink_dist(random_engine);
    }
    ck_tile::HostTensor<DDataType> d_host(
        std::array<ck_tile::index_t, 3>{shape_batch, nhead, shape_seqlen_q});
    ck_tile::HostTensor<RandValOutputDataType> randval_host(
        need_randval ? get_lengths(true, shape_batch, nhead, shape_seqlen_q, max_seqlen_k)
                     : std::array<ck_tile::index_t, 4>{1, 1, 1, 1});
    const char* debug_dump_env = std::getenv("CK_TILE_FMHA_BWD_DEBUG_DUMP");
    const ck_tile::index_t debug_dump_mode = [&]() {
        if(debug_dump_env == nullptr) return 0;
        if(std::strcmp(debug_dump_env, "p") == 0) return 1;
        if(std::strcmp(debug_dump_env, "ds") == 0) return 2;
        if(std::strcmp(debug_dump_env, "s") == 0) return 3;
        if(std::strcmp(debug_dump_env, "dp") == 0) return 4;
        if(std::strcmp(debug_dump_env, "do") == 0) return 5;
        if(std::strcmp(debug_dump_env, "v") == 0) return 6;
        if(std::strcmp(debug_dump_env, "dpout") == 0) return 7;
        if(std::strcmp(debug_dump_env, "pout") == 0) return 8;
        if(std::strcmp(debug_dump_env, "dsout") == 0) return 9;
        if(std::strcmp(debug_dump_env, "dout") == 0) return 10;
        if(std::strcmp(debug_dump_env, "poutq") == 0) return 11;
        if(std::strcmp(debug_dump_env, "dsoutq") == 0) return 12;
        if(std::strcmp(debug_dump_env, "sout") == 0) return 13;
        if(std::strcmp(debug_dump_env, "q") == 0) return 14;
        if(std::strcmp(debug_dump_env, "k") == 0) return 15;
        if(std::strcmp(debug_dump_env, "pt") == 0) return 16;
        if(std::strcmp(debug_dump_env, "dst") == 0) return 17;
        if(std::strcmp(debug_dump_env, "dvacc") == 0) return 18;
        if(std::strcmp(debug_dump_env, "dkacc") == 0) return 19;
        if(std::strcmp(debug_dump_env, "dqacc") == 0) return 20;
        if(std::strcmp(debug_dump_env, "dvout") == 0) return 21;
        if(std::strcmp(debug_dump_env, "dkout") == 0) return 22;
        if(std::strcmp(debug_dump_env, "dqout") == 0) return 23;
        return 0;
    }();
    // The diagnostic buffer has shape [Q,K]. K/V and transpose dumps use
    // key indices on its first axis, including in the CPU comparison.
    const bool key_rows = debug_dump_mode == 6 || (debug_dump_mode >= 15 && debug_dump_mode <= 19) ||
                          debug_dump_mode == 21 || debug_dump_mode == 22;
    if(key_rows && seqlen_qs != seqlen_ks)
    {
        std::cerr << "K/V and transpose dumps require equal Q and K lengths per sequence.\n";
        return bwd_result::invalid_args;
    }
    ck_tile::HostTensor<QGradDataType> dq_host(
        get_lengths(i_perm, shape_batch, nhead, shape_seqlen_q, hdim_q));
    ck_tile::HostTensor<KGradDataType> dk_host(
        get_lengths(i_perm, shape_batch, nhead, shape_seqlen_k, hdim_q));
    ck_tile::HostTensor<VGradDataType> dv_host(
        get_lengths(i_perm, shape_batch, nhead, shape_seqlen_k, hdim_v));
    ck_tile::HostTensor<OGradDataType> do_host(
        get_lengths(o_perm, shape_batch, nhead, shape_seqlen_q, hdim_v));
    const bool need_dbias = use_dbias || debug_dump_mode != 0;
    const auto dbias_strides = get_randval_strides(
        need_dbias, shape_batch, nhead, shape_seqlen_q, max_seqlen_k, i_perm ? 1 : nhead);
    if(!dbias_strides)
    {
        std::cerr << "dBias or diagnostic strides exceed the 32-bit index range\n";
        return bwd_result::invalid_args;
    }
    ck_tile::HostTensor<BiasGradDataType> dbias_host(
        need_dbias
            ? get_lengths(i_perm, shape_batch, nhead, shape_seqlen_q, max_seqlen_k)
            : std::array<ck_tile::index_t, 4>{1, 1, 1, 1} /* dummy shape for simplifying code */);
    ck_tile::HostTensor<LSEDataType> d_sink_host(sink_grad ? std::array<ck_tile::index_t, 1>{nhead}
                                                           : std::array<ck_tile::index_t, 1>{0});
    if(sink_grad)
    {
        d_sink_host.ForEach([&](auto& self, auto i) { self(i) = 0; });
    }

    if(init_method == "ui" || init_method == "0")
    {
        ck_tile::FillUniformDistributionIntegerValue<QDataType>{-2.f, 2.f, next_seed()}(q_host);
        ck_tile::FillUniformDistributionIntegerValue<KDataType>{-2.f, 2.f, next_seed()}(k_host);
        ck_tile::FillUniformDistributionIntegerValue<VDataType>{-2.f, 2.f, next_seed()}(v_host);
        ck_tile::FillUniformDistributionIntegerValue<BiasDataType>{-2.f, 2.f, next_seed()}(
            bias_host);
        ck_tile::FillUniformDistributionIntegerValue<OGradDataType>{-2.f, 2.f, next_seed()}(
            do_host);
    }
    else if(init_method == "uf" || init_method == "1")
    {
        ck_tile::FillUniformDistribution<QDataType>{0.f, 1.f, next_seed()}(q_host);
        ck_tile::FillUniformDistribution<KDataType>{0.f, 1.f, next_seed()}(k_host);
        ck_tile::FillUniformDistribution<VDataType>{0.f, 1.f, next_seed()}(v_host);
        ck_tile::FillUniformDistribution<BiasDataType>{0.f, 1.f, next_seed()}(bias_host);
        ck_tile::FillUniformDistribution<OGradDataType>{0.f, 1.f, next_seed()}(do_host);
    }
    else if(init_method == "tf" || init_method == "2")
    {
        ck_tile::FillTrigValue<QDataType>{}(q_host);
        ck_tile::FillTrigValue<KDataType>{}(k_host);
        ck_tile::FillTrigValue<VDataType>{}(v_host);
        ck_tile::FillTrigValue<BiasDataType>{}(bias_host);
        ck_tile::FillTrigValue<OGradDataType>{}(do_host);
    }
    else
    {
        std::cerr << "Unknown value for init argument: " << init_method << std::endl;
        return bwd_result::invalid_args;
    }

    if(bias.type == bias_enum::alibi)
    {
        auto slopes = ck_tile::get_alibi_slopes<AccDataType>(nhead);
        assert(slopes.size() == static_cast<decltype(slopes.size())>(nhead));
        if(bias.rank_info == 0)
        {
            // alibi in 1*h
            std::copy(slopes.begin(), slopes.end(), alibi_slope_host.begin());
        }
        else
        {
            // alibi in b*h
            for(auto i_b = 0; i_b < batch; i_b++)
            {
                std::copy(slopes.begin(), slopes.end(), alibi_slope_host.begin() + i_b * nhead);
            }
        }
    }

    if(load_randval && mode == mode_enum::batch)
    {
        randval_host.ForEach([&](auto& self, const auto& idx) {
            const auto bh = idx[0] * nhead + idx[1];
            const auto byte = replay_hcu
                                  ? ck_tile::reference_hcu_dropout_randval(
                                        bh, idx[2], idx[3], drop_seed, drop_offset,
                                        hcu_half && arch == ck_tile::hcu_target_enum::gfx938, threshold)
                                  : ck_tile::LogicalDropoutRandomGenerator::randval(
                                        drop_seed, drop_offset, bh, idx[2], idx[3]);
            self(idx) = static_cast<RandValOutputDataType>(byte);
        });
    }

    ck_tile::DeviceMem q_buf(q_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem k_buf(k_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem v_buf(v_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem bias_buf(bias_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem o_buf(o_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem lse_buf(lse_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem sink_buf(sink_grad ? sink_host.get_element_space_size_in_bytes() : 0);
    ck_tile::DeviceMem d_buf(d_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem randval_buf(need_randval ? randval_host.get_element_space_size_in_bytes() : 0);
    ck_tile::DeviceMem dq_buf(dq_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem dk_buf(dk_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem dv_buf(dv_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem d_sink_buf(sink_grad ? d_sink_host.get_element_space_size_in_bytes() : 0);
    ck_tile::DeviceMem do_buf(do_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem dbias_buf(dbias_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem seqstart_q(seqstart_q_host.size() * sizeof(int32_t));
    ck_tile::DeviceMem seqlen_q_dev(mode == mode_enum::batch ? 0
                                                             : seqlen_qs.size() * sizeof(int32_t));
    ck_tile::DeviceMem seqlen_k_dev(mode == mode_enum::batch ? 0
                                                             : seqlen_ks.size() * sizeof(int32_t));
    ck_tile::DeviceMem seqstart_k(seqstart_k_host.size() * sizeof(int32_t));
    ck_tile::DeviceMem drop_seed_buf(drop_prefs ? sizeof(uint64_t) : 0);
    ck_tile::DeviceMem drop_offset_buf(drop_prefs ? sizeof(uint64_t) : 0);
    ck_tile::DeviceMem alibi_slope_buf(alibi_slope_host.get_element_space_size_in_bytes());
    const size_t ws_size = launcher.workspace_size;
    ck_tile::DeviceMem ws_buf(ws_size);

    // Stage seqstart to device before prepare_workspace_async (which D2Hs it back).
    seqstart_q.ToDevice(seqstart_q_host.data());
    seqstart_k.ToDevice(seqstart_k_host.data());

    // HCU移植: HCU tree does not carry upstream pinned_host_releaser. For the
    // current old-kernel workspace path prepare_workspace_async is synchronous
    // enough for this example, so release pinned staging memory directly.
    auto pinned_host_alloc = [](size_t bytes) -> std::shared_ptr<void> {
        void* p = nullptr;
        HIP_CHECK_ERROR(hipHostMalloc(&p, bytes, hipHostMallocDefault));
        return std::shared_ptr<void>(p, [](void* q) { HIP_CHECK_ERROR(hipHostFree(q)); });
    };

    ck_tile::gpu_timer prepare_ws_timer;
    prepare_ws_timer.start(stream_config.stream_id_);
    launcher.prepare_workspace_async(
        ws_buf.GetDeviceBuffer(),
        (mode == mode_enum::group) ? static_cast<const int*>(seqstart_q.GetDeviceBuffer())
                                   : nullptr,
        (mode == mode_enum::group) ? static_cast<const int*>(seqstart_k.GetDeviceBuffer())
                                   : nullptr,
        stream_config,
        pinned_host_alloc);
    prepare_ws_timer.stop(stream_config.stream_id_);

    q_buf.ToDevice(q_host.data());
    k_buf.ToDevice(k_host.data());
    v_buf.ToDevice(v_host.data());
    bias_buf.ToDevice(bias_host.data());
    do_buf.ToDevice(do_host.data());
    
    if(load_randval && mode == mode_enum::batch)
    {
        randval_buf.ToDevice(randval_host.data());
    }
    // seqstart_q/k were already ToDevice'd above before prepare_workspace_async.
    if(mode == mode_enum::group)
    {
        std::vector<int32_t> seqlen_q_host(seqlen_qs.begin(), seqlen_qs.end());
        seqlen_q_dev.ToDevice(seqlen_q_host.data());
        std::vector<int32_t> seqlen_k_host(seqlen_ks.begin(), seqlen_ks.end());
        seqlen_k_dev.ToDevice(seqlen_k_host.data());
    }
    drop_seed_buf.ToDevice(drop_prefs ? &drop_seed : nullptr);
    drop_offset_buf.ToDevice(drop_prefs ? &drop_offset : nullptr);
    alibi_slope_buf.ToDevice(alibi_slope_host.data());
    if(sink_grad)
    {
        sink_buf.ToDevice(sink_host.data());
        d_sink_buf.ToDevice(d_sink_host.data());
    }

    // clang-format off
    auto layout_str = [&](bool permute){
        if (permute) return std::string("bhsd");
        else return std::string("bshd");
    };
    auto io_layout = [&](bool iperm_, bool operm_) {
        if (iperm_ == operm_) return layout_str(iperm_);
        else return layout_str(iperm_) + std::string("-") + layout_str(operm_);
    };
    // clang-format on

    const std::size_t workspace_size_in_megabytes =
        ck_tile::integer_divide_ceil(ws_size, 1024 * 1024);

    std::cout << "[" << data_type << "|" << mode << "|" << io_layout(i_perm, o_perm)
              << "] b:" << batch << ", h:" << nhead << "/" << nhead_k << ", s:" << seqlen_qs[0]
              << "/" << seqlen_ks[0] << ", d:" << hdim_q << "/" << hdim_v << ", scale:" << scale
              << ", bias:" << bias << ", dbias:" << use_dbias << ", p_drop:" << p_drop
              << (sink_grad ? ", sink_grad:" + sink_regime : "")
              << ", s_randval:" << s_randval
              << ", deterministic:" << deterministic
              << ", workspace:" << std::to_string(workspace_size_in_megabytes) << "MiB"
              << ", mask:" << mask << ", init:" << launcher_ctor_ms << "ms"
              << ", prws:" << prepare_ws_timer.duration() << "ms" << std::flush;

    auto fmha_args = [&]() {
        // setup stride_* arguments
        const ck_tile::index_t stride_q       = (i_perm ? hdim_q : nhead * hdim_q);
        const ck_tile::index_t stride_k       = (i_perm ? hdim_q : nhead_k * hdim_q);
        const ck_tile::index_t stride_v       = (i_perm ? hdim_v : nhead_k * hdim_v);
        const ck_tile::index_t stride_bias    = (i_perm ? max_seqlen_k : bias_heads * max_seqlen_k);
        const ck_tile::index_t stride_o       = (o_perm ? hdim_v : nhead * hdim_v);
        const ck_tile::index_t stride_randval = need_randval ? max_seqlen_k : 0;
        const ck_tile::index_t stride_do      = (o_perm ? hdim_v : nhead * hdim_v);
        const ck_tile::index_t stride_dk      = (i_perm ? hdim_q : nhead * hdim_q);
        const ck_tile::index_t stride_dv      = (i_perm ? hdim_v : nhead * hdim_v);
        const ck_tile::index_t stride_dbias =
            need_dbias ? (i_perm ? max_seqlen_k : nhead * max_seqlen_k) : 0;
        // setup nhead_stride_* arguments
        const ck_tile::index_t nhead_stride_q       = (i_perm ? shape_seqlen_q * hdim_q : hdim_q);
        const ck_tile::index_t nhead_stride_k       = (i_perm ? shape_seqlen_k * hdim_q : hdim_q);
        const ck_tile::index_t nhead_stride_v       = (i_perm ? shape_seqlen_k * hdim_v : hdim_v);
        const ck_tile::index_t nhead_stride_bias =
            bias_heads == 1 ? 0 : (i_perm ? shape_seqlen_q * max_seqlen_k : max_seqlen_k);
        const ck_tile::index_t nhead_stride_o       = (o_perm ? shape_seqlen_q * hdim_v : hdim_v);
        const ck_tile::index_t nhead_stride_randval = randval_strides->head;
        const ck_tile::index_t nhead_stride_do      = (o_perm ? shape_seqlen_q * hdim_v : hdim_v);
        const ck_tile::index_t nhead_stride_lsed    = shape_seqlen_q;
        const ck_tile::index_t nhead_stride_dbias =
            need_dbias ? (i_perm ? dbias_strides->head : max_seqlen_k) : 0;
        // setup batch_stride_* arguments
        const ck_tile::index_t batch_stride_q       = (nhead * shape_seqlen_q * hdim_q);
        const ck_tile::index_t batch_stride_k       = (nhead_k * shape_seqlen_k * hdim_q);
        const ck_tile::index_t batch_stride_v       = (nhead_k * shape_seqlen_k * hdim_v);
        const ck_tile::index_t batch_stride_bias =
            bias_batch == 1 ? 0 : bias_heads * shape_seqlen_q * max_seqlen_k;
        const ck_tile::index_t batch_stride_o       = (nhead * shape_seqlen_q * hdim_v);
        const ck_tile::index_t batch_stride_randval = randval_strides->batch;
        const ck_tile::index_t batch_stride_do      = (nhead * shape_seqlen_q * hdim_v);
        const ck_tile::index_t batch_stride_lsed    = (nhead * shape_seqlen_q);
        const ck_tile::index_t batch_stride_dk      = (nhead * shape_seqlen_k * hdim_q);
        const ck_tile::index_t batch_stride_dv      = (nhead * shape_seqlen_k * hdim_v);
        const ck_tile::index_t batch_stride_dbias   = dbias_strides->batch;

        void* ws_ptr = ws_size > 0 ? ws_buf.GetDeviceBuffer() : nullptr;

        const auto drop_seed_offset = [&]() -> decltype(fmha_bwd_args::drop_seed_offset) {
            if(drop_prefs)
            {
                return std::make_pair(drop_seed_buf.GetDeviceBuffer(),
                                      drop_offset_buf.GetDeviceBuffer());
            }
            else
            {
                return std::make_pair(drop_seed, drop_offset);
            }
        }();

        const void* seqlen_q_ptr_dev = use_qpadding ? seqlen_q_dev.GetDeviceBuffer() : nullptr;
        const void* seqlen_k_ptr_dev = use_kpadding ? seqlen_k_dev.GetDeviceBuffer() : nullptr;
        return fmha_bwd_args{q_buf.GetDeviceBuffer(),
                             k_buf.GetDeviceBuffer(),
                             v_buf.GetDeviceBuffer(),
                             bias.type == bias_enum::alibi ? alibi_slope_buf.GetDeviceBuffer()
                                                           : bias_buf.GetDeviceBuffer(),
                             o_buf.GetDeviceBuffer(),
                             lse_buf.GetDeviceBuffer(),
                             do_buf.GetDeviceBuffer(),
                             d_buf.GetDeviceBuffer(),
                             randval_buf.GetDeviceBuffer(),
                             dq_buf.GetDeviceBuffer(),
                             dk_buf.GetDeviceBuffer(),
                             dv_buf.GetDeviceBuffer(),
                             dbias_buf.GetDeviceBuffer(),
                             ws_ptr,
                             sink_buf.GetDeviceBuffer(),
                             d_sink_buf.GetDeviceBuffer(),
                             seqstart_q.GetDeviceBuffer(),
                             seqstart_k.GetDeviceBuffer(),
                             seqlen_q_ptr_dev,
                             seqlen_k_ptr_dev,
                             nullptr,
                             nullptr,
                             shape_seqlen_q,
                             shape_seqlen_k,
                             batch,
                             max_seqlen_q,
                             max_seqlen_k,
                             hdim_q,
                             hdim_v,
                             nhead,
                             nhead_k,
                             scale,
                             stride_q,
                             stride_k,
                             stride_v,
                             bias.type == bias_enum::alibi ? (bias.rank_info == 0 ? 0 : nhead)
                                                           : stride_bias,
                             stride_o,
                             stride_randval,
                             stride_do,
                             stride_q, // stride_dq (same layout as q for dq output)
                             stride_dk,
                             stride_dv,
                             stride_dbias,
                             nhead_stride_q,
                             nhead_stride_k,
                             nhead_stride_v,
                             nhead_stride_bias,
                             nhead_stride_o,
                             nhead_stride_randval,
                             nhead_stride_do,
                             nhead_stride_lsed,
                             nhead_stride_q, // nhead_stride_dq
                             nhead_stride_k, // nhead_stride_dk
                             nhead_stride_v, // nhead_stride_dv
                             nhead_stride_dbias,
                             batch_stride_q,
                             batch_stride_k,
                             batch_stride_v,
                             batch_stride_bias,
                             batch_stride_o,
                             batch_stride_randval,
                             batch_stride_do,
                             batch_stride_lsed,
                             batch_stride_q, // batch_stride_dq
                             batch_stride_dk,
                             batch_stride_dv,
                             batch_stride_dbias,
                             mask.left,
                             mask.right,
                             static_cast<ck_tile::index_t>(mask.type),
                             p_drop,
                             p_undrop,
                             drop_seed_offset,
                             debug_dump_mode};
    }();

    const bool half_group = hcu_half && mode == mode_enum::group;
    // Keep P and dS in FP32 for the independent packed reference. The original
    // batch reference and low-level debug dumps model the GEMM input rounding.
    const auto reference_operand = [&](const ck_tile::HostTensor<AccDataType>& x) {
        if constexpr(!is_fp32)
            if(!half_group || debug_dump_mode != 0)
                return x.template CopyAsType<GemmDataType>().template CopyAsType<AccDataType>();
        return x;
    };
    std::vector<ck_tile::HostTensor<QDataType>> q_host_refs;
    std::vector<ck_tile::HostTensor<KDataType>> k_host_refs;
    std::vector<ck_tile::HostTensor<VDataType>> v_host_refs;
    std::vector<ck_tile::HostTensor<ODataType>> o_host_refs;
    std::vector<ck_tile::HostTensor<RandValOutputDataType>> randval_host_refs;
    std::vector<ck_tile::HostTensor<AccDataType>> s_hp_host_refs;
    std::vector<ck_tile::HostTensor<AccDataType>> p_hp_host_refs;
    std::vector<ck_tile::HostTensor<AccDataType>> p_kept_host_refs;
    std::vector<ck_tile::HostTensor<AccDataType>> p_sink_host_refs;

    // This standalone runner supplies CPU O/LSE to backward. Recomputing QK in TF32
    // with an FP32 QK normalizer would give inconsistent probabilities. Mirror the
    // gfx936/gfx938 MMAC input truncation for GEMMs only; in particular dO dot O
    // is an FP32 reduction. benchmarks/benchmark_fp32.py checks the device FWD+BWD
    // pair against a separate, strict FP32 reference.
    const auto gemm_input = [use_tf32](auto x) {
        if constexpr(std::is_same_v<decltype(x), float>)
        {
            if(use_tf32)
                return ck_tile::bit_cast<float>(ck_tile::bit_cast<uint32_t>(x) & 0xffffe000u);
        }
        return x;
    };

    auto prepare_forward = [&]() {
        for(ck_tile::index_t wb = 0; wb < batch; ++wb)
        {
            // When padding is enabled, use logical lengths instead of computing from padded
            // prefix-sum
            const ck_tile::index_t real_seqlen_q =
                use_qpadding ? seqlen_qs[wb] : (seqstart_q_host[wb + 1] - seqstart_q_host[wb]);
            const ck_tile::index_t real_seqlen_k =
                use_kpadding ? seqlen_ks[wb] : (seqstart_k_host[wb + 1] - seqstart_k_host[wb]);

            // adjust matrix index according to the mode
            const ck_tile::index_t b = (mode == mode_enum::batch ? wb : 0);
            const ck_tile::index_t query_offset =
                (mode == mode_enum::batch ? 0 : seqstart_q_host[wb]);
            const ck_tile::index_t key_offset =
                (mode == mode_enum::batch ? 0 : seqstart_k_host[wb]);

            if(real_seqlen_q == 0 || real_seqlen_k == 0)
            {
                // An empty key set has zero O. A learnable sink, if present,
                // is the only logit and contributes no value or gradient.
                for(int h = 0; h < nhead; ++h)
                    for(int q = query_offset; q < query_offset + real_seqlen_q; ++q)
                    {
                        lse_host(b, h, q) = sink_grad ? sink_host(h)
                                                      : -ck_tile::numeric<LSEDataType>::infinity();
                        for(int d = 0; d < hdim_v; ++d)
                            (o_perm ? o_host(b, h, q, d) : o_host(b, q, h, d)) = ODataType{};
                    }
                continue;
            }

            ck_tile::HostTensor<QDataType> q_host_ref({nhead, real_seqlen_q, hdim_q}); // q_g_m_k
            ck_tile::HostTensor<KDataType> k_host_ref({nhead, real_seqlen_k, hdim_q}); // k_g_n_k
            ck_tile::HostTensor<VDataType> v_host_ref({nhead, hdim_v, real_seqlen_k}); // v_g_o_n
            ck_tile::HostTensor<ODataType> o_host_ref({nhead, real_seqlen_q, hdim_v}); // o_g_m_o
            ck_tile::HostTensor<LSEDataType> lse_host_ref({nhead, real_seqlen_q});     // lse_g_m
            ck_tile::HostTensor<RandValOutputDataType> randval_host_ref(
                {nhead, real_seqlen_q, real_seqlen_k}); // randval_g_m_n
            ck_tile::HostTensor<AccDataType> s_host_ref(
                {nhead, real_seqlen_q, real_seqlen_k}); // s_g_m_n
            ck_tile::HostTensor<AccDataType> p_hp_host_ref(
                {nhead, real_seqlen_q, real_seqlen_k}); // p_hp_g_m_n high precision

            // O uses the inverted dropout factor. dV applies it after the GEMM.
            ck_tile::HostTensor<AccDataType> p_fwd_host_ref({nhead, real_seqlen_q, real_seqlen_k});
            ck_tile::HostTensor<AccDataType> p_kept_host_ref({nhead, real_seqlen_q, real_seqlen_k});

            ck_tile::index_t nr = nhead / nhead_k;

            // clang-format off
            // permute
            if(i_perm) q_host_ref.ForEach([&](auto& self, auto i) { self(i) = q_host(b, i[0], i[1] + query_offset, i[2]); });
            else       q_host_ref.ForEach([&](auto& self, auto i) { self(i) = q_host(b, i[1] + query_offset, i[0], i[2]); });

            if(i_perm) k_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_host(b, i[0] / nr, i[1] + key_offset, i[2]); });
            else       k_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_host(b, i[1] + key_offset, i[0] / nr, i[2]); });

            // v_host_ref: [nhead, hdim, seq], v_host: [b, h_k, s, d]
            if(i_perm) v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(b, i[0] / nr, i[2] + key_offset, i[1]); });
            // v_host_ref: [nhead, hdim, seq], v_host: [b, s, h_k, d]
            else       v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(b, i[2] + key_offset, i[0] / nr, i[1]); });
            // clang-format on

            // reference
            // S = scale * Q * K^T
            ck_tile::reference_batched_gemm<QDataType, KDataType, AccDataType, AccDataType>(
                q_host_ref,
                k_host_ref,
                s_host_ref,
                gemm_input,
                gemm_input,
                ck_tile::scales(scale));

            if(bias.type == bias_enum::elementwise_bias)
            {
                ck_tile::HostTensor<BiasDataType> bias_host_ref(
                    {bias_heads, real_seqlen_q, real_seqlen_k});
                const auto bias_b = bias_batch == 1 ? 0 : b;
                bias_host_ref.ForEach([&](auto& self, const auto& idx) {
                    const auto row = idx[1] + query_offset;
                    self(idx) = i_perm ? bias_host(bias_b, idx[0], row, idx[2])
                                       : bias_host(bias_b, row, idx[0], idx[2]);
                });
                ck_tile::reference_batched_elementwise<AccDataType,
                                                       BiasDataType,
                                                       AccDataType,
                                                       AccDataType>(
                    s_host_ref, bias_host_ref, s_host_ref);
            }
            else if(bias.type == bias_enum::alibi)
            {
                // alibi construct elementwise bias to verify
                auto alibi_host = [&]() {
                    if(mask.type != mask_enum::no_mask)
                    {
                        return ck_tile::make_alibi_from_lr_mask<AccDataType, false>(
                            0,
                            mask.left,
                            mask.right,
                            real_seqlen_q,
                            real_seqlen_k,
                            static_cast<ck_tile::GenericAttentionMaskEnum>(mask.type));
                    }
                    else
                    {
                        return ck_tile::Alibi<AccDataType, false>{
                            0, real_seqlen_q, real_seqlen_k, ck_tile::AlibiMode::FROM_BOTTOM_RIGHT};
                    }
                }();

                ck_tile::HostTensor<AccDataType> alibi_bias_host_ref(
                    {nhead, real_seqlen_q, real_seqlen_k});
                auto i_b_slope = bias.rank_info == 0 ? 0 : wb;
                for(auto i_h = 0; i_h < nhead; i_h++)
                {
                    AccDataType current_slope = alibi_slope_host(i_b_slope, i_h);
                    alibi_host.slope          = alibi_host.mode == ck_tile::AlibiMode::VERTICAL
                                                    ? current_slope
                                                    : -current_slope;
                    for(auto i_r = 0; i_r < real_seqlen_q; i_r++)
                    {
                        for(auto i_c = 0; i_c < real_seqlen_k; i_c++)
                        {
                            AccDataType pixel = 0;
                            alibi_host.update(pixel, i_r, i_c);
                            alibi_bias_host_ref(i_h, i_r, i_c) = pixel;
                        }
                    }
                }
                // [nhead, real_seqlen_q, real_seqlen_k]
                ck_tile::reference_batched_elementwise<AccDataType,
                                                       AccDataType,
                                                       AccDataType,
                                                       AccDataType>(
                    s_host_ref, alibi_bias_host_ref, s_host_ref);
            }

            if(mask.type == mask_enum::no_mask)
            {
                ck_tile::reference_batched_masking<AccDataType>(
                    s_host_ref, FmhaMasks::NoMask{real_seqlen_q, real_seqlen_k});
            }
            else if(mask.type == mask_enum::window_generic)
            {
                ck_tile::reference_batched_masking<AccDataType>(
                    s_host_ref,
                    ck_tile::make_generic_attention_mask_from_lr_window<FmhaMasks::GenericMask>(
                        mask.left, mask.right, real_seqlen_q, real_seqlen_k, false));
            }
            else
            {
                // if left window size is negative, means causal
                // else means generic (for current batch)
                if(mask.left < 0)
                    ck_tile::reference_batched_masking<AccDataType>(
                        s_host_ref,
                        ck_tile::make_generic_attention_mask_from_lr_window<FmhaMasks::CausalMask>(
                            mask.left,
                            mask.right,
                            real_seqlen_q,
                            real_seqlen_k,
                            mask.type == mask_enum::mask_top_left));
                else
                    ck_tile::reference_batched_masking<AccDataType>(
                        s_host_ref,
                        ck_tile::make_generic_attention_mask_from_lr_window<FmhaMasks::GenericMask>(
                            mask.left,
                            mask.right,
                            real_seqlen_q,
                            real_seqlen_k,
                            mask.type == mask_enum::mask_top_left));
            }
            ck_tile::reference_batched_softmax<AccDataType, LSEDataType, AccDataType>(
                s_host_ref, p_hp_host_ref, ck_tile::identity{}, lse_host_ref);

            // Incorporate sink token into the softmax distribution (reference computation).
            // The sink acts as an extra key whose score is sink_host(i_h) (in log-space),
            // with smaller FP32 values to avoid saturating the softmax.
            //   lse_new = log(exp(lse_old) + exp(sink))
            //   P_new   = P_old * exp(lse_old - lse_new)   (rescaled token attention)
            //   P_sink  = exp(sink - lse_new)               (sink attention weight)
            ck_tile::HostTensor<AccDataType> p_sink_host_ref(
                sink_grad ? std::array<ck_tile::index_t, 2>{nhead, real_seqlen_q}
                          : std::array<ck_tile::index_t, 2>{0, 0});
            if(sink_grad)
            {
                for(int i_h = 0; i_h < nhead; ++i_h)
                {
                    AccDataType sink_val = sink_host(i_h);
                    for(int i_q = 0; i_q < real_seqlen_q; ++i_q)
                    {
                        // Use numerically stable log-sum-exp: lse_new = log(exp(lse_old)+exp(sink))
                        //   = max(lse_old, sink) + log(1 + exp(min - max))
                        // This handles lse_old = -inf (fully-masked rows) without producing NaN:
                        //   if lse_old=-inf: max=sink, min=-inf, exp(-inf-sink)=0, lse_new=sink
                        // It also avoids exp(lse_old) overflow when lse_old is large.
                        //   p_scale = exp(lse_old - lse_new)   [fraction kept by regular tokens]
                        //   p_sink  = exp(sink - lse_new)      [sink attention weight]
                        AccDataType lse_old = lse_host_ref(i_h, i_q);
                        AccDataType hi      = lse_old > sink_val ? lse_old : sink_val;
                        AccDataType lo      = lse_old > sink_val ? sink_val : lse_old;
                        // A neutral sink and an empty row both have logit -inf.
                        const bool empty = std::isinf(hi) && hi < 0;
                        AccDataType lse_new = empty ? hi : hi + std::log1p(ck_tile::exp(lo - hi));
                        AccDataType p_scale = empty ? 1.f : ck_tile::exp(lse_old - lse_new);

                        lse_host_ref(i_h, i_q) = lse_new;

                        for(int i_k = 0; i_k < real_seqlen_k; ++i_k)
                            p_hp_host_ref(i_h, i_q, i_k) *= p_scale;

                        p_sink_host_ref(i_h, i_q) = empty ? 0.f : ck_tile::exp(sink_val - lse_new);
                    }
                }
            }

            if(p_drop > 0)
            {
                auto p_dropped_hp_host_ref = p_hp_host_ref;
                if(hcu_half || is_fp32)
                    ck_tile::reference_batched_dropout_randval<true>(
                        randval_host_ref, wb, drop_seed, drop_offset,
                        hcu_half && arch == ck_tile::hcu_target_enum::gfx938, threshold);
                else
                    ck_tile::reference_batched_dropout_randval<false>(
                        randval_host_ref, wb, drop_seed, drop_offset);
                // Load policies read random bytes from packed rows. Generate them
                // with the logical batch and row, then store at the physical offset.
                if(load_randval && mode == mode_enum::group)
                    randval_host_ref.ForEach([&](auto& self, const auto& idx) {
                        randval_host(b, idx[0], query_offset + idx[1], idx[2]) = self(idx);
                    });
                ck_tile::reference_batched_dropout(
                    p_dropped_hp_host_ref, randval_host_ref, p_undrop_in_uint8_t, 1.f);
                p_kept_host_ref = reference_operand(p_dropped_hp_host_ref);
                p_dropped_hp_host_ref.ForEach(
                    [&](auto& self, const auto& idx) { self(idx) *= rp_undrop; });
                p_fwd_host_ref = reference_operand(p_dropped_hp_host_ref);
            }
            else
            {
                p_kept_host_ref = reference_operand(p_hp_host_ref);
                p_fwd_host_ref  = p_kept_host_ref;
            }

            // O = P * V
            ck_tile::reference_batched_gemm<AccDataType, VDataType, AccDataType, ODataType>(
                p_fwd_host_ref, v_host_ref, o_host_ref, gemm_input, gemm_input);

            // clang-format off
            // permute
            if(o_perm) o_host_ref.ForEach([&](auto& self, auto idx) { o_host(b, idx[0], idx[1] + query_offset, idx[2]) = self(idx); });
            else       o_host_ref.ForEach([&](auto& self, auto idx) { o_host(b, idx[1] + query_offset, idx[0], idx[2]) = self(idx); });

            lse_host_ref.ForEach([&](auto& self, auto idx) { lse_host(b, idx[0], idx[1] + query_offset) = self(idx); });
            // clang-format on

            if(!do_validation)
                continue;

            q_host_refs.push_back(std::move(q_host_ref));
            k_host_refs.push_back(std::move(k_host_ref));
            v_host_refs.push_back(std::move(v_host_ref));
            o_host_refs.push_back(std::move(o_host_ref));
            s_hp_host_refs.push_back(std::move(s_host_ref));
            p_hp_host_refs.push_back(std::move(p_hp_host_ref));
            p_kept_host_refs.push_back(std::move(p_kept_host_ref));
            p_sink_host_refs.push_back(std::move(p_sink_host_ref));
            if(p_drop > 0)
            {
                randval_host_refs.push_back(std::move(randval_host_ref));
            }
        }

        o_buf.ToDevice(o_host.data());
        lse_buf.ToDevice(lse_host.data());
        if(load_randval && mode == mode_enum::group)
            randval_buf.ToDevice(randval_host.data());
    };

    // All backward kernels consume O and LSE even without validation. Keep CPU
    // forward and transfers outside the timed region and reuse them for checks.
    prepare_forward();

    const float ave_time = launcher(fmha_args, stream_config);
    if(ave_time < 0)
    {
        std::cout << ", not supported yet" << std::flush << std::endl;
        return bwd_result::no_instance;
    }

    const float tflops     = static_cast<float>(flop) / 1.E9 / ave_time;
    const float gb_per_sec = num_byte / 1.E6 / ave_time;
    if(stream_config.time_kernel_)
    {
        std::cout << std::fixed << ", " << std::setprecision(3) << ave_time << " ms, "
                  << std::setprecision(2) << tflops << " TFlops, " << std::setprecision(2)
                  << gb_per_sec << " GB/s" << std::flush;
    }
    else
    {
        std::cout << ", timing:off" << std::flush;
    }

    bool pass = true;
    if(!do_validation)
    {
        std::cout << std::flush << std::endl;
    }
    else
    {
        // set to bad values to check if the kernel writes to these buffers
        ck_tile::FillConstant<QGradDataType>{ck_tile::numeric<QGradDataType>::infinity()}(dq_host);
        ck_tile::FillConstant<KGradDataType>{ck_tile::numeric<KGradDataType>::infinity()}(dk_host);
        ck_tile::FillConstant<VGradDataType>{ck_tile::numeric<VGradDataType>::infinity()}(dv_host);
        dq_buf.ToDevice(dq_host.data());
        dk_buf.ToDevice(dk_host.data());
        dv_buf.ToDevice(dv_host.data());

        if(is_fp32 && use_dbias && debug_dump_mode == 0)
        {
            ck_tile::FillConstant<BiasGradDataType>{ck_tile::numeric<BiasGradDataType>::infinity()}(
                dbias_host);
            dbias_buf.ToDevice(dbias_host.data());
        }
        else
            dbias_buf.SetZero();
        if(s_randval && !load_randval)
            randval_buf.SetZero();
        if(sink_grad)
            d_sink_buf.SetZero();

        ck_tile::stream_config stream_config_v{nullptr, true, 0, 0, 1};
        // re-initialize workspace for validation run
        launcher.prepare_workspace_async(
            ws_buf.GetDeviceBuffer(),
            (mode == mode_enum::group) ? static_cast<const int*>(seqstart_q.GetDeviceBuffer())
                                       : nullptr,
            (mode == mode_enum::group) ? static_cast<const int*>(seqstart_k.GetDeviceBuffer())
                                       : nullptr,
            stream_config_v,
            pinned_host_alloc);
        const bool debug_d = std::getenv("CK_TILE_FMHA_BWD_DEBUG_D") != nullptr;
        std::vector<uint8_t> recomputed(debug_d && half_group ? d_host.get_element_space_size() : 0);
        if(!recomputed.empty())
        {
            ck_tile::DeviceMem recomputed_buf(recomputed.size());
            recomputed_buf.SetZero();
            auto* flags = static_cast<uint8_t*>(recomputed_buf.GetDeviceBuffer());
            if(fmha_bwd_dispatch(traits, fmha_args, stream_config_v, flags) < 0)
                return bwd_result::failure;
            recomputed_buf.FromDevice(recomputed.data());
        }
        else if(launcher(fmha_args, stream_config_v) < 0)
            return bwd_result::failure;
        if(debug_d)
            d_buf.FromDevice(d_host.data());
        dq_buf.FromDevice(dq_host.data());
        dk_buf.FromDevice(dk_host.data());
        dv_buf.FromDevice(dv_host.data());
        dbias_buf.FromDevice(dbias_host.data());
        if(s_randval)
            randval_buf.FromDevice(randval_host.data());
        if(sink_grad)
            d_sink_buf.FromDevice(d_sink_host.data());

        // A tolerance check alone cannot detect a change in reduction order.
        // Reuse the same inputs, seed and workspace, outside the timed region.
        if constexpr(is_fp32)
        {
            if(deterministic && debug_dump_mode == 0)
            {
                std::vector<unsigned char> bytes;
                auto unchanged = [&](const char* name, const ck_tile::DeviceMem& buf, const auto& ref) {
                    if(buf.GetBufferSize() == 0)
                        return true;
                    bytes.resize(buf.GetBufferSize());
                    buf.FromDevice(bytes.data());
                    if(std::memcmp(bytes.data(), ref.data(), bytes.size()) == 0)
                        return true;
                    std::cerr << "Non-deterministic " << data_type << " backward output: " << name << '\n';
                    return false;
                };
                bool identical = true;
                for(int i = 0; i < 2 && identical; ++i)
                {
                    if(sink_grad)
                        d_sink_buf.SetZero();
                    if(launcher(fmha_args, stream_config_v) < 0)
                        return bwd_result::no_instance;
                    identical = unchanged("dQ", dq_buf, dq_host) &&
                                unchanged("dK", dk_buf, dk_host) &&
                                unchanged("dV", dv_buf, dv_host) &&
                                (!use_dbias || unchanged("dBias", dbias_buf, dbias_host)) &&
                                (!sink_grad || unchanged("dSink", d_sink_buf, d_sink_host));
                }
                pass &= identical;
                std::cout << ", bitwise:" << (identical ? "y" : "n");
            }
        }

        // Track the index into reference vectors (may differ from wb if batches were skipped)
        ck_tile::index_t ref_idx = 0;
        const auto [rtol, atol] = use_tf32 ? ck_tile::make_tuple(1e-3, 1e-3)
                                          : get_elimit<DataTypeConfig>(hdim_q, hdim_v);
        constexpr double half_tol = std::is_same_v<DataTypeConfig, FmhaBwdBf16> ? 3e-2 : 5e-3;
        const double grad_rtol = half_group ? half_tol : rtol;
        const double grad_atol = half_group ? half_tol : atol;
        std::array<double, 5> max_abs_error{};

        // validation sink accumulator: global over batch, shape [nhead]
        ck_tile::HostTensor<AccDataType> d_sink_host_ref(
            sink_grad ? std::array<ck_tile::index_t, 1>{nhead}
                      : std::array<ck_tile::index_t, 1>{0});
        if(sink_grad)
            d_sink_host_ref.ForEach([&](auto& self, auto i) { self(i) = 0; });

        for(ck_tile::index_t wb = 0; wb < batch; ++wb)
        {
            // When padding is enabled, use logical lengths instead of computing from padded
            // prefix-sum
            const ck_tile::index_t real_seqlen_q =
                use_qpadding ? seqlen_qs[wb] : (seqstart_q_host[wb + 1] - seqstart_q_host[wb]);
            const ck_tile::index_t real_seqlen_k =
                use_kpadding ? seqlen_ks[wb] : (seqstart_k_host[wb + 1] - seqstart_k_host[wb]);

            // adjust matrix index according to the mode
            const ck_tile::index_t b = (mode == mode_enum::batch ? wb : 0);
            const ck_tile::index_t query_offset =
                (mode == mode_enum::batch ? 0 : seqstart_q_host[wb]);
            const ck_tile::index_t key_offset =
                (mode == mode_enum::batch ? 0 : seqstart_k_host[wb]);

            if(real_seqlen_q == 0 || real_seqlen_k == 0)
            {
                if(is_fp32 || mode == mode_enum::group)
                {
                    // The nonempty side must be written even with no attention pairs.
                    auto zero = [&](const auto& tensor, int start, int rows, int dim) {
                        for(int h = 0; h < nhead; ++h)
                            for(int r = start; r < start + rows; ++r)
                                for(int d = 0; d < dim; ++d)
                                    if(ck_tile::type_convert<float>(
                                           i_perm ? tensor(b, h, r, d) : tensor(b, r, h, d)) != 0.f)
                                        return false;
                        return true;
                    };
                    const bool valid = zero(dq_host, query_offset, real_seqlen_q, hdim_q) &&
                                       zero(dk_host, key_offset, real_seqlen_k, hdim_q) &&
                                       zero(dv_host, key_offset, real_seqlen_k, hdim_v);
                    if(!valid)
                        std::cerr << "Nonzero gradient for empty sequence at batch " << wb << '\n';
                    pass &= valid;
                }
                continue;
            }

            if(s_randval)
            {
                // Masked tiles can be skipped, so compare only valid attention pairs.
                const auto& expected = randval_host_refs[ref_idx];
                ck_tile::HostTensor<RandValOutputDataType> result(
                    {nhead, real_seqlen_q, real_seqlen_k});
                result.ForEach([&](auto& self, const auto& idx) {
                    self(idx) = std::isinf(s_hp_host_refs[ref_idx](idx))
                                    ? expected(idx)
                                    : randval_host(b, idx[0], idx[1] + query_offset, idx[2]);
                });
                pass &= ck_tile::check_err(result, expected, "DROPOUT RANDVAL Error: Incorrect results!");
            }

            ck_tile::HostTensor<OGradDataType> do_host_ref(
                {nhead, real_seqlen_q, hdim_v}); // do_g_m_o
            ck_tile::HostTensor<AccDataType> ds_hp_host_ref(
                {nhead, real_seqlen_q, real_seqlen_k}); // ds_g_m_n high precision
            ck_tile::HostTensor<AccDataType> dp_hp_host_ref(
                {nhead, real_seqlen_q, real_seqlen_k}); // dp_g_m_n high precision
            ck_tile::HostTensor<BiasGradDataType> dbias_host_ref(
                {nhead, real_seqlen_q, real_seqlen_k}); // dbias_g_m_n
            ck_tile::HostTensor<QGradDataType> dq_host_ref(
                {nhead, real_seqlen_q, hdim_q}); // dq_g_m_k
            ck_tile::HostTensor<KGradDataType> dk_host_ref(
                {nhead, real_seqlen_k, hdim_q}); // dk_g_n_k
            ck_tile::HostTensor<VGradDataType> dv_host_ref(
                {nhead, real_seqlen_k, hdim_v}); // dv_g_n_o

            // clang-format off
            if(o_perm) do_host_ref.ForEach([&](auto& self, auto i) { self(i) = do_host(b, i[0], i[1] + query_offset, i[2]); });
            else       do_host_ref.ForEach([&](auto& self, auto i) { self(i) = do_host(b, i[1] + query_offset, i[0], i[2]); });
            // clang-format on

            // dP = (dO @ V^T) * keep_mask. Apply the inverse keep probability later.
            auto v_t_host_ref = v_host_refs[ref_idx].transpose({0, 2, 1}); // v_g_o_n -> v_g_n_o
            ck_tile::reference_batched_gemm<OGradDataType, VDataType, AccDataType, AccDataType>(
                do_host_ref, v_t_host_ref, dp_hp_host_ref, gemm_input, gemm_input);

            if(p_drop > 0)
            {
                ck_tile::reference_batched_dropout(
                    dp_hp_host_ref, randval_host_refs[ref_idx], p_undrop_in_uint8_t, 1.f);
            }

            const auto probability_dot = [&](auto h, auto q) {
                AccDataType sum = 0;
                for(int k = 0; k < real_seqlen_k; ++k)
                    sum += p_hp_host_refs[ref_idx](h, q, k) * dp_hp_host_ref(h, q, k);
                return sum;
            };

            if(debug_d)
            {
                ck_tile::HostTensor<DDataType> d_host_ref({nhead, real_seqlen_q});
                ck_tile::HostTensor<DDataType> d_host_result({nhead, real_seqlen_q});

                d_host_ref.ForEach([&](auto& self, auto idx) {
                    // Recomputed rows bypass the rounded O. Their dP already
                    // includes the dropout mask, so do not multiply by keep again.
                    const size_t row = size_t(idx[0]) * shape_seqlen_q + query_offset + idx[1];
                    if(!recomputed.empty() && recomputed[row])
                    {
                        self(idx) = ck_tile::type_convert<DDataType>(probability_dot(idx[0], idx[1]));
                        return;
                    }
                    AccDataType do_dot_o = 0;
                    for(int o = 0; o < hdim_v; o++)
                    {
                        do_dot_o += ck_tile::type_convert<AccDataType>(
                                        do_host_ref(idx[0], idx[1], o)) *
                                    ck_tile::type_convert<AccDataType>(
                                        o_host_refs[ref_idx](idx[0], idx[1], o));
                    }
                    self(idx) = ck_tile::type_convert<DDataType>(do_dot_o * p_undrop);
                });
                d_host_result.ForEach([&](auto& self, auto idx) {
                    self(idx) = d_host(b, idx[0], idx[1] + query_offset);
                });

                auto [d_rtol, d_atol] = get_elimit<DataTypeConfig>(hdim_q, hdim_v);
                const bool d_cur_pass = ck_tile::check_err(
                    d_host_result, d_host_ref, std::string("Error: D Incorrect results!"), d_rtol, d_atol);
                pass &= d_cur_pass;
                if(!d_cur_pass)
                {
                    std::cerr << "D mismatch found at batch: " << wb << std::endl
                              << "\tseqlen_q: " << real_seqlen_q << std::endl
                              << "\tseqstart_q: " << seqstart_q_host << std::endl;
                    break;
                }
            }

            // dP already includes the keep mask. The packed reference uses
            // sum(P * dP) so rounding O cannot hide a gradient error. Debug
            // dumps and the original Batch reference model the device inputs.
            ck_tile::make_ParallelTensorFunctor(
                [&](auto i0, auto i1) {
                    AccDataType center = 0;
                    if(half_group && debug_dump_mode == 0)
                    {
                        center = probability_dot(i0, i1);
                    }
                    else
                    {
                        for(int o = 0; o < hdim_v; ++o)
                            center += ck_tile::type_convert<AccDataType>(do_host_ref(i0, i1, o)) *
                                      ck_tile::type_convert<AccDataType>(o_host_refs[ref_idx](i0, i1, o)) *
                                      p_undrop;
                    }
                    for(int k = 0; k < real_seqlen_k; ++k)
                        ds_hp_host_ref(i0, i1, k) = p_hp_host_refs[ref_idx](i0, i1, k) *
                                                   (dp_hp_host_ref(i0, i1, k) - center);
                },
                ds_hp_host_ref.mDesc.get_lengths()[0],
                ds_hp_host_ref.mDesc.get_lengths()[1])(std::thread::hardware_concurrency());

            if(sink_grad)
            {
                // Reference: dSink[h] = -sum_q( P_sink[h,q] * D[h,q] )
                // where D[h,q] = sum_j(dO[h,q,j] * O[h,q,j]) * p_undrop
                for(int i_h = 0; i_h < nhead; ++i_h)
                {
                    AccDataType d_sink_head_acc = 0;
                    for(int i_q = 0; i_q < real_seqlen_q; ++i_q)
                    {
                        AccDataType do_dot_o = 0;
                        for(int o = 0; o < hdim_v; o++)
                        {
                            do_dot_o +=
                                ck_tile::type_convert<AccDataType>(do_host_ref(i_h, i_q, o)) *
                                ck_tile::type_convert<AccDataType>(
                                    o_host_refs[ref_idx](i_h, i_q, o)) *
                                p_undrop;
                        }
                        d_sink_head_acc += -p_sink_host_refs[ref_idx](i_h, i_q) * do_dot_o;
                    }
                    d_sink_host_ref(i_h) += d_sink_head_acc;
                }
            }

            if(use_dbias)
            {
                dbias_host_ref.ForEach([&](auto& self, const auto& idx) {
                    self(idx) = ck_tile::type_convert<BiasGradDataType>(ds_hp_host_ref(idx) * rp_undrop);
                });
            }

            const auto ds_gemm_host_ref = reference_operand(ds_hp_host_ref);

            // dV = (P_kept^T @ dO) * rp_undrop. The reference GEMM takes B transposed.
            auto p_t_kept_host_ref =
                p_kept_host_refs[ref_idx].transpose({0, 2, 1}); // p_kept_g_m_n -> p_kept_g_n_m
            auto do_t_host_ref = do_host_ref.transpose({0, 2, 1}); // do_g_m_o -> do_g_o_m
            ck_tile::
                reference_batched_gemm<AccDataType, OGradDataType, AccDataType, VGradDataType>(
                    p_t_kept_host_ref,
                    do_t_host_ref,
                    dv_host_ref,
                    gemm_input,
                    gemm_input,
                    ck_tile::scales(rp_undrop));

            // dQ = (dS @ K) * scale * rp_undrop
            auto k_t_host_ref = k_host_refs[ref_idx].transpose({0, 2, 1}); // k_g_n_k -> k_g_k_n
            ck_tile::reference_batched_gemm<AccDataType, KDataType, AccDataType, QGradDataType>(
                ds_gemm_host_ref,
                k_t_host_ref,
                dq_host_ref,
                gemm_input,
                gemm_input,
                ck_tile::scales(scale * rp_undrop));

            // dK = (dS^T @ Q) * scale * rp_undrop
            auto ds_t_gemm_host_ref = ds_gemm_host_ref.transpose({0, 2, 1}); // ds_g_m_n -> ds_g_n_m
            auto q_t_host_ref       = q_host_refs[ref_idx].transpose({0, 2, 1}); // q_g_m_k -> q_g_k_m
            ck_tile::reference_batched_gemm<AccDataType, QDataType, AccDataType, KGradDataType>(
                ds_t_gemm_host_ref,
                q_t_host_ref,
                dk_host_ref,
                gemm_input,
                gemm_input,
                ck_tile::scales(scale * rp_undrop));

            ck_tile::HostTensor<QGradDataType> dq_host_result(
                {nhead, real_seqlen_q, hdim_q}); // dq_g_m_k
            ck_tile::HostTensor<KGradDataType> dk_host_result(
                {nhead, real_seqlen_k, hdim_q}); // dk_g_n_k
            ck_tile::HostTensor<VGradDataType> dv_host_result(
                {nhead, real_seqlen_k, hdim_v}); // dv_g_n_o
            ck_tile::HostTensor<BiasGradDataType> dbias_host_result(
                {nhead, real_seqlen_q, real_seqlen_k}); // dbias_g_m_n

            // clang-format off
            // permute
            if(i_perm) dq_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dq_host(b, idx[0], idx[1] + query_offset, idx[2]); });
            else       dq_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dq_host(b, idx[1] + query_offset, idx[0], idx[2]); });

            if(i_perm) dk_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dk_host(b, idx[0], idx[1] + key_offset, idx[2]); });
            else       dk_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dk_host(b, idx[1] + key_offset, idx[0], idx[2]); });

            if(i_perm) dv_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dv_host(b, idx[0], idx[1] + key_offset, idx[2]); });
            else       dv_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dv_host(b, idx[1] + key_offset, idx[0], idx[2]); });

            if(use_dbias || debug_dump_mode != 0)
            {
                if(i_perm) dbias_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dbias_host(b, idx[0], idx[1] + query_offset, idx[2]); });
                else       dbias_host_result.ForEach([&](auto& self, auto idx) {self(idx) = dbias_host(b, idx[1] + query_offset, idx[0], idx[2]); });
            }
            // clang-format on

            if(debug_dump_mode != 0)
            {
                ck_tile::HostTensor<BiasGradDataType> debug_host_ref(
                    {nhead, real_seqlen_q, real_seqlen_k});
                debug_host_ref.ForEach([&](auto& self, auto idx) {
                    if(debug_dump_mode == 1 || debug_dump_mode == 8 || debug_dump_mode == 11)
                    {
                        self(idx) = ck_tile::type_convert<BiasGradDataType>(
                            p_kept_host_refs[ref_idx](idx[0], idx[1], idx[2]));
                    }
                    else if(debug_dump_mode == 14)
                    {
                        const ck_tile::index_t i_k = static_cast<ck_tile::index_t>(idx[2]);
                        self(idx) = i_k < hdim_q
                                        ? ck_tile::type_convert<BiasGradDataType>(
                                              q_host_refs[ref_idx](idx[0], idx[1], i_k))
                                        : BiasGradDataType{0};
                    }
                    else if(debug_dump_mode == 15)
                    {
                        const ck_tile::index_t i_k = static_cast<ck_tile::index_t>(idx[2]);
                        self(idx) = i_k < hdim_q
                                        ? ck_tile::type_convert<BiasGradDataType>(
                                              k_host_refs[ref_idx](idx[0], idx[1], i_k))
                                        : BiasGradDataType{0};
                    }
                    else if(debug_dump_mode == 16)
                    {
                        self(idx) = ck_tile::type_convert<BiasGradDataType>(
                            p_kept_host_refs[ref_idx](idx[0], idx[2], idx[1]));
                    }
                    else if(debug_dump_mode == 17)
                    {
                        self(idx) = ck_tile::type_convert<BiasGradDataType>(
                            ds_gemm_host_ref(idx[0], idx[2], idx[1]));
                    }
                    else if(debug_dump_mode == 18 || debug_dump_mode == 21)
                    {
                        const ck_tile::index_t i_o = static_cast<ck_tile::index_t>(idx[2]);
                        self(idx) = i_o < hdim_v
                                        ? ck_tile::type_convert<BiasGradDataType>(
                                              dv_host_ref(idx[0], idx[1], i_o))
                                        : BiasGradDataType{0};
                    }
                    else if(debug_dump_mode == 19 || debug_dump_mode == 22)
                    {
                        const ck_tile::index_t i_k = static_cast<ck_tile::index_t>(idx[2]);
                        self(idx) = i_k < hdim_q
                                        ? ck_tile::type_convert<BiasGradDataType>(
                                              dk_host_ref(idx[0], idx[1], i_k))
                                        : BiasGradDataType{0};
                    }
                    else if(debug_dump_mode == 20 || debug_dump_mode == 23)
                    {
                        const ck_tile::index_t i_k = static_cast<ck_tile::index_t>(idx[2]);
                        self(idx) = i_k < hdim_q
                                        ? ck_tile::type_convert<BiasGradDataType>(
                                              dq_host_ref(idx[0], idx[1], i_k))
                                        : BiasGradDataType{0};
                    }
                    else if(debug_dump_mode == 3 || debug_dump_mode == 13)
                    {
                        self(idx) = ck_tile::type_convert<BiasGradDataType>(
                            s_hp_host_refs[ref_idx](idx[0], idx[1], idx[2]));
                    }
                    else if(debug_dump_mode == 4 || debug_dump_mode == 7)
                    {
                        self(idx) = ck_tile::type_convert<BiasGradDataType>(
                            dp_hp_host_ref(idx[0], idx[1], idx[2]));
                    }
                    else if(debug_dump_mode == 5)
                    {
                        const ck_tile::index_t i_o = static_cast<ck_tile::index_t>(idx[2]);
                        self(idx) = i_o < hdim_v
                                        ? ck_tile::type_convert<BiasGradDataType>(
                                              do_host_ref(idx[0], idx[1], idx[2]))
                                        : BiasGradDataType{0};
                    }
                    else if(debug_dump_mode == 6)
                    {
                        const ck_tile::index_t i_o = static_cast<ck_tile::index_t>(idx[2]);
                        self(idx) = i_o < hdim_v
                                        ? ck_tile::type_convert<BiasGradDataType>(
                                              v_host_refs[ref_idx](idx[0], idx[2], idx[1]))
                                        : BiasGradDataType{0};
                    }
                    else if(debug_dump_mode == 10)
                    {
                        AccDataType do_dot_o = 0;
                        for(int o = 0; o < hdim_v; o++)
                        {
                            do_dot_o += ck_tile::type_convert<AccDataType>(
                                            do_host_ref(idx[0], idx[1], o)) *
                                        ck_tile::type_convert<AccDataType>(
                                            o_host_refs[ref_idx](idx[0], idx[1], o));
                        }
                        self(idx) =
                            ck_tile::type_convert<BiasGradDataType>(do_dot_o * p_undrop);
                    }
                    else
                    {
                        self(idx) = ck_tile::type_convert<BiasGradDataType>(
                            ds_gemm_host_ref(idx[0], idx[1], idx[2]));
                    }
                });
                auto debug_dump_error = [&]() {
                    if(debug_dump_mode == 1) return std::string("Error: P dump Incorrect results!");
                    if(debug_dump_mode == 3) return std::string("Error: S dump Incorrect results!");
                    if(debug_dump_mode == 4) return std::string("Error: dP dump Incorrect results!");
                    if(debug_dump_mode == 5) return std::string("Error: dO dump Incorrect results!");
                    if(debug_dump_mode == 6) return std::string("Error: V dump Incorrect results!");
                    if(debug_dump_mode == 7)
                        return std::string("Error: dP output-layout dump Incorrect results!");
                    if(debug_dump_mode == 8)
                        return std::string("Error: P output-layout dump Incorrect results!");
                    if(debug_dump_mode == 9)
                        return std::string("Error: dS output-layout dump Incorrect results!");
                    if(debug_dump_mode == 10)
                        return std::string("Error: D output-layout broadcast dump Incorrect results!");
                    if(debug_dump_mode == 11)
                        return std::string("Error: quantized P output-layout dump Incorrect results!");
                    if(debug_dump_mode == 12)
                        return std::string("Error: quantized dS output-layout dump Incorrect results!");
                    if(debug_dump_mode == 13)
                        return std::string("Error: S output-layout dump Incorrect results!");
                    if(debug_dump_mode == 14)
                        return std::string("Error: Q dump Incorrect results!");
                    if(debug_dump_mode == 15)
                        return std::string("Error: K dump Incorrect results!");
                    if(debug_dump_mode == 16)
                        return std::string("Error: P^T G1-input dump Incorrect results!");
                    if(debug_dump_mode == 17)
                        return std::string("Error: dS^T G3-input dump Incorrect results!");
                    if(debug_dump_mode == 18)
                        return std::string("Error: raw VGrad accumulator dump Incorrect results!");
                    if(debug_dump_mode == 19)
                        return std::string("Error: raw KGrad accumulator dump Incorrect results!");
                    if(debug_dump_mode == 20)
                        return std::string("Error: raw QGrad accumulator dump Incorrect results!");
                    if(debug_dump_mode == 21)
                        return std::string("Error: VGrad output-layout dump Incorrect results!");
                    if(debug_dump_mode == 22)
                        return std::string("Error: KGrad output-layout dump Incorrect results!");
                    if(debug_dump_mode == 23)
                        return std::string("Error: QGrad output-layout dump Incorrect results!");
                    return std::string("Error: dS dump Incorrect results!");
                };
                bool debug_cur_pass = ck_tile::check_err(
                    dbias_host_result, debug_host_ref, debug_dump_error(), rtol, atol);
                pass &= debug_cur_pass;
                if(!debug_cur_pass)
                {
                    std::cerr << "mismatch found at batch: " << wb << std::endl
                              << "\tseqlen_q: " << real_seqlen_q << std::endl
                              << "\tseqlen_k: " << real_seqlen_k << std::endl
                              << "\tseqstart_q: " << seqstart_q_host << std::endl
                              << "\tseqstart_k: " << seqstart_k_host << std::endl;

                    break;
                }
                ref_idx++;
                continue;
            }

            if(is_fp32 || half_group)
            {
                auto update_max_error = [](double& maximum, const auto& result, const auto& ref) {
                    if(result.size() != ref.size())
                    {
                        maximum = std::numeric_limits<double>::infinity();
                        return;
                    }
                    for(std::size_t i = 0; i < ref.size(); ++i)
                    {
                        const double actual   = ck_tile::type_convert<float>(result.data()[i]);
                        const double expected = ck_tile::type_convert<float>(ref.data()[i]);
                        if(!std::isfinite(actual) || !std::isfinite(expected))
                        {
                            maximum = std::numeric_limits<double>::infinity();
                            return;
                        }
                        maximum = std::max(maximum, std::abs(actual - expected));
                    }
                };
                update_max_error(max_abs_error[0], dq_host_result, dq_host_ref);
                update_max_error(max_abs_error[1], dk_host_result, dk_host_ref);
                update_max_error(max_abs_error[2], dv_host_result, dv_host_ref);
                if(use_dbias)
                    update_max_error(max_abs_error[3], dbias_host_result, dbias_host_ref);
            }

            bool dq_cur_pass  = ck_tile::check_err(dq_host_result,
                                                  dq_host_ref,
                                                  std::string("Error: QGrad Incorrect results!"),
                                                  grad_rtol,
                                                  grad_atol);
            bool dk_cur_pass  = ck_tile::check_err(dk_host_result,
                                                  dk_host_ref,
                                                  std::string("Error: KGrad Incorrect results!"),
                                                  grad_rtol,
                                                  grad_atol);
            bool dv_cur_pass  = ck_tile::check_err(dv_host_result,
                                                  dv_host_ref,
                                                  std::string("Error: VGrad Incorrect results!"),
                                                  grad_rtol,
                                                  grad_atol);

            bool dbias_cur_pass = true;
            if(use_dbias)
            {
                dbias_cur_pass =
                    ck_tile::check_err(dbias_host_result,
                                       dbias_host_ref,
                                       std::string("Error: BiasGrad Incorrect results!"),
                                       rtol,
                                       atol);
            }
            pass &= (dq_cur_pass & dk_cur_pass & dv_cur_pass & dbias_cur_pass);
            if(!(dq_cur_pass & dk_cur_pass & dv_cur_pass & dbias_cur_pass))
            {
                std::cerr << "mismatch found at batch: " << wb << std::endl
                          << "\tseqlen_q: " << real_seqlen_q << std::endl
                          << "\tseqlen_k: " << real_seqlen_k << std::endl
                          << "\tseqstart_q: " << seqstart_q_host << std::endl
                          << "\tseqstart_k: " << seqstart_k_host << std::endl;

                // Collect FP32 maxima across all batches even on a failed comparison.
                if constexpr(!is_fp32)
                    break;
            }

            // Advance past the current non-empty batch.
            ref_idx++;
        }

        if(pass && sink_grad)
        {
            bool dsink_pass = ck_tile::check_err(d_sink_host,
                                                 d_sink_host_ref,
                                                 std::string("Error: SinkGrad Incorrect results!"),
                                                 rtol,
                                                 atol);
            pass &= dsink_pass;
            if constexpr(is_fp32)
            {
                for(int h = 0; h < nhead; ++h)
                {
                    const double grad = d_sink_host(h);
                    max_abs_error[4]  = std::max(max_abs_error[4], std::abs(grad - d_sink_host_ref(h)));
                    // A disabled sink must contribute exactly zero even on fully masked rows.
                    if(!std::isfinite(grad) ||
                       (sink_regime == "neutral" && h % 2 == 0 && std::abs(grad) > 0.0))
                    {
                        std::cerr << "Invalid " << data_type << " sink gradient for head " << h << ": " << grad << '\n';
                        pass = false;
                    }
                }
            }
        }

        if(is_fp32 || half_group)
        {
            if(debug_dump_mode == 0 && ref_idx > 0)
            {
                std::ostringstream stats;
                if(use_tf32)
                    stats << ", reference=cpu_tf32_gemm";
                stats << std::scientific << ", rtol=" << grad_rtol << ", atol=" << grad_atol
                      << ", dq_max_abs_error=" << max_abs_error[0]
                      << ", dk_max_abs_error=" << max_abs_error[1]
                      << ", dv_max_abs_error=" << max_abs_error[2];
                if(use_dbias)
                    stats << ", dbias_max_abs_error=" << max_abs_error[3];
                if(sink_grad)
                    stats << ", dsink_max_abs_error=" << max_abs_error[4];
                std::cout << stats.str();
            }
        }
        std::cout << ", valid:" << (pass ? "y" : "n") << std::flush << std::endl;
    }

    if(json)
    {
        dump_fmha_bwd_json_results(
            *json,
            data_type,
            mode == mode_enum::batch ? "batch" : "group",
            i_perm ? "true" : "false",
            o_perm ? "true" : "false",
            batch,
            nhead,
            nhead_k,
            seqlen_qs[0],
            seqlen_ks[0],
            hdim_q,
            hdim_v,
            scale,
            bias.type == bias_enum::elementwise_bias
                ? "elementwise_bias"
                : (bias.type == bias_enum::alibi ? "alibi" : "no_bias"),
            use_dbias ? "true" : "false",
            p_drop,
            s_randval,
            deterministic,
            mask.type == mask_enum::no_mask
                ? "no_mask"
                : (mask.type == mask_enum::window_generic
                       ? "window_generic"
                       : (mask.type == mask_enum::mask_top_left
                              ? "mask_top_left"
                              : (mask.type == mask_enum::mask_bottom_right ? "mask_bottom_right"
                                                                           : "mask_generic"))),
            mask.left,
            mask.right,
            workspace_size_in_megabytes,
            pass,
            ave_time,
            tflops,
            gb_per_sec);
    }

    return pass ? bwd_result::success : bwd_result::failure;
}
