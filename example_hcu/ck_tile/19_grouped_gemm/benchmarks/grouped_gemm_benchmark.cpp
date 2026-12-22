// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
//
// Standalone grouped GEMM verification & average-latency benchmark.
// Supports --dtype=bf16|fp16|int8 and --layout=NN|NT, offline candidate
// enumeration (--tune-enumerate=1), forced instance execution (--instance-id),
// and offline tuning-table playback (--tuning-table=...).

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/host/reference/reference_gemm.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

bool parse_instance_id(const std::string& text, uint32_t& id)
{
    const size_t first = text.find_first_not_of(" \t\r\n");
    if(first == std::string::npos || text[first] == '-')
        return false;
    try
    {
        size_t end = 0;
        const auto value = std::stoull(text, &end, 0);
        if(value > std::numeric_limits<uint32_t>::max() ||
           text.find_first_not_of(" \t\r\n", end) != std::string::npos)
            return false;
        id = static_cast<uint32_t>(value);
        return true;
    }
    catch(const std::logic_error&)
    {
        return false;
    }
}

void hip_check(hipError_t status)
{
    if(status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

void api_check(int status)
{
    if(status != CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1)
        throw std::runtime_error("CK public ABI status=" + std::to_string(status));
}

enum class InitMethod
{
    Rand,
    Fast,
    Zero,
};

inline InitMethod parse_init_method(const std::string& s)
{
    if(s == "rand")
        return InitMethod::Rand;
    if(s == "fast")
        return InitMethod::Fast;
    if(s == "zero")
        return InitMethod::Zero;
    throw std::runtime_error("unknown --init=" + s + " (expected rand, fast, or zero)");
}

#if !defined(CK_TILE_GROUPED_GEMM_BENCH_INT8_ONLY)
template <typename T>
void fill_random_fp(std::vector<T>& dst, std::mt19937& rng, float lo = -0.75f, float hi = 0.75f)
{
    std::uniform_real_distribution<float> dist(lo, hi);
    for(auto& v : dst)
        v = ck_tile::type_convert<T>(dist(rng));
}

template <typename T>
__global__ void gpu_fill_fp_fast_kernel(T* dst, size_t n)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = ck_tile::type_convert<T>((i & 1u) ? -0.25f : 0.25f);
}
#endif

#if !defined(CK_TILE_GROUPED_GEMM_BENCH_BF16_ONLY)
inline void fill_random_i8(std::vector<signed char>& dst, std::mt19937& rng)
{
    std::uniform_int_distribution<int> dist(-3, 3);
    for(auto& v : dst)
        v = static_cast<signed char>(dist(rng));
}

inline void fill_random_scale(std::vector<float>& dst, std::mt19937& rng)
{
    std::uniform_real_distribution<float> dist(0.5f, 1.25f);
    for(auto& v : dst)
        v = dist(rng);
}

__global__ void gpu_fill_i8_fast_kernel(signed char* dst, size_t n)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = (i & 1u) ? static_cast<signed char>(-1) : static_cast<signed char>(1);
}

__global__ void gpu_fill_scale_one_kernel(float* dst, size_t n)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = 1.0f;
}
#endif

__global__ void gpu_fill_sentinel_kernel(uint16_t* dst, size_t n, uint16_t sentinel)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = sentinel;
}

inline unsigned gpu_init_grid(size_t n)
{
    const size_t blocks = (n + 255) / 256;
    return static_cast<unsigned>(blocks < 4096 ? (blocks > 0 ? blocks : 1) : 4096);
}

struct Stream
{
    hipStream_t value{};
    Stream() { hip_check(hipStreamCreateWithFlags(&value, hipStreamNonBlocking)); }
    ~Stream()
    {
        if(value)
            (void)hipStreamDestroy(value);
    }
};

struct Event
{
    hipEvent_t value{};
    Event() { hip_check(hipEventCreate(&value)); }
    ~Event()
    {
        if(value)
            (void)hipEventDestroy(value);
    }
};

size_t rounded(size_t n, size_t a) { return (n + a - 1) / a * a; }

std::string normalize_arch_name(const std::string& raw)
{
    const auto colon = raw.find(':');
    return colon == std::string::npos ? raw : raw.substr(0, colon);
}

std::string to_lower_copy(std::string s)
{
    for(char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string to_upper_copy(std::string s)
{
    for(char& c : s)
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string json_escape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for(char c : s)
    {
        if(c == '"' || c == '\\')
            out.push_back('\\');
        if(c == '\n')
            out += "\\n";
        else if(c == '\r')
            out += "\\r";
        else
            out.push_back(c);
    }
    return out;
}

const char* support_status_name(int32_t s)
{
    switch(s)
    {
    case CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1: return "supported";
    case CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1: return "unsupported";
    case CK_TILE_HCU_GROUPED_GEMM_SUPPORT_INVALID_ARGUMENT_V1: return "invalid_argument";
    case CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_ARCH_V1: return "unsupported_arch";
    default: return "unknown";
    }
}

struct BenchOptions
{
#if defined(CK_TILE_GROUPED_GEMM_BENCH_BF16_ONLY)
    std::string dtype          = "bf16";
#else
    std::string dtype          = "int8";
#endif
    std::string layout         = "NN";
    std::string output_dtype   = "bf16";
    std::string backend        = "ck";
    std::string scale          = "rowcol";
    std::string init           = "rand";
    InitMethod init_method     = InitMethod::Rand;
    int groups                 = 4;
    int m                      = 32;
    int n                      = 1024;
    int k                      = 2048;
    int warmup                 = 10;
    int repeat                 = 20;
    int validate               = 1;
    int correctness_repeats    = 1;
    int validation_elements    = 4096;
    int output_redzone         = 1;
    static constexpr int include_args_build = 0;
    std::string cases_file;
    int contract_tests         = 1;
    int capture                = 1;
    int time                   = 1;
    int num_cu                 = 0;
    int tune_enumerate         = 0;
    uint32_t instance_id       = 0;
    std::vector<uint32_t> instance_ids;
    std::string instance_name;
    std::string tuning_table;
    std::string tuning_miss    = "fallback";
    int json                   = 0;
};

BenchOptions parse_options(int argc, char* argv[])
{
    std::map<std::string, std::string> raw;
    for(int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if(arg.rfind("--", 0) != 0)
            throw std::runtime_error("unexpected argument: " + arg);
        const auto eq = arg.find('=');
        if(eq == std::string::npos)
            throw std::runtime_error("expected --key=value, got: " + arg);
        const std::string key                 = arg.substr(2, eq - 2);
        const std::vector<std::string> known = {"dtype",
                                                "layout",
                                                "output-dtype",
                                                "backend",
                                                "scale",
                                                "init",
                                                "groups",
                                                "m",
                                                "n",
                                                "k",
                                                "warmup",
                                                "repeat",
                                                "validate",
                                                "correctness-repeats",
                                                "validation-elements",
                                                "output-redzone",
                                                "contract-tests",
                                                "capture",
                                                "time",
                                                "cases-file",
                                                "num-cu",
                                                "tune-enumerate",
                                                "instance-id",
                                                "instance-ids",
                                                "instance-name",
                                                "tuning-table",
                                                "tuning-miss",
                                                "json"};
        if(std::find(known.begin(), known.end(), key) == known.end())
            throw std::runtime_error("unknown option --" + key);
        raw[key] = arg.substr(eq + 1);
    }

    auto text = [&](const std::string& k, const std::string& d) {
        auto it = raw.find(k);
        return it == raw.end() ? d : it->second;
    };
    auto integer = [&](const std::string& k, int d) {
        return std::stoi(text(k, std::to_string(d)));
    };
    auto u32val = [&](const std::string& k, uint32_t d) {
        const auto s = text(k, "");
        if(s.empty())
            return d;
        uint32_t id = 0;
        if(!parse_instance_id(s, id))
            throw std::runtime_error("invalid --" + k + ": " + s);
        return id;
    };

    BenchOptions opts;
    opts.dtype               = text("dtype", opts.dtype);
    opts.layout              = text("layout", opts.layout);
    opts.output_dtype        = text("output-dtype", opts.output_dtype);
    opts.backend             = text("backend", opts.backend);
    opts.scale               = text("scale", opts.scale);
    opts.init                = to_lower_copy(text("init", opts.init));
    opts.init_method         = parse_init_method(opts.init);
    opts.groups              = integer("groups", opts.groups);
    opts.m                   = integer("m", opts.m);
    opts.n                   = integer("n", opts.n);
    opts.k                   = integer("k", opts.k);
    opts.warmup              = integer("warmup", opts.warmup);
    opts.repeat              = integer("repeat", opts.repeat);
    opts.validate            = integer("validate", opts.validate);
    opts.correctness_repeats = integer("correctness-repeats", opts.correctness_repeats);
    opts.validation_elements = integer("validation-elements", opts.validation_elements);
    opts.output_redzone      = integer("output-redzone", opts.output_redzone);
    opts.contract_tests      = integer("contract-tests", opts.contract_tests);
    opts.capture             = integer("capture", opts.capture);
    opts.time                = integer("time", opts.time);
    opts.cases_file          = text("cases-file", opts.cases_file);
    opts.num_cu              = integer("num-cu", opts.num_cu);
    opts.tune_enumerate      = integer("tune-enumerate", opts.tune_enumerate);
    opts.instance_id         = u32val("instance-id", opts.instance_id);
    {
        const auto ids_str = text("instance-ids", "");
        if(!ids_str.empty())
        {
            std::stringstream ss(ids_str);
            std::string tok;
            while(std::getline(ss, tok, ','))
            {
                uint32_t id = 0;
                if(!parse_instance_id(tok, id))
                    throw std::runtime_error("invalid --instance-ids token: " + tok);
                opts.instance_ids.push_back(id);
            }
            if(ids_str.back() == ',')
                throw std::runtime_error("invalid --instance-ids: trailing comma");
        }
    }
    opts.instance_name       = text("instance-name", opts.instance_name);
    opts.tuning_table        = text("tuning-table", opts.tuning_table);
    opts.tuning_miss         = text("tuning-miss", opts.tuning_miss);
    opts.json                = integer("json", opts.json);

    if(opts.validate < 0 || opts.validate > 2)
        throw std::runtime_error("--validate must be 0 (off), 1 (GPU), or 2 (CPU)");
    if(opts.groups < 1 || opts.m < 1 || opts.n < 1 || opts.k < 1 || opts.warmup < 0 ||
       opts.repeat < 1 || opts.correctness_repeats < (opts.validate == 0 ? 0 : 1) ||
       opts.validation_elements < 0)
        throw std::runtime_error("invalid dimensions or warmup/repeat options");
    if(opts.backend != "ck")
        throw std::runtime_error("only --backend=ck is currently implemented (blas hook reserved)");
    if(opts.tuning_miss != "fallback" && opts.tuning_miss != "error")
        throw std::runtime_error("--tuning-miss must be fallback or error");

    return opts;
}

std::vector<std::string> parse_csv_row(const std::string& line)
{
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for(size_t i = 0; i < line.size(); ++i)
    {
        const char ch = line[i];
        if(in_quotes)
        {
            if(ch == '"' && i + 1 < line.size() && line[i + 1] == '"')
            {
                cur.push_back('"');
                ++i;
            }
            else if(ch == '"')
            {
                in_quotes = false;
            }
            else
            {
                cur.push_back(ch);
            }
        }
        else if(ch == '"')
        {
            in_quotes = true;
        }
        else if(ch == ',')
        {
            fields.push_back(cur);
            cur.clear();
        }
        else if(ch != '\r')
        {
            cur.push_back(ch);
        }
    }
    fields.push_back(cur);
    return fields;
}

struct TuningTableRow
{
    uint32_t instance_id = 0;
    std::string canonical_name;
    std::string instance_name;
    std::string status;
};

struct TuningQueryKey
{
    std::string arch;
    std::string a_dtype;
    std::string b_dtype;
    std::string c_dtype;
    std::string layout;
    std::string quant_mode;
    int groups = 0;
    int m      = 0;
    int n      = 0;
    int k      = 0;
    int uniform_dense = 1;
};

bool lookup_tuning_table(const std::string& table_path,
                         const TuningQueryKey& key,
                         TuningTableRow& out)
{
    std::ifstream fin(table_path);
    if(!fin)
        throw std::runtime_error("failed to open --tuning-table=" + table_path);

    size_t line_number = 0;
    std::string header_line;
    while(std::getline(fin, header_line))
    {
        ++line_number;
        const auto first = header_line.find_first_not_of(" \t\r");
        if(first != std::string::npos && header_line[first] != '#')
            break;
    }
    if(!fin)
        return false;

    auto warn_column = [&](const char* column, const char* reason) {
        std::cerr << "WARN tuning table " << table_path << ':' << line_number
                  << " column " << column << ": " << reason << '\n';
    };

    const auto headers = parse_csv_row(header_line);
    std::unordered_map<std::string, size_t> col_idx;
    for(size_t i = 0; i < headers.size(); ++i)
        col_idx[to_lower_copy(headers[i])] = i;

    for(const char* column : {"groups", "m", "n", "k", "winner_instance_id"})
    {
        if(col_idx.find(column) == col_idx.end())
        {
            warn_column(column, "missing required column");
            return false;
        }
    }

    auto get_col = [&](const std::vector<std::string>& row, const char* name) -> std::string {
        const auto it = col_idx.find(name);
        if(it == col_idx.end() || it->second >= row.size())
            return "";
        return row[it->second];
    };

    const std::string want_arch   = to_lower_copy(normalize_arch_name(key.arch));
    const std::string want_a      = to_lower_copy(key.a_dtype);
    const std::string want_b      = to_lower_copy(key.b_dtype);
    const std::string want_c      = to_lower_copy(key.c_dtype);
    const std::string want_layout = to_upper_copy(key.layout);
    const std::string want_quant  = to_lower_copy(key.quant_mode);

    std::string line;
    while(std::getline(fin, line))
    {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r");
        if(first == std::string::npos || line[first] == '#')
            continue;
        const auto row = parse_csv_row(line);
        const std::string st = to_lower_copy(get_col(row, "status"));
        if(!st.empty() && st != "ok" && st != "pass")
            continue;
        const std::string r_arch = to_lower_copy(normalize_arch_name(get_col(row, "arch")));
        if(!r_arch.empty() && r_arch != want_arch)
            continue;
        if(to_lower_copy(get_col(row, "a_dtype")) != want_a ||
           to_lower_copy(get_col(row, "b_dtype")) != want_b ||
           to_lower_copy(get_col(row, "c_dtype")) != want_c ||
           to_upper_copy(get_col(row, "layout")) != want_layout)
            continue;
        const std::string r_quant = to_lower_copy(get_col(row, "quant_mode"));
        if(!r_quant.empty() && r_quant != want_quant)
            continue;
        auto read_integer = [&](const char* column, int& value, bool optional = false) {
            const std::string cell = get_col(row, column);
            if(optional && cell.empty())
                return true;
            const char* end = cell.data() + cell.size();
            const auto parsed = std::from_chars(cell.data(), end, value);
            if(parsed.ec != std::errc{} || parsed.ptr != end ||
               (optional ? (value != 0 && value != 1) : value <= 0))
            {
                warn_column(column, "invalid integer");
                return false;
            }
            return true;
        };

        int uniform_dense = key.uniform_dense;
        int groups = 0, m = 0, n = 0, k = 0;
        if(!read_integer("uniform_dense", uniform_dense, true) ||
           !read_integer("groups", groups) || !read_integer("m", m) ||
           !read_integer("n", n) || !read_integer("k", k))
            continue;
        if(uniform_dense != key.uniform_dense || groups != key.groups ||
           m != key.m || n != key.n || k != key.k)
            continue;

        uint32_t id = 0;
        if(!parse_instance_id(get_col(row, "winner_instance_id"), id) || id == 0)
        {
            warn_column("winner_instance_id", "invalid instance ID");
            continue;
        }
        out.instance_id    = id;
        out.canonical_name = get_col(row, "winner_canonical_name");
        out.instance_name  = get_col(row, "winner_instance_name");
        out.status         = st;
        return out.instance_id != 0;
    }
    return false;
}

struct CandidateProbeSummary
{
    uint32_t instance_id = 0;
    int32_t support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    uint64_t workspace_bytes = 0;
    uint32_t contract_flags  = 0;
    std::string canonical_name;
};

struct ResolvedPlan
{
    bool use_explicit = false;
    uint32_t instance_id = 0;
    std::string canonical_name;
    std::string instance_name;
    uint32_t contract_flags  = 0;
    uint64_t workspace_bytes = 0;
    std::string source       = "default";
};

template <class ProbeFn, class ListFn>
ResolvedPlan resolve_execution_plan(const BenchOptions& opts,
                                    const TuningQueryKey& key,
                                    uint32_t default_id,
                                    const std::string& default_instance_name,
                                    ProbeFn&& probe_fn,
                                    ListFn&& list_fn)
{
    CandidateProbeSummary def_probe{};
    if(default_id != 0)
        probe_fn(default_id, def_probe);

    if(opts.tune_enumerate)
    {
        const auto ids = list_fn();
        std::cout << "ENUMERATE {\"arch\":\"" << json_escape(normalize_arch_name(key.arch))
                  << "\",\"a_dtype\":\"" << json_escape(key.a_dtype)
                  << "\",\"b_dtype\":\"" << json_escape(key.b_dtype)
                  << "\",\"c_dtype\":\"" << json_escape(key.c_dtype)
                  << "\",\"layout\":\"" << json_escape(key.layout)
                  << "\",\"quant_mode\":\"" << json_escape(key.quant_mode)
                  << "\",\"groups\":" << key.groups
                  << ",\"m\":" << key.m
                  << ",\"n\":" << key.n
                  << ",\"k\":" << key.k
                  << ",\"default_instance_id\":" << default_id
                  << ",\"default_canonical_name\":\"" << json_escape(def_probe.canonical_name)
                  << "\",\"default_instance_name\":\"" << json_escape(default_instance_name)
                  << "\",\"total_candidates\":" << ids.size() << "}" << std::endl;
        for(uint32_t id : ids)
        {
            CandidateProbeSummary p{};
            probe_fn(id, p);
            std::cout << "CANDIDATE {\"instance_id\":" << id
                      << ",\"canonical_name\":\"" << json_escape(p.canonical_name)
                      << "\",\"support_status\":" << p.support_status
                      << ",\"support_name\":\"" << support_status_name(p.support_status)
                      << "\",\"workspace_bytes\":" << p.workspace_bytes
                      << ",\"contract_flags\":" << p.contract_flags
                      << ",\"is_default\":" << (id == default_id ? "true" : "false")
                      << "}" << std::endl;
        }
        ResolvedPlan enum_plan;
        enum_plan.instance_id    = default_id;
        enum_plan.canonical_name = def_probe.canonical_name;
        enum_plan.instance_name  = default_instance_name;
        return enum_plan;
    }

    ResolvedPlan plan;
    plan.instance_id     = default_id;
    plan.canonical_name  = def_probe.canonical_name;
    plan.instance_name   = default_instance_name;
    plan.contract_flags  = def_probe.contract_flags;
    plan.workspace_bytes = def_probe.workspace_bytes;

    if(opts.instance_id != 0)
    {
        CandidateProbeSummary p{};
        probe_fn(opts.instance_id, p);
        if(p.support_status != CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1)
        {
            throw std::runtime_error("requested --instance-id=" + std::to_string(opts.instance_id) +
                                     " is not supported for this problem (status=" +
                                     support_status_name(p.support_status) + ")");
        }
        if(!opts.instance_name.empty() && p.canonical_name != opts.instance_name)
        {
            throw std::runtime_error("--instance-name mismatch for --instance-id=" +
                                     std::to_string(opts.instance_id) + ": expected \"" +
                                     opts.instance_name + "\" got \"" + p.canonical_name + "\"");
        }
        plan.use_explicit    = true;
        plan.instance_id     = opts.instance_id;
        plan.canonical_name  = p.canonical_name;
        plan.instance_name.clear();
        plan.contract_flags  = p.contract_flags;
        plan.workspace_bytes = p.workspace_bytes;
        plan.source          = "explicit";
        return plan;
    }

    if(!opts.instance_name.empty())
    {
        const auto ids = list_fn();
        for(uint32_t id : ids)
        {
            CandidateProbeSummary p{};
            probe_fn(id, p);
            if(p.canonical_name == opts.instance_name)
            {
                if(p.support_status != CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1)
                {
                    throw std::runtime_error("requested --instance-name=\"" + opts.instance_name +
                                             "\" (id=" + std::to_string(id) +
                                             ") is not supported for this problem (status=" +
                                             support_status_name(p.support_status) + ")");
                }
                plan.use_explicit    = true;
                plan.instance_id     = id;
                plan.canonical_name  = p.canonical_name;
                plan.instance_name.clear();
                plan.contract_flags  = p.contract_flags;
                plan.workspace_bytes = p.workspace_bytes;
                plan.source          = "explicit";
                return plan;
            }
        }
        throw std::runtime_error("unknown --instance-name=\"" + opts.instance_name + "\"");
    }

    if(!opts.tuning_table.empty())
    {
        TuningTableRow entry{};
        const bool found = lookup_tuning_table(opts.tuning_table, key, entry);
        if(!found)
        {
            const std::string msg =
                "tuning table miss for (" + key.a_dtype + "," + key.c_dtype + "," + key.layout +
                ",g=" + std::to_string(key.groups) + ",m=" + std::to_string(key.m) +
                ",n=" + std::to_string(key.n) + ",k=" + std::to_string(key.k) + ")";
            if(opts.tuning_miss == "error")
                throw std::runtime_error(msg);
            std::cerr << "TUNING_MISS reason=\"" << msg << "\" action=fallback_default" << std::endl;
            plan.source = "tuning_fallback";
            return plan;
        }
        CandidateProbeSummary p{};
        probe_fn(entry.instance_id, p);
        const bool name_ok =
            entry.canonical_name.empty() || p.canonical_name == entry.canonical_name;
        if(p.support_status != CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1 || !name_ok)
        {
            const std::string msg =
                "tuning table entry invalid (id=" + std::to_string(entry.instance_id) +
                ", expected_name=\"" + entry.canonical_name + "\", actual_name=\"" +
                p.canonical_name + "\", status=" + support_status_name(p.support_status) + ")";
            if(opts.tuning_miss == "error")
                throw std::runtime_error(msg);
            std::cerr << "TUNING_MISS reason=\"" << msg << "\" action=fallback_default" << std::endl;
            plan.source = "tuning_fallback";
            return plan;
        }
        plan.use_explicit    = true;
        plan.instance_id     = entry.instance_id;
        plan.canonical_name  = p.canonical_name;
        plan.instance_name.clear();
        plan.contract_flags  = p.contract_flags;
        plan.workspace_bytes = p.workspace_bytes;
        plan.source          = "tuning_table";
        return plan;
    }

    return plan;
}

struct PerfStats
{
    double avg_ms = 0.0;
    double tflops = 0.0;
};

template <class LaunchFn>
PerfStats run_timing_avg(const BenchOptions& opts, hipStream_t stream, LaunchFn&& launch_fn)
{
    PerfStats stats;
    if(!opts.time)
        return stats;
    for(int i = 0; i < opts.warmup; ++i)
        launch_fn();
    hip_check(hipStreamSynchronize(stream));

    Event start, stop;
    hip_check(hipEventRecord(start.value, stream));
    for(int i = 0; i < opts.repeat; ++i)
        launch_fn();
    hip_check(hipEventRecord(stop.value, stream));
    hip_check(hipEventSynchronize(stop.value));

    float total_ms = 0.0f;
    hip_check(hipEventElapsedTime(&total_ms, start.value, stop.value));
    stats.avg_ms = static_cast<double>(total_ms) / static_cast<double>(opts.repeat);
    stats.tflops =
        2.0 * static_cast<double>(opts.groups) * opts.m * opts.n * opts.k / stats.avg_ms / 1e9;
    std::cout << "PERF backend=ck_device_args warmup=" << opts.warmup
              << " repeat=" << opts.repeat << " total_ms=" << total_ms
              << " avg_ms=" << stats.avg_ms << " tflops=" << stats.tflops << std::endl;
    return stats;
}

template <class LaunchGemmFn>
void run_capture_check(const BenchOptions& opts, hipStream_t stream, LaunchGemmFn&& launch_gemm)
{
    if(!opts.capture)
        return;
    hip_check(hipStreamSynchronize(stream));
    hipGraph_t graph{};
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    launch_gemm();
    hip_check(hipStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    hip_check(hipGraphGetNodes(graph, nullptr, &nodes));
    hip_check(hipGraphDestroy(graph));
    if(nodes < 1)
        throw std::runtime_error("run must capture at least one compute kernel");
    std::cout << "CAPTURE nodes=" << nodes << " result=PASS" << std::endl;
}

void emit_tuning_json(const BenchOptions& opts,
                      const ResolvedPlan& plan,
                      const PerfStats& perf,
                      size_t checked,
                      size_t failed,
                      size_t redzone_failed)
{
    if(!opts.json)
        return;
    std::cout << std::setprecision(9)
              << "TUNING_RESULT {\"status\":\"PASS\",\"instance_id\":" << plan.instance_id
              << ",\"canonical_name\":\"" << json_escape(plan.canonical_name)
              << "\",\"instance_name\":\"" << json_escape(plan.instance_name)
              << "\",\"source\":\"" << json_escape(plan.source)
              << "\",\"avg_ms\":" << perf.avg_ms
              << ",\"tflops\":" << perf.tflops
              << ",\"checked\":" << checked
              << ",\"failed\":" << failed
              << ",\"redzone_failed\":" << redzone_failed << "}" << std::endl;
}

struct GpuValidateResult
{
    size_t checked        = 0;
    size_t failed         = 0;
    size_t redzone_failed = 0;
};

template <class ValidateFn>
GpuValidateResult validate_selected(const BenchOptions& opts,
                                   const std::string& dtype,
                                   const char* reference_backend,
                                   ValidateFn&& validate)
{
    GpuValidateResult result{};
    for(int rep = 0; rep < opts.correctness_repeats; ++rep)
    {
        result = validate(rep);
        std::cout << "ACCURACY backend=ck_" << dtype << "_" << reference_backend
                  << " repeat=" << rep << " checked=" << result.checked
                  << " failed=" << result.failed
                  << " redzone_failed=" << result.redzone_failed << std::endl;
        if(result.failed || result.redzone_failed)
            throw std::runtime_error(std::string(reference_backend) + " reference correctness failure");
    }
    return result;
}

template <class ProbeFn, class SetupCandidateFn, class LaunchGemmFn, class LaunchCkFn, class ValidateFn>
void run_instance_ids_batch(const BenchOptions& opts,
                            hipStream_t stream,
                            ProbeFn&& probe_fn,
                            SetupCandidateFn&& setup_candidate_fn,
                            LaunchGemmFn&& launch_gemm,
                            LaunchCkFn&& launch_ck,
                            ValidateFn&& validate_fn)
{
    for(uint32_t cid : opts.instance_ids)
    {
        CandidateProbeSummary p{};
        probe_fn(cid, p);
        if(p.support_status != CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1)
        {
            if(opts.json)
            {
                std::cout << "TUNING_RESULT {\"status\":\"FAIL\",\"instance_id\":" << cid
                          << ",\"reason\":\"not supported\"}" << std::endl;
            }
            continue;
        }
        ResolvedPlan cplan;
        cplan.use_explicit    = true;
        cplan.instance_id     = cid;
        cplan.canonical_name  = p.canonical_name;
        cplan.instance_name   = p.canonical_name;
        cplan.source          = "explicit_id";
        cplan.contract_flags  = p.contract_flags;
        cplan.workspace_bytes = p.workspace_bytes;
        setup_candidate_fn(cplan);
        try
        {
            GpuValidateResult vr{};
            if(opts.validate)
            {
                vr = validate_fn();
                if(vr.failed || vr.redzone_failed)
                {
                    if(opts.json)
                    {
                        std::cout << "TUNING_RESULT {\"status\":\"FAIL\",\"instance_id\":" << cid
                                  << ",\"canonical_name\":\"" << json_escape(cplan.canonical_name)
                                  << "\",\"checked\":" << vr.checked
                                  << ",\"failed\":" << vr.failed
                                  << ",\"redzone_failed\":" << vr.redzone_failed
                                  << ",\"reason\":\"reference correctness failure\"}" << std::endl;
                    }
                    continue;
                }
            }
            run_capture_check(opts, stream, launch_gemm);
            const PerfStats perf = run_timing_avg(opts, stream, launch_ck);
            emit_tuning_json(opts, cplan, perf, vr.checked, vr.failed, vr.redzone_failed);
        }
        catch(const std::exception& e)
        {
            if(opts.json)
            {
                std::cout << "TUNING_RESULT {\"status\":\"FAIL\",\"instance_id\":" << cid
                          << ",\"canonical_name\":\"" << json_escape(cplan.canonical_name)
                          << "\",\"reason\":\"" << json_escape(e.what()) << "\"}" << std::endl;
            }
        }
    }
}

// ============================================================================
// Implementation 1: BF16 / FP16 NN & NT via v1 public device-args C ABI
// ============================================================================
#if !defined(CK_TILE_GROUPED_GEMM_BENCH_INT8_ONLY)
template <typename T>
__global__ void build_w16a16_v1_device_args(ck_tile::GemmTransKernelArg* args,
                                            const T* a,
                                            const T* b,
                                            T* c,
                                            size_t a_stride,
                                            size_t b_stride,
                                            size_t c_stride,
                                            int groups,
                                            int m,
                                            int n,
                                            int k,
                                            int layout)
{
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(group >= static_cast<size_t>(groups))
        return;

    const bool b_col = (layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1);
    const int ldb    = b_col ? k : n;
    const ck_tile::UniversalGemmKernelArgs<1, 1, 0> karg{
        {a + group * a_stride},
        {b + group * b_stride},
        {},
        c + group * c_stride,
        m,
        n,
        k,
        {k},
        {ldb},
        {},
        n,
        1};
    __builtin_memcpy(&args[group].group_karg, &karg, sizeof(karg));
    args[group].block_start = 0;
    args[group].block_end   = 0;
}

template <typename T>
int run_w16a16_v1_impl(const BenchOptions& opts)
{
    constexpr bool is_bf16 = std::is_same_v<T, ck_tile::bf16_t>;
    const std::string dtype_str = is_bf16 ? "bf16" : "fp16";
    const int layout_v1 = (opts.layout == "NT") ? CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1
                                                : CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    const int g = opts.groups, m = opts.m, n = opts.n, k = opts.k;

    ck_tile_hcu_grouped_gemm_problem_v1 problem{};
    problem.struct_size = sizeof(problem);
    problem.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    problem.data_type =
        is_bf16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1 : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1;
    problem.layout      = layout_v1;
    problem.group_count = g;
    problem.m.kind      = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.m.extent    = m;
    problem.n.kind      = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.n.extent    = n;
    problem.k.kind      = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.k.extent    = k;
    if(is_bf16 && layout_v1 == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1 && k % 8 == 0)
    {
        if(m <= 256)
            problem.problem_flags |= CK_TILE_HCU_GROUPED_GEMM_PROBLEM_SMALL_M_INPUTS_COMPATIBLE_V1;
        if(m >= 2048 && n % 256 == 0 && k % 64 == 0)
            problem.problem_flags |= CK_TILE_HCU_GROUPED_GEMM_PROBLEM_PREFILL_WASP_INPUTS_COMPATIBLE_V1;
    }

    ck_tile_hcu_grouped_gemm_selection_v1 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v1(&problem, &selection));

    auto probe_v1 = [&](uint32_t id, CandidateProbeSummary& out) {
        ck_tile_hcu_grouped_gemm_candidate_probe_v1 pr{};
        pr.struct_size = sizeof(pr);
        pr.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
        api_check(ck_tile_hcu_grouped_gemm_probe_instance_v1(&problem, id, &pr));
        out.instance_id     = pr.instance_id;
        out.support_status  = pr.support_status;
        out.workspace_bytes = pr.workspace_bytes;
        out.contract_flags  = pr.contract_flags;
        out.canonical_name  = pr.canonical_name;
    };
    auto list_v1 = [&]() -> std::vector<uint32_t> {
        size_t cnt = 0;
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v1(nullptr, 0, &cnt));
        std::vector<uint32_t> ids(cnt);
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v1(ids.data(), ids.size(), &cnt));
        return ids;
    };

    const std::string arch_name = ck_tile::get_device_name();
    TuningQueryKey tkey{arch_name, dtype_str, dtype_str, dtype_str, opts.layout, "none", g, m, n, k, 1};
    ResolvedPlan plan =
        resolve_execution_plan(opts, tkey, selection.instance_id, selection.instance_name, probe_v1, list_v1);
    if(opts.tune_enumerate)
        return 0;

    if(!plan.use_explicit)
    {
        ck_tile_hcu_grouped_gemm_candidate_info_v1 info{};
        info.struct_size = sizeof(info);
        info.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
        api_check(ck_tile_hcu_grouped_gemm_query_instance_v1(plan.instance_id, &info));
        plan.contract_flags = info.contract_flags;
        plan.canonical_name = info.canonical_name;
        plan.instance_name  = selection.instance_name;
    }

    std::cout << "CONFIG arch=" << arch_name
              << " dtype=" << dtype_str << " layout=" << opts.layout
              << " groups=" << g << " m=" << m << " n=" << n << " k=" << k
              << " include_args_build=" << opts.include_args_build
              << " stream=caller_nondefault" << std::endl;
    std::cout << "SELECT instance_id=" << plan.instance_id
              << " instance_name=" << (plan.instance_name.empty() ? plan.canonical_name : plan.instance_name)
              << " canonical_name=" << plan.canonical_name
              << " source=" << plan.source
              << " contract_flags=" << plan.contract_flags << std::endl;

    const size_t guard      = opts.output_redzone ? 128 : 0;
    const uint16_t sentinel = 0x5a5a;
    const size_t a_stride   = rounded(static_cast<size_t>(m) * k, 256);
    const size_t b_stride   = rounded(static_cast<size_t>(k) * n, 256);
    const size_t c_stride   = rounded(static_cast<size_t>(m) * n + 2 * guard, 128);
    const size_t elements   = static_cast<size_t>(g) * m * n;

    std::vector<T> a(g * a_stride), b(g * b_stride);
    std::vector<uint16_t> c(g * c_stride, sentinel);
    ck_tile::DeviceMem da(a.size() * sizeof(T));
    ck_tile::DeviceMem db(b.size() * sizeof(T));
    ck_tile::DeviceMem dc(c.size() * sizeof(uint16_t));
    ck_tile::DeviceMem dargs(static_cast<size_t>(g) * sizeof(ck_tile::GemmTransKernelArg));
    Stream stream;

    constexpr unsigned Threads = 256;
    const unsigned blocks      = (static_cast<unsigned>(g) - 1) / Threads + 1;
    auto build_args            = [&] {
        build_w16a16_v1_device_args<T><<<blocks, Threads, 0, stream.value>>>(
            static_cast<ck_tile::GemmTransKernelArg*>(dargs.GetDeviceBuffer()),
            static_cast<const T*>(da.GetDeviceBuffer()),
            static_cast<const T*>(db.GetDeviceBuffer()),
            static_cast<T*>(dc.GetDeviceBuffer()) + guard,
            a_stride,
            b_stride,
            c_stride,
            g,
            m,
            n,
            k,
            layout_v1);
        hip_check(hipGetLastError());
    };

    ck_tile_hcu_grouped_gemm_launch_v1 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    launch.device_args          = dargs.GetDeviceBuffer();
    launch.expected_instance_id = plan.instance_id;
    launch.stream               = stream.value;
    launch.num_cu               = opts.num_cu;

    ck_tile_hcu_grouped_gemm_selection_v1 run_sel{};
    run_sel.struct_size = sizeof(run_sel);
    run_sel.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;

    bool captured_sel_name = !plan.use_explicit;
    auto launch_gemm = [&] {
        if(plan.use_explicit)
        {
            api_check(ck_tile_hcu_grouped_gemm_run_instance_v1(
                &problem, plan.instance_id, &launch, captured_sel_name ? nullptr : &run_sel));
            if(!captured_sel_name)
            {
                plan.instance_name = run_sel.instance_name;
                captured_sel_name  = true;
            }
        }
        else
        {
            api_check(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &launch, nullptr));
        }
    };
    auto launch_ck = [&] {
        if(opts.include_args_build)
            build_args();
        launch_gemm();
    };

    auto fill = [&](int seed) {
        if(opts.init_method == InitMethod::Zero)
        {
            hip_check(hipMemsetAsync(da.GetDeviceBuffer(), 0, a.size() * sizeof(T), stream.value));
            hip_check(hipMemsetAsync(db.GetDeviceBuffer(), 0, b.size() * sizeof(T), stream.value));
            gpu_fill_sentinel_kernel<<<gpu_init_grid(c.size()), 256, 0, stream.value>>>(
                static_cast<uint16_t*>(dc.GetDeviceBuffer()), c.size(), sentinel);
            hip_check(hipGetLastError());
        }
        else if(opts.init_method == InitMethod::Fast)
        {
            gpu_fill_fp_fast_kernel<T><<<gpu_init_grid(a.size()), 256, 0, stream.value>>>(
                static_cast<T*>(da.GetDeviceBuffer()), a.size());
            gpu_fill_fp_fast_kernel<T><<<gpu_init_grid(b.size()), 256, 0, stream.value>>>(
                static_cast<T*>(db.GetDeviceBuffer()), b.size());
            gpu_fill_sentinel_kernel<<<gpu_init_grid(c.size()), 256, 0, stream.value>>>(
                static_cast<uint16_t*>(dc.GetDeviceBuffer()), c.size(), sentinel);
            hip_check(hipGetLastError());
        }
        else
        {
            std::mt19937 rng(0x5A170001u + static_cast<uint32_t>(seed));
            fill_random_fp(a, rng);
            fill_random_fp(b, rng);
            da.ToDevice(a.data());
            db.ToDevice(b.data());
            std::fill(c.begin(), c.end(), sentinel);
            dc.ToDevice(c.data());
        }
    };

    fill(0);
    build_args();

    if(opts.contract_tests)
    {
        auto wrong                = launch;
        wrong.expected_instance_id = plan.instance_id + 1;
        const int neg = plan.use_explicit
                            ? ck_tile_hcu_grouped_gemm_run_instance_v1(&problem, plan.instance_id, &wrong, nullptr)
                            : ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &wrong, nullptr);
        if(neg == 0)
            throw std::runtime_error("v1 instance mismatch rejection failed");
        std::cout << "CONTRACT negative_tests=1 result=PASS" << std::endl;
    }

    const bool b_col = (layout_v1 == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1);
    auto validate_cpu = [&](int rep) -> GpuValidateResult {
        fill(rep);
        launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        if(opts.init_method != InitMethod::Rand)
        {
            da.FromDevice(a.data());
            db.FromDevice(b.data());
        }
        dc.FromDevice(c.data());

        size_t checked = 0, failed = 0;
        const size_t checks =
            opts.validation_elements == 0
                ? elements
                : std::min(elements, static_cast<size_t>(opts.validation_elements));
        for(size_t t = 0; t < checks; ++t)
        {
            const size_t index =
                checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
            const size_t group = index / (static_cast<size_t>(m) * n);
            const size_t row   = (index / n) % m;
            const size_t col   = index % n;
            float sum          = 0.0f;
            for(int kk = 0; kk < k; ++kk)
            {
                const float av = ck_tile::type_convert<float>(a[group * a_stride + row * k + kk]);
                const float bv = ck_tile::type_convert<float>(
                    b[group * b_stride + (b_col ? col * k + kk : static_cast<size_t>(kk) * n + col)]);
                sum += av * bv;
            }
            const float got = ck_tile::type_convert<float>(
                ck_tile::bit_cast<T>(c[group * c_stride + guard + row * n + col]));
            const float tol = std::max(1e-2f, std::abs(sum) * 2e-2f);
            failed += !(std::abs(got - sum) <= tol);
            ++checked;
        }
        size_t guard_failed = 0;
        if(guard > 0)
        {
            for(int group = 0; group < g; ++group)
            {
                for(size_t i = 0; i < guard; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
                for(size_t i = guard + static_cast<size_t>(m) * n; i < c_stride; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
            }
        }
        return {checked, failed, guard_failed};
    };

    GpuValidateResult validated{};
    const bool batch = !opts.instance_ids.empty();
    if(!batch)
        run_capture_check(opts, stream.value, launch_gemm);

    if(batch || opts.validate == 1)
    {
        const size_t checks = opts.validation_elements == 0
                                  ? elements
                                  : std::min(elements, static_cast<size_t>(opts.validation_elements));
        ck_tile::DeviceMem dref(opts.validate == 1 && checks > 0 ? checks * sizeof(float) : 16);
        ck_tile::DeviceMem dfail(2 * sizeof(unsigned int));
        auto prepare_gpu_reference = [&] {
            if(opts.validate != 1 || checks == 0)
                return;
            ck_tile::grouped_gemm_reference::gpu_ref_w16a16_kernel<T><<<static_cast<unsigned>(checks), 256, 0, stream.value>>>(
                static_cast<const T*>(da.GetDeviceBuffer()),
                static_cast<const T*>(db.GetDeviceBuffer()),
                static_cast<float*>(dref.GetDeviceBuffer()),
                a_stride,
                b_stride,
                elements,
                checks,
                m,
                n,
                k,
                b_col);
            hip_check(hipGetLastError());
            hip_check(hipStreamSynchronize(stream.value));
        };
        auto validate_gpu = [&]() -> GpuValidateResult {
            GpuValidateResult vr{};
            if(guard > 0)
            {
                ck_tile::grouped_gemm_reference::gpu_redzone_kernel<><<<g, 256, 0, stream.value>>>(
                    static_cast<uint16_t*>(dc.GetDeviceBuffer()),
                    nullptr,
                    g,
                    c_stride,
                    guard,
                    static_cast<size_t>(m) * n,
                    sentinel,
                    true);
                hip_check(hipGetLastError());
            }
            launch_ck();
            unsigned int counts[2] = {0, 0};
            hip_check(hipMemsetAsync(dfail.GetDeviceBuffer(), 0, sizeof(counts), stream.value));
            if(checks > 0)
            {
                const unsigned grid = static_cast<unsigned>((checks + 255) / 256);
                ck_tile::grouped_gemm_reference::gpu_check_w16a16_kernel<T><<<grid, 256, 0, stream.value>>>(
                    static_cast<const uint16_t*>(dc.GetDeviceBuffer()),
                    static_cast<const float*>(dref.GetDeviceBuffer()),
                    static_cast<unsigned int*>(dfail.GetDeviceBuffer()),
                    elements,
                    checks,
                    c_stride,
                    guard,
                    m,
                    n);
                hip_check(hipGetLastError());
            }
            if(guard > 0)
            {
                ck_tile::grouped_gemm_reference::gpu_redzone_kernel<><<<g, 256, 0, stream.value>>>(
                    static_cast<uint16_t*>(dc.GetDeviceBuffer()),
                    static_cast<unsigned int*>(dfail.GetDeviceBuffer()) + 1,
                    g,
                    c_stride,
                    guard,
                    static_cast<size_t>(m) * n,
                    sentinel,
                    false);
                hip_check(hipGetLastError());
            }
            hip_check(hipStreamSynchronize(stream.value));
            dfail.FromDevice(counts);
            vr.checked        = checks;
            vr.failed         = counts[0];
            vr.redzone_failed = counts[1];
            return vr;
        };
        if(batch)
        {
            prepare_gpu_reference();
            run_instance_ids_batch(
                opts,
                stream.value,
                probe_v1,
                [&](const ResolvedPlan& cp) {
                    plan                        = cp;
                    launch.expected_instance_id = cp.instance_id;
                    captured_sel_name           = true;
                },
                launch_gemm,
                launch_ck,
                [&] { return opts.validate == 2 ? validate_cpu(0) : validate_gpu(); });
            std::cout << "SUMMARY result=PASS" << std::endl;
            return 0;
        }
        validated = validate_selected(opts, dtype_str, "gpu", [&](int rep) {
            fill(rep);
            prepare_gpu_reference();
            return validate_gpu();
        });
    }
    else if(opts.validate == 2)
        validated = validate_selected(opts, dtype_str, "cpu", validate_cpu);

    const PerfStats perf = run_timing_avg(opts, stream.value, launch_ck);
    emit_tuning_json(opts, plan, perf, validated.checked, validated.failed, validated.redzone_failed);
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}

int run_bf16_v1(const BenchOptions& opts) { return run_w16a16_v1_impl<ck_tile::bf16_t>(opts); }
int run_fp16_v1(const BenchOptions& opts) { return run_w16a16_v1_impl<ck_tile::fp16_t>(opts); }
#endif

// ============================================================================
// Implementation 2: W8A8 INT8 NN via v2 public device-args C ABI
// ============================================================================
#if !defined(CK_TILE_GROUPED_GEMM_BENCH_BF16_ONLY)
__global__ void build_int8_v2_device_args(ck_tile::GemmTransKernelArg* args,
                                          ck_tile_hcu_grouped_gemm_scales_v2* scales,
                                          const signed char* a,
                                          const signed char* b,
                                          uint16_t* c,
                                          const float* scale_a,
                                          const float* scale_b,
                                          size_t a_stride,
                                          size_t b_stride,
                                          size_t c_stride,
                                          size_t sa_stride,
                                          size_t sb_stride,
                                          int groups,
                                          int m,
                                          int n,
                                          int k)
{
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(group >= static_cast<size_t>(groups))
        return;

    const ck_tile::UniversalGemmKernelArgs<1, 1, 0> karg{
        {a + group * a_stride},
        {b + group * b_stride},
        {},
        c + group * c_stride,
        m,
        n,
        k,
        {k},
        {n},
        {},
        n,
        1};
    __builtin_memcpy(&args[group].group_karg, &karg, sizeof(karg));
    args[group].block_start = 0;
    args[group].block_end   = 0;
    scales[group]           = {scale_a + group * sa_stride, scale_b + group * sb_stride};
}

template <class Output>
int run_w8a8_int8_nn_impl(const BenchOptions& opts)
{
    if(opts.scale != "rowcol")
        throw std::runtime_error("INT8 v2 currently requires --scale=rowcol");

    const int g = opts.groups, m = opts.m, n = opts.n, k = opts.k;
    ck_tile_hcu_grouped_gemm_problem_v2 problem{};
    problem.struct_size   = sizeof(problem);
    problem.abi_version   = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    problem.a_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.b_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.c_data_type   = std::is_same_v<Output, ck_tile::bf16_t>
                                ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
                                : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;
    problem.layout        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    problem.quant_mode    = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    problem.group_size    = 0;
    problem.group_count   = g;
    problem.k_batch       = 1;
    problem.quant_flags   = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2 |
                          CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    problem.m.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.m.extent      = m;
    problem.n.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.n.extent      = n;
    problem.k.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.k.extent      = k;
    problem.max_m         = m;
    problem.max_stride_a  = k;
    problem.max_stride_b  = n;
    problem.max_stride_c  = n;

    ck_tile_hcu_grouped_gemm_selection_v2 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = 2;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v2(&problem, &selection));

    auto probe_v2 = [&](uint32_t id, CandidateProbeSummary& out) {
        ck_tile_hcu_grouped_gemm_candidate_probe_v2 pr{};
        pr.struct_size = sizeof(pr);
        pr.abi_version = 2;
        api_check(ck_tile_hcu_grouped_gemm_probe_instance_v2(&problem, id, &pr));
        out.instance_id     = pr.instance_id;
        out.support_status  = pr.support_status;
        out.workspace_bytes = pr.workspace_bytes;
        out.contract_flags  = pr.contract_flags;
        out.canonical_name  = pr.canonical_name;
    };
    auto list_v2 = [&]() -> std::vector<uint32_t> {
        size_t cnt = 0;
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v2(nullptr, 0, &cnt));
        std::vector<uint32_t> ids(cnt);
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v2(ids.data(), ids.size(), &cnt));
        return ids;
    };

    const std::string out_label = std::is_same_v<Output, ck_tile::bf16_t> ? "bf16" : "fp16";
    const std::string arch_name = ck_tile::get_device_name();
    TuningQueryKey tkey{arch_name, "int8", "int8", out_label, "NN", "rowcol", g, m, n, k, 1};
    ResolvedPlan plan =
        resolve_execution_plan(opts, tkey, selection.instance_id, selection.instance_name, probe_v2, list_v2);
    if(opts.tune_enumerate)
        return 0;

    ck_tile_hcu_grouped_gemm_candidate_info_v2 info{};
    info.struct_size = sizeof(info);
    info.abi_version = 2;
    api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(plan.instance_id, &info));
    plan.contract_flags = info.contract_flags;
    plan.canonical_name = info.canonical_name;
    if(plan.instance_name.empty())
        plan.instance_name = info.canonical_name;

    std::cout << "CONFIG arch=" << arch_name << " dtype=int8 layout=NN groups=" << g << " m=" << m
              << " n=" << n << " k=" << k << " output_dtype=" << out_label
              << " scale=" << opts.scale << " include_args_build=" << opts.include_args_build
              << " stream=caller_nondefault\n"
              << "SELECT instance_id=" << plan.instance_id
              << " instance_name=" << plan.instance_name
              << " canonical_name=" << plan.canonical_name
              << " source=" << plan.source
              << " contract_flags=" << plan.contract_flags << std::endl;

    const size_t guard     = opts.output_redzone ? 256 : 0;
    const size_t a_stride  = rounded(static_cast<size_t>(m) * k, 256);
    const size_t b_stride  = rounded(static_cast<size_t>(k) * n, 256);
    const size_t c_stride  = rounded(static_cast<size_t>(m) * n + 2 * guard, 256);
    const size_t sa_stride = rounded(static_cast<size_t>(m), 16);
    const size_t sb_stride = rounded(static_cast<size_t>(n), 16);
    const size_t elements  = static_cast<size_t>(g) * m * n;

    std::vector<signed char> a(g * a_stride), b(g * b_stride);
    std::vector<float> sa(g * sa_stride), sb(g * sb_stride);
    const uint16_t sentinel = 0x5a5a;
    std::vector<uint16_t> c(g * c_stride, sentinel);

    ck_tile::DeviceMem da(a.size()), db(b.size()), dsa(sa.size() * sizeof(float)),
        dsb(sb.size() * sizeof(float)), dc(c.size() * sizeof(uint16_t)),
        dargs(static_cast<size_t>(g) * sizeof(ck_tile::GemmTransKernelArg)),
        dscales(static_cast<size_t>(g) * sizeof(ck_tile_hcu_grouped_gemm_scales_v2));
    Stream stream;

    constexpr unsigned Threads = 256;
    const unsigned blocks      = (static_cast<unsigned>(g) - 1) / Threads + 1;
    auto build_args            = [&] {
        build_int8_v2_device_args<<<blocks, Threads, 0, stream.value>>>(
            static_cast<ck_tile::GemmTransKernelArg*>(dargs.GetDeviceBuffer()),
            static_cast<ck_tile_hcu_grouped_gemm_scales_v2*>(dscales.GetDeviceBuffer()),
            static_cast<const signed char*>(da.GetDeviceBuffer()),
            static_cast<const signed char*>(db.GetDeviceBuffer()),
            static_cast<uint16_t*>(dc.GetDeviceBuffer()) + guard,
            static_cast<const float*>(dsa.GetDeviceBuffer()),
            static_cast<const float*>(dsb.GetDeviceBuffer()),
            a_stride,
            b_stride,
            c_stride,
            sa_stride,
            sb_stride,
            g,
            m,
            n,
            k);
        hip_check(hipGetLastError());
    };

    ck_tile_hcu_grouped_gemm_launch_v2 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    launch.device_args          = dargs.GetDeviceBuffer();
    launch.device_scales        = dscales.GetDeviceBuffer();
    launch.expected_instance_id = plan.instance_id;
    launch.stream               = stream.value;
    launch.num_cu               = opts.num_cu;

    auto launch_gemm = [&] {
        if(plan.use_explicit)
            api_check(ck_tile_hcu_grouped_gemm_run_instance_v2(&problem, plan.instance_id, &launch, nullptr));
        else
            api_check(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &launch, nullptr));
    };
    auto launch_ck = [&] {
        if(opts.include_args_build)
            build_args();
        launch_gemm();
    };

    auto fill = [&](int seed) {
        if(opts.init_method == InitMethod::Zero)
        {
            hip_check(hipMemsetAsync(da.GetDeviceBuffer(), 0, a.size(), stream.value));
            hip_check(hipMemsetAsync(db.GetDeviceBuffer(), 0, b.size(), stream.value));
            hip_check(hipMemsetAsync(dsa.GetDeviceBuffer(), 0, sa.size() * sizeof(float), stream.value));
            hip_check(hipMemsetAsync(dsb.GetDeviceBuffer(), 0, sb.size() * sizeof(float), stream.value));
            gpu_fill_sentinel_kernel<<<gpu_init_grid(c.size()), 256, 0, stream.value>>>(
                static_cast<uint16_t*>(dc.GetDeviceBuffer()), c.size(), sentinel);
            hip_check(hipGetLastError());
        }
        else if(opts.init_method == InitMethod::Fast)
        {
            gpu_fill_i8_fast_kernel<<<gpu_init_grid(a.size()), 256, 0, stream.value>>>(
                static_cast<signed char*>(da.GetDeviceBuffer()), a.size());
            gpu_fill_i8_fast_kernel<<<gpu_init_grid(b.size()), 256, 0, stream.value>>>(
                static_cast<signed char*>(db.GetDeviceBuffer()), b.size());
            gpu_fill_scale_one_kernel<<<gpu_init_grid(sa.size()), 256, 0, stream.value>>>(
                static_cast<float*>(dsa.GetDeviceBuffer()), sa.size());
            gpu_fill_scale_one_kernel<<<gpu_init_grid(sb.size()), 256, 0, stream.value>>>(
                static_cast<float*>(dsb.GetDeviceBuffer()), sb.size());
            gpu_fill_sentinel_kernel<<<gpu_init_grid(c.size()), 256, 0, stream.value>>>(
                static_cast<uint16_t*>(dc.GetDeviceBuffer()), c.size(), sentinel);
            hip_check(hipGetLastError());
        }
        else
        {
            std::mt19937 rng(0x5A170002u + static_cast<uint32_t>(seed));
            fill_random_i8(a, rng);
            fill_random_i8(b, rng);
            fill_random_scale(sa, rng);
            fill_random_scale(sb, rng);
            da.ToDevice(a.data());
            db.ToDevice(b.data());
            dsa.ToDevice(sa.data());
            dsb.ToDevice(sb.data());
            std::fill(c.begin(), c.end(), sentinel);
            dc.ToDevice(c.data());
        }
    };

    fill(0);
    build_args();

    if(opts.contract_tests)
    {
        auto bad          = problem;
        bad.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -5)
            throw std::runtime_error("ragged rejection failed");
        bad              = problem;
        bad.max_stride_a = k + 1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -5)
            throw std::runtime_error("stride contract rejection failed");
        auto wrong                 = launch;
        wrong.expected_instance_id = plan.instance_id + 1;
        const int mismatch_rc =
            plan.use_explicit
                ? ck_tile_hcu_grouped_gemm_run_instance_v2(&problem, plan.instance_id, &wrong, nullptr)
                : ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr);
        if(mismatch_rc != -6)
            throw std::runtime_error("instance mismatch rejection failed");
        wrong.expected_instance_id = 0;
        wrong.num_cu               = 80;
        const int num_cu_rc =
            plan.use_explicit
                ? ck_tile_hcu_grouped_gemm_run_instance_v2(&problem, plan.instance_id, &wrong, nullptr)
                : ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr);
        if(num_cu_rc != -5)
            throw std::runtime_error("num_cu override rejection failed");
        wrong.num_cu        = 0;
        wrong.device_scales = nullptr;
        const int null_sc_rc =
            plan.use_explicit
                ? ck_tile_hcu_grouped_gemm_run_instance_v2(&problem, plan.instance_id, &wrong, nullptr)
                : ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr);
        if(null_sc_rc != -1)
            throw std::runtime_error("null scales rejection failed");
        int registered_instances = 0;
        for(uint32_t base : {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2})
        {
            for(const auto& instance : ck_tile::int8_nn_instances)
            {
                const auto id         = base + static_cast<uint32_t>(instance.id);
                auto candidate        = info;
                candidate.abi_version = 2;
                api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(id, &candidate));
                if(candidate.instance_id != id)
                    throw std::runtime_error("query instance mismatch");
                ++registered_instances;
            }
        }
        std::cout << "CONTRACT negative_tests=5 registered_instances=" << registered_instances
                  << " result=PASS" << std::endl;
    }

    auto validate_cpu = [&](int rep) -> GpuValidateResult {
        fill(rep);
        launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        if(opts.init_method != InitMethod::Rand)
        {
            da.FromDevice(a.data());
            db.FromDevice(b.data());
            dsa.FromDevice(sa.data());
            dsb.FromDevice(sb.data());
        }
        dc.FromDevice(c.data());

        size_t checked = 0, failed = 0;
        const size_t checks =
            opts.validation_elements == 0
                ? elements
                : std::min(elements, static_cast<size_t>(opts.validation_elements));
        for(size_t t = 0; t < checks; ++t)
        {
            const size_t index =
                checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
            const size_t group = index / (static_cast<size_t>(m) * n);
            const size_t row   = (index / n) % m;
            const size_t col   = index % n;
            int64_t sum        = 0;
            for(int kk = 0; kk < k; ++kk)
                sum += static_cast<int>(a[group * a_stride + row * k + kk]) *
                       static_cast<int>(b[group * b_stride + static_cast<size_t>(kk) * n + col]);
            const float value = static_cast<float>(static_cast<int32_t>(sum)) *
                                (sa[group * sa_stride + row] * sb[group * sb_stride + col]);
            const uint16_t expected = [&] {
                if constexpr(std::is_same_v<Output, ck_tile::bf16_t>)
                    return ck_tile::bit_cast<uint16_t>(ck_tile::type_convert<Output>(value));
                else
                    return ck_tile::grouped_gemm_reference::reference_fp16_rne(value);
            }();
            failed += c[group * c_stride + guard + row * n + col] != expected;
            ++checked;
        }
        size_t guard_failed = 0;
        if(guard > 0)
        {
            for(int group = 0; group < g; ++group)
            {
                for(size_t i = 0; i < guard; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
                for(size_t i = guard + static_cast<size_t>(m) * n; i < c_stride; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
            }
        }
        return {checked, failed, guard_failed};
    };

    GpuValidateResult validated{};
    const bool batch = !opts.instance_ids.empty();
    if(!batch)
        run_capture_check(opts, stream.value, launch_gemm);

    if(batch || opts.validate == 1)
    {
        const size_t checks = opts.validation_elements == 0
                                  ? elements
                                  : std::min(elements, static_cast<size_t>(opts.validation_elements));
        ck_tile::DeviceMem dref(opts.validate == 1 && checks > 0 ? checks * sizeof(uint16_t) : 16);
        ck_tile::DeviceMem dfail(2 * sizeof(unsigned int));
        auto prepare_gpu_reference = [&] {
            if(opts.validate != 1 || checks == 0)
                return;
            ck_tile::grouped_gemm_reference::gpu_ref_int8_kernel<Output><<<static_cast<unsigned>(checks), 256, 0, stream.value>>>(
                static_cast<const signed char*>(da.GetDeviceBuffer()),
                static_cast<const signed char*>(db.GetDeviceBuffer()),
                static_cast<const float*>(dsa.GetDeviceBuffer()),
                static_cast<const float*>(dsb.GetDeviceBuffer()),
                static_cast<uint16_t*>(dref.GetDeviceBuffer()),
                a_stride,
                b_stride,
                sa_stride,
                sb_stride,
                elements,
                checks,
                m,
                n,
                k,
                false);
            hip_check(hipGetLastError());
            hip_check(hipStreamSynchronize(stream.value));
        };
        auto validate_gpu = [&]() -> GpuValidateResult {
            GpuValidateResult vr{};
            if(guard > 0)
            {
                ck_tile::grouped_gemm_reference::gpu_redzone_kernel<><<<g, 256, 0, stream.value>>>(
                    static_cast<uint16_t*>(dc.GetDeviceBuffer()),
                    nullptr,
                    g,
                    c_stride,
                    guard,
                    static_cast<size_t>(m) * n,
                    sentinel,
                    true);
                hip_check(hipGetLastError());
            }
            launch_ck();
            unsigned int counts[2] = {0, 0};
            hip_check(hipMemsetAsync(dfail.GetDeviceBuffer(), 0, sizeof(counts), stream.value));
            if(checks > 0)
            {
                const unsigned grid = static_cast<unsigned>((checks + 255) / 256);
                ck_tile::grouped_gemm_reference::gpu_check_int8_kernel<><<<grid, 256, 0, stream.value>>>(
                    static_cast<const uint16_t*>(dc.GetDeviceBuffer()),
                    static_cast<const uint16_t*>(dref.GetDeviceBuffer()),
                    static_cast<unsigned int*>(dfail.GetDeviceBuffer()),
                    elements,
                    checks,
                    c_stride,
                    guard,
                    m,
                    n);
                hip_check(hipGetLastError());
            }
            if(guard > 0)
            {
                ck_tile::grouped_gemm_reference::gpu_redzone_kernel<><<<g, 256, 0, stream.value>>>(
                    static_cast<uint16_t*>(dc.GetDeviceBuffer()),
                    static_cast<unsigned int*>(dfail.GetDeviceBuffer()) + 1,
                    g,
                    c_stride,
                    guard,
                    static_cast<size_t>(m) * n,
                    sentinel,
                    false);
                hip_check(hipGetLastError());
            }
            hip_check(hipStreamSynchronize(stream.value));
            dfail.FromDevice(counts);
            vr.checked        = checks;
            vr.failed         = counts[0];
            vr.redzone_failed = counts[1];
            return vr;
        };
        if(batch)
        {
            prepare_gpu_reference();
            run_instance_ids_batch(
                opts,
                stream.value,
                probe_v2,
                [&](const ResolvedPlan& cp) {
                    plan                        = cp;
                    launch.expected_instance_id = cp.instance_id;
                },
                launch_gemm,
                launch_ck,
                [&] { return opts.validate == 2 ? validate_cpu(0) : validate_gpu(); });
            std::cout << "SUMMARY result=PASS" << std::endl;
            return 0;
        }
        validated = validate_selected(opts, "int8_nn", "gpu", [&](int rep) {
            fill(rep);
            prepare_gpu_reference();
            return validate_gpu();
        });
    }
    else if(opts.validate == 2)
        validated = validate_selected(opts, "int8_nn", "cpu", validate_cpu);

    const PerfStats perf = run_timing_avg(opts, stream.value, launch_ck);
    emit_tuning_json(opts, plan, perf, validated.checked, validated.failed, validated.redzone_failed);
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}

int run_w8a8_int8_nn(const BenchOptions& opts)
{
    if(opts.output_dtype == "bf16")
        return run_w8a8_int8_nn_impl<ck_tile::bf16_t>(opts);
    if(opts.output_dtype == "fp16")
        return run_w8a8_int8_nn_impl<ck_tile::fp16_t>(opts);
    throw std::runtime_error("INT8 --output-dtype must be bf16 or fp16");
}

// ============================================================================
// Implementation 3: W8A8 INT8 NT via ext_v2 public device-args C ABI
// ============================================================================

__global__ void build_int8_ext_v2_device_args(ck_tile::GemmTransKernelArg* args,
                                              ck_tile_hcu_grouped_gemm_int8_scale_v2* scales,
                                              const signed char* a,
                                              const signed char* b,
                                              void* c,
                                              const float* sa,
                                              const float* sb,
                                              size_t a_stride,
                                              size_t b_stride,
                                              size_t c_stride,
                                              size_t c_guard,
                                              size_t sa_stride,
                                              size_t sb_stride,
                                              int groups,
                                              int m,
                                              int n,
                                              int k,
                                              size_t c_elem_bytes)
{
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(group >= static_cast<size_t>(groups))
        return;

    const size_t c_off_bytes = (group * c_stride + c_guard) * c_elem_bytes;
    const ck_tile::UniversalGemmKernelArgs<1, 1, 0> karg{
        {a + group * a_stride},
        {b + group * b_stride},
        {},
        static_cast<char*>(c) + c_off_bytes,
        m,
        n,
        k,
        {k},
        {k},
        {},
        n,
        1};
    __builtin_memcpy(&args[group].group_karg, &karg, sizeof(karg));
    args[group].block_start = 0;
    args[group].block_end   = 0;
    scales[group].a         = sa + group * sa_stride;
    scales[group].b         = sb + group * sb_stride;
    scales[group].a_stride  = 1;
    scales[group].b_stride  = 1;
}

template <typename Output>
int run_w8a8_int8_nt_impl(const BenchOptions& opts)
{
    if(opts.scale != "rowcol")
        throw std::runtime_error("INT8 ext_v2 currently requires --scale=rowcol");

    const int g = opts.groups, m = opts.m, n = opts.n, k = opts.k;
    const int32_t out_ext_dtype = std::is_same_v<Output, ck_tile::bf16_t>
                                      ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
                                      : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;

    ck_tile_hcu_grouped_gemm_problem_v2 problem{};
    problem.struct_size   = sizeof(problem);
    problem.abi_version   = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    problem.a_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.b_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.c_data_type   = out_ext_dtype;
    problem.layout        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    problem.quant_mode    = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    problem.group_size    = 0;
    problem.group_count   = g;
    problem.k_batch       = 1;
    // Per-token A scales [G, M] + per-channel B scales [G, N].
    problem.quant_flags   = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    problem.m.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.m.extent      = m;
    problem.n.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.n.extent      = n;
    problem.k.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.k.extent      = k;
    problem.max_m         = m;
    problem.max_stride_a  = k;
    problem.max_stride_b  = k;
    problem.max_stride_c  = n;

    ck_tile_hcu_grouped_gemm_selection_v2 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v2(&problem, &selection));

    auto probe_ext = [&](uint32_t id, CandidateProbeSummary& out) {
        ck_tile_hcu_grouped_gemm_candidate_probe_v2 pr{};
        pr.struct_size = sizeof(pr);
        pr.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
        api_check(ck_tile_hcu_grouped_gemm_probe_instance_v2(&problem, id, &pr));
        out.instance_id     = pr.instance_id;
        out.support_status  = pr.support_status;
        out.workspace_bytes = pr.workspace_bytes;
        out.contract_flags  = pr.contract_flags;
        out.canonical_name  = pr.canonical_name;
    };
    auto list_ext = [&]() -> std::vector<uint32_t> {
        size_t cnt = 0;
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v2(nullptr, 0, &cnt));
        std::vector<uint32_t> ids(cnt);
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v2(ids.data(), ids.size(), &cnt));
        return ids;
    };

    const std::string out_label = std::is_same_v<Output, ck_tile::bf16_t> ? "bf16" : "fp16";
    const std::string arch_name = ck_tile::get_device_name();
    TuningQueryKey tkey{arch_name, "int8", "int8", out_label, "NT", "rowcol", g, m, n, k, 1};
    ResolvedPlan plan =
        resolve_execution_plan(opts, tkey, selection.instance_id, selection.instance_name, probe_ext, list_ext);
    if(opts.tune_enumerate)
        return 0;

    ck_tile_hcu_grouped_gemm_candidate_info_v2 info{};
    info.struct_size = sizeof(info);
    info.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(plan.instance_id, &info));
    plan.contract_flags  = info.contract_flags;
    plan.canonical_name  = info.canonical_name;
    plan.workspace_bytes = info.workspace_bytes;
    if(plan.instance_name.empty())
        plan.instance_name = info.canonical_name;

    size_t workspace_bytes = plan.workspace_bytes;
    if(!plan.use_explicit)
        api_check(ck_tile_hcu_grouped_gemm_workspace_size_v2(&problem, &workspace_bytes));
    for(uint32_t cid : opts.instance_ids)
    {
        CandidateProbeSummary cp{};
        probe_ext(cid, cp);
        if(cp.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1)
            workspace_bytes = std::max(workspace_bytes, cp.workspace_bytes);
    }

    std::cout << "CONFIG arch=" << arch_name << " dtype=int8 layout=NT groups=" << g << " m=" << m
              << " n=" << n << " k=" << k << " output_dtype=" << out_label << " scale=" << opts.scale
              << " include_args_build=" << opts.include_args_build << " stream=caller_nondefault\n"
              << "SELECT instance_id=" << plan.instance_id
              << " instance_name=" << plan.instance_name
              << " canonical_name=" << plan.canonical_name
              << " source=" << plan.source
              << " contract_flags=" << plan.contract_flags
              << " workspace_bytes=" << workspace_bytes << std::endl;

    const size_t a_stride  = static_cast<size_t>(m) * k;
    const size_t b_stride  = static_cast<size_t>(n) * k;
    const size_t guard     = opts.output_redzone ? 256 : 0;
    const size_t c_stride  = static_cast<size_t>(m) * n + 2 * guard;
    const size_t sa_stride = static_cast<size_t>(m);
    const size_t sb_stride = static_cast<size_t>(n);

    std::vector<signed char> a(static_cast<size_t>(g) * a_stride);
    std::vector<signed char> b(static_cast<size_t>(g) * b_stride);
    std::vector<uint16_t> c(static_cast<size_t>(g) * c_stride);
    std::vector<float> sa(static_cast<size_t>(g) * sa_stride);
    std::vector<float> sb(static_cast<size_t>(g) * sb_stride);

    ck_tile::DeviceMem da(a.size());
    ck_tile::DeviceMem db(b.size());
    ck_tile::DeviceMem dc(c.size() * sizeof(uint16_t));
    ck_tile::DeviceMem dsa(sa.size() * sizeof(float));
    ck_tile::DeviceMem dsb(sb.size() * sizeof(float));
    ck_tile::DeviceMem dargs(static_cast<size_t>(g) * sizeof(ck_tile::GemmTransKernelArg));
    ck_tile::DeviceMem dscales(static_cast<size_t>(g) * sizeof(ck_tile_hcu_grouped_gemm_int8_scale_v2));
    ck_tile::DeviceMem dworkspace(workspace_bytes > 0 ? workspace_bytes : 16);

    Stream stream;
    constexpr uint16_t sentinel = 0x5a3c;

    auto build_args = [&] {
        constexpr int Threads = 64;
        const int blocks      = (g + Threads - 1) / Threads;
        build_int8_ext_v2_device_args<<<blocks, Threads, 0, stream.value>>>(
            static_cast<ck_tile::GemmTransKernelArg*>(dargs.GetDeviceBuffer()),
            static_cast<ck_tile_hcu_grouped_gemm_int8_scale_v2*>(dscales.GetDeviceBuffer()),
            static_cast<const signed char*>(da.GetDeviceBuffer()),
            static_cast<const signed char*>(db.GetDeviceBuffer()),
            dc.GetDeviceBuffer(),
            static_cast<const float*>(dsa.GetDeviceBuffer()),
            static_cast<const float*>(dsb.GetDeviceBuffer()),
            a_stride,
            b_stride,
            c_stride,
            guard,
            sa_stride,
            sb_stride,
            g,
            m,
            n,
            k,
            sizeof(uint16_t));
        hip_check(hipGetLastError());
    };

    ck_tile_hcu_grouped_gemm_launch_v2 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    launch.device_args          = dargs.GetDeviceBuffer();
    launch.device_scales        = dscales.GetDeviceBuffer();
    launch.workspace            = workspace_bytes > 0 ? dworkspace.GetDeviceBuffer() : nullptr;
    launch.workspace_bytes      = workspace_bytes;
    launch.num_cu               = opts.num_cu;
    launch.expected_instance_id = plan.instance_id;
    launch.stream               = stream.value;

    auto launch_gemm = [&] {
        if(plan.use_explicit)
            api_check(ck_tile_hcu_grouped_gemm_run_instance_v2(&problem, plan.instance_id, &launch, nullptr));
        else
            api_check(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &launch, nullptr));
    };
    auto launch_ck = [&] {
        if(opts.include_args_build)
            build_args();
        launch_gemm();
    };

    auto fill = [&](int seed) {
        if(opts.init_method == InitMethod::Zero)
        {
            hip_check(hipMemsetAsync(da.GetDeviceBuffer(), 0, a.size(), stream.value));
            hip_check(hipMemsetAsync(db.GetDeviceBuffer(), 0, b.size(), stream.value));
            hip_check(hipMemsetAsync(dsa.GetDeviceBuffer(), 0, sa.size() * sizeof(float), stream.value));
            hip_check(hipMemsetAsync(dsb.GetDeviceBuffer(), 0, sb.size() * sizeof(float), stream.value));
            gpu_fill_sentinel_kernel<<<gpu_init_grid(c.size()), 256, 0, stream.value>>>(
                static_cast<uint16_t*>(dc.GetDeviceBuffer()), c.size(), sentinel);
            hip_check(hipGetLastError());
        }
        else if(opts.init_method == InitMethod::Fast)
        {
            gpu_fill_i8_fast_kernel<<<gpu_init_grid(a.size()), 256, 0, stream.value>>>(
                static_cast<signed char*>(da.GetDeviceBuffer()), a.size());
            gpu_fill_i8_fast_kernel<<<gpu_init_grid(b.size()), 256, 0, stream.value>>>(
                static_cast<signed char*>(db.GetDeviceBuffer()), b.size());
            gpu_fill_scale_one_kernel<<<gpu_init_grid(sa.size()), 256, 0, stream.value>>>(
                static_cast<float*>(dsa.GetDeviceBuffer()), sa.size());
            gpu_fill_scale_one_kernel<<<gpu_init_grid(sb.size()), 256, 0, stream.value>>>(
                static_cast<float*>(dsb.GetDeviceBuffer()), sb.size());
            gpu_fill_sentinel_kernel<<<gpu_init_grid(c.size()), 256, 0, stream.value>>>(
                static_cast<uint16_t*>(dc.GetDeviceBuffer()), c.size(), sentinel);
            hip_check(hipGetLastError());
        }
        else
        {
            std::mt19937 rng(0x5A170002u + static_cast<uint32_t>(seed));
            fill_random_i8(a, rng);
            fill_random_i8(b, rng);
            fill_random_scale(sa, rng);
            fill_random_scale(sb, rng);
            da.ToDevice(a.data());
            db.ToDevice(b.data());
            dsa.ToDevice(sa.data());
            dsb.ToDevice(sb.data());
            std::fill(c.begin(), c.end(), sentinel);
            dc.ToDevice(c.data());
        }
    };

    fill(0);
    build_args();

    if(opts.contract_tests)
    {
        auto wrong                = launch;
        wrong.expected_instance_id = plan.instance_id + 1;
        const int mismatch_rc =
            plan.use_explicit
                ? ck_tile_hcu_grouped_gemm_run_instance_v2(&problem, plan.instance_id, &wrong, nullptr)
                : ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr);
        if(mismatch_rc != CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1)
            throw std::runtime_error("ext_v2 instance mismatch rejection failed");
        std::cout << "CONTRACT negative_tests=1 result=PASS" << std::endl;
    }

    const size_t elements = static_cast<size_t>(g) * m * n;
    auto validate_cpu = [&](int rep) -> GpuValidateResult {
        fill(rep);
        launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        if(opts.init_method != InitMethod::Rand)
        {
            da.FromDevice(a.data());
            db.FromDevice(b.data());
            dsa.FromDevice(sa.data());
            dsb.FromDevice(sb.data());
        }
        dc.FromDevice(c.data());

        size_t checked = 0, failed = 0;
        const size_t checks =
            opts.validation_elements == 0
                ? elements
                : std::min(elements, static_cast<size_t>(opts.validation_elements));
        for(size_t t = 0; t < checks; ++t)
        {
            const size_t index =
                checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
            const size_t group = index / (static_cast<size_t>(m) * n);
            const size_t row   = (index / n) % m;
            const size_t col   = index % n;
            int64_t sum        = 0;
            for(int kk = 0; kk < k; ++kk)
                sum += static_cast<int>(a[group * a_stride + row * k + kk]) *
                       static_cast<int>(b[group * b_stride + col * k + kk]);
            const float value = static_cast<float>(static_cast<int32_t>(sum)) *
                                (sa[group * sa_stride + row] * sb[group * sb_stride + col]);
            const uint16_t expected = [&] {
                if constexpr(std::is_same_v<Output, ck_tile::bf16_t>)
                    return ck_tile::bit_cast<uint16_t>(ck_tile::type_convert<Output>(value));
                else
                    return ck_tile::grouped_gemm_reference::reference_fp16_rne(value);
            }();
            failed += c[group * c_stride + guard + row * n + col] != expected;
            ++checked;
        }
        size_t guard_failed = 0;
        if(guard > 0)
        {
            for(int group = 0; group < g; ++group)
            {
                for(size_t i = 0; i < guard; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
                for(size_t i = guard + static_cast<size_t>(m) * n; i < c_stride; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
            }
        }
        return {checked, failed, guard_failed};
    };

    GpuValidateResult validated{};
    const bool batch = !opts.instance_ids.empty();
    if(!batch)
        run_capture_check(opts, stream.value, launch_gemm);

    if(batch || opts.validate == 1)
    {
        const size_t checks = opts.validation_elements == 0
                                  ? elements
                                  : std::min(elements, static_cast<size_t>(opts.validation_elements));
        ck_tile::DeviceMem dref(opts.validate == 1 && checks > 0 ? checks * sizeof(uint16_t) : 16);
        ck_tile::DeviceMem dfail(2 * sizeof(unsigned int));
        auto prepare_gpu_reference = [&] {
            if(opts.validate != 1 || checks == 0)
                return;
            ck_tile::grouped_gemm_reference::gpu_ref_int8_kernel<Output><<<static_cast<unsigned>(checks), 256, 0, stream.value>>>(
                static_cast<const signed char*>(da.GetDeviceBuffer()),
                static_cast<const signed char*>(db.GetDeviceBuffer()),
                static_cast<const float*>(dsa.GetDeviceBuffer()),
                static_cast<const float*>(dsb.GetDeviceBuffer()),
                static_cast<uint16_t*>(dref.GetDeviceBuffer()),
                a_stride,
                b_stride,
                sa_stride,
                sb_stride,
                elements,
                checks,
                m,
                n,
                k,
                true);
            hip_check(hipGetLastError());
            hip_check(hipStreamSynchronize(stream.value));
        };
        auto validate_gpu = [&]() -> GpuValidateResult {
            GpuValidateResult vr{};
            if(guard > 0)
            {
                ck_tile::grouped_gemm_reference::gpu_redzone_kernel<><<<g, 256, 0, stream.value>>>(
                    static_cast<uint16_t*>(dc.GetDeviceBuffer()),
                    nullptr,
                    g,
                    c_stride,
                    guard,
                    static_cast<size_t>(m) * n,
                    sentinel,
                    true);
                hip_check(hipGetLastError());
            }
            launch_ck();
            unsigned int counts[2] = {0, 0};
            hip_check(hipMemsetAsync(dfail.GetDeviceBuffer(), 0, sizeof(counts), stream.value));
            if(checks > 0)
            {
                const unsigned grid = static_cast<unsigned>((checks + 255) / 256);
                ck_tile::grouped_gemm_reference::gpu_check_int8_kernel<><<<grid, 256, 0, stream.value>>>(
                    static_cast<const uint16_t*>(dc.GetDeviceBuffer()),
                    static_cast<const uint16_t*>(dref.GetDeviceBuffer()),
                    static_cast<unsigned int*>(dfail.GetDeviceBuffer()),
                    elements,
                    checks,
                    c_stride,
                    guard,
                    m,
                    n);
                hip_check(hipGetLastError());
            }
            if(guard > 0)
            {
                ck_tile::grouped_gemm_reference::gpu_redzone_kernel<><<<g, 256, 0, stream.value>>>(
                    static_cast<uint16_t*>(dc.GetDeviceBuffer()),
                    static_cast<unsigned int*>(dfail.GetDeviceBuffer()) + 1,
                    g,
                    c_stride,
                    guard,
                    static_cast<size_t>(m) * n,
                    sentinel,
                    false);
                hip_check(hipGetLastError());
            }
            hip_check(hipStreamSynchronize(stream.value));
            dfail.FromDevice(counts);
            vr.checked        = checks;
            vr.failed         = counts[0];
            vr.redzone_failed = counts[1];
            return vr;
        };
        if(batch)
        {
            prepare_gpu_reference();
            run_instance_ids_batch(
                opts,
                stream.value,
                probe_ext,
                [&](const ResolvedPlan& cp) {
                    plan                        = cp;
                    launch.expected_instance_id = cp.instance_id;
                    launch.workspace_bytes      = cp.workspace_bytes;
                    launch.workspace = cp.workspace_bytes > 0 ? dworkspace.GetDeviceBuffer() : nullptr;
                },
                launch_gemm,
                launch_ck,
                [&] { return opts.validate == 2 ? validate_cpu(0) : validate_gpu(); });
            std::cout << "SUMMARY result=PASS" << std::endl;
            return 0;
        }
        validated = validate_selected(opts, "int8_nt", "gpu", [&](int rep) {
            fill(rep);
            prepare_gpu_reference();
            return validate_gpu();
        });
    }
    else if(opts.validate == 2)
        validated = validate_selected(opts, "int8_nt", "cpu", validate_cpu);

    const PerfStats perf = run_timing_avg(opts, stream.value, launch_ck);
    emit_tuning_json(opts, plan, perf, validated.checked, validated.failed, validated.redzone_failed);
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}

int run_w8a8_int8_nt(const BenchOptions& opts)
{
    if(opts.output_dtype == "bf16")
        return run_w8a8_int8_nt_impl<ck_tile::bf16_t>(opts);
    if(opts.output_dtype == "fp16")
        return run_w8a8_int8_nt_impl<ck_tile::fp16_t>(opts);
    throw std::runtime_error("INT8 --output-dtype must be bf16 or fp16");
}
#endif

using ImplKey     = std::pair<std::string, std::string>;
using ImplHandler = std::function<int(const BenchOptions&)>;

const std::map<ImplKey, ImplHandler>& get_dispatch_table()
{
    static const std::map<ImplKey, ImplHandler> table = {
#if !defined(CK_TILE_GROUPED_GEMM_BENCH_INT8_ONLY)
        {{"fp16", "NN"}, run_fp16_v1},
        {{"fp16", "NT"}, run_fp16_v1},
        {{"bf16", "NN"}, run_bf16_v1},
        {{"bf16", "NT"}, run_bf16_v1},
#endif
#if !defined(CK_TILE_GROUPED_GEMM_BENCH_BF16_ONLY)
        {{"int8", "NN"}, run_w8a8_int8_nn},
        {{"int8", "NT"}, run_w8a8_int8_nt},
#endif
    };
    return table;
}

std::string unsupported_combination(const BenchOptions& opts)
{
    std::string message = "unsupported (dtype=" + opts.dtype + ", layout=" + opts.layout +
                          "); supported:";
    for(const auto& entry : get_dispatch_table())
        message += " " + entry.first.first + "/" + entry.first.second;
    return message;
}

} // namespace

int main(int argc, char* argv[])
{
    try
    {
        BenchOptions opts = parse_options(argc, argv);
        const auto& table = get_dispatch_table();
        if(!opts.cases_file.empty())
        {
            std::ifstream fin(opts.cases_file);
            if(!fin)
                throw std::runtime_error("failed to open --cases-file=" + opts.cases_file);
            std::string line;
            int failures = 0;
            size_t line_number = 0;
            while(std::getline(fin, line))
            {
                ++line_number;
                const auto first = line.find_first_not_of(" \t\r");
                if(first == std::string::npos || line[first] == '#')
                    continue;
                std::istringstream iss(line);
                std::string case_id;
                const bool parsed = static_cast<bool>(
                    iss >> case_id >> opts.dtype >> opts.layout >> opts.groups >> opts.m >>
                    opts.n >> opts.k);
                iss >> std::ws;
                if(!parsed || (iss.peek() != std::char_traits<char>::eof() && iss.peek() != '#') ||
                   opts.groups <= 0 || opts.m <= 0 || opts.n <= 0 || opts.k <= 0)
                {
                    ++failures;
                    std::cerr << "WARN cases file " << opts.cases_file << ':' << line_number
                              << ": invalid case; expected ID DTYPE LAYOUT and positive G M N K"
                              << '\n';
                    continue;
                }
                std::cout << "CASE id=" << case_id << " dtype=" << opts.dtype
                          << " layout=" << opts.layout << " g=" << opts.groups
                          << " m=" << opts.m << " n=" << opts.n << " k=" << opts.k << std::endl;
                try
                {
                    const auto it = table.find(ImplKey{opts.dtype, opts.layout});
                    if(it == table.end())
                        throw std::runtime_error(unsupported_combination(opts));
                    it->second(opts);
                }
                catch(const std::exception& e)
                {
                    ++failures;
                    std::cout << "SUMMARY result=FAIL reason=\"" << e.what() << "\"" << std::endl;
                }
            }
            return failures == 0 ? 0 : 1;
        }
        const auto it = table.find(ImplKey{opts.dtype, opts.layout});
        if(it == table.end())
        {
            throw std::runtime_error(unsupported_combination(opts));
        }
        return it->second(opts);
    }
    catch(const std::exception& e)
    {
        std::cerr << "SUMMARY result=FAIL reason=\"" << e.what() << "\"" << std::endl;
        return 1;
    }
}
