#include "sglang/model_qwen/detail/plugin/model_runtime.h"

#include "sglang/decoder.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sglang::model_qwen {
namespace {

int parse_int(std::string_view s, const char* err, int lo, int hi) {
    int v{};
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || v < lo || v > hi)
        throw std::invalid_argument(err);
    return v;
}

double parse_util(std::string_view s) {
    double v{};
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !std::isfinite(v) || v <= 0 || v > 1)
        throw std::invalid_argument("Expected --gpu-memory-utilization in (0, 1]");
    return v;
}

bool takes_value(std::string_view k) {
    return k == "--checkpoint" || k == "--device" || k == "--tp" || k == "--mtp-steps" ||
           k == "--mtp-k" || k == "--gpu-memory-utilization" || k == "--sampling-defaults" ||
           k == "--reasoning-parser" || k == "--tool-call-parser";
}

void apply_setting(std::string_view k, RuntimeSettings& r, std::string_view v) {
    if (k == "--checkpoint") {
        r.serving.checkpoint = v;
    } else if (k == "--device") {
        r.device = parse_int(v, "Expected a CUDA device ordinal", 0, INT32_MAX);
    } else if (k == "--tp") {
        r.ranks = parse_int(v, "Expected --tp in [1, 2]", 1, 2);
    } else if (k == "--mtp-steps" || k == "--mtp-k") {
        r.mtp_steps = parse_int(v, "Expected --mtp-steps in [0, 4]", 0, decoder_max_mtp_steps);
    } else if (k == "--gpu-memory-utilization") {
        r.utilization = parse_util(v);
    } else if (k == "--sampling-defaults") {
        if (v != "model" && v != "openai")
            throw std::invalid_argument("Expected --sampling-defaults model or openai");
        r.serving.use_model_sampling = v == "model";
    } else if (k == "--reasoning-parser") {
        if (v != qwen_reasoning_parser && v != "none")
            throw std::invalid_argument("Expected --reasoning-parser qwen3 or none");
        r.serving.reasoning = r.serving.text_chat_reasoning = v == qwen_reasoning_parser;
    } else if (k == "--tool-call-parser") {
        if (v != qwen_tool_call_parser)
            throw std::invalid_argument("Expected --tool-call-parser qwen3_coder");
        r.serving.tool_calls = true;
    }
}
}

RuntimeSettings parse_runtime_settings(const SglangPluginArgsV1& args) {
    RuntimeSettings r;
    r.serving.checkpoint = "/data0/shared/Qwen3.8-27B-FP8";
    for (int i = 1; i < args.argc; ++i) {
        const std::string_view k(args.argv[i]);
        if (k == "--help" || k == "-h") {
            r.help = true;
            return r;
        }
        if (!takes_value(k))
            continue;
        if (++i == args.argc)
            throw std::invalid_argument("Missing value for " + std::string(k));
        apply_setting(k, r, std::string_view(args.argv[i]));
    }
    return r;
}
}
