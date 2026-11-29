#include "sglang/model_qwen/detail/plugin/model_runtime.h"

#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"
#include "sglang/decoder.h"

#include <charconv>
#include <cmath>

namespace sglang::model_qwen {
namespace {

int integer(std::string_view text, const char* error, int minimum, int maximum) {
    int result{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || result < minimum ||
        result > maximum) {
        throw std::invalid_argument(error);
    }
    return result;
}

double utilization(std::string_view text) {
    double result{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        !std::isfinite(result) || result <= 0 || result > 1) {
        throw std::invalid_argument("Expected --gpu-memory-utilization in (0, 1]");
    }
    return result;
}

bool takes_value(std::string_view key) {
    return key == "--checkpoint" || key == "--device" || key == "--tp" || key == "--mtp-steps" ||
           key == "--mtp-k" || key == "--gpu-memory-utilization" || key == "--sampling-defaults" ||
           key == "--reasoning-parser" || key == "--tool-call-parser";
}

struct Option {
    std::string_view key;
    std::string_view value;
};

void apply(RuntimeSettings& settings, Option option) {
    const auto [key, value] = option;
    if (key == "--checkpoint") {
        settings.serving.checkpoint = value;
    } else if (key == "--device") {
        settings.device = integer(value, "Expected a CUDA device ordinal", 0, INT32_MAX);
    } else if (key == "--tp") {
        settings.ranks = integer(value, "Expected --tp in [1, 2]", 1, 2);
    } else if (key == "--mtp-steps" || key == "--mtp-k") {
        settings.mtp_steps =
            integer(value, "Expected --mtp-steps in [0, 4]", 0, decoder_max_mtp_steps);
    } else if (key == "--gpu-memory-utilization") {
        settings.utilization = utilization(value);
    } else if (key == "--sampling-defaults") {
        if (value != "model" && value != "openai") {
            throw std::invalid_argument("Expected --sampling-defaults model or openai");
        }
        settings.serving.use_model_sampling = value == "model";
    } else if (key == "--reasoning-parser") {
        if (value != qwen_reasoning_parser && value != "none") {
            throw std::invalid_argument("Expected --reasoning-parser qwen3 or none");
        }
        settings.serving.reasoning = value == qwen_reasoning_parser;
        settings.serving.text_chat_reasoning = settings.serving.reasoning;
    } else if (key == "--tool-call-parser") {
        if (value != qwen_tool_call_parser) {
            throw std::invalid_argument("Expected --tool-call-parser qwen3_coder");
        }
        settings.serving.tool_calls = true;
    }
}

}

RuntimeSettings parse_runtime_settings(const SglangPluginArgsV1& args) {
    RuntimeSettings result;
    result.serving.checkpoint = "/data0/shared/Qwen3.8-27B-FP8";
    for (int index = 1; index < args.argc; ++index) {
        const std::string_view key(args.argv[index]);
        if (key == "--help" || key == "-h") {
            result.help = true;
            return result;
        }
        if (takes_value(key)) {
            ++index;
            if (index == args.argc) {
                throw std::invalid_argument("Missing value for " + std::string(key));
            }
            apply(result, {key, args.argv[index]});
        }
    }
    return result;
}

}
