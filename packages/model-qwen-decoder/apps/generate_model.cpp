#include "sglang/model_qwen_decoder/detail/launch.h"
#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/decoder.h"
#include "sglang/runtime/backend/cuda_backend_policy.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <locale>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;

struct Arguments {
    std::filesystem::path checkpoint = "/data0/shared/Qwen3.8-27B-FP8";
    std::vector<int> prompt;
    sglang::DecoderOptions options;
    int device = 0;
    int warmup = 0;
    int tensor_parallel = 1;
    double gpu_memory_utilization = sglang::decoder::default_gpu_memory_utilization;
    int repeats = 1;
    bool help = false;
};

struct OptionValue {
    std::string_view option;
    std::string_view value;
};

void usage(std::ostream& output) {
    output << "Usage: sglang-generate (--prompt-ids ID,ID,... | --prompt-file FILE)\n"
           << "                       [--max-new-tokens N] [--stop-token ID] [--top-logits N]\n"
           << "                       [--plugin-manifest FILE]\n"
           << "                       [--mtp-steps N | --mtp-k N] (0–4, default 4)\n"
           << "                       [--temperature T] [--top-p P] [--top-k K]\n"
           << "                       [--min-p P] [--seed INTEGER]\n"
           << "                       [--warmup N] [--repeats N] [--checkpoint DIR] [--device N]\n"
           << "                       [--tp N] (1 or 2; default 1)\n"
           << "                       [--gpu-memory-utilization FRACTION] (default "
           << sglang::decoder::default_gpu_memory_utilization << ")\n"
           << "The checkpoint defaults to /data0/shared/Qwen3.8-27B-FP8. "
              "Device is a CUDA ordinal.\n"
           << "Prompt IDs may be separated by commas or whitespace. Results are written as JSON.\n";
}

int positive_or_zero(OptionValue argument) {
    const auto [option, input] = argument;
    int value = 0;
    const auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    if (input.empty() || result.ec != std::errc{} || result.ptr != input.end() || value < 0) {
        throw std::invalid_argument("Expected a nonnegative integer for " + std::string(option));
    }
    return value;
}

template <typename Number> Number number(OptionValue argument) {
    const auto [option, input] = argument;
    Number value{};
    const auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    if (result.ec != std::errc{} || result.ptr != input.end()) {
        throw std::invalid_argument("Invalid number for " + std::string(option));
    }
    return value;
}

bool parse_sampling(OptionValue argument, sglang::DecoderOptions& options) {
    const auto option = argument.option;
    if (option == "--temperature") {
        options.temperature = number<double>(argument);
        if (!std::isfinite(options.temperature) || options.temperature < 0) {
            throw std::invalid_argument("Expected finite --temperature >= 0");
        }
    } else if (option == "--top-p") {
        options.top_p = number<double>(argument);
        if (options.top_p <= 0 || options.top_p > 1 || std::isnan(options.top_p)) {
            throw std::invalid_argument("Expected --top-p in (0, 1]");
        }
    } else if (option == "--top-k") {
        options.top_k = number<std::int64_t>(argument);
        if (options.top_k != -1 && options.top_k < 1) {
            throw std::invalid_argument("Expected --top-k of -1 or at least 1");
        }
    } else if (option == "--min-p") {
        options.min_p = number<double>(argument);
        if (options.min_p < 0 || options.min_p > 1 || std::isnan(options.min_p)) {
            throw std::invalid_argument("Expected --min-p in [0, 1]");
        }
    } else if (option == "--seed") {
        options.seed = number<std::int64_t>(argument);
    } else {
        return false;
    }
    return true;
}

std::vector<int> parse_ids(std::string_view input) {
    constexpr std::string_view separators = ", \t\n\r\f\v";
    constexpr auto whitespace = separators.substr(1);
    std::vector<int> ids;
    auto start = input.find_first_not_of(whitespace);
    while (start != std::string_view::npos) {
        const auto end = input.find_first_of(separators, start);
        ids.push_back(positive_or_zero({"prompt token", input.substr(start, end - start)}));
        start = input.find_first_not_of(whitespace, end);
        if (start != std::string_view::npos && input[start] == ',') {
            start = input.find_first_not_of(whitespace, start + 1);
            if (start == std::string_view::npos) {
                throw std::invalid_argument("Missing prompt token after comma");
            }
        }
    }
    return ids;
}

std::vector<int> read_prompt(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open prompt file " + path.string());
    }
    const std::string text(std::istreambuf_iterator<char>{input}, {});
    return parse_ids(text);
}

void apply_option(Arguments& arguments, OptionValue argument) {
    const auto [option, value] = argument;
    if (option == "--checkpoint") {
        arguments.checkpoint = value;
    } else if (option == "--max-new-tokens") {
        arguments.options.max_new_tokens = positive_or_zero(argument);
    } else if (option == "--stop-token") {
        arguments.options.stop_token_id = positive_or_zero(argument);
    } else if (option == "--top-logits") {
        arguments.options.top_logits = positive_or_zero(argument);
    } else if (option == "--mtp-steps" || option == "--mtp-k") {
        arguments.options.mtp_steps = positive_or_zero(argument);
        if (arguments.options.mtp_steps > sglang::decoder_max_mtp_steps) {
            throw std::invalid_argument("Expected --mtp-steps in [0, 4]");
        }
    } else if (option == "--warmup") {
        arguments.warmup = positive_or_zero(argument);
    } else if (option == "--repeats") {
        arguments.repeats = positive_or_zero(argument);
    } else if (option == "--device") {
        arguments.device = positive_or_zero(argument);
    } else if (option == "--tp") {
        arguments.tensor_parallel = positive_or_zero(argument);
        if (arguments.tensor_parallel == 0 || arguments.tensor_parallel > 2) {
            throw std::invalid_argument("Expected --tp in [1, 2]");
        }
    } else if (option == "--gpu-memory-utilization") {
        const auto fraction = number<double>(argument);
        if (!std::isfinite(fraction) || fraction <= 0.0 || fraction > 1.0) {
            throw std::invalid_argument("Expected --gpu-memory-utilization in (0, 1]");
        }
        arguments.gpu_memory_utilization = fraction;
    } else if (!parse_sampling(argument, arguments.options)) {
        throw std::invalid_argument("Unknown option " + std::string(option));
    }
}

Arguments parse_arguments(int argc, const char* const* argv) {
    Arguments arguments;
    arguments.options.mtp_steps = 4;
    bool have_prompt = false;
    for (int index = 1; index < argc; ++index) {
        const std::string_view option = argv[index];
        if (option == "--help" || option == "-h") {
            arguments.help = true;
            return arguments;
        }
        ++index;
        if (index == argc) {
            throw std::invalid_argument("Missing argument for " + std::string(option));
        }
        const std::string_view value = argv[index];
        if (option == "--prompt-ids" || option == "--prompt-file") {
            if (have_prompt) {
                throw std::invalid_argument("Specify one prompt");
            }
            arguments.prompt = option == "--prompt-ids" ? parse_ids(value) : read_prompt(value);
            have_prompt = true;
        } else {
            apply_option(arguments, {option, value});
        }
    }
    if (arguments.prompt.empty() || arguments.repeats == 0) {
        throw std::invalid_argument("A nonempty prompt and at least one repetition are required");
    }
    return arguments;
}

template <typename Values, typename WriteValue>
void write_array(std::ostream& output, const Values& values, WriteValue write_value) {
    output << '[';
    bool first = true;
    for (const auto& value : values) {
        if (!first) {
            output << ',';
        }
        first = false;
        write_value(output, value);
    }
    output << ']';
}

template <typename Value> void write_number(std::ostream& output, Value value) {
    output << value;
}

void write_logit(std::ostream& output, const sglang::DecoderLogit& entry) {
    output << "{\"token_id\":" << entry.token_id << ",\"logit\":";
    if (std::isfinite(entry.logit)) {
        output << entry.logit;
    } else {
        output << "null";
    }
    output << '}';
}

void write_step(std::ostream& output, const std::vector<sglang::DecoderLogit>& step) {
    write_array(output, step, write_logit);
}

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

struct Measurements {
    sglang::DecoderResult result;
    std::vector<double> samples;
    std::size_t peak_bytes = 0;
    std::size_t output_tokens = 0;
    double elapsed_ms = 0;
};

Measurements measure(const sglang::Decoder& decoder, const Arguments& arguments) {
    Measurements measured;
    const bool repeatable = !arguments.options.samples() || arguments.options.seed.has_value();
    for (int index = 0; index < arguments.warmup; ++index) {
        const auto result = decoder.generate(arguments.prompt, arguments.options);
        measured.peak_bytes = std::max(measured.peak_bytes, result.peak_device_allocation_bytes);
    }
    for (int index = 0; index < arguments.repeats; ++index) {
        const auto start = Clock::now();
        auto result = decoder.generate(arguments.prompt, arguments.options);
        const double elapsed = milliseconds(Clock::now() - start);
        measured.samples.push_back(elapsed);
        measured.elapsed_ms += elapsed;
        measured.output_tokens += result.output_token_ids.size();
        measured.peak_bytes = std::max(measured.peak_bytes, result.peak_device_allocation_bytes);
        if (index == 0) {
            measured.result = std::move(result);
        } else if (repeatable && (result.output_token_ids != measured.result.output_token_ids ||
                                  result.finish_reason != measured.result.finish_reason)) {
            throw std::runtime_error("Output changed between identical seeded or greedy requests");
        }
    }
    return measured;
}

void write_result(const Arguments& arguments, const Measurements& measured,
                  const sglang::Decoder& decoder, double load_ms) {
    const auto& result = measured.result;
    const bool stopped = result.finish_reason == sglang::DecoderFinishReason::stop;
    const double seconds = measured.elapsed_ms * 0.001;
    const double rate = seconds == 0 ? 0 : static_cast<double>(measured.output_tokens) / seconds;
    const bool tc_prefill = decoder.backend_policy().tensor_core_prefill;
    auto& output = std::cout;
    output.imbue(std::locale::classic());
    output << std::setprecision(12);
    output << "{\"prompt_token_ids\":";
    write_array(output, arguments.prompt, write_number<int>);
    output << ",\"output_token_ids\":";
    write_array(output, result.output_token_ids, write_number<int>);
    output << R"(,"finish_reason":")" << (stopped ? "stop" : "length") << '"';
    if (arguments.options.top_logits > 0) {
        output << ",\"step_top_logits\":";
        write_array(output, result.step_top_logits, write_step);
    }
    if (arguments.options.mtp_steps != 0) {
        output << ",\"mtp_drafted_tokens\":" << result.mtp_drafted_tokens
               << ",\"mtp_accepted_tokens\":" << result.mtp_accepted_tokens
               << ",\"mtp_rounds\":" << result.mtp_rounds;
    }
    output << ",\"device\":" << arguments.device
           << ",\"tensor_parallel\":" << arguments.tensor_parallel
           << ",\"warmup\":" << arguments.warmup << ",\"repeats\":" << arguments.repeats
           << ",\"load_ms\":" << load_ms << R"(,"fp8_prefill":")"
           << (tc_prefill ? "tensor-core" : "exact") << R"(","mtp_int8_head":)"
           << (decoder.has_int8_draft_head() ? "true" : "false")
           << ",\"certified_int8_verify_head\":"
           << (decoder.has_certified_vocab() ? "true" : "false")
           << ",\"model_device_allocation_bytes\":" << decoder.model_device_allocation_bytes()
           << ",\"peak_device_allocation_bytes\":" << measured.peak_bytes
           << ",\"output_tokens_per_second\":" << rate << ",\"request_ms\":";
    write_array(output, measured.samples, write_number<double>);
    output << "}\n";
}

}

int sglang::model_qwen::run_generate(const void* context, const SglangPluginArgsV1* args,
                                     SglangErrorV1* error) {
    try {
        const auto arguments = parse_arguments(args->argc, args->argv);
        if (arguments.help) {
            usage(std::cout);
            return SGLANG_MODEL_OK;
        }
        const auto& runtime = *static_cast<const Runtime*>(context);
        const decoder::CudaExecutionScope execution(runtime.providers.execution);
        const decoder::SequenceCacheScope cache(runtime.providers.cache);
        const auto start = Clock::now();
        const Decoder model(arguments.checkpoint, arguments.device,
                            arguments.options.mtp_steps != 0, arguments.tensor_parallel,
                            {arguments.gpu_memory_utilization, runtime.providers.parallel});
        print_tp_receipt(model);
        const double load_ms = milliseconds(Clock::now() - start);
        const auto measured = measure(model, arguments);
        write_result(arguments, measured, model, load_ms);
        model.quiesce();
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}
