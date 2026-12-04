#include "sglang/model_deepseek_v41/detail/runtime.h"

#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/model_deepseek_v41/detail/megamoe.h"
#include "sglang/model_deepseek_v41/device.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace sglang::deepseek_v41 {
namespace {

template <class T> T numeric(std::string_view text) {
    T result{};
    const auto* begin = text.data();
    const auto* end = begin + text.size();
    const auto parsed = std::from_chars(begin, end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Invalid DeepSeek numeric option: " + std::string(text));
    return result;
}

bool model_option(std::string_view key) {
    constexpr std::string_view keys[]{
        "--checkpoint",
        "--device",
        "--tp",
        "--dp",
        "--ep",
        "--mtp-steps",
        "--mtp-k",
        "--dep-mtp-steps",
        "--gpu-memory-utilization",
        "--sampling-defaults",
        "--reasoning-parser",
        "--tool-call-parser",
    };
    return std::ranges::find(keys, key) != std::end(keys);
}

struct ModelOption {
    std::string_view key;
    std::string_view value;
};

void apply_sampling(Settings& settings, ModelOption option) {
    const auto [key, value] = option;
    if (key == "--gpu-memory-utilization") {
        settings.utilization = numeric<double>(value);
        if (settings.utilization <= 0 || settings.utilization > 1 ||
            !std::isfinite(settings.utilization))
            throw std::invalid_argument("Expected --gpu-memory-utilization in (0, 1]");
    } else if (key == "--sampling-defaults") {
        if (value != "model" && value != "openai")
            throw std::invalid_argument("Expected --sampling-defaults model or openai");
        settings.model_sampling = value == "model";
    } else if (value != "deepseek_v41") {
        throw std::invalid_argument("Expected deepseek_v41 for " + std::string(key));
    }
}

void apply(Settings& settings, ModelOption option) {
    const auto [key, value] = option;
    if (key == "--checkpoint") {
        if (value.empty())
            throw std::invalid_argument("Empty DeepSeek checkpoint path");
        settings.checkpoint = value;
    } else if (key == "--device") {
        settings.device = numeric<int>(value);
        if (settings.device < 0)
            throw std::invalid_argument("Expected a nonnegative CUDA device ordinal");
    } else if (key == "--tp" || key == "--dp" || key == "--ep") {
        if (numeric<int>(value) != (key == "--tp" ? 1 : dep_ranks))
            throw std::invalid_argument("DeepSeek-V4.1-Flash requires TP1, DP4 and EP4");
    } else if (key == "--mtp-steps" || key == "--mtp-k" || key == "--dep-mtp-steps") {
        settings.draft_steps = numeric<int>(value);
        if (settings.draft_steps != 0 && settings.draft_steps != 5)
            throw std::invalid_argument("DeepSeek DSpark steps must be 0 or 5");
    } else {
        apply_sampling(settings, option);
    }
}

const SglangDepV1& transport_api(SglangCapabilityV1 transport) {
    const auto* api = static_cast<const SglangDepV1*>(transport.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->place == nullptr ||
        api->create == nullptr || api->exchange == nullptr || api->quiesce == nullptr ||
        api->destroy == nullptr)
        throw std::invalid_argument("Incompatible DeepSeek DEP transport capability");
    return *api;
}

std::array<int, dep_ranks> placement(const SglangDepV1& dep, void* context, int primary) {
    std::array<int, dep_ranks> devices{};
    SglangErrorV1 error{};
    if (dep.place(context, primary, devices.data(), &error) != 0)
        throw std::runtime_error(error.message);
    return devices;
}

std::string read_generation_defaults(const std::filesystem::path& checkpoint) {
    const auto path = checkpoint / "generation_config.json";
    if (!std::filesystem::exists(path))
        return "{}";
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

const char* storage_dtype(WeightFormat format) {
    switch (format) {
    case WeightFormat::bf16:
        return "BF16";
    case WeightFormat::fp32:
        return "F32";
    case WeightFormat::mxfp8:
        return "F8_E4M3";
    case WeightFormat::mxfp4:
        return "I8";
    }
    return "unknown";
}

void report_packed_ffn(int rank) {
    std::cerr << ("DeepSeek-V4.1-Flash rank=" + std::to_string(rank) +
                  " tensor=layers.0.ffn layout=deep_gemm_mega_moe experts=96 shared_experts=1" +
                  " routed_dtype=MXFP4 shared_dtype=MXFP8\n");
}

void report_tensor(int rank, const RankWeights& weights, const std::string& name) {
    const auto& tensor = weights.at(name);
    const int storage_cols = tensor.format == WeightFormat::mxfp4 ? tensor.cols / 2 : tensor.cols;
    std::cerr << ("DeepSeek-V4.1-Flash rank=" + std::to_string(rank) + " tensor=" + name +
                  " shape=[" + std::to_string(tensor.rows) + ',' + std::to_string(storage_cols) +
                  "] dtype=" + storage_dtype(tensor.format) + '\n');
}

void report_checkpoint(const Runtime& runtime) {
    std::cerr << ("DeepSeek-V4.1-Flash checkpoint=" + runtime.checkpoint_path +
                  " identity=" + runtime.checkpoint.identity() +
                  " tp=1 dp=" + std::to_string(dep_ranks) + " ep=" + std::to_string(dep_ranks) +
                  " dspark=" + std::to_string(runtime.settings.draft_steps) + '\n');
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const auto& weights = runtime.checkpoint.rank(rank);
        std::cerr << ("DeepSeek-V4.1-Flash rank=" + std::to_string(rank) +
                      " cuda_device=" + std::to_string(weights.device()) +
                      " loaded_bytes=" + std::to_string(weights.bytes()) + '\n');
        report_tensor(rank, weights, "layers.0.attn.wq_a.weight");
        if (runtime.checkpoint.target_ffn() == TargetFfn::mega_moe) {
            report_packed_ffn(rank);
        } else {
            report_tensor(rank, weights,
                          "layers.0.ffn.experts." + std::to_string(rank * 96) + ".w1.weight");
        }
        report_tensor(rank, weights, "layers.1.engram.embed.weight");
        if (runtime.settings.draft_steps != 0)
            report_tensor(rank, weights, "mtp.0.main_proj.weight");
    }
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    *instance = nullptr;
    try {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        const auto startup = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        auto settings = read_settings(*args);
        SglangCapabilityV1 transport{};
        if (host->resolve(host->context, SGLANG_DEP_CAPABILITY, &transport, error) !=
            SGLANG_RESOLVE_FOUND)
            return SGLANG_MODEL_ERROR;
        SglangCapabilityV1 native_ops{};
        if (host->resolve(host->context, SGLANG_OPS_DEEPSEEK_V41_CAPABILITY, &native_ops, error) !=
            SGLANG_RESOLVE_FOUND)
            return SGLANG_MODEL_ERROR;
        SglangCapabilityV1 execution{};
        if (host->resolve(host->context, SGLANG_CUDA_EXECUTION_CAPABILITY, &execution, error) !=
            SGLANG_RESOLVE_FOUND)
            return SGLANG_MODEL_ERROR;
        *instance =
            new Runtime(std::move(settings), transport, Operators(native_ops), execution, startup);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int stop(void* instance, SglangErrorV1* error) {
    delete static_cast<Runtime*>(instance);
    return set_model_error(error, SGLANG_MODEL_OK, {});
}

int capability(void* instance, const char* name, SglangCapabilityV1* output, SglangErrorV1* error) {
    const std::string_view key(name);
    if (key == SGLANG_MODEL_CAPABILITY) {
        *output = {&serving_api(), instance};
    } else if (key == SGLANG_MODEL_BATCH_CAPABILITY) {
        *output = {&batch_api().base, instance};
    } else {
        return set_model_error(error, SGLANG_MODEL_INVALID, "Unknown DeepSeek model capability");
    }
    return SGLANG_MODEL_OK;
}

int validate_args(const SglangPluginArgsV1* args, SglangErrorV1* error) {
    try {
        static_cast<void>(read_settings(*args));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_DEP_CAPABILITY, "^1.0.0"},
    {SGLANG_OPS_DEEPSEEK_V41_CAPABILITY, "^2.0.0"},
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^2.0.0"},
};
constexpr char usage[] = "DeepSeek-V4.1-Flash: [--checkpoint PATH] [--device ORDINAL]"
                         " [--tp 1] [--dp 4] [--ep 4] [--dep-mtp-steps 0|5]\n";
const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-deepseek-v41",
    "1.0.0",
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    capability,
    validate_args,
    usage,
};

}

size_t memory_budget(size_t capacity, double utilization) noexcept {
    return static_cast<size_t>(static_cast<double>(capacity) * utilization);
}

Settings read_settings(const SglangPluginArgsV1& args) {
    Settings settings;
    if (const auto* value = std::getenv("SGLANG_DEEPSEEK_V41_FORCE_HOST_SAMPLING"))
        settings.force_host_sampling = std::string_view(value) == "1";
    for (int index = 1; index < args.argc; ++index) {
        const std::string_view key(args.argv[index]);
        if (key == "--trace-batches") {
            settings.trace_batches = true;
            continue;
        }
        if (!model_option(key))
            continue;
        if (++index == args.argc)
            throw std::invalid_argument("Missing value for " + std::string(key));
        apply(settings, {key, args.argv[index]});
    }
    return settings;
}

Runtime::Runtime(Settings config, SglangCapabilityV1 transport, Operators native_ops,
                 SglangCapabilityV1 cuda_execution, uint64_t startup_time)
    : settings(std::move(config)), operators(native_ops), dep(transport_api(transport)),
      dep_context(transport.context), execution(cuda_execution),
      devices(placement(dep, dep_context, settings.device)),
      tokenizer(settings.checkpoint / "tokenizer.json", TokenizerProfile::deepseek_v41),
      checkpoint(settings.checkpoint, devices, select_target_ffn(devices),
                 settings.draft_steps != 0, execution, settings.utilization),
      checkpoint_path(settings.checkpoint.native()),
      generation_defaults(read_generation_defaults(settings.checkpoint)), startup(startup_time) {
    profile = {
        .checkpoint = bytes(checkpoint_path),
        .served_name = bytes("DeepSeek-V4.1-Flash"),
        .model_type = bytes("deepseek_v41"),
        .architecture = bytes("DeepseekV41ForCausalLM"),
        .reasoning_parser = bytes("deepseek_v41"),
        .tool_call_parser = bytes("deepseek_v41"),
        .load_format = bytes("safetensors"),
        .weight_version = bytes(checkpoint.identity()),
        .accelerator = bytes("cuda"),
        .vocab_size = vocabulary,
        .base_vocab_size = vocabulary,
        .context_limit = max_positions,
        .eos_tokens = {&eos_id, 1},
        .vision_start = -1,
        .vision_end = -1,
        .image_pad = image_token_id,
        .video_pad = -1,
        .has_image_understanding = 1,
        .has_audio_understanding = 0,
        .supports_inline_system = 1,
        .use_model_sampling_defaults = static_cast<int32_t>(settings.model_sampling),
        .reasoning_enabled = 1,
        .tool_calls_enabled = 1,
    };
    report_checkpoint(*this);
}

SglangStringV1 bytes(std::string_view value) noexcept {
    return {value.data(), value.size()};
}

std::string_view view(SglangStringV1 value) noexcept {
    return value.size == 0 ? std::string_view{} : std::string_view(value.data, value.size);
}

int set_model_error(SglangErrorV1* error, int result, std::string_view message) noexcept {
    if (error != nullptr) {
        const size_t length = std::min(message.size(), sizeof(error->message) - 1);
        if (length != 0)
            std::memcpy(error->message, message.data(), length);
        error->message[length] = '\0';
    }
    return result;
}

int exception_status(SglangErrorV1* error) noexcept {
    try {
        throw;
    } catch (const std::invalid_argument& failure) {
        return set_model_error(error, SGLANG_MODEL_INVALID, failure.what());
    } catch (const std::exception& failure) {
        return set_model_error(error, SGLANG_MODEL_ERROR, failure.what());
    } catch (...) {
        return set_model_error(error, SGLANG_MODEL_ERROR, "Unknown DeepSeek model failure");
    }
}

int deliver(int result, SglangErrorV1* error) noexcept {
    return result == 0
               ? SGLANG_MODEL_OK
               : set_model_error(error, SGLANG_MODEL_ERROR, "DeepSeek output consumer failed");
}

const void* identity(const void* instance) noexcept {
    return instance;
}

}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::deepseek_v41::plugin;
}
