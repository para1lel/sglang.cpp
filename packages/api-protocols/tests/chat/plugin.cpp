#include "sglang/api_protocols/testing/chat/batch.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/server/deepseek_v41_protocol.h"
#include "sglang/sequence_cache_api.h"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace {

int fail(SglangErrorV1* error, const char* message) {
    return sglang::model_qwen::status(error, SGLANG_MODEL_ERROR, message);
}

template <class ModelContext>
int encode_excluding(ModelContext instance, SglangStringV1 text, size_t limit,
                     const SglangModelLiteralV1* literals, size_t count,
                     SglangModelTokenSinkV1 sink, void* output, SglangErrorV1* error) {
    using namespace sglang::model_qwen;
    try {
        std::vector<std::pair<size_t, size_t>> ranges;
        ranges.reserve(count);
        for (const auto& range : std::span(literals, count)) {
            ranges.emplace_back(range.begin, range.end);
        }
        const auto& tokenizer = static_cast<const State*>(instance)->tokenizer();
        const auto tokens = tokenizer.encode_excluding(view(text), limit, ranges);
        return delivery(sink(output, ids(tokens)), error);
    } catch (...) {
        return current_exception(error);
    }
}

const SglangModelV1& deepseek_model_api() {
    static const auto api = [] {
        using namespace sglang::deepseek_v41;
        auto model = sglang::model_qwen::model_api();
        model.normalize_chat = normalize_chat;
        model.is_chat_template_option = is_chat_template_option;
        model.select_chat_tools = select_chat_tools;
        model.render_chat = render_chat;
        model.prepare_output = prepare_output;
        model.parser_create = parser_create;
        model.parser_push = parser_push;
        model.parser_finish = parser_finish;
        model.parser_calls = parser_calls;
        model.parser_release = parser_release;
        model.separate_reasoning = separate_reasoning;
        model.parse_tool_calls = parse_tool_calls;
        model.text_chat_reasoning = text_chat_reasoning;
        model.render_chat_with_retention = render_chat_with_retention;
        model.render_chat_with_literals = render_chat_with_literals;
        model.encode_excluding = encode_excluding<void*>;
        return model;
    }();
    return api;
}

void use_deepseek(sglang::model_qwen::State& model) {
    using sglang::model_qwen::bytes;
    static constexpr int32_t eos = 1;
    std::call_once(model.tokenizer_loaded, [&] {
        model.tokens = std::make_unique<const sglang::Tokenizer>(
            model.config.checkpoint / "tokenizer.json", sglang::TokenizerProfile::deepseek_v41);
    });
    auto& profile = model.profile;
    profile.served_name = bytes("DeepSeek-V4.1-Flash");
    profile.model_type = bytes("deepseek_v41");
    profile.architecture = bytes("DeepseekV41ForCausalLM");
    profile.reasoning_parser = profile.tool_call_parser = bytes("deepseek_v41");
    const auto vocab_size = static_cast<int32_t>(model.tokenizer().vocab_size());
    profile.vocab_size = profile.base_vocab_size = vocab_size;
    profile.context_limit = 1048576;
    profile.eos_tokens = {&eos, 1};
    profile.vision_start = profile.vision_end = profile.image_pad = profile.video_pad = -1;
    profile.supports_inline_system = 1;
    profile.reasoning_enabled = profile.tool_calls_enabled = 1;
}

const void* fixture_model_api(const sglang::model_qwen::State& model) {
    if (sglang::model_qwen::view(model.profile.model_type) == "deepseek_v41") {
        return &deepseek_model_api();
    }
    if (std::getenv("SGLANG_TEST_LEGACY_MODEL_ABI") == nullptr) {
        return &sglang::model_qwen::model_api();
    }
    constexpr auto size = offsetof(SglangModelV1, text_chat_reasoning);
    alignas(SglangModelV1) static const auto legacy = [] {
        std::array<std::byte, size> storage{};
        auto api = sglang::model_qwen::model_api();
        api.struct_size = size;
        std::memcpy(storage.data(), &api, size);
        return storage;
    }();
    return legacy.data();
}

sglang::model_qwen::Settings settings(const SglangPluginArgsV1& args) {
    sglang::model_qwen::Settings settings;
    settings.accelerator = "";
    for (int index = 0; index + 1 < args.argc; ++index) {
        const std::string_view flag = args.argv[index];
        const std::string_view value = args.argv[index + 1];
        if (flag == "--checkpoint") {
            settings.checkpoint = value;
        } else if (flag == "--sampling-defaults") {
            settings.use_model_sampling = value == "model";
        } else if (flag == "--reasoning-parser") {
            settings.reasoning = value == "qwen3";
            settings.text_chat_reasoning = value != "none";
        } else if (flag == "--tool-call-parser") {
            settings.tool_calls = value == "qwen3_coder";
        } else {
            continue;
        }
        ++index;
    }
    if (settings.checkpoint.empty()) {
        throw std::invalid_argument("Missing --checkpoint");
    }
    return settings;
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    try {
        SglangCapabilityV1 cache{};
        if (host->resolve(host->context, SGLANG_SEQUENCE_CACHE_CAPABILITY, &cache, error) !=
                SGLANG_RESOLVE_FOUND ||
            cache.api == nullptr) {
            return fail(error, "Missing sequence-cache capability for CPU model fixture");
        }
        auto model = sglang::model_qwen::create_model(settings(*args));
        if (std::getenv("SGLANG_TEST_DEEPSEEK_V41") != nullptr) {
            use_deepseek(*model);
        }
        *instance = new sglang::test::BatchContext{std::move(model), cache};
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

int stop(void* instance, SglangErrorV1* error) {
    if (instance == nullptr) {
        return fail(error, "Missing CPU model instance");
    }
    delete static_cast<sglang::test::BatchContext*>(instance);
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) {
    if (std::string_view(name) == SGLANG_MODEL_CAPABILITY) {
        const auto& fixture = *static_cast<const sglang::test::BatchContext*>(instance);
        *capability = {fixture_model_api(*fixture.model), fixture.model.get()};
    } else if (std::string_view(name) == SGLANG_MODEL_BATCH_CAPABILITY) {
        *capability = {&sglang::test::batch_api(), instance};
    } else {
        return fail(error, "Unknown chat fixture capability");
    }
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};

constexpr SglangDependencyV1 requirements[]{
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^2.0.0"},
};

constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "chat-model-fixture",
    "1.0.0",
    capabilities,
    std::size(capabilities),
    requirements,
    std::size(requirements),
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};

}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}
