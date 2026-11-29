#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <iterator>
#include <type_traits>
#include <utility>

namespace sglang::model_qwen {
namespace {

struct OwnedConstraint {
    explicit OwnedConstraint(std::shared_ptr<const TokenConstraint> value);
    SglangModelConstraintV1 handle;
    mutable std::atomic_size_t references{1};
    std::shared_ptr<const TokenConstraint> constraint;
};

static_assert(std::is_standard_layout_v<OwnedConstraint>);

void retain(const void* context) {
    const auto& owner = *static_cast<const OwnedConstraint*>(context);
    owner.references.fetch_add(1, std::memory_order_relaxed);
}

void release(const void* context) {
    const auto* owner = static_cast<const OwnedConstraint*>(context);
    if (owner->references.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete owner;
    }
}

SglangQwenConstraintNodeV1 node(const void* context, int32_t index) {
    return static_cast<const OwnedConstraint*>(context)->constraint->node(index);
}

void borrow(const SglangModelConstraintV1* handle, SglangQwenConstraintV1* view) {
    const auto* owner = reinterpret_cast<const OwnedConstraint*>(handle);
    const auto& constraint = *owner->constraint;
    *view = {
        .context = owner,
        .retain = retain,
        .minimums = constraint.minimums(),
        .minimum_stride = TokenConstraint::minimum_stride(),
        .release = release,
        .node = node,
        .budget_error = constraint.budget_error(),
        .minimum_tokens = constraint.minimum_tokens(),
        .triggered = static_cast<int32_t>(constraint.is_triggered()),
        .wide_mask = static_cast<int32_t>(constraint.uses_wide_mask()),
        .regex = static_cast<int32_t>(constraint.is_regex()),
    };
}

OwnedConstraint::OwnedConstraint(std::shared_ptr<const TokenConstraint> value)
    : handle{borrow}, constraint(std::move(value)) {
}

constexpr int32_t eos_tokens[] = {end_of_text, end_of_message};

SglangModelProfileV1 profile_for(const Settings& config) {
    return {
        .checkpoint = bytes(config.checkpoint.native()),
        .served_name = bytes(model::qwen_served_name),
        .model_type = bytes(decoder::QwenTextModel::model_type),
        .architecture = bytes(decoder::QwenTextModel::architecture),
        .reasoning_parser = bytes(qwen_reasoning_parser),
        .tool_call_parser = bytes(qwen_tool_call_parser),
        .load_format = bytes("safetensors"),
        .weight_version = bytes("default"),
        .accelerator = bytes(config.accelerator),
        .vocab_size = model_vocab_size,
        .base_vocab_size = checkpoint_base_vocab_size,
        .context_limit = checkpoint_context,
        .eos_tokens = {eos_tokens, std::size(eos_tokens)},
        .vision_start = model::vision_start,
        .vision_end = model::vision_end,
        .image_pad = model::image_pad,
        .video_pad = model::video_pad,
        .has_image_understanding = 1,
        .has_audio_understanding = 0,
        .supports_inline_system = 0,
        .use_model_sampling_defaults = static_cast<int32_t>(config.use_model_sampling),
        .reasoning_enabled = static_cast<int32_t>(config.reasoning),
        .tool_calls_enabled = static_cast<int32_t>(config.tool_calls),
    };
}

}

SglangModelConstraintV1* make_constraint(std::shared_ptr<const TokenConstraint> constraint) {
    auto* owner = new OwnedConstraint(std::move(constraint));
    return &owner->handle;
}

void release_constraint(const SglangModelConstraintV1* constraint) noexcept {
    if (constraint != nullptr) {
        release(reinterpret_cast<const OwnedConstraint*>(constraint));
    }
}

State::State(Settings settings, RuntimeCalls calls)
    : config(std::move(settings)), runtime(calls), profile(profile_for(config)) {
}

std::unique_ptr<State> create_model(Settings config, RuntimeCalls runtime) {
    return std::make_unique<State>(std::move(config), runtime);
}

const Tokenizer& State::tokenizer() const {
    std::call_once(tokenizer_loaded, [this] {
        tokens = std::make_unique<const Tokenizer>(config.checkpoint / model::qwen_tokenizer_file);
    });
    return *tokens;
}

const ChatTemplate& State::chat_template() const {
    std::call_once(template_loaded, [this] { chat = load_qwen_chat_template(config.checkpoint); });
    return *chat;
}

const std::string& State::generation_config() const {
    std::call_once(generation_config_loaded, [this] {
        const auto path = config.checkpoint / "generation_config.json";
        if (!config.use_model_sampling || !std::filesystem::exists(path)) {
            config_json = "{}";
            return;
        }
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Cannot open checkpoint generation config: " + path.string());
        }
        std::string contents{std::istreambuf_iterator<char>(file), {}};
        if (json::parse(contents).object() == nullptr) {
            throw std::runtime_error("Expected a checkpoint generation config object");
        }
        config_json = std::move(contents);
    });
    return config_json;
}

std::string_view view(SglangStringV1 value) noexcept {
    return value.size == 0 ? std::string_view{} : std::string_view(value.data, value.size);
}

SglangStringV1 bytes(std::string_view value) noexcept {
    return {value.data(), value.size()};
}

SglangModelTokensV1 ids(const std::vector<TokenId>& tokens) noexcept {
    static_assert(std::is_same_v<std::make_signed_t<TokenId>, int32_t>);
    return {reinterpret_cast<const int32_t*>(tokens.data()), tokens.size()};
}

int status(SglangErrorV1* error, int code, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto size = std::min(message.size(), sizeof(error->message) - 1);
        if (size != 0) {
            std::memcpy(error->message, message.data(), size);
        }
        error->message[size] = '\0';
    }
    return code;
}

int current_exception(SglangErrorV1* error) noexcept {
    try {
        throw;
    } catch (const std::length_error& failure) {
        return status(error, SGLANG_MODEL_LENGTH, failure.what());
    } catch (const std::invalid_argument& failure) {
        return status(error, SGLANG_MODEL_INVALID, failure.what());
    } catch (const json::ParseError& failure) {
        return status(error, SGLANG_MODEL_INVALID, failure.what());
    } catch (const std::exception& failure) {
        return status(error, SGLANG_MODEL_ERROR, failure.what());
    } catch (...) {
        return status(error, SGLANG_MODEL_ERROR, "Unknown model error");
    }
}

int delivery(int result, SglangErrorV1* error) noexcept {
    return result == 0 ? SGLANG_MODEL_OK
                       : status(error, SGLANG_MODEL_CANCELLED, "Model output rejected");
}

json::OrderedObject chat_object(SglangStringV1 value) {
    auto parsed = json::parse(view(value), python_request_json);
    if (parsed.ordered_object() == nullptr) {
        throw std::invalid_argument("Expected a chat object");
    }
    return std::move(*parsed.ordered_object());
}

ChatTools read_tools(const SglangModelToolsV1& tools) {
    if (tools.choice < SGLANG_MODEL_TOOLS_NONE || tools.choice > SGLANG_MODEL_TOOLS_NAMED) {
        throw std::invalid_argument("Invalid chat tool choice");
    }
    ChatTools result;
    result.choice = static_cast<ChatToolChoice>(tools.choice);
    result.parallel = tools.parallel != 0;
    result.strict = tools.strict != 0;
    if (tools.tools.size != 0) {
        auto parsed = json::parse(view(tools.tools), python_request_json);
        if (parsed.array() == nullptr) {
            throw std::invalid_argument("Expected a list of chat tools");
        }
        result.tools = std::move(*parsed.array());
    }
    return result;
}

SglangModelToolsV1 tool_view(const ChatTools& tools, std::string& storage) {
    storage = model_wire_json(tools.tools);
    return {
        bytes(storage),
        static_cast<int32_t>(tools.choice),
        static_cast<int32_t>(tools.parallel),
        static_cast<int32_t>(tools.strict),
    };
}

}
