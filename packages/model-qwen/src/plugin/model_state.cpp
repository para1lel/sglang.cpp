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
    explicit OwnedConstraint(std::shared_ptr<const TokenConstraint> v)
        : handle{borrow}, constraint(std::move(v)) {
    }
    static void retain(const void* c) {
        static_cast<const OwnedConstraint*>(c)->references.fetch_add(1, std::memory_order_relaxed);
    }
    static void release(const void* c) {
        const auto* o = static_cast<const OwnedConstraint*>(c);
        if (o->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
            delete o;
    }
    static SglangQwenConstraintNodeV1 node(const void* c, int32_t i) {
        return static_cast<const OwnedConstraint*>(c)->constraint->node(i);
    }
    static void borrow(const SglangModelConstraintV1* h, SglangQwenConstraintV1* v) {
        const auto* o = reinterpret_cast<const OwnedConstraint*>(h);
        const auto& c = *o->constraint;
        *v = {
            o,
            retain,
            c.minimums(),
            TokenConstraint::minimum_stride(),
            release,
            node,
            c.budget_error(),
            c.minimum_tokens(),
            static_cast<int32_t>(c.is_triggered()),
            static_cast<int32_t>(c.uses_wide_mask()),
            static_cast<int32_t>(c.is_regex()),
        };
    }
    SglangModelConstraintV1 handle;
    mutable std::atomic_size_t references{1};
    std::shared_ptr<const TokenConstraint> constraint;
};
static_assert(std::is_standard_layout_v<OwnedConstraint>);

constexpr int32_t kEos[] = {end_of_text, end_of_message};

SglangModelProfileV1 make_profile(const Settings& c) {
    return {
        bytes(c.checkpoint.native()),
        bytes(model::qwen_served_name),
        bytes(decoder::QwenTextModel::model_type),
        bytes(decoder::QwenTextModel::architecture),
        bytes(qwen_reasoning_parser),
        bytes(qwen_tool_call_parser),
        bytes("safetensors"),
        bytes("default"),
        bytes(c.accelerator),
        model_vocab_size,
        checkpoint_base_vocab_size,
        checkpoint_context,
        {kEos, std::size(kEos)},
        model::vision_start,
        model::vision_end,
        model::image_pad,
        model::video_pad,
        1,
        0,
        0,
        static_cast<int32_t>(c.use_model_sampling),
        static_cast<int32_t>(c.reasoning),
        static_cast<int32_t>(c.tool_calls),
    };
}
}

SglangModelConstraintV1* make_constraint(std::shared_ptr<const TokenConstraint> c) {
    return &(new OwnedConstraint(std::move(c)))->handle;
}

void release_constraint(const SglangModelConstraintV1* c) noexcept {
    if (c != nullptr)
        OwnedConstraint::release(reinterpret_cast<const OwnedConstraint*>(c));
}

State::State(Settings s, RuntimeCalls calls)
    : config(std::move(s)), runtime(calls), profile(make_profile(config)) {
}

std::unique_ptr<State> create_model(Settings c, RuntimeCalls r) {
    return std::make_unique<State>(std::move(c), r);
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
        const auto p = config.checkpoint / "generation_config.json";
        if (!config.use_model_sampling || !std::filesystem::exists(p)) {
            config_json = "{}";
            return;
        }
        std::ifstream f(p, std::ios::binary);
        if (!f)
            throw std::runtime_error("Cannot open checkpoint generation config: " + p.string());
        std::string s{std::istreambuf_iterator<char>(f), {}};
        if (json::parse(s).object() == nullptr)
            throw std::runtime_error("Expected a checkpoint generation config object");
        config_json = std::move(s);
    });
    return config_json;
}

std::string_view view(SglangStringV1 v) noexcept {
    return v.size == 0 ? std::string_view{} : std::string_view(v.data, v.size);
}
SglangStringV1 bytes(std::string_view v) noexcept {
    return {v.data(), v.size()};
}

SglangModelTokensV1 ids(const std::vector<TokenId>& t) noexcept {
    static_assert(std::is_same_v<std::make_signed_t<TokenId>, int32_t>);
    return {reinterpret_cast<const int32_t*>(t.data()), t.size()};
}

int status(SglangErrorV1* e, int code, std::string_view msg) noexcept {
    if (e != nullptr) {
        const auto n = std::min(msg.size(), sizeof(e->message) - 1);
        if (n != 0)
            std::memcpy(e->message, msg.data(), n);
        e->message[n] = '\0';
    }
    return code;
}

int current_exception(SglangErrorV1* e) noexcept {
    try {
        throw;
    } catch (const std::length_error& x) {
        return status(e, SGLANG_MODEL_LENGTH, x.what());
    } catch (const std::invalid_argument& x) {
        return status(e, SGLANG_MODEL_INVALID, x.what());
    } catch (const json::ParseError& x) {
        return status(e, SGLANG_MODEL_INVALID, x.what());
    } catch (const std::exception& x) {
        return status(e, SGLANG_MODEL_ERROR, x.what());
    } catch (...) {
        return status(e, SGLANG_MODEL_ERROR, "Unknown model error");
    }
}

int delivery(int r, SglangErrorV1* e) noexcept {
    return r == 0 ? SGLANG_MODEL_OK : status(e, SGLANG_MODEL_CANCELLED, "Model output rejected");
}

json::OrderedObject chat_object(SglangStringV1 v) {
    auto p = json::parse(view(v), python_request_json);
    if (p.ordered_object() == nullptr)
        throw std::invalid_argument("Expected a chat object");
    return std::move(*p.ordered_object());
}

ChatTools read_tools(const SglangModelToolsV1& t) {
    if (t.choice < SGLANG_MODEL_TOOLS_NONE || t.choice > SGLANG_MODEL_TOOLS_NAMED)
        throw std::invalid_argument("Invalid chat tool choice");
    ChatTools r;
    r.choice = static_cast<ChatToolChoice>(t.choice);
    r.parallel = t.parallel != 0;
    r.strict = t.strict != 0;
    if (t.tools.size != 0) {
        auto p = json::parse(view(t.tools), python_request_json);
        if (p.array() == nullptr)
            throw std::invalid_argument("Expected a list of chat tools");
        r.tools = std::move(*p.array());
    }
    return r;
}

SglangModelToolsV1 tool_view(const ChatTools& t, std::string& storage) {
    storage = model_wire_json(t.tools);
    return {
        bytes(storage),
        static_cast<int32_t>(t.choice),
        static_cast<int32_t>(t.parallel),
        static_cast<int32_t>(t.strict),
    };
}
}
