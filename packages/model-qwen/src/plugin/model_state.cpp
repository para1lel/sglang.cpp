#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/model_qwen/detail/plugin/qwen_parser.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"
#include "sglang/multimodal_prompt.h"
#include "sglang/runtime/model/qwen_text_model.h"
#include "sglang/runtime/model/qwen_tokenizer.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <utility>

struct SglangModelParserV2 {
    explicit SglangModelParserV2(sglang::model_qwen::ChatOutputOptions settings)
        : options(std::move(settings)), parser(options) {
    }
    sglang::model_qwen::ChatOutputOptions options;
    sglang::model_qwen::ChatOutputParser parser;
};

namespace sglang::model_qwen {
namespace {

constexpr uint64_t kConstraintMagic = 0x5157454E434E5354ULL;

struct OwnedConstraint {
    uint64_t magic = kConstraintMagic;
    const void* owner = nullptr;
    std::shared_ptr<const TokenConstraint> constraint;
};

SglangConstraintHandleV2* wrap_constraint(std::shared_ptr<const TokenConstraint> c,
                                          const void* owner, SglangConstraintInfoV2& info) {
    info = {
        c->minimum_tokens(),
        static_cast<int32_t>(c->is_triggered()),
        static_cast<int32_t>(c->uses_wide_mask()),
        static_cast<int32_t>(c->is_regex()),
        bytes(c->budget_error()),
    };
    return reinterpret_cast<SglangConstraintHandleV2*>(
        new OwnedConstraint{kConstraintMagic, owner, std::move(c)});
}

SglangModelScalarProfileV2 make_profile(const Settings& c) {
    static constexpr int32_t kEos[] = {end_of_text, end_of_message};
    uint64_t feats = SGLANG_MODEL_FEAT_IMAGE | SGLANG_MODEL_FEAT_DECODE_GRAPHS;
    if (c.use_model_sampling)
        feats |= SGLANG_MODEL_FEAT_MODEL_SAMPLING;
    if (c.reasoning)
        feats |= SGLANG_MODEL_FEAT_REASONING;
    if (c.tool_calls)
        feats |= SGLANG_MODEL_FEAT_TOOL_CALLS;
    if (c.text_chat_reasoning)
        feats |= SGLANG_MODEL_FEAT_TEXT_CHAT_REASONING;
    return {
        SGLANG_MODEL_KIND_STANDARD,
        static_cast<int32_t>(model_vocab_size),
        static_cast<int32_t>(checkpoint_base_vocab_size),
        static_cast<int32_t>(checkpoint_context),
        {kEos, std::size(kEos)},
        model::vision_start,
        model::vision_end,
        model::image_pad,
        model::video_pad,
        feats,
    };
}

template <typename F> int32_t guard(SglangErrorV1* err, F&& fn) noexcept {
    try {
        return std::forward<F>(fn)();
    } catch (...) {
        return current_exception(err);
    }
}

json::OrderedObject chat_object(SglangStringV1 v) {
    auto p = json::parse(view(v), python_request_json);
    if (p.ordered_object() == nullptr)
        throw std::invalid_argument("Expected a chat object");
    return std::move(*p.ordered_object());
}

ChatTools read_tools(const SglangModelToolsV2& t) {
    if (t.choice < SGLANG_MODEL_TOOLS_NONE_V2 || t.choice > SGLANG_MODEL_TOOLS_NAMED_V2)
        throw std::invalid_argument("Invalid chat tool choice");
    ChatTools r{{}, static_cast<ChatToolChoice>(t.choice), t.parallel != 0, t.strict != 0};
    if (t.tools_json.size != 0) {
        auto p = json::parse(view(t.tools_json), python_request_json);
        if (p.array() == nullptr)
            throw std::invalid_argument("Expected a list of chat tools");
        r.tools = std::move(*p.array());
    }
    return r;
}

bool chat_flag(const json::OrderedObject& chat, std::string_view key) {
    const auto* v = json::get(chat, key);
    if (v == nullptr)
        return true;
    if (const auto b = v->boolean())
        return *b;
    throw std::invalid_argument("Expected a boolean for " + std::string(key));
}

void check_tool_constraint(uint32_t flags, const ChatTools& tools, bool parser_enabled) {
    const bool has_media = (flags & SGLANG_MODEL_CHAT_FLAG_HAS_MEDIA) != 0U;
    const bool has_constraint = (flags & SGLANG_MODEL_CHAT_FLAG_HAS_CONSTRAINT) != 0U;
    const bool model_eos = (flags & SGLANG_MODEL_CHAT_FLAG_MODEL_EOS_STOPS) != 0U;
    const bool has_stops = (flags & SGLANG_MODEL_CHAT_FLAG_HAS_TEXT_STOPS) != 0U;
    const bool forced = tools.forced();
    if (!forced &&
        (!tool_constraint_applies(tools) || has_media || has_constraint || !parser_enabled))
        return;
    if (has_media)
        throw std::invalid_argument(
            "Decoded media chat does not support tool_choice required or a named tool");
    if (has_constraint)
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool cannot be combined with "
            "response_format, regex, or ebnf: the tool-call constraint and the output "
            "constraint cannot both be honored.");
    if (!parser_enabled)
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool needs --tool-call-parser qwen3_coder");
    const std::string subj =
        forced ? "tool_choice 'required' or a named tool" : "A strict tool with tool_choice auto";
    if (!model_eos)
        throw std::invalid_argument(
            subj + " requires model EOS stops without ignore_eos or stop_token_ids overrides");
    if (has_stops)
        throw std::invalid_argument(subj + " cannot be combined with text stops");
}

int32_t map_tok_status(int32_t rc, SglangErrorV1* err) noexcept {
    if (rc == SGLANG_TOKENIZER_OK)
        return SGLANG_MODEL_V2_OK;
    if (rc == SGLANG_TOKENIZER_CANCELLED)
        return delivery(1, err);
    if (rc == SGLANG_TOKENIZER_LENGTH)
        return SGLANG_MODEL_V2_LENGTH;
    if (rc == SGLANG_TOKENIZER_INVALID)
        return SGLANG_MODEL_V2_INVALID;
    return SGLANG_MODEL_V2_ERROR;
}

ChatOutputSink event_sink(SglangModelEventSinkV2 sink, void* ctx) {
    return [sink, ctx](const ChatOutputEvent& e) {
        const SglangModelEventV2 ev{
            static_cast<int32_t>(e.kind),
            bytes(e.text),
            e.index,
            bytes(e.name),
        };
        return sink(ctx, &ev) == 0;
    };
}

int32_t op_render(const State& st, const SglangModelChatOpV2& req, SglangModelChatSinkV2 sink,
                  void* sink_ctx, SglangModelChatResultV2* out, SglangErrorV1* err) {
    if (req.mode < SGLANG_MODEL_CHAT_TEMPLATE_V2 || req.mode > SGLANG_MODEL_CHAT_OPENAI_RAW_V2)
        throw std::invalid_argument("Invalid model chat input");
    const auto chat = chat_object(req.primary);
    const auto& fmt = st.chat_template();
    const auto kind = static_cast<ChatInput>(req.mode);
    const auto sel = (req.flags & SGLANG_MODEL_CHAT_FLAG_HAS_TOOLS) != 0U
                         ? read_tools(req.tools)
                         : select_qwen_chat_tools(chat);
    size_t ret = 0;
    size_t* ret_ptr = (req.flags & SGLANG_MODEL_CHAT_FLAG_WITH_RETENTION) != 0U && out != nullptr
                          ? &ret
                          : nullptr;
    if (kind != ChatInput::openai && kind != ChatInput::openai_raw) {
        const auto rendered = fmt.render(chat, kind, sel, nullptr, ret_ptr);
        if (ret_ptr != nullptr)
            out->retention_end = ret;
        return delivery(
            sink(sink_ctx, SGLANG_MODEL_CHANNEL_TEXT, bytes(rendered), nullptr, 0, nullptr), err);
    }
    std::vector<std::size_t> bounds;
    const auto rendered = fmt.render(chat, kind, sel, &bounds, ret_ptr);
    if (ret_ptr != nullptr)
        out->retention_end = ret;
    std::string_view rem(rendered);
    std::size_t off = 0;
    for (const std::size_t b : bounds) {
        if (sink(sink_ctx, SGLANG_MODEL_CHANNEL_TEXT, bytes(rem.substr(0, b - off)), nullptr, 0,
                 nullptr) != 0)
            return delivery(1, err);
        rem.remove_prefix(b - off);
        off = b;
    }
    return delivery(sink(sink_ctx, SGLANG_MODEL_CHANNEL_TEXT, bytes(rem), nullptr, 0, nullptr),
                    err);
}

int32_t op_prepare_output(State& st, const SglangModelChatOpV2& req, SglangModelChatSinkV2 sink,
                          void* sink_ctx, SglangModelChatResultV2* out, SglangErrorV1* err) {
    if (out == nullptr)
        throw std::invalid_argument("Missing prepare_output result");
    *out = {};
    const auto chat = chat_object(req.primary);
    const bool sep = chat_flag(chat, "separate_reasoning");
    const bool stream = chat_flag(chat, "stream_reasoning");
    const auto tools = read_tools(req.tools);
    check_tool_constraint(req.flags, tools, st.config.tool_calls);
    const bool has_media = (req.flags & SGLANG_MODEL_CHAT_FLAG_HAS_MEDIA) != 0U;
    const bool has_constraint = (req.flags & SGLANG_MODEL_CHAT_FLAG_HAS_CONSTRAINT) != 0U;
    std::string tools_json;
    if (!has_media && !has_constraint) {
        auto& opt = out->output_options;
        opt.separate_reasoning = static_cast<int32_t>(st.config.reasoning && sep);
        opt.stream_reasoning = static_cast<int32_t>(stream);
        opt.prompt_has_open_think =
            static_cast<int32_t>(view(req.secondary).ends_with("<|im_start|>assistant\n<think>\n"));
        if (st.config.tool_calls) {
            ChatOutputOptions schemas;
            read_chat_tools(schemas, tools.tools);
            tools_json = model_wire_json(tools.tools);
            opt.tools = {
                {},
                static_cast<int32_t>(tools.choice),
                static_cast<int32_t>(tools.parallel),
                static_cast<int32_t>(tools.strict),
            };
            if (tool_constraint_applies(tools)) {
                auto compiled =
                    st.tool_constraints.compile(st.tokenizer_api(), st.tokenizer_handle(), tools,
                                                opt.prompt_has_open_think != 0);
                out->constraint =
                    wrap_constraint(std::move(compiled), st.owner, out->constraint_info);
                opt.complete_truncated_calls = 1;
            }
        }
    }
    if (!tools_json.empty() && sink != nullptr) {
        if (sink(sink_ctx, SGLANG_MODEL_CHANNEL_TOOLS, bytes(tools_json), nullptr, 0, nullptr) !=
            0) {
            qwen_constraint_release(out->constraint);
            out->constraint = nullptr;
            return delivery(1, err);
        }
    }
    return SGLANG_MODEL_V2_OK;
}

int32_t op_compile_constraint(const State& st, const SglangModelChatOpV2& req,
                              SglangModelChatResultV2* out, SglangErrorV1* err) {
    if (out == nullptr)
        throw std::invalid_argument("Missing compile_constraint result");
    *out = {};
    if (req.mode != SGLANG_CONSTRAINT_EBNF && req.mode != SGLANG_CONSTRAINT_REGEX &&
        req.mode != SGLANG_CONSTRAINT_JSON_SCHEMA)
        throw std::invalid_argument("Invalid model constraint kind");
    const auto& api = st.tokenizer_api();
    SglangConstraintHandleV2* h = nullptr;
    SglangConstraintInfoV2 info{};
    const int32_t rc =
        api.constraint_compile(st.tokenizer_handle(), req.mode, req.primary, &h, &info, err);
    if (rc != SGLANG_TOKENIZER_OK)
        return map_tok_status(rc, err);
    auto c = std::make_shared<const TokenConstraint>(&api, h, info);
    out->constraint = wrap_constraint(std::move(c), st.owner, out->constraint_info);
    return SGLANG_MODEL_V2_OK;
}

struct PrepRgbBridge {
    SglangModelMediaPrepSinkV2 sink = nullptr;
    void* ctx = nullptr;
    int emit(const SglangMediaPartV2* part) const {
        return sink(ctx, part, {}, nullptr);
    }
};

int on_prep_rgb(void* ctx, const SglangMediaPartV2* part) {
    return static_cast<PrepRgbBridge*>(ctx)->emit(part);
}

void append_kv_str(std::string& out, bool& first, const char* k, std::string_view v) {
    if (!first)
        out += ',';
    first = false;
    json::append_quoted(out, k);
    out += ':';
    json::append_quoted(out, v);
}
}

State::State(Settings s, SglangCapabilityV1 tokenizer_cap, const void* owner_ptr)
    : config(std::move(s)), tokenizer(tokenizer_cap), owner(owner_ptr),
      profile(make_profile(config)) {
}

State::~State() {
    if (tok_handle != nullptr && tokenizer.api != nullptr)
        static_cast<const SglangTokenizerV2*>(tokenizer.api)->close(tok_handle);
}

std::unique_ptr<State> create_model(Settings c, SglangCapabilityV1 tokenizer_cap,
                                    const void* owner_ptr) {
    return std::make_unique<State>(std::move(c), tokenizer_cap, owner_ptr);
}

const SglangTokenizerV2& State::tokenizer_api() const {
    const auto* api = static_cast<const SglangTokenizerV2*>(tokenizer.api);
    if (api == nullptr || api->struct_size < sizeof(SglangTokenizerV2))
        throw std::runtime_error("Tokenizer capability is unavailable");
    return *api;
}

SglangTokenizerHandleV2* State::tokenizer_handle() const {
    std::call_once(tokenizer_loaded, [this] {
        const auto& api = tokenizer_api();
        const auto path = (config.checkpoint / model::qwen_tokenizer_file).native();
        SglangErrorV1 err{};
        if (api.open(tokenizer.context, bytes(path), SGLANG_TOKENIZER_PROFILE_QWEN, &tok_handle,
                     &err) != SGLANG_TOKENIZER_OK ||
            tok_handle == nullptr)
            throw std::runtime_error(err.message[0] != '\0' ? err.message
                                                            : "Cannot open Qwen tokenizer");
    });
    return tok_handle;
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

std::string State::profile_json() const {
    std::string out = "{";
    bool first = true;
    append_kv_str(out, first, "checkpoint", config.checkpoint.native());
    append_kv_str(out, first, "served_name", model::qwen_served_name);
    append_kv_str(out, first, "model_type", decoder::QwenTextModel::model_type);
    append_kv_str(out, first, "architecture", decoder::QwenTextModel::architecture);
    append_kv_str(out, first, "reasoning_parser", qwen_reasoning_parser);
    append_kv_str(out, first, "tool_call_parser", qwen_tool_call_parser);
    append_kv_str(out, first, "load_format", "safetensors");
    append_kv_str(out, first, "weight_version", "default");
    append_kv_str(out, first, "accelerator", config.accelerator);
    out += '}';
    return out;
}

std::string_view view(SglangStringV1 v) noexcept {
    return v.size == 0 ? std::string_view{} : std::string_view(v.data, v.size);
}

SglangStringV1 bytes(std::string_view v) noexcept {
    return {v.data(), v.size()};
}

int32_t status(SglangErrorV1* error, int32_t code, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto n = std::min(message.size(), sizeof(error->message) - 1);
        if (n != 0)
            std::memcpy(error->message, message.data(), n);
        error->message[n] = '\0';
    }
    return code;
}

int32_t current_exception(SglangErrorV1* e) noexcept {
    try {
        throw;
    } catch (const std::length_error& x) {
        return status(e, SGLANG_MODEL_V2_LENGTH, x.what());
    } catch (const std::invalid_argument& x) {
        return status(e, SGLANG_MODEL_V2_INVALID, x.what());
    } catch (const json::ParseError& x) {
        return status(e, SGLANG_MODEL_V2_INVALID, x.what());
    } catch (const std::exception& x) {
        return status(e, SGLANG_MODEL_V2_ERROR, x.what());
    } catch (...) {
        return status(e, SGLANG_MODEL_V2_ERROR, "Unknown model error");
    }
}

int32_t delivery(int r, SglangErrorV1* e) noexcept {
    return r == 0 ? SGLANG_MODEL_V2_OK
                  : status(e, SGLANG_MODEL_V2_CANCELLED, "Model output rejected");
}

DecoderMediaLayout media_layout(const SglangMediaPartV2& part) {
    if (part.kind != SGLANG_MEDIA_KIND_IMAGE && part.kind != SGLANG_MEDIA_KIND_VIDEO)
        throw std::invalid_argument("Invalid media kind");
    DecoderMediaLayout out{
        static_cast<DecoderMediaKind>(part.kind),
        part.temporal_pairs,
        part.patch_height,
        part.patch_width,
        {},
    };
    out.video_timestamp_tokens.reserve(part.video_timestamp_count);
    for (const auto& t : std::span(part.video_timestamps, part.video_timestamp_count))
        out.video_timestamp_tokens.emplace_back(t.data, t.data + t.size);
    return out;
}

int32_t qwen_tokenize(State& st, SglangStringV1 text, size_t max_tokens, uint32_t flags,
                      const SglangTokenLiteralV2* literals, size_t literal_count,
                      SglangTokenSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    return guard(err, [&] {
        const size_t lim = max_tokens == 0 && (flags & SGLANG_TOKENIZE_MATCHING_PIECES) != 0U
                               ? std::numeric_limits<size_t>::max()
                               : max_tokens;
        return map_tok_status(st.tokenizer_api().encode(st.tokenizer_handle(), flags, text, lim,
                                                        literals, literal_count, sink, sink_ctx,
                                                        err),
                              err);
    });
}

int32_t qwen_detokenize_piece(State& st, int32_t token_id, int32_t skip_special,
                              SglangStringV1* out, SglangErrorV1* err) {
    return guard(err, [&] {
        return map_tok_status(st.tokenizer_api().decode_piece(st.tokenizer_handle(), token_id,
                                                              skip_special, out, err),
                              err);
    });
}

int32_t qwen_chat_op(State& st, int32_t op, const SglangModelChatOpV2* req,
                     SglangModelChatSinkV2 sink, void* sink_ctx, SglangModelChatResultV2* out,
                     SglangErrorV1* err) {
    if (req == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Missing chat operation request");
    return guard(err, [&] {
        switch (op) {
        case SGLANG_MODEL_CHAT_OP_NORMALIZE: {
            auto chat = chat_object(req->primary);
            normalize_template_options(chat);
            const auto norm = model_wire_json(std::move(chat));
            return delivery(
                sink(sink_ctx, SGLANG_MODEL_CHANNEL_TEXT, bytes(norm), nullptr, 0, nullptr), err);
        }
        case SGLANG_MODEL_CHAT_OP_IS_TEMPLATE_OPTION:
            if (out != nullptr)
                out->flag = static_cast<int32_t>(is_template_option(view(req->primary)));
            return SGLANG_MODEL_V2_OK;
        case SGLANG_MODEL_CHAT_OP_SELECT_TOOLS: {
            const auto sel = select_qwen_chat_tools(chat_object(req->primary));
            if (out != nullptr)
                out->output_options.tools = {
                    {},
                    static_cast<int32_t>(sel.choice),
                    static_cast<int32_t>(sel.parallel),
                    static_cast<int32_t>(sel.strict),
                };
            const auto tj = model_wire_json(sel.tools);
            return delivery(
                sink(sink_ctx, SGLANG_MODEL_CHANNEL_TOOLS, bytes(tj), nullptr, 0, nullptr), err);
        }
        case SGLANG_MODEL_CHAT_OP_RENDER:
            return op_render(st, *req, sink, sink_ctx, out, err);
        case SGLANG_MODEL_CHAT_OP_PREPARE_OUTPUT:
            return op_prepare_output(st, *req, sink, sink_ctx, out, err);
        case SGLANG_MODEL_CHAT_OP_SEPARATE_REASONING: {
            const auto parsed = separate_qwen_reasoning(
                {.text = view(req->primary), .parser_name = view(req->secondary)});
            if (!parsed)
                return status(err, SGLANG_MODEL_V2_INVALID, {});
            const int r1 = sink(sink_ctx, SGLANG_MODEL_CHANNEL_REASONING, bytes(parsed->reasoning),
                                nullptr, 0, nullptr);
            return delivery(r1 == 0 ? sink(sink_ctx, SGLANG_MODEL_CHANNEL_CONTENT,
                                           bytes(parsed->text), nullptr, 0, nullptr)
                                    : r1,
                            err);
        }
        case SGLANG_MODEL_CHAT_OP_PARSE_TOOL_CALLS: {
            json::Value schemas;
            if (req->tools.tools_json.size != 0) {
                schemas = json::parse(view(req->tools.tools_json), python_request_json);
                if (schemas.array() == nullptr)
                    throw std::invalid_argument("Expected a list of chat tools");
            }
            const auto cb = [sink, sink_ctx](const ChatOutputEvent& e) {
                const SglangModelEventV2 ev{
                    static_cast<int32_t>(e.kind),
                    bytes(e.text),
                    e.index,
                    bytes(e.name),
                };
                return sink(sink_ctx, SGLANG_MODEL_CHANNEL_EVENT, {}, nullptr, 0, &ev) == 0;
            };
            const auto parsed = parse_qwen_tool_calls(view(req->primary), schemas.array(),
                                                      view(req->secondary), cb);
            return parsed ? delivery(static_cast<int>(!*parsed), err)
                          : status(err, SGLANG_MODEL_V2_INVALID, {});
        }
        case SGLANG_MODEL_CHAT_OP_COMPILE_CONSTRAINT:
            return op_compile_constraint(st, *req, out, err);
        default:
            return status(err, SGLANG_MODEL_V2_INVALID, "Unknown chat operation");
        }
    });
}

void qwen_constraint_release(SglangConstraintHandleV2* constraint) noexcept {
    if (constraint == nullptr)
        return;
    delete reinterpret_cast<OwnedConstraint*>(constraint);
}

int32_t qwen_parser_create(const SglangModelOutputOptionsV2* options, SglangModelParserV2** out,
                           SglangErrorV1* err) {
    return guard(err, [&] {
        const auto tools = read_tools(options->tools);
        ChatOutputOptions opt{
            options->separate_reasoning != 0,
            options->stream_reasoning != 0,
            options->prompt_has_open_think != 0,
            options->complete_truncated_calls != 0,
            tools.parallel && tools.choice != ChatToolChoice::named,
            {},
        };
        read_chat_tools(opt, tools.tools);
        *out = new SglangModelParserV2(std::move(opt));
        return SGLANG_MODEL_V2_OK;
    });
}

int32_t qwen_parser_push(SglangModelParserV2* p, SglangStringV1 chunk, int32_t finish_mode,
                         SglangModelEventSinkV2 sink, void* sink_ctx, size_t* calls_out,
                         SglangErrorV1* err) {
    return guard(err, [&] {
        bool ok = false;
        if (finish_mode == SGLANG_MODEL_PARSER_PUSH) {
            ok = p->parser.push(view(chunk), event_sink(sink, sink_ctx));
        } else {
            if (finish_mode < SGLANG_MODEL_PARSER_FINISH_STOP ||
                finish_mode > SGLANG_MODEL_PARSER_FINISH_CANCEL)
                throw std::invalid_argument("Invalid chat termination reason");
            ok = p->parser.finish(static_cast<ChatEnd>(finish_mode), event_sink(sink, sink_ctx));
        }
        if (calls_out != nullptr)
            *calls_out = p->parser.calls();
        return delivery(static_cast<int>(!ok), err);
    });
}

void qwen_parser_release(SglangModelParserV2* p) noexcept {
    if (p != nullptr) {
        p->options.separate_reasoning = false;
        delete p;
    }
}

int32_t qwen_media_prepare(State& st, int32_t op, const SglangModelMediaPrepV2* req,
                           SglangModelMediaPrepSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    if (req == nullptr || sink == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Invalid media_prepare request");
    return guard(err, [&] {
        if (op == SGLANG_MODEL_MEDIA_OP_PREPARE_RGB) {
            if (req->rgb == nullptr)
                throw std::invalid_argument("Missing RGB image input");
            PrepRgbBridge bridge{sink, sink_ctx};
            return map_tok_status(st.tokenizer_api().preprocess_media(
                                      st.tokenizer_handle(), req->rgb, on_prep_rgb, &bridge, err),
                                  err);
        }
        if (op == SGLANG_MODEL_MEDIA_OP_EXPAND) {
            std::vector<DecoderMediaLayout> layouts;
            layouts.reserve(req->part_count);
            for (const auto& part : std::span(req->parts, req->part_count))
                layouts.push_back(media_layout(part));
            const auto exp = prepare_multimodal_prompt(
                {req->tokens.data, req->tokens.data + req->tokens.size}, layouts);
            return delivery(
                sink(sink_ctx, nullptr, {exp.token_ids.data(), exp.token_ids.size()}, nullptr),
                err);
        }
        return status(err, SGLANG_MODEL_V2_INVALID, "Unsupported media_prepare operation");
    });
}
}

namespace sglang {

std::shared_ptr<const TokenConstraint> borrow_qwen_constraint(const SglangConstraintHandleV2* h,
                                                              const void* owner) {
    if (h == nullptr)
        return nullptr;
    const auto* owned = reinterpret_cast<const model_qwen::OwnedConstraint*>(h);
    if (owned->magic != model_qwen::kConstraintMagic || owned->owner != owner)
        throw std::invalid_argument("Model constraint belongs to another instance");
    return owned->constraint;
}

namespace {
constexpr int kContext = decoder::QwenTextModel::max_position_embeddings;

bool valid_tok(int id) {
    return id >= 0 && id < decoder::qwen_text_model.vocab_size;
}

void need_room(const MultimodalPrompt& p, std::size_t rows) {
    if (rows > kContext - p.token_ids.size())
        throw std::invalid_argument("Expanded multimodal prompt exceeds the checkpoint context");
}

void push_text(MultimodalPrompt& p, int id) {
    need_room(p, 1);
    const int pos = p.next_position++;
    p.token_ids.push_back(id);
    p.positions.push_back({pos, pos, pos});
}

struct MediaPlane {
    int token_id;
    int height;
    int width;
    std::size_t media_index;
    int feature_begin;
};

void push_plane(MultimodalPrompt& p, MediaPlane plane) {
    const int rows = plane.height * plane.width;
    need_room(p, rows);
    p.spans.push_back(
        {static_cast<int>(p.token_ids.size()), rows, plane.media_index, plane.feature_begin});
    p.token_ids.insert(p.token_ids.end(), rows, plane.token_id);
    const int base = p.next_position;
    for (int r = 0; r < plane.height; ++r)
        for (int c = 0; c < plane.width; ++c)
            p.positions.push_back({base, base + r, base + c});
    p.next_position += std::max(plane.height, plane.width);
}

void append_video_media(MultimodalPrompt& p, int id, const DecoderMediaLayout& m, std::size_t mi) {
    if (id != model::video_pad || m.kind != DecoderMediaKind::video ||
        m.video_timestamp_tokens.size() != static_cast<std::size_t>(m.temporal_pairs))
        throw std::invalid_argument("Media kind, grid, or timestamps disagree with placeholder");
    const int h = m.patch_height / 2;
    const int w = m.patch_width / 2;
    for (int t = 0; t < m.temporal_pairs; ++t) {
        const auto& ts = m.video_timestamp_tokens[t];
        if (ts.empty() || !std::all_of(ts.begin(), ts.end(), [](int x) {
                return valid_tok(x) && x != model::vision_start && x != model::vision_end &&
                       x != model::image_pad && x != model::video_pad;
            }))
            throw std::invalid_argument("Invalid tokenized video timestamp");
        for (const int tok : ts)
            push_text(p, tok);
        push_text(p, model::vision_start);
        push_plane(p, {id, h, w, mi, t * h * w});
        push_text(p, model::vision_end);
    }
}
}

int decoder_media_feature_rows(const DecoderMediaLayout& m) {
    if (m.temporal_pairs < 1 || m.patch_height < 2 || m.patch_width < 2 ||
        m.patch_height % 2 != 0 || m.patch_width % 2 != 0)
        throw std::invalid_argument("Media grid requires positive pairs and even spatial axes");
    const int h = m.patch_height / 2;
    const int w = m.patch_width / 2;
    if (h > kContext / w || m.temporal_pairs > kContext / (h * w))
        throw std::invalid_argument("Media grid exceeds the checkpoint context");
    return m.temporal_pairs * h * w;
}

MultimodalPrompt prepare_multimodal_prompt(const std::vector<int>& tmpl,
                                           const std::vector<DecoderMediaLayout>& media) {
    if (tmpl.empty() || tmpl.size() > kContext || media.empty() || media.size() > tmpl.size())
        throw std::invalid_argument("Invalid multimodal prompt or media count");
    MultimodalPrompt p;
    p.token_ids.reserve(tmpl.size());
    p.positions.reserve(tmpl.size());
    std::size_t mi = 0;
    for (std::size_t i = 0; i < tmpl.size(); ++i) {
        const int id = tmpl[i];
        if (!valid_tok(id))
            throw std::invalid_argument("Invalid token in multimodal template");
        if (id != model::image_pad && id != model::video_pad) {
            push_text(p, id);
            continue;
        }
        if (i == 0 || i + 1 == tmpl.size() || tmpl[i - 1] != model::vision_start ||
            tmpl[i + 1] != model::vision_end || mi == media.size())
            throw std::invalid_argument("Media placeholder must match one wrapped media item");
        const auto& m = media[mi];
        need_room(p, decoder_media_feature_rows(m));
        const int h = m.patch_height / 2;
        const int w = m.patch_width / 2;
        if (id == model::image_pad && m.kind == DecoderMediaKind::image && m.temporal_pairs == 1 &&
            m.video_timestamp_tokens.empty()) {
            push_plane(p, {id, h, w, mi, 0});
        } else {
            append_video_media(p, id, m, mi);
        }
        ++mi;
    }
    if (mi != media.size())
        throw std::invalid_argument("Media item has no corresponding placeholder");
    return p;
}
}
