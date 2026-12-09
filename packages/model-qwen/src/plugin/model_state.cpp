#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/media_preprocess.h"
#include "sglang/model_qwen/detail/plugin/qwen_parser.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"
#include "sglang/multimodal_prompt.h"
#include "sglang/runtime/model/qwen_text_model.h"
#include "sglang/runtime/model/qwen_tokenizer.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

struct SglangModelParserV1 {
    explicit SglangModelParserV1(sglang::model_qwen::ChatOutputOptions settings)
        : options(std::move(settings)), parser(options) {
    }
    sglang::model_qwen::ChatOutputOptions options;
    sglang::model_qwen::ChatOutputParser parser;
};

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

void release_constraint(const SglangModelConstraintV1* c) noexcept {
    if (c != nullptr)
        OwnedConstraint::release(reinterpret_cast<const OwnedConstraint*>(c));
}

SglangModelProfileV1 make_profile(const Settings& c) {
    static constexpr int32_t kEos[] = {end_of_text, end_of_message};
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

template <typename F> int guard(SglangErrorV1* err, F&& fn) noexcept {
    try {
        return std::forward<F>(fn)();
    } catch (...) {
        return current_exception(err);
    }
}

SglangModelTokensV1 ids(const std::vector<TokenId>& t) noexcept {
    static_assert(std::is_same_v<std::make_signed_t<TokenId>, int32_t>);
    return {reinterpret_cast<const int32_t*>(t.data()), t.size()};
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
    ChatTools r{{}, static_cast<ChatToolChoice>(t.choice), t.parallel != 0, t.strict != 0};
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

bool chat_flag(const json::OrderedObject& chat, std::string_view key) {
    const auto* v = json::get(chat, key);
    if (v == nullptr)
        return true;
    if (const auto b = v->boolean())
        return *b;
    throw std::invalid_argument("Expected a boolean for " + std::string(key));
}

void check_tool_constraint(const SglangModelOutputRequestV1& req, const ChatTools& tools,
                           bool parser_enabled) {
    const bool forced = tools.forced();
    if (!forced && (!tool_constraint_applies(tools) || req.has_media != 0 ||
                    req.has_constraint != 0 || !parser_enabled))
        return;
    if (req.has_media != 0)
        throw std::invalid_argument(
            "Decoded media chat does not support tool_choice required or a named tool");
    if (req.has_constraint != 0)
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool cannot be combined with "
            "response_format, regex, or ebnf: the tool-call constraint and the output "
            "constraint cannot both be honored.");
    if (!parser_enabled)
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool needs --tool-call-parser qwen3_coder");
    const std::string subj =
        forced ? "tool_choice 'required' or a named tool" : "A strict tool with tool_choice auto";
    if (req.model_eos_stops == 0)
        throw std::invalid_argument(
            subj + " requires model EOS stops without ignore_eos or stop_token_ids overrides");
    if (req.has_text_stops != 0)
        throw std::invalid_argument(subj + " cannot be combined with text stops");
}

ChatOutputSink output_sink(SglangModelEventSinkV1 sink, void* ctx) {
    return [sink, ctx](const ChatOutputEvent& e) {
        const SglangModelEventV1 r{
            static_cast<int32_t>(e.kind),
            bytes(e.text),
            e.index,
            bytes(e.name),
        };
        return sink(ctx, &r) == 0;
    };
}

int encode(void* inst, SglangStringV1 text, size_t limit, int32_t split,
           SglangModelTokenSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        return delivery(sink(out, ids(static_cast<State*>(inst)->tokenizer().encode(
                                      view(text), limit, split != 0))),
                        err);
    });
}

int matching_pieces(void* inst, SglangStringV1 text, SglangModelTokenSinkV1 sink, void* out,
                    SglangErrorV1* err) {
    return guard(err, [&] {
        std::vector<TokenId> m;
        static_cast<State*>(inst)->tokenizer().matching_pieces(view(text), m);
        return delivery(sink(out, ids(m)), err);
    });
}

int token_piece(void* i, int32_t tok, int32_t skip, SglangStringV1* out, SglangErrorV1* err) {
    return guard(err, [&] {
        *out = bytes(static_cast<State*>(i)->tokenizer().piece(tok, skip != 0));
        return SGLANG_MODEL_OK;
    });
}

int normalize_chat([[maybe_unused]] const void* unused, SglangStringV1 text,
                   SglangModelByteSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        auto chat = chat_object(text);
        normalize_template_options(chat);
        return delivery(sink(out, bytes(model_wire_json(std::move(chat)))), err);
    });
}

int select_chat_tools([[maybe_unused]] const void* unused, SglangStringV1 text,
                      SglangModelToolsSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        std::string storage;
        const auto r = tool_view(select_qwen_chat_tools(chat_object(text)), storage);
        return delivery(sink(out, &r), err);
    });
}

int render_chat_with_retention(void* inst, SglangStringV1 text, int32_t input,
                               const SglangModelToolsV1* tools, SglangModelByteSinkV1 sink,
                               void* out, size_t* ret, SglangErrorV1* err) {
    return guard(err, [&] {
        if (input < SGLANG_MODEL_CHAT_TEMPLATE || input > SGLANG_MODEL_CHAT_OPENAI_RAW)
            throw std::invalid_argument("Invalid model chat input");
        const auto chat = chat_object(text);
        const auto& fmt = static_cast<State*>(inst)->chat_template();
        const auto kind = static_cast<ChatInput>(input);
        const auto sel = tools == nullptr ? select_qwen_chat_tools(chat) : read_tools(*tools);
        if (kind != ChatInput::openai && kind != ChatInput::openai_raw)
            return delivery(sink(out, bytes(fmt.render(chat, kind, sel, nullptr, ret))), err);
        std::vector<std::size_t> bounds;
        const auto rendered = fmt.render(chat, kind, sel, &bounds, ret);
        std::string_view rem(rendered);
        std::size_t off = 0;
        for (const std::size_t b : bounds) {
            if (sink(out, bytes(rem.substr(0, b - off))) != 0)
                return delivery(1, err);
            rem.remove_prefix(b - off);
            off = b;
        }
        return delivery(sink(out, bytes(rem)), err);
    });
}

int prepare_output(void* inst, const SglangModelOutputRequestV1* req, SglangModelOutputSinkV1 sink,
                   void* ctx, SglangModelConstraintV1** constraint, SglangErrorV1* err) {
    *constraint = nullptr;
    return guard(err, [&] {
        auto& st = *static_cast<State*>(inst);
        const auto chat = chat_object(req->chat);
        const bool sep = chat_flag(chat, "separate_reasoning");
        const bool stream = chat_flag(chat, "stream_reasoning");
        const auto tools = read_tools(req->tools);
        check_tool_constraint(*req, tools, st.config.tool_calls);
        SglangModelOutputOptionsV1 opt{};
        std::string storage;
        std::unique_ptr<SglangModelConstraintV1, decltype(&release_constraint)> compiled(
            nullptr, release_constraint);
        if (req->has_media == 0 && req->has_constraint == 0) {
            opt.separate_reasoning = static_cast<int32_t>(st.config.reasoning && sep);
            opt.stream_reasoning = static_cast<int32_t>(stream);
            opt.prompt_has_open_think = static_cast<int32_t>(
                view(req->prompt).ends_with("<|im_start|>assistant\n<think>\n"));
            if (st.config.tool_calls) {
                ChatOutputOptions schemas;
                read_chat_tools(schemas, tools.tools);
                opt.tools = tool_view(tools, storage);
                if (tool_constraint_applies(tools)) {
                    compiled.reset(&(new OwnedConstraint(st.tool_constraints.compile(
                                         st.tokenizer(), tools, opt.prompt_has_open_think != 0)))
                                        ->handle);
                    opt.complete_truncated_calls = 1;
                }
            }
        }
        const int r = delivery(sink(ctx, &opt), err);
        if (r == SGLANG_MODEL_OK)
            *constraint = compiled.release();
        return r;
    });
}

int parser_create([[maybe_unused]] const void* unused, const SglangModelOutputOptionsV1* req,
                  SglangModelParserV1** out, SglangErrorV1* err) {
    return guard(err, [&] {
        const auto tools = read_tools(req->tools);
        ChatOutputOptions opt{
            req->separate_reasoning != 0,
            req->stream_reasoning != 0,
            req->prompt_has_open_think != 0,
            req->complete_truncated_calls != 0,
            tools.parallel && tools.choice != ChatToolChoice::named,
            {},
        };
        read_chat_tools(opt, tools.tools);
        *out = new SglangModelParserV1(std::move(opt));
        return SGLANG_MODEL_OK;
    });
}

int parser_finish(SglangModelParserV1* p, int32_t end, SglangModelEventSinkV1 sink, void* ctx,
                  SglangErrorV1* err) {
    return guard(err, [&] {
        if (end < SGLANG_MODEL_PARSER_STOP || end > SGLANG_MODEL_PARSER_CANCEL)
            throw std::invalid_argument("Invalid chat termination reason");
        return delivery(
            static_cast<int>(!p->parser.finish(static_cast<ChatEnd>(end), output_sink(sink, ctx))),
            err);
    });
}

int separate_reasoning([[maybe_unused]] const void* unused, SglangStringV1 text,
                       SglangStringV1 name, const SglangModelReasoningSinksV1* sinks,
                       SglangErrorV1* err) {
    return guard(err, [&] {
        const auto parsed =
            separate_qwen_reasoning({.text = view(text), .parser_name = view(name)});
        if (!parsed)
            return status(err, SGLANG_MODEL_INVALID, {});
        const int r = sinks->reasoning(sinks->context, bytes(parsed->reasoning));
        return delivery(r == 0 ? sinks->content(sinks->context, bytes(parsed->text)) : r, err);
    });
}

int parse_tool_calls([[maybe_unused]] const void* unused, const SglangModelToolParseV1* req,
                     SglangModelEventSinkV1 sink, void* ctx, SglangErrorV1* err) {
    return guard(err, [&] {
        json::Value schemas;
        if (req->tools.size != 0) {
            schemas = json::parse(view(req->tools), python_request_json);
            if (schemas.array() == nullptr)
                throw std::invalid_argument("Expected a list of chat tools");
        }
        const auto parsed = parse_qwen_tool_calls(view(req->text), schemas.array(),
                                                  view(req->parser), output_sink(sink, ctx));
        return parsed ? delivery(static_cast<int>(!*parsed), err)
                      : status(err, SGLANG_MODEL_INVALID, {});
    });
}

int compile_constraint(void* inst, int32_t kind, SglangStringV1 src, SglangModelConstraintV1** out,
                       SglangErrorV1* err) {
    return guard(err, [&] {
        const auto& tok = static_cast<State*>(inst)->tokenizer();
        std::shared_ptr<const TokenConstraint> c;
        if (kind == SGLANG_MODEL_EBNF)
            c = TokenConstraint::compile(tok, view(src));
        else if (kind == SGLANG_MODEL_REGEX)
            c = TokenConstraint::compile_regex(tok, view(src));
        else if (kind == SGLANG_MODEL_JSON_SCHEMA)
            c = TokenConstraint::compile_json_schema(tok,
                                                     json::parse(view(src), python_request_json));
        else
            throw std::invalid_argument("Invalid model constraint kind");
        *out = &(new OwnedConstraint(std::move(c)))->handle;
        return SGLANG_MODEL_OK;
    });
}

int prepare_rgb(void* inst, const SglangModelRgbV1* in, SglangModelPreparedMediaSinkV1 sink,
                void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        DecodedRgb rgb{in->pixels, in->pixel_bytes, in->height, in->width, 1};
        MediaPatches patches;
        if (in->kind == SGLANG_MODEL_IMAGE) {
            patches = preprocess_image(rgb);
        } else {
            if (in->kind != SGLANG_MODEL_VIDEO ||
                in->source_indices.size > std::numeric_limits<int>::max())
                throw std::invalid_argument("Invalid model media source");
            const std::span idx(in->source_indices.data, in->source_indices.size);
            rgb.frame_count = static_cast<int>(idx.size());
            patches = preprocess_video(
                rgb, {in->source_frame_count, in->source_fps, {idx.begin(), idx.end()}},
                VideoPreprocess::Checkpoint);
        }
        std::vector<std::vector<TokenId>> timestamps;
        std::vector<SglangModelTokensV1> times;
        timestamps.reserve(patches.timestamps_seconds.size());
        times.reserve(patches.timestamps_seconds.size());
        if (!patches.timestamps_seconds.empty()) {
            const auto& tok = static_cast<State*>(inst)->tokenizer();
            for (const double sec : patches.timestamps_seconds) {
                char buf[128];
                const auto r =
                    std::to_chars(buf, buf + sizeof(buf), sec, std::chars_format::fixed, 1);
                if (r.ec != std::errc{})
                    throw std::invalid_argument("Invalid media timestamp");
                std::string s(1, '<');
                s.append(buf, r.ptr);
                s += " seconds>";
                timestamps.push_back(tok.encode(s));
                times.push_back(ids(timestamps.back()));
            }
        }
        const SglangModelMediaPartV1 part{
            in->kind,     patches.grid_thw[0], patches.grid_thw[1],   patches.grid_thw[2],
            times.data(), times.size(),        patches.pixels.data(), patches.pixels.size(),
        };
        return delivery(sink(out, &part), err);
    });
}

int expand_media([[maybe_unused]] const void* unused, SglangModelTokensV1 prompt,
                 const SglangModelMediaPartV1* media, size_t n, SglangModelTokenSinkV1 sink,
                 void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        std::vector<DecoderMediaLayout> layouts;
        layouts.reserve(n);
        for (const auto& part : std::span(media, n))
            layouts.push_back(media_layout(part));
        const auto exp =
            prepare_multimodal_prompt({prompt.data, prompt.data + prompt.size}, layouts);
        return delivery(sink(out, {exp.token_ids.data(), exp.token_ids.size()}), err);
    });
}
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

DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part) {
    if (part.kind != SGLANG_MODEL_IMAGE && part.kind != SGLANG_MODEL_VIDEO)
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

const SglangModelV1& model_api() noexcept {
    static constexpr SglangModelV1 api{
        sizeof(SglangModelV1),
        [](void* i) -> const SglangModelProfileV1* { return &static_cast<State*>(i)->profile; },
        [](void* i, SglangModelByteSinkV1 sink, void* out, SglangErrorV1* err) {
            return guard(err, [&] {
                return delivery(sink(out, bytes(static_cast<State*>(i)->generation_config())), err);
            });
        },
        encode,
        token_piece,
        matching_pieces,
        normalize_chat,
        []([[maybe_unused]] const void* unused, SglangStringV1 k) {
            return static_cast<int>(is_template_option(view(k)));
        },
        select_chat_tools,
        [](void* i, SglangStringV1 t, int32_t in, const SglangModelToolsV1* tools,
           SglangModelByteSinkV1 sink, void* out, SglangErrorV1* err) {
            return render_chat_with_retention(i, t, in, tools, sink, out, nullptr, err);
        },
        prepare_output,
        parser_create,
        [](SglangModelParserV1* p, SglangStringV1 t, SglangModelEventSinkV1 sink, void* ctx,
           SglangErrorV1* err) {
            return guard(err, [&] {
                return delivery(static_cast<int>(!p->parser.push(view(t), output_sink(sink, ctx))),
                                err);
            });
        },
        parser_finish,
        [](const SglangModelParserV1* p) { return p->parser.calls(); },
        [](SglangModelParserV1* p) {
            if (p != nullptr) {
                p->options = {};
                delete p;
            }
        },
        separate_reasoning,
        parse_tool_calls,
        compile_constraint,
        [](const SglangModelConstraintV1* c) {
            SglangQwenConstraintV1 info{};
            c->borrow(c, &info);
            return info.minimum_tokens;
        },
        [](const SglangModelConstraintV1* c) {
            SglangQwenConstraintV1 info{};
            c->borrow(c, &info);
            return bytes(info.budget_error);
        },
        [](SglangModelConstraintV1* c) {
            if (c != nullptr)
                c->borrow = nullptr;
            release_constraint(c);
        },
        prepare_rgb,
        expand_media,
        [](void* i, const SglangModelMediaPartV1* m, size_t n, int (*canc)(void*), void* ctx,
           SglangModelMediaV1** out, SglangErrorV1* err) {
            const auto& rt = static_cast<State*>(i)->runtime;
            return rt.encode_media != nullptr
                       ? rt.encode_media(rt.context, m, n, canc, ctx, out, err)
                       : status(err, SGLANG_MODEL_ERROR, "Model vision encoder is unavailable");
        },
        [](const SglangModelMediaV1* m) { return m->count(m); },
        [](const SglangModelMediaV1* m, size_t i) { return m->info(m, i); },
        [](SglangModelMediaV1* m) {
            if (m != nullptr)
                m->release(m);
        },
        [](void* i, const SglangPluginArgsV1* args, SglangErrorV1* err) {
            const auto& rt = static_cast<State*>(i)->runtime;
            return rt.run_generate != nullptr
                       ? rt.run_generate(rt.context, args, err)
                       : status(err, SGLANG_MODEL_ERROR, "Model generation is unavailable");
        },
        [](const void* i) {
            const void* id = static_cast<const State*>(i)->runtime.identity;
            return id != nullptr ? id : i;
        },
        [](const void* i) -> int32_t {
            return static_cast<const State*>(i)->config.text_chat_reasoning;
        },
        render_chat_with_retention,
        nullptr,
        nullptr,
    };
    return api;
}
}

namespace sglang {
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
