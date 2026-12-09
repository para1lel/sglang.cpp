#include "sglang/serving_http/model_client.h"
#include "sglang/utf8.h"
#include <charconv>
#include <cmath>
#include <cstddef>
#include <exception>
#include <span>
#include <utility>

namespace sglang::serving_http {
namespace {

using Sv = std::string_view;
using Str = std::string;
using Sz = std::size_t;
using json::Value;
using Obj = json::OrderedObject;
template <typename T> using Vec = std::vector<T>;
template <typename T> using Span = std::span<const T>;

template <typename T> constexpr T as(auto v) noexcept {
    return static_cast<T>(v);
}

constexpr auto trap = [](auto&& f) noexcept {
    try {
        return f(), 0;
    } catch (...) {
        return 1;
    }
};

constexpr auto call = [](auto fn, auto&&... a) {
    SglangErrorV1 e{};
    model_status(fn(std::forward<decltype(a)>(a)..., &e), e);
};

template <typename T> int put_toks(void* p, SglangTokenSpanV2 ts) noexcept {
    return trap([&] {
        for (const int32_t t : Span<int32_t>(ts.data, ts.size))
            static_cast<Vec<T>*>(p)->push_back(as<T>(t));
    });
}

int put_str(void* p, SglangStringV1 v) noexcept {
    return trap([&] { static_cast<Str*>(p)->append(view(v)); });
}

template <typename T>
void enc_ch(const Tokenizer& tk, Vec<T>& o, Sv in, Sz lim, Span<Sz> bnd,
            Span<SglangTokenLiteralV2> lits) {
    if (!lits.empty()) {
        call(tk.api().tokenize, tk.context(), bytes(in), lim - o.size(), SGLANG_TOKENIZE_NONE,
             lits.data(), lits.size(), put_toks<T>, &o);
        return;
    }
    for (Sz i = 0, st = 0; i <= bnd.size(); ++i) {
        const auto ed = i < bnd.size() ? bnd[i] : in.size();
        call(tk.api().tokenize, tk.context(), bytes(in.substr(st, ed - st)), lim - o.size(),
             SGLANG_TOKENIZE_NONE, nullptr, 0, put_toks<T>, &o);
        st = ed;
    }
}

Str query_topic(const SglangModelV2& api, void* ctx, const char* topic) {
    Str out;
    call(api.query_json, ctx, nullptr, topic, put_str, &out);
    return out;
}

ModelProfile load_profile(SglangCapabilityV1 cap) {
    const auto* a = static_cast<const SglangModelV2*>(cap.api);
    const auto nn = [](auto... p) { return ((p != nullptr) && ...); };
    if (a == nullptr || a->struct_size < sizeof(SglangModelV2) || cap.context == nullptr ||
        !nn(a->profile, a->query_json, a->tokenize, a->detokenize_piece, a->chat_op,
            a->constraint_release, a->parser_create, a->parser_push, a->parser_release,
            a->media_prepare, a->media_encode, a->media_release))
        throw std::invalid_argument("Invalid model serving capability");
    const auto* sp = a->profile(cap.context);
    if (sp == nullptr || sp->context_limit < 8 || sp->vocab_size < 1 || sp->base_vocab_size < 1 ||
        sp->base_vocab_size > sp->vocab_size || sp->eos_tokens.size == 0 ||
        sp->eos_tokens.data == nullptr)
        throw std::invalid_argument("Invalid model serving profile");
    const auto raw = query_topic(*a, cap.context, "profile");
    const auto parsed = json::parse(raw);
    const auto* obj = parsed.object();
    if (obj == nullptr)
        throw std::invalid_argument("Invalid model profile JSON");
    const auto str_field = [&](Sv k) { return Str(json::get_string(*obj, k).value_or("")); };
    ModelProfile p;
    p.checkpoint = str_field("checkpoint");
    p.served_name = str_field("served_name");
    p.model_type = str_field("model_type");
    p.architecture = str_field("architecture");
    p.reasoning_parser = str_field("reasoning_parser");
    p.tool_call_parser = str_field("tool_call_parser");
    p.load_format = str_field("load_format");
    p.weight_version = str_field("weight_version");
    p.accelerator = str_field("accelerator");
    p.model_kind = sp->model_kind;
    p.vocab_size = sp->vocab_size;
    p.base_vocab_size = sp->base_vocab_size;
    p.context_limit = sp->context_limit;
    p.eos_tokens.assign(sp->eos_tokens.data, sp->eos_tokens.data + sp->eos_tokens.size);
    p.feature_flags = sp->feature_flags;
    if (p.served_name.empty())
        throw std::invalid_argument("Invalid model serving profile");
    return p;
}

SglangModelToolsV2 abi_ts(const ChatTools& t, Str& ser) {
    ser = model_json(t.tools);
    return {bytes(ser), as<int32_t>(t.choice), as<int32_t>(t.parallel), as<int32_t>(t.strict)};
}

ChatTools parse_tools_json(Sv tj, const SglangModelToolsV2& meta) {
    ChatTools r{{}, as<ChatToolChoice>(meta.choice), meta.parallel != 0, meta.strict != 0};
    if (tj.empty())
        return r;
    auto p = json::parse(tj, python_request_json);
    if (p.array() == nullptr)
        throw std::runtime_error("Model returned invalid chat tools");
    r.tools = std::move(*p.array());
    return r;
}

bool run_parser_push(const SglangModelV2& api, SglangModelParserV2* parser, SglangStringV1 chunk,
                     std::int32_t finish_mode, const ChatOutputSink& sink, Sz& calls_out) {
    struct ODel {
        const ChatOutputSink* sink = nullptr;
        std::exception_ptr err;
        bool rej = false;
    } o{&sink, {}, false};
    SglangErrorV1 e{};
    const int st = api.parser_push(
        parser, chunk, finish_mode,
        +[](void* p, const SglangModelEventV2* ev) noexcept {
            auto& d = *static_cast<ODel*>(p);
            try {
                d.rej = !(*d.sink)(ChatOutputEvent{
                    as<ChatOutputKind>(ev->kind),
                    view(ev->text),
                    ev->index,
                    view(ev->name),
                });
                return d.rej ? 1 : 0;
            } catch (...) {
                d.err = std::current_exception();
                return 1;
            }
        },
        &o, &calls_out, &e);
    if (o.err != nullptr)
        std::rethrow_exception(o.err);
    if (o.rej)
        return false;
    model_status(st, e);
    return true;
}

constexpr auto edge_ws = [](Sv s) {
    return s.size() == 1
               ? python_whitespace(as<unsigned char>(s[0]))
               : (s.size() >= 2 && s.size() <= 3 && python_whitespace(read_utf8(s).front()));
};

void put_flt(Str& out, double v, bool wire) {
    if (std::isnan(v)) {
        out += std::signbit(v) ? "-n.n" : "n.n";
        return;
    }
    if (std::isinf(v)) {
        out += Str(v < 0 ? "-" : "") + (wire ? "1e999" : "Infinity");
        return;
    }
    char b[64];
    const auto a = std::abs(v);
    const auto fmt = a == 0 || (a >= 1e-4 && a < 1e16) ? std::chars_format::fixed
                                                       : std::chars_format::scientific;
    const Sv sp(b, as<Sz>(std::to_chars(b, b + sizeof(b), v, fmt).ptr - b));
    out += sp;
    out += sp.find_first_of(".eE") == Sv::npos ? ".0" : "";
}

void put_scalar(Str& out, const Value& v, bool wire) {
    if (const auto s = v.string())
        json::append_quoted(out, *s, true);
    else if (const auto i = v.signed_integer())
        out += std::to_string(*i);
    else if (const auto u = v.unsigned_integer())
        out += std::to_string(*u);
    else if (const auto* w = v.wide_integer())
        out += w->digits;
    else if (const auto n = v.number())
        put_flt(out, *n, wire);
    else if (const auto b = v.boolean())
        out += *b ? "true" : "false";
    else if (v.is_null())
        out += "null";
    else
        throw std::logic_error("Expected a value from ordered JSON");
}

struct JFr {
    const Obj* o;
    const json::Array* a;
    Sz i = 0;
};

const Value* next_jf(Vec<JFr>& st, Str& out, bool cmp) {
    while (!st.empty()) {
        auto& f = st.back();
        const bool is_o = f.o != nullptr;
        if (f.i == (is_o ? f.o->size() : f.a->size())) {
            out += is_o ? '}' : ']';
            st.pop_back();
            continue;
        }
        if (f.i != 0)
            out += cmp ? "," : ", ";
        if (!is_o)
            return &(*f.a)[f.i++];
        const auto& [k, v] = (*f.o)[f.i++];
        json::append_quoted(out, k, true);
        out += cmp ? ":" : ": ";
        return &v;
    }
    return nullptr;
}

Str ser_json(const Value& root, bool cmp, bool wire) {
    Str out;
    Vec<JFr> st;
    for (const auto* cur = &root; cur != nullptr; cur = next_jf(st, out, cmp)) {
        if (const auto* o = cur->ordered_object())
            out += '{', st.emplace_back(o, nullptr, 0);
        else if (const auto* a = cur->array())
            out += '[', st.emplace_back(nullptr, a, 0);
        else
            put_scalar(out, *cur, wire);
    }
    return out;
}

}

OwnedModelConstraint::OwnedModelConstraint(const SglangModelV2* a, void* c,
                                           SglangConstraintHandleV2* h,
                                           const SglangConstraintInfoV2& info)
    : api(a), ctx(c), handle(h), minimum_tokens(info.minimum_tokens),
      budget_error(view(info.budget_error)) {
}

OwnedModelConstraint::~OwnedModelConstraint() {
    if (api != nullptr && handle != nullptr && api->constraint_release != nullptr)
        api->constraint_release(ctx, handle);
}

OwnedModelMedia::OwnedModelMedia(const SglangModelV2* a, SglangModelMediaV2* h,
                                 SglangModelMediaViewV2 v)
    : api(a), handle(h), view(v) {
}

OwnedModelMedia::~OwnedModelMedia() {
    if (api != nullptr && handle != nullptr && api->media_release != nullptr)
        api->media_release(handle);
}

bool ModelProfile::has_image_understanding() const noexcept {
    return (feature_flags & SGLANG_MODEL_FEAT_IMAGE) != 0U;
}

bool ModelProfile::has_audio_understanding() const noexcept {
    return (feature_flags & SGLANG_MODEL_FEAT_AUDIO) != 0U;
}

bool ModelProfile::supports_inline_system() const noexcept {
    return (feature_flags & SGLANG_MODEL_FEAT_INLINE_SYSTEM) != 0U;
}

bool ModelProfile::use_model_sampling_defaults() const noexcept {
    return (feature_flags & SGLANG_MODEL_FEAT_MODEL_SAMPLING) != 0U;
}

bool ModelProfile::reasoning_enabled() const noexcept {
    return (feature_flags & SGLANG_MODEL_FEAT_REASONING) != 0U;
}

bool ModelProfile::tool_calls_enabled() const noexcept {
    return (feature_flags & SGLANG_MODEL_FEAT_TOOL_CALLS) != 0U;
}

Sv view(SglangStringV1 v) noexcept {
    return v.size == 0 || v.data == nullptr ? Sv{} : Sv(v.data, v.size);
}

SglangStringV1 bytes(Sv s) noexcept {
    return {s.data(), s.size()};
}

Str chat_template_json(const Value& v, bool cmp) {
    return ser_json(v, cmp, false);
}

Str model_json(const Value& v) {
    return ser_json(v, true, true);
}

Tokenizer::Tokenizer(SglangCapabilityV1 c) : capability_(c), profile_(load_profile(c)) {
}

const ModelProfile& Tokenizer::profile() const noexcept {
    return profile_;
}

const SglangModelV2& Tokenizer::api() const noexcept {
    return *static_cast<const SglangModelV2*>(capability_.api);
}

void* Tokenizer::context() const noexcept {
    return capability_.context;
}

Sv Tokenizer::model_name() const noexcept {
    return profile_.served_name;
}

Sz Tokenizer::context_limit() const noexcept {
    return as<Sz>(profile_.context_limit);
}

TokenId Tokenizer::vocab_size() const noexcept {
    return as<TokenId>(profile_.vocab_size);
}

TokenId Tokenizer::base_vocab_size() const noexcept {
    return as<TokenId>(profile_.base_vocab_size);
}

int Tokenizer::minimum_tokens(const ModelConstraint& c) {
    return c ? c->minimum_tokens : 0;
}

Sv Tokenizer::budget_error(const ModelConstraint& c) {
    return c ? Sv(c->budget_error) : Sv{};
}

bool ChatOutputOptions::enabled() const {
    return separate_reasoning || !tools.tools.empty();
}

bool ChatOutputOptions::accepts_tool_calls(Sz n) const {
    return !tools.tools.empty() && (tools.parallel || n == 0);
}

ChatTemplate::ChatTemplate(const Tokenizer& m) : model_(&m) {
}

Str ChatTemplate::render(const Obj& c, ChatInput i, const ChatTools* t, Vec<Sz>* b) const {
    return render(c, i, t, b, nullptr);
}

Str ChatTemplate::render(const Obj& c, ChatInput i, const ChatTools& t) const {
    return render(c, i, &t);
}

bool ChatTemplate::is_option(Sv k) const {
    SglangModelChatOpV2 req{};
    req.primary = bytes(k);
    SglangModelChatResultV2 out{};
    call(model_->api().chat_op, model_->context(), SGLANG_MODEL_CHAT_OP_IS_TEMPLATE_OPTION, &req,
         nullptr, nullptr, &out);
    return out.flag != 0;
}

ChatOutputParser::~ChatOutputParser() {
    if (parser_ != nullptr)
        api_.parser_release(parser_);
}

Sz ChatOutputParser::calls() const {
    return calls_;
}

void model_status(int st, const SglangErrorV1& e) {
    if (st == SGLANG_MODEL_V2_OK)
        return;
    const auto* m = e.message[0] == '\0' ? "Model operation failed" : e.message;
    if (st == SGLANG_MODEL_V2_INVALID)
        throw std::invalid_argument(m);
    if (st == SGLANG_MODEL_V2_LENGTH)
        throw std::length_error(m);
    throw std::runtime_error(m);
}

Value parse_chat_arguments(Sv args, const json::ParseOptions& syn) {
    auto p = json::parse(args, syn);
    if (p.ordered_object() == nullptr)
        throw std::invalid_argument("Tool-call arguments must be an object");
    return p;
}

Sv trim_chat_text(Sv t) {
    for (Sz n = 0; !t.empty() && edge_ws(t.substr(0, n = utf8_lead(t[0]).size));)
        t.remove_prefix(n);
    for (Sz p = 0; !t.empty(); t.remove_suffix(t.size() - p)) {
        for (p = t.size() - 1; p > 0 && (as<unsigned char>(t[p]) & 0xc0) == 0x80;)
            --p;
        if (!edge_ws(t.substr(p)))
            break;
    }
    return t;
}

std::optional<bool> Tokenizer::text_chat_reasoning() const noexcept {
    const bool en = (profile_.feature_flags & SGLANG_MODEL_FEAT_TEXT_CHAT_REASONING) != 0U ||
                    (profile_.model_kind == SGLANG_MODEL_KIND_DEP4 &&
                     (profile_.feature_flags & SGLANG_MODEL_FEAT_REASONING) != 0U);
    return en;
}

Vec<TokenId> Tokenizer::encode(Sv in, Sz lim, bool split) const {
    Vec<TokenId> r;
    call(api().tokenize, context(), bytes(in), lim,
         split ? SGLANG_TOKENIZE_SPLIT_SPECIAL : SGLANG_TOKENIZE_NONE, nullptr, 0,
         put_toks<TokenId>, &r);
    return r;
}

Vec<TokenId> Tokenizer::encode(Sv in, Span<Sz> bnd, Span<SglangTokenLiteralV2> lits) const {
    Vec<TokenId> r;
    enc_ch(*this, r, in, std::numeric_limits<Sz>::max(), bnd, lits);
    return r;
}

void Tokenizer::append_encoded(Vec<int>& out, Sv in, Sz lim, Span<Sz> bnd,
                               Span<SglangTokenLiteralV2> lits) const {
    enc_ch(*this, out, in, lim, bnd, lits);
}

Sv Tokenizer::piece(TokenId id, bool skip) const {
    SglangStringV1 r{};
    call(api().detokenize_piece, context(), as<int32_t>(id), as<int32_t>(skip), &r);
    return view(r);
}

void Tokenizer::matching_pieces(Sv v, Vec<TokenId>& out) const {
    call(api().tokenize, context(), bytes(v), 0, SGLANG_TOKENIZE_MATCHING_PIECES, nullptr, 0,
         put_toks<TokenId>, &out);
}

Str Tokenizer::query_json(const char* topic) const {
    return query_topic(api(), context(), topic);
}

Str Tokenizer::generation_config() const {
    return query_json("generation_config");
}

ModelConstraint Tokenizer::compile_constraint(std::int32_t kind, Sv src) const {
    SglangModelChatOpV2 req{};
    req.primary = bytes(src);
    req.mode = kind;
    SglangModelChatResultV2 out{};
    SglangErrorV1 e{};
    const int st = api().chat_op(context(), SGLANG_MODEL_CHAT_OP_COMPILE_CONSTRAINT, &req, nullptr,
                                 nullptr, &out, &e);
    ModelConstraint r = out.constraint != nullptr
                            ? std::make_shared<OwnedModelConstraint>(
                                  &api(), context(), out.constraint, out.constraint_info)
                            : ModelConstraint{};
    model_status(st, e);
    if (!r)
        throw std::runtime_error("Model returned no compiled output constraint");
    return r;
}

Str ChatTemplate::render(const Obj& chat, ChatInput in, const ChatTools* tools, Vec<Sz>* bnd,
                         Sz* ret, Vec<SglangTokenLiteralV2>* lits) const {
    struct POut {
        Str text;
        Vec<Sz>* bnd;
        Vec<SglangTokenLiteralV2>* lits;
    } pr{{}, bnd, lits};
    Str sel;
    const auto src = model_json(chat);
    SglangModelChatOpV2 req{};
    req.primary = bytes(src);
    req.mode = as<int32_t>(in);
    req.flags = SGLANG_MODEL_CHAT_FLAG_NONE;
    if (tools != nullptr) {
        req.tools = abi_ts(*tools, sel);
        req.flags |= SGLANG_MODEL_CHAT_FLAG_HAS_TOOLS;
    }
    if (ret != nullptr)
        req.flags |= SGLANG_MODEL_CHAT_FLAG_WITH_RETENTION;
    if (lits != nullptr) {
        lits->clear();
        req.flags |= SGLANG_MODEL_CHAT_FLAG_WITH_LITERALS;
    }
    const auto cb = +[](void* p, int32_t ch, SglangStringV1 txt, const SglangTokenLiteralV2* ls,
                        Sz n, const SglangModelEventV2*) noexcept {
        return trap([&] {
            if (ch != SGLANG_MODEL_CHANNEL_TEXT)
                return;
            auto& d = *static_cast<POut*>(p);
            if (n != 0 && d.lits != nullptr)
                d.lits->assign(ls, ls + n);
            if (d.bnd != nullptr && !d.text.empty())
                d.bnd->push_back(d.text.size());
            d.text.append(view(txt));
        });
    };
    SglangModelChatResultV2 out{};
    call(model_->api().chat_op, model_->context(), SGLANG_MODEL_CHAT_OP_RENDER, &req, cb, &pr,
         &out);
    if (ret != nullptr)
        *ret = out.retention_end;
    return std::move(pr.text);
}

ChatInput ChatTemplate::text_chat_input(const Obj& chat, bool lp) const {
    const auto p = model_->text_chat_reasoning();
    const auto* gen = json::get(chat, "add_generation_prompt");
    if (!p || (gen != nullptr && gen->boolean() == false) || json::get(chat, "regex") != nullptr ||
        json::get(chat, "ebnf") != nullptr || json::get(chat, "response_format") != nullptr)
        return ChatInput::http;
    const auto* sep = json::get(chat, "separate_reasoning");
    return !*p || (sep != nullptr && sep->boolean() == false) || (sep == nullptr && lp)
               ? ChatInput::openai_raw
               : ChatInput::openai;
}

Obj ChatTemplate::normalize(const Obj& chat) const {
    Str norm;
    const auto src = model_json(chat);
    SglangModelChatOpV2 req{};
    req.primary = bytes(src);
    const auto cb = +[](void* p, int32_t ch, SglangStringV1 txt, const SglangTokenLiteralV2*, Sz,
                        const SglangModelEventV2*) noexcept {
        return trap([&] {
            if (ch == SGLANG_MODEL_CHANNEL_TEXT)
                static_cast<Str*>(p)->append(view(txt));
        });
    };
    SglangModelChatResultV2 out{};
    call(model_->api().chat_op, model_->context(), SGLANG_MODEL_CHAT_OP_NORMALIZE, &req, cb, &norm,
         &out);
    auto p = json::parse(norm, python_request_json);
    if (p.ordered_object() == nullptr)
        throw std::runtime_error("Model returned invalid chat options");
    return std::move(*p.ordered_object());
}

ChatTools ChatTemplate::select_tools(const Obj& chat) const {
    Str tj;
    const auto src = model_json(chat);
    SglangModelChatOpV2 req{};
    req.primary = bytes(src);
    const auto cb = +[](void* p, int32_t ch, SglangStringV1 txt, const SglangTokenLiteralV2*, Sz,
                        const SglangModelEventV2*) noexcept {
        return trap([&] {
            if (ch == SGLANG_MODEL_CHANNEL_TOOLS)
                static_cast<Str*>(p)->append(view(txt));
        });
    };
    SglangModelChatResultV2 out{};
    call(model_->api().chat_op, model_->context(), SGLANG_MODEL_CHAT_OP_SELECT_TOOLS, &req, cb, &tj,
         &out);
    return parse_tools_json(tj, out.output_options.tools);
}

ModelConstraint ChatTemplate::prepare_output(const Obj& chat, Sv pr, const ChatTools& tools,
                                             bool media, bool constrained, bool model_eos,
                                             bool stops, ChatOutputOptions& out_opts) const {
    Str sel;
    const auto src = model_json(chat);
    SglangModelChatOpV2 req{};
    req.primary = bytes(src);
    req.secondary = bytes(pr);
    req.tools = abi_ts(tools, sel);
    req.flags = SGLANG_MODEL_CHAT_FLAG_HAS_TOOLS | (media ? SGLANG_MODEL_CHAT_FLAG_HAS_MEDIA : 0U) |
                (constrained ? SGLANG_MODEL_CHAT_FLAG_HAS_CONSTRAINT : 0U) |
                (model_eos ? SGLANG_MODEL_CHAT_FLAG_MODEL_EOS_STOPS : 0U) |
                (stops ? SGLANG_MODEL_CHAT_FLAG_HAS_TEXT_STOPS : 0U);
    Str tj;
    const auto cb = +[](void* p, int32_t ch, SglangStringV1 txt, const SglangTokenLiteralV2*, Sz,
                        const SglangModelEventV2*) noexcept {
        return trap([&] {
            if (ch == SGLANG_MODEL_CHANNEL_TOOLS)
                static_cast<Str*>(p)->append(view(txt));
        });
    };
    SglangModelChatResultV2 res{};
    SglangErrorV1 e{};
    const int st = model_->api().chat_op(model_->context(), SGLANG_MODEL_CHAT_OP_PREPARE_OUTPUT,
                                         &req, cb, &tj, &res, &e);
    const ModelConstraint mc =
        res.constraint != nullptr
            ? std::make_shared<OwnedModelConstraint>(&model_->api(), model_->context(),
                                                     res.constraint, res.constraint_info)
            : ModelConstraint{};
    model_status(st, e);
    const auto& o = res.output_options;
    out_opts = ChatOutputOptions{
        parse_tools_json(tj, o.tools), o.separate_reasoning != 0,       o.stream_reasoning != 0,
        o.prompt_has_open_think != 0,  o.complete_truncated_calls != 0,
    };
    return mc;
}

ChatOutputParser::ChatOutputParser(const Tokenizer& m, const ChatOutputOptions& o) : api_(m.api()) {
    Str sel;
    const SglangModelOutputOptionsV2 args{
        abi_ts(o.tools, sel),
        as<int32_t>(o.separate_reasoning),
        as<int32_t>(o.stream_reasoning),
        as<int32_t>(o.prompt_has_open_think),
        as<int32_t>(o.complete_truncated_calls),
    };
    SglangErrorV1 e{};
    const int st = api_.parser_create(m.context(), &args, &parser_, &e);
    if (st != SGLANG_MODEL_V2_OK && parser_ != nullptr)
        api_.parser_release(std::exchange(parser_, nullptr));
    model_status(st, e);
    if (parser_ == nullptr)
        throw std::runtime_error("Model returned no chat output parser");
}

bool ChatOutputParser::push(Sv t, const ChatOutputSink& sink) {
    return run_parser_push(api_, parser_, bytes(t), SGLANG_MODEL_PARSER_PUSH, sink, calls_);
}

bool ChatOutputParser::finish(ChatEnd end, const ChatOutputSink& sink) {
    return run_parser_push(api_, parser_, {}, as<int32_t>(end), sink, calls_);
}

}
