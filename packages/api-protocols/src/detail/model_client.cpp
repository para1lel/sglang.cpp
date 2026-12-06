#include "sglang/server/json_options.h"
#include "sglang/server/model_client.h"
#include "sglang/server/tokenization_validation.h"
#include "sglang/utf8.h"
#include <charconv>
#include <cmath>
#include <cstddef>
#include <exception>
#include <span>
#include <utility>
namespace sglang::server {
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
constexpr auto call = [](auto fn) {
    SglangErrorV1 e{};
    model_status(fn(&e), e);
};
template <typename T> int put_toks(void* p, SglangModelTokensV1 ts) noexcept {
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
            Span<SglangModelLiteralV1> lits) {
    if (!lits.empty()) {
        call([&](auto* e) {
            return tk.api().encode_excluding(tk.context(), bytes(in), lim - o.size(), lits.data(),
                                             lits.size(), put_toks<T>, &o, e);
        });
        return;
    }
    for (Sz i = 0, st = 0; i <= bnd.size(); ++i) {
        const auto ed = i < bnd.size() ? bnd[i] : in.size();
        call([&](auto* e) {
            return tk.api().encode(tk.context(), bytes(in.substr(st, ed - st)), lim - o.size(), 0,
                                   put_toks<T>, &o, e);
        }),
            st = ed;
    }
}
const SglangModelProfileV1* check_prof(SglangCapabilityV1 cap) {
    const auto* a = static_cast<const SglangModelV1*>(cap.api);
    constexpr auto sz =
        offsetof(SglangModelV1, media_release) + sizeof(SglangModelV1::media_release);
    const auto nn = [](auto... p) { return ((p != nullptr) && ...); };
    if (a == nullptr || a->struct_size < sz ||
        !nn(a->profile, a->generation_config, a->encode, a->piece, a->matching_pieces,
            a->normalize_chat, a->is_chat_template_option, a->select_chat_tools, a->render_chat,
            a->prepare_output, a->parser_create, a->parser_push, a->parser_finish, a->parser_calls,
            a->parser_release, a->separate_reasoning, a->parse_tool_calls, a->compile_constraint,
            a->constraint_minimum_tokens, a->constraint_budget_error, a->constraint_release,
            a->prepare_rgb, a->expand_media, a->encode_media, a->media_release))
        throw std::invalid_argument("Invalid model serving capability");
    const auto* p = a->profile(cap.context);
    if (p == nullptr || view(p->served_name).empty() || p->context_limit < 8 || p->vocab_size < 1 ||
        p->base_vocab_size < 1 || p->base_vocab_size > p->vocab_size || p->eos_tokens.size == 0 ||
        p->eos_tokens.data == nullptr)
        throw std::invalid_argument("Invalid model serving profile");
    return p;
}
constexpr auto abi_ts = [](const ChatTools& t, Str& ser) {
    return ser = model_json(t.tools),
           SglangModelToolsV1(bytes(ser), as<int32_t>(t.choice), as<int32_t>(t.parallel),
                              as<int32_t>(t.strict));
};
constexpr auto rd_ts = [](const SglangModelToolsV1& t) {
    ChatTools r{{}, as<ChatToolChoice>(t.choice), t.parallel != 0, t.strict != 0};
    if (t.tools.size != 0) {
        auto p = json::parse(view(t.tools), python_request_json);
        if (p.array() == nullptr)
            throw std::runtime_error("Model returned invalid chat tools");
        r.tools = std::move(*p.array());
    }
    return r;
};
constexpr auto run_op = [](const ChatOutputSink& sink, auto&& fn) {
    struct ODel {
        const ChatOutputSink* sink = nullptr;
        std::exception_ptr err;
        bool rej = false;
    } o{&sink, {}};
    SglangErrorV1 e{};
    const int st = fn(
        +[](void* p, const SglangModelEventV1* ev) noexcept {
            auto& d = *static_cast<ODel*>(p);
            try {
                d.rej = !(*d.sink)(ChatOutputEvent(as<ChatOutputKind>(ev->kind), view(ev->text),
                                                   ev->index, view(ev->name)));
                return d.rej ? 1 : 0;
            } catch (...) {
                return d.err = std::current_exception(), 1;
            }
        },
        &o, &e);
    if (o.err != nullptr)
        std::rethrow_exception(o.err);
    return !o.rej && (model_status(st, e), true);
};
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
        if (v < 0)
            out += '-';
        out += wire ? "1e999" : "Infinity";
        return;
    }
    char b[64];
    const auto a = std::abs(v);
    const Sv sp(
        b, as<Sz>(std::to_chars(b, b + sizeof(b), v,
                                a == 0 || (a >= 1e-4 && a < 1e16) ? std::chars_format::fixed
                                                                  : std::chars_format::scientific)
                      .ptr -
                  b));
    out += sp;
    if (sp.find_first_of(".eE") == Sv::npos)
        out += ".0";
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
const Value* next_json_val(Vec<JFr>& st, Str& out, bool cmp) {
    while (!st.empty()) {
        auto& f = st.back();
        const bool is_o = f.o != nullptr;
        if (f.i == (is_o ? f.o->size() : f.a->size())) {
            out += is_o ? '}' : ']', st.pop_back();
            continue;
        }
        if (f.i != 0)
            out += cmp ? "," : ", ";
        if (!is_o)
            return &(*f.a)[f.i++];
        const auto& [k, v] = (*f.o)[f.i++];
        return json::append_quoted(out, k, true), out += cmp ? ":" : ": ", &v;
    }
    return nullptr;
}
Str ser_json(const Value& root, bool cmp, bool wire) {
    Str out;
    Vec<JFr> st;
    for (const auto* cur = &root; cur != nullptr; cur = next_json_val(st, out, cmp)) {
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
Sv view(SglangStringV1 v) noexcept {
    return v.size == 0 ? Sv{} : Sv(v.data, v.size);
}
SglangStringV1 bytes(Sv s) noexcept {
    return SglangStringV1(s.data(), s.size());
}
Str chat_template_json(const Value& v, bool cmp) {
    return ser_json(v, cmp, false);
}
Str model_json(const Value& v) {
    return ser_json(v, true, true);
}
Tokenizer::Tokenizer(SglangCapabilityV1 c) : capability_(c), profile_(check_prof(c)) {
}
const SglangModelProfileV1& Tokenizer::profile() const noexcept {
    return *profile_;
}
const SglangModelV1& Tokenizer::api() const noexcept {
    return *static_cast<const SglangModelV1*>(capability_.api);
}
void* Tokenizer::context() const noexcept {
    return capability_.context;
}
Sv Tokenizer::model_name() const noexcept {
    return view(profile_->served_name);
}
Sz Tokenizer::context_limit() const noexcept {
    return as<Sz>(profile_->context_limit);
}
TokenId Tokenizer::vocab_size() const noexcept {
    return as<TokenId>(profile_->vocab_size);
}
TokenId Tokenizer::base_vocab_size() const noexcept {
    return as<TokenId>(profile_->base_vocab_size);
}
int Tokenizer::minimum_tokens(const ModelConstraint& c) const {
    return api().constraint_minimum_tokens(c.get());
}
Sv Tokenizer::budget_error(const ModelConstraint& c) const {
    return view(api().constraint_budget_error(c.get()));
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
    return model_->api().is_chat_template_option(model_->context(), bytes(k)) != 0;
}
ChatOutputParser::~ChatOutputParser() {
    api_.parser_release(parser_);
}
Sz ChatOutputParser::calls() const {
    return api_.parser_calls(parser_);
}
void model_status(int st, const SglangErrorV1& e) {
    if (st == SGLANG_MODEL_OK)
        return;
    const auto* m = e.message[0] == '\0' ? "Model operation failed" : e.message;
    if (st == SGLANG_MODEL_INVALID)
        throw std::invalid_argument(m);
    if (st == SGLANG_MODEL_LENGTH)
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
    constexpr auto sz =
        offsetof(SglangModelV1, text_chat_reasoning) + sizeof(SglangModelV1::text_chat_reasoning);
    return api().struct_size >= sz && api().text_chat_reasoning != nullptr
               ? std::optional<bool>(api().text_chat_reasoning(context()) != 0)
               : std::nullopt;
}
Vec<TokenId> Tokenizer::encode(Sv in, Sz lim, bool split) const {
    Vec<TokenId> r;
    return call([&](auto* e) {
               return api().encode(context(), bytes(in), lim, as<int32_t>(split), put_toks<TokenId>,
                                   &r, e);
           }),
           r;
}
Vec<TokenId> Tokenizer::encode(Sv in, Span<Sz> bnd, Span<SglangModelLiteralV1> lits) const {
    Vec<TokenId> r;
    return enc_ch(*this, r, in, std::numeric_limits<Sz>::max(), bnd, lits), r;
}
void Tokenizer::append_encoded(Vec<int>& out, Sv in, Sz lim, Span<Sz> bnd,
                               Span<SglangModelLiteralV1> lits) const {
    enc_ch(*this, out, in, lim, bnd, lits);
}
Sv Tokenizer::piece(TokenId id, bool skip) const {
    SglangStringV1 r{};
    return call([&](auto* e) {
               return api().piece(context(), as<int32_t>(id), as<int32_t>(skip), &r, e);
           }),
           view(r);
}
void Tokenizer::matching_pieces(Sv v, Vec<TokenId>& out) const {
    call([&](auto* e) {
        return api().matching_pieces(context(), bytes(v), put_toks<TokenId>, &out, e);
    });
}
Str Tokenizer::generation_config() const {
    Str cfg;
    return call([&](auto* e) { return api().generation_config(context(), put_str, &cfg, e); }), cfg;
}
ModelConstraint Tokenizer::compile_constraint(SglangModelConstraintKindV1 kind, Sv src) const {
    SglangModelConstraintV1* c = nullptr;
    SglangErrorV1 e{};
    const int st = api().compile_constraint(context(), kind, bytes(src), &c, &e);
    ModelConstraint r =
        c != nullptr ? ModelConstraint(c, api().constraint_release) : ModelConstraint{};
    if (model_status(st, e), !r)
        throw std::runtime_error("Model returned no compiled output constraint");
    return r;
}
Str ChatTemplate::render(const Obj& chat, ChatInput in, const ChatTools* tools, Vec<Sz>* bnd,
                         Sz* ret, Vec<SglangModelLiteralV1>* lits) const {
    struct POut {
        Str text;
        Vec<Sz>* bnd;
        Vec<SglangModelLiteralV1>* lits;
    } pr{{}, bnd, lits};
    Str sel;
    const auto src = model_json(chat);
    const auto ts = tools != nullptr ? abi_ts(*tools, sel) : SglangModelToolsV1{};
    const auto* sv = tools != nullptr ? &ts : nullptr;
    const auto& a = model_->api();
    auto* x = model_->context();
    const auto k = as<int32_t>(in);
    constexpr auto lsz =
        offsetof(SglangModelV1, encode_excluding) + sizeof(SglangModelV1::encode_excluding);
    if (lits != nullptr && a.struct_size >= lsz && a.encode_excluding != nullptr &&
        a.render_chat_with_literals != nullptr)
        return lits->clear(), call([&](auto* e) {
                   return a.render_chat_with_literals(
                       x, bytes(src), k, sv,
                       +[](void* p, SglangStringV1 ch, const SglangModelLiteralV1* ls,
                           Sz n) noexcept {
                           return trap([&] {
                               auto& d = *static_cast<POut*>(p);
                               if (n != 0)
                                   d.lits->assign(ls, ls + n);
                               d.text.append(view(ch));
                           });
                       },
                       &pr, ret, e);
               }),
               std::move(pr.text);
    const auto on_pr = +[](void* p, SglangStringV1 ch) noexcept {
        return trap([&] {
            auto& d = *static_cast<POut*>(p);
            if (d.bnd != nullptr && !d.text.empty())
                d.bnd->push_back(d.text.size());
            d.text.append(view(ch));
        });
    };
    constexpr auto rsz = offsetof(SglangModelV1, render_chat_with_retention) +
                         sizeof(SglangModelV1::render_chat_with_retention);
    const bool ur =
        ret != nullptr && a.struct_size >= rsz && a.render_chat_with_retention != nullptr;
    return call([&](auto* e) {
               return ur ? a.render_chat_with_retention(x, bytes(src), k, sv, on_pr, &pr, ret, e)
                         : a.render_chat(x, bytes(src), k, sv, on_pr, &pr, e);
           }),
           std::move(pr.text);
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
    call([&](auto* e) {
        return model_->api().normalize_chat(model_->context(), bytes(src), put_str, &norm, e);
    });
    auto p = json::parse(norm, python_request_json);
    if (p.ordered_object() == nullptr)
        throw std::runtime_error("Model returned invalid chat options");
    return std::move(*p.ordered_object());
}
ChatTools ChatTemplate::select_tools(const Obj& chat) const {
    ChatTools t;
    const auto src = model_json(chat);
    return call([&](auto* e) {
               return model_->api().select_chat_tools(
                   model_->context(), bytes(src),
                   +[](void* p, const SglangModelToolsV1* v) noexcept {
                       return trap([&] { *static_cast<ChatTools*>(p) = rd_ts(*v); });
                   },
                   &t, e);
           }),
           t;
}
ModelConstraint ChatTemplate::prepare_output(const Obj& chat, Sv pr, const ChatTools& tools,
                                             bool media, bool constrained, bool model_eos,
                                             bool stops, ChatOutputOptions& out) const {
    Str sel;
    const auto src = model_json(chat);
    const SglangModelOutputRequestV1 req(bytes(src), bytes(pr), abi_ts(tools, sel),
                                         as<int32_t>(media), as<int32_t>(constrained),
                                         as<int32_t>(model_eos), as<int32_t>(stops));
    SglangModelConstraintV1* c = nullptr;
    SglangErrorV1 e{};
    const int st = model_->api().prepare_output(
        model_->context(), &req,
        +[](void* p, const SglangModelOutputOptionsV1* o) noexcept {
            return trap([&] {
                *static_cast<ChatOutputOptions*>(p) = ChatOutputOptions(
                    rd_ts(o->tools), o->separate_reasoning != 0, o->stream_reasoning != 0,
                    o->prompt_has_open_think != 0, o->complete_truncated_calls != 0);
            });
        },
        &out, &c, &e);
    const ModelConstraint r =
        c != nullptr ? ModelConstraint(c, model_->api().constraint_release) : ModelConstraint{};
    return model_status(st, e), r;
}
ChatOutputParser::ChatOutputParser(const Tokenizer& m, const ChatOutputOptions& o) : api_(m.api()) {
    Str sel;
    const SglangModelOutputOptionsV1 args(
        abi_ts(o.tools, sel), as<int32_t>(o.separate_reasoning), as<int32_t>(o.stream_reasoning),
        as<int32_t>(o.prompt_has_open_think), as<int32_t>(o.complete_truncated_calls));
    SglangErrorV1 e{};
    const int st = api_.parser_create(m.context(), &args, &parser_, &e);
    if (st != SGLANG_MODEL_OK && parser_ != nullptr)
        api_.parser_release(std::exchange(parser_, nullptr));
    if (model_status(st, e), parser_ == nullptr)
        throw std::runtime_error("Model returned no chat output parser");
}
bool ChatOutputParser::push(Sv t, const ChatOutputSink& sink) {
    return run_op(sink, [&](auto cb, auto* d, auto* e) {
        return api_.parser_push(parser_, bytes(t), cb, d, e);
    });
}
bool ChatOutputParser::finish(ChatEnd end, const ChatOutputSink& sink) {
    return run_op(sink, [&](auto cb, auto* d, auto* e) {
        return api_.parser_finish(parser_, as<int32_t>(end), cb, d, e);
    });
}
}
