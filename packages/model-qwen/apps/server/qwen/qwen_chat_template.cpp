#include "sglang/model_qwen/detail/plugin/chat_template.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"
#include "sglang/model_qwen/detail/server/qwen/qwen_tool_syntax.h"
#include "sglang/tokenizer/digest.h"
#include "sglang/tokenizer/json_schema_pattern.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <set>
#include <tuple>

namespace sglang::model_qwen {
namespace {
using json::get;
using namespace std::string_view_literals;
using Str = std::string;
using Sv = std::string_view;
using Sz = std::size_t;
using Obj = json::OrderedObject;
using Val = json::Value;
using OptSv = std::optional<Sv>;
using Inv = std::invalid_argument;
template <class T> using Vec = std::vector<T>;
using Turn = std::pair<Sv, const Obj*>;
struct Vis {
    Sz img = 0, vid = 0;
    bool num = false;
};
constexpr auto has = [](auto p) { return p != nullptr; };
constexpr auto u8 = [](char c) { return static_cast<unsigned char>(c); };
constexpr auto fld = [](const auto& v, Sv k) { return get_ordered(v, k); };
constexpr auto req = [](bool ok, const auto& m) {
    if (!ok)
        throw Inv(m);
};
constexpr auto s_fld = [](const Obj& o, Sv k) {
    const auto* v = get(o, k);
    return has(v) ? v->string() : OptSv{};
};
constexpr auto b_fld = [](const Obj& o, Sv k, bool d) {
    const auto* v = get(o, k);
    if (!has(v))
        return d;
    return req(v->boolean().has_value(), "Expected boolean " + Str(k)),
           v->boolean().value_or(false);
};
constexpr auto read_think = [](const Obj& m) -> Sv {
    for (const auto k : {"reasoning_content"sv, "thinking"sv, "reasoning"sv})
        if (const auto* v = get(m, k); has(v) && !v->is_null())
            return trim_chat_text(v->string().value_or(""));
    return {};
};
Str checked_file(const std::filesystem::path& p, Sz sz, Sv dig) {
    std::ifstream s(p, std::ios::binary);
    Str d(sz, '\0');
    if (!s.read(d.data(), static_cast<std::streamsize>(sz)) ||
        s.peek() != std::char_traits<char>::eof() || tokenizer::sha256(d) != dig)
        throw std::runtime_error("Missing or incompatible checkpoint file: " + p.string());
    return d;
}
Str cp_lit(Sv src, Sv pfx) {
    const auto st = src.find(pfx);
    const auto end = st == Sv::npos ? Sv::npos : src.find(pfx[0], st + 1);
    if (end == Sv::npos)
        throw std::logic_error("Missing literal in the pinned chat template");
    Str out;
    for (Sz i = st + 1; i < end; ++i)
        if (src[i] != '\\')
            out += src[i];
        else if (i + 1 == end || src[i + 1] != 'n')
            throw std::logic_error("Unexpected escape in the pinned chat template");
        else
            out += '\n', ++i;
    return out;
}
void add_media(Str& out, const Obj& p, bool img, bool sys, Vis& vis, bool cnt, ChatInput in) {
    req(!sys,
        img ? "System message cannot contain images." : "System message cannot contain videos.");
    if (in != ChatInput::checkpoint_template)
        for (const auto& [k, v] : p)
            if (k != "type")
                req(k == "image" || k == "image_url" || k == "video" || k == "video_url" ||
                        k == "url",
                    "Unexpected field in a media placeholder: " + k),
                    req(v.is_null(), "Media payloads are unsupported by the text decoder");
    auto& n = img ? vis.img : vis.vid;
    if (n += static_cast<Sz>(cnt); vis.num)
        out += (img ? "Picture " : "Video ") + std::to_string(n) + ": ";
    out += img ? "<|vision_start|><|image_pad|><|vision_end|>"
               : "<|vision_start|><|video_pad|><|vision_end|>";
}
Sv render_content(Str& buf, const Obj& msg, Vis& vis, bool cnt, bool sys, ChatInput in) {
    const auto* val = get(msg, "content");
    if (!has(val) || val->is_null())
        return {};
    if (const auto s = val->string(); s.has_value())
        return trim_chat_text(*s);
    req(has(val->array()), "Unexpected content type."), buf.clear();
    for (const auto& item : *val->array()) {
        const auto* p = item.ordered_object();
        req(has(p), "Expected an object in content parts");
        const auto ty = s_fld(*p, "type");
        req(in == ChatInput::checkpoint_template || ty.has_value() || !has(get(*p, "type")),
            "Expected a string content part type");
        if (const bool img = has(get(*p, "image")) || has(get(*p, "image_url")) || ty == "image";
            img || has(get(*p, "video")) || ty == "video") {
            add_media(buf, *p, img, sys, vis, cnt, in);
        } else {
            const auto txt = s_fld(*p, "text");
            req(txt.has_value() &&
                    (in == ChatInput::checkpoint_template || !ty.has_value() || *ty == "text"),
                "Unexpected item type in content.");
            buf += txt.value_or("");
        }
    }
    return trim_chat_text(buf);
}
void add_scalar(Str& out, const Val& v, bool wire) {
    if (const auto s = v.string(); s.has_value())
        json::append_quoted(out, *s, true);
    else if (const auto i = v.signed_integer(); i.has_value())
        out += std::to_string(*i);
    else if (const auto u = v.unsigned_integer(); u.has_value())
        out += std::to_string(*u);
    else if (const auto* w = v.wide_integer(); has(w))
        out += w->digits;
    else if (const auto b = v.boolean(); b.has_value())
        out += *b ? "true" : "false";
    else if (v.is_null())
        out += "null";
    else if (const auto d = v.number(); !d.has_value())
        throw std::logic_error("Expected a value from ordered JSON");
    else if (wire && std::isinf(*d))
        out += std::signbit(*d) ? "-1e999" : "1e999";
    else if (std::isnan(*d))
        out += std::signbit(*d) ? "-n.n" : "n.n";
    else
        qwen_tool_syntax::append_float(out, *d);
}
void add_json(Str& out, const Val& root, bool compact = false, bool wire = false) {
    const Sv sp = compact ? "" : " ";
    Vec<std::tuple<const Obj*, const json::Array*, Sz, Sz>> stk;
    for (const auto* cur = &root; has(cur);) {
        if (const auto* o = cur->ordered_object(); has(o))
            out += '{', stk.emplace_back(o, nullptr, o->size(), 0);
        else if (const auto* a = cur->array(); has(a))
            out += '[', stk.emplace_back(nullptr, a, a->size(), 0);
        else
            add_scalar(out, *cur, wire);
        for (cur = nullptr; !stk.empty();) {
            auto& [o, a, sz, nx] = stk.back();
            if (nx == sz) {
                out += has(o) ? '}' : ']', stk.pop_back();
                continue;
            }
            if (nx != 0)
                out += ',', out += sp;
            if (has(o))
                json::append_quoted(out, (*o)[nx].first, true), out += ':', out += sp,
                    cur = &(*o)[nx++].second;
            else
                cur = &(*a)[nx++];
            break;
        }
    }
}
void add_call_args(Str& out, const Val& av, ChatInput in) {
    Val parsed;
    const auto* args = av.ordered_object();
    if (const auto s = av.string(); in != ChatInput::checkpoint_template && s.has_value())
        try {
            parsed = parse_chat_arguments(*s, json::ordered), args = parsed.ordered_object();
        } catch (const json::ParseError&) {
            throw Inv("Tool-call arguments must contain a JSON object");
        }
    req(has(args), "Tool-call arguments must be an object");
    for (const auto& [k, a] : *args) {
        out += "<parameter=", out += k, out += ">\n";
        if (const auto s = a.string(); s.has_value())
            out += *s;
        else
            add_json(out, a);
        out += "\n</parameter>\n";
    }
}
void add_tool_calls(Str& out, const Obj& msg, bool has_c, ChatInput in) {
    const auto* val = get(msg, "tool_calls");
    if (!has(val) || val->is_null())
        return;
    req(has(val->array()), "Expected an array of tool calls");
    Sv sep = has_c ? "\n\n" : "";
    for (const auto& call : *val->array()) {
        const auto* fn = call.ordered_object();
        if (const auto* ty = has(fn) ? get(*fn, "type") : nullptr;
            in != ChatInput::checkpoint_template && has(ty) && ty->string() != "function")
            throw Inv("Only function tool-call history is supported");
        if (const auto* w = has(fn) ? get(*fn, "function") : nullptr; has(w))
            fn = w->ordered_object();
        const auto nm = has(fn) ? s_fld(*fn, "name") : OptSv{};
        req(nm.has_value(), "Expected a tool-call function name");
        out += sep, out += "<tool_call>\n<function=", out += nm.value_or(""), out += ">\n";
        if (const auto* av = get(*fn, "arguments"); has(av) && av->string() != "")
            add_call_args(out, *av, in);
        out += "</function>\n</tool_call>", sep = "\n";
    }
}
bool add_replayed(Str& out, const Obj& msg, bool think, ChatInput in, Vec<Sz>& bnds) {
    if (in != ChatInput::openai && in != ChatInput::openai_raw)
        return false;
    const auto* cs = get(msg, "tool_calls");
    const auto* v = get(msg, "content");
    const auto txt = !has(v) || v->is_null() ? OptSv{""sv} : v->string();
    if (!txt.has_value() ||
        (has(cs) && !cs->is_null() && (!has(cs->array()) || !cs->array()->empty())))
        return false;
    if (const auto raw = s_fld(msg, "reasoning_content"); raw.has_value())
        out += "<think>\n", bnds.push_back(out.size()), out += *raw, out += "</think>";
    else if (!think && read_think(msg).empty())
        out += "<think>\n\n</think>\n\n", bnds.push_back(out.size());
    else if (in == ChatInput::openai_raw && read_think(msg).empty() &&
             txt->find("</think>") != Sv::npos)
        out += "<think>\n", bnds.push_back(out.size());
    else
        return false;
    return out += *txt, true;
}
void add_turns(Str& out, const Vec<Turn>& ts, Vis& vis, bool think, bool keep, Sz q, ChatInput in,
               Vec<Sz>& bnds) {
    Str sc;
    for (Sz i = 0; i < ts.size(); ++i) {
        const auto [role, msg] = ts[i];
        const auto c = render_content(sc, *msg, vis, true, role == "system", in);
        if (role == "system") {
            req(i == 0, "System message must be at the beginning.");
        } else if (role == "user") {
            out += "<|im_start|>user\n", out += c, out += "<|im_end|>\n";
        } else if (role == "assistant") {
            out += "<|im_start|>assistant\n";
            if (!keep || !add_replayed(out, *msg, think, in, bnds)) {
                if (keep || i > q)
                    out += "<think>\n", out += read_think(*msg), out += "\n</think>\n\n";
                out += c, add_tool_calls(out, *msg, !c.empty(), in);
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += i != 0 && ts[i - 1].first != "tool" ? "<|im_start|>user" : "",
                out += "\n<tool_response>\n", out += c, out += "\n</tool_response>",
                out += i + 1 == ts.size() || ts[i + 1].first != "tool" ? "<|im_end|>\n" : "";
        } else {
            throw Inv("Unexpected message role.");
        }
    }
}
void add_system(Str& out, Sv rinst, const ChatTools& sel, Sv sys, Sv intro, Sv inst) {
    if (rinst.empty() && sel.tools.empty() && sys.empty())
        return;
    out += "<|im_start|>system\n", out += rinst,
        out += !rinst.empty() && (!sel.tools.empty() || !sys.empty()) ? "\n\n" : "";
    if (!sel.tools.empty()) {
        out += intro;
        for (const auto& t : sel.tools)
            req(has(t.ordered_object()), "Expected a tool schema object"), out += '\n',
                add_json(out, t);
        out += "\n</tools>", out += inst, out += sys.empty() ? "" : "\n\n";
    }
    out += sys, out += "<|im_end|>\n";
}
Vec<Turn> read_turns(const Obj& chat) {
    const auto* mv = get(chat, "messages");
    req(has(mv) && has(mv->array()) && !mv->array()->empty(),
        "No messages provided. Expected a nonempty array.");
    Vec<Turn> ts;
    ts.reserve(mv->array()->size());
    for (const auto& it : *mv->array()) {
        const auto* m = it.ordered_object();
        const auto r = has(m) ? s_fld(*m, "role") : OptSv{};
        req(r.has_value(), "Expected a message object with a string role");
        const auto rv = r.value_or("");
        ts.emplace_back(rv == "root" || rv == "developer" ? "system"sv : rv, m);
    }
    return ts;
}
Sz last_user_query(const Vec<Turn>& ts, Vis& vis, ChatInput in) {
    Str sc;
    for (auto i = ts.size(); i-- > 0;)
        if (ts[i].first == "user")
            if (const auto c = render_content(sc, *ts[i].second, vis, false, false, in);
                !c.starts_with("<tool_response>"sv) || !c.ends_with("</tool_response>"sv))
                return i;
    throw Inv("No user query found in messages.");
}
struct QwenChatTemplate final : ChatTemplate {
    Str xhigh_, low_, intro_, inst_;
    explicit QwenChatTemplate(const std::filesystem::path& cp) {
        checked_file(cp / "tokenizer_config.json", 9984,
                     "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e");
        const auto s =
            checked_file(cp / "chat_template.jinja", 9004,
                         "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375");
        xhigh_ = cp_lit(s, "'Reasoning effort is set to xhigh."),
        low_ = cp_lit(s, "'Reasoning effort is set to low."), intro_ = cp_lit(s, "\"# Tools"),
        inst_ = cp_lit(s, "'\\n\\nIf you choose to call");
    }
    Str render(const Obj& chat, ChatInput in) const override {
        return render(chat, in, select_qwen_chat_tools(chat));
    }
    Str render(const Obj& chat, ChatInput in, const ChatTools& sel, Vec<Sz>* bounds = nullptr,
               Sz* ret = nullptr) const override {
        const auto ts = read_turns(chat);
        const bool think = b_fld(chat, "enable_thinking", true);
        const bool keep = b_fld(chat, "preserve_thinking", true);
        const bool gen = b_fld(chat, "add_generation_prompt", in != ChatInput::checkpoint_template);
        Vis vis{0, 0, b_fld(chat, "add_vision_id", false)};
        Sv rinst;
        if (think) {
            const auto* v = get(chat, "reasoning_effort");
            const auto eff = has(v) ? v->string() : OptSv{"xhigh"sv};
            req(eff == "xhigh" || eff == "low" || eff == "medium",
                "Unexpected reasoning effort. Expected xhigh, medium or low.");
            if (eff != "medium")
                rinst = eff == "xhigh" ? xhigh_ : low_;
        }
        Str out;
        Str sc;
        const auto sys = ts[0].first == "system"
                             ? render_content(sc, *ts[0].second, vis, false, true, in)
                             : Sv{};
        add_system(out, rinst, sel, sys, intro_, inst_);
        Vec<Sz> unused;
        add_turns(out, ts, vis, think, keep, last_user_query(ts, vis, in), in,
                  has(bounds) ? *bounds : unused);
        if (has(ret))
            *ret = gen && (ts.back().first == "user" || ts.back().first == "tool") ? out.size() : 0;
        if (gen)
            out += think ? "<|im_start|>assistant\n<think>\n"
                         : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return out;
    }
};
Vec<const Val*> collect_tools(const Obj& chat) {
    Vec<const Val*> eff;
    const auto add_ts = [&](const Val* v) {
        if (!has(v) || v->is_null())
            return;
        req(has(v->array()), "Expected an array of tool schemas");
        for (const auto& t : *v->array())
            eff.push_back(&t);
    };
    add_ts(get(chat, "tools"));
    if (const auto* ls = get(chat, "messages"); has(ls) && has(ls->array()))
        for (const auto& m : *ls->array())
            if (const auto* t = fld(m, "tools"); has(t) && !t->is_null()) {
                const auto* r = fld(m, "role");
                if (has(r) && (r->string() == "system" || r->string() == "developer" ||
                               r->string() == "root"))
                    add_ts(t);
                else
                    req(has(t->array()) && t->array()->empty(),
                        "Message tools require a privileged instruction role");
            }
    return eff;
}
std::pair<ChatToolChoice, Sv> read_choice(const Obj& chat) {
    const auto* s = get(chat, "tool_choice");
    if (!has(s) || s->is_null() || s->string() == "auto")
        return {ChatToolChoice::automatic, {}};
    if (const auto t = s->string(); t == "none" || t == "required")
        return {t == "none" ? ChatToolChoice::none : ChatToolChoice::required, {}};
    const auto* ty = fld(*s, "type");
    const auto* fn = fld(*s, "function");
    const auto* nm = has(fn) ? fld(*fn, "name") : nullptr;
    const auto txt = has(nm) ? nm->string() : OptSv{};
    req(has(ty) && ty->string() == "function" && txt.has_value() && !txt->empty(),
        "Unsupported tool_choice. Expected auto, none, required, or a named function.");
    return {ChatToolChoice::named, txt.value_or("")};
}
}
namespace qwen_tool_syntax {
Sv trim(Sv t, Sv ws) {
    const auto i = t.find_first_not_of(ws);
    return i == Sv::npos ? Sv{} : t.substr(i, t.find_last_not_of(ws) - i + 1);
}
Sv trim_line_feeds(Sv t) {
    if (!t.empty() && t[0] == '\n')
        t.remove_prefix(1);
    return !t.empty() && t.back() == '\n' ? t.substr(0, t.size() - 1) : t;
}
bool equals_folded(Sv t, Sv lo) {
    return std::equal(t.begin(), t.end(), lo.begin(), lo.end(), [](char a, char b) {
        return (a >= 'A' && a <= 'Z' ? static_cast<char>(a + 32) : a) == b;
    });
}
bool append_integer(Str& out, Sv t, Sz max_d) {
    const bool neg = !t.empty() && t[0] == '-';
    if (neg || (!t.empty() && t[0] == '+'))
        t.remove_prefix(1);
    if (t.empty() || t.size() > max_d || t.find_first_not_of("0123456789") != Sv::npos)
        return false;
    const auto i = t.find_first_not_of('0');
    if (neg && i != Sv::npos)
        out += '-';
    return out += i == Sv::npos ? "0" : t.substr(i), true;
}
std::errc parse_float(Sv& t, double& v) {
    if (t.size() > 1 && t[0] == '+' && t[1] != '-')
        t.remove_prefix(1);
    if (t.empty())
        return std::errc::invalid_argument;
    const auto p = std::from_chars(t.data(), t.data() + t.size(), v);
    return p.ptr == t.data() + t.size() ? p.ec : std::errc::invalid_argument;
}
void append_float_spelling(Str& out, Sv sp) {
    out += sp, out += sp.find_first_of(".eE") == Sv::npos ? ".0" : "";
}
void append_float(Str& out, double v) {
    if (std::isnan(v)) {
        out += "NaN";
    } else if (std::isinf(v)) {
        out += v < 0 ? "-Infinity" : "Infinity";
    } else {
        const auto m = std::abs(v);
        const auto f = m == 0 || (m >= 1e-4 && m < 1e16) ? std::chars_format::fixed
                                                         : std::chars_format::scientific;
        std::array<char, 64> b{};
        const auto r = std::to_chars(b.data(), b.data() + b.size(), v, f);
        append_float_spelling(out, {b.data(), static_cast<Sz>(r.ptr - b.data())});
    }
}
void append_json(Str& out, const Val& v) {
    add_json(out, v);
}
}
bool is_template_option(Sv k) {
    return k == "enable_thinking" || k == "preserve_thinking" || k == "reasoning_effort" ||
           k == "add_vision_id";
}
void normalize_template_options(Obj& chat) {
    const auto it = std::ranges::find(chat, "chat_template_kwargs", &Obj::value_type::first);
    if (it == chat.end())
        return;
    auto val = std::move(it->second);
    if (chat.erase(it); val.is_null())
        return;
    req(has(val.ordered_object()), "Expected a chat_template_kwargs object");
    for (auto& [k, v] : *val.ordered_object())
        if (req(is_template_option(k), "Unsupported chat_template_kwargs option"),
            !has(get(chat, k)))
            chat.emplace_back(std::move(k), std::move(v));
}
bool ChatTools::forced() const {
    return choice == ChatToolChoice::required || choice == ChatToolChoice::named;
}
ChatTemplate::~ChatTemplate() = default;
ChatTemplate::ChatTemplate() = default;
ChatTemplate::ChatTemplate(const ChatTemplate&) = default;
ChatTemplate& ChatTemplate::operator=(const ChatTemplate&) = default;
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;
Val parse_chat_arguments(Sv args, const json::ParseOptions& syn) {
    auto p = json::parse(args, syn);
    return req(has(p.ordered_object()), "Tool-call arguments must be an object"), p;
}
Sv trim_chat_text(Sv t) {
    const auto sp = [](Sv s) {
        if (s.size() > 3)
            return false;
        const char32_t c = s.size() == 1 ? u8(s[0]) : read_utf8(s)[0];
        return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) ||
               (c >= 0x2000 && c <= 0x200a) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
               c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
    };
    for (Sz n = 0; !t.empty(); t.remove_prefix(n))
        if (n = utf8_lead(u8(t[0])).size; !sp(t.substr(0, n)))
            break;
    while (!t.empty()) {
        auto i = t.size() - 1;
        while ((u8(t[i]) & 0xc0) == 0x80)
            --i;
        if (!sp(t.substr(i)))
            break;
        t.remove_suffix(t.size() - i);
    }
    return t;
}
Str chat_template_json(const Val& v, bool compact) {
    Str out;
    return add_json(out, v, compact), out;
}
Str model_wire_json(const Val& v) {
    Str out;
    return add_json(out, v, true, true), out;
}
ChatTools select_qwen_chat_tools(const Obj& chat) {
    const auto [ch, sel] = read_choice(chat);
    ChatTools out{{}, ch, b_fld(chat, "parallel_tool_calls", false), false};
    const auto eff = collect_tools(chat);
    if (out.choice == ChatToolChoice::none)
        return out;
    std::set<Sv> names;
    for (const auto* tool : eff) {
        const auto* ty = fld(*tool, "type");
        const auto* fn = fld(*tool, "function");
        const auto* v = has(fn) ? fld(*fn, "name") : nullptr;
        const auto nm = has(v) ? v->string().value_or("") : ""sv;
        req(has(ty) && ty->string() == "function" && !nm.empty() && nm.size() <= 64 &&
                nm.find_first_of("<>\r\n") == Sv::npos && names.emplace(nm).second,
            "Expected unique function tools with valid names");
        if (out.choice == ChatToolChoice::named && nm != sel)
            continue;
        if (const auto* s = fld(*fn, "strict"); has(s) && !s->is_null())
            req(s->boolean().has_value(), "Expected boolean function.strict"),
                out.strict |= s->boolean().value_or(false);
        out.tools.push_back(*tool);
    }
    return req(!out.forced() || !out.tools.empty(),
               "Required or named tool_choice needs an advertised function"),
           out;
}
std::unique_ptr<const ChatTemplate> load_qwen_chat_template(const std::filesystem::path& cp) {
    return std::make_unique<const QwenChatTemplate>(cp);
}
bool tool_constraint_applies(const ChatTools& t) {
    return (t.forced() || (t.choice == ChatToolChoice::automatic && t.strict)) && !t.tools.empty();
}
std::shared_ptr<const TokenConstraint>
QwenToolConstraints::compile(const Tokenizer& tok, const ChatTools& tools, bool open_think) {
    if (!tool_constraint_applies(tools))
        return nullptr;
    Str pat = "(?:";
    for (Sz i = 0; i < tools.tools.size(); ++i) {
        const auto& fn = *fld(tools.tools[i], "function");
        const auto nm = fld(fn, "name")->string();
        req(nm.has_value(), "Expected unique function tools with valid names");
        const auto* st = fld(fn, "strict");
        pat += (i != 0 ? "|" : "") +
               tokenizer::regex_literal("\n<function=" + Str(nm.value_or("")) + ">\n");
        try {
            pat += has(st) && st->boolean().value_or(false)
                       ? tokenizer::xml_parameters_pattern(fld(fn, "parameters"))
                       : "(?:\n|(?:<parameter=[^<>\\x00-\\x1f]+>\n" +
                             Str(tokenizer::xml_string_pattern) + "\n</parameter>\n)+)";
        } catch (const Inv& e) {
            throw Inv("Strict tool " + Str(nm.value_or("")) + ": " + e.what());
        }
        pat += tokenizer::regex_literal("</function>\n</tool_call>");
    }
    pat += ')';
    auto mode = TriggeredConstraintMode::optional;
    if (tools.choice == ChatToolChoice::named)
        mode = TriggeredConstraintMode::single;
    else if (tools.choice == ChatToolChoice::required)
        mode = TriggeredConstraintMode::required;
    const std::scoped_lock lock(mutex_);
    const auto it = std::ranges::find_if(entries_, [&](const Entry& e) {
        return e.mode == mode && e.parallel == tools.parallel &&
               e.prompt_has_open_think == open_think && e.pattern == pat;
    });
    if (it != entries_.end())
        return entries_.splice(entries_.begin(), entries_, it), it->constraint;
    auto c = TokenConstraint::compile_triggered(tok, pat, mode, "<tool_call>", tools.parallel,
                                                open_think ? Sv{"</think>"} : Sv{});
    if (entries_.push_front({std::move(pat), mode, tools.parallel, open_think, c});
        entries_.size() > 8)
        entries_.pop_back();
    return c;
}
}
