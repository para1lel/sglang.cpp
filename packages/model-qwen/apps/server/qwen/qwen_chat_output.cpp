#include "sglang/model_qwen/detail/plugin/qwen_parser.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"
#include "sglang/model_qwen/detail/server/qwen/qwen_tool_syntax.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <list>
#include <span>

namespace sglang::model_qwen {
namespace {
using namespace std::string_view_literals;
using namespace qwen_tool_syntax;
using Inv = std::invalid_argument;
using Str = std::string;
using Sv = std::string_view;
using Sz = std::size_t;
using Type = ChatArgumentType;
using Val = json::Value;
constexpr Sv kTO = "<think>", kTC = "</think>", kWs = " \t\r\n";
enum class Act : int { kNext, kWait, kClose, kRestart, kNested, kAbandon };
enum class St : int { kFn, kFnNm, kPar, kParNm, kVal, kValT, kCls, kRec };
using Span = std::pair<Sz, Sz>;
using Scan = std::pair<Act, Sz>;
constexpr auto arr = [](auto... xs) { return std::array{xs...}; };
constexpr auto has = [](auto p) { return p != nullptr; };
constexpr auto fld = [](const auto& v, Sv k) { return get_ordered(v, k); };
constexpr auto req = [](bool ok, const char* msg) {
    if (!ok)
        throw Inv(msg);
};
constexpr auto valid_lbl = [](Sv s) {
    return !s.empty() && s.find_first_of("<>\r\n") == Sv::npos && trim(s, kWs) == s;
};
Type arg_type(const Val& v) {
    constexpr auto ns =
        arr("string"sv, "integer"sv, "number"sv, "boolean"sv, "object"sv, "array"sv, "null"sv);
    const auto* it = std::ranges::find(ns, v.string());
    return req(it != ns.end(), "Unsupported tool parameter type"),
           static_cast<Type>(it - ns.begin());
}
std::span<const Val> read_type(const Val& s, std::vector<ChatArgumentType>& ts) {
    req(has(s.ordered_object()) && !has(fld(s, "$ref")),
        "Expected a supported tool parameter schema");
    if (const auto* t = fld(s, "type"); has(t)) {
        if (const auto* a = t->array(); has(a) && !a->empty())
            for (const auto& x : *a)
                ts.push_back(arg_type(x));
        else
            ts.push_back(arg_type(*t));
        return {};
    }
    const auto* c = has(fld(s, "anyOf")) ? fld(s, "anyOf") : fld(s, "oneOf");
    if (!has(c))
        return ts.push_back(Type::string), std::span<const Val>{};
    const auto* a = c->array();
    return req(has(a) && !a->empty(), "Expected a nonempty tool parameter type union"),
           std::span<const Val>{*a};
}
Sv schema_name(const Val* v) {
    const auto n = has(v) ? v->string().value_or("") : ""sv;
    return req(valid_lbl(n), "Expected a nonempty tool or tool parameter name"), n;
}
Str enum_lit(const Val& v) {
    if (const auto i = v.signed_integer(); i.has_value())
        return std::to_string(*i);
    if (const auto u = v.unsigned_integer(); u.has_value())
        return std::to_string(*u);
    if (const auto b = v.boolean(); b.has_value())
        return *b ? "true" : "false";
    return v.is_null() ? "null" : "";
}
void read_prop(ChatToolProperty& out, const Val& prop, bool strict) {
    std::array<std::span<const Val>, 33> pd{{{&prop, 1}}};
    for (Sz d = 0; !pd[d].empty() || d != 0;)
        if (pd[d].empty()) {
            --d;
        } else {
            const auto ch = read_type(pd[d][0], out.types);
            if (pd[d] = pd[d].subspan(1); !ch.empty())
                req(d < 32, "Expected a supported tool parameter schema"), pd[++d] = ch;
        }
    if (const auto* cs = strict && !has(fld(prop, "type")) ? fld(prop, "enum") : nullptr;
        has(cs) && has(cs->array())) {
        for (const auto& v : *cs->array())
            if (Str s; v.string().has_value())
                json::append_quoted(s, v.string().value_or("")),
                    out.enum_values.emplace(v.string().value_or(""), std::move(s));
            else if (s = enum_lit(v); !s.empty())
                out.enum_values.emplace(s, s);
    }
}
ChatToolSchema read_schema(const Val* v, bool strict) {
    ChatToolSchema s;
    if (s.strict = strict; !has(v) || v->is_null())
        return s;
    const auto* t = fld(*v, "type");
    req(has(v->ordered_object()) && (!has(t) || t->string() == "object") && !has(fld(*v, "$ref")) &&
            !has(fld(*v, "anyOf")) && !has(fld(*v, "oneOf")),
        "Expected an object as the tool parameters schema");
    if (const auto* pr = fld(*v, "properties"); has(pr)) {
        req(has(pr->ordered_object()), "Expected an object for tool parameter properties");
        for (const auto& [nm, prop] : *pr->ordered_object())
            req(valid_lbl(nm), "Expected a valid tool parameter name"),
                read_prop(s.properties[nm], prop, strict);
    }
    if (const auto* rq = fld(*v, "required"); has(rq)) {
        req(has(rq->array()), "Expected an array for required tool parameters");
        for (const auto& it : *rq->array())
            s.required.emplace(schema_name(&it));
    }
    if (const auto* ad = fld(*v, "additionalProperties"); has(ad))
        req(ad->boolean().has_value(), "Expected boolean additionalProperties for tools"),
            s.additional_properties = ad->boolean().value_or(false);
    return s;
}
bool append_arg(Str& out, Sv raw, Type tp) {
    auto txt = trim(raw, kWs);
    if (tp == Type::string)
        return json::append_quoted(out, raw), true;
    if (tp == Type::integer)
        return append_integer(out, txt);
    if (tp == Type::number) {
        if (append_integer(out, txt))
            return true;
        double n = 0;
        if (parse_float(txt, n) != std::errc{} || !std::isfinite(n))
            return false;
        std::array<char, 64> b{};
        const auto r = std::to_chars(b.data(), b.data() + b.size(), n);
        return append_float_spelling(out, {b.data(), static_cast<Sz>(r.ptr - b.data())}), true;
    }
    if (tp == Type::boolean && (equals_folded(txt, "true") || equals_folded(txt, "false")))
        return out += equals_folded(txt, "true") ? "true" : "false", true;
    if (tp == Type::null && raw == "null")
        return out += "null", true;
    if (tp == Type::boolean || tp == Type::null)
        return false;
    try {
        const auto v = json::parse(txt);
        if (tp == Type::object ? has(v.object()) : has(v.array()))
            return out += txt, true;
        return false;
    } catch (const json::ParseError&) {
        return false;
    }
}
struct ToolFrame {
    using enum Act;
    using enum St;
    const ChatOutputOptions* opts;
    const ChatToolSchema* sc = nullptr;
    St st = kFn;
    Sz start, pos, fstart = 0, nstart = 0;
    std::list<Span> prov;
    Str nm, key, args = "{";
    std::set<Str, std::less<>> seen;
    bool syn_ok = true, args_ok = true, vstart = false, jval = false, quot = false, esc = false;
    explicit ToolFrame(const ChatOutputOptions* o, Sz s = 0)
        : opts(o), start(s), pos(s + tool_open.size()) {
    }
    Sv name() const {
        return has(sc) && syn_ok && args_ok ? Sv{nm} : Sv{};
    }
    bool complete_trunc(Sv in) {
        if (!has(sc) || !syn_ok || !args_ok)
            return false;
        if (st == kVal || st == kValT) {
            auto raw = in.substr(fstart);
            if (const auto i = raw.rfind('<'); i != Sv::npos)
                if (const auto tail = raw.substr(i); std::ranges::any_of(
                        arr(parameter_close, parameter_open, function_close, tool_close),
                        [&](Sv t) { return tail.size() < t.size() && t.starts_with(tail); }))
                    raw = raw.substr(0, i);
            convert(raw, true);
        } else if (st != kPar && st != kParNm && st != kCls) {
            return false;
        }
        return args += '}', args_ok;
    }
    Scan marker(Sv in, St nx, Sv tag) {
        const auto rem = in.substr(pos);
        if (rem.starts_with(tag))
            return pos += tag.size(), fstart = pos, st = nx, Scan{kNext, 0};
        if (tag.starts_with(rem))
            return {kWait, 0};
        return st = kRec, Scan{kNext, 0};
    }
    Scan label(Sv in, bool fn) {
        const auto e = in.find_first_of("<>\r\n", pos);
        if (e == Sv::npos)
            return pos = in.size(), Scan{kWait, 0};
        if (in[e] != '>')
            return st = kRec, pos = e, Scan{kNext, 0};
        const auto p = in.substr(fstart, e - fstart);
        syn_ok &= valid_lbl(p), pos = e + 1;
        if (fn) {
            if (has(opts) && syn_ok)
                if (nm = p; opts->tools.contains(p))
                    sc = &opts->tools.find(p)->second;
            st = kPar;
        } else {
            key = p, fstart = pos, vstart = jval = quot = esc = false, st = kVal;
        }
        return {kNext, 0};
    }
    void convert(Sv raw, bool partial = false) {
        if (!has(sc) || !syn_ok || !args_ok)
            return;
        const auto it = sc->properties.find(key);
        const bool unk = it == sc->properties.end() && !sc->additional_properties;
        if (unk || seen.contains(key)) {
            args_ok &= partial;
            return;
        }
        seen.emplace(key);
        raw = trim_line_feeds(raw), args += seen.size() != 1 ? "," : "",
        json::append_quoted(args, key), args += ':';
        if (!sc->strict && equals_folded(raw, "null")) {
            args += "null";
        } else if (it == sc->properties.end()) {
            json::append_quoted(args, raw);
        } else {
            const auto& [ts, cs] = it->second;
            if (cs.empty())
                args_ok = std::ranges::any_of(ts, [&](Type t) { return append_arg(args, raw, t); });
            else if (const auto c = cs.find(raw); c != cs.end())
                args += c->second;
            else
                args_ok = false;
            if (partial && !args_ok)
                json::append_quoted(args, raw), args_ok = true;
        }
    }
    bool skip_char(char ch) {
        if (!vstart && kWs.find(ch) == Sv::npos) {
            vstart = true, jval = ch == '{' || ch == '[';
            if (jval && has(sc) && sc->strict)
                if (const auto it = sc->properties.find(key); it != sc->properties.end())
                    jval = std::ranges::any_of(it->second.types, [](Type t) {
                        return t == Type::object || t == Type::array;
                    });
        }
        if (quot) {
            const bool pe = esc;
            return esc = !pe && ch == '\\', quot = pe || ch != '"', true;
        }
        return quot = jval && ch == '"', ch != '<';
    }
    Scan scan_val(Sv in) {
        for (; pos < in.size(); ++pos) {
            if (skip_char(in[pos]))
                continue;
            const auto rest = in.substr(pos);
            for (const auto tag :
                 {parameter_close, parameter_open, function_close, tool_close, tool_open}) {
                if (rest.starts_with(tag)) {
                    if (tag == parameter_close)
                        convert(in.substr(fstart, pos - fstart)), pos += tag.size(), prov.clear(),
                            st = kPar;
                    else if (tag == tool_open)
                        nstart = pos, pos += tag.size(), st = kValT;
                    else if (tag == function_close || tag == tool_close)
                        return {kAbandon, pos + tag.size()};
                    else
                        prov.clear(), st = kRec;
                    return {kNext, 0};
                }
                if (tag.starts_with(rest))
                    return {kWait, 0};
            }
        }
        return {kWait, 0};
    }
    Scan scan_rec(Sv in) {
        constexpr auto ts = arr(std::pair{tool_close, kCls}, std::pair{tool_open, kRec},
                                std::pair{function_open, kFnNm}, std::pair{parameter_open, kParNm},
                                std::pair{parameter_close, kRec});
        for (syn_ok = false; pos < in.size(); ++pos) {
            pos = std::min(in.find('<', pos), in.size());
            const auto rest = in.substr(pos);
            for (const auto& [tag, nx] : ts) {
                if (tag.starts_with(rest) && rest.size() < tag.size())
                    return {kWait, 0};
                if (!rest.starts_with(tag))
                    continue;
                if (tag == tool_close)
                    return {kClose, pos + tag.size()};
                if (nx != kRec)
                    return marker(in, nx, tag);
                if (tag == tool_open || start != 0)
                    return {kRestart, pos};
            }
        }
        return {kWait, 0};
    }
    Scan advance(Sv in) {
        if (st == kFn)
            return marker(in, kFnNm, function_open);
        if (st == kFnNm || st == kParNm)
            return label(in, st == kFnNm);
        if (st == kPar) {
            const auto r = in.substr(pos);
            const bool end = r.starts_with(function_close) || function_close.starts_with(r);
            return marker(in, end ? kCls : kParNm, end ? function_close : parameter_open);
        }
        if (st == kVal)
            return scan_val(in);
        if (st == kValT) {
            const auto r = in.substr(pos);
            if (r.starts_with(function_open))
                return {kNested, nstart};
            if (function_open.starts_with(r))
                return {kWait, 0};
            return st = kVal, Scan{kNext, 0};
        }
        if (st == kCls) {
            if (!in.substr(pos).starts_with(tool_close))
                return marker(in, kRec, tool_close);
            if (has(sc))
                args_ok &= std::ranges::all_of(sc->required,
                                               [&](const auto& n) { return seen.contains(n); }),
                    args += '}';
            return {kClose, pos + tool_close.size()};
        }
        return scan_rec(in);
    }
    Scan scan(Sv in) {
        for (;;) {
            if (st == kFn || st == kPar || st == kCls || st == kValT)
                pos = std::min(in.find_first_not_of(kWs, pos), in.size());
            if (const auto r = advance(in); r.first != kNext)
                return r;
        }
    }
};
}
bool ChatOutputOptions::enabled() const {
    return separate_reasoning || !tools.empty();
}
bool ChatOutputOptions::accepts_tool_calls(Sz calls) const {
    return !tools.empty() && (parallel_tool_calls || calls == 0);
}
void read_chat_tools(ChatOutputOptions& opts, const json::Array& tools) {
    for (const auto& tool : tools) {
        const auto* t = fld(tool, "type");
        const auto* fn = fld(tool, "function");
        req(has(t) && t->string() == "function" && has(fn), "Only function tools are supported");
        const auto* st = fld(*fn, "strict");
        auto sc = read_schema(fld(*fn, "parameters"), has(st) && st->boolean().value_or(false));
        req(opts.tools.emplace(schema_name(fld(*fn, "name")), std::move(sc)).second,
            "Duplicate tool name");
    }
}
void read_chat_tools(ChatOutputOptions& opts, const Val* tools) {
    if (!has(tools) || tools->is_null())
        return;
    req(has(tools->array()), "Expected an array of function tools");
    read_chat_tools(opts, *tools->array());
}
class ChatToolFrame {
  public:
    explicit ChatToolFrame(const ChatOutputOptions& o) : fs_{ToolFrame(&o)} {
    }
    Sz scan(Sv in, bool final, bool trunc = false) {
        using enum Act;
        for (;;) {
            auto& f = fs_.back();
            const auto [act, pos] = f.scan(in);
            if (act == kNested) {
                fs_.emplace_back(nullptr, pos);
            } else if (act == kWait) {
                if (!final)
                    return 0;
                if (trunc)
                    return done_ = fs_[0].complete_trunc(in), drop_ = !done_, in.size();
                for (auto& p : fs_)
                    rec_.splice(rec_.end(), p.prov);
                return in.size();
            } else if (fs_.size() == 1) {
                if (done_ = act == kClose; act == kAbandon)
                    rec_.splice(rec_.end(), f.prov);
                return pos;
            } else {
                auto& par = fs_[fs_.size() - 2];
                if (act == kClose && f.syn_ok)
                    par.prov.emplace_back(f.start, pos);
                else if (act == kAbandon)
                    par.prov.splice(par.prov.end(), f.prov);
                par.pos = pos, par.st = St::kVal, fs_.pop_back();
            }
        }
    }
    bool emit(Sv in, const ChatOutputOptions& o, Sz& calls, const ChatOutputSink& sink) const {
        const auto txt = [&](Sv r) {
            return r.empty() || sink({ChatOutputKind::content, r, 0, {}});
        };
        if (const auto nm = done_ ? fs_[0].name() : Sv{}; !nm.empty())
            return sink({ChatOutputKind::tool_call, fs_[0].args, calls++, nm});
        if (drop_)
            return true;
        Sz em = 0;
        for (const auto [s, e] : rec_) {
            if (!o.accepts_tool_calls(calls))
                break;
            if (!txt(in.substr(em, s - em)))
                return false;
            const auto raw = in.substr(s, e - s);
            ChatToolFrame ch(o);
            ch.scan(raw, false);
            const auto cn = ch.done_ ? ch.fs_[0].name() : Sv{};
            if (!(cn.empty() ? txt(raw)
                             : sink({ChatOutputKind::tool_call, ch.fs_[0].args, calls++, cn})))
                return false;
            em = e;
        }
        return txt(in.substr(em));
    }

  private:
    std::vector<ToolFrame> fs_;
    std::list<Span> rec_;
    bool done_ = false, drop_ = false;
};
ChatOutputParser::ChatOutputParser(const ChatOutputOptions& o) : options_(o) {
    if (o.separate_reasoning)
        phase_ = o.prompt_has_open_think ? Phase::reasoning : Phase::opening;
}
ChatOutputParser::~ChatOutputParser() = default;
Sz ChatOutputParser::calls() const {
    return calls_;
}
bool ChatOutputParser::emit_text(Sv text, const ChatOutputSink& sink) {
    if (text.empty())
        return true;
    if (phase_ == Phase::reasoning && !options_.stream_reasoning)
        return reasoning_ += text, true;
    const auto k = phase_ == Phase::reasoning ? ChatOutputKind::reasoning : ChatOutputKind::content;
    return sink({k, text, 0, {}});
}
bool ChatOutputParser::flush_reasoning(const ChatOutputSink& sink) {
    const bool ok = reasoning_.empty() || sink({ChatOutputKind::reasoning, reasoning_, 0, {}});
    return reasoning_.clear(), ok;
}
ChatOutputParser::Progress ChatOutputParser::drain_tag(Sv& in, bool final, bool trunc,
                                                       const ChatOutputSink& sink) {
    const bool reas = phase_ == Phase::reasoning;
    const bool tls = options_.accepts_tool_calls(calls_);
    if (const bool cl = reas && in.starts_with(kTC); cl || (tls && in.starts_with(tool_open))) {
        if (!flush_reasoning(sink))
            return Progress::cancel;
        if (phase_ = Phase::content; cl)
            in.remove_prefix(kTC.size());
        else
            tool_ = std::make_unique<ChatToolFrame>(options_);
    } else if (!final && ((reas && kTC.starts_with(in)) || (tls && tool_open.starts_with(in)))) {
        return Progress::wait;
    } else if (trunc && tls && tool_open.starts_with(in)) {
        in = {};
    } else {
        const auto nx = in.find('<', 1);
        if (!emit_text(in.substr(0, nx), sink))
            return Progress::cancel;
        in.remove_prefix(std::min(nx, in.size()));
    }
    return Progress::advance;
}
bool ChatOutputParser::drain(bool final, const ChatOutputSink& sink) {
    Sv in(pending_);
    if (phase_ == Phase::opening) {
        if (in.starts_with(kTO))
            in.remove_prefix(kTO.size()), phase_ = Phase::reasoning;
        else if (!final && kTO.starts_with(in))
            return true;
        else
            phase_ = Phase::content;
    }
    while (!in.empty()) {
        const bool trunc = final && truncated_ && options_.complete_truncated_calls;
        if (tool_) {
            const auto len = tool_->scan(in, final, trunc);
            if (len == 0)
                break;
            if (!tool_->emit(in.substr(0, len), options_, calls_, sink))
                return false;
            tool_.reset(), in.remove_prefix(len);
            continue;
        }
        const auto sp = in.find('<');
        if (!emit_text(in.substr(0, sp), sink))
            return false;
        if (in.remove_prefix(std::min(sp, in.size())); in.empty())
            break;
        const auto p = drain_tag(in, final, trunc, sink);
        if (p == Progress::cancel)
            return false;
        if (p == Progress::wait)
            break;
    }
    return pending_.erase(0, pending_.size() - in.size()), !final || flush_reasoning(sink);
}
bool ChatOutputParser::push(Sv text, const ChatOutputSink& sink) {
    return options_.enabled() ? (pending_.append(text), drain(false, sink)) : emit_text(text, sink);
}
bool ChatOutputParser::finish(ChatEnd end, const ChatOutputSink& sink) {
    if (end == ChatEnd::cancel)
        return pending_.clear(), reasoning_.clear(), tool_.reset(), true;
    return truncated_ = end == ChatEnd::length, drain(true, sink);
}
std::optional<SeparatedReasoning> separate_qwen_reasoning(QwenReasoningInput input) {
    auto [text, name] = input;
    constexpr auto ps = arr(qwen_reasoning_parser, "qwen3-thinking"sv, "dots"sv, "interns1"sv,
                            "minimax"sv, "nanbeige"sv);
    const auto* it = std::ranges::find_if(ps, [&](Sv n) { return equals_folded(name, n); });
    if (it == ps.end())
        return std::nullopt;
    if (*it != "qwen3-thinking" && *it != "minimax" && text.find(kTO) == Sv::npos)
        return SeparatedReasoning{{}, Str(text)};
    while (text.starts_with(kTO))
        text.remove_prefix(kTO.size());
    const auto tool = text.find(tool_open);
    if (const auto cl = text.substr(0, tool).find(kTC); cl != Sv::npos)
        return SeparatedReasoning{Str(text.substr(0, cl)), Str(text.substr(cl + kTC.size()))};
    return SeparatedReasoning(Str(text.substr(0, tool)),
                              tool == Sv::npos ? Str{} : Str(text.substr(tool)));
}
}
