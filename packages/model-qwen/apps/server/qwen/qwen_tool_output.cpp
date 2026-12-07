#include "sglang/model_qwen/detail/plugin/qwen_parser.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"
#include "sglang/model_qwen/detail/plugin/tool_literal.h"
#include "sglang/model_qwen/detail/plugin/tool_union.h"
#include "sglang/model_qwen/detail/server/qwen/qwen_tool_syntax.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <locale>
#include <map>
#include <ranges>
#include <span>
#include <sstream>
#include <tuple>

namespace sglang::model_qwen {
namespace {
using namespace std::string_view_literals;
using namespace qwen_tool_syntax;
using Inv = std::invalid_argument;
using Obj = json::OrderedObject;
using Str = std::string;
using Sv = std::string_view;
using Sz = std::size_t;
using Val = json::Value;
using OptSv = std::optional<Sv>;
enum class Match : int { kNo, kYes, kUnk };
enum class Group : int { kAll, kAny, kOne };
enum class Conv : int { kStr, kBool, kInt, kNum, kStruct, kUnion };
constexpr Sv kWs = " \t\r\n", kPyWs = " \t\r\n\f\v";
constexpr auto arr = [](auto... xs) { return std::array{xs...}; };
constexpr auto dig = [](char c) { return c >= '0' && c <= '9'; };
constexpr auto has = [](const auto* p) { return p != nullptr; };
constexpr auto fld = [](const auto& v, Sv k) { return get_ordered(v, k); };
constexpr auto jget = [](const Obj& o, Sv k) { return json::get(o, k); };
constexpr auto sz = [](auto x) { return static_cast<Sz>(x); };
constexpr auto u8 = [](auto x) { return static_cast<unsigned char>(x); };
constexpr auto req = [](bool ok, const char* m) {
    if (!ok)
        throw Inv(m);
};
constexpr auto comb = [](Match a, Match b) {
    if (a == Match::kNo || b == Match::kNo)
        return Match::kNo;
    return a == Match::kYes && b == Match::kYes ? Match::kYes : Match::kUnk;
};
constexpr auto ok_dialect = [](const Obj& o) {
    const auto* d = jget(o, "$schema");
    return !has(d) || d->string() == "https://json-schema.org/draft/2020-12/schema" ||
           d->string() == "https://json-schema.org/draft/2020-12/schema#";
};
constexpr auto fixed_int = [](double d) -> Str {
    std::array<char, 320> b{};
    return {b.data(),
            std::to_chars(b.data(), b.data() + b.size(), d + 0.0, std::chars_format::fixed, 0).ptr};
};
struct Literal {
    explicit Literal(Sv s) : t(s) {
    }
    Sv t;
    std::array<std::tuple<Sz, char, bool, bool>, 32> cols{};
    Sz dep = 0;
    Str out;
    bool take(char c) {
        return !t.empty() && t[0] == c ? (t.remove_prefix(1), true) : false;
    }
    void ws() {
        t.remove_prefix(std::min(t.find_first_not_of(" \t\r\n\f"), t.size()));
    }
    bool hex_esc(Str& d, unsigned n) {
        if (t.size() < n)
            return false;
        const auto s = t.substr(0, n);
        std::uint32_t sc = 0;
        const auto p = std::from_chars(s.begin(), s.end(), sc, 16);
        if (p.ec != std::errc{} || p.ptr != s.end() || sc > 0x10ffff ||
            (sc >= 0xd800 && sc <= 0xdfff))
            return false;
        return t.remove_prefix(n), append_utf8(d, sc), true;
    }
    bool esc(Str& d) {
        if (t.empty())
            return false;
        const char c = t[0];
        t.remove_prefix(1);
        if (const auto i = Sv("\\'\"abfnrtv").find(c); i != Sv::npos)
            return d += Sv("\\'\"\a\b\f\n\r\t\v")[i], true;
        if (c == 'x' || c == 'u' || c == 'U')
            return hex_esc(d, c == 'x' ? 2U : 4U << static_cast<unsigned>(c == 'U'));
        if (c == '\r' || c == '\n')
            return c == '\r' ? take('\n') : false, true;
        if (c == 'N' || c == '\0')
            return false;
        if (c >= '0' && c <= '7') {
            char32_t sc = u8(c - '0');
            for (unsigned k = 1; k < 3 && !t.empty() && t[0] >= '0' && t[0] <= '7'; ++k)
                sc = (sc * 8U) + u8(t[0] - '0'), t.remove_prefix(1);
            return append_utf8(d, sc), true;
        }
        return d += '\\', d += c, true;
    }
    bool str() {
        if (t.empty() || (t[0] != '\'' && t[0] != '"'))
            return false;
        const char q = t[0];
        t.remove_prefix(1);
        for (Str d; !t.empty();) {
            const char c = t[0];
            t.remove_prefix(1);
            if (c == q)
                return json::append_quoted(out, d, true), true;
            if (c == '\\' ? !esc(d) : (c == '\n' || c == '\r' || c == '\0'))
                return false;
            if (c != '\\')
                d += c;
        }
        return false;
    }
    bool num() {
        const auto digs = [&](Str& d) {
            while (!t.empty() && dig(t[0]))
                d += t[0], t.remove_prefix(1 + sz(t.size() > 2 && t[1] == '_' && dig(t[2])));
        };
        const bool neg = take('-');
        if (neg || take('+'))
            ws();
        Str w;
        Str f;
        digs(w);
        const bool pt = take('.');
        if (pt)
            digs(f);
        if (w.empty() && f.empty())
            return false;
        const bool ex = take('e') || take('E');
        const auto i = w.find_first_not_of('0');
        if (!pt && !ex && i != Str::npos && i != 0)
            return false;
        out += neg ? "-" : "", out += i == Str::npos ? "0" : Sv(w).substr(i);
        if (pt)
            out += '.', out += f.empty() ? "0" : f;
        if (!ex)
            return true;
        out += !take('+') && take('-') ? "e-" : "e";
        const auto st = out.size();
        return digs(out), st != out.size();
    }
    bool value() {
        ws();
        const char c = t.empty() ? '\0' : t[0];
        if (const auto i = Sv("{[(").find(c); i != Sv::npos) {
            if (dep == cols.size())
                return false;
            const char cl = Sv("}])")[i];
            return t.remove_prefix(1), cols[dep++] = {out.size(), cl, false, false},
                                       out += cl == '}' ? '{' : '[', true;
        }
        if (c == '\'' || c == '"')
            return str();
        constexpr auto kw = arr(std::pair{"True"sv, "true"sv}, std::pair{"False"sv, "false"sv},
                                std::pair{"None"sv, "null"sv});
        for (const auto& [s, r] : kw)
            if (t.starts_with(s))
                return t.remove_prefix(s.size()), out += r, true;
        return num();
    }
    bool step_col() {
        auto& [st, cl, after, sep] = cols[dep - 1];
        if (ws(); take(cl)) {
            if (cl == ')' && after && !sep)
                out.erase(st, 1);
            else
                out += cl == '}' ? '}' : ']';
            return --dep, true;
        }
        if (after)
            return after = false, sep = true, take(',');
        out += sep ? "," : "";
        if (cl == '}' && (!str() || (ws(), !take(':'))))
            return false;
        return out += cl == '}' ? ":" : "", after = true, value();
    }
    std::optional<Val> parse() {
        for (bool ok = value();; ok = step_col())
            if (!ok || dep == 0) {
                if (ws(); !ok || !t.empty())
                    return std::nullopt;
                break;
            }
        try {
            return json::parse(out, json::ordered_last_key_wins);
        } catch (const json::ParseError&) {
            return std::nullopt;
        }
    }
};
Str int_spell(const Val& v) {
    if (const auto i = v.signed_integer(); i.has_value())
        return std::to_string(*i);
    if (const auto u = v.unsigned_integer(); u.has_value())
        return std::to_string(*u);
    if (const auto* w = v.wide_integer(); has(w))
        return w->digits;
    const auto d = v.number();
    return d.has_value() && std::isfinite(*d) && std::trunc(*d) == *d ? fixed_int(*d) : Str{};
}
Match val_eq(const Val& v, const Val& e) {
    using enum Match;
    if (const bool obj = has(e.ordered_object()); obj || has(e.array()))
        return (obj && has(v.ordered_object())) || (!obj && has(v.array())) ? kUnk : kNo;
    bool eq = false;
    if (e.is_null())
        eq = v.is_null();
    else if (e.string().has_value())
        eq = v.string() == e.string();
    else if (e.boolean().has_value())
        eq = v.boolean() == e.boolean();
    else if (const auto is = int_spell(e); !is.empty())
        eq = int_spell(v) == is;
    else
        eq = !has(v.wide_integer()) && v.number() == e.number();
    return eq ? kYes : kNo;
}
Match type_one(const Val& v, Sv t) {
    using enum Match;
    constexpr auto ns =
        arr("object"sv, "array"sv, "string"sv, "boolean"sv, "null"sv, "number"sv, "integer"sv);
    const auto* const it = std::ranges::find(ns, t);
    if (it == ns.end())
        return kUnk;
    const auto d = v.number();
    const bool wi = has(v.wide_integer());
    const auto ok = arr(has(v.ordered_object()), has(v.array()), v.string().has_value(),
                        v.boolean().has_value(), v.is_null(), wi || d.has_value(),
                        wi || (d.has_value() && std::trunc(*d) == *d));
    return ok[sz(it - ns.begin())] ? kYes : kNo;
}
constexpr auto any_match = [](const json::Array& arr, auto fn) -> Match {
    bool unk = false;
    for (const auto& e : arr)
        if (const auto r = fn(e); r == Match::kYes)
            return Match::kYes;
        else
            unk |= r == Match::kUnk;
    return unk ? Match::kUnk : Match::kNo;
};
constexpr auto unesc_ptr = [](Sv tok, Str& k) {
    for (Sz i = 0; i < tok.size(); ++i)
        if (tok[i] != '~')
            k += tok[i];
        else if (i + 1 == tok.size() || (tok[i + 1] != '0' && tok[i + 1] != '1'))
            return false;
        else
            k += tok[++i] == '0' ? '~' : '/';
    return true;
};
constexpr auto min_items = [](const json::Array* it, const Val& rule) {
    if (!has(it))
        return Match::kYes;
    const auto m = rule.number();
    if (!m.has_value() || *m < 0 || std::trunc(*m) != *m)
        return Match::kUnk;
    return static_cast<double>(it->size()) >= *m ? Match::kYes : Match::kNo;
};
struct UnionMatch {
    using enum Match;
    using enum Group;
    using Node = std::pair<const Val*, const Val*>;
    struct Ch {
        std::span<const Val> arr;
        std::span<const Obj::value_type> obj;
        const Obj* props = nullptr;
        const Val* rep = nullptr;
        Group grp = kAll;
        Match res = kYes;
        unsigned hits = 0;
        bool unk = false, active = false;
        void acc(Match r) {
            if (grp == kAll)
                res = comb(res, r);
            else
                hits += static_cast<unsigned>(r == kYes), unk |= r == kUnk;
        }
        Match fin() const {
            if (grp == kAll)
                return res;
            if (grp == kAny && hits != 0)
                return kYes;
            if (hits > 1 || (!unk && hits == 0))
                return kNo;
            return unk ? kUnk : kYes;
        }
    };
    struct Frame {
        const Val* val = nullptr;
        const Obj* enc = nullptr;
        Sz ki = 0;
        Match res = kUnk;
        Ch ch{};
    };
    const Val* root = nullptr;
    unsigned rem = 16'384;
    bool budget(Sz n) {
        if (n > rem)
            return rem = 0, false;
        return rem -= static_cast<unsigned>(n), true;
    }
    const Val* resolve(const Val& rule) {
        const auto u = rule.string();
        if (!u.has_value() || !budget(u->size()) || u->find('%') != Sv::npos ||
            (*u != "#" && !u->starts_with("#/")))
            return nullptr;
        const auto* cur = root;
        for (auto p = u->substr(1); !p.empty();) {
            p.remove_prefix(1);
            const auto sep = p.find('/');
            const auto* o = cur->ordered_object();
            Str k;
            if (!has(o) || !budget(1 + o->size()) || (cur != root && has(jget(*o, "$id"))) ||
                !unesc_ptr(p.substr(0, sep), k))
                return nullptr;
            if (cur = jget(*o, k); !has(cur) || sep == Sv::npos)
                return cur;
            p.remove_prefix(sep);
        }
        return cur;
    }
    Frame start(Node n) {
        Frame f{n.first};
        if (!budget(1))
            return f;
        if (const auto b = n.second->boolean(); b.has_value())
            return f.res = *b ? kYes : kNo, f;
        const auto* o = n.second->ordered_object();
        if (!has(o) || !budget(o->size()) || !ok_dialect(*o) ||
            (n.second != root && has(jget(*o, "$id"))))
            return f;
        const auto* ty = jget(*o, "type");
        if (has(ty) && has(ty->array()) && !budget(ty->array()->size()))
            return f;
        if (!has(ty))
            f.res = kYes;
        else if (const auto s = ty->string(); s.has_value())
            f.res = type_one(*n.first, *s);
        else if (const auto* a = ty->array(); has(a))
            f.res = any_match(*a, [&](const Val& e) {
                const auto es = e.string();
                return es.has_value() ? type_one(*n.first, *es) : kUnk;
            });
        return f.enc = o, f;
    }
    std::optional<Node> next_ch(Frame& f) {
        auto& g = f.ch;
        if (g.res == kNo || g.hits > 1 || (g.grp == kAny && g.hits != 0))
            return g.arr = {}, g.obj = {}, std::nullopt;
        if (!g.arr.empty()) {
            const auto* e = g.arr.data();
            return g.arr = g.arr.subspan(1), has(g.rep) ? Node{e, g.rep} : Node{f.val, e};
        }
        while (!g.obj.empty()) {
            const auto& [k, e] = g.obj[0];
            g.obj = g.obj.subspan(1);
            if (!budget(1 + (has(g.props) ? g.props->size() : 0)))
                return g.res = kUnk, g.obj = {}, std::nullopt;
            const auto* r = has(g.props) ? jget(*g.props, k) : nullptr;
            if (has(g.rep) ? !has(r) : has(r))
                return Node{&e, has(g.rep) ? g.rep : r};
        }
        return std::nullopt;
    }
    Match req_kw(const Obj& o, const Val& rule) {
        const auto* ns = rule.array();
        if (!has(ns))
            return kUnk;
        for (const auto& e : *ns)
            if (const auto s = e.string(); !budget(1 + o.size()) || !s.has_value())
                return kUnk;
            else if (!has(jget(o, *s)))
                return kNo;
        return kYes;
    }
    void obj_kw(Frame& f, Sv k, const Val& rule) {
        const auto* o = f.val->ordered_object();
        if (!has(o))
            return;
        auto& g = f.ch;
        if (k == "required")
            g.res = req_kw(*o, rule);
        else if (k == "properties")
            g.props = rule.ordered_object(), has(g.props) ? void(g.obj = *o) : void(g.res = kUnk);
        else if (has(jget(*f.enc, "patternProperties")))
            g.res = kUnk;
        else if (const auto* p = jget(*f.enc, "properties"); true)
            g.props = has(p) ? p->ordered_object() : nullptr, g.obj = *o, g.rep = &rule;
    }
    void list_kw(Frame& f, Sv k, const Val& rule) {
        auto& g = f.ch;
        if (k == "items") {
            if (has(jget(*f.enc, "prefixItems")))
                g.res = kUnk;
            else if (const auto* it = f.val->array(); has(it))
                g.arr = *it, g.rep = &rule;
            return;
        }
        const auto* es = rule.array();
        if (!has(es))
            g.res = kUnk;
        else if (k == "enum")
            g.res =
                any_match(*es, [&](const Val& e) { return budget(1) ? val_eq(*f.val, e) : kUnk; });
        else
            g.arr = *es, g.grp = k == "oneOf" ? kOne : kAll,
            k == "anyOf" ? void(g.grp = kAny) : void();
    }
    std::optional<Node> kw(Frame& f) {
        const auto& [k, rule] = (*f.enc)[f.ki++];
        auto& g = f.ch;
        g = Ch(), g.active = true;
        if (k == "$ref") {
            if (const auto* t = resolve(rule); has(t))
                return Node{f.val, t};
            return g.res = kUnk, std::nullopt;
        }
        constexpr auto ann =
            arr("$schema"sv, "$id"sv, "$defs"sv, "$anchor"sv, "$comment"sv, "title"sv,
                "description"sv, "default"sv, "examples"sv, "deprecated"sv, "readOnly"sv,
                "writeOnly"sv, "discriminator"sv, "format"sv);
        if (k == "minItems")
            g.res = min_items(f.val->array(), rule);
        else if (k == "const")
            g.res = val_eq(*f.val, rule);
        else if (k == "properties" || k == "required" || k == "additionalProperties")
            obj_kw(f, k, rule);
        else if (k == "items" || k == "enum" || k == "allOf" || k == "anyOf" || k == "oneOf")
            list_kw(f, k, rule);
        else if (k != "type" && !std::ranges::contains(ann, k))
            g.res = kUnk;
        return std::nullopt;
    }
    Match run(Node node) {
        std::array<Frame, 32> stk{start(node)};
        for (Sz d = 0;;) {
            auto& f = stk[d];
            if (f.res == kNo || !has(f.enc) || (!f.ch.active && f.ki == f.enc->size())) {
                if (d == 0)
                    return f.res;
                stk[--d].ch.acc(f.res);
                continue;
            }
            if (const auto ch = f.ch.active ? next_ch(f) : kw(f); ch.has_value()) {
                if (d + 1 == stk.size())
                    f.ch.acc(kUnk);
                else
                    stk[++d] = start(*ch);
            } else if (f.ch.active && f.ch.arr.empty() && f.ch.obj.empty()) {
                f.res = comb(f.res, f.ch.fin()), f.ch.active = false;
            }
        }
    }
};
struct Param {
    const Val *schema, *root;
    std::optional<Conv> conv;
};
using Props = std::map<Sv, Param, std::less<>>;
using ToolSchemas = std::map<Sv, Props, std::less<>>;
void collect_props(Props& dst, const Val& root) {
    const auto add = [&](const Obj& ps) {
        for (const auto& [n, s] : ps)
            dst.try_emplace(n, Param{&s, &root, std::nullopt});
    };
    for (std::vector<const Val*> q{&root}; !q.empty();) {
        const auto& s = *q.back();
        q.pop_back();
        if (const auto* p = fld(s, "properties"); has(p) && has(p->ordered_object())) {
            add(*p->ordered_object());
            continue;
        }
        for (const auto* k : {"allOf", "oneOf", "anyOf"})
            if (const auto* b = fld(s, k); has(b) && has(b->array()))
                for (const auto& it : *b->array() | std::views::reverse)
                    q.push_back(&it);
    }
    if (dst.empty() && !has(fld(root, "properties")))
        add(*root.ordered_object());
}
ToolSchemas read_tools(const json::Array& tools) {
    const auto opt_s = [](const Val& v, Sv k) {
        if (const auto* e = fld(v, k); has(e) && !e->is_null() && !e->string().has_value())
            throw Inv(Str(k) + ": Input should be a valid string");
    };
    ToolSchemas sc;
    for (const auto& tool : tools) {
        const auto* fn = fld(tool, "function");
        const auto* tp = fld(tool, "type");
        req(has(fn) && has(fn->ordered_object()),
            "tools.function: Input should be a valid dictionary");
        req(!has(tp) || tp->string().has_value(), "tools.type: Input should be a valid string");
        opt_s(*fn, "name"), opt_s(*fn, "description");
        const auto* ps = fld(*fn, "parameters");
        req(!has(ps) || ps->is_null() || has(ps->ordered_object()),
            "tools.function.parameters: Expected a dictionary");
        const auto* nm = fld(*fn, "name");
        if (const auto txt = has(nm) ? nm->string() : OptSv{};
            txt.has_value() && (!has(tp) || tp->string() == "function"))
            if (auto [it, ins] = sc.try_emplace(*txt); ins && has(ps) && has(ps->ordered_object()))
                collect_props(it->second, *ps);
    }
    return sc;
}
constexpr auto val_type = [](const Val& v) {
    const auto m = arr(v.is_null(), v.boolean().has_value(), v.string().has_value(),
                       v.signed_integer().has_value() || v.unsigned_integer().has_value() ||
                           has(v.wide_integer()),
                       v.number().has_value(), has(v.array()));
    constexpr auto ns =
        arr("null"sv, "boolean"sv, "string"sv, "integer"sv, "number"sv, "array"sv, "object"sv);
    return ns[sz(std::ranges::find(m, true) - m.begin())];
};
struct Infer {
    explicit Infer(const Val* s = nullptr) : sc(s) {
    }
    const Val* sc = nullptr;
    std::span<const Val> ms;
    Sv first, nn;
    int st = 0;
    bool has_null = false, has_str = false, multi = false;
};
constexpr auto is_falsy = [](const Val& v) {
    return v.is_null() || v.boolean() == false || v.string() == "" || v.number() == 0 ||
           (has(v.array()) && v.array()->empty()) ||
           (has(v.ordered_object()) && v.ordered_object()->empty());
};
OptSv infer_tail(Infer& f) {
    if (const auto* e = fld(*f.sc, "enum"); has(e) && has(e->array())) {
        const auto& a = *e->array();
        return !a.empty() && std::ranges::all_of(
                                 a, [&](const Val& v) { return val_type(v) == val_type(a[0]); })
                   ? val_type(a[0])
                   : "string"sv;
    }
    if (const auto* a = fld(*f.sc, "allOf"); has(a) && has(a->array())) {
        if (a->array()->empty())
            return "string";
        return f.st = 3, f.ms = *a->array(), std::nullopt;
    }
    if (has(fld(*f.sc, "properties")))
        return "object";
    return has(fld(*f.sc, "items")) ? Sv{"array"} : Sv{};
}
OptSv infer_type(const Val& sc) {
    const auto* t = fld(sc, "type");
    if (!has(t) || t->string().has_value())
        return has(t) ? t->string() : std::nullopt;
    const auto* a = t->array();
    if (!has(a) || a->empty())
        return std::nullopt;
    const auto it = std::ranges::find_if(*a, [](const Val& m) { return m.string() != "null"; });
    return it == a->end() ? "string"sv : it->string().value_or("string");
}
OptSv infer_union(Infer& f, Sv ch) {
    if (!ch.empty()) {
        f.first = f.first.empty() ? ch : f.first;
        if (ch == "null")
            f.has_null = true;
        else
            f.multi |= !f.nn.empty() && f.nn != ch, f.nn = ch, f.has_str |= ch == "string";
    }
    if (!f.ms.empty())
        return std::nullopt;
    if (f.has_null && !f.multi && !f.nn.empty())
        return f.nn;
    if (f.has_str || !f.first.empty())
        return f.has_str ? "string"sv : f.first;
    return f.st = 2, infer_tail(f);
}
OptSv infer_step(Infer& f, Sv ch) {
    if (f.st == 0) {
        if (const auto t = infer_type(*f.sc); t.has_value())
            return t;
        const auto* b = fld(*f.sc, "anyOf");
        if (b = !has(b) || is_falsy(*b) ? fld(*f.sc, "oneOf") : b;
            has(b) && has(b->array()) && !b->array()->empty())
            return f.st = 1, f.ms = *b->array(), std::nullopt;
        f.st = 2;
    }
    if (f.st == 1)
        return infer_union(f, ch);
    if (f.st == 2)
        return infer_tail(f);
    if (!ch.empty() && ch != "string")
        return ch;
    return f.ms.empty() ? OptSv{"string"} : std::nullopt;
}
Conv conv_for(const Val& schema) {
    using enum Conv;
    Infer f(&schema);
    std::vector<Infer> stk;
    Sv tp;
    for (;;)
        if (const auto r = infer_step(f, tp); r.has_value()) {
            if (tp = *r; stk.empty())
                break;
            f = stk.back(), stk.pop_back();
        } else {
            const auto* ch = f.ms.data();
            f.ms = f.ms.subspan(1), stk.push_back(f), f = Infer(ch);
        }
    Str t(trim(tp, kPyWs));
    for (auto& c : t)
        c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
    const auto eq = [&](auto... xs) { return ((t == xs) || ...); };
    const auto pre = [&](auto... xs) { return (t.starts_with(xs) || ...); };
    if (eq("boolean", "bool", "binary"))
        return kBool;
    if (pre("int", "uint", "long", "short", "unsigned"))
        return kInt;
    if (pre("num", "float"))
        return kNum;
    if (eq("object", "array", "arr") || pre("dict", "list"))
        return kStruct;
    return eq("string", "str", "text", "varchar", "char", "enum") &&
                   (has(fld(schema, "anyOf")) || has(fld(schema, "oneOf")))
               ? kUnion
               : kStr;
}
bool append_num(Str& out, Sv text) {
    double n = 0;
    if (const auto st = parse_float(text, n); st == std::errc::result_out_of_range) {
        std::istringstream ss{Str(text)};
        ss.imbue(std::locale::classic());
        if (!(ss >> n))
            n = std::copysign(std::numeric_limits<double>::infinity(), n);
    } else if (st != std::errc{}) {
        return false;
    }
    if (std::isnan(n) && text.find('(') != Sv::npos)
        return false;
    if (std::isfinite(n) && std::trunc(n) == n && text.find_first_of(".eE") == Sv::npos)
        return out += fixed_int(n), true;
    return append_float(out, n), true;
}
bool append_struct(Str& out, Sv raw, const Param* u) {
    if (has(u))
        if (const auto s = raw.find_first_not_of(kWs);
            s == Sv::npos || (raw[s] != '{' && raw[s] != '['))
            return false;
    try {
        const auto v = json::parse(raw, json::ordered_last_key_wins);
        if (has(u) && !matches_tool_union({.value = &v, .schema = u->schema, .root = u->root}))
            return false;
        return append_json(out, v), true;
    } catch (const json::ParseError&) {
        if (!has(u))
            if (const auto v = parse_tool_literal(raw); v.has_value())
                return append_json(out, *v), true;
        return false;
    }
}
Sv strip_underscores(Sv tr, Str& norm) {
    if (tr.find('_') == Sv::npos)
        return tr;
    for (Sz i = 0; i < tr.size(); ++i)
        if (tr[i] != '_')
            norm += tr[i];
        else if (i == 0 || i + 1 == tr.size() || !dig(tr[i - 1]) || !dig(tr[i + 1]))
            return norm.clear(), Sv{};
    return norm;
}
void append_param(Str& out, Sv raw, Param* p) {
    using enum Conv;
    if (equals_folded(raw, "null")) {
        out += "null";
        return;
    }
    if (has(p) && !p->conv.has_value())
        p->conv = conv_for(*p->schema);
    const auto c = has(p) ? p->conv.value_or(kStr) : kStr;
    if (c == kBool) {
        out += equals_folded(raw, "true") ? "true" : "false";
    } else if (c == kInt || c == kNum) {
        Str norm;
        const auto t = strip_underscores(trim(raw, kPyWs), norm);
        if (!(c == kInt ? append_integer(out, t, 4300) : append_num(out, t)))
            json::append_quoted(out, raw, true);
    } else if ((c != kStruct && c != kUnion) ||
               !append_struct(out, raw, c == kUnion ? p : nullptr)) {
        json::append_quoted(out, raw, true);
    }
}
Sz next_param_end(Sv text) {
    auto e = text.find('<');
    while (e != Sv::npos && !text.substr(e).starts_with(parameter_close) &&
           !text.substr(e).starts_with(parameter_open))
        e = text.find('<', e + 1);
    return e;
}
Str format_params(Sv text, Props* props) {
    std::vector<std::pair<Sv, Sv>> ps;
    std::map<Sv, Sz, std::less<>> pos;
    for (Sz s = 0; (s = text.find(parameter_open)) != Sv::npos;) {
        text.remove_prefix(s + parameter_open.size());
        const auto e = next_param_end(text);
        const bool cl = e != Sv::npos && text.substr(e).starts_with(parameter_close);
        if (e == Sv::npos && !text.empty() && text.back() == '\n')
            text.remove_suffix(1);
        const auto body = text.substr(0, e);
        if (const auto sep = body.find('>'); sep != Sv::npos) {
            const auto n = body.substr(0, sep);
            const auto v = trim_line_feeds(body.substr(sep + 1));
            if (const auto [it, ins] = pos.try_emplace(n, ps.size()); ins)
                ps.emplace_back(n, v);
            else
                ps[it->second].second = v;
        }
        if (e == Sv::npos)
            break;
        text.remove_prefix(e + (cl ? parameter_close.size() : 0));
    }
    Str out = "{";
    for (const auto& [n, v] : ps) {
        out += out.size() != 1 ? ", " : "", json::append_quoted(out, n, true), out += ": ";
        const auto it = has(props) ? props->find(n) : Props::iterator{};
        append_param(out, v, has(props) && it != props->end() ? &it->second : nullptr);
    }
    return out + '}';
}
bool emit_calls(const ChatOutputSink& sink, Sz& idx, Sv text, ToolSchemas& sc) {
    for (Sz s = 0; (s = text.find(function_open)) != Sv::npos;) {
        text.remove_prefix(s + function_open.size());
        const auto e = text.find(function_close);
        const auto body = text.substr(0, e);
        if (const auto sep = body.find('>'); sep != Sv::npos) {
            const auto n = body.substr(0, sep);
            const auto it = sc.find(n);
            const auto p =
                format_params(body.substr(sep + 1), it == sc.end() ? nullptr : &it->second);
            if (!sink({ChatOutputKind::tool_call, p, idx++, n}))
                return false;
        }
        if (e == Sv::npos)
            return true;
        text.remove_prefix(e + function_close.size());
    }
    return true;
}
}
std::optional<Val> parse_tool_literal(Sv text) {
    return Literal(text).parse();
}
bool matches_tool_union(ToolUnionInput in) {
    const auto* o = in.root->ordered_object();
    return has(o) && ok_dialect(*o) &&
           UnionMatch{in.root}.run({in.value, in.schema}) == Match::kYes;
}
std::optional<bool> parse_qwen_tool_calls(Sv text, const json::Array* tools, Sv parser,
                                          const ChatOutputSink& sink) {
    auto sc = has(tools) ? read_tools(*tools) : ToolSchemas{};
    if (parser != qwen_tool_call_parser && parser != "step3p5" && parser != "nanbeige")
        return std::nullopt;
    const auto first = has(tools) && !tools->empty() ? text.find(tool_open) : Sv::npos;
    if (!sink({ChatOutputKind::content, text.substr(0, first), 0, {}}))
        return false;
    if (first == Sv::npos)
        return true;
    auto rem = text.substr(first);
    bool closed = false;
    Sz idx = 0;
    for (Sz s = 0; (s = rem.find(tool_open)) != Sv::npos;) {
        rem.remove_prefix(s + tool_open.size());
        const auto e = rem.find(tool_close);
        if (e == Sv::npos)
            break;
        if (closed = true; !emit_calls(sink, idx, rem.substr(0, e), sc))
            return false;
        rem.remove_prefix(e + tool_close.size());
    }
    return closed || emit_calls(sink, idx, text, sc);
}
}
