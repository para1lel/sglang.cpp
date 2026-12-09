#include "sglang/tokenizer_codec/constraint.h"

#include "sglang/json.h"
#include "sglang/tokenizer_codec/json_schema_pattern.h"
#include "sglang/tokenizer_codec/regex.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstring>
#include <limits>
#include <map>
#include <ranges>
#include <set>
#include <stdexcept>
#include <tuple>
#include <variant>

namespace sglang::tokenizer_codec {
namespace {
template <class T> using Vec = std::vector<T>;
using Ptr = std::shared_ptr<const TokenConstraint>;
using Val = json::Value;
using Ord = json::OrderedObject;
using Sv = std::string_view;
using Str = std::string;
using Sz = std::size_t;
using U8 = unsigned char;
using RSt = regex::State;
using SSet = std::bitset<regex::max_tool_dfa_states>;
using Inv = std::invalid_argument;
using Piece = std::pair<TokenId, Sv>;
using Trig = std::pair<Sv, int>;
constexpr int kInf = std::numeric_limits<int>::max();
constexpr int kDead = regex::dead_state;
constexpr Sz kMaxC = constraint_max_candidates;
constexpr std::int64_t kMaxI = 999999999999999999;
constexpr Sv kZ = "000000000000000000";
constexpr Sv kN = "999999999999999999";
constexpr Sv kInt = R"(-?(?:0|[1-9][0-9]{0,17}))";
constexpr Sv kNum = R"(-?(?:0|[1-9][0-9]{0,17})(?:\.[0-9]{1,12})?)";
constexpr Sv kStr = R"json("(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u(?:[0-9a-ce-fA-CE-F])json"
                    R"json([0-9a-fA-F]{3}|[dD][0-7][0-9a-fA-F]{2}|[dD][89a-bA-B])json"
                    R"json([0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2})))*")json";
constexpr auto* kGE = "Expected ebnf with one root rule and nonempty double-quoted string "
                      "alternatives";
constexpr json::ParseOptions kPythonJson{
    .ordered = true,
    .last_key_wins = true,
    .wide_integers = true,
    .float_range = json::FloatRange::allow_underflow_and_overflow,
};
constexpr auto arr = [](auto... xs) { return std::array{xs...}; };
constexpr auto i32 = [](auto x) { return static_cast<int>(x); };
constexpr auto u8 = [](char c) { return static_cast<U8>(c); };
constexpr auto sz = [](auto x) { return static_cast<Sz>(x); };
constexpr auto has = [](auto p) { return p != nullptr; };
constexpr auto jget = [](const Ord& o, Sv k) { return json::get(o, k); };
constexpr auto req = [](bool ok, const char* m) {
    if (!ok)
        throw Inv(m);
};
constexpr auto sreq = [](bool ok, Sv d) {
    if (!ok)
        throw Inv("Invalid JSON Schema: " + Str(d));
};
constexpr auto cat = [](Str& o, Sv in) {
    sreq(in.size() <= 8192 - o.size(), "expanded pattern exceeds 8192 bytes"), o += in;
};
Vec<Str> choices(Sv t) {
    const auto ws = [&] { t.remove_prefix(std::min(t.find_first_not_of(" \t\r\n"), t.size())); };
    const auto eat = [&](Sv p) {
        return ws(), t.starts_with(p) ? (t.remove_prefix(p.size()), true) : false;
    };
    const auto lit = [&] {
        ws(), req(!t.empty() && t[0] == '"', kGE);
        for (Sz e = 1; e < t.size(); ++e)
            if (t[e] == '\\') {
                ++e;
            } else if (t[e] == '"') {
                try {
                    const auto p = json::parse(t.substr(0, e + 1));
                    if (t.remove_prefix(e + 1); p.string().has_value())
                        return Str(*p.string());
                } catch (const json::ParseError&) {
                    throw Inv(kGE);
                }
                break;
            }
        throw Inv(kGE);
    };
    req(t.size() <= 16384 && eat("root") && eat("::="), kGE);
    Vec<Str> vs;
    for (Sz tot = 0;;) {
        auto v = lit();
        req(valid_utf8(v), "ebnf literals must contain valid UTF-8");
        req(!v.empty() && v.size() <= 256 && (tot += v.size()) <= 2048 && vs.size() < 32,
            "ebnf accepts up to 32 nonempty literals, 256 bytes each and 2048 bytes total");
        if (vs.push_back(std::move(v)); !eat("|"))
            break;
    }
    return ws(), req(t.empty(), kGE), vs;
}
int plain_states(Vec<RSt>& sts, std::span<const Trig> trigs) {
    const auto sfx = [](Sv p, Sv m) {
        return p.size() + 1 >= m.size() &&
               p.substr(p.size() + 1 - m.size()) == m.substr(0, m.size() - 1);
    };
    const int s0 = i32(sts.size());
    Vec<Sv> ps(1);
    for (const auto& [mk, _] : trigs)
        for (Sz n = 1; n < mk.size(); ++n)
            if (const auto p = mk.substr(0, n); !std::ranges::contains(ps, p))
                ps.push_back(p);
    for (const auto pfx : ps) {
        auto& st = sts.emplace_back(RSt{{}, true});
        st.next.fill(s0);
        for (Sz i = 1; i < ps.size(); ++i)
            if (auto& d = st.next[u8(ps[i].back())];
                ps[i].size() > ps[d - s0].size() && sfx(pfx, ps[i]))
                d = s0 + i32(i);
        for (const auto& [mk, dst] : trigs | std::views::reverse)
            if (sfx(pfx, mk))
                st.next[u8(mk.back())] = dst;
    }
    return s0;
}
std::pair<Vec<int>, int> tok_tgts(const Vec<RSt>& sts, const RSt& st,
                                  const std::array<Vec<Piece>, 256>& pcs, TokenId voc) {
    Vec<int> tgts(voc, kDead);
    Vec<int> cnts(sts.size(), 0);
    for (Sz b = 0; b < 256; ++b)
        if (const int nx = st.next[b]; nx != kDead)
            for (const auto& [tok, tail] : pcs[b]) {
                int s = nx;
                for (const char c : tail)
                    if (s = sts[s].next[u8(c)]; s == kDead)
                        break;
                if (tgts[tok] = s; s != kDead)
                    ++cnts[s];
            }
    const auto m = std::ranges::max_element(cnts);
    return {std::move(tgts), *m > i32(kMaxC) ? i32(m - cnts.begin()) : kDead};
}
}
Str regex_literal(Sv value) {
    Str p;
    for (const char c : value)
        p += Sv(R"(\.^$|?*+()[]{})").find(c) != Sv::npos ? Str{'\\', c} : Str(1, c);
    return p;
}
namespace {
constexpr auto jlit = [](Sv v) {
    Str j;
    return json::append_quoted(j, v, true), regex_literal(j);
};
constexpr auto flds = [](const Val& v) -> const Ord& {
    return sreq(has(v.ordered_object()), "expected an ordered schema object"), *v.ordered_object();
};
std::pair<Sv, Str> enum_sc(const Val& c, bool xml) {
    constexpr auto dm = arr(Sv{"</parameter>"}, Sv{"<parameter="}, Sv{"</function>"},
                            Sv{"</tool_call>"}, Sv{"<function="});
    if (const auto s = c.string(); s.has_value()) {
        sreq(s->size() <= 128, "enum strings must contain at most 128 UTF-8 bytes");
        sreq(!xml || (s->find_first_of("\r\n") == Sv::npos &&
                      std::ranges::none_of(dm, [&](Sv m) { return s->find(m) != Sv::npos; })),
             "XML string enum contains a structural delimiter or newline");
        return {"string", xml ? regex_literal(*s) : jlit(*s)};
    }
    if (const auto n = c.signed_integer(); n.has_value())
        return {"integer", std::to_string(*n)};
    if (const auto u = c.unsigned_integer(); u.has_value())
        return {"integer", std::to_string(*u)};
    if (const auto b = c.boolean(); b.has_value())
        return {"boolean", *b ? "true" : "false"};
    return c.is_null() ? std::pair<Sv, Str>{"null", "null"} : std::pair<Sv, Str>{"", ""};
}
Str enum_pat(const Val& v, Sv tp, bool xml) {
    const auto* cs = v.array();
    sreq(has(cs) && !cs->empty() && cs->size() <= 16, "enum must have 1 to 16 scalar choices");
    std::set<Str> seen;
    Str p = "(?:";
    for (const auto& c : *cs) {
        const auto [a, e] = enum_sc(c, xml);
        sreq(!a.empty() && (tp.empty() || tp == a || (tp == "number" && a == "integer")),
             "enum supports strings, integral numbers, booleans, and null of the given type");
        sreq(seen.insert(e).second, "enum has duplicate choices");
        cat(p, seen.size() > 1 ? "|" : ""), cat(p, e);
    }
    return cat(p, ")"), p;
}
void check_kw(const Ord& obj, Sv tp, bool xml = false) {
    std::set<Sv> seen;
    for (const auto& [k, v] : obj)
        if (sreq(seen.insert(k).second, "duplicate keyword"); k == "title" || k == "description")
            sreq(v.string().has_value() && v.string()->size() <= 256,
                 "title and description must be strings of at most 256 UTF-8 bytes");
        else if (k != "type" && k != "enum")
            sreq((xml && tp == "integer" && (k == "minimum" || k == "maximum")) ||
                     (tp == "object" &&
                      (k == "properties" || k == "required" || k == "additionalProperties")) ||
                     (tp == "array" && (k == "items" || k == "minItems" || k == "maxItems")),
                 "unsupported keyword " + k.substr(0, 64));
}
constexpr auto alts = [](const Vec<Str>& vs) {
    Str p = "(?:";
    Sv sep;
    for (const auto& v : vs)
        cat(p, sep), cat(p, v), sep = "|";
    return cat(p, ")"), p;
};
constexpr auto digs = [](std::pair<char, char> r, Sz t = 0) {
    const Str p = r.first == r.second ? Str(1, r.first) : Str("[") + r.first + '-' + r.second + ']';
    return t != 0 ? p + "[0-9]{" + std::to_string(t) + '}' : p;
};
Str dec_range(Sv first, Sv last) {
    std::array<std::tuple<Sv, Sv, int>, kZ.size()> stk{{{first, last, 0}}};
    Str p;
    for (Sz d = 1; d != 0;)
        if (auto& [a, b, st] = stk[d - 1]; st == 0) {
            const auto w = sz(std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin());
            p += a.substr(0, w), a.remove_prefix(w), b.remove_prefix(w);
            if (a.empty())
                --d;
            else if (a.find_first_not_of('0') == Sv::npos && b.find_first_not_of('9') == Sv::npos)
                p += "[0-9]{" + std::to_string(a.size()) + '}', --d;
            else if (a.size() == 1)
                p += digs({a[0], b[0]}), --d;
            else
                p += "(?:", p += a[0], st = 1,
                                       stk[d++] = {a.substr(1), kN.substr(1, a.size() - 1), 0};
        } else if (st == 1) {
            const auto t = b.size() - 1;
            if (a[0] + 1 < b[0])
                p += '|' + digs({static_cast<char>(a[0] + 1), static_cast<char>(b[0] - 1)}, t);
            p += '|', p += b[0], st = 2, stk[d++] = {kZ.substr(0, t), b.substr(1), 0};
        } else {
            p += ')', --d;
        }
    return p;
}
Str bounded_int(const Ord& s) {
    const auto ur = [](std::uint64_t a, std::uint64_t b) {
        auto lo = std::to_string(a);
        const auto hi = std::to_string(b);
        Vec<Str> cs;
        for (auto n = lo.size(); n < hi.size(); ++n)
            cs.push_back(dec_range(lo, Str(n, '9'))), lo = '1' + Str(n, '0');
        return cs.push_back(dec_range(lo, hi)), alts(cs);
    };
    const auto bnd = [&](Sv k, std::int64_t fb) {
        const auto* v = jget(s, k);
        if (!has(v))
            return fb;
        auto n = v->signed_integer();
        if (const auto u = v->unsigned_integer();
            !n.has_value() && u.has_value() && *u <= static_cast<std::uint64_t>(kMaxI))
            n = static_cast<std::int64_t>(*u);
        if (!n.has_value() || *n < -kMaxI || *n > kMaxI)
            throw Inv("Invalid JSON Schema: XML integer bounds must be signed integers of at most "
                      "18 digits");
        return *n;
    };
    const auto lo = bnd("minimum", -kMaxI);
    const auto hi = bnd("maximum", kMaxI);
    sreq(lo <= hi, "minimum exceeds maximum");
    if (hi < 0)
        return '-' + ur(-hi, -lo);
    return lo >= 0 ? ur(lo, hi) : alts({'-' + ur(1, -lo), ur(0, hi)});
}
struct ObjFrame {
    bool xml;
    std::set<Sv> reqs, seen;
    Vec<std::pair<Str, bool>> ms;
    const Ord* props = nullptr;
    Str pend;
    ObjFrame(const Ord& s, bool is_xml) : xml(is_xml) {
        if (const auto* ap = jget(s, "additionalProperties"); has(ap))
            sreq(ap->boolean() == false, xml ? "tool parameters must be a closed ordered object"
                                             : "additionalProperties must be false");
        if (const auto* r = jget(s, "required"); has(r)) {
            const auto* a = r->array();
            sreq(has(a) && a->size() <= 8, "required needs an array of up to eight names");
            for (const auto& e : *a)
                sreq(e.string().has_value() && reqs.insert(*e.string()).second,
                     "required names must be unique strings");
        }
        if (const auto* pr = jget(s, "properties"); has(pr))
            props = &flds(*pr),
            sreq(props->size() <= 8, "an object supports at most eight properties");
    }
    const Val* next() {
        if (!has(props) || ms.size() == props->size())
            return nullptr;
        const auto& [nm, val] = (*props)[ms.size()];
        sreq(nm.size() <= 64 && (!xml || (!nm.empty() && nm.find_first_of("<>\r\n") == Sv::npos)) &&
                 seen.insert(nm).second,
             xml ? "XML parameter names must be unique valid labels of up to 64 bytes"
                 : "property names must be unique and at most 64 UTF-8 bytes");
        return pend = xml ? regex_literal("<parameter=" + nm + ">\n") : jlit(nm) + ':', &val;
    }
    static void add_opt(Str& p, Sv pat, int cm) {
        cat(p, cm == 1 ? "(?:," : "(?:"), cat(p, pat), cat(p, cm == 2 ? ",)?" : ")?");
    }
    Str finish() const {
        sreq(reqs.empty(), "required contains a name outside properties");
        Str p = xml ? "" : R"(\{)";
        const int c1 = xml ? 0 : 1;
        if (std::ranges::none_of(ms, [](const auto& m) { return m.second; })) {
            cat(p, xml ? "(?:\n" : "(?:");
            for (auto it = ms.begin(); it != ms.end(); ++it) {
                cat(p, "|"), cat(p, it->first);
                for (auto nx = std::next(it); nx != ms.end(); ++nx)
                    add_opt(p, nx->first, c1);
            }
            cat(p, ")");
        } else {
            int oc = xml ? 0 : 2;
            Sv sep;
            for (const auto& [pat, rq] : ms)
                if (rq)
                    cat(p, sep), cat(p, pat), sep = xml ? "" : ",", oc = c1;
                else
                    add_opt(p, pat, oc);
        }
        return cat(p, xml ? "" : R"(\})"), p;
    }
};
struct Compiler {
    using Arr = std::tuple<const Val*, int, int>;
    using Frame = std::variant<Str, ObjFrame, Arr>;
    int nodes = 0;
    Frame start(const Val& v, Sz depth, bool xml = false) {
        const auto icnt = [](const Ord& s, Sv k, int fb) {
            const auto* x = jget(s, k);
            if (!has(x))
                return fb;
            const auto c = x->unsigned_integer();
            if (!c.has_value() || *c > 8)
                throw Inv("Invalid JSON Schema: array item bounds must be integers from 0 to 8");
            return i32(*c);
        };
        sreq(depth <= 5 && ++nodes <= 64, "schema exceeds five nested levels or 64 nodes");
        const auto& s = flds(v);
        Sv tp;
        if (const auto* f = jget(s, "type"); has(f)) {
            if (!f->string().has_value() || f->string()->empty())
                throw Inv("Invalid JSON Schema: type must be a string");
            tp = *f->string();
        }
        check_kw(s, tp, xml);
        const bool bnd = xml && (has(jget(s, "minimum")) || has(jget(s, "maximum")));
        if (const auto* cs = jget(s, "enum"); has(cs))
            return sreq(!bnd, "integer enums and bounds cannot be combined"),
                   enum_pat(*cs, tp, xml);
        if (bnd)
            return bounded_int(s);
        if (tp == "object")
            return ObjFrame(s, false);
        if (tp == "array") {
            const auto* it = jget(s, "items");
            sreq(has(it), "arrays require one items schema");
            const int lo = icnt(s, "minItems", 0);
            const int hi = icnt(s, "maxItems", std::max(4, lo));
            return sreq(lo <= hi, "minItems exceeds maxItems"), Arr{it, lo, hi};
        }
        if (tp == "string")
            return Str(xml ? xml_string_pattern : kStr);
        for (const auto& [k, pat] :
             arr(std::pair<Sv, Sv>{"boolean", "(?:true|false)"}, std::pair<Sv, Sv>{"null", "null"},
                 std::pair<Sv, Sv>{"integer", kInt}, std::pair<Sv, Sv>{"number", kNum}))
            if (tp == k)
                return Str(pat);
        throw Inv("Invalid JSON Schema: expected a supported type or a finite scalar enum");
    }
    static Str arr_pat(const Str& r, int lo, int hi) {
        if (hi == 0)
            return R"(\[\])";
        Str a = lo == 0 ? R"(\[(?:)" : R"(\[)";
        cat(a, r);
        if (hi > 1)
            cat(a, "(?:,"), cat(a, r),
                cat(a, "){" + std::to_string(std::max(0, lo - 1)) + ',' + std::to_string(hi - 1) +
                           '}');
        return cat(a, lo == 0 ? R"()?\])" : R"(\])"), a;
    }
    Str run(Frame root) {
        Vec<Frame> st;
        for (st.push_back(std::move(root));;) {
            auto& f = st.back();
            if (auto* p = std::get_if<Str>(&f); has(p)) {
                auto r = std::move(*p);
                if (st.pop_back(); st.empty())
                    return r;
                if (auto* o = std::get_if<ObjFrame>(&st.back()); has(o)) {
                    cat(o->pend, r), cat(o->pend, o->xml ? "\n</parameter>\n" : ""),
                        o->ms.emplace_back(std::move(o->pend),
                                           o->reqs.erase((*o->props)[o->ms.size()].first) != 0);
                } else {
                    const auto [_, lo, hi] = std::get<Arr>(st.back());
                    st.back() = arr_pat(r, lo, hi);
                }
            } else if (auto* o = std::get_if<ObjFrame>(&f); has(o)) {
                if (const auto* v = o->next(); has(v))
                    st.push_back(start(*v, st.size() + 1, o->xml));
                else
                    f = o->finish();
            } else {
                st.push_back(start(*std::get<0>(std::get<Arr>(f)), st.size() + 1));
            }
        }
    }
};
Vec<int> min_dists(const Vec<RSt>& sts, const Vec<SSet>& prev) {
    const int n = i32(sts.size());
    Vec<int> min(sts.size(), kInf);
    Vec<int> q;
    for (int s = 0; s < n; ++s)
        if (sts[s].accepting)
            min[s] = 0, q.push_back(s);
    for (Sz i = 0; i < q.size(); ++i)
        for (int s = 0; s < n; ++s)
            if (prev[q[i]][s] && min[s] == kInf)
                min[s] = min[q[i]] + 1, q.push_back(s);
    return min;
}
}
TokenConstraint::TokenConstraint(const Tokenizer& tok)
    : nodes_(1), vocab_size_(tok.vocab_size()), eos_ids_(tok.eos_ids()) {
}
TokenConstraint::~TokenConstraint() = default;
int TokenConstraint::minimum_tokens() const {
    return is_triggered() && nodes_[0].minimum != kInf ? 0 : nodes_[0].minimum;
}
bool TokenConstraint::is_triggered() const {
    return kind_ == Kind::triggered;
}
bool TokenConstraint::uses_wide_mask() const {
    return uses_wide_mask_;
}
bool TokenConstraint::is_regex() const {
    return kind_ == Kind::regex;
}
const char* TokenConstraint::budget_error() const {
    if (kind_ == Kind::regex)
        return "max_tokens is too small to complete the regex";
    if (kind_ == Kind::json_schema)
        return "max_tokens is too small to complete the JSON Schema";
    if (kind_ == Kind::ebnf)
        return "max_tokens is too small to complete an ebnf choice";
    if (kind_ == Kind::triggered)
        return "max_tokens is too small to complete a tool call";
    throw std::logic_error("Unknown output constraint");
}
int TokenConstraint::target(const Node& nd, int tok) {
    const auto it =
        std::ranges::lower_bound(nd.edges, tok, {}, [](const auto& e) { return i32(e.token); });
    return it != nd.edges.end() && i32(it->token) == tok ? it->next : nd.fallback;
}
namespace {
void append_wide_mask(ConstraintMaskOutput& out, TokenId vocab_size, bool force_mask) {
    if (!force_mask && out.ids.size() <= kMaxC)
        return;
    out.mask.assign((vocab_size + 31) / 32, 0);
    for (const int id : out.ids)
        out.mask[static_cast<unsigned>(id) / 32] |= std::uint32_t{1}
                                                    << (static_cast<unsigned>(id) % 32);
}
}
ConstraintMaskOutput TokenConstraint::candidates(ConstraintMaskQuery query) const {
    if (query.state < 0 || static_cast<Sz>(query.state) >= nodes_.size())
        throw Inv("Invalid output constraint state");
    ConstraintMaskOutput out;
    const auto& nd = nodes_[query.state];
    const int lim = is_triggered() ? kInf : query.remaining;
    const auto ok = [&](int nx) { return nx >= 0 && nodes_[nx].minimum < lim; };
    if (nd.fallback < 0) {
        for (const auto& e : nd.edges)
            if (ok(e.next))
                out.ids.push_back(i32(e.token));
    } else {
        auto it = nd.edges.begin();
        for (int t = 0; t < i32(vocab_size_); ++t) {
            const int nx =
                (it != nd.edges.end() && i32(it->token) == t) ? (it++)->next : nd.fallback;
            if (ok(nx))
                out.ids.push_back(t);
        }
    }
    if (nd.accepting) {
        out.allow_eos = true;
        for (const auto id : eos_ids_)
            out.ids.insert(std::ranges::lower_bound(out.ids, i32(id)), i32(id));
    }
    append_wide_mask(out, vocab_size_, query.force_mask);
    return out;
}
ConstraintAdvanceOutput TokenConstraint::advance(ConstraintStep step) const {
    if (step.state < 0 || static_cast<Sz>(step.state) >= nodes_.size())
        throw Inv("Invalid output constraint state");
    const auto& nd = nodes_[step.state];
    if (nd.accepting && std::ranges::contains(eos_ids_, static_cast<TokenId>(step.token)))
        return {step.state, true};
    const int dst = target(nd, step.token);
    if (dst < 0 || nodes_[dst].minimum > (is_triggered() ? kInf - 1 : step.remaining))
        throw std::logic_error("Selected token violates the output constraint");
    const auto& nx = nodes_[dst];
    const bool fin = !is_triggered() && nx.accepting &&
                     (step.remaining == 0 || (nx.edges.empty() && nx.fallback < 0));
    return {dst, fin};
}
void TokenConstraint::finalize_choice(Node& nd) {
    auto& es = nd.edges;
    std::ranges::sort(es, {}, &ConstraintEdge::token);
    es.erase(std::ranges::unique(es, {}, &ConstraintEdge::token).begin(), es.end());
    req(es.size() <= kMaxC - eos_ids_.size(), "ebnf has too many next-token choices");
    if (nd.accepting)
        nd.minimum = 0;
    else
        for (const auto& e : es)
            if (const auto nx = nodes_[e.next].minimum; nx != kInf)
                nd.minimum = std::min(nd.minimum, 1 + nx);
}
Ptr TokenConstraint::compile(const Tokenizer& tok, Sv ebnf) {
    const auto vals = choices(ebnf);
    const auto res = std::shared_ptr<TokenConstraint>(new TokenConstraint(tok));
    Vec<std::map<char, int>> trie(1);
    Vec<TokenId> toks;
    for (const auto& val : vals) {
        Vec<int> nds{0};
        for (const char b : val) {
            const auto [it, ins] = trie[nds.back()].try_emplace(b, i32(trie.size()));
            nds.push_back(it->second);
            if (ins)
                trie.emplace_back(), res->nodes_.emplace_back();
        }
        res->nodes_[nds.back()].accepting = true;
        for (Sz o = 0; o < val.size(); ++o)
            for (Sz l = 1; l <= val.size() - o; ++l) {
                toks.clear(), tok.matching_pieces(Sv(val).substr(o, l), toks);
                for (const TokenId t : toks)
                    res->nodes_[nds[o]].edges.push_back({t, nds[o + l]});
            }
    }
    for (auto& nd : res->nodes_ | std::views::reverse)
        res->finalize_choice(nd);
    return req(res->minimum_tokens() != kInf,
               "ebnf choices cannot be represented by the tokenizer"),
           res;
}
Ptr TokenConstraint::compile_regex(const Tokenizer& tok, Sv pat) {
    return compile_regular(tok, pat, Kind::regex);
}
Ptr TokenConstraint::compile_regular(const Tokenizer& tok, Sv pat, Kind k) {
    return compile_states(tok,
                          k == Kind::regex ? regex::determinize(regex::parse(pat))
                                           : regex::determinize_schema(regex::parse_generated(pat)),
                          k);
}
Ptr TokenConstraint::compile_triggered(const Tokenizer& tok, Sv cont, TriggeredConstraintMode mode,
                                       Sv trig, bool parallel, Sv prel) {
    req(!trig.empty() && trig.size() + prel.size() <= 64, "Invalid constraint trigger length");
    auto sts = regex::determinize_tool(regex::parse_tool_pattern(cont));
    const int nfr = i32(sts.size());
    const Trig nxt{trig, 0};
    const bool fol = mode != TriggeredConstraintMode::single && parallel;
    const int pln = fol || mode == TriggeredConstraintMode::optional
                        ? plain_states(sts, std::span{&nxt, 1})
                        : kDead;
    if (fol && pln != kDead)
        for (int i = 0; i < nfr; ++i)
            if (sts[i].accepting)
                sts[i].next = sts[pln].next;
    int frc = pln;
    if (mode != TriggeredConstraintMode::optional)
        for (frc = 0; const char b : trig | std::views::reverse) {
            auto& st = sts.emplace_back(RSt{{}, false});
            st.next.fill(kDead), st.next[u8(b)] = frc, frc = i32(sts.size()) - 1;
        }
    const std::array<Trig, 2> trs{nxt, {prel, frc}};
    const int ent = prel.empty() ? frc : plain_states(sts, trs);
    std::swap(sts[0], sts[ent]);
    for (auto& st : sts)
        for (auto& nx : st.next)
            if (nx == 0)
                nx = ent;
            else if (nx == ent)
                nx = 0;
    return compile_states(tok, sts, Kind::triggered);
}
Ptr TokenConstraint::compile_qwen_tools(const Tokenizer& tok, Sv spec_json) {
    const auto parsed = json::parse(spec_json, kPythonJson);
    const auto* obj = parsed.ordered_object();
    req(has(obj), "Expected a Qwen tool constraint spec object");
    const auto* tools_v = jget(*obj, "tools");
    const auto* tools = has(tools_v) ? tools_v->array() : nullptr;
    const auto* mode_v = jget(*obj, "mode");
    const auto* par_v = jget(*obj, "parallel");
    const auto* open_v = jget(*obj, "open_think");
    req(has(tools) && !tools->empty() && has(mode_v) && has(par_v) && has(open_v),
        "Invalid Qwen tool constraint specification");
    const auto mode_u = mode_v->unsigned_integer();
    const auto par = par_v->boolean();
    const auto open_think = open_v->boolean();
    if (!mode_u.has_value() || *mode_u > 2 || !par.has_value() || !open_think.has_value())
        throw Inv("Invalid Qwen tool constraint specification");
    Str pat = "(?:";
    for (Sz i = 0; i < tools->size(); ++i) {
        const auto* to = (*tools)[i].ordered_object();
        const auto* fn_v = has(to) ? jget(*to, "function") : nullptr;
        const auto* fn = has(fn_v) ? fn_v->ordered_object() : nullptr;
        const auto* nm_v = has(fn) ? jget(*fn, "name") : nullptr;
        const auto nm = has(nm_v) ? nm_v->string() : std::optional<Sv>{};
        if (!nm.has_value())
            throw Inv("Expected unique function tools with valid names");
        const auto* st = jget(*fn, "strict");
        pat += (i != 0 ? "|" : "") + regex_literal("\n<function=" + Str(*nm) + ">\n");
        try {
            pat += has(st) && st->boolean().value_or(false)
                       ? xml_parameters_pattern(jget(*fn, "parameters"))
                       : "(?:\n|(?:<parameter=[^<>\\x00-\\x1f]+>\n" + Str(xml_string_pattern) +
                             "\n</parameter>\n)+)";
        } catch (const Inv& e) {
            throw Inv("Strict tool " + Str(*nm) + ": " + e.what());
        }
        pat += regex_literal("</function>\n</tool_call>");
    }
    pat += ')';
    return compile_triggered(tok, pat, static_cast<TriggeredConstraintMode>(*mode_u), "<tool_call>",
                             *par, *open_think ? Sv{"</think>"} : Sv{});
}
void TokenConstraint::prune_regex_node(Sz idx, const Vec<int>& min) {
    auto& nd = nodes_[idx];
    nd.minimum = min[idx];
    const auto live = [&](int nx) { return nx != kDead && min[nx] != kInf; };
    if (!live(nd.fallback))
        nd.fallback = kDead,
        std::erase_if(nd.edges, [&](const ConstraintEdge& e) { return !live(e.next); });
    else
        for (auto& e : nd.edges)
            e.next = live(e.next) ? e.next : kDead;
    const Sz acc = nd.accepting ? eos_ids_.size() : 0;
    uses_wide_mask_ |= (nd.fallback != kDead ? vocab_size_ : nd.edges.size() + acc) > kMaxC;
}
Ptr TokenConstraint::compile_states(const Tokenizer& tok, const Vec<RSt>& sts, Kind k) {
    const bool tr = k == Kind::triggered;
    req(sts.size() <= sz(tr ? regex::max_tool_dfa_states : regex::max_dfa_states),
        "Output constraint exceeds the DFA state limit");
    std::array<Vec<Piece>, 256> pcs;
    for (TokenId t = 0; t < tok.vocab_size(); ++t)
        if (const auto b = tok.piece(t, true); !b.empty())
            pcs[u8(b[0])].emplace_back(t, b.substr(1));
    const auto res = std::shared_ptr<TokenConstraint>(new TokenConstraint(tok));
    res->kind_ = k, res->nodes_.resize(sts.size());
    Vec<SSet> prev(sts.size());
    SSet vis;
    vis.set(0);
    Vec<int> q{0};
    Sz ec = 0;
    const auto reach = [&](int s, int nx) {
        if (prev[nx].set(s); !vis[nx])
            vis.set(nx), q.push_back(nx);
    };
    for (Sz qi = 0; qi < q.size();) {
        const int s = q[qi++];
        auto& nd = res->nodes_[s];
        const auto [tgts, fb] = tok_tgts(sts, sts[s], pcs, res->vocab_size_);
        nd.accepting = sts[s].accepting, nd.fallback = fb;
        for (TokenId t = 0; t < res->vocab_size_; ++t)
            if (const int nx = tgts[t]; nx != fb) {
                req(++ec <= (Sz{4} * 1024 * 1024) * (tr ? 2 : 1),
                    "Output constraint exceeds the token-transition limit");
                nd.edges.push_back({t, nx});
                if (nx != kDead)
                    reach(s, nx);
            }
        if (fb != kDead)
            reach(s, fb);
    }
    const auto min = min_dists(sts, prev);
    for (Sz i = 0; i < sts.size(); ++i)
        res->prune_regex_node(i, min);
    return req(res->minimum_tokens() != kInf, "regex cannot be represented by the tokenizer"), res;
}
Str xml_parameters_pattern(const Val* schema) {
    if (!has(schema) || schema->is_null())
        return "\n";
    const auto& s = flds(*schema);
    check_kw(s, "object");
    const auto* t = jget(s, "type");
    sreq((!has(t) || t->string() == "object") && !has(jget(s, "enum")),
         "tool parameters must be a closed ordered object");
    return Compiler{}.run(ObjFrame(s, true));
}
Ptr TokenConstraint::compile_json_schema(const Tokenizer& tok, const Val& s) {
    Compiler c;
    try {
        return compile_regular(tok, c.run(c.start(s, 1)), Kind::json_schema);
    } catch (const Inv& e) {
        throw Inv("JSON Schema automaton: " + Str(e.what()));
    }
}
}
