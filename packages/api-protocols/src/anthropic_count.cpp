#include "sglang/server/anthropic_count.h"
#include "sglang/server/json_options.h"
#include "sglang/server/model_client.h"
#include "sglang/server/tokenization_validation.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
namespace sglang::server {
namespace {
using namespace std::string_view_literals;
using Sv = std::string_view;
using Str = std::string;
using Sz = std::size_t;
using Val = json::Value;
using Obj = json::OrderedObject;
using Arr = json::Array;
using Inv = std::invalid_argument;
template <class T> using Opt = std::optional<T>;
using json::get;
constexpr auto kNo = std::nullopt;
constexpr auto kBad = "Unsupported content block type";
[[noreturn]] void inv(Sv f, Sv m) {
    request_validation::invalid(f, m);
    std::unreachable();
}
constexpr auto has_w = [](Sv w, Sv s) {
    return !s.empty() && !s.contains(' ') && (" " + Str(w) + " ").contains(" " + Str(s) + " ");
};
constexpr auto need = [](bool ok, Sv m, Sv f) {
    if (!ok)
        inv(f, m);
};
constexpr auto fchk = [](bool ok, Sv f, const char* m) {
    if (!ok)
        throw Inv(Str(f) + " " + m);
};
constexpr auto add_s = [](Str& o, Sv sep, Sv s) { o += (o.empty() ? "" : Str(sep)) + Str(s); };
constexpr auto trim_ws = [](Sv s) -> Sv {
    const auto p = s.find_first_not_of(" \t\r\n\f\v");
    return p == Sv::npos ? Sv{} : s.substr(p, s.find_last_not_of(" \t\r\n\f\v") - p + 1);
};
constexpr auto to_lo = [](Sv s) {
    Str r(s);
    for (auto& c : r)
        c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
    return r;
};
template <class... A> void put(Obj& o, A&&... a) {
    const Val vs[] = {Val(std::forward<A>(a))...};
    for (Sz i = 0; i + 1 < sizeof...(A); i += 2)
        o.emplace_back(Str(vs[i].string().value_or("")), vs[i + 1]);
}
template <class... A> Obj mk(A&&... a) {
    Obj o;
    return put(o, std::forward<A>(a)...), o;
}
const Obj& rov(const Val* v, Sv f) {
    return v != nullptr && v->ordered_object() != nullptr
               ? *v->ordered_object()
               : (inv(f, "Input should be a valid dictionary"), *v->ordered_object());
}
const Arr& rav(const Val* v, Sv f) {
    return v != nullptr && v->array() != nullptr
               ? *v->array()
               : (inv(f, "Input should be a valid list"), *v->array());
}
Sv rsv(const Val* v, Sv f) {
    if (const auto s = v != nullptr ? v->string() : kNo)
        return *s;
    inv(f, "Input should be a valid string");
}
constexpr auto ro = [](const Obj& o, Sv k, Sv f = ""sv) -> const Obj& {
    return rov(get(o, k), f.empty() ? k : f);
};
constexpr auto ra = [](const Obj& o, Sv k, Sv f = ""sv) -> const Arr& {
    return rav(get(o, k), f.empty() ? k : f);
};
constexpr auto rs = [](const Obj& o, Sv k, Sv f = ""sv) -> Sv {
    return rsv(get(o, k), f.empty() ? k : f);
};
constexpr auto so = [](const Obj& o, Sv k) -> Sv {
    const auto* v = supplied(o, k);
    return v != nullptr ? v->string().value_or(""sv) : ""sv;
};
double ri(const Val* v, Sv f) {
    need(v != nullptr, "Field required", f);
    if (const auto u = v->unsigned_integer())
        return static_cast<double>(*u);
    if (const auto n = v->signed_integer())
        return static_cast<double>(*n);
    inv(f, "Input should be a valid integer");
}
bool ob(const Val* v, Sv f) {
    if (v == nullptr || v->is_null())
        return false;
    if (const auto b = v->boolean())
        return *b;
    inv(f, "Input should be a valid boolean");
}
constexpr auto eq = [](const Obj& o, Sv k, Sv e, Sv f) {
    need(rs(o, k, f) == e, "Input should be '" + Str(e) + "'", f);
};
void ostrs(const Obj& o, Sv ks) {
    for (Sz i = 0, j = 0; i < ks.size(); i = j == Sv::npos ? ks.size() : j + 1) {
        j = ks.find(' ', i);
        const auto k = ks.substr(i, j == Sv::npos ? Sv::npos : j - i);
        if (const auto* v = supplied(o, k))
            rsv(v, k);
    }
}
const Arr* osa(const Obj& o, Sv k) {
    const auto* v = supplied(o, k);
    if (v == nullptr)
        return nullptr;
    const auto& a = rav(v, k);
    for (const auto& x : a)
        rsv(&x, k);
    return &a;
}
bool cflag(const Obj& fs, Sv k) {
    const auto* v = get(fs, k);
    const auto f = v != nullptr ? chat_boolean(*v) : Opt<bool>(false);
    return fchk(f.has_value(), k, "must be a boolean"), f.value_or(false);
}
Str int_lbl(const Val& v, double n) {
    if (const auto* w = v.wide_integer())
        return w->digits;
    if (const auto i = v.signed_integer())
        return std::to_string(*i);
    if (const auto u = v.unsigned_integer())
        return std::to_string(*u);
    char b[384];
    return {b, std::to_chars(b, b + sizeof(b), n, std::chars_format::fixed, 0).ptr};
}
Opt<double> bint(const Obj& fs, Sv k, double lo, double hi, bool ab) {
    const auto* v = get(fs, k);
    if (v == nullptr || (v->is_null() && k != "n"))
        return kNo;
    const auto n = chat_number(*v);
    const bool ok = n && !std::isnan(*n) && std::trunc(*n) == *n && (ab || !v->boolean());
    return fchk(ok && *n >= lo && *n <= hi, k, "must be an integer in the supported range"), n;
}
void val_rf(const Obj& body) {
    const auto* f = supplied(body, "response_format");
    if (f == nullptr)
        return;
    const auto* fmt = f->ordered_object();
    const auto* ty = fmt != nullptr ? supplied(*fmt, "type") : nullptr;
    const auto k = ty != nullptr ? ty->string().value_or("") : Sv{};
    fchk(has_w("text json_object json_schema structural_tag", k), "response_format",
         "must specify a supported type");
    const auto* fs = supplied(*fmt, "json_schema");
    const auto* sc = fs != nullptr ? fs->ordered_object() : nullptr;
    fchk(fs == nullptr || sc != nullptr, "json_schema", "must be an object");
    bool has = false;
    if (sc != nullptr) {
        const auto okf = [&](Sv n, int kd) {
            const auto* x = supplied(*sc, n);
            if (x == nullptr)
                return kd != 0;
            if (kd <= 1)
                return x->string().has_value();
            return kd == 2 ? x->boolean().has_value() : x->ordered_object() != nullptr;
        };
        fchk(okf("name", 0) && okf("description", 1) && okf("strict", 2) && okf("schema", 3),
             "json_schema", "contains invalid fields"),
            has = supplied(*sc, "schema") != nullptr;
    } else if (const auto* lg = supplied(*fmt, "schema");
               lg != nullptr && lg->ordered_object() != nullptr) {
        has = !lg->ordered_object()->empty();
    }
    if (!has && k == "json_schema")
        throw Inv("schema_ is required for json_schema response format request.");
}
Sv schema_type(Sv type) {
    const auto lo = to_lo(trim_ws(type.substr(0, type.find('('))));
    if (lo.empty())
        return {};
    constexpr auto kEx =
        "null:null|string str text varchar char enum uuid date datetime time timestamp binary blob "
        "bytea bytes varbinary:string|boolean bool:boolean|integer bigint smallint tinyint:integer|"
        "number double decimal real numeric:number|array arr tuple set:array|object map:object"sv;
    for (Sz i = 0, e = 0; i < kEx.size(); i = e == Sv::npos ? kEx.size() : e + 1) {
        e = kEx.find('|', i);
        const auto row = kEx.substr(i, e == Sv::npos ? Sv::npos : e - i);
        if (const auto c = row.find(':'); has_w(row.substr(0, c), lo))
            return row.substr(c + 1);
    }
    constexpr auto kPr = "int:integer uint:integer long:integer short:integer unsigned:integer "
                         "num:number float:number list:array dict:object"sv;
    for (Sz i = 0, e = 0; i < kPr.size(); i = e == Sv::npos ? kPr.size() : e + 1) {
        e = kPr.find(' ', i);
        const auto row = kPr.substr(i, e == Sv::npos ? Sv::npos : e - i);
        const auto c = row.find(':');
        if (const auto p = row.substr(0, c);
            lo.starts_with(p) &&
            (lo.size() == p.size() || "0123456789[<( \t"sv.contains(lo[p.size()])))
            return row.substr(c + 1);
    }
    return {};
}
constexpr auto ntype = [](const Val& f) {
    const auto t = f.string() ? schema_type(*f.string()) : Sv{};
    return fchk(!t.empty(), "type", "must name a JSON Schema type"), Str(t);
};
void norm_key(Sv k, Val& x, bool map, std::vector<std::pair<Val*, bool>>& st) {
    if (map || has_w("anyOf oneOf allOf prefixItems items additionalProperties not if then else "
                     "contains propertyNames unevaluatedItems unevaluatedProperties",
                     k)) {
        st.emplace_back(&x, false);
        return;
    }
    if (k == "type") {
        if (const auto* a = x.array()) {
            Arr res;
            for (const auto& it : *a)
                if (const auto t = ntype(it);
                    std::ranges::none_of(res, [&](const auto& o) { return o.string() == t; }))
                    res.emplace_back(t);
            fchk(!res.empty(), "type", "must contain at least one JSON Schema type"),
                x = std::move(res);
        } else {
            x = ntype(x);
        }
        return;
    }
    if (has_w("properties patternProperties $defs definitions dependentSchemas", k)) {
        fchk(x.ordered_object() != nullptr, k, "must be a schema object"),
            st.emplace_back(&x, true);
        return;
    }
    const auto* ns = x.array();
    fchk(k != "required" ||
             (ns != nullptr &&
              std::ranges::all_of(*ns, [](const auto& y) { return y.string().has_value(); })),
         k, "must be an array of strings");
}
void add_sys(Str& sys, const Val& c, bool astr) {
    if (const auto s = c.string()) {
        if (!s->empty())
            add_s(sys, "\n\n", *s);
        return;
    }
    for (const auto& v : rav(&c, "system")) {
        const auto& b = rov(&v, "system");
        eq(b, "type", "text", "system.type");
        if (const auto t = rs(b, "text", "system.text"); !t.empty() || !astr)
            add_s(sys, "\n\n", t);
    }
}
Val collapse(Arr ps) {
    Str out;
    for (const auto& p : ps) {
        if (so(*p.ordered_object(), "type") != "text")
            return {std::move(ps)};
        out += so(*p.ordered_object(), "text");
    }
    return {std::move(out)};
}
Opt<Val> img_part(const Obj& b, bool gen, bool doc) {
    const auto& s = ro(b, "source");
    const auto k = rs(s, "type", "source.type");
    if (k == "base64") {
        const auto [mt, d] =
            std::pair{rs(s, "media_type", "source.media_type"), rs(s, "data", "source.data")};
        if (need(!doc || !gen, kBad, "document"); !doc)
            return need(has_w("image/jpeg image/png image/gif image/webp", mt),
                        "Unsupported image type", "source.media_type"),
                   Val(mk("type", "image_url", "image_url",
                          mk("url", "data:" + Str(mt) + ";base64," + Str(d))));
        return need(mt == "application/pdf" || mt == "text/plain", "Unsupported document type",
                    "source.media_type"),
               kNo;
    }
    if (k == "url")
        return rs(s, "url", "source.url"),
               need(!gen, "Remote URL sources are unsupported", "source.url"),
               doc ? kNo
                   : Opt<Val>(mk("type", "image_url", "image_url", mk("url", Str(so(s, "url")))));
    if (doc && k == "text")
        return rs(s, "data", "source.data"), need(!gen, kBad, "document"), kNo;
    if (doc && k == "content") {
        for (const auto& v : ra(s, "content", "source.content"))
            rov(&v, "source.content");
        return need(!gen, kBad, "document"), kNo;
    }
    if (k == "file")
        return rs(s, "file_id", "source.file_id"),
               need(!gen, "File sources are unsupported", "source.file_id"), kNo;
    inv("source.type", "Unsupported source type");
}
Str search_txt(const Obj& b) {
    Str out;
    ostrs(b, "title source");
    for (const auto k : {"title"sv, "source"sv})
        if (const auto s = so(b, k); !s.empty())
            add_s(out, "\n", s);
    for (const auto& v : ra(b, "content", "search_result.content")) {
        const auto& c = rov(&v, "search_result.content");
        eq(c, "type", "text", "search_result.content.type");
        if (const auto t = rs(c, "text", "search_result.content.text"); !t.empty())
            add_s(out, "\n", t);
    }
    return out;
}
struct TBuf {
    Arr *msgs, parts, calls;
    Str th;
    Sv role;
    bool rp, gen;
};
void apply_tr(const TBuf& tb, const Obj& b) {
    need(!tb.gen || tb.role == "user", "Tool results require a user turn", "tool_result");
    const auto id = rs(b, "tool_use_id");
    ob(get(b, "is_error"), "is_error");
    Str txt;
    if (const auto* c = supplied(b, "content")) {
        if (const auto s = c->string())
            txt = Str(*s);
        else
            for (const auto& v : rav(c, "tool_result.content")) {
                const auto& sb = rov(&v, "tool_result.content");
                if (const auto k = rs(sb, "type", "tool_result.content.type"); k == "text")
                    txt += rs(sb, "text");
                else if (k == "image" || k == "document")
                    need(!tb.gen, kBad, k), img_part(sb, tb.gen, k == "document");
                else if (k == "search_result")
                    txt += search_txt(sb);
                else if (k == "tool_reference")
                    ostrs(sb, "name tool_name id"), need(!tb.gen, kBad, k);
                else
                    inv("tool_result.content", kBad);
            }
    }
    tb.msgs->emplace_back(mk("role", "tool", "tool_call_id", Str(id), "content", std::move(txt)));
}
void apply_blk(TBuf& tb, const Obj& b) {
    if (const auto k = rs(b, "type", "messages.content.type"); k == "text") {
        tb.parts.emplace_back(mk("type", "text", "text", Str(rs(b, "text"))));
    } else if (k == "thinking") {
        const auto t = rs(b, "thinking");
        ostrs(b, "signature");
        if (tb.rp && !t.empty())
            add_s(tb.th, "\n", t);
    } else if (k == "redacted_thinking") {
        rs(b, "data");
    } else if (k == "image" || k == "document") {
        if (auto p = img_part(b, tb.gen, k == "document"))
            tb.parts.push_back(std::move(*p));
    } else if (k == "search_result") {
        if (auto s = search_txt(b); !s.empty())
            tb.parts.emplace_back(mk("type", "text", "text", std::move(s)));
    } else if (k == "tool_use") {
        need(!tb.gen || tb.role == "assistant", "Tool calls require an assistant turn", k);
        const auto* in = get(b, "input");
        if (in != nullptr)
            rov(in, "tool_use.input");
        tb.calls.emplace_back(mk("type", "function", "id", Str(rs(b, "id")), "function",
                                 mk("name", Str(rs(b, "name")), "arguments",
                                    in != nullptr ? chat_template_json(*in) : "{}")));
    } else if (k == "tool_result") {
        apply_tr(tb, b);
    } else if (k == "tool_reference") {
        ostrs(b, "name tool_name id"), need(!tb.gen, kBad, k);
    } else {
        inv("messages.content", kBad);
    }
}
void conv_turn(Arr& msgs, const Val& c, Sv role, bool rp, bool gen) {
    if (c.string()) {
        msgs.emplace_back(mk("role", Str(role), "content", c));
        return;
    }
    const auto& bs = rav(&c, "messages.content");
    TBuf tb(&msgs, Arr(), Arr(), Str(), role, rp, gen);
    for (const auto& v : bs)
        apply_blk(tb, rov(&v, "messages.content"));
    if (!tb.th.empty())
        tb.parts.insert(tb.parts.begin(),
                        mk("type", "text", "text", "<think>" + tb.th + "\n</think>"));
    if (role == "user") {
        need(!tb.parts.empty() || !bs.empty(), "Field required", "messages.user.content");
        if (!tb.parts.empty())
            msgs.emplace_back(mk("role", Str(role), "content", collapse(std::move(tb.parts))));
        return;
    }
    auto turn = mk("role", Str(role));
    if (!tb.parts.empty() || tb.calls.empty())
        turn.emplace_back("content", tb.parts.empty() ? Val("") : collapse(std::move(tb.parts)));
    if (!tb.calls.empty())
        turn.emplace_back("tool_calls", std::move(tb.calls));
    msgs.emplace_back(std::move(turn));
}
bool is_srv_tool(const Obj& t, Sv f) {
    const auto k = so(t, "type");
    for (const auto pfx : {"web_search_"sv, "computer_"sv, "bash_"sv, "text_editor_"sv}) {
        if (!k.starts_with(pfx))
            continue;
        const auto [fam, suf] = std::pair{pfx.substr(0, pfx.size() - 1), k.substr(pfx.size())};
        need(suf.size() == 8 &&
                 std::ranges::all_of(suf, [](unsigned char c) { return std::isdigit(c) != 0; }),
             "Expected a server tool type with an eight-digit version", "tools.type");
        const auto nm = fam == "text_editor" || get(t, "name") != nullptr
                            ? rs(t, "name", Str(f) + ".name")
                            : fam;
        need(fam == "text_editor"
                 ? nm == "str_replace_editor" || nm == "str_replace_based_edit_tool"
                 : nm == fam,
             "Invalid server tool name", "tools.name");
        if (fam == "computer") {
            for (const auto fk : {"display_width_px"sv, "display_height_px"sv, "display_number"sv})
                if (const auto* v = supplied(t, fk))
                    ri(v, fk);
        } else if (fam == "web_search") {
            if (const auto* v = supplied(t, "max_uses"))
                ri(v, "max_uses");
            osa(t, "allowed_domains"), osa(t, "blocked_domains");
        }
        return true;
    }
    return false;
}
std::vector<std::pair<Sv, Val>> parse_tools(const Obj& req, bool gen) {
    std::vector<std::pair<Sv, Val>> tools;
    const auto* list = supplied(req, "tools");
    if (list == nullptr)
        return tools;
    const auto& arr = rav(list, "tools");
    for (Sz i = 0; i < arr.size(); ++i) {
        const auto f = "tools." + std::to_string(i);
        const auto& t = rov(&arr[i], f);
        if (is_srv_tool(t, f)) {
            need(!gen, "Server tools are unsupported", "tools");
            continue;
        }
        const auto* def = get(t, "defer_loading");
        const auto [dfd, nm] =
            std::pair{ob(def, f + ".custom.defer_loading"), rs(t, "name", f + ".custom.name")};
        need(!nm.empty(), "Tool name is required", f + ".custom.name"), ostrs(t, "description");
        if (const auto* ty = supplied(t, "type"))
            need(ty->string() == "custom", "Input should be 'custom'", f + ".custom.type");
        auto sc = ro(t, "input_schema", f + ".custom.input_schema");
        if (get(sc, "type") == nullptr)
            sc.emplace_back("type", "object");
        auto fn = mk("name", Str(nm), "description", Str(so(t, "description")), "parameters",
                     std::move(sc), "strict", ob(get(t, "strict"), f + ".custom.strict"));
        if (def != nullptr)
            fn.emplace_back("defer_loading", dfd);
        auto conv = mk("type", "function", "function", std::move(fn));
        if (def != nullptr)
            conv.emplace_back("defer_loading", dfd);
        tools.emplace_back(nm, std::move(conv));
    }
    return tools;
}
ChatTools conv_tools(const Obj& req, bool gen) {
    auto tools = parse_tools(req, gen);
    ChatTools sel;
    auto [nm, k] = std::pair{Sv{}, "auto"sv};
    if (const auto* ch = supplied(req, "tool_choice")) {
        const auto& o = rov(ch, "tool_choice");
        k = rs(o, "type", "tool_choice.type"),
        need(has_w("auto none any tool", k), "Input should be 'auto', 'any', 'tool' or 'none'",
             "tool_choice.type"),
        ostrs(o, "name"),
        sel.parallel =
            gen ? !ob(get(o, "disable_parallel_tool_use"), "tool_choice.disable_parallel_tool_use")
                : sel.parallel;
        if (k == "none")
            return sel;
        need((k != "any" && k != "tool") || !tools.empty(),
             "tool_choice requires at least one custom tool", "tool_choice"),
            nm = so(o, "name"),
            need(k != "tool" ||
                     (supplied(o, "name") != nullptr &&
                      std::ranges::any_of(tools, [&](const auto& t) { return t.first == nm; })),
                 "tool_choice references unknown tool", "tool_choice");
    }
    if (gen && (k == "any" || k == "tool"))
        sel.choice = k == "any" ? ChatToolChoice::required : ChatToolChoice::named;
    for (auto& [tn, tv] : tools)
        if (gen || k != "tool" || tn == nm)
            sel.tools.push_back(std::move(tv));
    return sel;
}
bool parse_think(const Obj& req, bool rp) {
    const auto* val = supplied(req, "thinking");
    if (val == nullptr)
        return true;
    const auto& o = rov(val, "thinking");
    const auto t = rs(o, "type", "thinking.type");
    need(has_w("enabled disabled adaptive", t),
         "Input should be 'enabled', 'disabled' or 'adaptive'", "thinking.type");
    if (const auto* b = supplied(o, "budget_tokens"))
        need(t == "enabled" && ri(b, "thinking.budget_tokens") >= 1024,
             "Invalid thinking.budget_tokens", "thinking");
    if (const auto* d = supplied(o, "display"))
        need(t != "disabled" && d->string() && has_w("summarized omitted updates", *d->string()),
             "Invalid thinking.display", "thinking.display");
    return need(t == "disabled" || rp,
                "Anthropic thinking is not supported for models without a reasoning parser",
                "thinking"),
           !rp || t != "disabled";
}
Sv parse_eff(const Obj& req) {
    const auto* val = supplied(req, "output_config");
    if (val == nullptr)
        return ""sv;
    const auto& o = rov(val, "output_config");
    const auto eff = so(o, "effort");
    need(supplied(o, "effort") == nullptr || has_w("minimal low medium high xhigh max", eff),
         "Invalid effort", "output_config.effort");
    if (const auto* b = supplied(o, "task_budget")) {
        const auto& tb = rov(b, "output_config.task_budget");
        eq(tb, "type", "tokens", "output_config.task_budget.type"),
            need(ri(get(tb, "total"), "output_config.task_budget.total") > 0,
                 "Input should be greater than 0", "output_config.task_budget.total");
        if (const auto* rem = supplied(tb, "remaining"))
            need(ri(rem, "output_config.task_budget.remaining") >= 0, "Input should be >= 0",
                 "output_config.task_budget.remaining");
    }
    if (const auto* cfg = supplied(o, "format")) {
        const auto& fo = rov(cfg, "output_config.format");
        eq(fo, "type", "json_schema", "output_config.format.type"),
            ro(fo, "schema", "output_config.format.schema");
    }
    return eff;
}
void add_gopts(Obj& chat, const Obj& req) {
    const auto mx = ri(get(req, "max_tokens"), "max_tokens");
    need(mx > 0 && mx <= 262144, "Invalid max_tokens", "max_tokens"),
        put(chat, "max_tokens", static_cast<int>(mx), "stream",
            ob(supplied(req, "stream"), "stream"));
    for (const auto k : {"temperature"sv, "top_p"sv})
        if (const auto* v = supplied(req, k)) {
            const auto n = chat_number(*v);
            need(n.has_value(), "Input should be a valid number", k),
                chat.emplace_back(k, n.value_or(0.0));
        }
    if (const auto* v = supplied(req, "top_k")) {
        const auto n = ri(v, "top_k");
        need(n >= -1 && n < 0x1p63, "Expected a supported top_k", "top_k"),
            chat.emplace_back("top_k", static_cast<std::int64_t>(n));
    }
    if (const auto* st = osa(req, "stop_sequences"))
        chat.emplace_back("stop", *st);
    if (const auto* md = supplied(req, "metadata"))
        rov(md, "metadata");
    if (const auto* salt = supplied(req, "cache_salt"))
        chat.emplace_back("cache_salt", Str(rsv(salt, "cache_salt")));
    for (const auto k : {"bootstrap_host"sv, "bootstrap_port"sv, "bootstrap_room"sv})
        need(supplied(req, k) == nullptr, "Disaggregated routing is unsupported", k);
    const auto* oc = supplied(req, "output_config");
    if (const auto* fmt = oc != nullptr ? supplied(*oc->ordered_object(), "format") : nullptr)
        chat.emplace_back("response_format", mk("type", "json_schema", "json_schema",
                                                mk("name", "response", "strict", true, "schema",
                                                   *get(*fmt->ordered_object(), "schema"))));
}
AnthropicCountChat conv_chat(const Val& value, bool rp, bool gen) {
    const auto& req = rov(&value, "body");
    need(!rs(req, "model").empty(), "Model is required", "model");
    Arr msgs;
    Str sys;
    if (const auto* s = supplied(req, "system"))
        add_sys(sys, *s, false);
    const auto& turns = ra(req, "messages");
    for (const auto& v : turns) {
        const auto& t = rov(&v, "messages");
        const auto r = rs(t, "role", "messages.role");
        need(has_w("user assistant system", r), "Input should be 'user', 'assistant' or 'system'",
             "messages.role");
        const auto* c = get(t, "content");
        need(c != nullptr, "Field required", "messages.content");
        if (r == "system")
            add_sys(sys, *c, true);
    }
    if (!sys.empty())
        msgs.emplace_back(mk("role", "system", "content", std::move(sys)));
    for (const auto& v : turns)
        if (const auto r = so(*v.ordered_object(), "role"); r != "system")
            conv_turn(msgs, *get(*v.ordered_object(), "content"), r, rp, gen);
    osa(req, "betas");
    auto opts = mk("chat_template_kwargs", mk("enable_thinking", parse_think(req, rp)));
    if (const auto eff = parse_eff(req); !eff.empty())
        opts.emplace_back("reasoning_effort", Str(eff));
    return AnthropicCountChat(std::move(msgs), conv_tools(req, gen), std::move(opts));
}
Sv trim_iws(Sv t) {
    const auto iws = [](Sv s) {
        if (s.size() == 1)
            return s[0] == ' ' || (s[0] >= '\t' && s[0] <= '\r');
        const char32_t cp = s.size() >= 2 && s.size() <= 3 ? read_utf8(s).front() : 0;
        return cp != 0 && python_whitespace(cp) && (cp < 0x1c || cp > 0x1f);
    };
    for (Sz n = 0; !t.empty() && iws(t.substr(0, n = utf8_lead(t[0]).size));)
        t.remove_prefix(n);
    for (Sz p = 0; !t.empty(); t.remove_suffix(t.size() - p)) {
        for (p = t.size() - 1; p > 0 && (static_cast<unsigned char>(t[p]) & 0xc0) == 0x80;)
            --p;
        if (!iws(t.substr(p)))
            break;
    }
    return t;
}
}
void request_validation::invalid(Sv f, Sv m) {
    throw Inv(Str(f) + ": " + Str(m));
}
bool request_validation::optional_bool(const Val* v, Sv f, bool fb) {
    if (v == nullptr)
        return fb;
    if (const auto b = chat_boolean(*v))
        return *b;
    inv(f, "Input should be a valid boolean");
}
const Val* supplied(const Obj& fs, Sv k) {
    const auto* v = get(fs, k);
    return v != nullptr && !v->is_null() ? v : nullptr;
}
bool python_whitespace(char32_t p) {
    return (p >= 9 && p <= 13) || (p >= 0x1c && p <= 0x20) || p == 0x85 || p == 0xa0 ||
           p == 0x1680 || (p >= 0x2000 && p <= 0x200a) || p == 0x2028 || p == 0x2029 ||
           p == 0x202f || p == 0x205f || p == 0x3000;
}
Opt<detail::IntegerText> detail::scan_integer_text(Sv t, IntegerSeparators seps) {
    t = trim_iws(t);
    const bool neg = !t.empty() && t[0] == '-';
    if (!t.empty() && (neg || t[0] == '+'))
        t.remove_prefix(1);
    if (t.empty() || t[0] < '0' || t[0] > '9')
        return kNo;
    auto [st, dig, en, sep] = std::tuple{Sv::npos, Sz{0}, Sz{0}, false};
    const bool single = seps == IntegerSeparators::single;
    for (; en < t.size() && t[en] != '.'; ++en) {
        const char c = t[en];
        if (c >= '0' && c <= '9')
            st = st == Sv::npos && c != '0' ? en : st, dig += static_cast<Sz>(st != Sv::npos);
        else if (c != '_' || (sep && single))
            return kNo;
        sep = c == '_';
    }
    if (sep ||
        (en < t.size() && (en + 1 == t.size() || t.find_first_not_of('0', en + 1) != Sv::npos)))
        return kNo;
    return dig == 0 ? IntegerText({}, 0, false) : IntegerText(t.substr(st, en - st), dig, neg);
}
bool chat_truthy(const Val& v) {
    return !v.is_null() && (!v.boolean() || *v.boolean()) && (!v.number() || *v.number() != 0) &&
           (!v.string() || !v.string()->empty()) && (v.array() == nullptr || !v.array()->empty()) &&
           (v.object() == nullptr || !v.object()->empty()) &&
           (v.ordered_object() == nullptr || !v.ordered_object()->empty());
}
Opt<bool> chat_boolean(const Val& v) {
    if (const auto f = v.boolean())
        return f;
    if (const auto n = v.number(); n && (*n == 0 || *n == 1))
        return *n == 1;
    if (const auto s = v.string(); s && s->size() <= 5) {
        const auto lo = to_lo(*s);
        if (has_w("1 true t on yes y", lo))
            return true;
        if (has_w("0 false f off no n", lo))
            return false;
    }
    return kNo;
}
Opt<double> chat_number(const Val& v) {
    if (const auto n = v.number())
        return n;
    if (const auto f = v.boolean())
        return *f ? 1.0 : 0.0;
    const auto* w = v.wide_integer();
    auto t = trim_ws(w != nullptr ? Sv(w->digits) : v.string().value_or(""sv));
    if (t.empty())
        return kNo;
    if (t.front() == '+')
        t.remove_prefix(1);
    double out = 0;
    const auto r = std::from_chars(t.data(), t.data() + t.size(), out);
    if (r.ptr != t.data() + t.size())
        return kNo;
    if (r.ec == std::errc{})
        return out;
    return w != nullptr && r.ec == std::errc::result_out_of_range
               ? Opt<double>(t.front() == '-' ? -INFINITY : INFINITY)
               : kNo;
}
void validate_chat_generation(const Obj& body, const Tokenizer& m) {
    constexpr auto kInf = std::numeric_limits<double>::infinity();
    const auto [mx, lg] = std::pair{bint(body, "max_completion_tokens", 0, kInf, false),
                                    bint(body, "max_tokens", 0, kInf, false)};
    bint(body, "n", 1, 128, true);
    if (const auto top = bint(body, "top_logprobs", 0, kInf, true);
        top && *top > static_cast<double>(m.vocab_size()))
        throw Inv("top_logprobs must be in [0, " + std::to_string(m.vocab_size()) + "], got " +
                  int_lbl(*supplied(body, "top_logprobs"), *top) + ".");
    if (const auto* tp = supplied(body, "temperature")) {
        const auto v = chat_number(*tp);
        fchk(v && std::isfinite(*v) && *v >= 0, "temperature",
             "must be a finite nonnegative number");
    }
    const bool meta = cflag(body, "return_meta_info");
    for (const auto* fl : {
             "return_sampling_mask",
             "return_flat_raw_output_top_logprobs",
             "return_flat_raw_sampling_mask",
         })
        fchk(!cflag(body, fl) || meta, fl, "requires return_meta_info=true.");
    if (const auto b = mx ? mx : lg; b && *b > static_cast<double>(m.context_limit()))
        throw Inv("max_completion_tokens is too large: " +
                  int_lbl(*supplied(body, mx ? "max_completion_tokens" : "max_tokens"), *b) +
                  ".This model supports at most " + std::to_string(m.context_limit()) +
                  " completion tokens.");
    val_rf(body);
}
Val normalize_tokenization_tool_schema(const Val& v, Sz idx) {
    try {
        fchk(v.ordered_object() != nullptr || v.boolean(), "expected", "an object or boolean");
        Val root = v;
        std::vector<std::pair<Val*, bool>> st{{&root, false}};
        while (!st.empty()) {
            auto [cur, map] = st.back();
            st.pop_back();
            if (auto* a = cur->array())
                for (auto& x : *a)
                    st.emplace_back(&x, map);
            else if (auto* o = cur->ordered_object())
                for (auto& [k, x] : *o)
                    norm_key(k, x, map, st);
        }
        return root;
    } catch (const Inv& e) {
        throw Inv("Tool " + std::to_string(idx) +
                  " function has invalid 'parameters' schema: " + e.what() + ".");
    }
}
AnthropicCountChat anthropic_count_chat(const Val& value, bool reasoning_parser) {
    return conv_chat(value, reasoning_parser, false);
}
Obj anthropic_messages_chat(const Val& value, ChatParsers parsers) {
    auto conv = conv_chat(value, parsers.reasoning, true);
    if (conv.messages.empty())
        throw Inv("Messages cannot be empty.");
    const auto& req = *value.ordered_object();
    auto& chat = conv.options;
    put(chat, "model", *get(req, "model"), "messages", std::move(conv.messages)),
        add_gopts(chat, req);
    if (!conv.tools.tools.empty()) {
        need(parsers.tool_calls, "Requires --tool-call-parser qwen3_coder", "tools"),
            put(chat, "tools", std::move(conv.tools.tools), "parallel_tool_calls",
                conv.tools.parallel);
        if (conv.tools.choice == ChatToolChoice::required)
            chat.emplace_back("tool_choice", "required");
        else if (conv.tools.choice == ChatToolChoice::named)
            chat.emplace_back(
                "tool_choice",
                mk("type", "function", "function",
                   mk("name", Str(so(*supplied(req, "tool_choice")->ordered_object(), "name")))));
    }
    return std::move(chat);
}
}
