#include "sglang/server/endpoints.h"
#include "sglang/server/json_options.h"
#include "sglang/server/model_client.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <atomic>
#include <ctime>
#include <iostream>
#include <map>
#include <mutex>
#include <ranges>
#include <tuple>
namespace sglang::server {
namespace {
constexpr Sz kRec = Sz{256} * 1024;
constexpr Sv kPfx = "/v1/responses/";
constexpr Sv kSafe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
constexpr auto* kOff = "Response store is disabled. Stateful Responses require "
                       "--enable-response-store on a standalone server; response storage is "
                       "unavailable in PD mode.";
constexpr auto* kLim = "Stored response exceeds the 256 KiB retention limit";
struct ReqErr : std::runtime_error {
    ReqErr(unsigned c, const Str& m, Sv p = "") : std::runtime_error(m), code(c), param(p) {
    }
    unsigned code;
    Str param;
};
constexpr auto rchk = [](bool ok, unsigned c, const Str& m, Sv p = "") {
    if (!ok)
        throw ReqErr(c, m, p);
};
constexpr auto bad4 = [](bool ok, const Str& m, Sv p = "") { rchk(ok, 400, m, p); };
constexpr auto jo = [](auto&&... a) { return oo({Val(std::forward<decltype(a)>(a))...}); };
constexpr auto jk = [](auto&&... a) { return j_kv({JVal(std::forward<decltype(a)>(a))...}); };
constexpr auto R = [](Sv s) { return RawJson(s); };
constexpr auto u64 = [](auto v) { return static_cast<std::uint64_t>(v); };
constexpr auto cat = [](Str& s, const auto&... a) { (s.append(a), ...); };
constexpr auto fs = [](const Obj& o, Sv k) { return fo(o, k).string(); };
constexpr auto snm = [](Sv s, Sz lim = 64) {
    return !s.empty() && s.size() <= lim && s.find_first_not_of(kSafe) == Sv::npos;
};
constexpr auto rqo = [](const Val& v, const char* n) -> const Obj& {
    const auto* o = v.ordered_object();
    return bad4(o != nullptr, "Expected an object for " + Str(n), n), *o;
};
constexpr auto rqs = [](Opt<Sv> s, const char* m, Sv p = "") -> Sv {
    if (!s)
        throw ReqErr(400, m, p);
    return *s;
};
constexpr auto flg = [](const Obj& o, const char* k, bool fb) {
    const auto& v = fo(o, k);
    if (v.is_null())
        return fb;
    const auto b = v.boolean();
    return bad4(b.has_value(), "Expected a boolean", k), b.value_or(fb);
};
struct Entry {
    Str id, env, hist;
    bool active = false;
    std::atomic<bool> cancelled{false};
};
using Handle = std::shared_ptr<Entry>;
}
struct ResponseStore {
    bool on = false;
    mutable std::mutex mx;
    Vec<Handle> entries;
    explicit ResponseStore(bool e) : on(e) {
    }
    Handle lookup(Sv id) const {
        bad4(id.starts_with("resp_"),
             "Invalid 'response_id': '" + Str(id) + "'. Expected an ID that begins with 'resp'.",
             "response_id");
        const auto it = std::ranges::find_if(entries, [&](const auto& e) { return e->id == id; });
        return rchk(it != entries.end(), 404, "Response with id '" + Str(id) + "' not found.",
                    "response_id"),
               *it;
    }
    Handle insert(Str id, bool active, Str env, Str hist) {
        if (env.size() + hist.size() > kRec)
            throw std::logic_error(kLim);
        auto e = std::make_shared<Entry>(std::move(id), std::move(env), std::move(hist), active);
        const std::scoped_lock lk(mx);
        rchk(std::ranges::none_of(entries, [&](const auto& s) { return s->id == e->id; }), 409,
             "A stored response already has this request ID", "request_id");
        if (entries.size() == 128) {
            const auto o = std::ranges::find_if(entries, [](const auto& s) { return !s->active; });
            if (o == entries.end())
                return {};
            entries.erase(o);
        }
        return entries.push_back(e), e;
    }
    bool update(const Handle& e, bool active, Str env, Opt<Str> hist = std::nullopt) {
        const std::scoped_lock lk(mx);
        if (e->cancelled)
            return true;
        if (env.size() + (hist ? hist->size() : e->hist.size()) > kRec)
            return false;
        if (hist)
            e->hist = std::move(*hist);
        return e->env = std::move(env), e->active = active, true;
    }
    Arr history(Sv id) const {
        const Str h = [&] {
            const std::scoped_lock lk(mx);
            return lookup(id)->hist;
        }();
        return std::move(*json::parse(h, json::ordered).array());
    }
};
struct ResponsesRequest {
    Obj chat;
    Str model, f_pre, f_text, f_post, hist_json;
    ResponseStore* store = nullptr;
    bool background = false, summary = false;
    Opt<Str> id;
    int top_logprobs = -1;
};
namespace {
void cfg_tool(const Obj& f, Obj& chat) {
    const auto [ts, ch] = std::tuple{json::get(f, "tools"), json::get(f, "tool_choice")};
    if (ts == nullptr || (ts->array() != nullptr && ts->array()->empty())) {
        req(ch == nullptr || ch->string() == "auto" || ch->string() == "none",
            "Responses tool_choice requires a declared function");
        return;
    }
    const auto& ta = need_arr(*ts, "Expected an array of Responses tools");
    const auto* sel = ch != nullptr ? ch->ordered_object() : nullptr;
    req(ta.size() == 1 && sel != nullptr && sel->size() == 2 && fs(*sel, "type") == "function",
        "Responses tools require one function and a named function choice");
    const auto* t = ta.front().ordered_object();
    req(t != nullptr && fs(*t, "type") == "function",
        "Only function tools are supported in Responses");
    const auto nm = fs(*t, "name");
    const auto* st = json::get(*t, "strict");
    req(nm && snm(*nm) && nm == fs(*sel, "name"),
        "Responses tool_choice must name the declared function"),
        req((st == nullptr || st->boolean() == true) &&
                fo(*t, "parameters").ordered_object() != nullptr,
            "Responses function tools require strict object parameters");
    Obj fn = jo("strict", true);
    for (const auto& [k, v] : *t)
        if (k != "type" && k != "strict")
            req(has_w("name parameters description", k),
                "Unsupported Responses function field: " + k),
                req(k != "description" || v.string(), "Expected a string function description"),
                fn.emplace_back(k, v);
    chat.emplace_back("tools", Arr{jo("type", "function", "function", std::move(fn))}),
        chat.emplace_back("tool_choice",
                          jo("type", "function", "function", jo("name", Str(nm.value_or("")))));
}
bool add_tool_hist(const Obj& it, Arr& ms, std::map<Str, bool, std::less<>>& cs) {
    const auto ty = fs(it, "type");
    if (ty != "function_call" && ty != "function_call_output")
        return false;
    const auto id = rqs(fs(it, "call_id"), "Expected a function call_id");
    req(!id.empty(), "Expected a function call_id");
    if (ty == "function_call") {
        constexpr auto* kF = "Expected a function name and JSON arguments string";
        const auto [nm, ag] = std::tuple{rqs(fs(it, "name"), kF), rqs(fs(it, "arguments"), kF)};
        req(cs.emplace(Str(id), false).second, "Duplicate function call_id"), req(snm(nm), kF);
        Val typed;
        try {
            typed = parse_chat_arguments(ag, json::ordered);
        } catch (const json::ParseError&) {
            bad("Tool-call arguments must contain a JSON object");
        }
        auto c = jo("id", Str(id), "type", "function", "function",
                    jo("name", Str(nm), "arguments", std::move(typed)));
        if (ms.empty() || fs(*ms.back().ordered_object(), "role") != "assistant")
            ms.emplace_back(jo("role", "assistant"));
        auto& m = *ms.back().ordered_object();
        for (auto& [k, v] : m)
            if (k == "tool_calls")
                return v.array()->emplace_back(std::move(c)), true;
        return m.emplace_back("tool_calls", Arr{std::move(c)}), true;
    }
    const auto ci = cs.find(id);
    req(ci != cs.end() && !ci->second, "Expected an unanswered function call for call_id");
    const auto out = rqs(fs(it, "output"), "Expected a string function call output");
    return ci->second = true,
           ms.emplace_back(jo("role", "tool", "tool_call_id", Str(id), "content", Str(out))), true;
}
void merge_asst(Obj& prev, const char* k, Val c) {
    if (c.is_null() || c.string() == "")
        return;
    const auto it = std::ranges::find_if(prev, [&](const auto& kv) { return kv.first == k; });
    if (it == prev.end()) {
        prev.emplace_back(k, std::move(c));
        return;
    }
    if (const auto [l, r] = std::tuple{it->second.string(), c.string()}; l && r) {
        it->second =
            l->empty() ? Str(*r) : Str(*l) + (Sv(k) == "content" ? "\n\n" : "\n") + Str(*r);
        return;
    }
    Arr ps;
    for (const auto* v : {&it->second, &c})
        if (const auto* a = v->array(); a != nullptr)
            ps.insert(ps.end(), a->begin(), a->end());
        else if (v->string() && v->string() != "")
            ps.emplace_back(jo("type", "text", "text", *v));
    it->second = std::move(ps);
}
Val msg_content(const Obj& m, Sv role, bool ds) {
    const auto& c = fo(m, "content");
    constexpr auto* kD = "Developer instructions:";
    const bool dev = role == "developer";
    if (const auto t = c.string())
        return dev ? Val(Str(kD) + '\n' + Str(*t)) : c;
    const auto* ps = c.array();
    bad4(ps != nullptr, "Expected message content", "input");
    Arr out;
    for (const auto& p : *ps) {
        const auto& o = rqo(p, "input");
        const auto k = fs(o, "type").value_or("");
        if (k == "input_image") {
            const auto u = fs(o, "image_url");
            const auto& dt = fo(o, "detail");
            const bool png = u && u->starts_with("data:image/png;base64,");
            const bool jpg = u && (u->starts_with("data:image/jpeg;base64,") ||
                                   u->starts_with("data:image/jpg;base64,"));
            const bool od = dt.is_null() || dt.string() == "auto" ||
                            (ds && (dt.string() == "low" || dt.string() == "high"));
            const bool ex = std::ranges::any_of(o, [](const auto& kv) {
                return !kv.second.is_null() &&
                       has_w("file_id min_dynamic_patch max_dynamic_patch max_long_side_pixel",
                             kv.first);
            });
            bad4(role == "user" && (png || (ds && jpg)) && od && !ex,
                 ds ? "Expected a user inline PNG or JPEG image"
                    : "Expected a user inline PNG image with automatic detail",
                 "input"),
                out.emplace_back(
                    jo("type", "image_url", "image_url", jo("url", Str(u.value_or("")))));
            continue;
        }
        constexpr auto* kPt = "Expected a text or inline image content part";
        const auto t = rqs(fs(o, "text"), kPt, "input");
        bad4(k == "input_text" || k == "output_text", kPt, "input"),
            out.emplace_back(
                jo("type", "text", "text", dev && out.empty() ? Str(kD) + '\n' + Str(t) : Str(t)));
    }
    if (dev && out.empty())
        out.emplace_back(jo("type", "text", "text", kD));
    return out;
}
Str rsn_txt(const Obj& m) {
    Str rs;
    for (const auto* rk : {"summary", "content"}) {
        if (const auto* a = fo(m, rk).array(); a != nullptr)
            for (const auto& p : *a)
                if (const auto t = fs(rqo(p, "input"), "text"); t && !t->empty())
                    cat(rs, rs.empty() ? "" : "\n", *t);
        if (!rs.empty())
            break;
    }
    return rs;
}
void append_sys(Str& sys, const Val& c) {
    if (!sys.empty())
        sys += "\n\n";
    if (const auto t = c.string())
        sys += *t;
    else
        for (Sz i = 0; i < c.array()->size(); ++i)
            cat(sys, i > 0 ? "\n\n" : "",
                fs(*(*c.array())[i].ordered_object(), "text").value_or(""));
}
Arr build_msgs(const Arr& in, const Val& instr, bool ds) {
    Arr res;
    std::map<Str, bool, std::less<>> cs;
    Str sys(instr.string().value_or(""));
    for (const auto& it : in) {
        const auto& m = rqo(it, "input");
        if (add_tool_hist(m, res, cs))
            continue;
        const auto ty = fs(m, "type").value_or("message");
        const auto role = ty == "reasoning" ? Sv("assistant") : fs(m, "role").value_or("");
        bad4(ty == "reasoning" ||
                 (ty == "message" && has_w("user assistant system developer", role)),
             "Expected a plain text or reasoning message", "input");
        Val c = ty == "reasoning" ? Val(rsn_txt(m)) : msg_content(m, role, ds);
        if (ty == "reasoning" && c.string() == "")
            continue;
        if (role == "system" || role == "developer") {
            append_sys(sys, c);
            continue;
        }
        const auto* key = ty == "reasoning" ? "reasoning_content" : "content";
        if (role == "assistant" && !res.empty() &&
            fs(*res.back().ordered_object(), "role") == "assistant")
            merge_asst(*res.back().ordered_object(), key, std::move(c));
        else
            res.emplace_back(jo("role", Str(role), key, std::move(c)));
    }
    if (!sys.empty())
        res.insert(res.begin(), jo("role", "system", "content", std::move(sys)));
    return res;
}
Val text_opts(const Val& txt, Val& rf) {
    if (txt.is_null())
        return {};
    const auto& cfg = rqo(txt, "text");
    Obj out;
    if (const auto& fmt = fo(cfg, "format"); !fmt.is_null()) {
        const auto& ff = rqo(fmt, "text.format");
        if (const auto ty = fs(ff, "type"); ty == "json_schema") {
            const auto [n, s, d] =
                std::tuple{fs(ff, "name"), json::get(ff, "strict"), json::get(ff, "description")};
            bad4(n && snm(*n),
                 "Expected a JSON Schema name of 1 to 64 letters, digits, underscores or hyphens",
                 "text.format.name"),
                rqo(fo(ff, "schema"), "text.format.schema"),
                bad4(s == nullptr || s->boolean() == true, "Only strict:true is supported",
                     "text.format.strict"),
                bad4(d == nullptr || (d->string() && d->string()->size() <= 256),
                     "Expected a string of at most 256 bytes", "text.format.description");
            Obj desc;
            for (const auto& [k, v] : ff)
                if (k != "type")
                    bad4(has_w("name schema strict description", k),
                         "Unsupported JSON Schema format field: " + k, "text.format"),
                        desc.emplace_back(k, v);
            rf = jo("type", "json_schema", "json_schema", std::move(desc)),
            out.emplace_back("format", fmt);
        } else {
            bad4(ty == "text", "Expected text or json_schema format", "text.format.type"),
                out.emplace_back("format", jo("type", "text"));
        }
    }
    if (const auto& vb = fo(cfg, "verbosity"); !vb.is_null())
        bad4(vb.string() && has_w("low medium high", *vb.string()), "Unsupported text verbosity",
             "text.verbosity"),
            out.emplace_back("verbosity", vb);
    return out;
}
std::pair<Obj, bool> parse_rsn(const Obj& f) {
    const auto& kw = fo(f, "chat_template_kwargs");
    Obj th = kw.is_null() ? Obj() : rqo(kw, "chat_template_kwargs");
    const auto& rv = fo(f, "reasoning");
    if (rv.is_null())
        return {std::move(th), false};
    const auto& ro = rqo(rv, "reasoning");
    const auto* lv = json::get(ro, "effort");
    const auto eff = lv != nullptr ? lv->string() : Opt<Sv>("medium");
    const auto& sm = fo(ro, "summary");
    bad4(lv == nullptr || lv->is_null() ||
             (eff && has_w("none minimal low medium high xhigh ultra max", *eff)),
         "Unsupported reasoning effort", "reasoning"),
        bad4(sm.is_null() || (sm.string() && has_w("auto concise detailed", *sm.string())),
             "Unsupported reasoning summary", "reasoning");
    if ((eff == "none" ||
         ((lv == nullptr || lv->is_null()) && fs(ro, "reasoning_effort") == "none")) &&
        json::get(th, "enable_thinking") == nullptr)
        th.emplace_back("enable_thinking", false);
    if (eff && json::get(th, "reasoning_effort") == nullptr)
        th.emplace_back("reasoning_effort", Str(*eff));
    return {std::move(th), !sm.is_null()};
}
void check_base(const Obj& f, bool on, const Tokenizer& tok, bool bg, bool persist) {
    for (const auto& [k, v] : f)
        if (!v.is_null() &&
            has_w("max_tool_calls session_id priority extra_key bootstrap_host bootstrap_port "
                  "bootstrap_room routed_dp_rank disagg_prefill_dp_rank",
                  k))
            throw ReqErr(400, "Unsupported Responses option: " + k, k);
    if (const auto* t = json::get(f, "service_tier"); t != nullptr)
        bad4(t->string() && has_w("auto default flex scale priority", *t->string()),
             "Unsupported service tier", "service_tier");
    const auto& rm = fo(f, "model");
    bad4(fo(f, "truncation").is_null() || fs(f, "truncation") == "disabled",
         "Only disabled truncation is supported", "truncation"),
        bad4(rm.is_null() || rm.string(), "Expected a model name", "model");
    if (const auto n = rm.string(); n && !n->empty())
        rchk(*n == tok.model_name(), 404, "The model '" + Str(*n) + "' does not exist", "model");
    bad4(on || fo(f, "previous_response_id").is_null(), kOff, "previous_response_id"),
        bad4(on || !bg, kOff, "background"),
        bad4(!bg || persist, "background=true requires store=true.", "store"),
        bad4(fo(f, "instructions").is_null() || fs(f, "instructions"), "Expected text instructions",
             "instructions"),
        bad4(fo(f, "user").is_null() || fs(f, "user"), "Expected a string", "user");
    if (!fo(f, "metadata").is_null())
        rqo(fo(f, "metadata"), "metadata");
}
int parse_inc_lp(const Obj& f, bool stream) {
    const auto w = logprob_width(json::get(f, "top_logprobs"));
    bad4(w.has_value(), "Expected an integer top_logprobs from 0 to 20", "top_logprobs");
    const auto& inc = fo(f, "include");
    if (inc.is_null())
        return -1;
    const auto* a = inc.array();
    bad4(a != nullptr &&
             std::ranges::all_of(
                 *a, [](const auto& v) { return v.string() == "message.output_text.logprobs"; }),
         "Unsupported Responses include expansion", "include");
    return a->empty()
               ? -1
               : (bad4(!stream, "logprobs are not supported in streaming mode"), w.value_or(0));
}
ResponsesRequest parse_req(Sv body, ResponseStore& store, const Tokenizer& tok) {
    const auto parsed = json::parse(body, python_request_json);
    const auto& f = rqo(parsed, "body");
    const auto [bg, persist, stream] =
        std::tuple{flg(f, "background", false), flg(f, "store", json::get(f, "store") == nullptr),
                   flg(f, "stream", false)};
    check_base(f, store.on, tok, bg, persist);
    Val rf;
    const auto text = text_opts(fo(f, "text"), rf);
    auto [th, sum] = parse_rsn(f);
    const auto& inp = fo(f, "input");
    Arr hist;
    if (inp.string()) {
        hist.emplace_back(jo("role", "user", "content", inp));
    } else {
        const auto* a = inp.array();
        bad4(a != nullptr && !a->empty(), "Expected text or a nonempty array of message items",
             "input"),
            hist = *a;
    }
    if (const auto& prev = fo(f, "previous_response_id"); !prev.is_null()) {
        auto pr =
            store.history(rqs(prev.string(), "Expected a response ID", "previous_response_id"));
        hist.insert(hist.begin(), pr.begin(), pr.end());
    }
    auto chat = jo("model", Str(tok.model_name()), "messages",
                   build_msgs(hist, fo(f, "instructions"),
                              view(tok.profile().tool_call_parser) == "deepseek_v41"),
                   "stream", stream, "chat_template_kwargs", std::move(th));
    cfg_tool(f, chat);
    if (!rf.is_null())
        chat.emplace_back("response_format", std::move(rf));
    if (const auto& lim = fo(f, "max_output_tokens"); !lim.is_null()) {
        const auto t = lim.unsigned_integer();
        bad4(t.has_value(), "Expected an integer output budget", "max_output_tokens");
        const U64 tv = t.value_or(0);
        bad4(tv >= 2, "max_new_tokens must be at least 0, got " +
                          std::to_string(static_cast<int>(tv) - 2) + "."),
            chat.emplace_back("max_tokens", tv - 2);
    }
    for (const auto& [k, v] : f)
        if (!v.is_null() &&
            has_w("temperature top_p cache_salt frequency_penalty presence_penalty stop top_k "
                  "min_p repetition_penalty",
                  k))
            chat.emplace_back(k, v);
    if (fo(f, "temperature").is_null())
        chat.emplace_back("temperature", 0.7);
    Opt<Str> rid;
    if (const auto* rv = json::get(f, "request_id"); rv != nullptr) {
        const auto s = rv->string();
        bad4(s && s->starts_with("resp_") && snm(s->substr(5), 123),
             "Expected a URL-safe response ID beginning with 'resp_' and containing at most 128 "
             "characters",
             "request_id"),
            rid = Str(s.value_or(""));
    }
    const auto dft = [&](Sv k, const Val& fb) -> Val {
        const auto& v = fo(f, k);
        return v.is_null() ? fb : v;
    };
    const auto pre = chat_template_json(
        jo("parallel_tool_calls", flg(f, "parallel_tool_calls", true), "tool_choice",
           dft("tool_choice", "auto"), "tools", dft("tools", Arr()), "instructions",
           fo(f, "instructions"), "max_output_tokens", fo(f, "max_output_tokens"),
           "previous_response_id", fo(f, "previous_response_id"), "reasoning", fo(f, "reasoning"),
           "service_tier", dft("service_tier", "auto"), "temperature", dft("temperature", 0.7)));
    const auto post =
        chat_template_json(jo("top_p", fo(f, "top_p"), "truncation", "disabled", "user",
                              fo(f, "user"), "metadata", dft("metadata", Obj())));
    Str tjson = text.is_null() ? Str() : chat_template_json(text);
    auto hjson = chat_template_json(hist);
    const Sz fsz = pre.size() + post.size() + (tjson.empty() ? 12U : tjson.size() + 8U);
    const ResponsesRequest rq(std::move(chat), Str(tok.model_name()), pre.substr(1, pre.size() - 2),
                              std::move(tjson), post.substr(1, post.size() - 2), std::move(hjson),
                              store.on && persist ? &store : nullptr, bg && !stream, sum,
                              std::move(rid), parse_inc_lp(f, stream));
    return rchk(rq.store == nullptr || rq.hist_json.size() + fsz <= kRec - 4096, 413, kLim,
                "input"),
           rq;
}
Str score_f(Sv tok, float v, Sv extra = "") {
    Str b = "[";
    for (Sz i = 0; i < tok.size(); ++i)
        cat(b, i != 0U ? "," : "", std::to_string(static_cast<unsigned char>(tok[i])));
    return b += ']', jk("token", tok, "bytes", R(b), "logprob", static_cast<double>(v),
                        "top_logprobs", j_if(!extra.empty(), R(extra)));
}
const char* st_txt(unsigned c) {
    static constexpr std::pair<unsigned, const char*> kS[] = {
        {404, "404 Not Found"},           {409, "409 Conflict"},
        {413, "413 Payload Too Large"},   {500, "500 Internal Server Error"},
        {503, "503 Service Unavailable"},
    };
    for (const auto& [k, s] : kS)
        if (k == c)
            return s;
    return "400 Bad Request";
}
}
void responses_error(const Socket& c, unsigned code, Sv msg, const char* param) {
    wjson(c, st_txt(code),
          jk("error",
             R(jk("message", msg, "type", code >= 500 ? "server_error" : "invalid_request_error",
                  "param", param != nullptr ? JVal(param) : JVal(nullptr), "code", u64(code)))));
}
std::shared_ptr<ResponseStore> make_response_store(bool enabled) {
    return std::make_shared<ResponseStore>(enabled);
}
Sv responses_method(Sv path) {
    if (path == "/v1/responses")
        return "POST";
    if (!path.starts_with(kPfx) || path.size() == kPfx.size() || path[kPfx.size()] == '/')
        return {};
    const auto sep = path.find('/', kPfx.size());
    if (sep == Sv::npos)
        return "GET";
    return path.substr(sep) == "/cancel" ? Sv("POST") : Sv{};
}
bool serve_responses_state(ResponseStore& st, const Socket& c, const HttpRequest& rq) {
    const auto path = rq.route_path();
    const auto m = path == "/v1/responses" ? Sv{} : responses_method(path);
    if (m.empty())
        return false;
    if (rq.method != m)
        return wmna(c, m == "POST" ? "POST" : "GET", rq.method == "HEAD");
    const bool cancel = m == "POST";
    const auto id = path.substr(kPfx.size(), path.size() - kPfx.size() - (cancel ? 7U : 0U));
    try {
        bad4(st.on, kOff, "response_id");
        const Str snap = [&] {
            const std::scoped_lock lk(st.mx);
            const auto e = st.lookup(id);
            if (cancel && e->active) {
                Obj upd = *json::parse(e->env, json::ordered).ordered_object();
                for (auto& [k, v] : upd)
                    if (k == "status")
                        v = "cancelled";
                e->env = chat_template_json(Val(std::move(upd))), e->active = false,
                e->cancelled = true;
            }
            return e->env;
        }();
        wjson(c, "200 OK", snap);
    } catch (const ReqErr& e) {
        responses_error(c, e.code, e.what(), e.param.empty() ? nullptr : e.param.c_str());
    }
    return true;
}
void complete_responses(const Socket& c, const BatchService& svc, int slot,
                        const CompletionTokenizer& tok, Sv body, ResponseStore& store) {
    try {
        const auto env = parse_req(body, store, tok.get());
        auto rq =
            parse_chat_request(env.chat, tok, tok.get().profile().has_image_understanding != 0,
                               ChatProtocol::translated);
        if (env.top_logprobs >= 0)
            bad4(!rq.options.samples() && rq.model_constraint == nullptr,
                 "Output logprobs require unconstrained greedy generation", "include"),
                bad4(rq.options.max_new_tokens <= 8192 / (env.top_logprobs + 1),
                     "Output logprobs exceed the 8192-score budget", "max_output_tokens"),
                rq.options.generated_top_logprobs = env.top_logprobs;
        rq.responses = &env, complete_text(c, rq, tok, svc, slot);
    } catch (const ReqErr& e) {
        responses_error(c, e.code, e.what(), e.param.empty() ? nullptr : e.param.c_str());
    } catch (const json::ParseError&) {
        responses_error(c, 400, "Invalid JSON request body");
    } catch (const std::invalid_argument& e) {
        responses_error(c, 400, e.what());
    } catch (const HttpError& e) {
        responses_error(c, 400, e.what());
    } catch (const std::exception& e) {
        std::cerr << "Responses request failed: " << e.what() << '\n',
            responses_error(c, 500, "Internal server error");
    }
}
struct ResponsesOutput {
    struct Item {
        Str id, text;
        bool reasoning = false;
        Str logprobs = "[]";
    };
    const Socket* conn;
    EventStream* strm;
    const ResponsesRequest* rq;
    const TextRequest* txt;
    Str id;
    std::int64_t created;
    int seq = 0;
    Vec<Str> output;
    bool text_only = true, first_tok = true, reasoning;
    Opt<Item> item;
    Handle entry;
    Sz rtoks = 0;
    ResponsesOutput(const Socket& c, EventStream& s, const ResponsesRequest& r,
                    const TextRequest& t)
        : conn(&c), strm(&s), rq(&r), txt(&t), id(r.id ? *r.id : random_request_id("resp_")),
          created(static_cast<std::int64_t>(std::time(nullptr))),
          reasoning(t.chat_output.separate_reasoning && t.chat_output.prompt_has_open_think) {
    }
    Str env(const char* st, Sv usage = "null", Sv err = "null") const {
        auto out = jk("id", id, "object", "response", "created_at", created, "model", rq->model,
                      "output", R(join_raw(output)), "status", st, "usage", R(usage), "error",
                      R(err), "incomplete_details",
                      Sv(st) == "incomplete" ? R(R"({"reason":"max_output_tokens"})") : R("null"));
        Sv tx = !output.empty() && text_only ? Sv(R"({"format":{"type":"text"}})") : Sv("null");
        if (!rq->f_text.empty())
            tx = rq->f_text;
        return out.pop_back(), cat(out, ",", rq->f_pre, R"(,"text":)", tx, ",", rq->f_post, "}"),
               out;
    }
    static Str part(const Item& it, bool sum = false) {
        return it.reasoning ? jk("type", sum ? "summary_text" : "reasoning_text", "text", it.text)
                            : jk("type", "output_text", "text", it.text, "annotations", R("[]"),
                                 "logprobs", R(it.logprobs));
    }
    Str item_j(const Item& it, bool ready) const {
        const Str c = ready ? '[' + part(it) + ']' : "[]";
        const auto* st = ready ? "completed" : "in_progress";
        return it.reasoning
                   ? jk("id", it.id, "type", "reasoning", "status", st, "content", R(c), "summary",
                        R(ready && rq->summary ? '[' + part(it, true) + ']' : "[]"),
                        "encrypted_content", nullptr)
                   : jk("id", it.id, "type", "message", "status", st, "content", R(c), "role",
                        "assistant", "phase", "final_answer");
    }
    bool ev(Sv ty, Str body) {
        const Str full = "response." + Str(ty);
        return body.pop_back(),
               cat(body, R"(,"type":)", qstr(full), R"(,"sequence_number":)", std::to_string(seq++),
                   "}"),
               strm->write(body, full);
    }
    bool life(Sv ty, const char* st, Sv usage = "null", Sv err = "null") {
        return ev(ty, jk("response", R(env(st, usage, err))));
    }
    Str pev(const Item& it, Sv k1, const JVal& v1, Sv k2 = "",
            const JVal& v2 = j_if(false, JVal(nullptr))) const {
        return jk("item_id", it.id, "output_index", u64(output.size()),
                  it.reasoning && rq->summary ? "summary_index" : "content_index", 0, k1, v1, k2,
                  v2);
    }
    bool open_it(bool r) {
        if (!close_it())
            return false;
        const auto& cur = item.emplace(Item(random_request_id(r ? "rs_" : "msg_"), {}, r));
        if (!txt->stream)
            return true;
        const bool sum = r && rq->summary;
        return ev("output_item.added",
                  jk("output_index", u64(output.size()), "item", R(item_j(cur, false)))) &&
               ev(sum ? "reasoning_summary_part.added" : "content_part.added",
                  pev(cur, "part", R(part(cur, sum))));
    }
    bool close_it() {
        if (!item)
            return true;
        const auto cur = std::move(*item);
        item.reset();
        auto done = item_j(cur, true);
        if (txt->stream) {
            const bool sum = cur.reasoning && rq->summary;
            const auto* rev = sum ? "reasoning_summary_text.done" : "reasoning_text.done";
            if (!ev(cur.reasoning ? rev : "output_text.done",
                    pev(cur, "text", cur.text, "logprobs", j_if(!cur.reasoning, R("[]")))) ||
                !ev(sum ? "reasoning_summary_part.done" : "content_part.done",
                    pev(cur, "part", R(part(cur, sum)))) ||
                !ev("output_item.done", jk("output_index", u64(output.size()), "item", R(done))))
                return false;
        }
        return text_only = text_only && !cur.reasoning, output.push_back(std::move(done)), true;
    }
    bool tool(const ChatOutputEvent& d) {
        if (!close_it())
            return false;
        const auto [tid, cid] = std::tuple{random_request_id("fc_"), random_request_id("call_")};
        const auto idx = u64(output.size());
        const auto mk = [&](const char* st, Sv arg) {
            return jk("id", tid, "type", "function_call", "status", st, "call_id", cid, "name",
                      d.name, "arguments", arg);
        };
        auto done = mk("completed", d.text);
        if (txt->stream &&
            (!ev("output_item.added", jk("output_index", idx, "item", R(mk("in_progress", "")))) ||
             !ev("function_call_arguments.delta",
                 jk("output_index", idx, "item_id", tid, "delta", d.text)) ||
             !ev("function_call_arguments.done",
                 jk("output_index", idx, "item_id", tid, "name", d.name, "arguments", d.text)) ||
             !ev("output_item.done", jk("output_index", idx, "item", R(done)))))
            return false;
        return text_only = false, output.push_back(std::move(done)), true;
    }
    void fail_with(const char* code, const char* msg, unsigned st) {
        const auto err = jk("code", code, "message", msg);
        output.clear();
        if (entry != nullptr)
            conn->record_response(0, true),
                rq->store->update(entry, false, env("failed", "null", err));
        else if (!strm->last_)
            responses_error(*conn, st, msg);
        else if (strm->conn_->record_response(200, true), life("failed", "failed", "null", err))
            strm->end();
    }
    bool store_final(const Str& ser) {
        if (rq->store == nullptr)
            return true;
        Str sh = rq->hist_json;
        if (!output.empty()) {
            const auto tail = join_raw(output);
            sh.pop_back(), sh.push_back(','), sh.append(tail.data() + 1, tail.size() - 1);
        }
        if (entry != nullptr)
            return rq->store->update(entry, false, ser, std::move(sh))
                       ? false
                       : (fail_with("response_store_limit", kLim, 413), false);
        if (ser.size() + sh.size() > kRec)
            return fail_with("response_store_limit", kLim, 413), false;
        try {
            if (rq->store->insert(id, false, ser, std::move(sh)) == nullptr)
                return fail_with("response_store_full", "Response store is full", 503), false;
        } catch (const ReqErr& e) {
            return fail_with("response_id_conflict", e.what(), e.code), false;
        }
        return true;
    }
};
std::shared_ptr<ResponsesOutput> make_responses_output(const Socket& c, EventStream& s,
                                                       const ResponsesRequest& rq,
                                                       const TextRequest& t) {
    return std::make_shared<ResponsesOutput>(c, s, rq, t);
}
bool ro_background(const ResponsesOutput& o) {
    return o.rq->background;
}
bool ro_cancelled(const ResponsesOutput& o) {
    return o.entry != nullptr && o.entry->cancelled;
}
bool ro_start(ResponsesOutput& o) {
    if (o.entry != nullptr)
        o.rq->store->update(o.entry, true, o.env("in_progress"));
    return !o.txt->stream || o.strm->last_.has_value() ||
           (o.strm->start() && o.life("created", "in_progress") &&
            o.life("in_progress", "in_progress"));
}
bool ro_queue(ResponsesOutput& o) {
    const auto ser = o.env("queued");
    o.entry = o.rq->store->insert(o.id, true, ser, o.rq->hist_json);
    if (o.entry == nullptr)
        return responses_error(*o.conn, 503, "Response store is full"), false;
    return wjson(*o.conn, "200 OK", ser) ? true : (ro_fail(o), false);
}
bool ro_accept(ResponsesOutput& o, const ChatOutputEvent& d) {
    if (d.kind == ChatOutputKind::tool_call)
        return o.tool(d);
    if (d.text.empty())
        return true;
    const bool r = d.kind == ChatOutputKind::reasoning;
    if ((!o.item || o.item->reasoning != r) && !o.open_it(r))
        return false;
    if (o.item)
        o.item->text += d.text;
    if (!o.txt->stream || !o.item)
        return true;
    const auto* rev = o.rq->summary ? "reasoning_summary_text.delta" : "reasoning_text.delta";
    return o.ev(r ? rev : "output_text.delta",
                o.pev(*o.item, "delta", d.text, "logprobs", j_if(!r, R("[]"))));
}
void ro_token(ResponsesOutput& o, Sv p) {
    if (!o.txt->chat_output.separate_reasoning)
        return;
    if (o.first_tok && p == "<think>")
        o.reasoning = true;
    o.first_tok = false, o.rtoks += o.reasoning ? 1U : 0U;
    if (p == "</think>")
        o.reasoning = false;
}
void ro_finish(ResponsesOutput& o, const char* reason, Sz tokens, const DecoderResult& res,
               const Tokenizer& tok) {
    if (o.rq->top_logprobs >= 0 && o.item && !o.item->reasoning) {
        check_generated_scores(res);
        Vec<Str> out;
        out.reserve(res.output_token_ids.size());
        const auto txt = [](const Tokenizer& t, int id) { return repair_utf8(t.piece(id, false)); };
        for (Sz i = 0; i < res.output_token_ids.size(); ++i) {
            const auto& row = *generated_score(res, i);
            Vec<Str> alts;
            for (const auto& [t, v] : distinct_score_alternatives(tok, row, txt))
                alts.push_back(score_f(t, v));
            out.push_back(
                score_f(txt(tok, row.selected.token_id), row.selected.value, join_raw(alts)));
        }
        o.item->logprobs = join_raw(out);
    }
    if (ro_cancelled(o) || !ro_start(o) || !o.close_it())
        return;
    const auto pr = o.txt->prompt.size();
    const bool inc = Sv(reason) == "length";
    const auto* st = inc ? "incomplete" : "completed";
    const auto usage =
        jk("input_tokens", u64(pr), "output_tokens", u64(tokens), "total_tokens", u64(pr + tokens),
           "input_tokens_details",
           R(jk("cached_tokens", u64(res.cached_prompt_tokens), "cache_write_tokens", 0)),
           "output_tokens_details", R(jk("reasoning_tokens", u64(o.rtoks))));
    const auto ser = o.env(st, usage);
    if (!o.store_final(ser))
        return;
    if (o.txt->stream) {
        if (o.life(inc ? "incomplete" : "completed", st, usage))
            o.strm->end();
    } else {
        wjson(*o.conn, "200 OK", ser);
    }
}
void ro_fail(ResponsesOutput& o) {
    o.fail_with("server_error", "Internal server error", 500);
}
}
