#include "sglang/api_tokenization.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/json.h"
#include "sglang/server/anthropic_count.h"
#include "sglang/server/chat_media.h"
#include "sglang/server/json_options.h"
#include "sglang/server/model_client.h"
#include "sglang/server/tokenization_validation.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <stdexcept>
namespace sglang::server {
namespace {
using S = std::string;
using Sv = std::string_view;
using V = json::Value;
using O = json::OrderedObject;
using A = json::Array;
using Ids = std::vector<TokenId>;
using IA = std::invalid_argument;
constexpr Sv kBad = "400 Bad Request";
constexpr Sv kTag = "CONTINUE_FINAL_MESSAGE_TAG";
constexpr json::ParseOptions kChatJson{false, true, true, json::FloatRange::allow_underflow};
struct ReqErr : std::runtime_error {
    using std::runtime_error::runtime_error;
};
constexpr auto bad = [](const char* m) { throw ReqErr(m); };
constexpr auto chk = [](bool ok, const char* m) {
    if (!ok)
        throw ReqErr(m);
};
constexpr auto chka = [](bool ok, const char* m) {
    if (!ok)
        throw IA(m);
};
constexpr auto bad_ids = [] { bad("Expected tokens to be integers in a flat or nested array"); };
constexpr auto in = [](std::optional<Sv> v, std::initializer_list<Sv> xs) {
    return v && std::ranges::find(xs, *v) != xs.end();
};
constexpr auto g = [](const auto& x, Sv k) {
    if constexpr (std::is_same_v<std::decay_t<decltype(x)>, O>)
        return json::get(x, k);
    else
        return json::get_ordered(x, k);
};
constexpr auto obj = [](const O& b, Sv k) {
    const auto* v = g(b, k);
    return v ? v->ordered_object() : nullptr;
};
constexpr auto fn_name = [](const O* w) {
    const auto* o = w ? obj(*w, "function") : nullptr;
    return o ? g(*o, "name") : nullptr;
};
constexpr auto bopt = [](const V* v, Sv f, bool fb = true) {
    if (!v)
        return fb;
    if (const auto b = chat_boolean(*v))
        return *b;
    throw ReqErr(S(f) + " must be a boolean");
};
constexpr auto send_r = [](SglangTokenizationSinkV1 sink, void* ctx, Sv st, Sv b, Sv ty = "",
                           Sv m = "") {
    const SglangTokenizationResponseV1 r(bytes(st), bytes(b), bytes(ty), bytes(m));
    return sink(ctx, &r);
};
struct Reply {
    std::function<int(Sv, Sv, Sv, Sv)> emit;
    int json(Sv st, Sv b) const {
        return emit(st, b, {}, {});
    }
    int err(Sv st, Sv ty, Sv m) const {
        return emit(st, {}, ty, m);
    }
};
constexpr auto append_ids = [](S& out, const Ids& toks) {
    out += '[';
    for (const auto& t : toks)
        out += (&t != &toks.front() ? "," : "") + std::to_string(t);
    out += ']';
};
O media_chat_part(const O& p, Sv ty) {
    const auto* m = g(p, ty);
    if (ty == "image_url" && (m != nullptr) && m->string())
        return {{"type", "image"}};
    const auto* o = (m != nullptr) ? m->ordered_object() : nullptr;
    const auto* u = (o != nullptr) ? g(*o, "url") : nullptr;
    chk((u != nullptr) && u->string(), "Expected a string media URL");
    if (ty == "image_url") {
        if (const auto* d = supplied(*o, "detail"))
            chk(in(d->string(), {"auto", "default", "low", "high"}),
                "image_url.detail must be auto, low, or high");
        return {{"type", "image"}};
    }
    if (const auto* f = supplied(*o, "fps"))
        if (const auto n = chat_number(*f); !n || !std::isfinite(*n) || *n <= 0)
            bad("video_url.fps must be a finite positive number");
    return {{"type", "video"}};
}
O chat_part(const V& it) {
    const auto* k = g(it, "type");
    const auto ty = (k != nullptr) ? k->string().value_or("") : "";
    const auto* p = it.ordered_object();
    if (ty == "text") {
        const auto* t = g(*p, "text");
        return chk((t != nullptr) && t->string(), "Expected string text in content part"),
               O{{"type", "text"}, {"text", *t}};
    }
    if (ty == "image_url" || ty == "video_url")
        return media_chat_part(*p, ty);
    if (ty == "tool_reference") {
        const auto* n = supplied(*p, "name");
        chk((n != nullptr) && n->string(), "Expected a tool reference name");
    } else if (ty != "audio_url" && ty != "input_audio") {
        bad("Unsupported chat content part type");
    }
    return {{"type", S(ty)}};
}
V chat_content(const V* c, Sv role) {
    if ((c == nullptr) && role != "user")
        return "";
    if ((c != nullptr) && c->string())
        return *c;
    const auto* ps = (c != nullptr) ? c->array() : nullptr;
    chk(ps != nullptr, "Expected message content to be a string or an array");
    A norm;
    S txt;
    bool join = role == "tool";
    norm.reserve(ps->size());
    for (const auto& it : *ps) {
        auto p = chat_part(it);
        if (join) {
            if (const auto* t = g(p, "text"))
                txt += (norm.empty() ? "" : " ") + S(t->string().value_or(""));
            else
                join = false;
        }
        norm.emplace_back(std::move(p));
    }
    return join ? V(std::move(txt)) : V(std::move(norm));
}
constexpr auto valid_call = [](const V& call, bool asst) {
    const auto* w = call.ordered_object();
    const auto* f = g(call, "function");
    if (!w || !f || !f->ordered_object())
        return false;
    const auto* t = g(*w, "type");
    const auto* id = supplied(*w, "id");
    if ((t && t->string() != "function") || (id && !id->string()))
        return false;
    if (const auto* i = supplied(*w, "index"))
        if (const auto n = chat_number(*i); !n || !std::isfinite(*n) || std::trunc(*n) != *n)
            return false;
    const auto& fs = *f->ordered_object();
    const auto* nm = supplied(fs, "name");
    const auto sp = nm ? nm->string() : std::nullopt;
    const auto* a = supplied(fs, "arguments");
    return (!nm || sp) && !(asst && sp.value_or("").empty()) &&
           (!a || a->string() || a->ordered_object() != nullptr);
};
O chat_turn(const V& v) {
    const auto* m = v.ordered_object();
    const auto* rf = g(v, "role");
    const auto sp = (rf != nullptr) ? rf->string() : std::nullopt;
    if (!sp)
        throw ReqErr("Expected a message with a string role");
    S role(*sp);
    for (auto& c : role)
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
    chk(*sp == "user" || in(role,
                            {
                                "system",
                                "assistant",
                                "tool",
                                "function",
                                "root",
                                "developer",
                                "latest_reminder",
                            }),
        "Invalid message role");
    O turn{{"role", role}, {"content", chat_content(supplied(*m, "content"), role)}};
    if (role == "user")
        return turn;
    for (const auto* k : {"name", "tool_call_id", "reasoning_content"})
        if (const auto* f = supplied(*m, k); (f != nullptr) && !f->string())
            bad((S("Expected string ") + k).c_str());
    if (const auto* ph = supplied(*m, "phase"))
        chk(in(ph->string(), {"commentary", "final_answer"}), "Invalid message phase");
    if (const auto* px = supplied(*m, "prefix"))
        bopt(px, "prefix");
    if (const auto* r = supplied(*m, "reasoning_content"))
        turn.emplace_back("reasoning_content", *r);
    if (const auto* cs = supplied(*m, "tool_calls")) {
        const auto* a = cs->array();
        chk(a != nullptr, "Expected an array of tool calls");
        for (const auto& c : *a)
            chk(valid_call(c, role == "assistant"),
                "Invalid function tool call in message history");
        turn.emplace_back("tool_calls", *cs);
    }
    if (const auto* ts = supplied(*m, "tools")) {
        chk(ts->array() != nullptr, "Expected an array of message tools");
        if (!ts->array()->empty())
            turn.emplace_back("tools", *ts);
    }
    return turn;
}
O normalize_tool_fn(const O& src, const V* d) {
    O fn;
    for (const auto& [k, fv] : src) {
        if (k == "name" || k == "description" || k == "parameters") {
            chk(k != "description" || fv.is_null() || fv.string(),
                "Expected string function description");
            fn.emplace_back(k, fv);
        } else if (k == "strict" || k == "defer_loading") {
            if (!fv.is_null())
                fn.emplace_back(k, bopt(&fv, k));
            else if (k == "defer_loading" && (d != nullptr))
                fn.emplace_back(k, bopt(d, k));
        }
    }
    for (const auto* k : {"description", "parameters"})
        if (g(fn, k) == nullptr)
            fn.emplace_back(k, V{});
    if ((d != nullptr) && (g(fn, "defer_loading") == nullptr))
        fn.emplace_back("defer_loading", bopt(d, "defer_loading"));
    return fn;
}
A tokenize_tools(const V* v) {
    if (v == nullptr)
        return {};
    const auto* ts = v->array();
    chk(ts != nullptr, "Expected an array of tools");
    A out;
    for (const auto& t : *ts) {
        const auto* w = t.ordered_object();
        const auto* ty = (w != nullptr) ? g(*w, "type") : nullptr;
        const auto* n = fn_name(w);
        chk((w != nullptr) && (n != nullptr) && n->string() && ((ty == nullptr) || ty->string()),
            "Expected a tool with a string function name and type");
        const auto* d = supplied(*w, "defer_loading");
        O f{
            {"type", (ty != nullptr) ? *ty : V("function")},
            {"function", normalize_tool_fn(*obj(*w, "function"), d)},
        };
        if (d != nullptr)
            f.emplace_back("defer_loading", bopt(d, "defer_loading"));
        out.emplace_back(std::move(f));
    }
    return out;
}
ChatTools select_tools(A tools, const V* ch) {
    ChatTools sel;
    chka((ch == nullptr) || ch->string() != "required" || !tools.empty(),
         "Tools cannot be empty if tool choice is set to required.");
    std::optional<S> want;
    if ((ch != nullptr) && (ch->ordered_object() != nullptr)) {
        chka(!tools.empty(), "Tools cannot be empty if tool choice is set to a specific tool.");
        const auto* n = fn_name(ch->ordered_object());
        const auto req = (n != nullptr) ? n->string() : std::nullopt;
        const auto it = std::ranges::find_if(
            tools, [&](const auto& t) { return fn_name(t.ordered_object())->string() == req; });
        if (it == tools.end())
            throw IA("Tool '" + S(req.value_or("None")) + "' not found in tools list.");
        want = S(fn_name(it->ordered_object())->string().value_or(""));
    }
    for (std::size_t i = 0; i < tools.size(); ++i)
        for (auto& [k, fn] : *tools[i].ordered_object())
            if (k == "function")
                for (auto& [fk, fv] : *fn.ordered_object())
                    if (fk == "parameters" && !fv.is_null())
                        fv = normalize_tokenization_tool_schema(fv, i);
    if ((ch != nullptr) && ch->string() == "none")
        return sel;
    if (want)
        std::erase_if(
            tools, [&](const auto& t) { return fn_name(t.ordered_object())->string() != *want; });
    return sel.tools = std::move(tools), sel;
}
constexpr auto norm_hist = [](O& turn) {
    const auto it =
        std::ranges::find_if(turn, [](const auto& f) { return f.first == "tool_calls"; });
    if (it == turn.end() || it->second.is_null())
        return;
    A calls;
    for (const auto& c : *it->second.array()) {
        const auto& fn = *obj(*c.ordered_object(), "function");
        const auto* a = supplied(fn, "arguments");
        V args;
        if (a && !a->string()) {
            args = *a;
        } else if (a) {
            try {
                args = parse_chat_arguments(*a->string(), tool_history_json);
            } catch (const json::ParseError&) {
                throw IA("Assistant tool call function.arguments must be valid JSON.");
            } catch (const IA&) {
                throw IA("Assistant tool call function.arguments must be a JSON object.");
            }
        }
        calls.emplace_back(O{{"name", *g(fn, "name")}, {"arguments", std::move(args)}});
    }
    it->second = std::move(calls);
};
std::optional<V> parse_eff(const V* v, bool abool) {
    if (v == nullptr)
        return std::nullopt;
    auto num = abool && v->boolean() == false ? std::optional(0.0) : v->number();
    if (const auto s = v->string()) {
        if (in(s, {"none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"}))
            return *v;
        if (const auto f = s->find_first_not_of(" \t\r\n\f\v"); f != Sv::npos) {
            auto n = s->substr(f, s->find_last_not_of(" \t\r\n\f\v") - f + 1);
            if (n.front() == '+')
                n.remove_prefix(1);
            double p = 0;
            if (const auto r = std::from_chars(n.data(), n.data() + n.size(), p);
                r.ec == std::errc{} && r.ptr == n.data() + n.size())
                num = p;
        }
    }
    return num && *num >= 0 && *num <= 0.99 ? std::optional(V(*num)) : std::nullopt;
}
std::optional<V> resolved_eff(const O& body) {
    auto eff = parse_eff(supplied(body, "reasoning_effort"), true);
    for (const auto* k : {"reasoning", "thinking"}) {
        const auto* cfg = obj(body, k);
        const auto* n = (cfg != nullptr) ? supplied(*cfg, "effort") : nullptr;
        if ((cfg != nullptr) && (n == nullptr) && Sv(k) == "reasoning")
            n = supplied(*cfg, "reasoning_effort");
        if (n != nullptr) {
            eff = parse_eff(n, false);
            if (!eff)
                throw IA(S("Invalid ") + k + " effort.");
        }
    }
    return eff;
}
constexpr auto eff_label = [](const V& v) -> S {
    if (const auto s = v.string())
        return S(*s);
    if (v.is_null())
        return "None";
    if (const auto b = v.boolean())
        return *b ? "True" : "False";
    if (const auto n = v.number()) {
        char buf[32];
        if (const auto r = std::to_chars(buf, buf + sizeof(buf), *n); r.ec == std::errc{}) {
            S const s(buf, r.ptr);
            return !v.signed_integer() && !v.unsigned_integer() && s.find_first_of(".e") == S::npos
                       ? s + ".0"
                       : s;
        }
    }
    return "value";
};
O tmpl_opts(const O& kw, const O* tcfg, const std::optional<V>& effort, bool gen) {
    chka((g(kw, "add_generation_prompt") == nullptr) && (g(kw, "tools") == nullptr),
         "Duplicate chat template arguments");
    for (const auto* a : {"tokenize", "return_dict", "conversation"})
        if (g(kw, a) != nullptr)
            throw IA("transformers.tokenization_utils_base.PreTrainedTokenizerBase."
                     "apply_chat_template() got multiple values for " +
                     S(Sv(a) == "conversation" ? "" : "keyword ") + "argument '" + a + "'");
    chka(g(kw, "messages") == nullptr,
         "jinja2.environment.Template.render() got multiple values for keyword "
         "argument 'messages'");
    if (const auto* m = g(kw, "return_assistant_tokens_mask"))
        chka(!chat_truthy(*m), "`return_assistant_tokens_mask=True` requires `return_dict=True` "
                               "and `tokenize=True`");
    const auto* th = g(kw, "enable_thinking");
    const auto* pr = g(kw, "preserve_thinking");
    const auto* vi = g(kw, "add_vision_id");
    const auto* ty = (tcfg != nullptr) ? supplied(*tcfg, "type") : nullptr;
    bool en = !effort || effort->string() != "none";
    if (th != nullptr)
        en = th->boolean().value_or(true);
    else if (ty != nullptr)
        en = ty->string() != "disabled";
    O opts{
        {"add_generation_prompt", gen},
        {"enable_thinking", en},
        {"preserve_thinking", (pr == nullptr) || pr->boolean() == true},
        {"add_vision_id", (vi != nullptr) && chat_truthy(*vi)},
    };
    if ((th != nullptr) && !th->boolean().has_value()) {
        opts.emplace_back("reasoning_effort", "medium");
    } else if (en) {
        const auto* e = g(kw, "reasoning_effort");
        if ((e == nullptr) && effort)
            e = &*effort;
        if (e != nullptr) {
            if (!in(e->string(), {"xhigh", "medium", "low"}))
                throw IA("Unexpected reasoning effort " + eff_label(*e) +
                         ". Supported types are xhigh (default), medium, and low.");
            opts.emplace_back("reasoning_effort", *e);
        }
    }
    return opts;
}
S tag_last_text(V& val) {
    for (auto* f = &val; f != nullptr;) {
        if (const auto s = f->string()) {
            const S orig(*s);
            return *f = orig + S(kTag) + ' ', orig;
        }
        auto* ps = f->array();
        f = nullptr;
        for (auto i = (ps != nullptr) ? ps->size() : 0; i > 0 && (f == nullptr); --i)
            for (auto& [pk, pv] : *(*ps)[i - 1].ordered_object())
                if (pk == "text")
                    f = &pv;
    }
    throw IA("continue_final_message is set but we could not find any text to continue "
             "in the final message!");
}
std::optional<S> nested_cont(O& last, const O& kw, bool gen) {
    const auto* set = g(kw, "continue_final_message");
    if ((set == nullptr) || !chat_truthy(*set))
        return std::nullopt;
    chka(!gen, "continue_final_message and add_generation_prompt are not compatible. Use "
               "continue_final_message when you want the model to continue the final message, "
               "and add_generation_prompt when you want to add a header that will prompt it "
               "to start a new assistant message instead.");
    const auto req = set->string().value_or("content");
    const auto key = (req == "reasoning" || req == "thinking") ? Sv("reasoning_content") : req;
    for (auto& [nm, val] : last) {
        if (nm != key || val.is_null())
            continue;
        if (key != "content" && key != "reasoning_content")
            throw IA("continue_final_message is set to \"" + S(req) +
                     "\" but this is not an accepted field in the chat_template");
        return tag_last_text(val);
    }
    throw IA("continue_final_message is set but the final message has no \"" + S(req) +
             "\" to continue!");
}
struct ChatTok {
    std::vector<O> turns;
    A tools;
    std::optional<bool> gen;
    bool cont = false;
};
ChatTok read_chat(const O& body, const V& val) {
    const auto* ms = val.array();
    chk(ms != nullptr, "Expected messages to be an array");
    if (const auto* e = supplied(body, "reasoning_effort"))
        chk(parse_eff(e, true).has_value(), "Invalid reasoning_effort");
    const auto* gen = supplied(body, "add_generation_prompt");
    if (const auto* kw = supplied(body, "chat_template_kwargs"))
        chk(kw->ordered_object() != nullptr, "Expected a chat_template_kwargs object");
    if (const auto* c = supplied(body, "tool_choice");
        (c != nullptr) && !in(c->string(), {"auto", "none", "required"})) {
        const auto* o = c->ordered_object();
        const auto* t = (o != nullptr) ? g(*o, "type") : nullptr;
        const auto* n = fn_name(o);
        chk((o != nullptr) && (obj(*o, "function") != nullptr) &&
                ((t == nullptr) || t->string() == "function") &&
                ((n == nullptr) || n->is_null() || n->string()),
            "Invalid tool_choice");
    }
    ChatTok c({}, tokenize_tools(supplied(body, "tools")),
              (gen != nullptr) ? std::optional(bopt(gen, "add_generation_prompt")) : std::nullopt,
              bopt(g(body, "continue_final_message"), "continue_final_message", false));
    c.turns.reserve(ms->size());
    for (const auto& m : *ms)
        c.turns.push_back(chat_turn(m));
    return c;
}
void apply_chat_overrides(O& opts, const O& body) {
    for (auto& [k, v] : opts)
        if (k == "enable_thinking" || k == "preserve_thinking")
            if (const auto* ov = g(body, k); (ov != nullptr) && ov->boolean().has_value())
                v = *ov;
}
void strip_continued_tail(S& pr, Sv cont_text) {
    const auto tag = pr.rfind(kTag);
    const auto tr = trim_chat_text(cont_text);
    if (tag == S::npos || pr.find(tr) == S::npos)
        throw IA("continue_final_message is set but the final message does not appear in the "
                 "chat after applying the chat template! This can happen if the chat template "
                 "deletes portions of the final message. Please verify the chat template and "
                 "final message in your chat to ensure they are compatible.Final message to "
                 "continue: " +
                 S(tr) + "\nRendered chat:\n" + pr);
    const bool keep = tag + kTag.size() < pr.size() && pr[tag + kTag.size()] == ' ';
    if (pr.resize(tag); !keep) {
        const auto r = trim_chat_text(pr);
        pr.resize(r.empty() ? 0 : r.data() - pr.data() + r.size());
    }
}
Ids render_chat(const Tokenizer& tok, const O& body, ChatTok& chat, const O& kw,
                const std::optional<V>& eff, const ChatTools& tools, bool nat = false) {
    constexpr auto kEmpty =
        "Cannot apply chat template to an empty conversation. Provide at least one message.";
    chka(!chat.turns.empty(), kEmpty);
    S pfx;
    for (auto& t : chat.turns) {
        chka(g(t, "tools") == nullptr, "Chat tokenization does not support message-level tools.");
        if (g(t, "role")->string() == "assistant")
            norm_hist(t);
    }
    if (auto& last = chat.turns.back();
        (!chat.gen || chat.cont) && g(last, "role")->string() == "assistant")
        if (const auto txt = g(last, "content")->string()) {
            if (chat.cont)
                pfx = *txt, chat.turns.pop_back();
            else
                last = {{"role", "user"}, {"content", S(*txt)}};
        }
    chka(!chat.turns.empty(), kEmpty);
    const bool gen = chat.gen.value_or(true);
    auto opts = tmpl_opts(kw, obj(body, "thinking"), eff, gen);
    const auto cont = nested_cont(chat.turns.back(), kw, gen);
    const ChatTemplate ren(tok);
    const auto* lp = g(body, "logprobs");
    const bool non_t = std::ranges::any_of(chat.turns, [](const auto& t) {
        const auto* ps = g(t, "content")->array();
        return ps && std::ranges::any_of(
                         *ps, [](const auto& p) { return g(p, "type")->string() != "text"; });
    });
    const auto inp = nat && gen && !chat.cont && !cont && tools.tools.empty() && !non_t
                         ? ren.text_chat_input(body, (lp != nullptr) && lp->boolean() == true)
                         : ChatInput::http;
    if (inp != ChatInput::http)
        apply_chat_overrides(opts, body);
    A msgs;
    for (auto& t : chat.turns)
        chka(!in(g(t, "role")->string(), {"root", "developer"}), "Unexpected message role."),
            msgs.emplace_back(std::move(t));
    opts.emplace_back("messages", std::move(msgs));
    std::vector<std::size_t> bnd;
    auto pr = ren.render(opts, inp, &tools, &bnd);
    if (cont)
        strip_continued_tail(pr, *cont);
    auto ids = tok.encode(pr, bnd);
    if (!pfx.empty()) {
        const auto tail = tok.encode(pfx);
        ids.insert(ids.end(), tail.begin(), tail.end());
    }
    return ids;
}
Ids tok_ds_chat(const Tokenizer& tok, const O& body) {
    chka(supplied(body, "input_ids") == nullptr, "Chat tokenization does not support input_ids.");
    validate_chat_generation(body, tok);
    const ChatTemplate ren(tok);
    const auto med = parse_chat_media(body, tok.profile().has_image_understanding != 0, tok);
    const auto req = ren.normalize(med ? med->chat : body);
    const auto tools = ren.select_tools(req);
    std::vector<std::size_t> bnd;
    std::vector<SglangModelLiteralV1> lits;
    auto ids =
        tok.encode(ren.render(req, ChatInput::http, &tools, &bnd, nullptr, &lits), bnd, lits);
    if (med) {
        MediaPrompt mp{{ids.begin(), ids.end()}, {}};
        const auto exp = expand_chat_media(mp, med->parts, tok);
        return {exp.begin(), exp.end()};
    }
    return chka(std::ranges::find(ids, deepseek_v41::image_token_id) == ids.end(),
                "Image placeholders require inline image inputs"),
           ids;
}
Ids tok_std_chat(const Tokenizer& tok, const O& body, ChatTok& chat) {
    if (const auto* s = g(body, "stream"))
        chka(s->boolean() == false || s->string() == "0" || s->number() == 0,
             "stream must be a boolean");
    const auto eff = resolved_eff(body);
    chka(!chat.turns.empty(), "Messages cannot be empty.");
    validate_chat_generation(body, tok);
    const O defs;
    const auto* kw = obj(body, "chat_template_kwargs");
    chka(g((kw != nullptr) ? *kw : defs, "chat_template") == nullptr,
         "Request-supplied chat_template is not supported by this server.");
    const auto tools = select_tools(std::move(chat.tools), supplied(body, "tool_choice"));
    chka(!(chat.cont && chat.gen == false),
         "continue_final_message needs add_generation_prompt to open the assistant turn.");
    chka(supplied(body, "input_ids") == nullptr, "Chat tokenization does not support input_ids.");
    return render_chat(tok, body, chat, (kw != nullptr) ? *kw : defs, eff, tools, true);
}
void append_prompt_list(const Tokenizer& tok, const A& txts, S& out, S& cnt) {
    out += '[', cnt += '[';
    for (const auto& it : txts) {
        if (&it != &txts.front())
            out += ',', cnt += ',';
        const auto ids = tok.encode(it.string().value_or(""));
        append_ids(out, ids), cnt += std::to_string(ids.size());
    }
    out += ']', cnt += ']';
}
int tokenize(const Reply& rep, const Tokenizer& tok, const O& body) {
    const auto* pr = supplied(body, "prompt");
    const auto* ms = supplied(body, "messages");
    chk((pr == nullptr) != (ms == nullptr),
        "Exactly one of 'prompt' or 'messages' must be provided.");
    const auto txt = (pr != nullptr) ? pr->string() : std::nullopt;
    const auto* txts = (pr != nullptr) ? pr->array() : nullptr;
    chk((pr == nullptr) || txt ||
            ((txts != nullptr) &&
             std::ranges::all_of(*txts, [](const auto& v) { return v.string().has_value(); })),
        "Expected prompt to be a string or an array of strings");
    bopt(g(body, "add_special_tokens"), "add_special_tokens");
    const bool ds = (ms != nullptr) && view(tok.profile().tool_call_parser) == "deepseek_v41";
    auto chat = (ms != nullptr) && !ds ? std::optional(read_chat(body, *ms)) : std::nullopt;
    if (const auto* s = g(body, "stream"); (s != nullptr) && chat_truthy(*s))
        return rep.err("501 Not Implemented", "NotImplementedError",
                       "OpenAIServingTokenize does not support streaming requests");
    S out = R"({"tokens":)";
    S cnt;
    if (txts != nullptr) {
        append_prompt_list(tok, *txts, out, cnt);
    } else {
        Ids ids;
        if (chat || ds) {
            try {
                ids = ds ? tok_ds_chat(tok, body) : tok_std_chat(tok, body, *chat);
            } catch (const IA& e) {
                return rep.err(kBad, "BadRequestError", e.what());
            }
        } else {
            ids = tok.encode(txt.value_or(""));
        }
        append_ids(out, ids), cnt = std::to_string(ids.size());
    }
    return rep.json("200 OK", out + R"(,"count":)" + cnt + R"(,"max_model_len":)" +
                                  std::to_string(tok.context_limit()) + '}');
}
S scan_decimal_text(Sv s) {
    const auto num = detail::scan_integer_text(s);
    if (!num || num->digit_count > 4300)
        throw ReqErr("Expected input_ids to be an array of integers");
    if (num->digit_count == 0)
        return "0";
    S d;
    d.reserve(num->digit_count + static_cast<std::size_t>(num->negative));
    if (num->negative)
        d += '-';
    for (const char c : num->significant)
        if (c != '_')
            d += c;
    return d;
}
TokenId checked_id(const V& v, std::optional<S>& inv, TokenId vocab) {
    if (const auto u = v.unsigned_integer(); u && *u < vocab)
        return static_cast<TokenId>(*u);
    if (const auto b = v.boolean())
        return static_cast<TokenId>(*b);
    S d;
    if (const auto i = v.signed_integer()) {
        d = std::to_string(*i);
    } else if (const auto u = v.unsigned_integer()) {
        d = std::to_string(*u);
    } else if (const auto* w = v.wide_integer()) {
        d = w->digits;
    } else if (const auto s = v.string()) {
        d = scan_decimal_text(*s);
    } else if (const auto n = v.number();
               n && std::trunc(*n) == *n && *n > -0x1p63 && *n < 0x1p63) {
        const auto i = static_cast<std::int64_t>(*n);
        if (i >= 0 && static_cast<std::uint64_t>(i) < vocab)
            return static_cast<TokenId>(i);
        d = std::to_string(i);
    } else {
        bad_ids();
    }
    TokenId id = 0;
    if (const auto r = std::from_chars(d.data(), d.data() + d.size(), id);
        r.ec == std::errc{} && r.ptr == d.data() + d.size() && id < vocab)
        return id;
    if (!inv)
        inv = std::move(d);
    return 0;
}
int detokenize(const Reply& rep, const Tokenizer& tok, const json::Object& body) {
    const auto* ts = json::get(body, "tokens");
    const auto* vs = (ts != nullptr) ? ts->array() : nullptr;
    if (vs == nullptr)
        bad_ids();
    const bool skip = bopt(json::get(body, "skip_special_tokens"), "skip_special_tokens");
    if (vs->empty())
        return rep.json("200 OK", R"({"text":""})");
    const bool nest = vs->front().array() != nullptr;
    std::optional<S> inv;
    const auto vocab = tok.vocab_size();
    std::vector<Ids> items;
    auto const rd = [&](const A& a) {
        Ids ids;
        ids.reserve(a.size());
        for (const auto& x : a)
            ids.push_back(checked_id(x, inv, vocab));
        return ids;
    };
    if (nest) {
        items.reserve(vs->size());
        for (const auto& x : *vs)
            (x.array() != nullptr) ? items.push_back(rd(*x.array())) : bad_ids();
    } else {
        items.push_back(rd(*vs));
    }
    if (inv)
        return rep.err(kBad, "BadRequestError",
                       "Invalid input: token id " + *inv +
                           " is out of vocabulary; valid range is [0, " + std::to_string(vocab) +
                           ").");
    S out = nest ? R"({"text":[)" : R"({"text":)";
    for (const auto& ids : items) {
        if (&ids != &items.front())
            out += ',';
        Utf8Stream u8;
        S t;
        for (const auto id : ids)
            t += u8.push(tok.piece(id, skip));
        json::append_quoted(out, t + u8.finish());
    }
    return rep.json("200 OK", out + (nest ? "]}" : "}"));
}
int respond_native(const Reply& rep, const Tokenizer& tok, bool enc, Sv body) {
    try {
        if (enc) {
            V val;
            try {
                val = json::parse(body, json::ordered);
            } catch (const json::NumberRangeError&) {
                val = json::parse(body, kChatJson);
                const auto* o = val.ordered_object();
                if ((o == nullptr) || (supplied(*o, "messages") == nullptr) ||
                    (supplied(*o, "prompt") != nullptr))
                    throw;
            }
            const auto* o = val.ordered_object();
            chk(o != nullptr, "Expected a JSON request object");
            if (const auto* m = g(*o, "model"))
                chk(m->string().has_value(), "model must be a string");
            return tokenize(rep, tok, *o);
        }
        const auto val = json::parse(body, completion_json);
        const auto* o = val.object();
        chk(o != nullptr, "Expected a JSON request object");
        if (const auto* m = json::get(*o, "model"))
            chk(m->string().has_value(), "model must be a string");
        return detokenize(rep, tok, *o);
    } catch (const ReqErr& e) {
        return rep.err(kBad, "Bad Request", e.what());
    } catch (const json::ParseError&) {
        return rep.err(kBad, "Bad Request", "Invalid JSON request body");
    } catch (const std::exception& e) {
        return std::cerr << "Tokenization request failed: " << e.what() << '\n',
               rep.err("500 Internal Server Error", "InternalServerError",
                       "Checkpoint tokenization failed");
    }
}
int anthropic_count(const Reply& rep, const Tokenizer& tok, Sv body) {
    try {
        chka(!body.empty(), "Field required");
        const auto conv = anthropic_count_chat(json::parse(body, python_request_json),
                                               tok.profile().reasoning_enabled != 0);
        ChatTok chat;
        chat.turns.reserve(conv.messages.size());
        for (const auto& m : conv.messages)
            chat.turns.push_back(chat_turn(m));
        const auto ids =
            render_chat(tok, conv.options, chat, *obj(conv.options, "chat_template_kwargs"),
                        resolved_eff(conv.options), conv.tools);
        return rep.json("200 OK", "{\"input_tokens\":" + std::to_string(ids.size()) + '}');
    } catch (const ReqErr& e) {
        return rep.err(kBad, "invalid_request_error", e.what());
    } catch (const json::ParseError&) {
        return rep.err(kBad, "invalid_request_error", "Invalid JSON request body");
    } catch (const IA& e) {
        return rep.err(kBad, "invalid_request_error", e.what());
    } catch (const std::exception& e) {
        return std::cerr << "Anthropic token count failed: " << e.what() << '\n',
               rep.err("500 Internal Server Error", "api_error", "Internal server error");
    }
}
constexpr auto fail = [](SglangErrorV1* err, Sv msg) noexcept {
    if (err) {
        const auto n = std::min(msg.size(), sizeof(err->message) - 1);
        std::memcpy(err->message, msg.data(), n), err->message[n] = '\0';
    }
    return 1;
};
constexpr auto model_inst = [](const void* ctx) noexcept -> const void* {
    const auto& tok = *static_cast<const Tokenizer*>(ctx);
    return tok.api().instance_identity ? tok.api().instance_identity(tok.context()) : nullptr;
};
int handle_route(const void* ctx, int32_t route, SglangStringV1 body, SglangTokenizationSinkV1 sink,
                 void* sctx) noexcept {
    if ((ctx == nullptr) || (sink == nullptr) || ((body.data == nullptr) && body.size != 0))
        return 1;
    const auto& tok = *static_cast<const Tokenizer*>(ctx);
    const Reply rep{
        [sink, sctx](Sv st, Sv b, Sv ty, Sv m) { return send_r(sink, sctx, st, b, ty, m); },
    };
    try {
        if (route == SGLANG_API_TOKENIZE || route == SGLANG_API_DETOKENIZE)
            return respond_native(rep, tok, route == SGLANG_API_TOKENIZE, view(body));
        if (route == SGLANG_API_ANTHROPIC_COUNT)
            return anthropic_count(rep, tok, view(body));
        return 1;
    } catch (...) {
        return 1;
    }
}
constexpr SglangApiTokenizationV1 kApi(sizeof(SglangApiTokenizationV1), model_inst, handle_route);
constexpr SglangCapabilitySpecV1 kCaps[]{
    {SGLANG_API_TOKENIZATION_CAPABILITY, SGLANG_API_TOKENIZATION_VERSION},
};
constexpr SglangDependencyV1 kDeps[]{{SGLANG_MODEL_CAPABILITY, "^1.0.0"}};
constexpr SglangPluginV1 kPlugin(
    SGLANG_PLUGIN_ABI_V1, sizeof(SglangPluginV1), "api-tokenization", "1.0.0", kCaps,
    std::size(kCaps), kDeps, std::size(kDeps),
    [](const SglangHostV1* h, [[maybe_unused]] const SglangPluginArgsV1* a, void** inst,
       SglangErrorV1* err) noexcept {
        *inst = nullptr;
        try {
            SglangCapabilityV1 model{};
            if (h->resolve(h->context, SGLANG_MODEL_CAPABILITY, &model, err) != 0)
                return 1;
            auto tok = std::make_unique<Tokenizer>(model);
            chka(model_inst(tok.get()) != nullptr, "Missing tokenization model instance identity");
            return *inst = tok.release(), 0;
        } catch (const std::exception& e) {
            return fail(err, e.what());
        } catch (...) {
            return fail(err, "Unknown tokenization error");
        }
    },
    [](void* inst, SglangErrorV1* err) noexcept {
        return inst ? (delete static_cast<Tokenizer*>(inst), 0)
                    : fail(err, "Missing tokenization instance");
    },
    [](void* inst, const char* name, SglangCapabilityV1* cap, SglangErrorV1* err) noexcept {
        if (Sv(name) == SGLANG_API_TOKENIZATION_CAPABILITY)
            return *cap = {&kApi, inst}, 0;
        return fail(err, "Unknown tokenization capability");
    },
    nullptr, nullptr);
}
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::server::kPlugin;
}
