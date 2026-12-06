#include "sglang/server/endpoints.h"
#include "sglang/server/json_options.h"
#include "sglang/server/tokenization_validation.h"
#include "sglang/utf8.h"
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <iterator>
#include <regex>

namespace sglang::server {
namespace {
using Cl = std::chrono::steady_clock;
using RidVec = Vec<std::unique_ptr<BatchRequestId>>;
using Lk = std::scoped_lock<std::mutex>;
using json::get;
using request_validation::invalid;
using request_validation::optional_bool;
using std::ranges::all_of;
using std::ranges::any_of;
constexpr Sz kMaxSess = 256, kMaxSessTok = Sz{4} * 1024 * 1024, kMaxL = decoder_batch_max_lanes;
constexpr auto jk = [](auto&&... a) { return j_kv({JVal(std::forward<decltype(a)>(a))...}); };
constexpr auto R = [](Sv s) { return RawJson(s); };
constexpr auto cat = [](Str& s, const auto&... a) { (s.append(a), ...); };
constexpr auto ts = [](auto v) { return std::to_string(v); };
constexpr auto has_v = [](const Val* v) { return v != nullptr && !v->is_null(); };
constexpr auto chk_p = [](auto* p, const char* m) -> auto& {
    if (p == nullptr)
        fail(kBad, m);
    return *p;
};
constexpr auto inv_p = [](auto* p, Sv k, Sv m) -> auto& {
    return p == nullptr ? invalid(k, m) : (void)0, *p;
};
constexpr auto s_err = [](const Socket& c, Sv st, Sv m) {
    return wjson(c, st, st == kUnp ? jk("detail", m) : jk("error", R(jk("message", m))));
};
constexpr auto renv = [](const char* k, Sv fb) {
    const auto* v = std::getenv(k);
    return v != nullptr ? Sv(v) : fb;
};
constexpr auto tail = [](Sv m) {
    return m.rfind('/') == Sv::npos ? m : m.substr(m.rfind('/') + 1);
};
constexpr auto salt = [](Sv p) {
    return p.find_last_not_of('/') == Sv::npos ? Sv{} : p.substr(0, p.find_last_not_of('/') + 1);
};
constexpr auto add_lp = [](Str& o, int id, Opt<float> v, const Tokenizer* t) {
    o += '[', v ? append_score(o, *v) : (void)(o += "null"), cat(o, ",", ts(id), ",");
    t != nullptr ? json::append_quoted(o, repair_utf8(t->piece(id, false))) : (void)(o += "null");
    o += ']';
};
void add_rows(Str& o, const DecoderPromptLogprobs& sc, const Tokenizer* t, bool top,
              Opt<int> fst = kNo) {
    o += '[';
    if (fst)
        top ? (void)(o += "null") : add_lp(o, *fst, kNo, t);
    for (Sz i = 0; i < sc.size(); ++i) {
        const auto& r = *sc[i];
        o += (fst || i > 0) ? "," : "";
        if (!top) {
            add_lp(o, r.selected.token_id, r.selected.value, t);
            continue;
        }
        o += '[';
        for (Sz k = 0; k < r.alternatives.size(); ++k)
            o += k > 0 ? "," : "",
                add_lp(o, r.alternatives[k].token_id, r.alternatives[k].value, t);
        o += ']';
    }
    o += ']';
}
Str finish_json(const BatchPrompt& q, const DecoderResult& r, bool term) {
    if (!term)
        return "null";
    if (r.finish_reason == DecoderFinishReason::aborted)
        return q.request_id->aborted_waiting()
                   ? R"({"type":"abort","message":"Abort in waiting queue"})"
                   : R"({"type":"abort","message":"Aborted","status_code":null,"err_type":null})";
    const Sv ty = completion_reason(q.options, r, r.matched_text_stop.has_value(), true,
                                    q.model_constraint != nullptr);
    const auto mat = r.matched_text_stop
                         ? JVal(q.text_stops->stops.patterns[*r.matched_text_stop].text)
                         : JVal(r.output_token_ids.back());
    return ty != "stop" ? jk("type", ty, "length", r.output_token_ids.size())
                        : jk("type", ty, "matched", mat);
}
struct GenResp {
    const BatchPrompt* q;
    const Tokenizer* t;
    Utf8Stream u8;
    Opt<TextStopBuffer> sb;
    Sz dec = 0;
    Str txt;
    GenResp(const BatchPrompt& q0, const Tokenizer& t0) : q(&q0), t(&t0) {
        if (q->text_stops != nullptr)
            sb.emplace(q->text_stops->stops);
    }
    Sv decode(const DecoderResult& r, bool term) {
        for (const auto& ids = r.output_token_ids; dec < ids.size();) {
            const int id = ids[dec++];
            const bool kp = q->no_stop_trim || !q->options.stops_at(id);
            if (!sb && kp)
                txt += u8.push(t->piece(id, q->skip_special_tokens));
            else if (sb && (r.matched_text_stop || kp))
                sb->push(u8.push(t->piece(id, q->skip_special_tokens)));
        }
        if (sb)
            txt += (term ? sb->push(u8.finish()) : (void)0,
                    sb->take(term, r.matched_text_stop, q->no_stop_trim));
        return term ? (txt += u8.finish()) : txt;
    }
    Str frame(Opt<Sz> idx, const DecoderResult& r, bool term) {
        decode(r, term);
        const auto& ids = r.output_token_ids;
        Str ij;
        append_ids(ij, ids.data(), ids.size());
        auto m = jk("id", q->request_id->value, "prompt_tokens", q->prompt.size(),
                    "completion_tokens", ids.size(), "finish_reason", R(finish_json(*q, r, term)),
                    "cached_tokens", r.cached_prompt_tokens);
        if (r.mtp_rounds > 0)
            m.pop_back(), cat(m, R"(,"mtp_drafted_tokens":)", ts(r.mtp_drafted_tokens),
                              R"(,"mtp_accepted_tokens":)", ts(r.mtp_accepted_tokens),
                              R"(,"mtp_rounds":)", ts(r.mtp_rounds), "}");
        if (const int gtl = q->options.generated_top_logprobs; gtl >= 0) {
            const auto& sc = r.generated_logprobs;
            if (sc.size() != ids.size())
                throw std::runtime_error("Native decoder omitted requested generated logprobs");
            const auto* tx = q->return_text_in_logprobs ? t : nullptr;
            const DecoderPromptLogprobs emp;
            const auto& pl = r.prompt_logprobs ? *r.prompt_logprobs : emp;
            const Opt<int> fst =
                r.prompt_logprobs ? Opt<int>(q->prompt[q->options.prompt_logprob_start]) : kNo;
            m.pop_back(), m += R"(,"input_token_logprobs":)", add_rows(m, pl, tx, false, fst);
            m += R"(,"output_token_logprobs":)", add_rows(m, sc, tx, false);
            cat(m, R"(,"output_token_logprobs_length":)", ts(sc.size()));
            if (gtl > 0)
                m += R"(,"input_top_logprobs":)", add_rows(m, pl, tx, true, fst),
                    m += R"(,"output_top_logprobs":)", add_rows(m, sc, tx, true);
            m += '}';
        }
        return idx ? jk("index", *idx, "text", txt, "output_ids", R(ij), "meta_info", R(m))
                   : jk("text", txt, "output_ids", R(ij), "meta_info", R(m));
    }
};
template <class T> Opt<T> s_fld(const JObj& o, const char* k, Opt<T> (Val::*fn)() const) {
    const auto* f = get(o, k);
    if (!has_v(f))
        return kNo;
    const auto v = std::invoke(fn, *f);
    return req(v.has_value(), Str("Invalid session field: ") + k), v;
}
Opt<I64> s_int(const JObj& o, const char* k) {
    if (const auto* f = get(o, k); has_v(f))
        if (const auto u = f->unsigned_integer())
            return static_cast<I64>(std::min<U64>(*u, std::numeric_limits<I64>::max()));
    return s_fld(o, k, &Val::signed_integer);
}
Vec<Opt<Str>> parse_rids(const GenerateInput& in) {
    Vec<Opt<Str>> ids(in.item_count());
    const auto* rid = get(in.fields, "rid");
    if (!has_v(rid))
        return ids;
    if (const auto v = rid->string()) {
        for (Sz i = 0; i < ids.size(); ++i)
            ids[i] = in.indexed() ? Str(*v) + '_' + ts(i) : Str(*v);
        return ids;
    }
    const auto* ls = rid->array();
    req(in.indexed() && ls != nullptr && ls->size() == in.count,
        "Expected a rid string or one rid string per batch item");
    for (Sz i = 0; i < in.count; ++i)
        ids[i] = Str(need_sv((*ls)[i], "Expected a rid string for every batch item"));
    return ids;
}
constexpr auto parse_n = [](const Val* q) -> Sz {
    const auto* uo = q != nullptr ? q->object() : nullptr;
    const auto* v = uo != nullptr ? get(*uo, "n") : nullptr;
    if (!has_v(v))
        return 1;
    const auto n = need_u64(*v, "Expected an integer sampling_params.n in [1, 32]");
    return req(n > 0 && n <= kMaxL, "Expected an integer sampling_params.n in [1, 32]"),
           static_cast<Sz>(n);
};
GenerateInput parse_generate_input(Sv body) {
    auto p = pjson(body, "Invalid JSON request body", native_generate_json);
    auto& o = chk_p(p.object(), "Expected a JSON object for /generate");
    constexpr Sv ok = "text input_ids sampling_params stream cache_salt rid session_params "
                      "return_logprob logprob_start_len top_logprobs_num return_text_in_logprobs "
                      "data_parallel_rank";
    for (const auto& [k, v] : o)
        req(has_w(ok, k) ||
                (k == "return_routed_experts" && (v.is_null() || v.boolean() == false)) ||
                ((k == "lora_path" || k == "token_ids_logprob") && v.is_null()),
            "Unsupported /generate field: " + k);
    GenerateInput in;
    if (const auto* st = get(o, "stream"); has_v(st))
        in.stream = need_bool(*st, "Expected boolean stream");
    const auto [tx, ids] = std::pair{get(o, "text"), get(o, "input_ids")};
    const bool ht = has_v(tx);
    chk(ht != has_v(ids), kBad, "Provide exactly one of text or input_ids");
    const auto* ls = chk_p(ht ? tx : ids, "Provide exactly one of text or input_ids").array();
    in.data_parallel_rank = parse_data_parallel_rank(o), in.text = ht,
    in.batch = ls != nullptr && (ht || (!ls->empty() && ls->front().array() != nullptr));
    if (in.batch)
        chk(!ls->empty() && ls->size() <= kMaxL, kBad, "Expected 1 to 32 /generate batch items"),
            in.count = ls->size();
    in.fields = std::move(o);
    const auto* sp = get(in.fields, "sampling_params");
    const auto* pl = generate_parameter_list(sp, in.count, false);
    const auto s = parse_n(pl != nullptr ? &pl->front() : sp);
    req(pl == nullptr || all_of(*pl, [&](const auto& it) { return parse_n(&it) == s; }),
        "sampling_params.n must be the same for all batch items");
    req(s <= kMaxL / in.count, "Expanded /generate batch must have at most 32 items");
    if (s > 1)
        for (const auto* k : {"return_logprob", "logprob_start_len", "top_logprobs_num"})
            if (const auto* v = get(in.fields, k); v != nullptr && v->array() != nullptr)
                bad(Str(k) + " must be a scalar when sampling_params.n > 1");
    chk(pl == nullptr || in.indexed(), kBad, "Expected one sampling_params object");
    return in.samples = s, in;
}
struct Path {
    Str lit;
    Opt<std::regex> re;
    explicit Path(Sv p) : lit(p) {
        if (!p.contains('{'))
            return;
        const std::regex pr(R"(\{([a-zA-Z_][a-zA-Z0-9_]*)(?::([a-zA-Z_][a-zA-Z0-9_]*))?\})");
        std::set<Str> nms;
        Str ex;
        Sz off = 0;
        const auto add = [&](Sv t) {
            for (const char ch : t)
                ex += Sv(R"(\.^$|()[]{}*+?)").contains(ch) ? "\\" : "", ex += ch;
        };
        static constexpr std::array<std::pair<Sv, Sv>, 6> kM{
            {
                {"", "[^/]+"},
                {"str", "[^/]+"},
                {"path", ".*"},
                {"int", "[0-9]+"},
                {"float", R"([0-9]+(?:\.[0-9]+)?)"},
                {
                    "uuid",
                    "[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{"
                    "12}",
                },
            },
        };
        for (auto m = std::sregex_iterator(lit.begin(), lit.end(), pr); m != std::sregex_iterator();
             ++m) {
            req(nms.insert((*m)[1].str()).second,
                "Duplicate Ollama route parameter: " + (*m)[1].str());
            const auto pos = static_cast<Sz>(m->position());
            add(p.substr(off, pos - off));
            const auto nm = (*m)[2].str();
            const auto* const it = std::ranges::find(kM, nm, &std::pair<Sv, Sv>::first);
            req(it != kM.end(), "Unknown Ollama route converter: " + nm), ex += it->second,
                off = pos + static_cast<Sz>(m->length());
        }
        if (off != 0)
            add(p.substr(off)), re.emplace(ex);
    }
    bool hit(Sv p) const {
        return re ? std::regex_match(p.begin(), p.end(), *re) : p == lit;
    }
    bool matches(Sv p) const {
        return hit(matchable_route_path(p)) || hit(p);
    }
};
Str ts_now() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto sec = floor<seconds>(now);
    const auto ut = system_clock::to_time_t(sec);
    std::tm utc{};
    std::array<char, 24> d{};
    if (gmtime_r(&ut, &utc) == nullptr ||
        std::strftime(d.data(), d.size(), "%Y-%m-%dT%H:%M:%S", &utc) == 0U)
        throw std::runtime_error("Cannot format the model metadata timestamp");
    auto f = ts(1000 + duration_cast<milliseconds>(now - sec).count());
    return f.front() = '.', Str(d.data()) + f + 'Z';
}
Str show_json(Sv m, Sz ctx) {
    auto fam = tail(m);
    for (const Sv sfx : {"-Instruct", "-Chat", "-Base"})
        if (fam.ends_with(sfx)) {
            fam.remove_suffix(sfx.size());
            break;
        }
    const auto [cs, fk] = std::pair{ts(ctx), Str(fam) + '.'};
    auto mi = jk("general.architecture", fam, "general.name", m, "general.parameter_count", 0);
    mi.pop_back(), cat(mi, ",", qstr(fk + "context_length"), ":", cs);
    for (const auto* k : {"block_count", "embedding_length", "attention.head_count"})
        cat(mi, ",", qstr(fk + k), ":0");
    const auto det =
        jk("parent_model", "", "format", "sglang", "family", fam, "families",
           R("[" + qstr(fam) + "]"), "parameter_size", "unknown", "quantization_level", "");
    return jk("license", "", "modelfile", "FROM " + Str(m) + "\nPARAMETER num_ctx " + cs + "\n",
              "parameters", "num_ctx " + cs, "template", "", "modified_at", ts_now(), "details",
              R(det), "model_info", R(mi + '}'), "capabilities", R(R"(["completion"])"));
}
bool do_show(const Socket& c, const HttpRequest& r, Sz ctx) {
    Str err(r.body.empty() ? "body: Field required"
                           : "Input should be a valid dictionary or object to extract fields from");
    if (!r.body.empty() && r.body_is_json.value_or(false))
        try {
            if (!valid_utf8(r.body))
                throw json::ParseError("Invalid UTF-8 input");
            const auto in = json::parse(
                r.body, {.last_key_wins = true, .float_range = json::FloatRange::allow_underflow});
            if (const auto* o = in.object(); o != nullptr) {
                const auto* m = get(*o, "model");
                if (const auto nm = m != nullptr ? m->string() : kNo; nm.has_value())
                    return wjson(c, kOk, show_json(*nm, ctx));
                err = m != nullptr ? "model: Input should be a valid string"
                                   : "model: Field required";
            } else if (in.is_null()) {
                err = "body: Field required";
            }
        } catch (const json::ParseError& pe) {
            err = "JSON decode error: " + Str(pe.what());
        }
    return wtok(c, ProtocolError(kBad, "Bad Request", err));
}
struct OlReq {
    bool chat = false, stream = true;
    Str prompt;
    Arr messages;
    Obj options;
};
constexpr auto opt_txt = [](const Obj& o, Sv k) -> Sv {
    const auto* v = supplied(o, k);
    if (v == nullptr)
        return {};
    if (const auto s = v->string())
        return *s;
    invalid(k, "Input should be a valid string");
};
constexpr auto req_txt = [](const Obj& o, Sv k) {
    if (!inv_p(get(o, k), k, "Field required").string())
        invalid(k, "Input should be a valid string");
};
constexpr auto ctx_int = [](const Val& v) {
    if (v.boolean() || v.signed_integer() || v.unsigned_integer() || v.wide_integer() != nullptr)
        return true;
    if (const auto s = v.string())
        return detail::scan_integer_text(*s).has_value();
    const auto n = v.number();
    return n && std::isfinite(*n) && std::trunc(*n) == *n && std::abs(*n) < 9223372036854775808.0;
};
constexpr auto chk_imgs = [](const Obj& o) {
    if (const auto* v = supplied(o, "images"); v != nullptr)
        if (const auto* a = v->array();
            a == nullptr || !all_of(*a, [](const Val& i) { return i.string().has_value(); }))
            invalid("images", "Input should be a list of strings");
};
OlReq parse_ol(Sv body, bool chat) {
    auto p = json::parse(body, python_request_json);
    auto& o = inv_p(p.ordered_object(), "body", "Input should be a valid dictionary");
    req_txt(o, "model");
    OlReq r;
    r.chat = chat;
    if (chat) {
        const auto& ms = inv_p(inv_p(get(o, "messages"), "messages", "Field required").array(),
                               "messages", "Input should be a valid list");
        r.messages.reserve(ms.size());
        for (const auto& it : ms) {
            const auto& m =
                inv_p(it.ordered_object(), "messages", "Input should be a valid dictionary");
            req_txt(m, "role"), req_txt(m, "content"), chk_imgs(m),
                r.messages.emplace_back(
                    oo({"role", *get(m, "role"), "content", *get(m, "content")}));
        }
        if (const auto* th = supplied(o, "think");
            th != nullptr && !has_w("low medium high", th->string().value_or("")))
            optional_bool(th, "think");
    } else {
        req_txt(o, "prompt"), opt_txt(o, "suffix"), opt_txt(o, "template"),
            optional_bool(get(o, "raw"), "raw"), optional_bool(supplied(o, "think"), "think"),
            chk_imgs(o);
        if (const auto* v = supplied(o, "context"); v != nullptr)
            if (const auto* a = v->array(); a == nullptr || !all_of(*a, ctx_int))
                invalid("context", "Input should be a list of integers");
        if (const auto sys = opt_txt(o, "system"); !sys.empty())
            cat(r.prompt, sys, "\n\n");
        r.prompt += opt_txt(o, "prompt");
        if (all_of(read_utf8(r.prompt), python_whitespace))
            r.prompt.clear();
    }
    if (const auto* v = supplied(o, "format");
        v != nullptr && v->ordered_object() == nullptr && v->string() != "json")
        invalid("format", "Expected 'json' or a dictionary");
    if (const auto* v = supplied(o, "keep_alive"); v != nullptr && !v->string() && !v->number() &&
                                                   !v->boolean() && v->wide_integer() == nullptr)
        invalid("keep_alive", "Expected a number or a string");
    r.stream = optional_bool(get(o, "stream"), "stream", true);
    for (auto& [k, v] : o)
        if (k == "options" && !v.is_null()) {
            r.options =
                std::move(inv_p(v.ordered_object(), k, "Input should be a valid dictionary"));
            break;
        }
    return r;
}
Str ol_frame(bool chat, Sv text, bool done, Sv m) {
    const auto dr = done ? JVal("stop") : JVal(nullptr);
    return chat ? jk("model", m, "created_at", ts_now(), "message",
                     R(jk("role", "assistant", "content", text, "images", nullptr)), "done", done,
                     "done_reason", dr)
                : jk("model", m, "created_at", ts_now(), "response", text, "done", done,
                     "done_reason", dr);
}
Str ol_result(bool chat, Sv text, Opt<std::array<Sz, 3>> u, Sv m) {
    auto out = ol_frame(chat, text, true, m);
    out.pop_back();
    const auto f = [&](Sz i) { return u ? ts((*u)[i]) : Str("null"); };
    return cat(out, chat ? "" : R"(,"context":null)", R"(,"total_duration":)", f(0),
               R"(,"load_duration":null,"prompt_eval_count":)", f(1),
               R"(,"prompt_eval_duration":null,"eval_count":)", f(2), R"(,"eval_duration":null})"),
           out;
}
Vec<BatchPrompt> build_ol_items(const CompletionTokenizer& tok, OlReq& q, BatchRequestId& id) {
    if (q.chat) {
        for (const auto& m : q.messages)
            req(!has_w("root developer", get(*m.ordered_object(), "role")->string().value_or("")),
                "Unexpected message role.");
        q.prompt = tok.chat_template().render(
            oo({"messages", std::move(q.messages), "add_generation_prompt", true}),
            ChatInput::checkpoint_template);
    }
    if (get(q.options, "seed") != nullptr)
        invalid("seed", "Pinned sampling parameters reject the seed keyword");
    JObj sp{
        {"max_new_tokens", 2048},
    };
    for (const auto* k : {
             "temperature",
             "top_p",
             "top_k",
             "num_predict",
             "stop",
             "presence_penalty",
             "frequency_penalty",
         })
        if (const auto* v = get(q.options, k); v != nullptr) {
            const Sv nm = k;
            const auto b = nm == "stop" ? kNo : v->boolean();
            sp.insert_or_assign(nm == "num_predict" ? "max_new_tokens" : k,
                                b ? Val(static_cast<int>(*b)) : *v);
        }
    if (const auto* t = get(sp, "temperature"); t != nullptr)
        if (const auto n = t->number(); n && 0 <= *n && *n < 1e-6)
            sp.insert_or_assign("temperature", 1), sp.insert_or_assign("top_k", 1);
    const bool bnd = !sp.at("max_new_tokens").is_null();
    if (!bnd)
        sp.insert_or_assign("max_new_tokens", 0);
    GenerateInput in;
    in.text = true, in.fields.emplace("text", std::move(q.prompt)),
    in.fields.emplace("sampling_params", std::move(sp));
    auto items = parse_generate_prompts(in, tok);
    if (!bnd)
        items[0].options.max_new_tokens =
            static_cast<int>(tok.get().context_limit() - items[0].prompt.size());
    return items[0].request_id = &id, items;
}
bool complete_ollama(const Socket& c, const BatchService& svc, Opt<int> slot,
                     const CompletionTokenizer& tok, OlReq& q, BatchRequestId& id) {
    EventStream s(c, EventStream::Format::ndjson);
    if (disconnected(c))
        return false;
    try {
        auto items = build_ol_items(tok, q, id);
        if (q.stream && !s.start())
            return false;
        if (!slot)
            throw(id.finish_abort(), std::runtime_error("Request aborted in waiting queue"));
        const auto [t0, tk] = std::pair{Cl::now(), &tok.get()};
        GenResp dec(items[0], *tk);
        Sz em = 0;
        BatchCallbacks cb([&] { return disconnected(c); }, {}, {}, {});
        if (q.stream)
            cb.on_output = [&](Sz, const DecoderResult& r, bool term) {
                if (r.finish_reason == DecoderFinishReason::aborted)
                    return false;
                if (term)
                    return s.write(ol_frame(q.chat, "", true, tk->model_name()));
                const auto cur = dec.decode(r, false);
                if (dec.sb && dec.sb->pending())
                    return true;
                const auto d = cur.substr(em);
                return em = cur.size(), s.write(ol_frame(q.chat, d, false, tk->model_name()));
            };
        const auto res = svc.generate_batch(*slot, items, cb);
        if (!res)
            return false;
        if (q.stream)
            return s.end();
        const auto& r = res->front();
        completion_reason(items[0].options, r, r.matched_text_stop.has_value(), true,
                          items[0].model_constraint != nullptr);
        const auto ns = static_cast<Sz>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Cl::now() - t0).count());
        return wjson(
            c, kOk,
            ol_result(q.chat, dec.decode(r, true),
                      std::array<Sz, 3>{ns, items[0].prompt.size(), r.output_token_ids.size()},
                      tk->model_name()));
    } catch (const std::exception& e) {
        std::cerr << "Ollama generation failed: " << e.what() << '\n';
        return !s.last_ && !disconnected(c) && wjson(c, kErr, R"({"error":"Internal error"})");
    }
}
}
struct NativeGenerate {
    struct Turn {
        Vec<int> tokens;
        Sz charged = 0;
        bool complete = false;
    };
    struct Session {
        Opt<double> timeout;
        Cl::time_point last_admitted = Cl::now();
        std::map<Str, Turn, std::less<>> turns;
        bool closed = false;
    };
    struct STurn {
        NativeGenerate* st;
        std::shared_ptr<Session> sess;
        Str id;
        Vec<int> history;
        std::shared_ptr<void> guard;
        STurn(NativeGenerate& s, std::shared_ptr<Session> x, Str i)
            : st(&s), sess(std::move(x)), id(std::move(i)) {
        }
        void reserve(const BatchPrompt& q) {
            const Sz chg = q.prompt.size() + static_cast<Sz>(q.options.max_new_tokens);
            const Lk lk(st->smx);
            st->expire();
            req(!sess->closed, "Session closed before turn admission"),
                req(chg <= kMaxSessTok && st->stok <= kMaxSessTok - chg,
                    "Native session token limit exceeded"),
                req(!sess->turns.contains(id), "Duplicate turn rid within session");
            sess->turns.emplace(id, Turn(q.prompt, chg, false)), sess->last_admitted = Cl::now(),
                                                                 st->stok += chg;
            guard = std::shared_ptr<void>(nullptr, [this](const void*) {
                const Lk glk(st->smx);
                if (const auto e = sess->turns.find(id);
                    e != sess->turns.end() && !e->second.complete)
                    st->stok -= e->second.charged, sess->turns.erase(e);
            });
        }
        void finish(const DecoderResult& r) {
            const Lk lk(st->smx);
            if (!sess->closed) {
                auto& t = sess->turns.at(id);
                t.tokens.insert(t.tokens.end(), r.output_token_ids.begin(),
                                r.output_token_ids.end()),
                    t.complete = true;
            }
            guard.reset();
        }
    };
    const BatchService* svc;
    const CompletionTokenizer* tok;
    bool ollama_root;
    std::array<Path, 5> op;
    std::mutex mx, smx;
    std::map<Str, BatchRequestId*, std::less<>> ids;
    U64 next_id = 1;
    std::map<Str, std::shared_ptr<Session>, std::less<>> sessions;
    Sz stok = 0;
    NativeGenerate(const BatchService& s, const CompletionTokenizer& t)
        : svc(&s), tok(&t), ollama_root(std::getenv("SGLANG_OLLAMA_ROOT_ROUTE") != nullptr),
          op{
              Path(renv("SGLANG_OLLAMA_ROOT_ROUTE", "/")),
              Path(renv("SGLANG_OLLAMA_CHAT_ROUTE", "/api/chat")),
              Path(renv("SGLANG_OLLAMA_GENERATE_ROUTE", "/api/generate")),
              Path(renv("SGLANG_OLLAMA_TAGS_ROUTE", "/api/tags")),
              Path(renv("SGLANG_OLLAMA_SHOW_ROUTE", "/api/show")),
          } {
    }
    void close(Session& s) {
        for (const auto& [id, t] : s.turns)
            stok -= t.charged;
        s.turns.clear(), s.closed = true;
    }
    void expire() {
        const auto now = Cl::now();
        for (auto it = sessions.begin(); it != sessions.end();)
            if (auto& s = *it->second;
                s.timeout &&
                std::chrono::duration<double>(now - s.last_admitted).count() > *s.timeout)
                close(s), it = sessions.erase(it);
            else
                ++it;
    }
    std::shared_ptr<RidVec> register_ids(const GenerateInput& in) {
        auto rids = parse_rids(in);
        auto reg = std::shared_ptr<RidVec>(new RidVec(), [this](RidVec* p) {
            {
                const Lk lk(mx);
                for (const auto& it : *p)
                    if (const auto e = ids.find(it->value); e != ids.end() && e->second == it.get())
                        ids.erase(e);
            }
            delete p;
        });
        reg->reserve(rids.size());
        const Lk lk(mx);
        std::set<Str, std::less<>> norm;
        for (auto& rid : rids) {
            Str id;
            if (rid)
                req(!rid->empty() && !ids.contains(*rid) && !norm.contains(*rid),
                    "Duplicate or empty /generate rid"),
                    id = std::move(*rid);
            else
                while (id.empty() || ids.contains(id) || norm.contains(id))
                    id = in.samples > 1 ? random_request_id("") : "gen-" + ts(next_id++);
            auto e = std::make_unique<BatchRequestId>(id);
            norm.insert(std::move(id)), ids.emplace(e->value, e.get()),
                reg->push_back(std::move(e));
        }
        return reg;
    }
    std::shared_ptr<Session> bind_session(const GenerateInput& in) {
        const auto* v = get(in.fields, "session_params");
        if (!has_v(v))
            return nullptr;
        const auto* p = v->object();
        if (p == nullptr || in.indexed())
            fail(kBad, "Expected a session_params object for a single /generate request");
        const auto id = s_fld(*p, "id", &Val::string);
        if (!id)
            fail(kBad, "Expected string session_params.id");
        const Lk lk(smx);
        expire();
        const auto e = sessions.find(*id);
        return chk(e != sessions.end(),
                   "Invalid request: session id " + Str(*id) + " does not exist"),
               e->second;
    }
    std::unique_ptr<STurn> begin_session(const GenerateInput& in, const Str& rid,
                                         std::shared_ptr<Session> sess) {
        const auto& p = *get(in.fields, "session_params")->object();
        const auto [pid, off] =
            std::pair{s_fld(p, "rid", &Val::string), s_int(p, "offset").value_or(0)};
        req(!s_fld(p, "replace_err", &Val::boolean).value_or(false),
            "Unsupported session_params.replace_err");
        auto turn = std::make_unique<STurn>(*this, std::move(sess), rid);
        const Lk lk(smx);
        expire();
        req(!turn->sess->closed, "Session closed before turn admission");
        if (pid) {
            const auto e = turn->sess->turns.find(*pid);
            req(e != turn->sess->turns.end() && e->second.complete,
                "Invalid session_params.rid: parent turn does not exist");
            const auto& tk = e->second.tokens;
            auto n = static_cast<I64>(tk.size());
            if (off > 0)
                n = std::min(n, off);
            else if (off < 0)
                n = std::max<I64>(0, n + off);
            turn->history.assign(tk.begin(), tk.begin() + n);
        }
        return turn;
    }
};
namespace {
bool emit_gen(const Socket& c, const GenerateInput& in, const Vec<BatchPrompt>& items,
              const Vec<DecoderResult>& res, const Tokenizer& tok, NativeGenerate::STurn* turn) {
    if (in.indexed()) {
        Vec<Str> o(items.size());
        for (Sz i = 0; i < items.size(); ++i)
            o[i] = GenResp(items[i], tok).frame(i, res[i], true);
        return wjson(c, kOk, join_raw(o));
    }
    if (disconnected(c))
        return false;
    const auto o = GenResp(items[0], tok).frame({}, res.front(), true);
    if (turn != nullptr)
        turn->finish(res.front());
    return wjson(c, kOk, o);
}
bool abort_gen(EventStream& s, const Socket& c, const GenerateInput& in,
               const Vec<BatchPrompt>& items, const RidVec& rids, const Tokenizer& tok) {
    for (const auto& r : rids)
        r->finish_abort();
    DecoderResult ab{};
    ab.finish_reason = DecoderFinishReason::aborted;
    if (!in.stream)
        return emit_gen(c, in, items, Vec<DecoderResult>(items.size(), ab), tok, nullptr);
    for (Sz i = 0; i < items.size(); ++i)
        if (!s.write(GenResp(items[i], tok).frame(in.indexed() ? Opt<Sz>(i) : kNo, ab, true)))
            return false;
    return s.write("[DONE]") && s.end();
}
bool complete_generate(const Socket& c, const BatchService& svc, Opt<int> slot,
                       const CompletionTokenizer& tok, const GenerateInput& in,
                       Vec<BatchPrompt>& items, const RidVec& rids, NativeGenerate::STurn* turn) {
    EventStream s(c);
    if (disconnected(c))
        return false;
    try {
        for (Sz i = 0; i < items.size(); ++i)
            items[i].request_id = rids[i].get();
        if (in.stream && !s.start())
            return false;
        if (!slot)
            return abort_gen(s, c, in, items, rids, tok.get());
        BatchCallbacks cb([&] { return disconnected(c); }, {}, {}, {});
        Vec<GenResp> gs;
        if (in.stream) {
            gs.reserve(items.size());
            for (const auto& it : items)
                gs.emplace_back(it, tok.get());
            cb.on_output = [&](Sz i, const DecoderResult& r, bool term) {
                return s.write(gs[i].frame(in.indexed() ? Opt<Sz>(i) : kNo, r, term));
            };
        }
        const auto res = svc.generate_batch(*slot, items, cb);
        if (!res)
            return false;
        return in.stream ? (s.write("[DONE]") && s.end())
                         : emit_gen(c, in, items, *res, tok.get(), turn);
    } catch (const std::exception& e) {
        return completion_failure(s, e, CompletionErrorFormat::native_generate), false;
    }
}
}
std::shared_ptr<NativeGenerate> make_native_generate(const BatchService& svc,
                                                     const CompletionTokenizer& tok) {
    return std::make_shared<NativeGenerate>(svc, tok);
}
QueuedGenerate ng_prepare(NativeGenerate& ng, Sv body) {
    auto in = parse_generate_input(body);
    req(in.data_parallel_rank < 0 ||
            view(ng.tok->get().profile().tool_call_parser) == "deepseek_v41",
        "Unsupported /generate field: data_parallel_rank");
    chk(in.data_parallel_rank < ng.svc->config().dp_size, kBad,
        "data_parallel_rank must identify a configured rank");
    auto sess = ng.bind_session(in);
    const auto reg = ng.register_ids(in);
    return QueuedGenerate(
        [st = &ng, in = std::move(in), sess = std::move(sess), reg](const Socket& c,
                                                                    Opt<int> slot) {
            if (disconnected(c))
                return;
            auto turn = sess ? st->begin_session(in, reg->front()->value, sess) : nullptr;
            auto items = parse_generate_prompts(in, *st->tok, turn ? &turn->history : nullptr);
            if (turn && slot)
                turn->reserve(items.front());
            complete_generate(c, *st->svc, slot, *st->tok, in, items, *reg, turn.get());
        },
        [reg] { return all_of(*reg, [](const auto& it) { return it->aborted_waiting(); }); });
}
void ng_abort(NativeGenerate& ng, const Socket& c, Sv body) {
    const auto in = pjson(body, "Expected a JSON object for /abort_request", json::ParseOptions{});
    const auto& o = need_obj(in, "Expected a JSON object for /abort_request");
    const auto [rid, all] = std::pair{get(o, "rid"), get(o, "abort_all")};
    const auto nm = rid != nullptr ? rid->string() : kNo;
    const auto aa = all != nullptr ? all->boolean() : Opt<bool>(false);
    req((!has_v(rid) || nm.has_value()) && aa.has_value(),
        "Expected an optional rid string and an abort_all boolean");
    bool chg = false;
    {
        const Lk lk(ng.mx);
        const auto pfx = nm.value_or("");
        if (aa.value_or(false)) {
            for (const auto& [id, r] : ng.ids)
                chg = r->abort() || chg;
        } else if (const auto ex = pfx.empty() ? ng.ids.end() : ng.ids.find(pfx);
                   ex != ng.ids.end() && ex->second->abort()) {
            chg = true;
            for (auto it = std::next(ex); it != ng.ids.end() && Sv(it->first).starts_with(pfx);
                 ++it)
                it->second->abort(true);
        }
    }
    if (chg)
        ng.svc->notify_abort();
    wjson(c, kOk, "");
}
namespace {
bool ng_session_impl(NativeGenerate& ng, const Socket& c, const HttpRequest& rq) {
    if (rq.method != "GET" && rq.method != "POST")
        return wmna(c, "GET, POST", rq.method == "HEAD");
    const bool open = rq.route_path() == "/open_session";
    Opt<Str> sid;
    Opt<double> to;
    bool streaming = false;
    try {
        req(rq.body_is_json.value_or(true), "Expected a JSON session object");
        const auto p = json::parse(rq.body, json::last_key_wins);
        const auto& fs = need_obj(p, "Expected a JSON session object");
        if (const auto id = s_fld(fs, "session_id", &Val::string))
            sid = Str(*id);
        if (!open)
            req(sid.has_value(), "Expected string session_id");
        else
            req(s_int(fs, "capacity_of_str_len").has_value(),
                "Expected integer capacity_of_str_len"),
                streaming = s_fld(fs, "streaming", &Val::boolean).value_or(false),
                to = s_fld(fs, "timeout", &Val::number),
                req(!to || std::isfinite(*to), "Expected finite session timeout");
    } catch (const json::ParseError&) {
        return s_err(c, kUnp, "Expected a JSON session object");
    } catch (const std::invalid_argument& e) {
        return s_err(c, kUnp, e.what());
    }
    if (streaming)
        return s_err(
            c, kBad,
            "Streaming session opens are unsupported. Use stream: true on /generate for SSE.");
    Sv err;
    Str id = sid.value_or("");
    {
        const Lk lk(ng.smx);
        ng.expire();
        if (!open) {
            if (const auto ex = ng.sessions.find(id); ex != ng.sessions.end())
                ng.close(*ex->second), ng.sessions.erase(ex);
        } else if (sid && ng.sessions.contains(*sid)) {
            err = "Failed to open the session. Check if a session with the same id is still open.";
        } else if (ng.sessions.size() >= kMaxSess || (sid && sid->size() > 256)) {
            err = "Native session limit exceeded";
        } else {
            while (!sid && (id.empty() || ng.sessions.contains(id)))
                id = random_request_id("");
            auto sess = std::make_shared<NativeGenerate::Session>();
            sess->timeout = to, ng.sessions.emplace(id, std::move(sess));
        }
    }
    if (!open)
        return wraw(c, kOk, "");
    return !err.empty() ? s_err(c, kBad, err) : wjson(c, kOk, qstr(id));
}
}
void ng_session(NativeGenerate& ng, const Socket& c, const HttpRequest& rq) {
    ng_session_impl(ng, c, rq);
}
bool ollama_overrides_count(const NativeGenerate& d, Sv p) {
    return d.op[1].matches(p) || d.op[2].matches(p) || d.op[4].matches(p);
}
QueuedGenerate ollama_prepare(NativeGenerate& d, const Socket& c, const HttpRequest& r,
                              OllamaRoute route) {
    const bool chat = route == OllamaRoute::chat;
    const bool ae = chat && r.route_path().starts_with("/v1/messages");
    OlReq q;
    try {
        req(r.body_is_json.value_or(!chat), "body: Input should be a valid dictionary");
        q = parse_ol(r.body, chat);
    } catch (const std::exception& e) {
        return ae ? want(c, kBad, "invalid_request_error", e.what())
                  : wtok(c, ProtocolError(kBad, "Bad Request", e.what())),
               QueuedGenerate{};
    }
    if (!chat && q.prompt.empty()) {
        const auto res = ol_result(false, "", kNo, d.tok->get().model_name());
        if (!q.stream)
            wjson(c, kOk, res);
        else if (EventStream s(c, EventStream::Format::ndjson); s.start() && s.write(res))
            s.end();
        return {};
    }
    const auto reg = d.register_ids(GenerateInput());
    const std::shared_ptr<BatchRequestId> id(reg, (*reg)[0].get());
    return QueuedGenerate(
        [svc = d.svc, tok = d.tok, q = std::move(q), id](const Socket& s, Opt<int> slot) mutable {
            complete_ollama(s, *svc, slot, *tok, q, *id);
        },
        [id] { return id->aborted_waiting(); });
}
OllamaRoute ollama_respond_exact(const NativeGenerate& d, const Socket& c, const HttpRequest& r,
                                 bool later_full, Sv earlier_allow) {
    const bool head = r.method == "HEAD";
    const std::array<bool, 5> m{
        d.op[0].matches(r.path), d.op[1].matches(r.path), d.op[2].matches(r.path),
        d.op[3].matches(r.path), d.op[4].matches(r.path),
    };
    Sv allow;
    if (m[0])
        allow = "HEAD";
    else if (m[1] || m[2] || m[4])
        allow = "POST";
    else if (m[3])
        allow = "GET";
    if (m[0] && (head || r.method == "GET"))
        return wjson(c, kOk, d.ollama_root ? R"("Ollama is running")" : R"("SGLang is running")",
                     head),
               OllamaRoute::responded;
    if (r.method == "POST" && (m[1] || m[2]))
        return m[1] ? OllamaRoute::chat : OllamaRoute::generate;
    if (m[3] && r.method == "GET") {
        const auto mn = d.tok->get().model_name();
        const auto det = jk("format", "sglang", "family", tail(mn), "parameter_size", "unknown");
        return wjson(
                   c, kOk,
                   R"({"models":[)" +
                       jk("name", mn, "model", mn, "modified_at", ts_now(), "size", 0, "digest",
                          "sha256:sglang0000000000000000000000000000000000000000000000000000000000",
                          "details", R(det)) +
                       "]}"),
               OllamaRoute::responded;
    }
    if (m[4] && r.method == "POST")
        return do_show(c, r, d.tok->get().context_limit()), OllamaRoute::responded;
    if (!later_full && !allow.empty())
        return wmna(c, earlier_allow.empty() ? allow : earlier_allow, head), OllamaRoute::responded;
    return OllamaRoute::unmatched;
}
bool ollama_respond_unmatched(const NativeGenerate& d, const Socket& c, const HttpRequest& r) {
    const Sv p = r.path;
    Str ext;
    if (!p.empty() && p != "/") {
        const Sv alt = p.back() == '/' ? salt(p) : Sv(ext = Str(p) + '/');
        const auto mp = matchable_route_path(alt);
        if (!alt.empty() && any_of(d.op, [&](const Path& x) { return x.hit(mp); }))
            return wred(c, r, alt);
    }
    const auto base = matchable_route_path(salt(p));
    return (p == "/" || base.empty() ||
            has_w("/api/chat /api/generate /api/tags /api/show", base)) &&
           wjson(c, "404 Not Found", R"({"detail":"Not Found"})", r.method == "HEAD");
}
Sz GenerateInput::item_count() const {
    return count * samples;
}
bool GenerateInput::indexed() const {
    return batch || samples > 1;
}
int parse_data_parallel_rank(const JObj& o) {
    const auto* v = get(o, "data_parallel_rank");
    if (!has_v(v))
        return -1;
    const auto r = v->unsigned_integer();
    if (!r || *r > static_cast<unsigned>(std::numeric_limits<int>::max()))
        fail(kBad, "data_parallel_rank must be a nonnegative integer");
    return static_cast<int>(*r);
}
const Arr* generate_parameter_list(const Val* v, Sz n, bool str) {
    const auto* ls = v != nullptr ? v->array() : nullptr;
    chk(ls == nullptr || (ls->size() == n && all_of(*ls,
                                                    [&](const auto& it) {
                                                        return str ? it.string().has_value()
                                                                   : it.object() != nullptr;
                                                    })),
        kBad,
        str ? "Expected one cache_salt string per batch item"
            : "Expected one sampling_params object per batch item");
    return ls;
}
}
