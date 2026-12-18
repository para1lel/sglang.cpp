#include "sglang/serving_http/endpoints.h"
#include <bit>
#include <charconv>
#include <ctime>
#include <deque>
#include <iostream>

namespace sglang::serving_http {
namespace {

using K = ChatOutputKind;
using json::get;

struct Usage {
    Sz p = 0;
    Sz o = 0;
    Sz c = 0;
};

constexpr auto jk = [](const auto&... a) { return j_kv({JVal(a)...}); };
constexpr auto J = [](bool c, JVal v) { return j_if(c, std::move(v)); };
constexpr auto tos = [](auto x) { return std::to_string(x); };

constexpr auto add_arr = [](Str& s, Sv pfx, Sz n, const auto& fn) {
    s += pfx;
    for (Sz i = 0; i < n; ++i) {
        if (i != 0U)
            s += ',';
        fn(i);
    }
};

constexpr auto ids_json = [](const int* ids, Sz n) {
    Str o;
    o.reserve((n * 8U) + 2U);
    o += '[';
    append_ids(o, ids, n);
    o += ']';
    return o;
};

constexpr auto add_usage = [](Str& o, Usage u, bool tot = true) {
    o += R"(,"usage":)" + jk("prompt_tokens", u.p, "completion_tokens", u.o, "total_tokens",
                             J(tot, u.p + u.o), "prompt_tokens_details",
                             R(jk("cached_tokens", u.c)));
};

constexpr auto end_stream = [](EventStream& st, Sv pfx, Opt<Usage> u, bool tot = true) {
    if (u) {
        Str o = Str(pfx) + R"("choices":[])";
        add_usage(o, *u, tot);
        if (!st.write(o + '}'))
            return;
    }
    if (st.write("[DONE]"))
        st.end();
};

constexpr auto call_json = [](Sz idx, const Str& id, Sv name, Sv args, bool sm) {
    return jk("index", J(sm, idx), "id", J(!id.empty(), id), "type", J(!id.empty(), "function"),
              "function", R(jk("name", J(!name.empty(), name), "arguments", args)));
};

Str score_text(const Tokenizer& tok, int id) {
    const auto b = tok.piece(id, false);
    if (valid_utf8(b))
        return Str(b);
    Str t;
    for (const unsigned char c : b)
        append_utf8(t, c);
    return t;
}

Str comp_scores(const Tokenizer& tok, std::span<const int> p, const DecoderPromptLogprobs* in,
                std::span<const ScoreRow> out, int top) {
    const Sz in_n = in != nullptr ? p.size() : 0U;
    const Sz n = in_n + out.size();
    const auto at = [&](Sz i) -> const DecoderTokenLogprobs* {
        if (i >= in_n)
            return out[i - in_n].get();
        return i != 0U ? (*in)[i - 1].get() : nullptr;
    };
    Str s;
    add_arr(s, R"({"tokens":[)", n, [&](Sz i) {
        const auto* r = at(i);
        json::append_quoted(s, score_text(tok, r != nullptr ? r->selected.token_id : p[0]));
    });
    add_arr(s, R"(],"token_logprobs":[)", n, [&](Sz i) {
        if (const auto* r = at(i); r != nullptr)
            append_score(s, r->selected.value);
        else
            s += "null";
    });
    add_arr(s, R"(],"top_logprobs":[)", top > 0 ? n : 0U, [&](Sz i) {
        const auto* r = at(i);
        if (r == nullptr) {
            s += "null";
            return;
        }
        const auto alts = distinct_score_alternatives(tok, *r, score_text);
        add_arr(s, "{", alts.size(), [&](Sz k) {
            json::append_quoted(s, alts[k].first);
            s += ':';
            append_score(s, alts[k].second);
        });
        s += '}';
    });
    add_arr(s, R"(],"text_offset":[)", n, [&](Sz) { s += "-1"; });
    return s + "]}";
}

Str chat_scores(const Tokenizer& tok, const ScoreRow* rows, Sz n) {
    const auto sc = [&](Str& s, const DecoderLogprob& x) {
        const auto b = tok.piece(x.token_id, false);
        s += R"({"token":)";
        json::append_quoted(s, repair_utf8(b));
        add_arr(s, R"(,"bytes":[)", b.size(),
                [&](Sz i) { s += tos(static_cast<unsigned char>(b[i])); });
        s += R"(],"logprob":)";
        append_score(s, x.value);
    };
    Str s;
    add_arr(s, R"({"content":[)", n, [&](Sz i) {
        sc(s, rows[i]->selected);
        const auto& a = rows[i]->alternatives;
        add_arr(s, R"(,"top_logprobs":[)", a.size(), [&](Sz k) {
            sc(s, a[k]);
            s += '}';
        });
        s += "]}";
    });
    return s + "]}";
}

struct AnthropicOut {
    struct Cursor {
        bool started = false;
        Sz idx = 0;
        Opt<K> blk;
    };
    const Socket* c = nullptr;
    EventStream* st = nullptr;
    bool sm = false;
    Sz pt = 0;
    Sz cached = 0;
    Sv model;
    Str id = random_request_id("msg_");
    Str thinking;
    Str text;
    Vec<Str> tools;
    Cursor current;
    Opt<Cursor> saved;

    void wave(int op) {
        if (op > 0)
            saved = current;
        else if (op == 0)
            saved.reset();
    }

    Str usage(Sz out) const {
        const auto rd = std::min(cached, pt);
        return jk("input_tokens", pt - rd, "output_tokens", out, "cache_read_input_tokens",
                  J(rd != 0U, rd));
    }

    Str message_start(bool failed) const {
        const auto m =
            jk("id", id, "type", "message", "role", "assistant", "content", R("[]"), "model", model,
               "usage", R(failed ? Str(R"({"input_tokens":0,"output_tokens":0})") : usage(0)));
        return jk("message", R(m), "type", "message_start");
    }

    bool start() {
        if (!current.started)
            current.started = st->write(message_start(false), "message_start");
        return current.started;
    }

    static Str block_stop(const Cursor& cursor) {
        return jk("index", cursor.idx, "type", "content_block_stop");
    }

    bool close_blk() {
        if (!current.blk)
            return true;
        if (!st->write(block_stop(current), "content_block_stop"))
            return false;
        current.blk.reset();
        ++current.idx;
        return true;
    }

    bool open_blk(K k, Sv b) {
        if (current.blk == k)
            return true;
        if (!close_blk() || !st->write(jk("index", current.idx, "content_block", R(b), "type",
                                          "content_block_start"),
                                       "content_block_start"))
            return false;
        current.blk = k;
        return true;
    }

    bool delta(Sv d) const {
        return st->write(jk("index", current.idx, "delta", R(d), "type", "content_block_delta"),
                         "content_block_delta");
    }

    void end_msg(bool ok) const {
        if (ok && st->write(R"({"type":"message_stop"})", "message_stop"))
            st->end();
    }

    bool accept(const ChatOutputEvent& d) {
        if (sm && (!d.text.empty() || d.kind == K::tool_call) && !start())
            return false;
        if (d.kind == K::tool_call) {
            const auto cid = "call_" + id.substr(4) + '_' + tos(d.index);
            if (!sm) {
                tools.push_back(
                    jk("type", "tool_use", "id", cid, "name", d.name, "input",
                       R(chat_template_json(parse_chat_arguments(d.text, json::ordered), true))));
                return true;
            }
            return open_blk(d.kind,
                            jk("type", "tool_use", "id", cid, "name", d.name, "input", R("{}"))) &&
                   delta(jk("type", "input_json_delta", "partial_json", d.text)) && close_blk();
        }
        if (d.text.empty())
            return true;
        const bool th = d.kind == K::reasoning;
        if (!sm) {
            (th ? thinking : text) += d.text;
            return true;
        }
        const char* f = th ? "thinking" : "text";
        return open_blk(d.kind, jk("type", f, f, "")) &&
               delta(jk("type", th ? "thinking_delta" : "text_delta", f, d.text));
    }

    void finish(Sz out, Sv reason, Sz ca) {
        cached = ca;
        const char* stop = reason == "length" ? "max_tokens" : "end_turn";
        if (reason == "tool_calls")
            stop = "tool_use";
        if (sm) {
            end_msg(start() && close_blk() &&
                    st->write(jk("delta", R(jk("stop_reason", stop)), "usage",
                                 R(jk("output_tokens", out)), "type", "message_delta"),
                              "message_delta"));
            return;
        }
        Vec<Str> ct;
        if (!thinking.empty())
            ct.push_back(jk("type", "thinking", "thinking", thinking));
        if (!text.empty() || (ct.empty() && tools.empty()))
            ct.push_back(jk("type", "text", "text", text));
        ct.insert(ct.end(), std::make_move_iterator(tools.begin()),
                  std::make_move_iterator(tools.end()));
        wjson(*c, kOk,
              jk("id", id, "type", "message", "role", "assistant", "content", R(join_raw(ct)),
                 "model", model, "stop_reason", stop, "usage", R(usage(out))));
    }

    void fail(const char* type, Sv msg) const {
        const auto body = ant_err(type, msg);
        const EventStream::Event error{body, "error"};
        constexpr EventStream::Event stop{R"({"type":"message_stop"})", "message_stop"};
        const auto& committed = saved ? *saved : current;
        if (!committed.started)
            st->end_error({{message_start(true), "message_start"}, error, stop});
        else if (committed.blk)
            st->end_error({{block_stop(committed), "content_block_stop"}, error, stop});
        else
            st->end_error({error, stop});
    }
};

Str resp_prefix(const TextRequest& r, Sv model, std::time_t cr) {
    if (!r.chat && r.choices == 1U)
        return "{";
    static std::atomic<U64> nid{1};
    const char* obj = "text_completion";
    if (r.chat)
        obj = r.stream ? "chat.completion.chunk" : "chat.completion";
    auto s = jk("id",
                (r.chat ? "chatcmpl-" : "cmpl-") + tos(nid.fetch_add(1, std::memory_order_relaxed)),
                "object", obj, "created", static_cast<I64>(cr), "model", model);
    s.back() = ',';
    return s;
}

struct ChoiceSpec {
    Sv text;
    const int* ids = nullptr;
    Sz count = 0;
    const char* reason = nullptr;
    const ChatOutputEvent* delta = nullptr;
    Str call_id;
    const ScoreRow* scores = nullptr;
};

struct TextResponse {
    const Socket* c = nullptr;
    EventStream* st = nullptr;
    const Tokenizer* tk = nullptr;
    const TextRequest* rq = nullptr;
    const Vec<int>* pr = nullptr;
    Sz ix = 0;
    const Str* ec = nullptr;
    std::shared_ptr<const DecoderPromptLogprobs> ps;
    Str pf;
    Str tx;
    Str rs;
    Utf8Stream u8;
    Opt<ChatOutputParser> pa;
    Opt<AnthropicOut> an;
    std::shared_ptr<ROut> re;
    Vec<Str> tl;
    std::shared_ptr<const TextStops> sp;
    Opt<TextStopBuffer> sb;
    bool sd = false;
    bool sr = false;
    bool sn = false;

    TextResponse(const Socket& cn, EventStream& s, const Tok& l, const TextRequest& r,
                 const Vec<int>& p, Sz i = 0, const Str* e = nullptr,
                 std::time_t cr = std::time(nullptr))
        : c(&cn), st(&s), tk(&l.get()), rq(&r), pr(&p), ix(i),
          ec(e == nullptr && r.echo ? &*r.echo : e),
          pf(r.anthropic || r.responses != nullptr ? Str{} : resp_prefix(r, tk->model_name(), cr)) {
        if (r.anthropic)
            an.emplace(&cn, &s, r.stream, p.size(), 0, tk->model_name());
        if (r.responses != nullptr)
            re = make_responses_output(cn, s, *r.responses, r);
        if (r.chat_output.enabled())
            pa.emplace(*tk, r.chat_output);
        if (!r.stop_text.empty()) {
            sp = std::make_shared<TextStops>(r.stop_text);
            sb.emplace(*sp);
        }
    }

    bool cancelled() const {
        return re != nullptr ? ro_ctl(*re, 1) : disconnected(*c);
    }

    bool start() {
        return re != nullptr ? ro_ctl(*re, 2) : (!rq->stream || st->start());
    }

    std::function<int(const int*, int, bool)> text_stop() const {
        auto s = std::make_shared<TokenTextStop>(sp);
        return [s = std::move(s), t = tk, o = &rq->options](const int* ids, int n, bool term) {
            for (int i = 0; i < n; ++i) {
                s->push(o->stops_at(ids[i]) ? Sv{} : t->piece(ids[i], true), term && i + 1 == n);
                if (s->match(false))
                    return i + 1;
            }
            return 0;
        };
    }

    Str msg_json(Sv t) const {
        const bool tc = !tl.empty();
        return jk("role", "assistant", "content", t.empty() && tc ? JVal(nullptr) : JVal(t),
                  "reasoning_content", J(!rs.empty() || rq->replayable_reasoning, rs), "tool_calls",
                  J(tc, R(tc ? join_raw(tl) : Str{})));
    }

    static Str delta_json(const ChatOutputEvent* d, const Str& cid) {
        if (d == nullptr)
            return "{}";
        if (d->kind == K::tool_call)
            return R"({"tool_calls":[)" +
                   call_json(d->index, cid, cid.empty() ? Sv{} : d->name,
                             cid.empty() ? d->text : Sv{}, true) +
                   "]}";
        return jk(d->kind == K::content ? "content" : "reasoning_content", d->text);
    }

    Str lp_json(const ChoiceSpec& x, const DecoderPromptLogprobs* in, int top) const {
        if (top < 0)
            return {};
        if (rq->stream && x.scores == nullptr && in == nullptr)
            return "null";
        return rq->chat ? chat_scores(*tk, x.scores, x.count)
                        : comp_scores(*tk, *pr, in, {x.scores, x.count}, top);
    }

    Str choice(const ChoiceSpec& x) const {
        const bool first = !sn;
        const bool ud = x.reason != nullptr || pa.has_value();
        const int top = rq->options.generated_top_logprobs;
        const ChatOutputEvent raw{K::content, x.text, 0, ""};
        const bool has_text = !rq->chat;
        const bool has_msg = rq->chat && !rq->stream;
        const bool has_delta = rq->chat && rq->stream;
        const bool has_lp = top >= 0;
        const bool has_tids = rq->return_token_ids;
        const bool has_pids = rq->return_token_ids && first && !rq->media;
        JVal text_val(nullptr);
        if (has_text)
            text_val = first && ec != nullptr ? JVal(*ec + Str(x.text)) : JVal(x.text);
        return jk(
            "index", ix, "text", J(has_text, std::move(text_val)), "message",
            J(has_msg, R(has_msg ? msg_json(x.text) : Str{})), "delta",
            J(has_delta, R(has_delta ? delta_json(ud ? x.delta : &raw, x.call_id) : Str{})),
            "logprobs", J(has_lp, R(has_lp ? lp_json(x, first ? ps.get() : nullptr, top) : Str{})),
            "token_ids", J(has_tids, R(has_tids ? ids_json(x.ids, x.count) : Str{})),
            "prompt_token_ids", J(has_pids, R(has_pids ? ids_json(pr->data(), pr->size()) : Str{})),
            "finish_reason", x.reason != nullptr ? JVal(x.reason) : JVal(nullptr));
    }

    void set_pscores(const Dres& res) {
        if (!rq->options.score_prompt || ps != nullptr)
            return;
        const auto& sc = res.prompt_logprobs;
        if (sc == nullptr)
            throw std::logic_error("Missing prompt logprobs");
        if (sc->size() + 1U != pr->size())
            throw std::logic_error("Prompt logprob count differs from prompt token count: " +
                                   tos(sc->size()));
        for (Sz i = 0; i < sc->size(); ++i)
            if ((*sc)[i] == nullptr || (*sc)[i]->selected.token_id != (*pr)[i + 1U])
                throw std::logic_error("Prompt logprob ID differs from prompt token ID");
        ps = sc;
    }

    bool write_ch(const Str& ch) {
        if (!start())
            return false;
        if (!std::exchange(sn, true) && rq->chat) {
            auto role =
                pf + R"("choices":[)" +
                jk("index", ix, "delta", R(R"({"role":"assistant"})"), "logprobs",
                   J(rq->options.generated_top_logprobs >= 0, nullptr), "finish_reason", nullptr) +
                ']';
            if (rq->media && rq->return_token_ids)
                role += R"(,"prompt_token_ids":)" + ids_json(pr->data(), pr->size());
            if (!st->write(role + '}'))
                return false;
        }
        return st->write(pf + R"("choices":[)" + ch + ']' +
                         (!rq->chat && rq->choices > 1U ? R"(,"usage":null})" : "}"));
    }

    Str filter_stop(Sv d, bool fin) {
        if (!sb || sd)
            return sb ? Str{} : Str(d);
        sb->push(d);
        const auto m = sb->match();
        sd = m.has_value();
        return sb->take(fin, m);
    }

    bool accept(const ChatOutputEvent& d, const int* id) {
        if (an)
            return an->accept(d);
        if (re != nullptr)
            return ro_accept(*re, d);
        Str cid;
        if (d.kind == K::tool_call) {
            static std::atomic<U64> ncid{1};
            cid = "call_" + tos(ncid.fetch_add(1, std::memory_order_relaxed));
        }
        if (rq->stream) {
            sr |= d.kind == K::reasoning;
            return write_ch(choice({{}, id, id != nullptr ? 1U : 0U, nullptr, &d, cid, nullptr})) &&
                   (cid.empty() || write_ch(choice({{}, nullptr, 0U, nullptr, &d, {}, nullptr})));
        }
        if (d.kind == K::content)
            tx += d.text;
        else if (d.kind == K::reasoning)
            rs += d.text;
        else
            tl.push_back(call_json(0, cid, d.name, d.text, false));
        return true;
    }

    bool project(Sv t, const int* id = nullptr, const ScoreRow* sc = nullptr) {
        if (pa) {
            if (!pa->push(t, [&](const ChatOutputEvent& d) {
                    return accept(d, std::exchange(id, nullptr));
                }))
                return false;
            if (rq->stream && rq->return_token_ids && id != nullptr)
                return write_ch(choice({{}, id, 1U, nullptr, nullptr, {}, nullptr}));
        } else if (an || re) {
            if (!accept({K::content, t, 0, ""}, id))
                return false;
        } else if (!rq->stream) {
            tx += t;
        } else if (!t.empty() || (id != nullptr && rq->return_token_ids) || sc != nullptr) {
            return write_ch(choice({t, id, id != nullptr ? 1U : 0U, nullptr, nullptr, {}, sc}));
        }
        return !cancelled();
    }

    bool token(int id, const ScoreRow* sc = nullptr) {
        if (re != nullptr)
            ro_token(*re, tk->piece(id, false));
        const auto d = rq->options.stops_at(id) ? Str{} : u8.push(tk->piece(id, true));
        return project(sb ? filter_stop(d, false) : d, &id, sc);
    }

    const char* finish_out(const Dres& res) {
        const auto* r =
            completion_reason(rq->options, res, sd, false, rq->model_constraint != nullptr);
        if (!project(filter_stop(u8.finish(), true)))
            return nullptr;
        if (pa) {
            const bool stp = Sv(r) == "stop";
            if (!pa->finish(stp ? ChatEnd::stop : ChatEnd::length,
                            [&](const auto& d) { return accept(d, nullptr); }))
                return nullptr;
            if (stp && pa->calls() != 0U)
                r = "tool_calls";
            if (rq->stream && rq->replayable_reasoning && !sr &&
                !accept({K::reasoning, "", 0, ""}, nullptr))
                return nullptr;
        }
        return r;
    }

    Opt<Str> finish_ch(const Dres& res, Sz n) {
        const auto* r = finish_out(res);
        if (r == nullptr)
            return kNo;
        const auto* lp = res.generated_logprobs.data();
        return rq->stream ? choice({{}, nullptr, 0U, r, nullptr, {}, nullptr})
                          : choice({tx, res.output_token_ids.data(), n, r, nullptr, {}, lp});
    }

    void finish(const Dres& res, Sz n) {
        if (an || re) {
            if (const auto* r = finish_out(res); r != nullptr)
                an ? an->finish(n, r, res.cached_prompt_tokens) : ro_finish(*re, r, n, res, *tk);
            return;
        }
        const auto fin = finish_ch(res, n);
        if (!fin)
            return;
        if (rq->stream) {
            if (write_ch(*fin))
                end_stream(*st, pf,
                           rq->include_usage
                               ? Opt<Usage>{Usage{pr->size(), n, res.cached_prompt_tokens}}
                               : kNo);
            return;
        }
        auto o = pf + R"("choices":[)" + *fin + ']';
        if (rq->media && rq->return_token_ids)
            o += R"(,"prompt_token_ids":)" + ids_json(pr->data(), pr->size());
        add_usage(o, Usage{pr->size(), n, res.cached_prompt_tokens});
        wjson(*c, kOk, o + '}');
    }
};

struct BenchReq {
    Vec<int> prompt;
    Dopt options;
};

BenchReq parse_benchmark(const JObj* o) {
    if (o == nullptr)
        bad("Expected the frozen benchmark streaming options");
    const auto u = [&](Sv k) -> Opt<U64> {
        const auto* v = get(*o, k);
        return v != nullptr ? v->unsigned_integer() : kNo;
    };
    const auto b = [&](Sv k) { return json::get_boolean(*o, k); };
    const auto* stops = get(*o, "stop_token_ids");
    const auto* temp = get(*o, "temperature");
    const auto* so = as_obj(get(*o, "stream_options"));
    const auto* p = as_arr(get(*o, "prompt"));
    req(o->size() == 11U + static_cast<unsigned>(stops != nullptr) +
                         static_cast<unsigned>(get(*o, "cache_salt") != nullptr) &&
            json::get_string(*o, "model") == "benchmark" && temp != nullptr &&
            temp->number() == 0.0 && u("seed") == 0U && b("ignore_eos") == true &&
            b("stream") == true && b("return_token_ids") == true && u("stream_interval") == 1U &&
            b("add_special_tokens") == false,
        "Expected the frozen benchmark streaming options");
    req(so != nullptr && so->size() == 1U && json::get_boolean(*so, "include_usage") == true,
        "Expected stream_options.include_usage=true");
    constexpr auto imax = static_cast<U64>(std::numeric_limits<int>::max());
    const auto req_i = [](Opt<U64> v, const char* m) {
        req(v && *v <= imax, m);
        return static_cast<int>(v.value_or(0));
    };
    BenchReq out;
    out.options.max_new_tokens =
        req_i(u("max_tokens"), "Expected a nonnegative integer max_tokens");
    req(p != nullptr && !p->empty(), "Expected a nonempty prompt token ID array");
    set_cache_salt(*o, out.options);
    if (stops != nullptr) {
        const auto* a = stops->array();
        out.options.stop_token_id =
            req_i(a != nullptr && a->size() == 1U ? a->front().unsigned_integer() : kNo,
                  "Expected a single nonnegative integer stop ID");
    }
    out.prompt.reserve(p->size());
    for (const auto& v : *p)
        out.prompt.push_back(
            req_i(v.unsigned_integer(), "Expected nonnegative integer prompt token IDs"));
    return out;
}

constexpr auto bench_ev = [](Opt<int> tok, const Vec<int>* p, const char* r) {
    const int id = tok.value_or(0);
    return R"({"choices":[)" +
           jk("index", 0, "token_ids", R(ids_json(tok ? &id : nullptr, tok ? 1U : 0U)),
              "prompt_token_ids",
              J(p != nullptr, R(p != nullptr ? ids_json(p->data(), p->size()) : "")),
              "finish_reason", r != nullptr ? JVal(r) : JVal(nullptr)) +
           "]}";
};

constexpr auto native_text_body = [](const Val& parsed, Sv m) -> const JObj* {
    const auto* o = parsed.object();
    if (o == nullptr)
        return nullptr;
    const auto* p = get(*o, "prompt");
    const auto model = json::get_string(*o, "model");
    return model != "benchmark" &&
                   (model == m || (p != nullptr && (p->string() || p->array() != nullptr)))
               ? o
               : nullptr;
};

Val parse_comp_body(Sv body, const Tok& tok) {
    const auto m = tok.get().model_name();
    try {
        auto parsed = json::parse(body);
        if (const auto* o = parsed.object(); o != nullptr) {
            const auto* k = get(*o, "top_k");
            const bool wide =
                k != nullptr && k->number() && !k->unsigned_integer() && !k->signed_integer();
            if ((wide || get(*o, "response_format") != nullptr ||
                 get(*o, "logit_bias") != nullptr) &&
                native_text_body(parsed, m) != nullptr)
                return json::parse(body, completion_json);
        }
        return parsed;
    } catch (const json::NumberRangeError&) {
        try {
            if (auto parsed = json::parse(body, {.float_range = json::FloatRange::allow_underflow});
                parsed.object() != nullptr &&
                json::get_string(*parsed.object(), "model") == "benchmark")
                return parsed;
        } catch (const json::NumberRangeError&) {
            (void)0;
        }
        if (auto parsed = json::parse(body, completion_json);
            native_text_body(parsed, m) != nullptr)
            return parsed;
        throw;
    }
}

void prep_batch(TextCompletionRequest& comp, Sz lim, bool single) {
    const auto& r = comp.request;
    if (!single && r.choices <= 1U)
        return;
    if (!single) {
        req(!r.options.incremental_kv, "Multiple chat choices require an explicit budget");
        req(r.prompt.size() + r.options.max_new_tokens <= lim / r.choices,
            "Choice budgets must total at most " + tos(lim) + " tokens");
    }
    const Sz n = single ? 1U : r.choices;
    comp.batch.reserve(n);
    for (Sz i = 0; i < n; ++i) {
        auto& p = comp.batch.emplace_back();
        p.prompt = r.prompt;
        p.options = r.options;
        if (!single) {
            p.model_constraint = r.model_constraint;
            if (auto& s = p.options.seed; p.options.samples() && s && i != 0U)
                s = std::bit_cast<I64>(std::bit_cast<U64>(*s) ^ (0x1d1b54a32d192ed0ULL * i));
        }
    }
}

bool handle_batch_out(TextResponse& rp, Sz& cnt, Str& fin_slot, const Dres& res,
                      const TextRequest& r, Usage& u, Sz& last, Sz i, bool scored, bool single,
                      bool term) {
    rp.set_pscores(res);
    if (scored)
        check_generated_scores(res);
    while (cnt < res.output_token_ids.size())
        if (const auto k = cnt++;
            !rp.token(res.output_token_ids[k], scored ? &generated_score(res, k) : nullptr))
            return false;
    if (!term || single)
        return true;
    auto fin = rp.finish_ch(res, cnt);
    if (!fin)
        return false;
    u.o += cnt;
    u.c += (i == 0U || r.choices == 1U) ? res.cached_prompt_tokens : 0U;
    last = i;
    if (r.stream)
        return rp.write_ch(*fin);
    fin_slot = std::move(*fin);
    return true;
}

void complete_openai(const Socket& c, TextCompletionRequest comp, const Tok& tok, Bsvc& svc,
                     int slot) {
    const auto& r = comp.request;
    const bool single = comp.batch.empty() && r.choices == 1U;
    if (single && (r.chat || r.options.generated_top_logprobs < 0)) {
        complete_text(c, r, tok, svc, slot);
        return;
    }
    if (disconnected(c))
        return;
    prep_batch(comp, tok.get().context_limit(), single);
    EventStream st(c);
    std::deque<TextResponse> resps;
    Vec<Sz> cnts(comp.batch.size(), 0);
    Vec<Str> fins(comp.batch.size());
    Usage u{};
    const auto cr = std::time(nullptr);
    const bool scored = r.options.generated_top_logprobs >= 0;
    for (auto& p : comp.batch) {
        const auto i = resps.size();
        const auto& rp =
            resps.emplace_back(c, st, tok, r, p.prompt, i,
                               comp.batch_echoes.empty() ? nullptr : &comp.batch_echoes[i], cr);
        if (!r.stop_text.empty())
            p.options.text_stop = rp.text_stop();
        u.p += (i == 0U || r.choices == 1U) ? p.prompt.size() : 0U;
    }
    Sz last = 0;
    const BatchCallbacks cb{
        [&] { return disconnected(c); },
        [&] { return !r.stream || st.start(); },
        [&] { return !r.stream || st.poll(); },
        [&](Sz i, const Dres& res, bool term) {
            return handle_batch_out(resps[i], cnts[i], fins[i], res, r, u, last, i, scored, single,
                                    term);
        },
        false,
        wave_batch(st, r.stream),
    };
    try {
        if (const auto res = svc.generate_batch(slot, comp.batch, cb, c.dp_rank());
            res && !disconnected(c)) {
            if (single) {
                resps.front().finish(res->front(), cnts.front());
            } else if (r.stream) {
                end_stream(st, resps[last].pf, r.include_usage ? Opt<Usage>{u} : kNo);
            } else {
                auto o = resps.front().pf + R"("choices":)" + join_raw(fins);
                add_usage(o, u);
                wjson(c, kOk, o + '}');
            }
        }
    } catch (const std::exception& err) {
        completion_failure(st, err);
    }
}

void handle_text_err(const Socket& c, EventStream& st, TextResponse& rp, bool bg,
                     const std::exception& err) {
    const bool inv = dynamic_cast<const Inv*>(&err) != nullptr;
    if (rp.re != nullptr) {
        if (!bg && !st.started() && inv) {
            responses_error(c, 400, err.what());
        } else {
            std::cerr << "Responses generation failed: " << err.what() << '\n';
            ro_ctl(*rp.re, 4);
        }
    } else if (rp.an && rp.rq->stream) {
        std::cerr << "Messages generation failed: " << err.what() << '\n';
        rp.an->fail(inv ? "invalid_request_error" : "api_error",
                    inv ? err.what() : "Internal server error");
    } else {
        completion_failure(st, err);
    }
}

void complete_chat_req(const Socket& c, Bsvc& svc, int slot, const Tok& tok, Sv body, bool ant) {
    svc.rethrow_failure();
    if (disconnected(c))
        return;
    auto r = parse_chat_request(c, body, tok, ant);
    r.anthropic = ant;
    if (ant)
        r.chat_output.complete_truncated_calls = false;
    if (r.choices == 1U)
        complete_text(c, r, tok, svc, slot);
    else
        complete_openai(c, TextCompletionRequest{std::move(r), {}, {}}, tok, svc, slot);
}

}

void append_ids(Str& out, const int* ids, Sz n) {
    if (n == 0U)
        return;
    out.reserve(out.size() + (n * 8U));
    std::array<char, 16> buf{};
    for (Sz i = 0; i < n; ++i) {
        if (i != 0U)
            out += ',';
        out.append(buf.data(), std::to_chars(buf.data(), buf.data() + buf.size(), ids[i]).ptr);
    }
}

void append_score(Str& out, float v) {
    std::array<char, 32> buf{};
    out.append(buf.data(), std::to_chars(buf.data(), buf.data() + buf.size(), v).ptr);
}

void completion_failure(EventStream& st, const std::exception& err, bool nat) {
    if (!st.started())
        throw;
    std::cerr << (nat ? "/generate" : "Completion") << " failed: " << err.what() << '\n';
    constexpr auto* nb = R"({"error":{"message":"Native decoder failed",)"
                         R"("type":"server_error","code":500,"retryable":false}})";
    st.end_error({{nat ? nb : R"({"error":{"message":"Native decoder failed"}})"}});
}

void check_generated_scores(const Dres& res) {
    if (res.generated_logprobs.size() != res.output_token_ids.size())
        throw std::logic_error("Generated logprob count differs from output token count");
}

const ScoreRow& generated_score(const Dres& res, Sz i) {
    const auto& r = res.generated_logprobs[i];
    if (r == nullptr || r->selected.token_id != res.output_token_ids[i])
        throw std::logic_error("Generated logprob ID differs from output token ID");
    return r;
}

Vec<std::pair<Str, float>> distinct_score_alternatives(const Tokenizer& tok,
                                                       const DecoderTokenLogprobs& row,
                                                       Str (*disp)(const Tokenizer&, int)) {
    Vec<std::pair<Str, float>> alts;
    alts.reserve(row.alternatives.size());
    for (const auto& sc : row.alternatives) {
        auto t = disp(tok, sc.token_id);
        if (const auto it = std::ranges::find_if(alts, [&](const auto& a) { return a.first == t; });
            it == alts.end())
            alts.emplace_back(std::move(t), sc.value);
        else
            it->second = sc.value;
    }
    return alts;
}

const char* completion_reason(const Dopt& opt, const Dres& res, bool matched_stop, bool budget_len,
                              bool constrained) {
    const Sz n = res.output_token_ids.size();
    const Sz bud = static_cast<Sz>(opt.max_new_tokens);
    const bool stp = n != 0U && opt.stops_at(res.output_token_ids.back());
    if (res.finish_reason == DecoderFinishReason::constraint && constrained && n != 0U && n <= bud)
        return budget_len && n == bud && !stp ? "length" : "stop";
    if (res.finish_reason == DecoderFinishReason::stop && (stp || matched_stop) && n <= bud)
        return "stop";
    if (res.finish_reason == DecoderFinishReason::length && !stp &&
        (n == bud || (opt.incremental_kv && n != 0U && n < bud)))
        return "length";
    throw std::logic_error(budget_len ? "Decoder returned an inconsistent /generate result"
                                      : "Decoder returned an inconsistent completion");
}

void complete_text(const Socket& c, const TextRequest& r, const Tok& tok, Bsvc& svc, int slot) {
    if (disconnected(c))
        return;
    EventStream st(c);
    TextResponse rp(c, st, tok, r, r.prompt);
    const bool bg = rp.re != nullptr && ro_ctl(*rp.re, 0);
    if (rp.re != nullptr && bg && !ro_ctl(*rp.re, 3))
        return;
    DecoderCallbacks cb{};
    cb.on_token = [&](int id) { return rp.token(id); };
    cb.is_cancelled = [&] { return rp.cancelled(); };
    cb.on_admitted = [&] { return rp.start(); };
    cb.on_stream_poll = [&] { return bg ? !rp.cancelled() : st.poll(); };
    if (r.stream && !bg)
        cb.on_wave_batch = [&](int op) {
            if (!st.wave(op))
                return false;
            if (rp.an)
                rp.an->wave(op);
            if (rp.re)
                ro_wave(*rp.re, op);
            return true;
        };
    cb.buffer_decode_output = r.stream && !r.anthropic && rp.re == nullptr && !r.media &&
                              r.stop_text.empty() && svc.uses_mtp();
    if (r.options.generated_top_logprobs >= 0)
        cb.on_scored_token = [&](int id, const ScoreRow& sc) { return rp.token(id, &sc); };
    if (rp.an && r.stream) {
        cb.on_admitted = {};
        cb.on_prompt_admitted = [&](Sz cached) {
            rp.an->cached = cached;
            return true;
        };
    }
    try {
        Opt<Dopt> opt;
        if (!r.stop_text.empty()) {
            opt = r.options;
            opt->text_stop = rp.text_stop();
        }
        const auto& eff = opt ? *opt : r.options;
        const auto res =
            r.media ? vision_generate(tok.get(), svc, slot, *r.media, r.prompt, eff, cb,
                                      r.model_constraint, c.dp_rank())
                    : svc.generate(slot, r.prompt, eff, cb, c.dp_rank(), r.model_constraint);
        if (res.finish_reason != DecoderFinishReason::cancelled && !rp.cancelled())
            rp.finish(res, res.output_token_ids.size());
    } catch (const std::exception& err) {
        handle_text_err(c, st, rp, bg, err);
    }
}

void complete_api(const Socket& c, Bsvc& svc, int slot, const Tok& tok, Sv body, int mode) {
    if (mode == 1) {
        complete_chat_req(c, svc, slot, tok, body, false);
        return;
    }
    if (mode == 2) {
        try {
            req(!body.empty(), "Field required");
            complete_chat_req(c, svc, slot, tok, body, true);
        } catch (const HttpError& e) {
            want(c, e.status, "invalid_request_error", e.what());
        } catch (const json::ParseError&) {
            want(c, kBad, "invalid_request_error", "Invalid JSON request body");
        } catch (const Inv& e) {
            want(c, kBad, "invalid_request_error", e.what());
        } catch (const std::exception& e) {
            std::cerr << "Messages request failed: " << e.what() << '\n';
            want(c, kErr, "api_error", "Internal server error");
        }
        return;
    }
    svc.rethrow_failure();
    Val parsed;
    try {
        parsed = parse_comp_body(body, tok);
    } catch (const json::ParseError&) {
        bad("Invalid JSON request body");
    }
    if (const auto* t = native_text_body(parsed, tok.get().model_name()); t != nullptr) {
        c.check_dp_rank(get(*t, "data_parallel_rank"));
        complete_openai(c, parse_text_request(*t, tok), tok, svc, slot);
        return;
    }
    const auto r = parse_benchmark(parsed.object());
    EventStream st(c);
    bool first = true;
    DecoderCallbacks cb{};
    cb.is_cancelled = [&] { return disconnected(c); };
    cb.on_admitted = [&] { return st.start(); };
    cb.on_stream_poll = [&] { return st.poll(); };
    cb.on_wave_batch = wave_batch(st);
    cb.buffer_decode_output = true;
    cb.on_token = [&](int id) {
        return st.start() &&
               st.write(bench_ev(id, std::exchange(first, false) ? &r.prompt : nullptr, nullptr));
    };
    try {
        const auto res = svc.generate(slot, r.prompt, r.options, cb, c.dp_rank());
        if (res.finish_reason == DecoderFinishReason::cancelled)
            return;
        const Sz n = res.output_token_ids.size();
        const auto* reason = completion_reason(r.options, res, false);
        if (st.start() && st.write(bench_ev(kNo, n == 0U ? &r.prompt : nullptr, reason)))
            end_stream(st, "{", Usage{r.prompt.size(), n, res.cached_prompt_tokens}, false);
    } catch (const std::exception& err) {
        completion_failure(st, err);
    }
}

}
