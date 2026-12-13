#include "sglang/serving_http/endpoints.h"
#include "sglang/utf8.h"
#include <charconv>
#include <cmath>

namespace sglang::serving_http {
namespace {

using json::get;
using std::span;

constexpr auto arr = [](auto... xs) { return std::array{xs...}; };
constexpr auto is_t = [](const Val* v) { return v != nullptr && v->boolean() == true; };
constexpr auto is_dsv41 = [](const Tokenizer& t) {
    return t.profile().tool_call_parser == "deepseek_v41";
};
constexpr auto tos = [](auto x) { return std::to_string(x); };
constexpr auto p_bgt = [](Sz n) {
    return "Prompt and output budget must fit the " + tos(n) + "-token context";
};
constexpr auto p_bytes = [](const Tokenizer& t) {
    return static_cast<Sz>(is_dsv41(t) ? 16 : 1) << 20U;
};
constexpr auto rfld = [](const JObj& o, Sv k, bool ign) -> const Val* {
    const auto* v = get(o, k);
    return v != nullptr && !(ign && v->is_null()) ? v : nullptr;
};
constexpr auto req_p = [](const auto* p, const Str& m) -> const auto& {
    if (p == nullptr)
        throw Inv(m);
    return *p;
};

constexpr Sv kTextOpts =
    "model max_tokens min_tokens stream stream_options ignore_eos stop_token_ids stop "
    "return_token_ids logprobs seed logit_bias ebnf regex response_format cache_salt top_k "
    "frequency_penalty presence_penalty repetition_penalty temperature top_p min_p";

bool rbool(const JObj& o, Sv k, bool def = false, bool ign = false) {
    const auto* v = rfld(o, k, ign);
    if (v == nullptr)
        return def;
    const auto b = v->boolean();
    req(b.has_value(), "Expected boolean " + Str(k));
    return b.value_or(false);
}

int tbudget(const Val& v, Sz ctx, const char* e = "Expected a nonnegative integer max_tokens") {
    const auto b = need_u64(v, e);
    req(b < ctx, p_bgt(ctx));
    return static_cast<int>(b);
}

Str echo_text(const Val& in, const Vec<int>& ids, const Tokenizer& tok) {
    if (const auto s = in.string())
        return Str(*s);
    Utf8Stream u;
    Str out;
    for (const int id : ids)
        out += u.push(tok.piece(id, true));
    return out + u.finish();
}

void set_stops(const JObj& o, Dopt& opt, const Tokenizer& tok, bool ign = false) {
    opt.ignore_eos = rbool(o, "ignore_eos", false, ign);
    const bool keep = !opt.ignore_eos || opt.min_new_tokens > 0;
    if (const auto& e = tok.profile().eos_tokens; keep)
        opt.additional_stop_token_ids.insert(e.begin(), e.end());
    const auto* v = rfld(o, "stop_token_ids", ign);
    if (v == nullptr)
        return;
    const auto* em = "Expected an array of stop token IDs";
    const auto& st = need_arr(*v, em);
    req(st.size() <= tok.vocab_size(), em);
    for (const auto& it : st) {
        const auto* te = "Stop token ID falls outside the vocabulary";
        const auto id = need_u64(it, te);
        req(id < tok.vocab_size(), te);
        if (keep)
            opt.additional_stop_token_ids.insert(static_cast<int>(id));
    }
}

Vec<Str> stop_text(const JObj& o, bool nat = false) {
    Vec<Str> st;
    const auto* v = get(o, "stop");
    if (v == nullptr)
        return st;
    const auto* em = nat ? "Expected a stop string" : "Expected a nonempty stop string";
    const auto add = [&](const Val& it) {
        const auto s = need_sv(it, em);
        req(nat || !s.empty(), em);
        st.emplace_back(s);
    };
    const auto* a = v->array();
    if (a == nullptr) {
        add(*v);
        return st;
    }
    req(!nat || a->size() <= 32, "At most 32 stop strings are allowed");
    for (const auto& it : *a)
        add(it);
    return st;
}

Opt<double> snum_val(const Val& v) {
    if (const auto* w = v.wide_integer(); w != nullptr) {
        double p = 0;
        const auto* e = w->digits.data() + w->digits.size();
        if (const auto r = std::from_chars(w->digits.data(), e, p);
            r.ec == std::errc{} && r.ptr == e)
            return p;
    }
    return v.number();
}

void set_logit_bias(const JObj& o, Dopt& opt, TokenId vsz) {
    const auto* v = get(o, "logit_bias");
    if (v == nullptr)
        return;
    std::map<int, float> ent;
    const auto read = [&](const auto& fs) {
        const auto km = "logit_bias keys must be token IDs in [0, " + tos(vsz) + ")";
        for (const auto& [rk, it] : fs) {
            const Sv s(rk);
            const auto f = s.find_first_not_of(" \t\n\r\f\v");
            req(f != Sv::npos, km);
            auto k = s.substr(f, s.find_last_not_of(" \t\n\r\f\v") - f + 1);
            if (k.front() == '+') {
                k.remove_prefix(1);
                req(!k.empty() && k.front() >= '0' && k.front() <= '9', km);
            }
            int tok = -1;
            const auto [p, ec] = std::from_chars(k.data(), k.data() + k.size(), tok);
            req(ec == std::errc{} && p == k.data() + k.size() && tok >= 0 &&
                    static_cast<U64>(tok) < vsz,
                km);
            const auto b = snum_val(it);
            req(b && std::isfinite(*b) && std::abs(*b) <= 1e30,
                "logit_bias values must be finite numbers in [-1e30, 1e30]");
            ent[tok] = static_cast<float>(*b);
        }
    };
    if (const auto* fs = v->ordered_object(); fs != nullptr)
        read(*fs);
    else if (const auto* fo_map = v->object(); fo_map != nullptr)
        read(*fo_map);
    else
        bad("logit_bias must be an object mapping token IDs to numbers");
    Vec<DecoderLogitBias> act;
    for (const auto& [tok, b] : ent)
        if (b != 0)
            act.push_back({tok, b});
    if (!act.empty())
        opt.logit_bias = std::make_shared<const Vec<DecoderLogitBias>>(std::move(act));
}

struct SNum {
    Sv k;
    double lo;
    double hi;
    const char* err;
    bool ex_lo = false;
    bool wide = true;
};

constexpr double kMaxD = std::numeric_limits<double>::max();
constexpr SNum kSNums[] = {
    SNum{"frequency_penalty", -2, 2, "frequency_penalty must be a finite number in [-2, 2]"},
    SNum{"presence_penalty", -2, 2, "presence_penalty must be a finite number in [-2, 2]"},
    SNum{"repetition_penalty", 0, 2, "repetition_penalty must be a finite number in (0, 2]", true},
    SNum{"temperature", 0, kMaxD, "temperature must be finite and nonnegative"},
    SNum{"top_p", 0, 1, "top_p must be in (0, 1]", true, false},
    SNum{"min_p", 0, 1, "min_p must be in [0, 1]", false, false},
};

enum class SIn { defaults, text, native };

void set_sampling(const JObj& o, Dopt& opt, TokenId vsz, SIn in = SIn::defaults) {
    const bool nat = in == SIn::native;
    opt.frequency_penalty = opt.presence_penalty = 0;
    const auto dst = arr(&opt.frequency_penalty, &opt.presence_penalty, &opt.repetition_penalty,
                         &opt.temperature, &opt.top_p, &opt.min_p);
    for (Sz i = 0; i < std::size(kSNums); ++i) {
        const auto& f = kSNums[i];
        if (const auto* v = rfld(o, f.k, nat || (in == SIn::defaults && i == 2U)); v != nullptr) {
            const double x = (f.wide ? snum_val(*v) : v->number())
                                 .value_or(std::numeric_limits<double>::quiet_NaN());
            req(std::isfinite(x) && x >= f.lo && x <= f.hi && (!f.ex_lo || x != f.lo), f.err);
            *dst[i] = x;
        }
    }
    if (const auto* v = rfld(o, "top_k", nat); v != nullptr) {
        const auto pos = v->unsigned_integer();
        const auto* w = v->wide_integer();
        if (v->signed_integer() == -1)
            opt.top_k = -1;
        else if (pos && *pos > 0)
            opt.top_k = static_cast<int>(std::min<U64>(*pos, vsz));
        else if (w != nullptr && !w->digits.empty() && w->digits.front() != '-')
            opt.top_k = static_cast<int>(vsz);
        else
            bad("top_k must be -1 or a positive integer");
    }
    if (const auto* v = rfld(o, nat ? "sampling_seed" : "seed", true); v != nullptr) {
        opt.seed = v->signed_integer();
        if (const auto p = v->unsigned_integer(); p && *p <= std::numeric_limits<I64>::max())
            opt.seed = static_cast<I64>(*p);
        req(opt.seed.has_value(),
            Str(nat ? "sampling_seed" : "seed") + " must be a signed 64-bit integer");
    }
}

const Val* resp_schema(const Val* v) {
    if (v == nullptr)
        return nullptr;
    const auto& o = need_obj(*v, "response_format must be a JSON object");
    const auto ty = json::get_string(o, "type");
    if (ty == "text") {
        req(o.size() == 1, "response_format type text accepts no extra fields");
        return nullptr;
    }
    if (ty == "json_object") {
        req(o.size() == 1, "response_format type json_object accepts no extra fields");
        static const Val kObj = Val(JObj{{"type", Val("object")}});
        return &kObj;
    }
    req(ty == "json_schema" && o.size() == 2,
        "Unsupported response_format type; expected text, json_object, or json_schema");
    const auto& js = req_p(as_obj(get(o, "json_schema")),
                           "response_format.json_schema must be an object with a schema");
    for (const auto& [k, f] : js)
        req(has_w("name description strict schema", k),
            "Unsupported response_format.json_schema field: " + k);
    return &req_p(get(js, "schema"), "response_format.json_schema.schema is required");
}

std::pair<Sv, Str> pick_constraint(const JObj& o, bool nat) {
    Sv kind;
    Str src;
    const auto* sc = nat ? nullptr : resp_schema(get(o, "response_format"));
    if (sc != nullptr) {
        kind = "json_schema";
        src = chat_template_json(*sc, false);
    }
    for (const auto* f : {"json_schema", "regex", "ebnf"}) {
        const auto* v = (!nat && Sv(f) == "json_schema") ? nullptr : rfld(o, f, nat);
        if (v == nullptr)
            continue;
        const auto t = v->string();
        if (nat) {
            req(t.has_value(), (Sv(f) == "regex" ? Str("regex") : "sampling_params." + Str(f)) +
                                   " must be a string");
            if (t.value_or("").empty())
                continue;
            req(kind.empty(), "Use one of sampling_params.regex, sampling_params.json_schema and "
                              "sampling_params.ebnf");
        } else {
            req(kind.empty(), sc != nullptr ? "Use one of response_format, regex and ebnf"
                                            : "Use one of regex and ebnf");
            req(t.has_value(), Str(f) + " must be a string");
        }
        kind = f;
        src = Str(t.value_or(""));
    }
    return {kind, std::move(src)};
}

ModelConstraint compile_constraint(const JObj& o, const Tokenizer& tok, const Dopt& opt,
                                   bool nat = false) {
    const auto [kind, src] = pick_constraint(o, nat);
    if (kind.empty())
        return {};
    const auto nm = kind == "json_schema" ? Sv("JSON Schema") : kind;
    req(!opt.ignore_eos && rfld(o, "stop_token_ids", nat) == nullptr,
        Str(nm) + " requires model EOS stops without stop_token_ids overrides");
    std::int32_t ty = SGLANG_CONSTRAINT_EBNF;
    if (kind == "json_schema")
        ty = SGLANG_CONSTRAINT_JSON_SCHEMA;
    else if (kind == "regex")
        ty = SGLANG_CONSTRAINT_REGEX;
    if (nat && ty == SGLANG_CONSTRAINT_JSON_SCHEMA)
        pjson(src, "sampling_params.json_schema must contain valid JSON");
    const auto c = tok.compile_constraint(ty, src);
    const Str em = nat ? "max_new_tokens cannot complete " +
                             (kind == "ebnf" ? Str("an ebnf choice") : "the " + Str(nm))
                       : Str(Tokenizer::budget_error(c));
    req(opt.max_new_tokens >= Tokenizer::minimum_tokens(c), em);
    return c;
}

void set_salt(const Val& v, Dopt& opt) {
    const auto* em = "Expected a cache_salt string of up to 256 bytes";
    const auto s = need_sv(v, em);
    req(s.size() <= decoder_prefix_max_salt_bytes, em);
    opt.prefix_cache_salt = Str(s);
}

TextRequest text_options(const JObj& o, const Tok& tok, bool chat) {
    TextRequest r;
    auto& opt = r.options;
    const auto& m = tok.get();
    const auto ctx = m.context_limit();
    const auto* ch = get(o, "n");
    const auto n = ch != nullptr ? ch->unsigned_integer().value_or(0) : 1;
    req(n >= 1 && n <= 4, "Expected n between 1 and 4");
    r.chat = chat;
    r.choices = n;
    r.stream = rbool(o, "stream");
    r.return_token_ids = rbool(o, "return_token_ids");
    opt = chat ? tok.chat_sampling_defaults() : Dopt{};
    if (!chat)
        opt.temperature = 1.0;
    const auto* b = get(o, "max_tokens");
    opt.incremental_kv = chat && !has(b);
    opt.max_new_tokens = 0;
    if (!opt.incremental_kv)
        opt.max_new_tokens = b != nullptr ? tbudget(*b, ctx) : 16;
    if (const auto* mn = get(o, "min_tokens"); mn != nullptr)
        opt.min_new_tokens = tbudget(*mn, ctx, "Expected a nonnegative integer min_tokens");
    if (const auto* v = get(o, "stream_options"); v != nullptr) {
        const auto* so = v->object();
        req(r.stream && so != nullptr && so->size() == 1 &&
                json::get_boolean(*so, "include_usage").has_value(),
            "Expected stream_options.include_usage for a stream");
        r.include_usage = rbool(*so, "include_usage");
    }
    set_stops(o, opt, m);
    r.stop_text = stop_text(o);
    set_sampling(o, opt, m.vocab_size(), chat ? SIn::defaults : SIn::text);
    set_logit_bias(o, opt, m.vocab_size());
    set_cache_salt(o, opt);
    const auto* en = get(o, "logprobs");
    const auto top = logprob_width(chat ? get(o, "top_logprobs") : en);
    req(top.has_value(),
        chat ? "Expected integer top_logprobs in [0, 20]" : "Expected integer logprobs in [0, 20]");
    const bool en_lp = chat ? rbool(o, "logprobs") : has(en);
    opt.generated_top_logprobs = en_lp ? top.value_or(0) : -1;
    req(opt.generated_top_logprobs < 0 || !opt.samples(),
        "Generated logprobs require greedy sampling");
    return r;
}

void finish_options(TextRequest& r, const JObj& o, const Tok& tok) {
    auto& opt = r.options;
    const auto ctx = tok.get().context_limit();
    if (opt.incremental_kv) {
        req(r.prompt.size() < ctx, p_bgt(ctx));
        opt.max_new_tokens = static_cast<int>(ctx - r.prompt.size());
    }
    req(opt.min_new_tokens <= opt.max_new_tokens, "min_tokens must not exceed max_tokens");
    r.model_constraint = compile_constraint(o, tok.get(), opt);
    req(opt.generated_top_logprobs < 0 || r.model_constraint == nullptr,
        "Generated logprobs do not support response constraints");
    req(r.model_constraint == nullptr || r.stop_text.empty(),
        "Text stops cannot be combined with a response constraint");
}

void enc_prompt(Vec<int>& out, int mn, Sv p, const Tokenizer& m, span<const Sz> bnd,
                span<const SglangTokenLiteralV2> lits) {
    try {
        m.append_encoded(out, p, m.context_limit() - mn, bnd, lits);
    } catch (const std::length_error&) {
        bad(p_bgt(m.context_limit()));
    }
}

int ret_end(const Tokenizer& m, Sv p, span<const int> toks, Sz bnd) {
    if (bnd == 0 || bnd >= p.size() || toks.empty())
        return 0;
    const auto op = p.substr(bnd);
    Vec<int> open;
    try {
        m.append_encoded(open, op, toks.size(), {});
    } catch (const std::length_error&) {
        return 0;
    }
    if (open.empty() || open.size() >= toks.size() ||
        !std::ranges::equal(toks.last(open.size()), open))
        return 0;
    const auto mk = m.piece(open.front(), false);
    if (mk.empty() || !op.starts_with(mk) ||
        (!m.piece(open.front(), true).empty() && !(is_dsv41(m) && mk == "<｜Assistant｜>")))
        return 0;
    return static_cast<int>(toks.size() - open.size());
}

Vec<int> tok_prompt(const Tokenizer& tok, const Val& in, int mn, const char* se, const Str& te,
                    bool emp = false) {
    const auto& ts = need_arr(in, se);
    req(!ts.empty() || emp, se);
    req(ts.size() <= tok.context_limit() - mn, p_bgt(tok.context_limit()));
    Vec<int> p;
    p.reserve(ts.size());
    for (const auto& v : ts) {
        const auto id = need_u64(v, te.c_str());
        req(id < tok.vocab_size(), te);
        p.push_back(static_cast<int>(id));
    }
    return p;
}

Vec<int> comp_prompt(const Val& in, bool text, int mn, const Tokenizer& m) {
    if (!text)
        return tok_prompt(m, in, mn, "Expected a nonempty array of prompt token IDs",
                          "Prompt token IDs must be integers in [0, " + tos(m.vocab_size()) + ")");
    const auto p = in.string().value_or("");
    const auto lim = p_bytes(m);
    req(!p.empty() && p.size() <= lim,
        "Expected a nonempty prompt string of up to " + tos(lim) + " bytes");
    Vec<int> ids;
    enc_prompt(ids, mn, p, m, {}, {});
    return ids;
}

constexpr Sz kMaxL = decoder_batch_max_lanes;

Sz parse_n(const Val* q) {
    const auto* uo = as_obj(q);
    const auto* v = uo != nullptr ? get(*uo, "n") : nullptr;
    if (v == nullptr || v->is_null())
        return 1;
    const auto n = need_u64(*v, "Expected an integer sampling_params.n in [1, 32]");
    req(n > 0 && n <= kMaxL, "Expected an integer sampling_params.n in [1, 32]");
    return static_cast<Sz>(n);
}

const Arr* generate_parameter_list(const Val* v, Sz n, bool str) {
    const auto* ls = as_arr(v);
    const auto ok = [&](const Val& it) {
        return str ? it.string().has_value() : it.object() != nullptr;
    };
    chk(ls == nullptr || (ls->size() == n && std::ranges::all_of(*ls, ok)), kBad,
        str ? "Expected one cache_salt string per batch item"
            : "Expected one sampling_params object per batch item");
    return ls;
}

BatchPrompt gen_opts(const Val* params, const Tokenizer& m) {
    BatchPrompt r;
    auto& opt = r.options;
    opt.max_new_tokens = 128;
    opt.temperature = 1.0;
    const auto* o = as_obj(params);
    req(o != nullptr || !has(params), "Expected one sampling_params object");
    const JObj empty;
    const auto& s = o != nullptr ? *o : empty;
    for (const auto& [k, p] : s) {
        if (k == "min_new_tokens") {
            if (!p.is_null())
                opt.min_new_tokens =
                    tbudget(p, m.context_limit(),
                            "Expected a nonnegative integer sampling_params.min_new_tokens");
        } else if (k == "max_new_tokens") {
            opt.max_new_tokens =
                tbudget(p, m.context_limit(),
                        "Expected a finite nonnegative integer sampling_params.max_new_tokens");
        } else {
            req(has_w("n stop sampling_seed ignore_eos stop_token_ids logit_bias regex json_schema "
                      "ebnf no_stop_trim skip_special_tokens min_new_tokens top_k "
                      "frequency_penalty presence_penalty repetition_penalty temperature top_p "
                      "min_p",
                      k),
                "Unsupported /generate sampling parameter: " + k);
        }
    }
    req(opt.min_new_tokens <= opt.max_new_tokens,
        "sampling_params.min_new_tokens must not exceed max_new_tokens");
    set_sampling(s, opt, m.vocab_size(), SIn::native);
    set_logit_bias(s, opt, m.vocab_size());
    set_stops(s, opt, m, true);
    r.model_constraint = compile_constraint(s, m, opt, true);
    r.no_stop_trim = rbool(s, "no_stop_trim", false, true);
    r.skip_special_tokens = rbool(s, "skip_special_tokens", true, true);
    return r;
}

constexpr auto gen_stops = [](const Val* p, const Tokenizer& m) {
    const auto* o = as_obj(p);
    const auto st = o != nullptr ? stop_text(*o, true) : Vec<Str>{};
    return st.empty() ? nullptr
                      : std::make_shared<NativeTextStops>(NativeTextStops{&m, TextStops(st)});
};

const Val* gen_lp_fld(const GenerateInput& in, Sv k, Sz i) {
    const auto* v = get(in.fields, k);
    if (const auto* l = as_arr(v); l != nullptr) {
        req(in.batch && l->size() == in.count, "Expected one " + Str(k) + " per batch item");
        return &(*l)[i];
    }
    return v;
}

void gen_lp_opts(const GenerateInput& in, Sz i, BatchPrompt& it) {
    const auto* en = gen_lp_fld(in, "return_logprob", i);
    const auto* st = gen_lp_fld(in, "logprob_start_len", i);
    const auto* tx = get(in.fields, "return_text_in_logprobs");
    const auto cnt = logprob_width(gen_lp_fld(in, "top_logprobs_num", i));
    req(!has(en) || en->boolean().has_value(), "Expected boolean return_logprob");
    req(cnt.has_value(), "Expected integer top_logprobs_num in [0, 20]");
    req(!has(tx) || tx->boolean().has_value(), "Expected boolean return_text_in_logprobs");
    if (!is_t(en))
        return;
    if (has(st) && st->signed_integer() != -1) {
        const auto off = need_u64(*st, "Invalid logprob_start_len");
        req(off <= it.prompt.size(), "Invalid logprob_start_len");
        it.options.score_prompt = off < it.prompt.size();
        it.options.prompt_logprob_start = static_cast<int>(off);
    }
    req(it.model_constraint == nullptr, "Generated logprobs do not support response constraints");
    req(!it.options.samples(), "return_logprob requires greedy sampling");
    it.options.generated_top_logprobs = cnt.value_or(0);
    it.return_text_in_logprobs = is_t(tx);
}

void encode_gen_item(const GenerateInput& in, const Val& src, const Tokenizer& m, int occ,
                     const Vec<int>* hist, BatchPrompt& it) {
    if (in.text) {
        const auto lim = p_bytes(m);
        const auto msg = "Expected one nonempty text string of up to " + tos(lim) + " bytes";
        const auto s = need_sv(src, msg.c_str());
        req((!s.empty() || hist != nullptr) && s.size() <= lim, msg);
        if (!s.empty())
            enc_prompt(it.prompt, occ, s, m, {}, {});
    } else {
        it.prompt = tok_prompt(
            m, src, occ, "Expected one nonempty flat array of input_ids",
            "input_ids must contain integers in [0, " + tos(m.vocab_size()) + ")", hist != nullptr);
    }
    if (hist != nullptr) {
        it.prompt.insert(it.prompt.begin(), hist->begin(), hist->end());
        req(!it.prompt.empty(),
            "A session request must contain input tokens after restoring history.");
    }
}

JObj collect_chat_opts(const Obj& norm, const Tok& tok, bool has_media) {
    JObj opts;
    for (const auto& [k, v] : norm) {
        if (const auto* a = v.ordered_object(); k == "stream_options" && a != nullptr) {
            JObj so;
            for (const auto& [sk, sv] : *a)
                so.emplace(sk, sv);
            opts.emplace(k, Val(std::move(so)));
        } else if (k == "max_completion_tokens") {
            if (!v.is_null())
                opts.insert_or_assign("max_tokens", v);
        } else if (v.is_null() && ((has_w(kTextOpts, k) &&
                                    !has_w("model stream ignore_eos return_token_ids", k)) ||
                                   k == "top_logprobs")) {
        } else if (has_w(kTextOpts, k) || has_w("top_logprobs n", k)) {
            opts.emplace(k, v);
        } else if (has_media && k == "add_special_tokens") {
            req(v.boolean() == false, "Decoded media chat requires add_special_tokens=false");
        } else {
            req(has_w("messages tools tool_choice add_generation_prompt separate_reasoning "
                      "stream_reasoning parallel_tool_calls",
                      k) ||
                    (k == "data_parallel_rank" && is_dsv41(tok.get())) ||
                    tok.chat_template().is_option(k),
                "Unsupported chat completion option: " + k);
        }
    }
    return opts;
}

}

TextStops::TextStops(const Vec<Str>& stops) {
    for (const auto& t : stops) {
        Pattern p{t, Vec<std::uint32_t>(t.size())};
        for (Sz i = 1; i < t.size(); ++i) {
            auto k = p.border[i - 1];
            while (k != 0 && t[i] != t[k])
                k = p.border[k - 1];
            p.border[i] = k + static_cast<std::uint32_t>(t[i] == t[k]);
        }
        patterns.push_back(std::move(p));
    }
}

TextStopMatcher::TextStopMatcher(const TextStops& stops)
    : stops_(&stops), states_(stops.patterns.size()) {
}

void TextStopMatcher::push(Sv t) {
    for (Sz i = 0; i < states_.size(); ++i) {
        const auto& p = stops_->patterns[i];
        auto& s = states_[i];
        if (p.text.empty()) {
            s.start = s.end = 0;
            continue;
        }
        for (Sz j = 0; j < t.size(); ++j) {
            while (s.prefix != 0 && t[j] != p.text[s.prefix])
                s.prefix = p.border[s.prefix - 1];
            s.prefix += static_cast<Sz>(t[j] == p.text[s.prefix]);
            if (s.prefix == p.text.size()) {
                if (!s.start) {
                    s.end = seen_ + j + 1;
                    s.start = s.end - s.prefix;
                }
                s.prefix = p.border[s.prefix - 1];
            }
        }
    }
    seen_ += t.size();
}

Opt<Sz> TextStopMatcher::match(bool ord) const {
    Opt<Sz> b;
    for (Sz i = 0; i < states_.size(); ++i)
        if (states_[i].start) {
            if (ord)
                return i;
            if (!b || states_[i].start < states_[*b].start)
                b = i;
        }
    return b;
}

Sz TextStopMatcher::bytes() const {
    return seen_;
}

bool TextStopMatcher::has_match(Sz i) const {
    return states_[i].start.has_value();
}

Sz TextStopMatcher::matched_start(Sz i) const {
    return states_[i].start.value_or(seen_);
}

Sz TextStopMatcher::matched_end(Sz i) const {
    return states_[i].end;
}

Sz TextStopMatcher::safe_end() const {
    auto e = seen_;
    for (const auto& s : states_)
        e = std::min({e, seen_ - s.prefix, s.start.value_or(seen_)});
    return e;
}

TextStopBuffer::TextStopBuffer(const TextStops& stops) : matcher_(stops) {
}

void TextStopBuffer::push(Sv t) {
    matcher_.push(t);
    pending_ += t;
}

Opt<Sz> TextStopBuffer::match() const {
    return matcher_.match(false);
}

bool TextStopBuffer::pending() const {
    return offset_ < pending_.size();
}

Str TextStopBuffer::take(bool fin, Opt<Sz> m, bool inc) {
    auto e = fin ? matcher_.bytes() : matcher_.safe_end();
    if (m && matcher_.has_match(*m))
        e = inc ? matcher_.matched_end(*m) : matcher_.matched_start(*m);
    auto out = pending_.substr(offset_, e - consumed_);
    offset_ += out.size();
    consumed_ = e;
    if (fin || m)
        pending_.clear();
    else if (offset_ >= pending_.size() - offset_)
        pending_.erase(0, offset_), offset_ = 0;
    return out;
}

TokenTextStop::TokenTextStop(std::shared_ptr<const TextStops> stops)
    : stops_(std::move(stops)), matcher_(*stops_) {
}

void TokenTextStop::push(Sv piece, bool term) {
    matcher_.push(utf8_.push(piece));
    if (term)
        matcher_.push(utf8_.finish());
}

int TokenTextStop::match_native(const Tokenizer& tok, const int* ids, int n, bool term,
                                Opt<Sz>& m) {
    std::array<Sz, decoder_max_mtp_steps + 2> ends{};
    for (int i = 0; i < n; ++i) {
        push(tok.piece(ids[i], false), term && i + 1 == n);
        ends[i] = matcher_.bytes();
    }
    m = matcher_.match(true);
    return !m ? 0
              : 1 + static_cast<int>(
                        std::lower_bound(ends.begin(), ends.begin() + n, matcher_.matched_end(*m)) -
                        ends.begin());
}

Opt<Sz> TokenTextStop::match(bool ord) const {
    return matcher_.match(ord);
}

CompletionTokenizer::CompletionTokenizer(SglangCapabilityV1 m)
    : tokenizer_(m), chat_template_(tokenizer_) {
}

const Tokenizer& CompletionTokenizer::get() const noexcept {
    return tokenizer_;
}

const ChatTemplate& CompletionTokenizer::chat_template() const noexcept {
    return chat_template_;
}

ChatParsers CompletionTokenizer::chat_parsers() const noexcept {
    return ChatParsers{
        tokenizer_.profile().reasoning_enabled(),
        tokenizer_.profile().tool_calls_enabled(),
    };
}

const DecoderOptions& CompletionTokenizer::chat_sampling_defaults() const {
    std::call_once(sampling_loaded_, [this] {
        auto d = std::make_unique<DecoderOptions>();
        d->temperature = 1.0;
        if (const auto src = tokenizer_.profile().use_model_sampling_defaults()
                                 ? tokenizer_.generation_config()
                                 : Str{};
            !src.empty()) {
            const auto cfg = json::parse(src);
            const auto* o = cfg.object();
            if (o == nullptr)
                throw Run("Expected a checkpoint generation config object");
            set_sampling(*o, *d, tokenizer_.vocab_size());
            d->seed.reset();
        }
        sampling_defaults_ = std::move(d);
    });
    return *sampling_defaults_;
}

Opt<int> logprob_width(const Val* v) {
    if (!has(v))
        return 0;
    const auto w = v->unsigned_integer();
    return w && *w <= decoder_max_generated_top_logprobs ? Opt<int>(static_cast<int>(*w)) : kNo;
}

TextCompletionRequest parse_text_request(const JObj& o, const Tok& tok) {
    const auto& m = tok.get();
    for (const auto& [k, v] : o)
        req(has_w("prompt n echo", k) || has_w(kTextOpts, k) ||
                (k == "data_parallel_rank" && is_dsv41(m)),
            "Unsupported text completion option: " + k);
    req(json::get_string(o, "model") == m.model_name(),
        "Expected model " + Str(m.model_name()) +
            (json::get_string(o, "prompt").has_value() ? " for a string prompt" : ""));
    const auto* p = get(o, "prompt");
    const auto* l = as_arr(p);
    req(p != nullptr && (p->string().has_value() || (l != nullptr && !l->empty())),
        "Expected a nonempty prompt string or array");
    TextCompletionRequest comp;
    auto& r = comp.request;
    r = text_options(o, tok, false);
    auto& opt = r.options;
    const bool echo = rbool(o, "echo");
    opt.score_prompt = echo && opt.generated_top_logprobs > 0;
    if (l != nullptr && (l->front().string().has_value() || l->front().array() != nullptr)) {
        const int b = opt.max_new_tokens;
        req(r.choices <= 1, "Multiple choices require a single completion prompt");
        req(l->size() <= decoder_batch_max_lanes, "Expected 1 to 32 completion batch items");
        req(l->size() * b <= m.context_limit(),
            "Batch output budgets must total at most " + tos(m.context_limit()) + " tokens");
        const bool text = l->front().string().has_value();
        comp.batch.reserve(l->size());
        for (const auto& it : *l) {
            req(text ? it.string().has_value() : it.array() != nullptr,
                "Expected a homogeneous list of text prompts or token ID arrays");
            auto& bp = comp.batch.emplace_back();
            bp.prompt = comp_prompt(it, text, b, m);
            if (echo)
                comp.batch_echoes.push_back(echo_text(it, bp.prompt, m));
        }
    } else if (r.prompt = comp_prompt(*p, l == nullptr, opt.max_new_tokens, m); echo) {
        r.echo = echo_text(*p, r.prompt, m);
    }
    finish_options(r, o, tok);
    for (auto& it : comp.batch) {
        it.options = opt;
        it.model_constraint = r.model_constraint;
    }
    return comp;
}

Vec<BatchPrompt> parse_generate_prompts(const GenerateInput& in, const Tok& tok,
                                        const Vec<int>* hist) {
    const auto& m = tok.get();
    const auto& p = *get(in.fields, in.text ? "text" : "input_ids");
    const auto* params = get(in.fields, "sampling_params");
    const auto* salt = get(in.fields, "cache_salt");
    const auto* list = in.batch ? p.array() : nullptr;
    const auto* plist = as_arr(params);
    const auto* slist = in.indexed() ? generate_parameter_list(salt, in.count, true) : nullptr;
    const auto bcast = plist != nullptr ? BatchPrompt{} : gen_opts(params, m);
    const auto bstops = plist != nullptr ? nullptr : gen_stops(params, m);
    Vec<BatchPrompt> items;
    items.reserve(in.count * in.samples);
    const int n = static_cast<int>(in.samples);
    int rem = m.profile().context_limit;
    const auto hsz = hist != nullptr ? hist->size() : 0;
    for (Sz i = 0; i < in.count; ++i) {
        const auto* ip = plist != nullptr ? &(*plist)[i] : nullptr;
        auto it = ip != nullptr ? gen_opts(ip, m) : bcast;
        auto& opt = it.options;
        if (const auto* isalt = slist != nullptr ? &(*slist)[i] : salt; has(isalt))
            set_salt(*isalt, opt);
        req(opt.max_new_tokens <= rem / n,
            "Batch output budgets must total at most " + tos(m.context_limit()) + " tokens");
        rem -= opt.max_new_tokens * n;
        it.text_stops = ip != nullptr ? gen_stops(ip, m) : bstops;
        req(hsz + opt.max_new_tokens <= m.context_limit(), p_bgt(m.context_limit()));
        encode_gen_item(in, list != nullptr ? (*list)[i] : p, m,
                        opt.max_new_tokens + static_cast<int>(hsz), hist, it);
        gen_lp_opts(in, i, it);
        items.push_back(std::move(it));
        items.insert(items.end(), in.samples - 1, items.back());
    }
    return items;
}

void set_cache_salt(const JObj& o, Dopt& opt) {
    if (const auto* s = get(o, "cache_salt"); s != nullptr)
        set_salt(*s, opt);
}

TextRequest parse_chat_request(const Obj& chat, const Tok& tok, bool media_enabled,
                               bool translated) {
    const auto& m = tok.get();
    auto media = parse_chat_media(chat, media_enabled, m);
    const auto& r = tok.chat_template();
    const auto norm = r.normalize(media ? media->chat : chat);
    const auto opts = collect_chat_opts(norm, tok, media.has_value());
    req(json::get_string(opts, "model") == m.model_name(),
        "Expected model " + Str(m.model_name()) + " for a chat request");
    auto tr = text_options(opts, tok, true);
    auto& opt = tr.options;
    const auto tools = r.select_tools(norm);
    req(tr.choices <= 1 || (!media && tools.tools.empty()),
        "Multiple chat choices support text without tools");
    const auto input = !translated && tools.tools.empty() && (!media || is_dsv41(m))
                           ? r.text_chat_input(norm, opt.generated_top_logprobs >= 0)
                           : ChatInput::http;
    Vec<Sz> bnd;
    Vec<SglangTokenLiteralV2> lits;
    Sz ret = 0;
    const auto p = r.render(norm, input, &tools, &bnd, media ? nullptr : &ret, &lits);
    const auto lim = p_bytes(m);
    req(!p.empty() && p.size() <= lim,
        "Expected a nonempty prompt string of up to " + tos(lim) + " bytes");
    enc_prompt(tr.prompt, opt.max_new_tokens, p, m, bnd, lits);
    opt.prompt_retention_end = ret_end(m, p, tr.prompt, ret);
    if (media) {
        auto& pr = tr.media.emplace();
        pr.template_ids = std::move(tr.prompt);
        try {
            tr.prompt = expand_chat_media(pr, media->parts, m);
        } catch (const std::length_error& e) {
            bad(e.what());
        }
        req(tr.prompt.size() <= m.context_limit() - opt.max_new_tokens,
            "Expanded prompt and output budget must fit the " + tos(m.context_limit()) +
                "-token context");
    } else {
        req(!is_dsv41(m) || !std::ranges::contains(tr.prompt, deepseek_v41_image_token_id),
            "Image placeholders require inline image inputs");
    }
    finish_options(tr, opts, tok);
    const auto& eos = m.profile().eos_tokens;
    const auto& st = opt.additional_stop_token_ids;
    const bool eos_st = st.size() == eos.size() &&
                        std::ranges::all_of(eos, [&](int id) { return st.contains(id); }) &&
                        (!opt.stop_token_id || std::ranges::contains(eos, *opt.stop_token_id));
    auto tc = r.prepare_output(norm, p, tools, media.has_value(), tr.model_constraint != nullptr,
                               eos_st, !tr.stop_text.empty(), tr.chat_output);
    if (input != ChatInput::http)
        tr.chat_output.separate_reasoning = tr.replayable_reasoning =
            input == ChatInput::openai && tr.chat_output.prompt_has_open_think;
    if (tc != nullptr)
        tr.model_constraint = std::move(tc);
    req(opt.generated_top_logprobs < 0 || !tr.chat_output.enabled(),
        "Generated logprobs do not support chat reasoning or tool output parsers");
    return tr;
}

TextRequest parse_chat_request(const Socket& c, Sv body, const Tok& tok, bool anthropic) {
    const auto p = anthropic ? json::parse(body, python_request_json)
                             : pjson(body, "Invalid JSON request body");
    const auto* chat = p.ordered_object();
    if (chat != nullptr)
        c.check_dp_rank(get(*chat, "data_parallel_rank"));
    const bool med = tok.get().profile().has_image_understanding();
    if (anthropic)
        return parse_chat_request(anthropic_messages_chat(p, tok.chat_parsers()), tok, med, true);
    return parse_chat_request(req_p(chat, "Expected a JSON object for a chat request"), tok, med);
}

bool GenerateInput::indexed() const {
    return batch || samples > 1;
}

GenerateInput parse_generate_input(const Socket& c, Sv body, const Tokenizer& m) {
    auto p = pjson(body, "Invalid JSON request body", native_generate_json);
    auto* op = p.object();
    if (op == nullptr)
        bad("Expected a JSON object for /generate");
    auto& o = *op;
    constexpr Sv ok = "text input_ids sampling_params stream cache_salt rid session_params "
                      "return_logprob logprob_start_len top_logprobs_num return_text_in_logprobs";
    for (const auto& [k, v] : o)
        req(has_w(ok, k) || (k == "data_parallel_rank" && (v.is_null() || is_dsv41(m))) ||
                (k == "return_routed_experts" && (v.is_null() || v.boolean() == false)) ||
                ((k == "lora_path" || k == "token_ids_logprob") && v.is_null()),
            "Unsupported /generate field: " + k);
    c.check_dp_rank(get(o, "data_parallel_rank"));
    GenerateInput in;
    if (const auto* st = get(o, "stream"); has(st)) {
        const auto b = st->boolean();
        chk(b.has_value(), "Expected boolean stream");
        in.stream = b.value_or(false);
    }
    const auto [tx, ids] = std::pair{get(o, "text"), get(o, "input_ids")};
    in.text = has(tx);
    chk(in.text != has(ids), kBad, "Provide exactly one of text or input_ids");
    const auto* ls = as_arr(in.text ? tx : ids);
    in.batch = ls != nullptr && (in.text || (!ls->empty() && ls->front().array() != nullptr));
    if (in.batch) {
        chk(!ls->empty() && ls->size() <= kMaxL, kBad, "Expected 1 to 32 /generate batch items");
        in.count = ls->size();
    }
    in.fields = std::move(o);
    const auto* sp = get(in.fields, "sampling_params");
    const auto* pl = generate_parameter_list(sp, in.count, false);
    in.samples = parse_n(pl != nullptr ? &pl->front() : sp);
    req(pl == nullptr ||
            std::ranges::all_of(*pl, [&](const auto& it) { return parse_n(&it) == in.samples; }),
        "sampling_params.n must be the same for all batch items");
    req(in.samples <= kMaxL / in.count, "Expanded /generate batch must have at most 32 items");
    if (in.samples > 1)
        for (const auto* k : arr("return_logprob", "logprob_start_len", "top_logprobs_num"))
            chk(as_arr(get(in.fields, k)) == nullptr,
                Str(k) + " must be a scalar when sampling_params.n > 1");
    chk(pl == nullptr || in.indexed(), kBad, "Expected one sampling_params object");
    return in;
}
}
