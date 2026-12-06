#include "sglang/server/endpoints.h"
#include "sglang/server/tokenization_validation.h"
#include "sglang/utf8.h"
#include <cmath>
#include <set>
#include <tuple>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

namespace sglang::server {
namespace {
using namespace std::string_view_literals;
using json::get;
using std::ranges::all_of;
using D = double;
using LD = long double;
constexpr Sz kMaxI = 256;
constexpr Sz kMaxB = 4ULL << 20;
constexpr auto kSfx = "\n\n"sv;
constexpr auto kTokRng = "Token ID out of range for model vocabulary"sv;
struct ValErr : Inv {
    using Inv::Inv;
};
template <class E = Inv> void ok(bool c, Sv m) {
    if (!c)
        throw E(Str(m));
}
constexpr auto nv = [](bool c, Sv m) { ok<ValErr>(c, m); };
template <class T> const T& nv_opt(const Opt<T>& o, Sv m) {
    if (!o)
        throw ValErr(Str(m));
    return *o;
}
constexpr auto jk = [](auto&&... a) { return j_kv({JVal(std::forward<decltype(a)>(a))...}); };
constexpr auto jo = [](auto&&... a) { return oo({Val(std::forward<decltype(a)>(a))...}); };
constexpr auto cat = [](Str& s, const auto&... a) { (s.append(a), ...); };
constexpr auto is_i = [](const Val& v) { return v.wide_integer() != nullptr; };
constexpr auto is_s = [](const Val& v) { return v.string().has_value(); };
constexpr auto wso = [](Sv s) { return all_of(read_utf8(s), python_whitespace); };
constexpr auto blk = [](const Val* v) {
    return v == nullptr || v->is_null() || (is_s(*v) && wso(*v->string()));
};
constexpr auto nn = [](const JObj& f, Sv k) {
    const auto* v = get(f, k);
    return v != nullptr && !v->is_null() ? v : nullptr;
};
constexpr auto take = [](Sz& r, Sz n, Sz m = 1) {
    return (m == 0U || n <= r / m) && ((r -= n * m), true);
};
constexpr auto is_ids = [](const Val& v) {
    return v.array() != nullptr && all_of(*v.array(), is_i);
};
constexpr auto is_toks = [](const Val& v) {
    return v.array() != nullptr &&
           all_of(*v.array(), [](const Val& e) { return is_s(e) || is_i(e); });
};
bool rbool(const Val* v, Sv k) {
    return v != nullptr && !v->is_null() ? nv_opt(v->boolean(), Str(k) + " must be a boolean")
                                         : false;
}
D ptemp(const Val* v) {
    if (v == nullptr || v->is_null())
        return 1.0;
    const auto t = nv_opt(v->number(), "temperature must be a finite number");
    return nv(std::isfinite(t) && t > 0.0, "temperature must be positive"), t;
}
const Obj& dobj(const Val* v, Sv k) {
    const auto* o = v != nullptr ? v->ordered_object() : nullptr;
    return nv(o != nullptr, Str(k) + " must be a JSON object"), *o;
}
const Arr& dlist(const Val* v, Sv k, Sz lo, Sz hi) {
    const auto* a = v != nullptr ? v->array() : nullptr;
    nv(a != nullptr, Str(k) + " must be a list");
    return nv(a->size() >= lo && a->size() <= hi, Str(k) + " has an invalid number of entries"), *a;
}
Str dstr(const Val* v, Sv k) {
    const auto s = nv_opt(v != nullptr ? v->string() : kNo, Str(k) + " must be a string");
    return nv(!wso(s), Str(k) + " must not be empty"), Str(s);
}
Str dtxt(const Val* v, Sv k, bool rq = true) {
    if (v == nullptr || v->is_null())
        return nv(!rq, Str(k) + " must be text, an object, or an array"), Str{};
    if (const auto s = v->string())
        return nv(!rq || !wso(*s), Str(k) + " must not be empty"), Str(*s);
    return nv(v->ordered_object() != nullptr || v->array() != nullptr,
              Str(k) + " must be text, an object, or an array"),
           chat_template_json(*v, true);
}
constexpr auto chkf = [](const Obj& o, Sv a) {
    for (const auto& [k, _] : o)
        nv(has_w(a, k), "Unsupported field: " + k);
};
Vec<D> probs(const Vec<D>& lps, D t, bool sm) {
    Vec<D> o(lps.size());
    if (!sm || lps.empty())
        return std::ranges::transform(lps, o.begin(), [](D x) { return std::exp(x); }), o;
    const auto top = *std::ranges::max_element(lps);
    LD sum = 0;
    for (Sz i = 0; i < lps.size(); ++i)
        sum += (o[i] = std::exp((lps[i] - top) / t));
    for (auto& v : o)
        v = static_cast<D>(v / sum);
    return o;
}
template <class T> Str narr(const Vec<T>& a) {
    Str o = "[";
    for (Sz i = 0; i < a.size(); ++i) {
        if (i != 0U)
            o += ',';
        if constexpr (std::is_same_v<T, D>)
            o += chat_template_json(Val(a[i]), true);
        else
            o += std::to_string(a[i]);
    }
    return o += ']';
}
struct ScoreReq {
    Str model;
    bool softmax = false, logprobs = false;
    D temp = 1.0;
    Vec<BatchPrompt> prompts;
};
struct ScoreIn {
    const Val *q = nullptr, *single = nullptr;
    const Arr* items = nullptr;
    Sz n = 0;
    bool sq = false;
};
ScoreIn score_items(const JObj& f) {
    const auto [q, it] = std::pair{nn(f, "query"), nn(f, "items")};
    nv(q == nullptr || is_s(*q) || is_ids(*q), "query must be a string or list of token IDs");
    const auto* ia = it != nullptr ? it->array() : nullptr;
    const auto [si, flat, sa, ida] =
        std::tuple{it != nullptr && is_s(*it), it != nullptr && is_ids(*it),
                   ia != nullptr && all_of(*ia, is_s), ia != nullptr && all_of(*ia, is_ids)};
    nv(it == nullptr || si || flat || sa || ida,
       "items must be a string, list of strings, or token IDs");
    ok(q != nullptr, "query is required"), ok(it != nullptr, "items is required");
    const bool sq = q != nullptr && is_s(*q);
    constexpr auto kB = "query and items must both be strings or both be token IDs"sv;
    if (si || flat)
        return ok(sq == si, kB), ScoreIn(q, it, nullptr, 1, sq);
    return ok(ia != nullptr && !ia->empty(), "items must not be empty"), ok(sq ? sa : ida, kB),
           ScoreIn(q, nullptr, ia, ia != nullptr ? ia->size() : 0U, sq);
}
std::shared_ptr<const Vec<int>> label_ids(const Arr& a, bool per, Sz vsz) {
    ok(!a.empty(),
       per ? "per-item label_token_ids must not be empty" : "label_token_ids must not be empty");
    Vec<int> ids;
    ids.reserve(a.size());
    for (const auto& e : a)
        if (const auto s = e.string()) {
            const auto n = nv_opt(detail::scan_integer_text(*s, detail::IntegerSeparators::single),
                                  "label_token_ids must be valid token IDs");
            ok(!n.negative, kTokRng);
            Sz v = 0;
            for (const char c : n.significant)
                if (c >= '0' && c <= '9')
                    ok(v <= (vsz - static_cast<Sz>(c - '0')) / 10, kTokRng),
                        v = (v * 10) + static_cast<Sz>(c - '0');
            ok(v < vsz, kTokRng), ids.push_back(static_cast<int>(v));
        } else {
            const auto id = e.unsigned_integer();
            ok(id && *id < vsz, kTokRng), ids.push_back(static_cast<int>(id.value_or(0)));
        }
    return std::make_shared<const Vec<int>>(std::move(ids));
}
const Arr& score_labels(const JObj& f, Sz n, bool lp, Sz lim, bool& per) {
    const auto* lbl = nn(f, "label_token_ids");
    const auto* la = lbl != nullptr ? lbl->array() : nullptr;
    const bool flat = lbl != nullptr && is_toks(*lbl);
    nv(lbl == nullptr || flat || (la != nullptr && all_of(*la, is_toks)),
       "label_token_ids must be a list of token IDs or per-item token-ID lists");
    ok(la != nullptr, "label_token_ids is required");
    per = !flat,
    ok(!per || la->size() == n, "per-item label_token_ids must match the number of items");
    Sz lr = lim / (lp ? 2 : 1);
    constexpr auto kLm = "Score request exceeds the returned label value budget";
    if (per)
        for (const auto& row : *la)
            ok(take(lr, row.array()->size()), kLm);
    else
        ok(take(lr, la->size(), n), kLm);
    return *la;
}
Vec<int> enc_pair(const ScoreIn& it, const Val& iv, bool first, const Tokenizer& tk, Sz plim) {
    if (it.sq) {
        const auto [qs, is] = std::pair{it.q->string().value_or(""), iv.string().value_or("")};
        const auto ids = tk.encode(first ? Str(is) + Str(qs) : Str(qs) + Str(is), plim);
        return ok(ids.size() <= plim, "Prompt exceeds the model context limit"),
               Vec<int>(ids.begin(), ids.end());
    }
    Vec<int> p;
    for (const auto* v : {first ? &iv : it.q, first ? it.q : &iv}) {
        const auto* a = v->array();
        ok(a != nullptr, "Prompt must be a string or token ID list");
        if (a == nullptr)
            continue;
        ok(a->size() <= plim - p.size(), "Prompt exceeds the model context limit");
        for (const auto& e : *a) {
            const auto id = e.unsigned_integer();
            ok(id && *id < tk.base_vocab_size(), kTokRng),
                p.push_back(static_cast<int>(id.value_or(0)));
        }
    }
    return p;
}
ScoreReq parse_score(Sv body, const Tokenizer& tk) {
    const auto root = json::parse(body);
    const auto* f = root.object();
    nv(f != nullptr, "Score request must be a JSON object");
    ScoreReq r;
    if (const auto* m = nn(*f, "model"))
        r.model = Str(nv_opt(m->string(), "model must be a string"));
    r.softmax = rbool(nn(*f, "apply_softmax"), "apply_softmax"),
    r.logprobs = rbool(nn(*f, "return_token_logprobs"), "return_token_logprobs"),
    r.temp = ptemp(nn(*f, "temperature"));
    const auto [first, pooled] =
        std::pair{rbool(nn(*f, "item_first"), "item_first"),
                  rbool(nn(*f, "return_pooled_hidden_states"), "return_pooled_hidden_states")};
    const auto it = score_items(*f);
    bool per = false;
    const auto lim = tk.context_limit();
    const auto& la = score_labels(*f, it.n, r.logprobs, lim, per);
    ok(it.n <= kMaxI, "Score request exceeds the item limit"),
        ok(!pooled, "return_pooled_hidden_states is not supported for CausalLM models. It requires "
                    "a model with a task-specific head (e.g. SequenceClassification or "
                    "RewardModel).");
    const auto vlen = [&](const Val& v) {
        if (it.sq)
            return v.string().value_or("").size();
        return v.array() != nullptr ? v.array()->size() : Sz{0};
    };
    const auto [qn, cap] = std::pair{vlen(*it.q), it.sq ? kMaxB : lim};
    auto brem = it.sq ? kMaxB : 4 * lim;
    const auto* bmsg = it.sq ? "Score request exceeds the aggregate text byte budget"
                             : "Score request exceeds the aggregate prompt token budget";
    for (Sz i = 0; i < it.n; ++i) {
        const auto sz = vlen(it.items != nullptr ? (*it.items)[i] : *it.single);
        ok(qn <= cap && sz <= cap - qn && take(brem, qn + sz), bmsg);
    }
    const auto sh = per ? nullptr : label_ids(la, false, tk.base_vocab_size());
    r.prompts.reserve(it.n);
    auto rem = 4 * lim;
    for (Sz i = 0; i < it.n; ++i) {
        auto p = enc_pair(it, it.items != nullptr ? (*it.items)[i] : *it.single, first, tk,
                          std::min(lim, rem));
        ok(!p.empty(), "Prompt must contain at least one token"), rem -= p.size();
        auto& bp = r.prompts.emplace_back();
        bp.prompt = std::move(p), bp.options.max_new_tokens = 0,
        bp.options.label_token_ids =
            per ? label_ids(*la[i].array(), true, tk.base_vocab_size()) : sh;
    }
    return r;
}
Str format_score(const ScoreReq& r, const Vec<DecoderResult>& res) {
    ok<std::logic_error>(res.size() == r.prompts.size(), "Incomplete score batch");
    Sz toks = 0;
    Vec<Str> sc;
    Vec<Str> lps;
    for (Sz i = 0; i < res.size(); ++i) {
        const auto& row = res[i].label_logprobs;
        ok<std::logic_error>(row && row->size() == r.prompts[i].options.label_token_ids->size(),
                             "Missing score result");
        toks += r.prompts[i].prompt.size(), sc.push_back(narr(probs(*row, r.temp, r.softmax)));
        if (r.logprobs)
            lps.push_back(narr(*row));
    }
    const auto [lp, u] = std::pair{r.logprobs ? join_raw(lps) : Str{},
                                   jk("prompt_tokens", toks, "total_tokens", toks,
                                      "completion_tokens", 0, "prompt_tokens_details", nullptr,
                                      "reasoning_tokens", 0, "completion_tokens_details", nullptr)};
    return jk("scores", RawJson(join_raw(sc)), "pooled_hidden_states", nullptr, "token_logprobs",
              r.logprobs ? JVal(RawJson(lp)) : JVal(nullptr), "model", r.model, "usage", RawJson(u),
              "object", "scoring");
}
std::u32string fold_name(Sv s) {
    auto us =
        icu::UnicodeString::fromUTF8(icu::StringPiece(s.data(), static_cast<int32_t>(s.size())));
    us.foldCase();
    std::u32string o;
    bool sp = false;
    for (int32_t i = 0; i < us.length();) {
        const auto cp = us.char32At(i);
        i += U16_LENGTH(cp);
        if (u_isUWhiteSpace(cp) != 0)
            sp = !o.empty();
        else
            (sp ? (o.push_back(U' '), sp = false) : false), o.push_back(static_cast<char32_t>(cp));
    }
    return o;
}
struct Question {
    Str id, kind, text;
    Vec<Str> names, details, labels;
    Obj legend;
};
struct DecisionReq {
    Str input, model;
    D temp = 1.0;
    bool ret_ids = false, vis_ids = false;
    Arr imgs;
    Vec<Question> qs;
};
struct QSpec {
    const char *qkey, *lv_k, *yn_k, *yn_ok, *pos, *neg, *bad_t;
};
constexpr QSpec kDecSpec("question", "level", "yes_no", "id type question yes no", "yes", "no",
                         "type must be choice, score, or yes_no");
constexpr QSpec kS1Spec("instructions", "criterion", "noul", "true false", "true", "false",
                        "type must be choice, score, or noul");
void parse_choice(Question& q, const Obj& f, const Val* cr, bool s1) {
    std::set<std::u32string> seen;
    const auto add = [&](Str nm, Str det) {
        const auto fl = fold_name(nm);
        nv(!fl.empty(), "option name must not be empty"),
            nv(seen.insert(fl).second, "option name repeats another option"),
            q.names.push_back(std::move(nm)), q.details.push_back(std::move(det));
    };
    if (s1) {
        const auto& opts = dobj(cr, "criteria");
        nv(!opts.empty() && opts.size() <= 255,
           "choice criteria must contain between 1 and 255 options");
        for (const auto& [nm, det] : opts)
            add(nm, dtxt(&det, "criterion", false));
    } else {
        chkf(f, "id type question options");
        for (const auto& it : dlist(get(f, "options"), "options", 2, 255)) {
            const auto& opt = dobj(&it, "option");
            chkf(opt, "name description"), add(dstr(get(opt, "name"), "name"),
                                               dtxt(get(opt, "description"), "description", false));
        }
    }
    if (q.names.size() <= 26)
        for (Sz i = 0; i < q.names.size(); ++i)
            q.labels.emplace_back(1, static_cast<char>('A' + i));
}
void parse_yn(Question& q, const Obj& f, const Val* cr, const QSpec& sp, const Val* ins, bool s1) {
    const Obj emp;
    const auto* cr_obj = cr == nullptr || cr->is_null() ? &emp : &dobj(cr, "criteria");
    const auto& cp = s1 ? *cr_obj : f;
    chkf(cp, sp.yn_ok);
    const auto [pos, neg] = std::pair{get(cp, sp.pos), get(cp, sp.neg)};
    q.details = {dtxt(pos, sp.pos, false), dtxt(neg, sp.neg, false)},
    nv(!s1 || !blk(ins) || !blk(pos) || !blk(neg),
       "a noul question needs instructions or a true or false description"),
    q.kind = "yes_no", q.names = q.labels = {"yes", "no"};
}
Question parse_q(const Val& v, Opt<Sv> s1_id) {
    const bool s1 = s1_id.has_value();
    const auto& sp = s1 ? kS1Spec : kDecSpec;
    const auto& f = dobj(&v, "question");
    if (s1)
        chkf(f, "type instructions criteria");
    Question q(s1 ? Str(*s1_id) : dstr(get(f, "id"), "id"), dstr(get(f, "type"), "type"));
    const auto* ins = get(f, sp.qkey);
    if (const auto txt = dtxt(ins, sp.qkey, !s1); !s1 || !blk(ins))
        q.text = txt;
    const auto* cr = s1 ? get(f, "criteria") : nullptr;
    if (q.kind == "choice") {
        parse_choice(q, f, cr, s1);
    } else if (q.kind == "score") {
        if (!s1)
            chkf(f, "id type question levels");
        for (const auto& lv :
             s1 ? dlist(cr, "criteria", 1, 10) : dlist(get(f, "levels"), "levels", 2, 10)) {
            auto idx = std::to_string(q.names.size());
            q.names.push_back(idx), q.details.push_back(dtxt(&lv, sp.lv_k));
            if (s1)
                q.legend.emplace_back(std::move(idx), lv);
        }
        q.labels = q.names;
    } else if (q.kind == sp.yn_k) {
        parse_yn(q, f, cr, sp, ins, s1);
    } else {
        throw ValErr(sp.bad_t);
    }
    return q;
}
void parse_dec_imgs(const Obj& r, DecisionReq& o) {
    if (const auto* iv = get(r, "images"))
        for (const auto& img : dlist(iv, "images", 0, 4)) {
            Obj p;
            if (const auto u = img.string()) {
                p.emplace_back("url", Str(*u));
            } else {
                p = dobj(&img, "image"), dstr(get(p, "url"), "image.url");
                for (const auto& [k, v] : p)
                    ok(!has_w(
                           "max_dynamic_patch min_dynamic_patch max_long_side_pixel content_hash",
                           k) ||
                           v.is_null(),
                       "Unsupported decision image option: " + k);
                if (const auto* d = get(p, "detail"); d != nullptr && !d->is_null() &&
                                                      d->string() != "auto" &&
                                                      d->string() != "default") {
                    nv(d->string() == "low" || d->string() == "high",
                       "image.detail must be auto, low, high, or null");
                    throw Inv("Decision images support automatic detail only");
                }
                std::erase_if(p, [](const auto& f) { return !has_w("url height width", f.first); });
            }
            o.imgs.emplace_back(jo("type", "image_url", "image_url", std::move(p)));
        }
    ok(o.imgs.empty() || !o.ret_ids,
       "return_prompt_token_ids cannot replay image inputs through /v1/score");
    if (const auto* tv = get(r, "chat_template_kwargs")) {
        const auto& a = dobj(tv, "chat_template_kwargs");
        const auto* th = get(a, "enable_thinking");
        ok(th == nullptr || th->boolean() == false,
           "decisions need enable_thinking false or unset");
        for (const auto* k : {"messages", "tokenize", "add_generation_prompt", "tools"})
            ok(get(a, k) == nullptr, Str("Unsupported chat_template_kwargs: ") + k);
        if (const auto* vis = get(a, "add_vision_id"))
            o.vis_ids = chat_truthy(*vis);
    }
}
DecisionReq parse_decisions(Sv body, Opt<Sv> s1_model) {
    const auto root = json::parse(body, json::ordered_last_key_wins);
    const auto& r = dobj(&root, "request");
    DecisionReq o;
    if (s1_model.has_value()) {
        for (const auto* k : {"temperature", "prompt_format_version", "return_prompt_token_ids"})
            nv(get(r, k) == nullptr || get(r, k)->is_null(),
               Str(k) + " is not part of this API, use /v1/decisions for it");
        dstr(get(r, "model"), "model");
        const auto* st = get(r, "state");
        nv(st != nullptr && !st->is_null(), "state must be text, an object, or an array"),
            o.model = Str(*s1_model), o.input = dtxt(st, "state", false);
        const auto& qs = dobj(get(r, "questions"), "questions");
        nv(!qs.empty() && qs.size() <= kMaxI, "questions has an invalid number of entries");
        for (const auto& [id, q] : qs)
            try {
                o.qs.push_back(parse_q(q, id));
            } catch (const ValErr& e) {
                throw ValErr("question '" + id + "': " + e.what());
            }
    } else {
        chkf(r, "input images questions temperature chat_template_kwargs "
                "prompt_format_version return_prompt_token_ids model"),
            o.input = dtxt(get(r, "input"), "input"), o.temp = ptemp(get(r, "temperature")),
            o.ret_ids = rbool(get(r, "return_prompt_token_ids"), "return_prompt_token_ids");
        if (const auto* m = get(r, "model"))
            o.model = dstr(m, "model");
        std::set<Sv> ids;
        for (const auto& it : dlist(get(r, "questions"), "questions", 1, kMaxI))
            o.qs.push_back(parse_q(it, kNo));
        for (const auto& q : o.qs)
            nv(ids.insert(q.id).second, "question id repeats another question");
        const auto* fmt = get(r, "prompt_format_version");
        const bool ok_v = fmt == nullptr || fmt->is_null() ||
                          (fmt->string() ? [&] {
                              const auto n = detail::scan_integer_text(
                                  *fmt->string(), detail::IntegerSeparators::repeated);
                              return n && !n->negative && n->significant == "1";
                          }()
                                         : (fmt->number() == 1 || fmt->boolean().value_or(false)));
        ok(ok_v, "prompt_format_version is not served, this server uses version 1");
    }
    return parse_dec_imgs(r, o), o;
}
Str render_q(Sv in, const Question& q) {
    Str o = Str(in) + "\n\n";
    if (q.kind == "yes_no")
        cat(o, "Is the following true?", q.text.empty() ? "" : " " + q.text, "\n");
    else if (!q.text.empty())
        cat(o, "Question: ", q.text, "\n");
    for (Sz i = 0; i < q.labels.size(); ++i)
        if (const auto& d = q.details[i]; q.kind != "yes_no" || !d.empty())
            cat(o, q.labels[i], ": ",
                q.kind == "choice" ? q.names[i] + (d.empty() ? "" : " - " + d) : d, "\n");
    if (q.kind == "choice")
        return o += "Answer with the letter of one option only.";
    return o += q.kind == "score" ? "Answer with the number of one level only."
                                  : "Answer with yes or no only.";
}
Str render_prompt(const CompletionTokenizer& tk, const Val& c, bool vis) {
    return tk.chat_template().render(jo("messages", Arr{jo("role", "user", "content", c)},
                                        "enable_thinking", false, "add_generation_prompt", true,
                                        "add_vision_id", vis),
                                     ChatInput::http);
}
bool sfx_match(const Tokenizer& t, Sv p, const Vec<TokenId>& ids, const Vec<TokenId>& sids) {
    const auto m = t.encode("</think>");
    return p.ends_with("</think>\n\n") && m.size() == 1 && m.front() >= t.base_vocab_size() &&
           ids.size() > sids.size() && ids[ids.size() - sids.size() - 1] == m.front() &&
           std::equal(sids.rbegin(), sids.rend(), ids.rbegin());
}
Opt<int> enc_lbl(const Tokenizer& t, Sv base, const Vec<TokenId>& ids, const Str& lbl) {
    const auto c = t.encode(Str(base) + lbl, ids.size() + 2);
    return c.size() == ids.size() + 1 && std::equal(ids.begin(), ids.end(), c.begin()) &&
                   c.back() < t.base_vocab_size()
               ? Opt<int>(static_cast<int>(c.back()))
               : kNo;
}
void fill_pairs(Question& q, Opt<Vec<Str>>& pairs, const CompletionTokenizer& comp,
                const Vec<TokenId>& sids, bool vis) {
    const auto& t = comp.get();
    if (!pairs) {
        for (const auto* s : {"x", "y"}) {
            const auto p = render_prompt(comp, s, vis);
            ok(sfx_match(t, p, t.encode(p), sids),
               "More than 26 options require a stable chat prompt suffix");
        }
        std::set<int> seen;
        pairs.emplace();
        for (const char a : "ABCDEFGHIJKLMNOPQRSTUVWXYZ"sv)
            for (const char b : "ABCDEFGHIJKLMNOPQRSTUVWXYZ"sv)
                if (Str lb{a, b}; const auto id = enc_lbl(t, kSfx, sids, lb))
                    if (seen.insert(*id).second)
                        pairs->push_back(std::move(lb));
    }
    ok(q.names.size() <= pairs->size(), "Too many options for distinct two-letter labels");
    const auto sp = std::span(*pairs).first(q.names.size());
    q.labels.assign(sp.begin(), sp.end());
}
BatchPrompt build_q_prompt(const Question& q, const DecisionReq& r, const CompletionTokenizer& comp,
                           const MediaPrompt& media, const Vec<TokenId>& sids, Sz& bytes, Sz& toks,
                           Sz& lbls) {
    const auto& t = comp.get();
    const auto lim = t.context_limit();
    Val content = render_q(r.input, q);
    if (!media.parts.empty()) {
        Arr blks(media.parts.size(), jo("type", "image"));
        blks.emplace_back(jo("type", "text", "text", std::move(content))),
            content = std::move(blks);
    }
    const auto prompt = render_prompt(comp, content, r.vis_ids);
    ok<std::length_error>(take(bytes, prompt.size()) && take(lbls, q.labels.size()),
                          "Decision request exceeds the aggregate score budget");
    const auto ids = t.encode(prompt, std::min(toks, lim - 1));
    Vec<int> pids(ids.begin(), ids.end());
    auto eids = media.parts.empty() ? Vec<int>{} : expand_prepared_chat_media(pids, media.parts, t);
    const auto exp = media.parts.empty() ? pids.size() : eids.size();
    ok<std::length_error>(exp < lim && take(toks, exp),
                          "Decision request exceeds the aggregate prompt token budget");
    const bool sp = sfx_match(t, prompt, ids, sids);
    Vec<int> lids;
    for (const auto& lb : q.labels) {
        const auto c = enc_lbl(t, sp ? kSfx : prompt, sp ? sids : ids, lb);
        ok(c && !std::ranges::contains(lids, *c),
           "question '" + q.id + "': the answer label '" + lb +
               "' is not one distinct token after the chat prompt"),
            lids.push_back(c.value_or(0));
    }
    BatchPrompt item;
    item.options.max_new_tokens = 0, item.expanded_tokens = exp,
    item.options.label_token_ids = std::make_shared<const Vec<int>>(std::move(lids)),
    item.prompt = !media.parts.empty() && view(t.profile().tool_call_parser) == "deepseek_v41"
                      ? std::move(eids)
                      : std::move(pids);
    return item;
}
Vec<BatchPrompt> prepare_decisions(DecisionReq& r, const CompletionTokenizer& comp,
                                   const BatchCallbacks& cb) {
    const auto& t = comp.get();
    const auto lim = t.context_limit();
    auto [bytes, toks, lbls] = std::tuple{kMaxB, 4 * lim, lim};
    ok<std::length_error>(r.input.size() <= bytes / r.qs.size(),
                          "Decision request exceeds the aggregate text byte budget");
    Vec<BatchPrompt> batch;
    MediaPrompt media;
    if (!r.imgs.empty()) {
        if (cb.is_cancelled())
            return {};
        const auto parsed = parse_chat_media(
            jo("messages", Arr{jo("role", "user", "content", std::move(r.imgs))}), true, t);
        if (!parsed)
            throw std::bad_optional_access();
        media.parts = prepare_chat_media(parsed->parts, t);
    }
    const auto sids = t.encode(kSfx);
    Opt<Vec<Str>> pairs;
    for (auto& q : r.qs) {
        if (cb.is_cancelled())
            return {};
        if (q.labels.empty())
            fill_pairs(q, pairs, comp, sids, r.vis_ids);
        batch.push_back(build_q_prompt(q, r, comp, media, sids, bytes, toks, lbls));
    }
    if (!media.parts.empty()) {
        DecoderCallbacks mcb;
        mcb.is_cancelled = cb.is_cancelled;
        const auto feats = vision_encode(t, media, mcb);
        if (!feats)
            return {};
        for (auto& p : batch)
            p.model_media = feats;
    }
    return batch;
}
D s1_conf(const Vec<D>& vs, Sz best, bool ch) {
    const auto n = vs.size();
    if (n <= 1)
        return 1.0;
    auto [tot, dist, maxd] = std::tuple<LD, LD, LD>{};
    const auto mid = static_cast<D>(n - 1) / 2.0;
    for (Sz i = 0; i < n; ++i)
        tot += vs[i], dist += vs[i] * std::abs(static_cast<D>(i) - static_cast<D>(best)),
            maxd += std::abs(static_cast<D>(i) - mid);
    return ch ? std::clamp(static_cast<D>(((n * (vs[best] / tot)) - 1) / (n - 1)), 0.0, 1.0)
              : std::max(0.0, static_cast<D>(1 - ((dist / tot) / (maxd / n))));
}
Str fmt_ans(const DecisionReq& r, const Question& q, const BatchPrompt& p, const DecoderResult& res,
            bool s1) {
    ok<std::logic_error>(res.label_logprobs && res.label_logprobs->size() == q.labels.size(),
                         s1 ? "Missing System One result" : "Missing decision result");
    const auto& logs = *res.label_logprobs;
    const auto vs = probs(logs, r.temp, true);
    LD lm_sum = 0;
    for (const auto lp : logs)
        lm_sum += std::exp(lp);
    const auto lm = static_cast<D>(lm_sum);
    if (s1 && q.kind == "yes_no")
        return jk("type", "noul", "noul", vs.front(), "x_label_mass", lm);
    const auto [ch, sc, ids] = std::tuple{q.kind == "choice", q.kind == "score", !s1 && r.ret_ids};
    const auto best = ch || s1 ? static_cast<Sz>(std::ranges::max_element(vs) - vs.begin()) : Sz{0};
    Str ps = "{";
    LD score = 0;
    for (Sz i = 0; i < vs.size(); ++i)
        cat(ps, i != 0U ? "," : "", qstr(q.names[i]), ":", chat_template_json(Val(vs[i]), true)),
            score += static_cast<D>(i) * vs[i];
    ps += '}';
    const auto [leg, pids, lids] =
        std::tuple{s1 && sc ? chat_template_json(Val(q.legend), true) : Str{},
                   ids ? narr(p.prompt) : Str{}, ids ? narr(*p.options.label_token_ids) : Str{}};
    return jk("type", q.kind, "probabilities", RawJson(ps), s1 ? "x_label_mass" : "label_mass", lm,
              "choice", j_if(ch, q.names[best]), "score", j_if(sc, static_cast<D>(score)), "yes",
              j_if(!ch && !sc, vs.front()), "confidence", j_if(s1, s1_conf(vs, best, ch)), "legend",
              j_if(s1 && sc, RawJson(leg)), "prompt_token_ids", j_if(ids, RawJson(pids)),
              "label_token_ids", j_if(ids, RawJson(lids)));
}
Str fmt_decisions(const DecisionReq& r, const Vec<BatchPrompt>& batch, const Vec<DecoderResult>& rs,
                  bool s1) {
    ok<std::logic_error>(rs.size() == r.qs.size() && batch.size() == r.qs.size(),
                         s1 ? "Incomplete System One batch" : "Incomplete decision batch");
    Str ans = "{";
    Sz toks = 0;
    for (Sz i = 0; i < r.qs.size(); ++i)
        toks += batch[i].expanded_tokens != 0U ? batch[i].expanded_tokens : batch[i].prompt.size(),
            cat(ans, i != 0U ? "," : "", qstr(r.qs[i].id), ":",
                fmt_ans(r, r.qs[i], batch[i], rs[i], s1));
    ans += '}';
    const auto u = jk("prompt_tokens", toks, "completion_tokens", 0, "total_tokens", toks);
    return jk("object", s1 ? "systemone" : "decisions", "model", r.model, "answers", RawJson(ans),
              "usage", RawJson(u), "prompt_format_version", j_if(!s1, 1));
}
template <typename Fn>
void run_scored(const Socket& c, bool s1, const char* fail_msg, const Fn& fn) {
    const auto err_schema = [&](Sv m) {
        if (s1)
            wjson(c, "422 Unprocessable Entity", R"({"detail":[{"msg":)" + qstr(m) + "}]}");
        else
            wtok(c, ProtocolError(kBad, "Bad Request", m));
    };
    try {
        fn();
    } catch (const ValErr& e) {
        err_schema(e.what());
    } catch (const json::ParseError& e) {
        err_schema(e.what());
    } catch (const Inv& e) {
        wtok(c, ProtocolError(kBad, "BadRequestError", e.what()));
    } catch (const std::length_error& e) {
        wtok(c, ProtocolError(kBad, "BadRequestError", e.what()));
    } catch (const std::exception&) {
        wtok(c, ProtocolError(kErr, "InternalServerError", fail_msg));
    }
}
void serve_dec_impl(const Socket& c, const BatchService& svc, int slot,
                    const CompletionTokenizer& tok, Sv body, Opt<Sv> s1) {
    run_scored(c, s1.has_value(), "Decision request failed", [&] {
        auto r = parse_decisions(body, s1);
        if (r.model.empty())
            r.model = Str(tok.get().model_name());
        BatchCallbacks cb;
        cb.is_cancelled = [&] { return disconnected(c); };
        if (const auto batch = prepare_decisions(r, tok, cb); !batch.empty())
            if (const auto res = svc.generate_batch(slot, batch, cb))
                wjson(c, kOk, fmt_decisions(r, batch, *res, s1.has_value()));
    });
}
}
void serve_score(const Socket& c, const BatchService& svc, int slot, const Tokenizer& tok,
                 Sv body) {
    run_scored(c, false, "Score request failed", [&] {
        auto r = parse_score(body, tok);
        if (r.model.empty())
            r.model = Str(tok.model_name());
        BatchCallbacks cb;
        cb.is_cancelled = [&] { return disconnected(c); };
        if (const auto res = r.prompts.empty() ? Opt<Vec<DecoderResult>>(Vec<DecoderResult>{})
                                               : svc.generate_batch(slot, r.prompts, cb))
            wjson(c, kOk, format_score(r, *res));
    });
}
void serve_decisions(const Socket& c, const BatchService& svc, int slot,
                     const CompletionTokenizer& tok, Sv body) {
    serve_dec_impl(c, svc, slot, tok, body, kNo);
}
void serve_systemone(const Socket& c, const BatchService& svc, int slot,
                     const CompletionTokenizer& tok, Sv body, Sv model) {
    serve_dec_impl(c, svc, slot, tok, body, model);
}
namespace {
Opt<Str> unsup_tok(Sv p) {
    if (has_w("deepseek-v4 deepseekv4 deepseek-v41 deepseekv41", p))
        return "'" + Str(p) +
               "' output is parsed with its model's tokenizer; this server does not serve that "
               "model";
    return kNo;
}
Str fn_unsup_msg(Sv p) {
    if (p == "qwen25" || p == "glm45")
        return Str(p) + " was removed in SGLang 1.0; use " + (p[0] == 'q' ? "qwen" : "glm");
    return unsup_tok(p).value_or("Unsupported tool_call_parser: " + Str(p));
}
bool ret_blocks(const Val* v) {
    if (v == nullptr)
        return false;
    if (const auto b = v->boolean())
        return *b;
    if (const auto n = v->number(); n == 0 || n == 1)
        return n == 1;
    if (const auto s = v->string()) {
        Str f(*s);
        for (char& ch : f)
            ch = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + 'a' - 'A') : ch;
        if (has_w("1 true t yes y on", f))
            return true;
        if (has_w("0 false f no n off", f))
            return false;
    }
    bad("return_blocks: Input should be a valid boolean");
}
struct FnProj {
    Str text, calls;
    bool parsed = false;
};
int proj_fn(void* ctx, const SglangModelEventV1* ev) noexcept {
    try {
        auto& o = *static_cast<FnProj*>(ctx);
        o.parsed = true;
        if (ev->kind == SGLANG_MODEL_CONTENT)
            o.text += view(ev->text);
        else if (ev->kind == SGLANG_MODEL_TOOL_CALL)
            o.calls +=
                (o.calls.empty() ? "" : ",") +
                jk("tool_index", ev->index, "name", view(ev->name), "parameters", view(ev->text));
        return 0;
    } catch (...) {
        return 1;
    }
}
struct RsProj {
    SeparatedReasoning out;
    bool parsed = false;
};
template <Str SeparatedReasoning::* M> int col_rs(void* ctx, SglangStringV1 t) noexcept {
    try {
        auto& r = *static_cast<RsProj*>(ctx);
        return r.parsed = true, r.out.*M += view(t), 0;
    } catch (...) {
        return 1;
    }
}
constexpr auto req_p = [](auto* p, Sv m) -> auto& {
    if (p == nullptr)
        bad(m);
    return *p;
};
constexpr auto R = [](Sv s) { return RawJson(s); };
void chk_opt_strs(const auto& o, std::initializer_list<const char*> ks) {
    for (const auto* k : ks)
        if (const auto* v = get(o, k); v != nullptr && !v->is_null() && !v->string())
            bad(Str(k) + ": Input should be a valid string");
}
}
void parse_function_call(const Socket& c, Sv body, const Tokenizer& tok) {
    try {
        const bool bom = body.starts_with("\xef\xbb\xbf");
        if (bom)
            body.remove_prefix(3);
        if (bom && body.empty())
            throw json::ParseError("Empty JSON document after UTF-8 BOM");
        const auto in = body.empty() ? Val{} : json::parse(body, json::ordered_last_key_wins);
        req(!in.is_null(), "body: Field required");
        const auto& o = req_p(in.ordered_object(), "body: Input should be a valid dictionary");
        const auto& tf = req_p(get(o, "text"), "text: Field required");
        req(tf.string().has_value(), "text: Input should be a valid string");
        chk_opt_strs(o, {"tool_call_parser", "rid", "http_worker_ipc"});
        const auto* tools = get(o, "tools");
        req(tools == nullptr || tools->array() != nullptr, "tools: Input should be a valid list");
        const auto* pf = get(o, "tool_call_parser");
        const auto p = pf != nullptr ? pf->string().value_or("None") : Sv("None");
        FnProj out;
        const auto defs = tools != nullptr ? model_json(*tools) : Str{};
        const SglangModelToolParseV1 rq{
            bytes(tf.string().value_or("")),
            tools != nullptr ? bytes(defs) : SglangStringV1{},
            bytes(p),
        };
        SglangErrorV1 err{};
        const int st = tok.api().parse_tool_calls(tok.context(), &rq, proj_fn, &out, &err);
        if (st != SGLANG_MODEL_INVALID || err.message[0] != '\0')
            model_status(st, err);
        if (!out.parsed)
            wtok(c, ProtocolError(kBad, "400", fn_unsup_msg(p)));
        else
            wjson(c, kOk, jk("normal_text", out.text, "calls", R("[" + out.calls + "]")));
    } catch (const json::ParseError& pe) {
        const bool ok_u = valid_utf8(body);
        wtok(c, ProtocolError(kBad, ok_u ? "Bad Request" : "400",
                              ok_u ? "JSON decode error: " + Str(pe.what())
                                   : Str("There was an error parsing the body")));
    } catch (const std::invalid_argument& e) {
        wtok(c, ProtocolError(kBad, "Bad Request", e.what()));
    }
}
void separate_reasoning(const Socket& c, Sv body, const Tokenizer& tok) {
    try {
        req(valid_utf8(body), "JSON decode error: Invalid UTF-8");
        const auto in = body.empty() ? Val{} : json::parse(body, json::last_key_wins);
        req(!in.is_null(), "body: Field required");
        const auto& o = req_p(in.object(), "Input should be a valid dictionary");
        chk_opt_strs(o, {"rid", "http_worker_ipc"});
        const auto rs = [&o](Sv k) {
            const auto s = req_p(get(o, k), Str(k) + ": Field required").string();
            return req(s.has_value(), Str(k) + ": Input should be a valid string"), s.value_or("");
        };
        const auto text = rs("text");
        const auto p = rs("reasoning_parser");
        const bool blks = ret_blocks(get(o, "return_blocks"));
        if (const auto msg = unsup_tok(p); msg && p != view(tok.profile().reasoning_parser)) {
            wtok(c, ProtocolError(kBad, "400", *msg));
            return;
        }
        RsProj res;
        SglangErrorV1 err{};
        const SglangModelReasoningSinksV1 sinks{
            &res,
            col_rs<&SeparatedReasoning::reasoning>,
            col_rs<&SeparatedReasoning::text>,
        };
        const int st =
            tok.api().separate_reasoning(tok.context(), bytes(text), bytes(p), &sinks, &err);
        if (st != SGLANG_MODEL_INVALID || err.message[0] != '\0')
            model_status(st, err);
        if (!res.parsed) {
            wjson(c, kErr, R"({"error":"Internal error"})");
        } else if (!blks) {
            wjson(c, kOk, jk("reasoning_text", res.out.reasoning, "text", res.out.text));
        } else {
            const auto rb =
                res.out.reasoning.empty() ? Str("[]") : "[" + qstr(res.out.reasoning) + "]";
            const auto b0 = res.out.reasoning.empty()
                                ? Str{}
                                : jk("type", "reasoning", "text", res.out.reasoning) + ",";
            wjson(c, kOk,
                  jk("reasoning_text", res.out.reasoning, "text", res.out.text, "reasoning_blocks",
                     R(rb), "text_blocks", R("[" + qstr(res.out.text) + "]"), "blocks",
                     R("[" + b0 + jk("type", "text", "text", res.out.text) + "]")));
        }
    } catch (const json::ParseError& pe) {
        wtok(c, ProtocolError(kBad, "Bad Request", "JSON decode error: " + Str(pe.what())));
    } catch (const std::invalid_argument& e) {
        wtok(c, ProtocolError(kBad, "Bad Request", e.what()));
    }
}
}
