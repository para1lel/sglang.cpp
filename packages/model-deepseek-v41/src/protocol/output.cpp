#include "sglang/model_deepseek_v41/chat.h"
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using S = std::string;
using Sv = std::string_view;
using Sz = std::size_t;
using IA = std::invalid_argument;
constexpr int kPVal = 3 * image_patch_edge * image_patch_edge;
constexpr Sv kCallsPre = "\n\n<｜DSML｜ calls>";
constexpr Sv kAltOpen = "<｜DSML｜ tool_calls>";
constexpr Sv kAltPre = "\n\n<｜DSML｜ tool_calls>";
constexpr Sv kInvPre = "<｜DSML｜ invoke name=\"";
constexpr Sv kDirPre = "\n\n<｜DSML｜ invoke name=\"";
constexpr auto chk = [](bool ok, const char* m) {
    if (!ok)
        throw IA(m);
};
constexpr auto mext = [](int p) {
    return (p + image_downsample_ratio - 1) / image_downsample_ratio;
};
constexpr auto guard = [](SglangErrorV1* err, auto&& fn) noexcept -> int {
    try {
        return delivered(err, fn());
    } catch (const std::exception&) {
        return current_exception(err);
    }
};
struct NamedTool {
    S name;
    Sz index;
};
std::vector<NamedTool> read_tools(SglangStringV1 defs) {
    if (defs.size == 0)
        return {};
    const auto src = parse_json(view(defs));
    const auto* sc = src.array();
    chk(sc != nullptr, "Expected a list of function tools");
    std::vector<NamedTool> out;
    out.reserve(sc->size());
    for (Sz i = 0; i < sc->size(); ++i) {
        const auto& t = object((*sc)[i], "function tool");
        const auto* fn = supplied(t, "function");
        chk(fn != nullptr, "Expected a function tool definition");
        out.emplace_back(qualified_name(tool_name(t, object(*fn, "function tool"))), i);
    }
    return out;
}
struct Recv {
    SglangModelEventSinkV2 sink;
    void* ctx;
    bool emit(int32_t k, Sv t, Sz i = 0, Sv nm = "") const {
        const SglangModelEventV2 ev(k, bytes(t), i, bytes(nm));
        return sink(ctx, &ev) == 0;
    }
};
struct ChatEventBridge {
    SglangModelChatSinkV2 sink = nullptr;
    void* ctx = nullptr;
    int last_rc = 0;
};
int forward_chat_event(void* ctx, const SglangModelEventV2* ev) {
    auto* b = static_cast<ChatEventBridge*>(ctx);
    b->last_rc = b->sink(b->ctx, SGLANG_MODEL_CHANNEL_EVENT, {}, nullptr, 0, ev);
    return b->last_rc;
}
constexpr auto take = [](Sv& s, Sv pre) {
    return s.starts_with(pre) ? (s.remove_prefix(pre.size()), true) : false;
};
constexpr auto until = [](Sv& s, Sv d) -> std::optional<Sv> {
    const auto e = s.find(d);
    if (e == Sv::npos)
        return std::nullopt;
    const auto r = s.substr(0, e);
    return s.remove_prefix(e + d.size()), r;
};
constexpr auto tname = [](Sv& s) { return take(s, " name=\"") ? until(s, "\"") : std::nullopt; };
std::optional<std::pair<Sv, S>> decode_inv(Sv s) {
    const auto nm = tname(s);
    if (!nm || !take(s, ">\n"))
        return std::nullopt;
    S args{"{"};
    std::set<Sv> seen;
    while (take(s, param_open)) {
        const auto pn = tname(s);
        if (!pn || !seen.insert(*pn).second || !take(s, " string=\""))
            return std::nullopt;
        const bool is_s = take(s, "true\">");
        if (!is_s && !take(s, "false\">"))
            return std::nullopt;
        const auto val = until(s, param_close);
        if (!val || !take(s, "\n"))
            return std::nullopt;
        if (!is_s)
            try {
                static_cast<void>(parse_json(*val));
            } catch (const json::ParseError&) {
                return std::nullopt;
            }
        if (args.size() > 1)
            args += ", ";
        json::append_quoted(args, *pn, true), args += ": ";
        if (is_s)
            json::append_quoted(args, *val, true);
        else
            args += *val;
    }
    return (!s.empty() && s != "\n") ? std::nullopt : std::optional{std::pair{*nm, args + '}'}};
}
constexpr auto pmark = [](Sv s, Sv m) {
    auto n = std::min(s.size(), m.size() - 1);
    while (n != 0 && !m.starts_with(s.substr(s.size() - n)))
        --n;
    return n;
};
struct TStart {
    Sz beg = S::npos;
    Sz skip = 0;
};
constexpr auto tstart = [](Sv s) {
    TStart r{};
    for (const auto m : {calls_open, kAltOpen, kInvPre})
        if (const auto p = s.find(m); p < r.beg)
            r = {p, m == kInvPre ? p : p + m.size()};
    if (r.beg != S::npos && r.beg >= 2 && s.substr(r.beg - 2, 2) == "\n\n")
        r.beg -= 2;
    return r;
};
constexpr auto ptstart = [](Sv s) {
    return std::max({
        pmark(s, calls_open),
        pmark(s, kAltOpen),
        pmark(s, kInvPre),
        pmark(s, kCallsPre),
        pmark(s, kAltPre),
        pmark(s, kDirPre),
    });
};
struct Parser {
    enum class Phase { reason, text, calls, done };
    S pend;
    S rbuf;
    std::vector<NamedTool> ts;
    bool rec;
    bool sep;
    bool strm;
    bool par;
    bool sidx;
    Phase ph;
    Sz ncalls = 0;
    Sz isrch = 0;
    Parser(std::vector<NamedTool> t, bool r, bool sp, bool st, bool ot, bool p, bool si)
        : ts(std::move(t)), rec(r), sep(sp), strm(st), par(p), sidx(si),
          ph(ot ? Phase::reason : Phase::text) {
    }
    bool push(Sv text, const Recv& r) {
        pend += text;
        while (true) {
            const auto prev = ph;
            if (ph == Phase::done)
                return pend.clear(), true;
            bool ok = false;
            if (ph == Phase::reason)
                ok = reason(r);
            else if (ph == Phase::text)
                ok = content(r);
            else
                ok = tools(r);
            if (!ok || prev == ph)
                return ok;
        }
    }
    bool finish(const Recv& r) {
        return ph == Phase::reason ? emit_r(pend, r) && flush_r(r)
                                   : (ph != Phase::text || pend.empty() ||
                                      r.emit(SGLANG_MODEL_EVENT_CONTENT, pend));
    }
    bool emit_r(Sv s, const Recv& r) {
        if (s.empty())
            return true;
        if (!sep)
            return r.emit(SGLANG_MODEL_EVENT_CONTENT, s);
        if (strm)
            return r.emit(SGLANG_MODEL_EVENT_REASONING, s);
        return rbuf += s, true;
    }
    bool flush_r(const Recv& r) {
        return (!rbuf.empty() && !r.emit(SGLANG_MODEL_EVENT_REASONING, rbuf))
                   ? false
                   : (rbuf.clear(), true);
    }
    bool reason(const Recv& r) {
        while (true) {
            const auto end = pend.find(think_close);
            const auto dup = pend.find(think_open);
            const auto tl = rec ? tstart(pend) : TStart{};
            if (dup < std::min(end, tl.beg)) {
                if (!emit_r(Sv(pend).substr(0, dup), r))
                    return false;
                pend.erase(0, dup + think_open.size());
                continue;
            }
            const auto st = std::min(end, tl.beg);
            if (st == S::npos) {
                auto k = std::max(pmark(pend, think_close), pmark(pend, think_open));
                if (rec)
                    k = std::max(k, ptstart(pend));
                const auto n = pend.size() - k;
                const bool ok = emit_r(Sv(pend).substr(0, n), r);
                return pend.erase(0, n), ok;
            }
            if (!emit_r(Sv(pend).substr(0, st), r) ||
                (end == st && !sep && !r.emit(SGLANG_MODEL_EVENT_CONTENT, think_close)) ||
                !flush_r(r))
                return false;
            return pend.erase(0, end == st ? end + think_close.size() : tl.skip),
                   ph = end == st ? Phase::text : Phase::calls, true;
        }
    }
    bool flush_content_tail(const Recv& r) {
        const auto k = std::max({
            pmark(pend, eos),
            rec ? ptstart(pend) : 0,
            sep ? pmark(pend, think_open) : 0,
            sep ? pmark(pend, think_close) : 0,
        });
        const auto n = pend.size() - k;
        const bool ok = n == 0 || r.emit(SGLANG_MODEL_EVENT_CONTENT, Sv(pend).substr(0, n));
        return pend.erase(0, n), ok;
    }
    bool content(const Recv& r) {
        while (ph == Phase::text) {
            const auto tl = rec ? tstart(pend) : TStart{};
            const auto ea = pend.find(eos);
            const auto bt = sep ? pend.find(think_open) : S::npos;
            const auto et = sep ? pend.find(think_close) : S::npos;
            const auto st = std::min({tl.beg, ea, bt, et});
            if (st == S::npos)
                return flush_content_tail(r);
            if (st != 0 && !r.emit(SGLANG_MODEL_EVENT_CONTENT, Sv(pend).substr(0, st)))
                return false;
            if (st == ea)
                pend.erase(0, st + eos.size()), ph = Phase::done;
            else if (st == bt)
                pend.erase(0, st + think_open.size()), ph = Phase::reason;
            else if (st == et)
                pend.erase(0, st + think_close.size());
            else
                pend.erase(0, tl.skip), ph = Phase::calls;
        }
        return true;
    }
    bool emit_call(const std::pair<Sv, S>& c, const Recv& r) {
        if (!par && ncalls != 0)
            return true;
        ToolName sp;
        try {
            sp = split_name(c.first);
        } catch (const IA&) {
            return true;
        }
        std::optional<Sz> idx;
        if (ts.empty())
            idx = sidx ? std::optional<Sz>{ncalls} : std::nullopt;
        else if (const auto f = std::ranges::find(ts, qualified_name(sp), &NamedTool::name);
                 f != ts.end())
            idx = sidx ? f->index : ncalls;
        if (!idx)
            return true;
        return r.emit(SGLANG_MODEL_EVENT_TOOL_CALL, c.second, *idx, sidx ? sp.name : c.first)
                   ? (++ncalls, true)
                   : false;
    }
    bool tools(const Recv& r) {
        while (!pend.empty()) {
            const auto nl = pend.starts_with('\n') ? Sz{1} : 0;
            const auto b = Sv(pend).substr(nl);
            if (b.starts_with(calls_close))
                return pend.erase(0, nl + calls_close.size()), ph = Phase::done, true;
            if (invoke_open.starts_with(b) || calls_close.starts_with(b))
                return true;
            if (!b.starts_with(invoke_open))
                return ph = Phase::done, true;
            const auto bs = nl + invoke_open.size();
            const auto sr = std::max(bs, isrch);
            const auto ie = pend.find(invoke_close, sr);
            const auto we = pend.find(calls_close, sr);
            const auto end = std::min(ie, we);
            if (end == S::npos) {
                const auto ov = std::max(invoke_close.size(), calls_close.size());
                return isrch = pend.size() > ov ? pend.size() - ov : 0, true;
            }
            if (const auto inv = decode_inv(Sv(pend).substr(bs, end - bs));
                inv && !emit_call(*inv, r))
                return false;
            if (end == we)
                return pend.erase(0, we + calls_close.size()), ph = Phase::done, true;
            pend.erase(0, ie + invoke_close.size()), isrch = 0;
        }
        return true;
    }
};
}
Sz image_span_tokens(int patch_height, int patch_width) {
    return (static_cast<Sz>(mext(patch_height)) * (mext(patch_width) + 1)) + 2;
}
int32_t expand_media([[maybe_unused]] const void* m, SglangTokenSpanV2 in,
                     const SglangMediaPartV2* parts, Sz count, SglangModelMediaPrepSinkV2 sink,
                     void* out, SglangErrorV1* err) {
    if (sink == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Missing media prepare sink");
    return guard(err, [&] {
        const std::span ids(in.data, in.size);
        chk(static_cast<Sz>(std::ranges::count(ids, image_token_id)) == count,
            "Image placeholders do not match DeepSeek-V4.1 image inputs");
        if (count == 0)
            return sink(out, nullptr, in, nullptr);
        constexpr int kMaxP = image_max_span_tokens * image_downsample_ratio;
        std::vector<Sz> spans;
        spans.reserve(count);
        Sz total = ids.size() - count;
        for (const auto& p : std::span(parts, count)) {
            chk(p.kind == SGLANG_MEDIA_KIND_IMAGE && p.temporal_pairs == 1 && p.patch_height >= 1 &&
                    p.patch_height <= kMaxP && p.patch_width >= 1 && p.patch_width <= kMaxP &&
                    p.video_timestamp_count == 0 && p.patches != nullptr,
                "Invalid DeepSeek-V4.1 image patch layout");
            const auto sp = image_span_tokens(p.patch_height, p.patch_width);
            chk(sp <= image_max_span_tokens &&
                    p.patch_count == static_cast<Sz>(p.patch_height) * p.patch_width * kPVal,
                "Invalid DeepSeek-V4.1 image patch layout");
            total += spans.emplace_back(sp);
        }
        std::vector<std::int32_t> exp;
        exp.reserve(total);
        Sz next = 0;
        for (const auto id : ids)
            if (id == image_token_id)
                exp.insert(exp.end(), spans[next++], id);
            else
                exp.push_back(id);
        return sink(out, nullptr, {exp.data(), exp.size()}, nullptr);
    });
}
int32_t parser_create([[maybe_unused]] const void* m, const SglangModelOutputOptionsV2* o,
                      SglangModelParserV2** out, SglangErrorV1* err) {
    if (o == nullptr || out == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Invalid parser create arguments");
    *out = nullptr;
    return guard(err, [&] {
        auto ts = read_tools(o->tools.tools_json);
        const bool pt = !ts.empty();
        return *out = reinterpret_cast<SglangModelParserV2*>(
                   std::make_unique<Parser>(std::move(ts), pt, o->separate_reasoning != 0,
                                            o->stream_reasoning != 0, o->prompt_has_open_think != 0,
                                            o->tools.parallel != 0, false)
                       .release()),
               0;
    });
}
int32_t parser_push(SglangModelParserV2* opaque, SglangStringV1 chunk, int32_t finish_mode,
                    SglangModelEventSinkV2 sink, void* context, size_t* calls_out,
                    SglangErrorV1* error) {
    if (opaque == nullptr)
        return status(error, SGLANG_MODEL_V2_INVALID, "Missing parser");
    auto* p = reinterpret_cast<Parser*>(opaque);
    if (finish_mode == SGLANG_MODEL_PARSER_FINISH_CANCEL) {
        if (calls_out != nullptr)
            *calls_out = p->ncalls;
        return SGLANG_MODEL_V2_OK;
    }
    const int32_t rc = guard(error, [&] {
        if (finish_mode == SGLANG_MODEL_PARSER_PUSH)
            return p->push(view(chunk), {sink, context}) ? 0 : 1;
        if (finish_mode == SGLANG_MODEL_PARSER_FINISH_STOP ||
            finish_mode == SGLANG_MODEL_PARSER_FINISH_LENGTH)
            return p->finish({sink, context}) ? 0 : 1;
        throw IA("Invalid parser finish mode");
    });
    if (calls_out != nullptr)
        *calls_out = p->ncalls;
    return rc;
}
void parser_release(SglangModelParserV2* op) {
    delete reinterpret_cast<Parser*>(op);
}
int32_t separate_reasoning([[maybe_unused]] const void* model, SglangStringV1 text,
                           const SglangStringV1 name, SglangModelChatSinkV2 sink, void* context,
                           SglangErrorV1* error) {
    if (sink == nullptr || view(name) != parser_name)
        return status(error, SGLANG_MODEL_V2_INVALID);
    auto b = view(text);
    const bool open = take(b, think_open);
    auto r = until(b, think_close);
    if (open && !r)
        r = std::exchange(b, {});
    if (b.ends_with(eos))
        b.remove_suffix(eos.size());
    const auto rc =
        sink(context, SGLANG_MODEL_CHANNEL_REASONING, bytes(r.value_or("")), nullptr, 0, nullptr);
    return delivered(
        error,
        rc == 0 ? sink(context, SGLANG_MODEL_CHANNEL_CONTENT, bytes(b), nullptr, 0, nullptr) : rc);
}
int32_t parse_tool_calls([[maybe_unused]] const void* model, const SglangModelChatOpV2* req,
                         SglangModelChatSinkV2 sink, void* context, SglangErrorV1* error) {
    if (req == nullptr || sink == nullptr || view(req->secondary) != parser_name)
        return status(error, SGLANG_MODEL_V2_INVALID);
    return guard(error, [&] {
        Parser p(read_tools(req->tools.tools_json), true, false, true, false, true, true);
        ChatEventBridge bridge{sink, context};
        const Recv r{forward_chat_event, &bridge};
        return (r.emit(SGLANG_MODEL_EVENT_CONTENT, {}) && p.push(view(req->primary), r) &&
                p.finish(r))
                   ? 0
                   : 1;
    });
}
}
