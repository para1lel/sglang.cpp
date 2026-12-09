#include "sglang/api_protocols/detail/deepseek_v41_chat.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/media_resize.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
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
using media_detail::Size;
constexpr int kMinPx = 295936;
constexpr int kCell = image_patch_edge * image_downsample_ratio;
constexpr int kPVal = 3 * image_patch_edge * image_patch_edge;
constexpr auto kMaxBuf = 128 * Sz{1024} * 1024;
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
constexpr auto r_even = [](double v) {
    const int w = static_cast<int>(v);
    const double f = v - w;
    return w + static_cast<int>(f > 0.5 || (f == 0.5 && w % 2 != 0));
};
constexpr auto guard = [](SglangErrorV1* err, auto&& fn) noexcept -> int {
    try {
        return delivered(err, fn());
    } catch (const std::exception&) {
        return current_exception(err);
    }
};
Size target_size(Size src) {
    if (const auto px = static_cast<Sz>(src.height) * src.width; px < kMinPx) {
        const double s = std::sqrt(kMinPx / static_cast<double>(px));
        src = {static_cast<int>(src.height * s), static_cast<int>(src.width * s)};
    }
    const int pe = image_patch_edge;
    const Size al((src.height + pe - 1) / pe * pe, (src.width + pe - 1) / pe * pe);
    if (image_span_tokens(al.height / pe, al.width / pe) <= image_max_span_tokens)
        return al;
    const double r = static_cast<double>(src.height) / src.width;
    const double w = std::sqrt(((image_max_span_tokens - 2) / r) + 0.25) - 0.5;
    const double h = w * r;
    if (w < 1.0)
        return {(image_max_span_tokens - 2) / 2 * kCell, kCell};
    if (h < 1.0)
        return {kCell, (image_max_span_tokens - 3) * kCell};
    const double s =
        std::min(std::floor(w) * kCell / src.width, std::floor(h) * kCell / src.height);
    return {static_cast<int>(src.height * s / pe) * pe, static_cast<int>(src.width * s / pe) * pe};
}
constexpr auto kNorm = [] {
    std::array<float, 256> v{};
    for (Sz b = 0; b < v.size(); ++b) {
        const auto bits =
            std::bit_cast<std::uint32_t>(((static_cast<float>(b) / 255.0F) - 0.5F) / 0.5F);
        v[b] = std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U);
    }
    return v;
}();
std::vector<float> img_patches(const std::uint8_t* px, Size src, Size tgt) {
    Size cont = tgt;
    const double ir = static_cast<double>(src.width) / src.height;
    const double tr = static_cast<double>(tgt.width) / tgt.height;
    if (ir > tr)
        cont.height = r_even(static_cast<double>(src.height) / src.width * tgt.width);
    else if (ir < tr)
        cont.width = r_even(static_cast<double>(src.width) / src.height * tgt.height);
    chk(cont.height >= 1 && cont.width >= 1, "Image aspect ratio is too extreme to resize");
    const auto top = r_even((tgt.height - cont.height) * 0.5);
    const auto left = r_even((tgt.width - cont.width) * 0.5);
    media_detail::Resize rsz(src, cont, media_detail::ResizeFilter::PillowBicubic, kMaxBuf);
    const auto* rgb = rsz.apply(px);
    std::vector<float> out(media_detail::rgb_bytes(tgt), kNorm[127]);
    const int pe = image_patch_edge;
    const int pw = tgt.width / pe;
    for (int r = 0; r < cont.height; ++r)
        for (int c = 0; c < cont.width; ++c) {
            const int y = r + top;
            const int x = c + left;
            const auto off =
                (((static_cast<Sz>(y / pe) * static_cast<Sz>(pw)) + static_cast<Sz>(x / pe)) *
                 kPVal) +
                (static_cast<Sz>(y % pe) * static_cast<Sz>(pe)) + static_cast<Sz>(x % pe);
            const auto p = ((static_cast<Sz>(r) * cont.width) + c) * 3;
            for (Sz ch = 0; ch < 3; ++ch)
                out[off + (ch * pe * pe)] = kNorm[rgb[p + ch]];
        }
    return out;
}
template <class M>
int prep_rgb([[maybe_unused]] M* m, const SglangModelRgbV1* in, SglangModelPreparedMediaSinkV1 sink,
             void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        chk(in && in->kind == SGLANG_MODEL_IMAGE && in->pixels && in->height >= 1 &&
                in->height <= image_max_source_dimension && in->width >= 1 &&
                in->width <= image_max_source_dimension && in->source_frame_count == 0 &&
                in->source_fps == 0 && in->source_indices.size == 0,
            "Expected a bounded RGB8 image for DeepSeek-V4.1");
        const auto px = static_cast<Sz>(in->height) * in->width;
        chk(px <= image_max_source_pixels && in->pixel_bytes == px * 3,
            "Expected a bounded RGB8 image for DeepSeek-V4.1");
        const Size src(in->height, in->width);
        const auto tgt = target_size(src);
        const int h = tgt.height / image_patch_edge;
        const int w = tgt.width / image_patch_edge;
        chk(h >= 1 && w >= 1 && image_span_tokens(h, w) <= image_max_span_tokens,
            "Image dimensions do not fit the DeepSeek-V4.1 token grid");
        const auto ps = img_patches(in->pixels, src, tgt);
        const SglangModelMediaPartV1 pt(SGLANG_MODEL_IMAGE, 1, h, w, nullptr, 0, ps.data(),
                                        ps.size());
        return sink(out, &pt);
    });
}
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
    SglangModelEventSinkV1 sink;
    void* ctx;
    bool emit(int32_t k, Sv t, Sz i = 0, Sv nm = "") const {
        const SglangModelEventV1 ev(k, bytes(t), i, bytes(nm));
        return sink(ctx, &ev) == 0;
    }
};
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
        return ph == Phase::reason
                   ? emit_r(pend, r) && flush_r(r)
                   : (ph != Phase::text || pend.empty() || r.emit(SGLANG_MODEL_CONTENT, pend));
    }
    bool emit_r(Sv s, const Recv& r) {
        if (s.empty())
            return true;
        if (!sep)
            return r.emit(SGLANG_MODEL_CONTENT, s);
        if (strm)
            return r.emit(SGLANG_MODEL_REASONING, s);
        return rbuf += s, true;
    }
    bool flush_r(const Recv& r) {
        return (!rbuf.empty() && !r.emit(SGLANG_MODEL_REASONING, rbuf)) ? false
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
                (end == st && !sep && !r.emit(SGLANG_MODEL_CONTENT, think_close)) || !flush_r(r))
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
        const bool ok = n == 0 || r.emit(SGLANG_MODEL_CONTENT, Sv(pend).substr(0, n));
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
            if (st != 0 && !r.emit(SGLANG_MODEL_CONTENT, Sv(pend).substr(0, st)))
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
        return r.emit(SGLANG_MODEL_TOOL_CALL, c.second, *idx, sidx ? sp.name : c.first)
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
Sz image_span_tokens(int ph, int pw) {
    return (static_cast<Sz>(mext(ph)) * (mext(pw) + 1)) + 2;
}
constinit const decltype(SglangModelV1::prepare_rgb) prepare_rgb = prep_rgb<void>;
int expand_media([[maybe_unused]] const void* m, SglangModelTokensV1 in,
                 const SglangModelMediaPartV1* parts, Sz count, SglangModelTokenSinkV1 sink,
                 void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        const std::span ids(in.data, in.size);
        chk(static_cast<Sz>(std::ranges::count(ids, image_token_id)) == count,
            "Image placeholders do not match DeepSeek-V4.1 image inputs");
        if (count == 0)
            return sink(out, in);
        constexpr int kMaxP = image_max_span_tokens * image_downsample_ratio;
        std::vector<Sz> spans;
        spans.reserve(count);
        Sz total = ids.size() - count;
        for (const auto& p : std::span(parts, count)) {
            chk(p.kind == SGLANG_MODEL_IMAGE && p.temporal_pairs == 1 && p.patch_height >= 1 &&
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
        return sink(out, {exp.data(), exp.size()});
    });
}
int parser_create([[maybe_unused]] const void* m, const SglangModelOutputOptionsV1* o,
                  SglangModelParserV1** out, SglangErrorV1* err) {
    *out = nullptr;
    return guard(err, [&] {
        auto ts = read_tools(o->tools.tools);
        const bool pt = !ts.empty();
        return *out = reinterpret_cast<SglangModelParserV1*>(
                   std::make_unique<Parser>(std::move(ts), pt, o->separate_reasoning != 0,
                                            o->stream_reasoning != 0, o->prompt_has_open_think != 0,
                                            o->tools.parallel != 0, false)
                       .release()),
               0;
    });
}
int parser_push(SglangModelParserV1* op, SglangStringV1 t, SglangModelEventSinkV1 s, void* ctx,
                SglangErrorV1* err) {
    return guard(err,
                 [&] { return reinterpret_cast<Parser*>(op)->push(view(t), {s, ctx}) ? 0 : 1; });
}
int parser_finish(SglangModelParserV1* op, int32_t end, SglangModelEventSinkV1 s, void* ctx,
                  SglangErrorV1* err) {
    return end == SGLANG_MODEL_PARSER_CANCEL ? SGLANG_MODEL_OK : guard(err, [&] {
        return reinterpret_cast<Parser*>(op)->finish({s, ctx}) ? 0 : 1;
    });
}
size_t parser_calls(const SglangModelParserV1* op) {
    return reinterpret_cast<const Parser*>(op)->ncalls;
}
void parser_release(SglangModelParserV1* op) {
    delete reinterpret_cast<Parser*>(op);
}
int separate_reasoning([[maybe_unused]] const void* m, SglangStringV1 t, const SglangStringV1 nm,
                       const SglangModelReasoningSinksV1* s, SglangErrorV1* err) {
    if (view(nm) != parser_name)
        return status(err, SGLANG_MODEL_INVALID);
    auto b = view(t);
    const bool open = take(b, think_open);
    auto r = until(b, think_close);
    if (open && !r)
        r = std::exchange(b, {});
    if (b.ends_with(eos))
        b.remove_suffix(eos.size());
    const auto rc = s->reasoning(s->context, bytes(r.value_or("")));
    return delivered(err, rc == 0 ? s->content(s->context, bytes(b)) : rc);
}
int parse_tool_calls([[maybe_unused]] const void* m, const SglangModelToolParseV1* req,
                     SglangModelEventSinkV1 s, void* ctx, SglangErrorV1* err) {
    if (view(req->parser) != parser_name)
        return status(err, SGLANG_MODEL_INVALID);
    return guard(err, [&] {
        Parser p(read_tools(req->tools), true, false, true, false, true, true);
        const Recv r(s, ctx);
        return (r.emit(SGLANG_MODEL_CONTENT, {}) && p.push(view(req->text), r) && p.finish(r)) ? 0
                                                                                               : 1;
    });
}
}
