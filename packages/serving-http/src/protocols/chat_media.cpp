#include "sglang/serving_http/chat_media.h"
#include "sglang/serving_http/types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace sglang::serving_http {
namespace {

using namespace std::string_view_literals;
using json::get;
using Sv = std::string_view;
using Obj = json::OrderedObject;
using Val = json::Value;
using Sz = std::size_t;
using U8 = std::uint8_t;
using U64 = std::uint64_t;
template <typename T> using Vec = std::vector<T>;
template <typename T> using Opt = std::optional<T>;

template <typename T> constexpr T as(auto v) noexcept {
    return static_cast<T>(v);
}

constexpr auto kRgb = "data:application/x-sglang-rgb8;base64,"sv;
constexpr auto kB64Err = "Expected canonical base64 RGB8";

constexpr auto bad = [](bool ok, const char* m) {
    if (!ok)
        throw std::invalid_argument(m);
};

constexpr auto trap = [](auto&& f) noexcept {
    try {
        return f(), 0;
    } catch (...) {
        return 1;
    }
};

constexpr auto gobj = [](const Obj* o, Sv k) -> const Obj* {
    const auto* v = o != nullptr ? get(*o, k) : nullptr;
    return v != nullptr ? v->ordered_object() : nullptr;
};

constexpr auto gsv = [](const Obj& o, Sv k) {
    const auto* v = get(o, k);
    return v != nullptr ? v->string().value_or("") : Sv{};
};

constexpr auto img_lim = [](bool ds) {
    return ds ? ImageDecodeLimits{
                    1,
                    static_cast<std::uint32_t>(deepseek_v41_image_max_source_dimension),
                    deepseek_v41_image_max_source_pixels,
                    true,
                }
              : ImageDecodeLimits{};
};

int req_int(const Obj& p, Sv k, int lo, int hi) {
    const auto* v = get(p, k);
    const auto n = v != nullptr ? v->unsigned_integer() : Opt<U64>{};
    if (!n || *n < as<U64>(lo) || *n > as<U64>(hi))
        throw std::invalid_argument("Missing or out-of-range decoded media field: " +
                                    std::string(k));
    return as<int>(*n);
}

constexpr auto kB64 = [] {
    constexpr auto a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"sv;
    std::array<std::int8_t, 256> d{};
    d.fill(-1);
    for (Sz i = 0; i < a.size(); ++i)
        d[as<unsigned char>(a[i])] = as<std::int8_t>(i);
    return d;
}();

constexpr auto b64_ok = [](Sv s) {
    return std::ranges::all_of(s, [](unsigned char c) { return kB64[c] >= 0; });
};

Vec<U8> dec_b64(Sv enc, const char* err) {
    if (enc.empty())
        return {};
    bad(enc.size() % 4 == 0 && enc.size() <= as<Sz>(std::numeric_limits<int>::max()), err);
    Vec<U8> out(enc.size() / 4 * 3);
    for (Sz i = 0, o = 0; i < enc.size(); i += 4, o += 3) {
        const auto d0 = kB64[as<unsigned char>(enc[i])];
        const auto d1 = kB64[as<unsigned char>(enc[i + 1])];
        const auto c2 = enc[i + 2];
        const auto c3 = enc[i + 3];
        const auto d2 = c2 == '=' ? std::int8_t{0} : kB64[as<unsigned char>(c2)];
        const auto d3 = c3 == '=' ? std::int8_t{0} : kB64[as<unsigned char>(c3)];
        bad(d0 >= 0 && d1 >= 0 && d2 >= 0 && d3 >= 0, err);
        const auto v = (as<std::uint32_t>(d0) << 18U) | (as<std::uint32_t>(d1) << 12U) |
                       (as<std::uint32_t>(d2) << 6U) | as<std::uint32_t>(d3);
        out[o] = as<U8>((v >> 16U) & 0xffU);
        out[o + 1] = as<U8>((v >> 8U) & 0xffU);
        out[o + 2] = as<U8>(v & 0xffU);
    }
    return out;
}

#if defined(SGLANG_IMAGE_PNG) || defined(SGLANG_IMAGE_JPEG) || defined(SGLANG_VIDEO_MP4)
Vec<U8> dec_cmp(Sv enc, bool ds) {
    bad(!enc.empty() && enc.size() <= (ds ? 16ULL : 2ULL) * (1ULL << 20) && enc.size() % 4 == 0,
        "Invalid compressed media base64 length");
    constexpr auto err = "Expected canonical base64 compressed media";
    const Sz pad = enc.back() == '=' ? 1U + as<Sz>(enc[enc.size() - 2] == '=') : 0U;
    const auto pay = enc.substr(0, enc.size() - pad);
    const auto tail = as<unsigned>(kB64[as<unsigned char>(pay.back())]);
    bad((pad == 0 || (tail & (pad == 2 ? 15U : 3U)) == 0) && b64_ok(pay), err);
    auto b = dec_b64(enc, err);
    b.resize(b.size() - pad);
    return b;
}
#endif

Opt<DecodedMedia> dec_inline([[maybe_unused]] Sv u, [[maybe_unused]] bool img,
                             [[maybe_unused]] bool ds, [[maybe_unused]] const Obj& chat) {
    [[maybe_unused]] const auto strip = [&](Sv p) {
        return u.starts_with(p) ? Opt<Sv>(u.substr(p.size())) : Opt<Sv>{};
    };
#ifdef SGLANG_IMAGE_PNG
    if (img)
        if (const auto b = strip("data:image/png;base64,"sv))
            return decode_png(dec_cmp(*b, ds), img_lim(ds));
#endif
#ifdef SGLANG_IMAGE_JPEG
    if (img && ds)
        for (const auto p : {"data:image/jpeg;base64,"sv, "data:image/jpg;base64,"sv})
            if (const auto b = strip(p))
                return decode_jpeg(dec_cmp(*b, true), img_lim(true));
#endif
#ifdef SGLANG_VIDEO_MP4
    if (!img && !ds)
        if (const auto b = strip("data:video/mp4;base64,"sv)) {
            if (get(chat, "mm_processor_kwargs") != nullptr) {
                const auto* fs = gobj(&chat, "mm_processor_kwargs");
                const auto* sm = fs != nullptr ? get(*fs, "do_sample_frames") : nullptr;
                bad(sm != nullptr && fs->size() == 1 && sm->boolean() == false,
                    "Inline MP4 supports only do_sample_frames=false");
            }
            int nf = 4;
            if (get(chat, "media_io_kwargs") != nullptr) {
                const auto* fs = gobj(&chat, "media_io_kwargs");
                const auto* v = gobj(fs, "video");
                bad(v != nullptr && fs->size() == 1 && v->size() == 3 &&
                        gsv(*v, "video_backend") == "opencv" && gsv(*v, "backend") == "opencv",
                    "Unsupported inline MP4 sampling options");
                nf = req_int(*v, "num_frames", 2, max_selected_frames);
            }
            return decode_mp4(dec_cmp(*b, false), nf);
        }
#endif
    return std::nullopt;
}

MediaPart parse_part(const Obj& part, Sv ty, const Obj& chat, bool ds) {
    const bool img = ty == "image_url";
    bad(!ds || img, "DeepSeek-V4.1 accepts inline images for visual input");
    const auto kind = img ? SGLANG_MEDIA_KIND_IMAGE : SGLANG_MEDIA_KIND_VIDEO;
    const auto* pay = gobj(&part, ty);
    bad(part.size() == 2 && pay != nullptr, "Expected an image_url or video_url object");
    Sz nf = pay->size();
    if (ds && img && get(*pay, "detail") != nullptr) {
        const auto d = gsv(*pay, "detail");
        bad(d == "auto" || d == "low" || d == "high",
            "image_url.detail must be auto, low, or high");
        --nf;
    }
    const auto u = gsv(*pay, "url");
    if (nf == 1)
        if (auto d = dec_inline(u, img, ds, chat))
            return MediaPart{kind, {}, d->height, d->width, std::move(d->video), std::move(d->rgb)};
    bad(u.starts_with(kRgb), "Expected an enabled inline media data URL with matching MIME");
    bad(nf == (img ? 3U : 6U), "Unexpected fields in decoded RGB8 media object");
    const auto lim = img_lim(ds);
    const auto lo = as<int>(lim.min_dimension);
    const auto hi = as<int>(lim.max_dimension);
    MediaPart r{
        kind,
        u.substr(kRgb.size()),
        req_int(*pay, "height", lo, hi),
        req_int(*pay, "width", lo, hi),
        VideoMetadata(),
        Vec<U8>(),
    };
    if (img) {
        validate_image_dimensions(r.height, r.width, lim);
    } else {
        auto& vm = r.video;
        const auto* fps = get(*pay, "source_fps");
        vm.source_frame_count = req_int(*pay, "source_frame_count", 2, 1'000'000'000);
        vm.source_fps = fps != nullptr ? fps->number().value_or(0) : 0;
        bad(std::isfinite(vm.source_fps) && vm.source_fps >= 0.001 && vm.source_fps <= 1'000'000,
            "source_fps must be finite and in [0.001, 1000000]");
        const auto* iv = get(*pay, "frame_indices");
        const auto* idx = iv != nullptr ? iv->array() : nullptr;
        bad(idx != nullptr && idx->size() >= 2 && idx->size() <= max_selected_frames,
            "Expected 2 to 32 selected video frame indices");
        for (const auto& it : *idx) {
            const auto n = it.unsigned_integer();
            bad(n && *n < as<U64>(vm.source_frame_count) &&
                    (vm.frame_indices.empty() || *n >= as<U64>(vm.frame_indices.back())),
                "Frame indices must be nondecreasing source ordinals");
            vm.frame_indices.push_back(as<int>(n.value_or(0)));
        }
    }
    const Sz frames = img ? 1U : r.video.frame_indices.size();
    bad(r.encoded.size() == frames * as<Sz>(r.height) * as<Sz>(r.width) * 4U,
        "Decoded RGB8 byte count disagrees with media dimensions");
    bad(b64_ok(r.encoded), kB64Err);
    return r;
}

constexpr auto media_ty = [](const Obj& p) {
    const auto t = gsv(p, "type");
    return t == "image_url" || t == "video_url" ? Opt<Sv>(t) : Opt<Sv>{};
};

constexpr auto has_med = [](const Val& v) {
    const auto* t = v.ordered_object();
    const auto* cv = t != nullptr ? get(*t, "content") : nullptr;
    const auto* ps = cv != nullptr ? cv->array() : nullptr;
    return ps != nullptr && std::ranges::any_of(*ps, [](const Val& x) {
               const auto* o = x.ordered_object();
               return o != nullptr && media_ty(*o).has_value();
           });
};

Val norm_turn(const Obj& turn, bool ds, const Obj& chat, Sz& rem_b, Vec<MediaPart>& parts) {
    json::Array nc;
    const bool is_u = gsv(turn, "role") == "user";
    for (const auto& pv : *get(turn, "content")->array()) {
        const auto* po = pv.ordered_object();
        const auto ty = po != nullptr ? media_ty(*po) : Opt<Sv>{};
        if (!ty) {
            nc.push_back(pv);
            continue;
        }
        bad(is_u && (ds || parts.size() < 4),
            ds ? "Decoded media requires user content"
               : "Decoded media requires user content and up to four parts");
        auto in = parse_part(*po, *ty, chat, ds);
        if (ds) {
            const Sz b = (in.kind == SGLANG_MEDIA_KIND_IMAGE ? 1U : in.video.frame_indices.size()) *
                         as<Sz>(in.height) * as<Sz>(in.width) * 3U;
            bad(b <= rem_b, "Decoded images exceed the total RGB byte budget");
            rem_b -= b;
        }
        parts.push_back(std::move(in));
        nc.emplace_back(Obj{{"type", *ty == "image_url" ? "image" : "video"}});
    }
    Obj rt;
    for (const auto& [k, v] : turn)
        rt.emplace_back(k, k == "content" ? Val(std::exchange(nc, {})) : v);
    return rt;
}

void chk_patches(const Vec<MediaPart>& ps) {
    int rp = 16384;
    for (const auto& p : ps) {
        const bool img = p.kind == SGLANG_MEDIA_KIND_IMAGE;
        int h = p.height;
        int w = p.width;
        const Sz f = img ? 1U : p.video.frame_indices.size();
        if (!img && std::min(h, w) < 32) {
            const double s = 32.0 / std::min(h, w);
            h = as<int>(h * s);
            w = as<int>(w * s);
        }
        const double sc =
            std::max(1.0, std::sqrt((img ? 65536.0 : 4096.0) / (as<double>(f) * h * w)));
        const int fp =
            (as<int>(std::ceil(h * sc / 32)) * 2) * (as<int>(std::ceil(w * sc / 32)) * 2);
        bad(fp <= 4096, "Decoded media exceeds the per-frame vision patch budget");
        bad((rp -= fp * as<int>((f + 1) / 2)) >= 0,
            "Decoded media exceeds the total vision patch budget");
    }
}

}

MediaViews::MediaViews(const Vec<PreparedMedia>& src) : timestamps_(src.size()) {
    parts_.reserve(src.size());
    for (Sz i = 0; i < src.size(); ++i) {
        const auto& p = src[i];
        auto& ts = timestamps_[i];
        ts.reserve(p.video_timestamps.size());
        for (const auto& t : p.video_timestamps)
            ts.emplace_back(SglangTokenSpanV2{t.data(), t.size()});
        parts_.emplace_back(SglangMediaPartV2{
            p.kind,
            p.temporal_pairs,
            p.patch_height,
            p.patch_width,
            ts.data(),
            ts.size(),
            p.patches.data(),
            p.patches.size(),
        });
    }
}

const Vec<SglangMediaPartV2>& MediaViews::parts() const {
    return parts_;
}

Opt<ChatMedia> parse_chat_media(const Obj& chat, bool enabled, const Tokenizer& tok) {
    const auto* mv = get(chat, "messages");
    const auto* ms = mv != nullptr ? mv->array() : nullptr;
    if (ms == nullptr || !std::ranges::any_of(*ms, has_med))
        return std::nullopt;
    bad(enabled, "Decoded media is unavailable on this chat route");
    const bool ds = tok.profile().tool_call_parser == "deepseek_v41";
    ChatMedia out;
    Sz rem = 192ULL << 20;
    json::Array nm;
    nm.reserve(ms->size());
    for (const auto& it : *ms)
        nm.push_back(has_med(it) ? norm_turn(*it.ordered_object(), ds, chat, rem, out.parts) : it);
    if (!ds)
        chk_patches(out.parts);
    bool iv = false;
    bool im = true;
    for (const auto& p : out.parts) {
        iv = iv || (p.kind == SGLANG_MEDIA_KIND_VIDEO && !p.rgb.empty());
        im = im && !p.rgb.empty();
    }
    for (const auto& [k, v] : chat)
        if (!iv || (k != "media_io_kwargs" && k != "mm_processor_kwargs")) {
            if (im && k == "model" && v.string() == "benchmark")
                out.chat.emplace_back(k, Val(std::string(tok.model_name())));
            else
                out.chat.emplace_back(k, k == "messages" ? Val(std::exchange(nm, {})) : v);
        }
    return out;
}

Vec<PreparedMedia> prepare_chat_media(const Vec<MediaPart>& parts, const Tokenizer& tok) {
    Vec<PreparedMedia> out;
    out.reserve(parts.size());
    const bool ds = tok.profile().tool_call_parser == "deepseek_v41";
    Sz rem_b = 128ULL << 20;
    int rem_p = 16384;
    const auto on_prep = +[](void* ctx, const SglangMediaPartV2* p, SglangTokenSpanV2,
                             const SglangModelDepMediaSpanV2*) noexcept {
        return trap([&] {
            if (p == nullptr)
                return;
            auto& r = *static_cast<PreparedMedia*>(ctx);
            r = PreparedMedia{p->kind, p->temporal_pairs, p->patch_height, p->patch_width, {}, {}};
            if (p->patch_count != 0)
                r.patches.assign(p->patches, p->patches + p->patch_count);
            for (const auto& t : std::span(p->video_timestamps, p->video_timestamp_count))
                r.video_timestamps.emplace_back(t.data, t.data + t.size);
        });
    };
    for (const auto& p : parts) {
        const auto dec = p.rgb.empty() ? dec_b64(p.encoded, kB64Err) : Vec<U8>{};
        const auto& rgb = p.rgb.empty() ? dec : p.rgb;
        const SglangMediaRgbV2 in{
            p.kind,
            p.height,
            p.width,
            rgb.data(),
            rgb.size(),
            p.video.source_frame_count,
            p.video.source_fps,
            {p.video.frame_indices.data(), p.video.frame_indices.size()},
        };
        SglangModelMediaPrepV2 req{};
        req.rgb = &in;
        PreparedMedia cur{};
        SglangErrorV1 err{};
        model_status(tok.api().media_prepare(tok.context(), SGLANG_MODEL_MEDIA_OP_PREPARE_RGB, &req,
                                             on_prep, &cur, &err),
                     err);
        if (ds) {
            bad(cur.patches.size() <= rem_b / sizeof(float),
                "Prepared images exceed the total patch byte budget");
            rem_b -= cur.patches.size() * sizeof(float);
        } else {
            const int tp = cur.temporal_pairs;
            const int ph = cur.patch_height;
            const int pw = cur.patch_width;
            bad(tp >= 1 && ph >= 1 && pw >= 1 && ph <= 4096 / pw && tp <= rem_p / (ph * pw),
                "Decoded media exceeds the vision patch budget");
            rem_p -= tp * ph * pw;
        }
        out.push_back(std::move(cur));
    }
    return out;
}

Vec<int> expand_prepared_chat_media(const Vec<int>& ids, const Vec<PreparedMedia>& parts,
                                    const Tokenizer& tok) {
    Vec<int> out;
    const MediaViews vs(parts);
    SglangModelMediaPrepV2 req{};
    req.tokens = {ids.data(), ids.size()};
    req.parts = vs.parts().data();
    req.part_count = vs.parts().size();
    SglangErrorV1 err{};
    const auto cb = +[](void* ctx, const SglangMediaPartV2*, SglangTokenSpanV2 ts,
                        const SglangModelDepMediaSpanV2*) noexcept {
        return trap([&] {
            if (ts.size != 0) {
                auto& o = *static_cast<Vec<int>*>(ctx);
                o.insert(o.end(), ts.data, ts.data + ts.size);
            }
        });
    };
    model_status(
        tok.api().media_prepare(tok.context(), SGLANG_MODEL_MEDIA_OP_EXPAND, &req, cb, &out, &err),
        err);
    return out;
}

Vec<int> expand_chat_media(MediaPrompt& prompt, const Vec<MediaPart>& parts, const Tokenizer& tok) {
    prompt.parts = prepare_chat_media(parts, tok);
    const auto ids = expand_prepared_chat_media(prompt.template_ids, prompt.parts, tok);
    prompt.expanded_tokens = ids.size();
    return ids;
}

}
