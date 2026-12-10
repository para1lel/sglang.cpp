#include "sglang/tokenizer_codec/media_preprocess.h"

#include "sglang/tokenizer_codec/media_resize.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace sglang::tokenizer_codec {
namespace {

using media_detail::Resize;
using media_detail::ResizeFilter;
using media_detail::rgb_bytes;
using media_detail::Size;

constexpr int kPatch = 16;
constexpr int kTemporal = 2;
constexpr int kSpatial = kPatch * 2;
constexpr int kMaxDim = 16384;
constexpr int kMaxSrcFrames = 1000000000;
constexpr int kMaxSelFrames = 768;
constexpr std::size_t kByteLimit = std::size_t{256} << 20;

constexpr int kDsPatch = 14;
constexpr int kDsDown = 3;
constexpr int kDsMaxSpan = 1024;
constexpr int kDsMaxDim = 16384;
constexpr std::size_t kDsMaxPx = std::size_t{16} * 1024 * 1024;
constexpr int kDsMinPx = 295936;
constexpr int kDsCell = kDsPatch * kDsDown;
constexpr int kDsPVal = 3 * kDsPatch * kDsPatch;
constexpr std::size_t kDsMaxBuf = std::size_t{128} * 1024 * 1024;

void validate_rgb(const DecodedRgb& rgb) {
    if (rgb.height <= 0 || rgb.width <= 0 || rgb.height > kMaxDim || rgb.width > kMaxDim ||
        rgb.frame_count <= 0 || rgb.data == nullptr)
        throw std::invalid_argument("Invalid decoded RGB dimensions, frame count or data");
    const auto fb = rgb_bytes({rgb.height, rgb.width});
    if (static_cast<std::size_t>(rgb.frame_count) > kByteLimit / fb)
        throw std::length_error("Decoded RGB exceeds the byte limit");
    if (rgb.size_bytes != fb * rgb.frame_count)
        throw std::invalid_argument("Decoded RGB byte length does not match its shape");
}

void validate_source(int count, double fps) {
    if (count < kTemporal || count > kMaxSrcFrames || !std::isfinite(fps) || fps < 0.001 ||
        fps > 1000000)
        throw std::invalid_argument("Invalid source video frame count or FPS");
}

int round_mult(int v, int u) {
    const int q = v / u;
    const int r = v % u;
    return u * (q + static_cast<int>((2 * r) > u || ((2 * r) == u && q % 2 != 0)));
}

int ds_mext(int p) {
    return (p + kDsDown - 1) / kDsDown;
}

std::size_t ds_span_tokens(int ph, int pw) {
    return (static_cast<std::size_t>(ds_mext(ph)) * (ds_mext(pw) + 1)) + 2;
}

int ds_r_even(double v) {
    const int w = static_cast<int>(v);
    const double f = v - w;
    return w + static_cast<int>(f > 0.5 || (f == 0.5 && w % 2 != 0));
}

Size ds_target_size(Size src) {
    if (const auto px = static_cast<std::size_t>(src.height) * src.width; px < kDsMinPx) {
        const double s = std::sqrt(kDsMinPx / static_cast<double>(px));
        src = {static_cast<int>(src.height * s), static_cast<int>(src.width * s)};
    }
    const Size al((src.height + kDsPatch - 1) / kDsPatch * kDsPatch,
                  (src.width + kDsPatch - 1) / kDsPatch * kDsPatch);
    if (ds_span_tokens(al.height / kDsPatch, al.width / kDsPatch) <= kDsMaxSpan)
        return al;
    const double r = static_cast<double>(src.height) / src.width;
    const double w = std::sqrt(((kDsMaxSpan - 2) / r) + 0.25) - 0.5;
    const double h = w * r;
    if (w < 1.0)
        return {(kDsMaxSpan - 2) / 2 * kDsCell, kDsCell};
    if (h < 1.0)
        return {kDsCell, (kDsMaxSpan - 3) * kDsCell};
    const double s =
        std::min(std::floor(w) * kDsCell / src.width, std::floor(h) * kDsCell / src.height);
    return {
        static_cast<int>(src.height * s / kDsPatch) * kDsPatch,
        static_cast<int>(src.width * s / kDsPatch) * kDsPatch,
    };
}

constexpr auto kDsNorm = [] {
    std::array<float, 256> v{};
    for (std::size_t b = 0; b < v.size(); ++b) {
        const auto bits =
            std::bit_cast<std::uint32_t>(((static_cast<float>(b) / 255.0F) - 0.5F) / 0.5F);
        v[b] = std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U);
    }
    return v;
}();

std::vector<float> ds_img_patches(const std::uint8_t* px, Size src, Size tgt) {
    Size cont = tgt;
    const double ir = static_cast<double>(src.width) / src.height;
    const double tr = static_cast<double>(tgt.width) / tgt.height;
    if (ir > tr)
        cont.height = ds_r_even(static_cast<double>(src.height) / src.width * tgt.width);
    else if (ir < tr)
        cont.width = ds_r_even(static_cast<double>(src.width) / src.height * tgt.height);
    if (cont.height < 1 || cont.width < 1)
        throw std::invalid_argument("Image aspect ratio is too extreme to resize");
    const auto top = ds_r_even((tgt.height - cont.height) * 0.5);
    const auto left = ds_r_even((tgt.width - cont.width) * 0.5);
    Resize rsz(src, cont, ResizeFilter::PillowBicubic, kDsMaxBuf);
    const auto* rgb = rsz.apply(px);
    std::vector<float> out(rgb_bytes(tgt), kDsNorm[127]);
    const int pw = tgt.width / kDsPatch;
    for (int r = 0; r < cont.height; ++r)
        for (int c = 0; c < cont.width; ++c) {
            const int y = r + top;
            const int x = c + left;
            const auto off =
                (((static_cast<std::size_t>(y / kDsPatch) * static_cast<std::size_t>(pw)) +
                  static_cast<std::size_t>(x / kDsPatch)) *
                 kDsPVal) +
                (static_cast<std::size_t>(y % kDsPatch) * static_cast<std::size_t>(kDsPatch)) +
                static_cast<std::size_t>(x % kDsPatch);
            const auto p = ((static_cast<std::size_t>(r) * cont.width) + c) * 3;
            for (std::size_t ch = 0; ch < 3; ++ch)
                out[off + (ch * kDsPatch * kDsPatch)] = kDsNorm[rgb[p + ch]];
        }
    return out;
}

struct ResizeSpec {
    int factor;
    int frames;
    int rframes;
    double lo;
    double hi;
    bool min_f;
};

Size smart_resize(Size in, const ResizeSpec& sp) {
    if (std::max(in.height, in.width) > 200 * std::min(in.height, in.width))
        throw std::invalid_argument("Media aspect ratio exceeds 200");
    const int mr = sp.min_f ? sp.factor : 0;
    Size out{
        std::max(mr, round_mult(in.height, sp.factor)),
        std::max(mr, round_mult(in.width, sp.factor)),
    };
    const double rarea = static_cast<double>(sp.rframes) * out.height * out.width;
    const double sarea = static_cast<double>(sp.frames) * in.height * in.width;
    if (rarea > sp.hi) {
        const double sc = std::sqrt(sarea / sp.hi);
        out = {
            static_cast<int>(std::floor(in.height / sc / sp.factor)) * sp.factor,
            static_cast<int>(std::floor(in.width / sc / sp.factor)) * sp.factor,
        };
        if (!sp.min_f)
            out = {std::max(out.height, sp.factor), std::max(out.width, sp.factor)};
    } else if (rarea < sp.lo) {
        const double sc = std::sqrt(sp.lo / sarea);
        out = {
            static_cast<int>(std::ceil(in.height * sc / sp.factor)) * sp.factor,
            static_cast<int>(std::ceil(in.width * sc / sp.factor)) * sp.factor,
        };
    }
    if (out.height <= 0 || out.width <= 0)
        throw std::invalid_argument("Media resize produced an empty dimension");
    return out;
}

void pack_patch(const std::uint8_t* p, std::ptrdiff_t rbytes, float* out, int plane) {
    constexpr int kArea = kPatch * kPatch;
    for (int c = 0; c < 3; ++c) {
        auto* dst = out + (((static_cast<std::ptrdiff_t>(kTemporal) * c) + plane) * kArea);
        for (int r = 0; r < kPatch; ++r) {
            const auto* row = p + (r * rbytes) + c;
            for (int col = 0; col < kPatch; ++col)
                dst[col] =
                    (static_cast<float>(row[static_cast<std::ptrdiff_t>(col) * 3]) - 127.5F) /
                    127.5F;
            dst += kPatch;
        }
    }
}

void pack_plane(const std::uint8_t* rgb, Size sz, int plane, float* out) {
    const auto rbytes = static_cast<std::ptrdiff_t>(sz.width) * 3;
    for (int by = 0; by < sz.height; by += kSpatial) {
        for (int bx = 0; bx < sz.width; bx += kSpatial) {
            for (int ly = 0; ly < kSpatial; ly += kPatch) {
                for (int lx = 0; lx < kSpatial; lx += kPatch) {
                    const auto* p =
                        rgb + (((static_cast<std::size_t>(by + ly) * sz.width) + bx + lx) * 3);
                    pack_patch(p, rbytes, out, plane);
                    out += MediaPatches::patch_width;
                }
            }
        }
    }
}

MediaPatches prepare(const DecodedRgb& rgb, const std::vector<int>& idxs, Size mid, Size out) {
    const Size in{rgb.height, rgb.width};
    const int n = static_cast<int>(idxs.size());
    const int groups = (n + kTemporal - 1) / kTemporal;
    const auto ofb = rgb_bytes(out);
    if (ofb > kByteLimit / sizeof(float) / kTemporal / groups)
        throw std::length_error("Normalized patches exceed the byte limit");
    const auto vals = ofb * kTemporal * groups;
    Resize first(in, mid, ResizeFilter::Bilinear, kByteLimit);
    Resize last(mid, out, ResizeFilter::Bicubic, kByteLimit);
    MediaPatches res;
    res.grid_thw = {groups, out.height / kPatch, out.width / kPatch};
    res.pixels.resize(vals);
    const auto ifb = rgb_bytes(in);
    const auto gvals = vals / groups;
    for (int i = 0; i < n; ++i) {
        const auto* data = last.apply(first.apply(rgb.data + (idxs[i] * ifb)));
        auto* patch = res.pixels.data() + ((i / kTemporal) * gvals);
        const int plane = i % kTemporal;
        pack_plane(data, out, plane, patch);
        if (plane == 0 && i == n - 1)
            pack_plane(data, out, 1, patch);
    }
    return res;
}
}

std::vector<int> sample_video_frames(int count, double fps) {
    validate_source(count, fps);
    const double desired = std::min(std::max(count / fps * 2, 4.0),
                                    static_cast<double>(std::min(kMaxSelFrames, count)));
    const int n = static_cast<int>(desired / kTemporal) * kTemporal;
    const double step = static_cast<double>(count - 1) / (n - 1);
    std::vector<int> idxs(n);
    for (int i = 0; i < n - 1; ++i)
        idxs[i] = static_cast<int>(i * step);
    idxs.back() = count - 1;
    return idxs;
}

MediaPatches preprocess_image(const DecodedRgb& img) {
    validate_rgb(img);
    if (img.frame_count != 1)
        throw std::invalid_argument("Image preprocessing requires exactly one RGB frame");
    const Size in{img.height, img.width};
    return prepare(img, {0}, in, smart_resize(in, {kSpatial, 1, 1, 65536, 16777216, false}));
}

MediaPatches preprocess_video(const DecodedRgb& vid, const VideoMetadata& md,
                              VideoPreprocess prof) {
    validate_rgb(vid);
    validate_source(md.source_frame_count, md.source_fps);
    const bool legacy = prof == VideoPreprocess::SglangDefault;
    if (!legacy && prof != VideoPreprocess::Checkpoint)
        throw std::invalid_argument("Invalid video preprocessing profile");
    const bool all = legacy && md.frame_indices.empty();
    if (all) {
        if (vid.frame_count != md.source_frame_count)
            throw std::invalid_argument("Decoded video frame count differs from the source count");
    } else if (vid.frame_count < kTemporal || vid.frame_count > kMaxSelFrames ||
               md.frame_indices.size() != static_cast<std::size_t>(vid.frame_count) ||
               md.frame_indices.front() < 0 || md.frame_indices.back() >= md.source_frame_count ||
               !std::is_sorted(md.frame_indices.begin(), md.frame_indices.end())) {
        throw std::invalid_argument("Invalid preselected video frame indices");
    }
    auto sel =
        legacy ? sample_video_frames(md.source_frame_count, md.source_fps) : md.frame_indices;
    if (legacy && !all && sel != md.frame_indices)
        throw std::invalid_argument("Decoded video indices differ from the default sample");
    auto didxs = sel;
    if (!all)
        std::iota(didxs.begin(), didxs.end(), 0);
    const Size in{vid.height, vid.width};
    const int n = static_cast<int>(sel.size());
    const Size mid =
        legacy ? smart_resize(
                     in,
                     {
                         28,
                         1,
                         1,
                         128 * 28 * 28,
                         std::max(std::min(768.0 * 28 * 28, 90316800.0 / n * kTemporal), 105369.0),
                         true,
                     })
               : in;
    Size ci = mid;
    if (std::min(ci.height, ci.width) < kSpatial) {
        const double sc = static_cast<double>(kSpatial) / std::min(ci.height, ci.width);
        ci = {static_cast<int>(ci.height * sc), static_cast<int>(ci.width * sc)};
    }
    auto res =
        prepare(vid, didxs, mid,
                smart_resize(ci, {kSpatial, n, round_mult(n, kTemporal), 4096, 25165824, false}));
    res.timestamps_seconds.reserve((sel.size() + 1) / kTemporal);
    for (std::size_t i = 0; i < sel.size(); i += kTemporal) {
        const auto j = std::min(i + kTemporal - 1, sel.size() - 1);
        res.timestamps_seconds.push_back(((sel[i] / md.source_fps) + (sel[j] / md.source_fps)) / 2);
    }
    res.frame_indices = std::move(sel);
    return res;
}

DeepSeekMediaPatches preprocess_deepseek_image(const DecodedRgb& img) {
    if (img.data == nullptr || img.height < 1 || img.height > kDsMaxDim || img.width < 1 ||
        img.width > kDsMaxDim || img.frame_count != 1)
        throw std::invalid_argument("Expected a bounded RGB8 image for DeepSeek-V4.1");
    const auto px = static_cast<std::size_t>(img.height) * img.width;
    if (px > kDsMaxPx || img.size_bytes != px * 3)
        throw std::invalid_argument("Expected a bounded RGB8 image for DeepSeek-V4.1");
    const Size src{img.height, img.width};
    const auto tgt = ds_target_size(src);
    const int h = tgt.height / kDsPatch;
    const int w = tgt.width / kDsPatch;
    if (h < 1 || w < 1 || ds_span_tokens(h, w) > kDsMaxSpan)
        throw std::invalid_argument("Image dimensions do not fit the DeepSeek-V4.1 token grid");
    return {h, w, ds_img_patches(img.data, src, tgt)};
}

namespace media_detail {
namespace {

double filter_weight(double d, ResizeFilter f) {
    const double x = std::abs(d);
    if (f == ResizeFilter::Bilinear)
        return std::max(1.0 - x, 0.0);
    constexpr double c = -0.5;
    if (x < 1.0)
        return ((((c + 2.0) * x) - (c + 3.0)) * x * x) + 1.0;
    if (x < 2.0)
        return (((((c * x) - (5.0 * c)) * x) + (8.0 * c)) * x) - (4.0 * c);
    return 0.0;
}

std::uint8_t round_byte(float v) {
    const int w = static_cast<int>(v);
    const float f = v - static_cast<float>(w);
    return static_cast<std::uint8_t>(
        std::clamp(w + static_cast<int>(f > 0.5F || (f == 0.5F && w % 2 != 0)), 0, 255));
}

template <typename In> float bilinear(const In* p, std::size_t st, const std::vector<float>& ws) {
    float v = p[0] * ws.front();
    for (std::size_t i = 1; i < ws.size(); ++i)
        v = std::fma(p[i * st], ws[i], v);
    return v;
}

constexpr auto bilinear_byte = [](const auto* p, std::size_t st, const auto& ws) {
    return round_byte(bilinear(p, st, ws));
};

auto bicubic(int prec) {
    const auto sh = static_cast<unsigned>(prec);
    return [sh](const std::uint8_t* p, std::size_t st, const auto& ws) {
        auto v = static_cast<std::int64_t>(std::uint64_t{1} << (sh - 1U));
        for (std::size_t i = 0; i < ws.size(); ++i)
            v += p[i * st] * ws[i];
        return static_cast<std::uint8_t>(std::min<std::uint64_t>(
            static_cast<std::uint64_t>(std::max<std::int64_t>(v, 0)) >> sh, 255));
    };
}
}

std::size_t rgb_bytes(Size s) {
    return static_cast<std::size_t>(s.height) * s.width * 3;
}

Resize::Resize(Size in, Size out, ResizeFilter f, std::size_t limit)
    : input_(in), middle_{in.height, out.width}, output_(out) {
    if (rgb_bytes(middle_) > limit || rgb_bytes(output_) > limit)
        throw std::length_error("Media resize workspace exceeds the byte limit");
    const bool cw = in.width != out.width;
    const bool ch = in.height != out.height;
    if (f == ResizeFilter::Bilinear) {
        if (cw)
            bilinear_horizontal_ = make_weights<float>(in.width, out.width, f);
        if (ch)
            bilinear_vertical_ = make_weights<float>(in.height, out.height, f);
        if (cw && ch) {
            if (rgb_bytes(middle_) > limit / sizeof(float))
                throw std::length_error("Media resize workspace exceeds the byte limit");
            bilinear_temporary_.resize(rgb_bytes(middle_));
        }
    } else {
        if (cw)
            horizontal_precision_ = make_fixed_weights(in.width, out.width, f, horizontal_);
        if (ch)
            vertical_precision_ = make_fixed_weights(in.height, out.height, f, vertical_);
        if (cw && ch)
            temporary_.resize(rgb_bytes(middle_));
    }
    if (cw || ch)
        result_.resize(rgb_bytes(out));
}

template <typename W>
std::vector<Resize::Tap<W>> Resize::make_weights(int in, int out, ResizeFilter f) {
    const W sc = static_cast<W>(in) / out;
    const W st = std::max(W{1}, sc);
    const W inv = 1.0 / st;
    const W sup = st * (f == ResizeFilter::Bilinear ? 1 : 2);
    const int mt = (2 * static_cast<int>(std::ceil(sup))) + 1;
    std::vector<Tap<W>> axis;
    axis.reserve(out);
    for (int i = 0; i < out; ++i) {
        const W ctr = sc * (i + 0.5);
        const int first = std::max(0, static_cast<int>(std::floor(ctr - sup + 0.5)));
        const int end = std::min({in, first + mt, static_cast<int>(std::floor(ctr + sup + 0.5))});
        auto& tap = axis.emplace_back(Tap<W>{first, {}});
        tap.weights.reserve(end - first);
        W sum = 0;
        for (int s = first; s < end; ++s) {
            const W w = filter_weight((s - ctr + 0.5) * inv, f);
            tap.weights.push_back(w);
            sum += w;
        }
        for (auto& w : tap.weights)
            w /= sum;
    }
    return axis;
}

int Resize::make_fixed_weights(int in, int out, ResizeFilter f, std::vector<Tap<int>>& axis) {
    const auto cs = make_weights<double>(in, out, f);
    int prec = 22;
    if (f != ResizeFilter::PillowBicubic) {
        double mw = 0;
        for (const auto& t : cs)
            mw = std::max(mw, *std::max_element(t.weights.begin(), t.weights.end()));
        prec = 0;
        while (prec < 22 && std::round(std::ldexp(mw, prec + 1)) < 32768)
            ++prec;
    }
    axis.reserve(out);
    for (const auto& c : cs) {
        auto& t = axis.emplace_back(Tap<int>{c.first, {}});
        t.weights.reserve(c.weights.size());
        for (const double w : c.weights)
            t.weights.push_back(static_cast<int>(std::round(std::ldexp(w, prec))));
    }
    return prec;
}

template <typename In, typename Out, typename W, typename Acc>
void Resize::apply_axis(const In* in, Size src, Out* out, Size dst, const std::vector<Tap<W>>& axis,
                        bool horiz, Acc acc) {
    const auto rb = static_cast<std::size_t>(src.width) * 3;
    const std::size_t st = horiz ? 3 : rb;
    for (int r = 0; r < dst.height; ++r) {
        for (int c = 0; c < dst.width; ++c) {
            const auto& tap = axis[horiz ? c : r];
            const auto* p = in + ((horiz ? r : tap.first) * rb) + ((horiz ? tap.first : c) * 3);
            for (int ch = 0; ch < 3; ++ch)
                *out++ = acc(p + ch, st, tap.weights);
        }
    }
}

const std::uint8_t* Resize::apply(const std::uint8_t* in) {
    if (!bilinear_horizontal_.empty() && !bilinear_vertical_.empty()) {
        apply_axis(in, input_, bilinear_temporary_.data(), middle_, bilinear_horizontal_, true,
                   bilinear<std::uint8_t>);
        apply_axis(bilinear_temporary_.data(), middle_, result_.data(), output_, bilinear_vertical_,
                   false, bilinear_byte);
        return result_.data();
    }
    if (!bilinear_horizontal_.empty() || !bilinear_vertical_.empty()) {
        const bool h = !bilinear_horizontal_.empty();
        apply_axis(in, input_, result_.data(), output_,
                   h ? bilinear_horizontal_ : bilinear_vertical_, h, bilinear_byte);
        return result_.data();
    }
    if (!horizontal_.empty()) {
        auto* stage = vertical_.empty() ? result_.data() : temporary_.data();
        apply_axis(in, input_, stage, middle_, horizontal_, true, bicubic(horizontal_precision_));
        in = stage;
    }
    if (!vertical_.empty()) {
        apply_axis(in, middle_, result_.data(), output_, vertical_, false,
                   bicubic(vertical_precision_));
        in = result_.data();
    }
    return in;
}
}
}
