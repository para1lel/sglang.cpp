#include "sglang/media_resize.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sglang::media_detail {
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
