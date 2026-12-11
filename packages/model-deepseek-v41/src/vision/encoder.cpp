#include "sglang/model_deepseek_v41/core.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
namespace sglang::deepseek_v41 {
namespace {
using Bf16 = __nv_bfloat16;
constexpr int pw = 3 * vision::patch_edge * vision::patch_edge, mw = vision::model_width, hw = 64,
              nheads = vision::heads, mlpw = vision::mlp_width, me = vision::merge_edge,
              ma = me * me, mgw = mw * ma, qkvw = 3 * mw, guw = 2 * mlpw, rp = hw / 2;
struct Proj {
    Matrix w{};
    const Bf16* b = nullptr;
};
struct Bounds {
    const Bf16 *s, *nl, *e;
};
struct Geom {
    VisionGrid mg;
    int p, c, out;
};
struct Layer {
    const Bf16 *n1 = nullptr, *n2 = nullptr;
    Proj qkv, attn, gu, dn;
};
struct Ws {
    Bf16 *res, *mid, *prj;
    float2* rot;
};
struct Dim2 {
    int x, y;
};
SglangOpsDeepSeekMatrixV1 to_abi(Matrix m) noexcept {
    return {m.data, m.scales, m.rows, m.cols, static_cast<uint8_t>(m.format)};
}
void project(const Bf16* in, const Proj& p, Bf16* out, int rows, cudaStream_t s) {
    SglangErrorV1 err{};
    if (ops_deepseek_v41().vision.project(in, to_abi(p.w), p.b, out, rows, s, &err) != 0)
        throw std::runtime_error(std::string("Project vision rows: ") +
                                 (err.message[0] != '\0' ? err.message : "unknown"));
}
Geom geometry(VisionGrid g) {
    if (g.height <= 0 || g.width <= 0)
        throw std::invalid_argument("DeepSeek vision grid dimensions must be positive");
    const int h = ((g.height - 1) / me) + 1;
    const int w = ((g.width - 1) / me) + 1;
    const auto out = (static_cast<int64_t>(h) * (w + 1)) + 2;
    if (out > vision::max_image_rows)
        throw std::invalid_argument("DeepSeek vision grid exceeds the per-image token limit");
    return {{h, w}, g.height * g.width, h * w, static_cast<int>(out)};
}
const Matrix& bw(const RankWeights& w, std::string_view n, Dim2 d) {
    const Matrix& m = w.at(n);
    if (m.format != WeightFormat::bf16 || m.rows != d.x || m.cols != d.y)
        throw std::invalid_argument("Invalid DeepSeek vision tensor: " + std::string(n));
    return m;
}
const Bf16* vec(const RankWeights& w, std::string_view n, int d) {
    return static_cast<const Bf16*>(bw(w, n, {d, 1}).data);
}
Proj proj(const RankWeights& w, const std::string& n, Dim2 io, bool b = false) {
    return {bw(w, n + ".weight", {io.y, io.x}), b ? vec(w, n + ".bias", io.y) : nullptr};
}
Ws reserve(DeviceBuffer& s, int dev, Geom g) {
    const auto p = static_cast<size_t>(g.p);
    const auto c = static_cast<size_t>(g.c);
    const size_t r = p * mw;
    const size_t m = (std::max(p * mlpw, c * mgw) + 127U) & ~size_t{127};
    const size_t j = (std::max(p * guw, c * hidden_width) + 127U) & ~size_t{127};
    const size_t o = r + m + j;
    s.reserve(dev, (o * sizeof(Bf16)) + (p * rp * sizeof(float2)));
    auto* b = static_cast<Bf16*>(s.data());
    return {b, b + r, b + r + m, reinterpret_cast<float2*>(b + o)};
}
}
class VisionEncoder::State {
  public:
    explicit State(const RankWeights& w)
        : dev(w.device()), patch(proj(w, "vision.patch_embed.proj", {pw, mw}, true)),
          a1(proj(w, "aligner.w1", {mgw, hidden_width}, true)),
          a2(proj(w, "aligner.w2", {hidden_width, hidden_width}, true)),
          fnorm(vec(w, "vision.norm.weight", mw)), b{
                                                       vec(w, "image_start", hidden_width),
                                                       vec(w, "image_newline", hidden_width),
                                                       vec(w, "image_end", hidden_width),
                                                   } {
        for (int i = 0; i < vision::layers; ++i) {
            const auto n = "vision.blocks." + std::to_string(i);
            layers[i] = {
                vec(w, n + ".norm1.weight", mw),
                vec(w, n + ".norm2.weight", mw),
                proj(w, n + ".attn.wqkv", {mw, qkvw}, true),
                proj(w, n + ".attn.wo", {mw, mw}, true),
                proj(w, n + ".mlp.w1", {mw, guw}),
                proj(w, n + ".mlp.w2", {mlpw, mw}),
            };
        }
    }
    int dev;
    Proj patch, a1, a2;
    std::array<Layer, vision::layers> layers;
    const Bf16* fnorm;
    Bounds b;
    DeviceBuffer storage;
};
VisionEncoder::VisionEncoder(const RankWeights& w) : state_(std::make_shared<State>(w)) {
}
void VisionEncoder::reserve_workspace() {
    constexpr int c = vision::max_image_rows - 2;
    reserve(state_->storage, state_->dev, {{}, c * ma, c, 0});
}
size_t VisionEncoder::device_bytes() const noexcept {
    return state_->storage.size();
}
void VisionEncoder::encode(std::span<const float> patches, std::span<const VisionGrid> grids,
                           void* out_ptr, cudaStream_t s) {
    size_t rows = 0;
    size_t elems = 0;
    for (const auto g : grids) {
        const auto img = geometry(g);
        rows += img.out;
        if (rows > max_positions)
            throw std::invalid_argument("DeepSeek vision spans exceed the context limit");
        elems += static_cast<size_t>(img.p) * pw;
    }
    if (patches.size() != elems || (rows != 0 && out_ptr == nullptr))
        throw std::invalid_argument("Invalid DeepSeek vision encoder buffers");
    if (rows == 0)
        return;
    const DeviceGuard guard(state_->dev);
    auto* out = static_cast<Bf16*>(out_ptr);
    auto& st = *state_;
    const auto& vis = ops_deepseek_v41().vision;
    try {
        for (const auto g : grids) {
            const auto img = geometry(g);
            const size_t el = static_cast<size_t>(img.p) * pw;
            const auto ws = reserve(st.storage, st.dev, img);
            auto* in = reinterpret_cast<float*>(ws.prj);
            copy_h2d(in, el * sizeof(float), patches.data(), s);
            check_cuda(vis.cast_patches(in, ws.mid, img.p * pw, s));
            project(ws.mid, st.patch, ws.res, img.p, s);
            check_cuda(vis.make_rotary(ws.rot, g.height, g.width, img.p * rp, s));
            for (const auto& l : st.layers) {
                check_cuda(vis.rms_norm(ws.res, l.n1, ws.mid, img.p, s));
                project(ws.mid, l.qkv, ws.prj, img.p, s);
                check_cuda(vis.rotate(ws.prj, ws.rot, img.p * nheads * rp, s));
                check_cuda(vis.attend(ws.prj, ws.mid, img.p, s));
                project(ws.mid, l.attn, ws.prj, img.p, s);
                check_cuda(vis.add(ws.res, ws.prj, img.p * mw, s));
                check_cuda(vis.rms_norm(ws.res, l.n2, ws.mid, img.p, s));
                project(ws.mid, l.gu, ws.prj, img.p, s);
                check_cuda(vis.gate(ws.prj, ws.mid, img.p * mlpw, s));
                project(ws.mid, l.dn, ws.prj, img.p, s);
                check_cuda(vis.add(ws.res, ws.prj, img.p * mw, s));
            }
            check_cuda(vis.rms_norm(ws.res, st.fnorm, ws.res, img.p, s));
            check_cuda(vis.merge(ws.res, ws.mid, g.height, g.width, img.mg.height, img.mg.width,
                                 img.c * mgw, s));
            project(ws.mid, st.a1, ws.prj, img.c, s);
            check_cuda(vis.gelu(ws.prj, img.c * hidden_width, s));
            project(ws.prj, st.a2, ws.mid, img.c, s);
            const SglangOpsDeepSeekVisionBoundsV1 vb{st.b.s, st.b.nl, st.b.e};
            check_cuda(vis.pack(ws.mid, vb, img.mg.width, out, img.out * hidden_width, s));
            check_cuda(cudaStreamSynchronize(s));
            patches = patches.subspan(el);
            out += static_cast<size_t>(img.out) * hidden_width;
        }
    } catch (...) {
        static_cast<void>(cudaStreamSynchronize(s));
        throw;
    }
}
}
