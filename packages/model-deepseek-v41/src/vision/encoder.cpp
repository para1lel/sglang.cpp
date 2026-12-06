#include "sglang/model_deepseek_v41/runtime.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/qwen_model_handles.h"
#include "sglang/tokenizer/digest.h"
#include <openssl/evp.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using vision::Bf16;
using vision::Projection;
constexpr int qkv_width = 3 * vision::model_width;
constexpr int gate_up_width = 2 * vision::mlp_width;
constexpr int rotary_pairs = vision::head_width / 2;
constexpr int32_t image_temporal_pairs = 1;
struct NativeMedia {
    SglangModelMediaV1 handle{};
    const Runtime* instance = nullptr;
    std::vector<std::shared_ptr<const ImageInput>> images;
};
static_assert(std::is_standard_layout_v<NativeMedia>);
const NativeMedia& native_media(const SglangModelMediaV1* h) {
    return *reinterpret_cast<const NativeMedia*>(h);
}
void release_media(SglangModelMediaV1* h) {
    delete reinterpret_cast<NativeMedia*>(h);
}
const NativeMedia* checked_media(const void* instance, const SglangModelMediaV1* h) {
    if (h == nullptr)
        return nullptr;
    if (h->release != release_media || native_media(h).instance != instance)
        throw std::invalid_argument("DeepSeek image receipt belongs to another model");
    return &native_media(h);
}
std::shared_ptr<const ImageInput> prepare_image(const SglangModelMediaPartV1& part) {
    constexpr int max_extent = image_max_span_tokens * image_downsample_ratio;
    constexpr size_t patch_elems = size_t{3} * image_patch_edge * image_patch_edge;
    if (part.kind != SGLANG_MODEL_IMAGE || part.temporal_pairs != image_temporal_pairs ||
        part.video_timestamp_count != 0 || part.patch_height <= 0 ||
        part.patch_height > max_extent || part.patch_width <= 0 || part.patch_width > max_extent)
        throw std::invalid_argument("Invalid DeepSeek image part geometry");
    const auto rows = image_span_tokens(part.patch_height, part.patch_width);
    const auto elems = static_cast<size_t>(part.patch_height) * part.patch_width * patch_elems;
    if (rows == 0 || rows > image_max_span_tokens || part.patches == nullptr ||
        part.patch_count != elems)
        throw std::invalid_argument("Invalid DeepSeek image span or patch count");
    const std::span patches(part.patches, part.patch_count);
    if (!std::ranges::all_of(patches, [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("DeepSeek normalized image patches must be finite");
    auto img = std::make_shared<ImageInput>();
    img->grid = {part.patch_height, part.patch_width};
    img->rows = static_cast<int32_t>(rows);
    img->patches.assign(patches.begin(), patches.end());
    const std::array dims{img->grid.height, img->grid.width, image_temporal_pairs};
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),
                                                                      &EVP_MD_CTX_free);
    unsigned int len = 0;
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(ctx.get(), dims.data(), sizeof(dims)) != 1 ||
        EVP_DigestUpdate(ctx.get(), img->patches.data(), img->patches.size() * sizeof(float)) !=
            1 ||
        EVP_DigestFinal_ex(ctx.get(), img->digest.data(), &len) != 1 || len != img->digest.size())
        throw std::runtime_error("Cannot compute DeepSeek image digest");
    img->digest_text =
        tokenizer::format_sha256(std::bit_cast<tokenizer::Sha256Digest>(img->digest));
    img->info = {
        SGLANG_MODEL_IMAGE,
        image_temporal_pairs,
        part.patch_height,
        part.patch_width,
        nullptr,
        0,
        bytes(img->digest_text),
    };
    return img;
}
template <typename Visit>
int visit_images(const NativeMedia& media, std::span<const int32_t> tokens, Visit visit) {
    if (tokens.size() > max_positions)
        throw std::invalid_argument("DeepSeek image prompt exceeds the model context");
    auto cur = tokens.begin();
    for (const auto& img : media.images) {
        cur = std::find(cur, tokens.end(), image_token_id);
        if (tokens.end() - cur < img->rows ||
            !std::all_of(cur, cur + img->rows, [](int32_t t) { return t == image_token_id; }))
            throw std::invalid_argument("DeepSeek image receipt does not match expanded prompt");
        if (const int r = visit(img, static_cast<int32_t>(cur - tokens.begin()));
            r != SGLANG_MODEL_OK)
            return r;
        cur += img->rows;
    }
    if (std::find(cur, tokens.end(), image_token_id) != tokens.end())
        throw std::invalid_argument("DeepSeek expanded prompt contains an unbound image span");
    return SGLANG_MODEL_OK;
}
struct Geometry {
    VisionGrid merged;
    int patches, cells, output_rows;
};
Geometry geometry(VisionGrid grid) {
    if (grid.height <= 0 || grid.width <= 0)
        throw std::invalid_argument("DeepSeek vision grid dimensions must be positive");
    const int h = ((grid.height - 1) / vision::merge_edge) + 1;
    const int w = ((grid.width - 1) / vision::merge_edge) + 1;
    const auto rows = (static_cast<int64_t>(h) * (w + 1)) + 2;
    if (rows > vision::max_image_rows)
        throw std::invalid_argument("DeepSeek vision grid exceeds the per-image token limit");
    return {{h, w}, grid.height * grid.width, h * w, static_cast<int>(rows)};
}
const Matrix& bf16_weight(const RankWeights& w, std::string_view name, int rows, int cols) {
    const Matrix& m = w.at(name);
    if (m.format != WeightFormat::bf16 || m.rows != rows || m.cols != cols)
        throw std::invalid_argument("Invalid DeepSeek vision tensor: " + std::string(name));
    return m;
}
const Bf16* vector(const RankWeights& w, std::string_view name, int width) {
    return static_cast<const Bf16*>(bf16_weight(w, name, width, 1).data);
}
Projection proj(const RankWeights& w, const std::string& name, int in, int out, bool bias = false) {
    return {
        bf16_weight(w, name + ".weight", out, in),
        bias ? vector(w, name + ".bias", out) : nullptr,
    };
}
struct Layer {
    const Bf16 *norm1 = nullptr, *norm2 = nullptr;
    Projection qkv, attention, gate_up, down;
};
struct Workspace {
    Bf16 *residual, *intermediate, *projection;
    float2* rotary;
};
Workspace reserve(DeviceBuffer& storage, int device, Geometry img) {
    const auto p = static_cast<size_t>(img.patches);
    const auto c = static_cast<size_t>(img.cells);
    const size_t res = p * vision::model_width;
    const size_t mid =
        (std::max(p * vision::mlp_width, c * vision::merge_width) + 127U) & ~size_t{127};
    const size_t prj = (std::max(p * gate_up_width, c * hidden_width) + 127U) & ~size_t{127};
    const size_t rot = res + mid + prj;
    storage.reserve(device, (rot * sizeof(Bf16)) + (p * rotary_pairs * sizeof(float2)));
    auto* base = static_cast<Bf16*>(storage.data());
    return {base, base + res, base + res + mid, reinterpret_cast<float2*>(base + rot)};
}
}
int encode_media(void* instance, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancel)(void*), void* ctx, SglangModelMediaV1** out, SglangErrorV1* err) {
    if (out == nullptr)
        return set_model_error(err, SGLANG_MODEL_INVALID, "Missing DeepSeek image receipt output");
    *out = nullptr;
    if (count == 0)
        return SGLANG_MODEL_OK;
    if (instance == nullptr || parts == nullptr || count > max_positions / 4)
        return set_model_error(err, SGLANG_MODEL_INVALID, "Invalid DeepSeek image parts");
    try {
        auto media = std::make_unique<NativeMedia>();
        media->handle = {
            [](const SglangModelMediaV1* h) { return native_media(h).images.size(); },
            [](const SglangModelMediaV1* h, size_t i) -> const SglangModelMediaInfoV1* {
                const auto& imgs = native_media(h).images;
                return i < imgs.size() ? &imgs[i]->info : nullptr;
            },
            release_media,
        };
        media->instance = static_cast<Runtime*>(instance);
        media->images.reserve(count);
        size_t rows = 0;
        for (const auto& part : std::span(parts, count)) {
            if (cancel != nullptr && cancel(ctx) != 0)
                return set_model_error(err, SGLANG_MODEL_CANCELLED,
                                       "DeepSeek image input cancelled");
            auto img = prepare_image(part);
            rows += img->rows;
            if (rows > max_positions)
                throw std::invalid_argument("DeepSeek images exceed the model context");
            media->images.push_back(std::move(img));
        }
        if (cancel != nullptr && cancel(ctx) != 0)
            return set_model_error(err, SGLANG_MODEL_CANCELLED, "DeepSeek image input cancelled");
        *out = &media.release()->handle;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(err);
    }
}
int media_spans(void* instance, const SglangModelMediaV1* h, SglangModelTokensV1 tokens,
                SglangModelDepMediaSpanSinkV1 sink, void* ctx, SglangErrorV1* err) {
    try {
        const auto* media = checked_media(static_cast<Runtime*>(instance), h);
        if (media == nullptr)
            return SGLANG_MODEL_OK;
        if (sink == nullptr || tokens.data == nullptr || tokens.size == 0)
            throw std::invalid_argument("Missing DeepSeek expanded image prompt or span sink");
        return visit_images(*media, {tokens.data, tokens.size}, [&](const auto& img, int32_t off) {
            SglangModelDepMediaSpanV1 span{.offset = off, .length = img->rows, .digest = {}};
            std::ranges::copy(img->digest, span.digest);
            return sink(ctx, &span);
        });
    } catch (...) {
        return exception_status(err);
    }
}
std::vector<RequestImage> request_images(const void* instance, const SglangModelMediaV1* h,
                                         std::span<const int32_t> tokens) {
    std::vector<RequestImage> images;
    if (const auto* media = checked_media(instance, h); media != nullptr) {
        images.reserve(media->images.size());
        visit_images(*media, tokens, [&](const auto& img, int32_t off) {
            images.push_back({img, off, {}});
            return SGLANG_MODEL_OK;
        });
    }
    return images;
}
class VisionEncoder::State {
  public:
    explicit State(const RankWeights& w)
        : device(w.device()),
          patch(proj(w, "vision.patch_embed.proj", vision::patch_width, vision::model_width, true)),
          aligner_in(proj(w, "aligner.w1", vision::merge_width, hidden_width, true)),
          aligner_out(proj(w, "aligner.w2", hidden_width, hidden_width, true)),
          final_norm(vector(w, "vision.norm.weight", vision::model_width)),
          boundaries{
              vector(w, "image_start", hidden_width),
              vector(w, "image_newline", hidden_width),
              vector(w, "image_end", hidden_width),
          } {
        constexpr int width = vision::model_width;
        for (int i = 0; i < vision::layers; ++i) {
            const auto name = "vision.blocks." + std::to_string(i);
            layers[i] = {
                vector(w, name + ".norm1.weight", width),
                vector(w, name + ".norm2.weight", width),
                proj(w, name + ".attn.wqkv", width, qkv_width, true),
                proj(w, name + ".attn.wo", width, width, true),
                proj(w, name + ".mlp.w1", width, gate_up_width),
                proj(w, name + ".mlp.w2", vision::mlp_width, width),
            };
        }
    }
    int device;
    Projection patch, aligner_in, aligner_out;
    std::array<Layer, vision::layers> layers;
    const Bf16* final_norm;
    vision::Boundaries boundaries;
    DeviceBuffer storage;
};
size_t vision_output_rows(std::span<const VisionGrid> grids) {
    size_t rows = 0;
    for (const auto grid : grids) {
        rows += geometry(grid).output_rows;
        if (rows > max_positions)
            throw std::invalid_argument("DeepSeek vision spans exceed the context limit");
    }
    return rows;
}
VisionEncoder::VisionEncoder(const RankWeights& weights)
    : state_(std::make_unique<State>(weights)) {
}
VisionEncoder::~VisionEncoder() = default;
void VisionEncoder::reserve_workspace() {
    constexpr int cells = vision::max_image_rows - 2;
    reserve(state_->storage, state_->device,
            {{}, cells * vision::merge_edge * vision::merge_edge, cells, 0});
}
size_t VisionEncoder::device_bytes() const noexcept {
    return state_->storage.size();
}
void VisionEncoder::encode(std::span<const float> normalized_patches,
                           std::span<const VisionGrid> grids, void* device_output,
                           cudaStream_t stream) {
    const size_t output_rows = vision_output_rows(grids);
    size_t input_elements = 0;
    for (const auto grid : grids)
        input_elements += static_cast<size_t>(geometry(grid).patches) * vision::patch_width;
    if (normalized_patches.size() != input_elements ||
        (output_rows != 0 && device_output == nullptr))
        throw std::invalid_argument("Invalid DeepSeek vision encoder buffers");
    if (output_rows == 0)
        return;
    const DeviceGuard guard(state_->device);
    auto* output = static_cast<Bf16*>(device_output);
    auto& st = *state_;
    try {
        for (const auto grid : grids) {
            const auto img = geometry(grid);
            const size_t elems = static_cast<size_t>(img.patches) * vision::patch_width;
            const auto ws = reserve(st.storage, st.device, img);
            auto* input = reinterpret_cast<float*>(ws.projection);
            copy_h2d(input, elems * sizeof(float), normalized_patches.data(), stream);
            vision::convert(input, ws.intermediate, img.patches, stream);
            vision::project(ws.intermediate, st.patch, ws.residual, img.patches, stream);
            vision::rope_coefficients(ws.rotary, grid, stream);
            for (const auto& l : st.layers) {
                vision::rms(ws.residual, l.norm1, ws.intermediate, img.patches, stream);
                vision::project(ws.intermediate, l.qkv, ws.projection, img.patches, stream);
                vision::rotate(ws.projection, ws.rotary, img.patches, stream);
                vision::attend(ws.projection, ws.intermediate, img.patches, stream);
                vision::project(ws.intermediate, l.attention, ws.projection, img.patches, stream);
                vision::add(ws.residual, ws.projection, img.patches, stream);
                vision::rms(ws.residual, l.norm2, ws.intermediate, img.patches, stream);
                vision::project(ws.intermediate, l.gate_up, ws.projection, img.patches, stream);
                vision::gate(ws.projection, ws.intermediate, img.patches, stream);
                vision::project(ws.intermediate, l.down, ws.projection, img.patches, stream);
                vision::add(ws.residual, ws.projection, img.patches, stream);
            }
            vision::rms(ws.residual, st.final_norm, ws.residual, img.patches, stream);
            vision::merge(ws.residual, ws.intermediate, grid, img.merged, stream);
            vision::project(ws.intermediate, st.aligner_in, ws.projection, img.cells, stream);
            vision::gelu(ws.projection, img.cells, stream);
            vision::project(ws.projection, st.aligner_out, ws.intermediate, img.cells, stream);
            vision::pack(ws.intermediate, st.boundaries, output, img.merged, stream);
            check_cuda(cudaStreamSynchronize(stream));
            normalized_patches = normalized_patches.subspan(elems);
            output += static_cast<size_t>(img.output_rows) * hidden_width;
        }
    } catch (...) {
        static_cast<void>(cudaStreamSynchronize(stream));
        throw;
    }
}
}
