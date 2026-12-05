#include "sglang/model_deepseek_v41/detail/vision/encoder.h"

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/detail/vision/kernels.h"
#include "sglang/model_deepseek_v41/device.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

using vision::Bf16;
using vision::Projection;
constexpr int qkv_width = 3 * vision::model_width;
constexpr int gate_up_width = 2 * vision::mlp_width;
constexpr int rotary_pairs = vision::head_width / 2;
constexpr size_t max_output_rows = max_positions;

struct Geometry {
    VisionGrid merged;
    int patches;
    int cells;
    int output_rows;
};

Geometry geometry(VisionGrid grid) {
    if (grid.height <= 0 || grid.width <= 0)
        throw std::invalid_argument("DeepSeek vision grid dimensions must be positive");
    constexpr int edge = vision::merge_edge;
    const int height = ((grid.height - 1) / edge) + 1;
    const int width = ((grid.width - 1) / edge) + 1;
    const auto rows = (static_cast<int64_t>(height) * (width + 1)) + 2;
    if (rows > vision::max_image_rows)
        throw std::invalid_argument("DeepSeek vision grid exceeds the per-image token limit");
    return {{height, width}, grid.height * grid.width, height * width, static_cast<int>(rows)};
}

const Matrix& bf16_weight(const RankWeights& weights, std::string_view name, int rows, int cols) {
    const Matrix& result = weights.at(name);
    if (result.format != WeightFormat::bf16 || result.rows != rows || result.cols != cols)
        throw std::invalid_argument("Invalid DeepSeek vision tensor: " + std::string(name));
    return result;
}

const Bf16* vector(const RankWeights& weights, std::string_view name, int width) {
    return static_cast<const Bf16*>(bf16_weight(weights, name, width, 1).data);
}

Projection projection(const RankWeights& weights, const std::string& name, int in, int out) {
    return {bf16_weight(weights, name + ".weight", out, in)};
}

Projection biased_projection(const RankWeights& weights, const std::string& name, int in, int out) {
    return {bf16_weight(weights, name + ".weight", out, in), vector(weights, name + ".bias", out)};
}

struct Layer {
    const Bf16* norm1 = nullptr;
    const Bf16* norm2 = nullptr;
    Projection qkv;
    Projection attention;
    Projection gate_up;
    Projection down;
};

Layer load_layer(const RankWeights& weights, int layer) {
    const auto name = "vision.blocks." + std::to_string(layer);
    constexpr int width = vision::model_width;
    return {
        vector(weights, name + ".norm1.weight", width),
        vector(weights, name + ".norm2.weight", width),
        biased_projection(weights, name + ".attn.wqkv", width, qkv_width),
        biased_projection(weights, name + ".attn.wo", width, width),
        projection(weights, name + ".mlp.w1", width, gate_up_width),
        projection(weights, name + ".mlp.w2", vision::mlp_width, width),
    };
}

struct Workspace {
    Bf16* residual;
    Bf16* intermediate;
    Bf16* projection;
    float2* rotary;
};

Workspace reserve(DeviceBuffer& storage, int device, Geometry image) {
    const auto patches = static_cast<size_t>(image.patches);
    const auto cells = static_cast<size_t>(image.cells);
    constexpr size_t alignment = 128;
    const size_t residual = patches * vision::model_width;
    const size_t intermediate = std::max(patches * vision::mlp_width, cells * vision::merge_width);
    const size_t projection = std::max(patches * gate_up_width, cells * hidden_width);
    const size_t aligned_intermediate = (intermediate + alignment - 1) & ~(alignment - 1);
    const size_t aligned_projection = (projection + alignment - 1) & ~(alignment - 1);
    const size_t rotary_offset = residual + aligned_intermediate + aligned_projection;
    storage.reserve(device,
                    (rotary_offset * sizeof(Bf16)) + (patches * rotary_pairs * sizeof(float2)));
    auto* base = static_cast<Bf16*>(storage.data());
    return {
        base,
        base + residual,
        base + residual + aligned_intermediate,
        reinterpret_cast<float2*>(base + rotary_offset),
    };
}

void transformer(const Layer& layer, const Workspace& workspace, int rows, cudaStream_t stream) {
    auto* residual = workspace.residual;
    auto* hidden = workspace.intermediate;
    auto* projected = workspace.projection;
    vision::rms(residual, layer.norm1, hidden, rows, stream);
    vision::project(hidden, layer.qkv, projected, rows, stream);
    vision::rotate(projected, workspace.rotary, rows, stream);
    vision::attend(projected, hidden, rows, stream);
    vision::project(hidden, layer.attention, projected, rows, stream);
    vision::add(residual, projected, rows, stream);
    vision::rms(residual, layer.norm2, hidden, rows, stream);
    vision::project(hidden, layer.gate_up, projected, rows, stream);
    vision::gate(projected, hidden, rows, stream);
    vision::project(hidden, layer.down, projected, rows, stream);
    vision::add(residual, projected, rows, stream);
}

}

class VisionEncoder::State {
  public:
    explicit State(const RankWeights& weights);
    void encode_image(std::span<const float> patches, VisionGrid grid, Geometry image, Bf16* out,
                      cudaStream_t stream);

    int device;
    Projection patch;
    std::array<Layer, vision::layers> layers;
    const Bf16* final_norm;
    Projection aligner_in;
    Projection aligner_out;
    vision::Boundaries boundaries;
    DeviceBuffer storage;
};

VisionEncoder::State::State(const RankWeights& weights)
    : device(weights.device()), patch(biased_projection(weights, "vision.patch_embed.proj",
                                                        vision::patch_width, vision::model_width)),
      final_norm(vector(weights, "vision.norm.weight", vision::model_width)),
      aligner_in(biased_projection(weights, "aligner.w1", vision::merge_width, hidden_width)),
      aligner_out(biased_projection(weights, "aligner.w2", hidden_width, hidden_width)),
      boundaries{
          vector(weights, "image_start", hidden_width),
          vector(weights, "image_newline", hidden_width),
          vector(weights, "image_end", hidden_width),
      } {
    for (int layer = 0; layer < vision::layers; ++layer)
        layers[layer] = load_layer(weights, layer);
}

void VisionEncoder::State::encode_image(std::span<const float> patches, VisionGrid grid,
                                        Geometry image, Bf16* out, cudaStream_t stream) {
    const auto workspace = reserve(storage, device, image);
    auto* input = reinterpret_cast<float*>(workspace.projection);
    check_cuda(cudaMemcpyAsync(input, patches.data(), patches.size_bytes(), cudaMemcpyHostToDevice,
                               stream),
               "Upload DeepSeek vision patches");
    vision::convert(input, workspace.intermediate, image.patches, stream);
    vision::project(workspace.intermediate, patch, workspace.residual, image.patches, stream);
    vision::rope_coefficients(workspace.rotary, grid, stream);
    for (const auto& layer : layers)
        transformer(layer, workspace, image.patches, stream);
    vision::rms(workspace.residual, final_norm, workspace.residual, image.patches, stream);
    vision::merge(workspace.residual, workspace.intermediate, grid, image.merged, stream);
    vision::project(workspace.intermediate, aligner_in, workspace.projection, image.cells, stream);
    vision::gelu(workspace.projection, image.cells, stream);
    vision::project(workspace.projection, aligner_out, workspace.intermediate, image.cells, stream);
    vision::pack(workspace.intermediate, boundaries, out, image.merged, stream);
}

size_t vision_output_rows(std::span<const VisionGrid> grids) {
    size_t rows = 0;
    for (const auto grid : grids) {
        rows += geometry(grid).output_rows;
        if (rows > max_output_rows)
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
    constexpr int patches = cells * vision::merge_edge * vision::merge_edge;
    reserve(state_->storage, state_->device, {{}, patches, cells, 0});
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
    try {
        for (const auto grid : grids) {
            const auto image = geometry(grid);
            const size_t elements = static_cast<size_t>(image.patches) * vision::patch_width;
            state_->encode_image(normalized_patches.first(elements), grid, image, output, stream);
            check_cuda(cudaStreamSynchronize(stream), "Encode DeepSeek image");
            normalized_patches = normalized_patches.subspan(elements);
            output += static_cast<size_t>(image.output_rows) * hidden_width;
        }
    } catch (...) {
        static_cast<void>(cudaStreamSynchronize(stream));
        throw;
    }
}

}
