#include "sglang/checkpoint.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/vision.h"
#include "sglang/vision/device.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sglang {
namespace {

using namespace vision_detail;

constexpr int feedforward = 4304;
constexpr int merge_width = 4 * hidden;
constexpr int depth = 27;
constexpr std::size_t weight_bytes = 921460192;

void check(cudaError_t status, std::string_view op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

bool cleanup(cudaError_t status, const char* op) noexcept {
    if (status == cudaSuccess)
        return true;
    static_cast<void>(std::fputs(op, stderr));
    static_cast<void>(std::fputs(": ", stderr));
    static_cast<void>(std::fputs(cudaGetErrorString(status), stderr));
    static_cast<void>(std::fputs("\n", stderr));
    return false;
}

struct Block {
    Affine norm1, qkv, attention, norm2, fc1, fc2;
};

struct Weights {
    Affine patch;
    const Bf16* position;
    std::array<Block, depth> blocks;
    Affine merge_norm, merge_fc1, merge_fc2;
};

struct DeviceMemory {
    DeviceMemory(const std::shared_ptr<decoder::DeviceArena>& arena, std::size_t bytes)
        : arena_(arena), data_(arena_->allocate(bytes)) {
    }
    ~DeviceMemory() {
        if (!quarantined_)
            arena_->release(data_);
    }
    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;
    DeviceMemory(DeviceMemory&&) = delete;
    DeviceMemory& operator=(DeviceMemory&&) = delete;
    void quarantine() noexcept {
        arena_->quarantine();
        quarantined_ = true;
    }
    template <typename T> T* as(std::size_t byte_offset = 0) const {
        return reinterpret_cast<T*>(static_cast<std::byte*>(data_) + byte_offset);
    }

  private:
    std::shared_ptr<decoder::DeviceArena> arena_;
    void* data_ = nullptr;
    std::atomic<bool> quarantined_{false};
};

Weights load_weights(const Checkpoint& checkpoint, Bf16* destination) {
    std::vector<std::pair<const HostTensorView*, Bf16*>> copies;
    copies.reserve(333);
    std::size_t used = 0;
    auto tensor = [&](const std::string& name, std::initializer_list<std::uint64_t> shape) {
        const auto& view = checkpoint.tensor("model.visual." + name, TensorDtype::BF16, shape);
        if (view.size_bytes > weight_bytes - used)
            throw std::runtime_error("Vision weight payload exceeds capacity");
        auto* dst = destination + (used / sizeof(Bf16));
        copies.emplace_back(&view, dst);
        used += view.size_bytes;
        return dst;
    };
    const auto affine = [&](const std::string& name, std::initializer_list<std::uint64_t> shape,
                            std::uint64_t ch) -> Affine {
        return {tensor(name + ".weight", shape), tensor(name + ".bias", {ch})};
    };
    Weights w{};
    w.patch = affine("patch_embed.proj", {hidden, 3, 2, 16, 16}, hidden);
    w.position = tensor("pos_embed.weight", {std::uint64_t{table_side} * table_side, hidden});
    for (int i = 0; i < depth; ++i) {
        const auto p = "blocks." + std::to_string(i) + ".";
        w.blocks[i] = {
            affine(p + "norm1", {hidden}, hidden),
            affine(p + "attn.qkv", {3ULL * hidden, hidden}, 3ULL * hidden),
            affine(p + "attn.proj", {hidden, hidden}, hidden),
            affine(p + "norm2", {hidden}, hidden),
            affine(p + "mlp.linear_fc1", {feedforward, hidden}, feedforward),
            affine(p + "mlp.linear_fc2", {hidden, feedforward}, hidden),
        };
    }
    w.merge_norm = affine("merger.norm", {hidden}, hidden);
    w.merge_fc1 = affine("merger.linear_fc1", {merge_width, merge_width}, merge_width);
    w.merge_fc2 =
        affine("merger.linear_fc2", {vision_feature_width, merge_width}, vision_feature_width);
    if (copies.size() != 333 || used != weight_bytes)
        throw std::runtime_error("Incomplete vision weight payload");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Create vision upload stream");
    try {
        for (const auto& [src, dst] : copies) {
            check(cudaMemcpyAsync(dst, src->data, src->size_bytes, cudaMemcpyHostToDevice, stream),
                  "Upload vision weights");
        }
        check(cudaStreamSynchronize(stream), "Complete vision weight upload");
    } catch (...) {
        cleanup(cudaStreamSynchronize(stream), "Drain vision upload stream after failure");
        cleanup(cudaStreamDestroy(stream), "Destroy vision upload stream");
        throw;
    }
    cleanup(cudaStreamDestroy(stream), "Destroy vision upload stream");
    return w;
}

Grid checked_grid(VisionGrid grid) {
    const auto [t, h, w] = grid;
    if (t < 1 || t > vision_max_patches || h < 2 || w < 2 || h > vision_max_frame_patches ||
        w > vision_max_frame_patches || h % 2 != 0 || w % 2 != 0 ||
        h * w > vision_max_frame_patches || t * h * w > vision_max_patches) {
        throw std::invalid_argument("Unsupported preprocessed vision grid");
    }
    return {
        static_cast<int>(t * h * w),
        static_cast<int>(h),
        static_cast<int>(w),
        static_cast<int>(h * w),
    };
}

template <typename T> void validate_span(const T* ptr, bool length_ok, int device) {
    if (ptr == nullptr || !length_ok || reinterpret_cast<std::uintptr_t>(ptr) % alignof(T) != 0) {
        throw std::invalid_argument("Invalid vision device span");
    }
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr, ptr), "Inspect vision device span");
    if (attr.type != cudaMemoryTypeDevice || attr.device != device)
        throw std::invalid_argument("Vision device span belongs to another memory space");
}

void validate_io(int device, cudaStream_t stream, const float* patches, std::size_t patch_elems,
                 const Bf16* features, std::size_t feature_elems, Grid grid) {
    int current = 0;
    int stream_dev = 0;
    cudaStreamCaptureStatus capture{};
    check(cudaGetDevice(&current), "Get current vision device");
    if (current != device)
        throw std::invalid_argument("Current device differs from the vision encoder device");
    check(cudaStreamGetDevice(stream, &stream_dev), "Get vision stream device");
    if (stream_dev != device)
        throw std::invalid_argument("Vision stream belongs to another device");
    check(cudaStreamIsCapturing(stream, &capture), "Check vision stream capture status");
    if (capture != cudaStreamCaptureStatusNone)
        throw std::invalid_argument("Vision encoding requires a stream outside graph capture");
    validate_span(patches, patch_elems == static_cast<std::size_t>(grid.rows) * vision_patch_width,
                  device);
    validate_span(features,
                  feature_elems == static_cast<std::size_t>(grid.rows / 4) * vision_feature_width,
                  device);
    const auto in = reinterpret_cast<std::uintptr_t>(patches);
    const auto out = reinterpret_cast<std::uintptr_t>(features);
    if (in <= out ? out - in < patch_elems * sizeof(float)
                  : in - out < feature_elems * sizeof(Bf16)) {
        throw std::invalid_argument("Vision device spans overlap");
    }
}

struct Workspace {
    static std::size_t align256(std::size_t bytes) {
        return (bytes + 255) & ~std::size_t{255};
    }
    static std::size_t total_bytes(Grid g) {
        const auto r = static_cast<std::size_t>(g.rows);
        return align256(r * vision_patch_width * sizeof(Bf16)) +
               (5 * align256(r * hidden * sizeof(Bf16))) + align256(r * 3 * hidden * sizeof(Bf16)) +
               align256(r * 2 * hidden * sizeof(Bf16)) + align256(r * feedforward * sizeof(Bf16)) +
               align256(static_cast<std::size_t>(g.frame) * (head_width / 2) * sizeof(float2));
    }

    Workspace(Grid g, const std::shared_ptr<decoder::DeviceArena>& arena)
        : storage(arena, total_bytes(g)) {
        const auto r = static_cast<std::size_t>(g.rows);
        std::size_t off = 0;
        const auto take = [&](std::size_t bytes) {
            const auto cur = off;
            off += align256(bytes);
            return cur;
        };
        patches = storage.as<Bf16>(take(r * vision_patch_width * sizeof(Bf16)));
        residual = storage.as<Bf16>(take(r * hidden * sizeof(Bf16)));
        norm = storage.as<Bf16>(take(r * hidden * sizeof(Bf16)));
        qkv = storage.as<Bf16>(take(r * 3 * hidden * sizeof(Bf16)));
        qk = storage.as<Bf16>(take(r * 2 * hidden * sizeof(Bf16)));
        context = storage.as<Bf16>(take(r * hidden * sizeof(Bf16)));
        projected = storage.as<Bf16>(take(r * hidden * sizeof(Bf16)));
        intermediate = storage.as<Bf16>(take(r * feedforward * sizeof(Bf16)));
        rotary = storage.as<float2>(
            take(static_cast<std::size_t>(g.frame) * (head_width / 2) * sizeof(float2)));
    }

    DeviceMemory storage;
    Bf16 *patches, *residual, *norm, *qkv, *qk, *context, *projected, *intermediate;
    float2* rotary;
};

void forward(const Weights& w, const Workspace& work, Grid g, const float* input, Bf16* output,
             cudaStream_t stream) {
    const int rows = g.rows;
    check(cast_patches(input, work.patches, rows * vision_patch_width, stream),
          "vision cast_patches");
    check(linear(work.patches, w.patch, work.residual, rows, {vision_patch_width, hidden}, stream),
          "vision linear");
    check(positions(w.position, work.projected, g, stream), "vision positions");
    check(add(work.residual, work.projected, rows * hidden, stream), "vision add");
    check(make_rotary(work.rotary, g, stream), "vision make_rotary");
    for (const auto& b : w.blocks) {
        check(normalize(work.residual, b.norm1, work.norm, rows, stream), "vision normalize");
        check(linear(work.norm, b.qkv, work.qkv, rows, {hidden, 3 * hidden}, stream),
              "vision linear");
        check(rotate(work.qkv, work.rotary, work.qk, g, stream), "vision rotate");
        check(attend(work.qk, work.qkv, work.context, g, stream), "vision attend");
        check(linear(work.context, b.attention, work.projected, rows, {hidden, hidden}, stream),
              "vision linear");
        check(add(work.residual, work.projected, rows * hidden, stream), "vision add");
        check(normalize(work.residual, b.norm2, work.norm, rows, stream), "vision normalize");
        check(linear(work.norm, b.fc1, work.intermediate, rows, {hidden, feedforward}, stream),
              "vision linear");
        check(gelu(work.intermediate, rows * feedforward, true, stream), "vision gelu");
        check(linear(work.intermediate, b.fc2, work.projected, rows, {feedforward, hidden}, stream),
              "vision linear");
        check(add(work.residual, work.projected, rows * hidden, stream), "vision add");
    }
    const int merged = rows / 4;
    check(normalize(work.residual, w.merge_norm, work.norm, rows, stream), "vision normalize");
    check(
        linear(work.norm, w.merge_fc1, work.projected, merged, {merge_width, merge_width}, stream),
        "vision linear");
    check(gelu(work.projected, merged * merge_width, false, stream), "vision gelu");
    check(linear(work.projected, w.merge_fc2, output, merged, {merge_width, vision_feature_width},
                 stream),
          "vision linear");
}

int validated_device(const Checkpoint& checkpoint) {
    checkpoint.validate_vision();
    int device = 0;
    check(cudaGetDevice(&device), "Get vision encoder device");
    return device;
}

std::shared_ptr<decoder::DeviceArena> vision_arena(int device, const SglangCapabilityV1& gpu) {
    if (decoder::DeviceArena::active(device))
        return decoder::DeviceArena::current(device);
    auto arena = decoder::DeviceArena::start(gpu, device, decoder::default_gpu_memory_utilization);
    arena->commit();
    return arena;
}
}

std::size_t vision_feature_rows(VisionGrid grid) {
    return checked_grid(grid).rows / 4;
}

struct VisionEncoder::Impl {
    Impl(const Checkpoint& checkpoint, const SglangCapabilityV1& gpu)
        : device(validated_device(checkpoint)), arena(vision_arena(device, gpu)),
          memory(arena, weight_bytes), weights(upload(checkpoint)) {
    }
    Weights upload(const Checkpoint& checkpoint) {
        try {
            return load_weights(checkpoint, memory.as<Bf16>());
        } catch (...) {
            if (cudaDeviceSynchronize() != cudaSuccess)
                memory.quarantine();
            throw;
        }
    }
    const int device;
    const std::shared_ptr<decoder::DeviceArena> arena;
    DeviceMemory memory;
    const Weights weights;
};

VisionEncoder::VisionEncoder(const Checkpoint& checkpoint, SglangCapabilityV1 gpu_runtime)
    : impl_(std::make_unique<Impl>(checkpoint, gpu_runtime)) {
}

VisionEncoder::~VisionEncoder() = default;

void VisionEncoder::encode(VisionGrid shape, const float* patches, std::size_t patch_elements,
                           Bf16* features, std::size_t feature_elements,
                           cudaStream_t stream) const {
    const Grid grid = checked_grid(shape);
    validate_io(impl_->device, stream, patches, patch_elements, features, feature_elements, grid);
    Workspace work(grid, impl_->arena);
    try {
        forward(impl_->weights, work, grid, patches, features, stream);
    } catch (...) {
        if (!cleanup(cudaStreamSynchronize(stream), "Drain vision stream after launch failure")) {
            work.storage.quarantine();
            impl_->memory.quarantine();
        }
        throw;
    }
    const auto status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) {
        work.storage.quarantine();
        impl_->memory.quarantine();
    }
    check(status, "Complete vision encoding");
}
}
