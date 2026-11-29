#include "sglang/qwen_vision_api.h"

#include "sglang/checkpoint.h"
#include "sglang/model_api.h"
#include "sglang/ops/sm100.h"
#include "sglang/ops/sm100_client.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/vision.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string_view>

struct SglangQwenVisionEncoderV1 {
    sglang::VisionEncoder encoder;
};

namespace {

SglangCapabilityV1& execution_slot() noexcept {
    static SglangCapabilityV1 execution{};
    return execution;
}

int status(SglangErrorV1* error, int code, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto size = std::min(message.size(), sizeof(error->message) - 1);
        std::memcpy(error->message, message.data(), size);
        error->message[size] = '\0';
    }
    return code;
}

int current_exception(SglangErrorV1* error) noexcept {
    try {
        throw;
    } catch (const std::length_error& failure) {
        return status(error, SGLANG_MODEL_LENGTH, failure.what());
    } catch (const std::invalid_argument& failure) {
        return status(error, SGLANG_MODEL_INVALID, failure.what());
    } catch (const std::exception& failure) {
        return status(error, SGLANG_MODEL_ERROR, failure.what());
    } catch (...) {
        return status(error, SGLANG_MODEL_ERROR, "Unknown vision encoder error");
    }
}

SglangCapabilityV1 require(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 capability{};
    SglangErrorV1 error{};
    if (host.resolve(host.context, name, &capability, &error) != SGLANG_RESOLVE_FOUND ||
        capability.api == nullptr) {
        throw std::runtime_error(error.message);
    }
    return capability;
}

int start(const SglangHostV1* host, [[maybe_unused]] const SglangPluginArgsV1* args,
          void** instance, SglangErrorV1* error) {
    try {
        const auto provider = require(*host, SGLANG_CUDA_EXECUTION_CAPABILITY);
        static_cast<void>(sglang::decoder::cuda_execution_api(provider));
        if (!sglang::ops_sm100::bind(require(*host, SGLANG_OPS_SM100_CAPABILITY))) {
            throw std::runtime_error("Incompatible SM100 operator provider");
        }
        auto& execution = execution_slot();
        execution = provider;
        *instance = &execution;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

constexpr auto stop = [](void*, SglangErrorV1*) {
    sglang::ops_sm100::unbind();
    execution_slot() = {};
    return SGLANG_MODEL_OK;
};

int create(const void* context, int32_t device, SglangStringV1 checkpoint,
           SglangQwenVisionEncoderV1** encoder, SglangErrorV1* error) {
    try {
        *encoder = nullptr;
        const sglang::decoder::CudaExecutionScope scope(
            *static_cast<const SglangCapabilityV1*>(context));
        const sglang::decoder::DeviceScope selected(device);
        const sglang::Checkpoint source(std::string_view(checkpoint.data, checkpoint.size));
        *encoder = new SglangQwenVisionEncoderV1{sglang::VisionEncoder(source)};
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

constexpr auto destroy = [](const SglangQwenVisionEncoderV1* encoder, SglangErrorV1*) {
    delete encoder;
    return SGLANG_MODEL_OK;
};

int feature_rows(SglangQwenVisionGridV1 grid, size_t* rows, SglangErrorV1* error) {
    try {
        *rows = sglang::vision_feature_rows({grid.temporal_pairs, grid.height, grid.width});
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int encode(const SglangQwenVisionEncoderV1* encoder, SglangQwenVisionGridV1 grid,
           const float* patches, size_t patch_elements, void* features, size_t feature_elements,
           void* stream, SglangErrorV1* error) {
    try {
        encoder->encoder.encode({grid.temporal_pairs, grid.height, grid.width}, patches,
                                patch_elements, static_cast<__nv_bfloat16*>(features),
                                feature_elements, static_cast<cudaStream_t>(stream));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

const SglangQwenVisionV1 api{sizeof(api), create, destroy, feature_rows, encode};

int capability(void* instance, const char* name, SglangCapabilityV1* result, SglangErrorV1* error) {
    if (std::strcmp(name, SGLANG_QWEN_VISION_CAPABILITY) != 0) {
        return status(error, SGLANG_MODEL_INVALID, "Unknown Qwen vision capability");
    }
    *result = {&api, instance};
    return SGLANG_MODEL_OK;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_QWEN_VISION_CAPABILITY, SGLANG_QWEN_VISION_VERSION},
};

constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^1.0.0"},
    {SGLANG_OPS_SM100_CAPABILITY, "^1.0.0"},
};

const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-qwen-vision",
    SGLANG_QWEN_VISION_VERSION,
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    capability,
    nullptr,
    nullptr,
};

}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}
