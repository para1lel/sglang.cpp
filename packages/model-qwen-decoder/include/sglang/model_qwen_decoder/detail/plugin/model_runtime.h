#pragma once

#include "sglang/decoder.h"
#include "sglang/decoder_media.h"
#include "sglang/model_batch_api.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/qwen_model_handles.h"
#include "sglang/vision.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>

namespace sglang::decoder {
class Allocations;
}

namespace sglang::model_qwen {

struct DecoderRuntimeSettings {
    std::filesystem::path checkpoint;
    const void* model_identity;
    int device;
    int ranks;
    int mtp_steps;
    bool help;
    double utilization;
};

struct Providers {
    SglangCapabilityV1 execution;
    SglangCapabilityV1 parallel;
    SglangCapabilityV1 cache;
};

struct DecodedMedia {
    DecodedMedia();
    SglangModelMediaV1 handle;
    std::vector<DecoderMedia> items;
    std::vector<std::vector<SglangModelTokensV1>> timestamps;
    std::vector<SglangModelMediaInfoV1> metadata;
};

static_assert(std::is_standard_layout_v<DecodedMedia>);

DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part);

class VisionRuntime {
  public:
    VisionRuntime();
    ~VisionRuntime();
    VisionRuntime(const VisionRuntime&) = delete;
    VisionRuntime& operator=(const VisionRuntime&) = delete;
    VisionRuntime(VisionRuntime&&) = delete;
    VisionRuntime& operator=(VisionRuntime&&) = delete;

    SglangModelMediaV1* encode(const std::filesystem::path& checkpoint, int device,
                               const SglangModelMediaPartV1* parts, size_t count,
                               int (*cancelled)(void*), void* cancellation);
    void close() noexcept;

  private:
    std::once_flag loaded_;
    std::unique_ptr<VisionEncoder> encoder_;
};

struct Runtime {
    Runtime(DecoderRuntimeSettings settings, Providers bindings, uint64_t startup_ns);
    void load();
    const std::string& cache_identity();

    DecoderRuntimeSettings config;
    Providers providers;
    uint64_t startup_monotonic_ns;
    std::string_view operator_identity;
    std::unique_ptr<Decoder> decoder;
    VisionRuntime vision;
    std::once_flag cache_identified;
    std::string checkpoint_identity;
};

const SglangModelBatchV1& batch_api() noexcept;
int runtime_exception(SglangErrorV1* error) noexcept;
int create_decoder_runtime(DecoderRuntimeSettings settings, Providers providers,
                           uint64_t startup_ns, SglangCapabilityV1* batch,
                           SglangStringV1* accelerator, SglangErrorV1* error);
int destroy_decoder_runtime(void* context, SglangErrorV1* error);
int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error);
}
