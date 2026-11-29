#pragma once

#include "sglang/decoder.h"
#include "sglang/qwen_decoder_api.h"
#include "sglang/qwen_vision_api.h"

#include <mutex>

namespace sglang::decoder {
class Allocations;
}

namespace sglang::model_qwen {

struct RuntimeSettings {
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
    SglangCapabilityV1 operators;
    SglangCapabilityV1 vision;
};

class VisionRuntime {
  public:
    explicit VisionRuntime(const SglangCapabilityV1& capability);
    SglangModelMediaV1* encode(const std::filesystem::path& checkpoint, int device,
                               const SglangModelMediaPartV1* parts, size_t count,
                               int (*cancelled)(void*), void* cancellation);
    int close(SglangErrorV1* error);

  private:
    DecoderMedia encode_part(const SglangModelMediaPartV1& part, int device,
                             const std::shared_ptr<decoder::Allocations>& storage) const;

    std::once_flag loaded_;
    const SglangQwenVisionV1& api_;
    void* context_;
    SglangQwenVisionEncoderV1* encoder_ = nullptr;
};

struct Runtime {
    Runtime(RuntimeSettings settings, const Providers& bindings, uint64_t startup_ns);
    void load();
    const std::string& cache_identity();

    RuntimeSettings config;
    const Providers& providers;
    uint64_t startup_monotonic_ns;
    std::string_view operator_identity;
    std::unique_ptr<Decoder> decoder;
    VisionRuntime vision;
    std::once_flag cache_identified;
    std::string checkpoint_identity;
};

const SglangModelBatchV1& batch_api() noexcept;
std::string_view view(SglangStringV1 value) noexcept;
SglangStringV1 bytes(std::string_view value) noexcept;
int status(SglangErrorV1* error, int code, std::string_view message) noexcept;
int delivery(int result, SglangErrorV1* error) noexcept;
int runtime_exception(SglangErrorV1* error) noexcept;
int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error);
int run_generate(const void* context, const SglangPluginArgsV1* args, SglangErrorV1* error);

}
