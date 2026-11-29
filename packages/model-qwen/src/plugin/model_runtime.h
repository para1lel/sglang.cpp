#pragma once

#include "model_state.h"

#include "sglang/decoder.h"
#include "sglang/model_batch_api.h"
#include "sglang/vision.h"

namespace sglang::decoder {
class Allocations;
}

namespace sglang::model_qwen {

struct RuntimeSettings {
    Settings serving;
    int device = 0;
    int ranks = 1;
    int mtp_steps = decoder_max_mtp_steps;
    double utilization = 0.88;
    bool help = false;
};

struct Providers {
    SglangCapabilityV1 execution{};
    SglangCapabilityV1 parallel{};
    SglangCapabilityV1 cache{};
    SglangCapabilityV1 operators{};
};

class VisionRuntime {
  public:
    std::unique_ptr<SglangModelMediaV1> encode(const std::filesystem::path& checkpoint, int device,
                                               const SglangModelMediaPartV1* parts, size_t count,
                                               int (*cancelled)(void*), void* cancellation);

  private:
    DecoderMedia encode_part(const SglangModelMediaPartV1& part, int device,
                             const std::shared_ptr<decoder::Allocations>& storage) const;

    std::once_flag loaded_;
    std::unique_ptr<VisionEncoder> encoder_;
};

struct Runtime {
    Runtime(RuntimeSettings settings, Providers capabilities);
    void load();
    const std::string& cache_identity();

    RuntimeSettings config;
    Providers providers;
    uint64_t startup_monotonic_ns = 0;
    std::string_view operator_identity;
    std::unique_ptr<State> serving;
    std::unique_ptr<Decoder> decoder;
    VisionRuntime vision;
    std::once_flag cache_identified;
    std::string checkpoint_identity;
};

RuntimeSettings parse_runtime_settings(const SglangPluginArgsV1& args);
const SglangModelBatchV1& batch_api() noexcept;
int runtime_exception(SglangErrorV1* error) noexcept;
int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error);
int run_generate(const void* context, const SglangPluginArgsV1* args, SglangErrorV1* error);

}
