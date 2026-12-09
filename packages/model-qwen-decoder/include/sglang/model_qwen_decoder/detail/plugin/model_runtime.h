#pragma once

#include "sglang/model_batch_api.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"

#include <cstdint>
#include <filesystem>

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

int create_decoder_runtime(DecoderRuntimeSettings settings, Providers providers,
                           uint64_t startup_ns, SglangCapabilityV1* batch,
                           SglangStringV1* accelerator, SglangErrorV1* error);
int destroy_decoder_runtime(void* context, SglangErrorV1* error);
int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error);
}
