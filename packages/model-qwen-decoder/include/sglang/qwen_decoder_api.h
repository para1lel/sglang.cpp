#ifndef SGLANG_QWEN_DECODER_API_H
#define SGLANG_QWEN_DECODER_API_H

#include "sglang/model_batch_api.h"

#define SGLANG_QWEN_DECODER_CAPABILITY "sglang.model.qwen-decoder"
#define SGLANG_QWEN_DECODER_VERSION "2.0.0"

#ifndef __cplusplus
typedef struct SglangQwenDecoderConfigV1 SglangQwenDecoderConfigV1;
typedef struct SglangQwenDecoderV1 SglangQwenDecoderV1;
#endif

struct SglangQwenDecoderConfigV1 {
#ifdef __cplusplus
    SglangStringV1 checkpoint{};
    const void* model_identity = nullptr;
    int32_t device = 0;
    int32_t ranks = 0;
    int32_t mtp_steps = 0;
    int32_t help = 0;
    double utilization = 0.0;
    uint64_t startup_monotonic_ns = 0;
#else
    SglangStringV1 checkpoint;
    const void* model_identity;
    int32_t device;
    int32_t ranks;
    int32_t mtp_steps;
    int32_t help;
    double utilization;
    uint64_t startup_monotonic_ns;
#endif
};

struct SglangQwenDecoderV1 {
#ifdef __cplusplus
    uint32_t struct_size = 0;
    int (*create)(const void*, const SglangQwenDecoderConfigV1*, SglangCapabilityV1*,
                  SglangStringV1*, SglangErrorV1*) = nullptr;
    int (*destroy)(void*, SglangErrorV1*) = nullptr;
    int (*encode_media)(void*, const SglangModelMediaPartV1*, size_t, int (*)(void*), void*,
                        SglangModelMediaV1**, SglangErrorV1*) = nullptr;
    int (*run_generate)(const void*, const SglangPluginArgsV1*, SglangErrorV1*) = nullptr;
#else
    uint32_t struct_size;
    int (*create)(const void*, const SglangQwenDecoderConfigV1*, SglangCapabilityV1*,
                  SglangStringV1*, SglangErrorV1*);
    int (*destroy)(void*, SglangErrorV1*);
    int (*encode_media)(void*, const SglangModelMediaPartV1*, size_t, int (*)(void*), void*,
                        SglangModelMediaV1**, SglangErrorV1*);
    int (*run_generate)(const void*, const SglangPluginArgsV1*, SglangErrorV1*);
#endif
};

#endif
