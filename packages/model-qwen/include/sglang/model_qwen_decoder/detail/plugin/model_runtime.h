#pragma once

#include "sglang/abi/model.h"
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
    SglangCapabilityV1 gpu_runtime;
    SglangCapabilityV1 ops_qwen;
};

struct DecoderRuntimeHandle;

int32_t create_decoder_runtime(DecoderRuntimeSettings settings, Providers providers,
                               uint64_t startup_ns, DecoderRuntimeHandle** out,
                               SglangStringV1* accelerator, SglangErrorV1* error);
int32_t quiesce_decoder_runtime(DecoderRuntimeHandle* rt, SglangErrorV1* error);
int32_t destroy_decoder_runtime(DecoderRuntimeHandle* rt, SglangErrorV1* error);
int32_t qwen_query_runtime_json(DecoderRuntimeHandle* rt, const SglangModelSessionV2* session,
                                const char* topic, SglangByteSinkV2 sink, void* sink_ctx,
                                SglangErrorV1* error);
int32_t qwen_encode_media(DecoderRuntimeHandle* rt, const SglangMediaPartV2* parts, size_t count,
                          int (*cancelled)(void*), void* cancel_ctx, SglangModelMediaV2** out,
                          SglangModelMediaViewV2* view_out, SglangErrorV1* error);
void qwen_release_media(SglangModelMediaV2* media) noexcept;
int32_t qwen_session_create(DecoderRuntimeHandle* rt, SglangModelSessionOptionsV2* options,
                            SglangModelSessionV2** out, SglangErrorV1* error);
void qwen_session_destroy(SglangModelSessionV2* session) noexcept;
int32_t qwen_session_control(SglangModelSessionV2* session, int32_t op, int64_t* value_inout,
                             SglangErrorV1* error);
struct QwenRankLane {
    int32_t rank;
    int32_t lane;
};

int32_t qwen_admit(SglangModelSessionV2* session, QwenRankLane location,
                   const SglangModelRequestV2* request, const SglangModelDepAdmitV2* dep,
                   int32_t* cached_tokens_out, SglangErrorV1* error);
int32_t qwen_cancel(SglangModelSessionV2* session, QwenRankLane location, SglangErrorV1* error);
int32_t qwen_advance(SglangModelSessionV2* session, uint64_t step_id,
                     const SglangModelAdvancePlanV2* plan, SglangModelStepSinkV2 sink,
                     void* sink_ctx, SglangErrorV1* error);
}
