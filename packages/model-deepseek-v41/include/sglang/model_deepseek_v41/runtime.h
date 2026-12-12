#pragma once
#include "sglang/abi/model.h"
#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/model_deepseek_v41/detail/kv_transfer.h"
#include <atomic>
#include <mutex>
namespace sglang::deepseek_v41 {
struct Session;
inline constexpr int32_t eos_id = 1, padding_id = 2, row_limit = 32768, lane_limit = 64,
                         target_prompt_score_rows = 128;
inline constexpr double default_gpu_memory_utilization = 0.92;
struct ImageInput {
    VisionGrid grid{};
    int32_t rows = 0;
    std::vector<float> patches;
    std::array<uint8_t, 32> digest{};
    std::string digest_text;
    SglangModelMediaInfoV2 info{};
};
struct RequestImage {
    std::shared_ptr<const ImageInput> input;
    int32_t offset;
    std::array<DeviceBuffer, dep_ranks> embeddings;
};
struct ImageSlice {
    RequestImage* image;
    int32_t source, target, rows;
};
std::vector<RequestImage> request_images(const void* inst, const SglangModelMediaV2* h,
                                         std::span<const int32_t> tok);
struct Settings {
    std::filesystem::path checkpoint = "/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash";
    int32_t device = 0, draft_steps = 5, tp_size = 1, dp_size = dep_ranks, ep_size = dep_ranks;
    double utilization = default_gpu_memory_utilization;
    bool model_sampling = true;
    bool engram_host_offload = true;
};
struct DeepSeekConstraint {
    DeepSeekConstraint(const SglangTokenizerV2* api, SglangConstraintHandleV2* handle,
                       SglangConstraintInfoV2 info);
    ~DeepSeekConstraint();
    DeepSeekConstraint(const DeepSeekConstraint&) = delete;
    DeepSeekConstraint& operator=(const DeepSeekConstraint&) = delete;
    DeepSeekConstraint(DeepSeekConstraint&&) = delete;
    DeepSeekConstraint& operator=(DeepSeekConstraint&&) = delete;
    int minimum_tokens() const;
    const char* budget_error() const;
    SglangConstraintInfoV2 info() const noexcept;
    void candidates(int32_t state, int remaining, std::vector<int32_t>& out) const;
    bool commit(int32_t& state, int32_t token, int remaining) const;

  private:
    const SglangTokenizerV2* api_ = nullptr;
    SglangConstraintHandleV2* handle_ = nullptr;
    SglangConstraintInfoV2 info_{};
    std::string budget_error_;
};
struct RuntimeCapabilities {
    SglangCapabilityV1 gpu_runtime{};
    SglangCapabilityV1 tokenizer{};
};
struct Runtime {
    Runtime(Settings cfg, RuntimeCapabilities caps, uint64_t startup_time);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    Runtime(Runtime&&) = delete;
    Runtime& operator=(Runtime&&) = delete;
    TokenizerBinding tokenizer() const noexcept;
    Settings settings;
    const SglangGpuRuntimeV2& gpu;
    void* gpu_context;
    const SglangCapabilityV1 gpu_runtime;
    const SglangTokenizerV2& tok_api;
    std::unique_ptr<SglangTokenizerHandleV2, void (*)(SglangTokenizerHandleV2*)> tok_handle;
    std::array<int, dep_ranks> devices;
    Checkpoint checkpoint;
    std::string checkpoint_path, generation_defaults;
    SglangModelScalarProfileV2 profile{};
    uint64_t startup;
    std::mutex session_mutex;
    std::vector<Session*> sessions;
    SglangModelSessionV2* retired_sessions = nullptr;
    bool active = false;
};
std::shared_ptr<const DeepSeekConstraint> native_constraint(const void* inst,
                                                            const SglangConstraintHandleV2* h);
size_t memory_budget(size_t cap, double util) noexcept;
int exception_status(SglangErrorV1* err) noexcept;
struct TargetState;
struct TargetAttentionSpec {
    std::span<const AttentionLane> lanes;
    int32_t row_count = 0;
    bool has_images = false;
    bool full_verification = false;
};
struct TargetRankBatch {
    std::span<const AttentionLane> lanes;
    std::span<const int32_t> tokens;
    std::span<const std::array<int32_t, 4>> history;
    std::span<const ImageSlice> images;
    bool full_verification = false;
};
struct TargetScoreRange {
    size_t offset = 0, count = 0;
};
struct TargetContext {
    int32_t lane = 0, row = 0, position = 0, count = 0;
};
struct TargetModelConfig {
    int32_t lanes = 0, page_tokens = 0, page_capacity = 0, max_rows = 0;
    bool draft = false;
    ParallelConfig parallel{};
};
struct SampleLogitSlice {
    int32_t rank = 0, offset = 0;
};
struct MediaRootRestore {
    int32_t rank = 0, lane = 0, slot = 0, replay = 0, hit = 0;
};
struct TargetModel {
    TargetModel(const Checkpoint& ckpt, TokenizerBinding tok, const SglangGpuRuntimeV2& api,
                void* gpu_ctx, SglangGpuCommGroupV2* g, TargetModelConfig cfg);
    void allocate_pages(int32_t cap);
    void reserve_workspace(int32_t rows);
    void prepare_transport();
    void prepare_decode_graphs(int32_t max_rows, bool capture = true, bool ret = false);
    void prepare_attention(const std::array<TargetAttentionSpec, dep_ranks>& s, bool graph = false);
    void forward(const std::array<TargetRankBatch, dep_ranks>& b, bool graph = false);
    std::span<const float> logits(int32_t r, std::span<const int32_t> rows);
    float* launch_logits(int32_t r, std::span<const int32_t> rows,
                         std::span<const TargetScoreRange> ranges,
                         std::span<const OrdinarySample> ord, bool verify);
    std::span<const float> read_logits(int32_t r);
    std::span<const int32_t> read_samples(int32_t r) const;
    std::span<const float> read_sample_logits(SampleLogitSlice s);
    void commit(int32_t r, std::span<const int32_t> ends, std::span<const TargetContext> contexts);
    void restore_media_root(MediaRootRestore rr);
    std::array<DraftModel*, dep_ranks> draft() const noexcept;
    size_t index_page_bytes(int32_t r) const noexcept;
    size_t device_bytes() const noexcept;
    std::array<cudaStream_t, dep_ranks> streams() const noexcept;
    void quiesce_kv_transfer() const;
    void synchronize() const;
    std::shared_ptr<TargetState> state_;
};
struct SessionState;
struct Session {
    Session(Runtime& rt, const SglangModelSessionOptionsV2& o);
    void admit(int32_t r, int32_t l, const SglangModelRequestV2& req,
               const SglangModelDepAdmitV2& dep);
    void cancel(int32_t r, int32_t l);
    int advance(uint64_t wave_id, std::span<const SglangModelDepRankPlanV2> p,
                SglangModelStepSinkV2 sink, void* ctx, SglangErrorV1* err);
    int32_t page_capacity() const noexcept;
    size_t device_bytes() const noexcept;
    size_t workspace_available(size_t r) const;
    bool available() const noexcept;
    void quiesce();
    int32_t kv_staging_acquire(KvAcquireSpec spec, SglangModelKvStagingV2* out, SglangErrorV1* err);
    void kv_staging_release(uint64_t handle) noexcept;
    int32_t kv_pages_export_async(KvTransferSpec spec, SglangErrorV1* err);
    int32_t kv_pages_import_async(KvTransferSpec spec, SglangErrorV1* err);
    int32_t kv_transfer_wait(KvWaitSpec spec, int32_t* ready_out, SglangErrorV1* err);
    SglangGpuCommGroupV2* comm_group() const noexcept;
    std::shared_ptr<SessionState> state_;
    std::shared_ptr<KvTransferPool> kv_xfer_;
};
}
