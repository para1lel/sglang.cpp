#pragma once
#include "sglang/decoder.h"
#include "sglang/decoder_constraint.h"
#include "sglang/model_deepseek_v41/attention.h"
#include <atomic>
#include <mutex>
#include <optional>
#include <unordered_map>
namespace sglang::deepseek_v41 {
class Session;
inline constexpr int32_t eos_id = 1;
inline constexpr int32_t padding_id = 2;
inline constexpr int32_t row_limit = 32768;
inline constexpr int32_t lane_limit = 24;
inline constexpr int32_t target_prompt_score_rows = 128;
struct ImageInput {
    VisionGrid grid{};
    int32_t rows = 0;
    std::vector<float> patches;
    std::array<uint8_t, 32> digest{};
    std::string digest_text;
    SglangModelMediaInfoV1 info{};
};
struct RequestImage {
    std::shared_ptr<const ImageInput> input;
    int32_t offset;
    DeviceBuffer embedding;
};
struct ImageSlice {
    RequestImage* image;
    int32_t source, target, rows;
};
int encode_media(void* instance, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancel)(void*), void* ctx, SglangModelMediaV1** output,
                 SglangErrorV1* error);
int media_spans(void* instance, const SglangModelMediaV1* h, SglangModelTokensV1 tokens,
                SglangModelDepMediaSpanSinkV1 sink, void* ctx, SglangErrorV1* error);
std::vector<RequestImage> request_images(const void* instance, const SglangModelMediaV1* handle,
                                         std::span<const int32_t> tokens);
struct Settings {
    std::filesystem::path checkpoint = "/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash";
    int32_t device = 0, draft_steps = 5;
    double utilization = decoder_default_gpu_memory_utilization;
    bool model_sampling = true, trace_batches = false;
};
struct Runtime {
    Runtime(Settings cfg, SglangCapabilityV1 transport, uint64_t startup_time,
            SglangCapabilityV1 cuda_exec);
    Settings settings;
    const SglangDepV1& dep;
    void* dep_context;
    const SglangCapabilityV1 execution;
    std::array<int, dep_ranks> devices;
    Tokenizer tokenizer;
    Checkpoint checkpoint;
    std::string checkpoint_path, generation_defaults;
    SglangModelProfileV1 profile{};
    uint64_t startup;
    std::mutex session_mutex;
    std::vector<const Session*> sessions;
};
struct NativeConstraint {
    explicit NativeConstraint(std::shared_ptr<const TokenConstraint> constraint);
    SglangModelConstraintV1 handle{};
    std::shared_ptr<const TokenConstraint> value;
};
const NativeConstraint& native_constraint(const SglangModelConstraintV1* handle) noexcept;
size_t memory_budget(size_t capacity, double utilization) noexcept;
SglangStringV1 bytes(std::string_view value) noexcept;
std::string_view view(SglangStringV1 value) noexcept;
int set_model_error(SglangErrorV1* error, int result, std::string_view message) noexcept;
int exception_status(SglangErrorV1* error) noexcept;
int deliver(int result, SglangErrorV1* error) noexcept;
struct TokenScore {
    SglangModelTokenLogprobsV1 value{};
    std::vector<SglangModelLogprobV1> alternatives;
};
struct ReplayPrefix {
    int32_t hit, begin;
};
struct Request {
    Request(const SglangModelRequestV1& request, ReplayPrefix prefix, uint64_t seed);
    int32_t token_at(int32_t position) const;
    int remaining() const;
    bool stops_at(int32_t token) const;
    bool has_penalties() const;
    bool allows_draft() const;
    int32_t append(int32_t token);
    void score_prompt(int32_t position, std::span<const float> logits);
    SglangModelOptionsV1 options;
    std::vector<int32_t> prompt;
    std::vector<RequestImage> images;
    std::vector<int32_t> generated, stops, labels;
    std::vector<SglangModelLogitBiasV1> biases;
    std::shared_ptr<const TokenConstraint> constraint;
    ConstraintCursor cursor;
    DraftRandom random;
    int32_t committed, prefix_hit, replay_begin;
    const void* callbacks;
    int32_t (*text_stop)(const void*, SglangModelTokensV1, int32_t);
    int32_t (*claim_completion)(const void*);
    std::unordered_map<int32_t, int32_t> history_counts, generated_counts;
    std::vector<std::unique_ptr<TokenScore>> prompt_scores;
};
class Sampler {
  public:
    bool distribution(Request& request, std::span<const float> logits, std::span<float> result);
    int32_t sample(Request& request, std::span<const float> logits);

  private:
    std::vector<float> adjusted_, probabilities_;
    std::vector<int32_t> ordering_;
};
struct LogprobSelection {
    int32_t token;
    size_t top;
};
std::unique_ptr<TokenScore> logprob(std::span<const float> logits, LogprobSelection selection);
std::vector<double> label_logprobs(std::span<const float> logits, std::span<const int32_t> tokens);
struct TargetState;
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
struct TargetWorkspaceShape {
    int32_t lanes = 0, rows = 0;
};
struct TargetModelConfig {
    int32_t lanes = 0;
    int32_t page_tokens = 0;
    int32_t page_capacity = 0;
    int32_t max_rows = 0;
    bool draft = false;
};
struct SampleLogitSlice {
    int32_t rank = 0;
    int32_t offset = 0;
};
struct MediaRootRestore {
    int32_t rank = 0;
    int32_t lane = 0;
    int32_t slot = 0;
    int32_t replay = 0;
    int32_t hit = 0;
};
class TargetModel {
  public:
    TargetModel(const Checkpoint& ckpt, const Tokenizer& tok, const SglangDepV1& api,
                SglangDepGroupV1* group, TargetModelConfig cfg);
    ~TargetModel();
    TargetModel(const TargetModel&) = delete;
    TargetModel& operator=(const TargetModel&) = delete;
    TargetModel(TargetModel&&) = delete;
    TargetModel& operator=(TargetModel&&) = delete;
    void allocate_pages(int32_t capacity);
    void reserve_workspace(int32_t rows);
    void prepare_transport();
    static size_t workspace_reserve(TargetWorkspaceShape shape);
    void prepare_decode_graphs(int32_t max_rows, bool capture = true, bool ret_verify = false);
    void forward(const std::array<TargetRankBatch, dep_ranks>& batches, bool pure_graph = false);
    std::span<const float> logits(int32_t rank, std::span<const int32_t> rows);
    float* launch_logits(int32_t rank, std::span<const int32_t> rows,
                         std::span<const TargetScoreRange> host_ranges,
                         std::span<const OrdinarySample> ordinary, bool verify);
    std::span<const float> read_logits(int32_t rank);
    std::span<const int32_t> read_samples(int32_t rank) const;
    std::span<const float> read_sample_logits(SampleLogitSlice slice);
    void commit(int32_t rank, std::span<const int32_t> ends,
                std::span<const TargetContext> contexts);
    void restore_media_root(MediaRootRestore restore);
    std::array<DraftModel*, dep_ranks> draft() const noexcept;
    AttentionMemory attention_memory(int32_t rank) const noexcept;
    size_t device_bytes() const noexcept;
    std::array<cudaStream_t, dep_ranks> streams() const noexcept;
    void synchronize() const;

  private:
    std::unique_ptr<TargetState> state_;
};
struct SessionState;
class Session {
  public:
    Session(Runtime& rt, const SglangModelDepOptionsV1& opts);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) = delete;
    Session& operator=(Session&&) = delete;
    void admit(int32_t rank, int32_t lane, const SglangModelRequestV1& request, int32_t hit,
               int32_t replay, const SglangModelDepMediaReplayV1* media = nullptr);
    void cancel(int32_t rank, int32_t lane);
    int advance(uint64_t wave_id, std::span<const SglangModelDepRankPlanV1> plans,
                SglangModelDepStepSinkV1 sink, void* ctx, SglangErrorV1* error);
    int32_t page_capacity() const noexcept;
    size_t device_bytes() const noexcept;
    size_t workspace_available(size_t rank) const;
    bool available() const noexcept;
    void quiesce();

  private:
    std::unique_ptr<SessionState> state_;
};
}
