#pragma once

#include "sglang/checkpoint.h"
#include "sglang/decoder.h"
#include "sglang/decoder_batch.h"
#include "sglang/decoder_constraint.h"
#include "sglang/decoder_cuda.cuh"
#include "sglang/decoder_media.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/ops/sm100/text_records.h"
#include "sglang/ops/text_types.h"
#include "sglang/ops/verify_launch.h"
#include "sglang/prefill_fp8.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/kv_residency_policy.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/runtime/cache/prefix_snapshot.h"
#include "sglang/runtime/model/qwen_text_model.h"
#include "sglang/text/gdn/replay_ssm.h"
#include "sglang/text/gdn_local.h"
#include "sglang/text/prefill_attn_sm100.h"
#include "sglang/text_attention.h"
#include "sglang/text_ops.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace sglang {
struct DecoderBatchOptions;
struct DecoderBatchStep;
}

namespace sglang::decoder {

inline constexpr int hidden_size = qwen_text_model.hidden_size;
inline constexpr int intermediate_size = qwen_text_model.intermediate_size;
inline constexpr int vocab_size = qwen_text_model.vocab_size;
inline constexpr int layer_count = qwen_text_model.layer_count;
inline constexpr int full_attention_layers = layer_count / qwen_text_model.full_attention_interval;
inline constexpr int gdn_layers = layer_count - full_attention_layers;
inline constexpr std::size_t gdn_history_elements =
    static_cast<std::size_t>(text_gdn_qkv_width) * text_gdn_history_taps;
inline constexpr std::size_t gdn_state_elements =
    static_cast<std::size_t>(text_gdn_value_heads) * text_gdn_head_dim * text_gdn_head_dim;
inline constexpr std::size_t gdn_local_history_elements = gdn_history_elements / 2;
inline constexpr std::size_t gdn_local_state_elements = gdn_state_elements / 2;
inline constexpr int wide_mtp_lanes = 8;
inline constexpr int max_wide_mtp_lanes = 32;
inline constexpr int prefill_chunk_rows = text_embedding_max_rows;
inline constexpr int tp_max_forward_lanes = 160;
static_assert(hidden_size == decoder_media_feature_width);

bool wide_mtp_width(int lanes);
std::string require_sm100_device_name(int device);

struct MtpDraftWeights;
struct MtpDraftRequest;
struct PrefillGrant;
struct PromptLogprobCapture;
struct TargetVerification;
class TensorParallel;
struct TcVocabScratch;
struct TcVocabWeights;
std::shared_ptr<const TcVocabWeights> prepare_tc_vocab(const __nv_bfloat16* original,
                                                       const std::uint8_t* quantized,
                                                       const float* maxima, Allocations& memory);
std::shared_ptr<const TcVocabScratch> prepare_tc_vocab_scratch(const Allocations& memory, bool wide,
                                                               bool resident, bool short_packet);
bool try_tc_vocab(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                  const TcVocabRow* batch, int count, cudaStream_t stream);
bool try_tc_vocab_short(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                        const TcVocabRow* batch, cudaStream_t stream);
bool try_tc_vocab_final(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                        const TcVocabRow* batch, const TcVocabRmsRows& rms,
                        const __nv_bfloat16* gain, cudaStream_t stream);
bool try_tc_vocab_final_pair(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                             const TcVocabRow* batch, const TcVocabRmsRows (&rms)[2],
                             const __nv_bfloat16* gain, cudaStream_t stream);
struct TpPartials;
struct VerificationSequence;
struct VerificationRow;
struct VerificationGraph;
struct MtpRound;
namespace tp_verify_graph {
class Graph;
}

struct Bf16Weight {
    const Bf16* values = nullptr;
    int rows = 0;
    int columns = 0;
};

struct GdnLayer {
    Fp8Weight qkv;
    Fp8Weight z;
    Bf16Weight b;
    Bf16Weight a;
    TextGdnWeights recurrent{};
    Fp8Weight output;
};

struct GqaLayer {
    Fp8Weight q_gate;
    Fp8Weight key;
    Fp8Weight value;
    const Bf16* query_norm = nullptr;
    const Bf16* key_norm = nullptr;
    Fp8Weight output;
};

struct Layer {
    const Bf16* input_norm = nullptr;
    const Bf16* attention_norm = nullptr;
    Fp8Weight mlp_gate;
    Fp8Weight mlp_up;
    Fp8Weight mlp_down;
    GdnLayer gdn;
    GqaLayer gqa;
};

struct WeightSharding {
    int rank = 0;
    int world_size = 1;

    void validate() const;
};

struct QwenWeightUpload {
    const Checkpoint* checkpoint;
    Allocations* memory;
    cudaStream_t stream;

    const Bf16* bf16(const std::string& name, std::initializer_list<std::uint64_t> shape) const;
    Bf16Weight bf16_matrix_rows(const std::string& name, int full_rows, int cols, int first_row,
                                int row_count) const;
};

GqaLayer load_qwen_gqa(const QwenWeightUpload& w, const WeightSharding& sh, const std::string& p);
std::tuple<Fp8Weight, Fp8Weight, Fp8Weight>
load_qwen_mlp(const QwenWeightUpload& w, const WeightSharding& sh, const std::string& p);

struct TransferBuffers {
    std::unique_ptr<Checkpoint> checkpoint;
    std::vector<std::int32_t> logical_pages;
    int winner = -1;
    std::vector<Bf16> logits;
    std::shared_ptr<void> verification_results;
    std::shared_ptr<void> mtp_constraint_inputs;
};

class QwenAllocations final : public Allocations {
  public:
    explicit QwenAllocations(int device, RequestBlockCache* cache = nullptr);
    TransferBuffers& transfers() noexcept;

  private:
    static const StreamStorage transfer_storage_;
};

template <> TextLogitCandidate* Allocations::allocate<TextLogitCandidate>(std::size_t count);
template <> DecoderLogitBias* Allocations::allocate<DecoderLogitBias>(std::size_t count);
template <> MropePosition* Allocations::allocate<MropePosition>(std::size_t count);

struct Workspace {
    Workspace() noexcept;
    explicit Workspace(Allocations& a, Bf16* v_attn = nullptr, TextLogitCandidate* v_win = nullptr);

    ExactGqaWorkspace gqa_scores(int capacity) const;

    Bf16* hidden = nullptr;
    Bf16* normalized = nullptr;
    Bf16* residual = nullptr;
    Bf16* projected_attention = nullptr;
    Bf16* attention = nullptr;
    Bf16* mlp_gate = nullptr;
    Bf16* mlp_up = nullptr;
    Bf16* q_gate = nullptr;
    Bf16* keys = nullptr;
    Bf16* values = nullptr;
    Bf16* rope_queries = nullptr;
    Bf16* rope_keys = nullptr;
    Bf16* gdn_qkv = nullptr;
    Bf16* gdn_z = nullptr;
    Bf16* gdn_b = nullptr;
    Bf16* gdn_a = nullptr;
    Bf16* gdn_scratch = nullptr;
    Bf16* logits = nullptr;
    TextFp8Activation activation{};
    TextLogitCandidate* argmax_scratch = nullptr;
    TextLogitCandidate* argmax = nullptr;
};

using GdnBank = std::array<TextGdnState, gdn_layers>;
using GdnReplayBank = std::array<gdn_replay_ssm::State, gdn_layers>;

struct ConstraintWorkspace {
    int* ids = nullptr;
    Bf16* logits = nullptr;
    std::uint32_t* mask = nullptr;
    Bf16* masked_logits = nullptr;

    void allocate(Allocations& memory, bool wide);
    std::size_t bytes() const;
};

struct ConstraintCandidates {
    int count;
    const int* ids;
    const std::uint32_t* mask;
};

struct LogitSelection {
    const Bf16* logits;
    TextLogitCandidate* argmax_scratch;
    TextLogitCandidate* argmax;
};

void select_constrained(LogitSelection work, const ConstraintWorkspace& sc,
                        ConstraintCandidates allowed, const SamplingParameters* sampling,
                        int position, void* samp_ws, cudaStream_t stream);
void select_constrained(const Workspace& w, const ConstraintWorkspace& sc,
                        const ConstraintCursor& cursor, const SamplingParameters* sampling,
                        int position, void* samp_ws, cudaStream_t stream);

struct RequestKvStorage {
    int limit = 0;
    int heads = mxfp8_kv_heads;
    const PrefixSlab* slab = nullptr;
    int rank = 0;
    PrefixPages pages;
    const ResidentPrefixRead* reuse = nullptr;
};

struct Request {
    explicit Request(int device, RequestBlockCache* cache = nullptr);

    void initialize(int capacity, cudaStream_t stream, RequestKvStorage storage);
    void grow_kv(int positions, int written, cudaStream_t stream);
    void reset(cudaStream_t stream);

    std::vector<std::uint32_t> minimum_stop_upload;
    PrefixPages shared_prefix_pages;
    QwenAllocations memory;
    Workspace work;
    Mxfp8PageTable pages;
    std::array<Mxfp8KvCache, full_attention_layers> caches;
    int kv_limit = 0;
    int cache_kv_heads = mxfp8_kv_heads;
    std::size_t gdn_history_stride = gdn_history_elements;
    std::size_t gdn_state_stride = gdn_state_elements;
    int cached_gqa_tokens = 0;
    bool prefix_checkpoint_outputs = false;
    GdnBank states;
    GdnReplayBank gdn_replay{};
    std::byte* sampling_workspace = nullptr;
    ConstraintWorkspace constraint_workspace;
    const DecoderLogitBias* logit_bias = nullptr;
    const std::uint32_t* minimum_stop_mask = nullptr;
    OutputPenalties output_penalties;
};

void restore_prefill_snapshot(Request& request, const PrefixPrefillSnapshot& snapshot,
                              cudaStream_t stream);

struct MultimodalInput {
    std::shared_ptr<const Allocations> model;
    MultimodalPrompt prompt;
    std::vector<std::shared_ptr<const Bf16>> features;
};

struct MediaPrefill {
    const MultimodalInput* input = nullptr;
    MropePosition* positions = nullptr;

    const Bf16* feature(int pos) const;
    void substitute(Bf16* embeddings, int position, int rows, cudaStream_t stream) const;
};

std::shared_ptr<MultimodalInput> prepare_input(const std::vector<int>& template_ids,
                                               const std::vector<DecoderMedia>& media,
                                               std::shared_ptr<const Allocations> model);
void validate_feature_device(const MultimodalInput& input, int device);
MediaPrefill upload_media_positions(Request& request, const MultimodalInput& input,
                                    cudaStream_t stream);

SamplingParameters request_sampling(const DecoderOptions& options);
std::shared_ptr<const DecoderTokenLogprobs>
collect_generated_logprobs(const GeneratedLogprobReadback& row, int top);

void validate_batch_options(const DecoderBatchOptions& options);
int reserved_verification_rows(int output, int mtp_steps);
void validate_request(const std::vector<int>& prompt, const DecoderOptions& options,
                      bool allow_mtp = false);

struct RequestMemoryBudget {
    RequestBlockCache* retired;
    std::size_t capacity;
    std::size_t charged;
    std::size_t extra_bytes;
    int device;
    int kv_heads;
};

std::array<std::size_t, 2> reserve_request_memory(DecoderOptions& request, int prompt,
                                                  const std::array<RequestMemoryBudget, 2>& ranks,
                                                  int num_ranks, bool pooled);

std::size_t logit_adjustment_bytes(const DecoderOptions& options);

struct AdjustedLogitsWorkspace {
    float* logits = nullptr;
    std::uint32_t* mask = nullptr;
    std::byte* sampling = nullptr;
    std::size_t sampling_bytes = 0;
    std::byte* repetition = nullptr;
    std::size_t repetition_bytes = 0;
    bool repetition_ranked = false;

    void prepare(Allocations& memory, Request& request, const DecoderOptions& options,
                 cudaStream_t stream);
    void select(const Request& request, Workspace& work, const DecoderOptions& options,
                const ConstraintCursor* allowed, const SamplingParameters* parameters, int position,
                int previous_token, cudaStream_t stream,
                GeneratedLogprobReadback* logprobs = nullptr) const;
};

struct RequestProgress {
    int position = 0;
    int generated = 0;
    int last_token = -1;
    ConstraintCursor constraint{};

    void select(Request& request, Workspace& work, const DecoderOptions& options,
                const ConstraintWorkspace& scratch, const SamplingParameters* sampling,
                void* sampling_workspace, cudaStream_t stream,
                const AdjustedLogitsWorkspace* adjusted = nullptr);
    static std::optional<DecoderFinishReason> finish_token(const DecoderOptions& options,
                                                           ConstraintCursor& constraint, int token,
                                                           int remaining);
    std::optional<DecoderFinishReason> commit_single(const DecoderOptions& options, int token,
                                                     bool check_text_stop = true);
};

int validate_winner(int winner, bool sampled, bool constrained);
int read_token(Request& request, bool sampled, bool constrained = false);

struct ForwardLane {
    Request* request = nullptr;
    int token_id = 0;
    int position = 0;
    TextGdnMode mode = TextGdnMode::decode;
    const Bf16* feature = nullptr;
    const MropePosition* mrope = nullptr;
    int rotary_position = -1;
};

struct BatchDecodeBinding {
    TextLogitCandidate input{};
    int position = 0;
    int rotary_position = 0;
    ExactGqaWorkspace scores{};
    Mxfp8PageTable pages{};
    std::array<Mxfp8KvCache, full_attention_layers> caches;
    GdnReplayBank gdn_replay{};
    TextModelStateRow final_state{};
};

template <> BatchDecodeBinding* Allocations::allocate<BatchDecodeBinding>(std::size_t count);

enum class BatchGraphAttention { direct, split };

struct BatchGraphBindings {
    BatchDecodeBinding lanes[decoder_batch_max_lanes];
    int tokens[decoder_batch_max_lanes]{};
    int rotary[decoder_batch_max_lanes]{};
    PagedDecodeLane reads[full_attention_layers][decoder_batch_max_lanes];
};

struct BatchGraphLane {
    Workspace* work = nullptr;
    const BatchDecodeBinding* binding = nullptr;
    BatchGraphAttention attention = BatchGraphAttention::direct;
    const BatchGraphBindings* batch = nullptr;
};

struct BatchGraphScratch {
    explicit BatchGraphScratch(int device);
    void prepare(int lanes);

    Allocations memory;
    std::array<std::unique_ptr<Allocations>, decoder_batch_max_lanes> allocations;
    std::array<std::optional<Workspace>, decoder_batch_max_lanes> work;
    int prepared_lanes = 0;
    BatchGraphBindings* device_bindings;
    std::shared_ptr<BatchGraphBindings> host_bindings;

  private:
    const int device_;
};

struct TpPartials {
    Bf16* attention = nullptr;
    Bf16* hidden = nullptr;
};
}

namespace sglang {

struct Decoder::Model {
    Model(const std::filesystem::path& directory, int cuda_device,
          const decoder::WeightSharding& sharding = decoder::WeightSharding{});

    void forward(const decoder::ForwardLane* lanes, int count, cudaStream_t stream) const;
    bool forward_tp(const Model& peer, const decoder::ForwardLane* primary_lanes,
                    const decoder::ForwardLane* peer_lanes, int count, cudaStream_t stream,
                    cudaStream_t peer_stream, decoder::TensorParallel& group,
                    const decoder::TpPartials& primary_partials,
                    const decoder::TpPartials& peer_partials, bool capture = false) const;
    bool verify_mtp(decoder::MtpRound* rounds, int count,
                    const decoder::ConstraintWorkspace& scratch, void* sampling_scratch,
                    cudaStream_t stream, decoder::VerificationGraph* graph,
                    const decoder::TcVocabScratch* vocabulary,
                    std::uint8_t* packed_activation = nullptr,
                    void* logprob_workspace = nullptr) const;
    bool verify_mtp_tp(const Model& peer, decoder::MtpRound* rounds,
                       const decoder::MtpRound* peer_rounds, int count,
                       const decoder::ConstraintWorkspace& scratch, void* sampling_scratch,
                       cudaStream_t stream, cudaStream_t peer_stream,
                       decoder::TensorParallel& group, const decoder::TpPartials& primary_partials,
                       const decoder::TpPartials& peer_partials,
                       const decoder::TcVocabScratch* vocabulary, std::uint8_t* primary_packed,
                       std::uint8_t* peer_packed, void* logprob_workspace, bool capture) const;
    void forward_verification_layers(const decoder::VerificationRow* rows, int count,
                                     cudaStream_t stream, std::uint8_t* packed_activation) const;
    void prefill_grants(const decoder::PrefillGrant* grants, int count, cudaStream_t stream,
                        DecoderBatchStepStats& stats) const;
    void prefill_grants_tp(const Model& peer, const decoder::PrefillGrant* grants,
                           const decoder::PrefillGrant* peer_grants, int count, cudaStream_t stream,
                           cudaStream_t peer_stream, decoder::TensorParallel& group,
                           DecoderBatchStepStats& stats) const;
    void capture_batch_decode(const decoder::BatchGraphLane* lanes, int count,
                              cudaStream_t stream) const;
    bool compute_eager_decode_logits(const decoder::ForwardLane* lanes, int count,
                                     cudaStream_t stream) const;
    void seed_draft(decoder::Workspace& work, decoder::MtpDraftRequest& draft, int position,
                    int shifted_token, cudaStream_t stream,
                    const decoder::MediaPrefill* media = nullptr) const;
    void normalize_final(decoder::Workspace& work, cudaStream_t stream,
                         const TextModelStateRow* state = nullptr) const;
    void compute_prefill_logits(decoder::Workspace& work, cudaStream_t stream) const;
    void compute_logits(decoder::Workspace& work, cudaStream_t stream, bool decode = false,
                        const TextModelStateRow* state = nullptr) const;

    template <typename Lane>
    bool forward_layers_tp(const Model& peer, const Lane* primary_lanes, const Lane* peer_lanes,
                           int count, cudaStream_t stream, decoder::TensorParallel& group,
                           cudaStream_t peer_stream, const decoder::TpPartials& primary_partials,
                           const decoder::TpPartials& peer_partials,
                           std::uint8_t* primary_packed = nullptr,
                           std::uint8_t* peer_packed = nullptr,
                           bool singleton_verify = false) const;
    decoder::tp_verify_graph::Graph* forward_verification_tp(
        const Model& peer, const decoder::VerificationRow* rows,
        const decoder::VerificationRow* peer_rows, int count, int total, cudaStream_t stream,
        cudaStream_t peer_stream, decoder::TensorParallel& group,
        const decoder::TpPartials& primary_partials, const decoder::TpPartials& peer_partials,
        std::uint8_t* primary_packed, std::uint8_t* peer_packed, bool greedy, bool capture,
        bool& eager_replicated) const;

    int device;
    std::string accelerator_name;
    std::shared_ptr<decoder::QwenAllocations> memory;
    std::array<decoder::Layer, decoder::layer_count> layers{};
    const decoder::Bf16* embedding = nullptr;
    const decoder::Bf16* final_norm = nullptr;
    decoder::Bf16Weight lm_head{};
    std::shared_ptr<const decoder::MtpDraftWeights> mtp_weights;
    std::shared_ptr<const decoder::TcVocabWeights> tc_vocab;
    const TpRuntime* tp = nullptr;
};

struct Decoder::TpRuntime {
    TpRuntime();
    ~TpRuntime();
    TpRuntime(const TpRuntime&) = delete;
    TpRuntime& operator=(const TpRuntime&) = delete;
    TpRuntime(TpRuntime&&) = delete;
    TpRuntime& operator=(TpRuntime&&) = delete;

    int device = 0;
    int peer_device = 0;
    cudaStream_t peer_stream = nullptr;
    cudaEvent_t draft_input_ready = nullptr;
    cudaEvent_t peer_head_ready = nullptr;
    bool peer_logits_p2p = false;
    std::unique_ptr<Decoder::Model> peer;
    std::unique_ptr<decoder::TensorParallel> group;
    decoder::TpPartials partials[2]{};
    std::uint8_t* packed[2] = {};
    std::array<std::unique_ptr<decoder::Allocations>, 2> staging;
    mutable std::shared_ptr<decoder::tp_verify_graph::Graph> verification_capture;
    mutable cudaStream_t verification_capture_stream = nullptr;
    mutable bool verification_capture_disabled = false;
};

struct DecoderModelAccess {
    using Model = Decoder::Model;
};
}

namespace sglang::decoder {

using DecoderModel = DecoderModelAccess::Model;

struct DecodeGraphs {
    struct Slot {
        int width = 0;
        std::uint32_t split = 0;
        std::uint64_t used = 0;
    };
    std::unique_ptr<BatchGraphScratch> scratch;
    std::array<Slot, Allocations::batch_graph_slots> slots{};
    std::uint64_t clock = 0;
};

inline constexpr int batch_prefill_tile_rows = 1024;
inline constexpr int min_partial_prefill_rows = 256;

class DeviceArena;
class PrefixPrefillSnapshot;

void reclaim_prefill_workspaces(int device);

struct PromptLogprobCapture {
    const std::vector<int>* prompt;
    DecoderPromptLogprobs* output;
    GeneratedLogprobReadback* readback;
    void* workspace;
    int top;
    int start;

    int score_end(int position, int rows) const;
    void enqueue(const DecoderModelAccess::Model& model, Workspace& work, int position,
                 cudaStream_t stream, int index) const;
    void collect(int rows, cudaStream_t stream) const;
};

void finish_prompt_logprobs(const DecoderOptions& options, DecoderPromptLogprobs& scores,
                            DecoderBatchStep& result);

struct PrefillCheckpoint {
    int end = 0;
    std::shared_ptr<PrefixPrefillSnapshot> snapshot;
};

using PrefillCheckpointList = std::array<PrefillCheckpoint, text_gdn_max_prefill_checkpoints>;

struct PrefillCheckpoints {
    const PrefillCheckpoint* data = nullptr;
    int size = 0;
};

struct PrefillGrant {
    Request* request = nullptr;
    const int* tokens = nullptr;
    int position = 0;
    int rows = 0;
    int tile_rows = 0;
    int prompt_remaining = 0;
    MtpDraftRequest* draft = nullptr;
    const MediaPrefill* media = nullptr;
    const PromptLogprobCapture* scores = nullptr;
    PrefillCheckpoints checkpoints{};
};

struct PrefillProjections {
    TextFp8Activation activation{};
    int rows = 0;
    cudaStream_t stream = nullptr;
    bool tensor_core_fp8 = false;
    bool grouped_projection = false;
    bool wmma_draft_seed = false;

    TextFp8ActivationView quantize(const Bf16* input, int width) const;
    void project(Fp8Weight weight, TextFp8ActivationView input, Bf16* output) const;
    void project(Bf16Weight weight, const Bf16* input, Bf16* output) const;
    void project_seed_fc(Bf16Weight weight, const Bf16* input, Bf16* output) const;
};

struct PrefillStagingExtent {
    int visible = 0;
    bool resident = false;
};

struct PrefillStagingPlan {
    PrefillStagingExtent preferred;
    PrefillStagingExtent fallback;
    int ranked_tail_visible = 0;
};

class PrefillWorkspace {
  public:
    PrefillWorkspace(cudaStream_t stream, int capacity,
                     GqaGeometry staged_geometry = gqa_rank_geometry,
                     PrefillStagingPlan plan = PrefillStagingPlan());
    ~PrefillWorkspace();
    PrefillWorkspace(const PrefillWorkspace&) = delete;
    PrefillWorkspace& operator=(const PrefillWorkspace&) = delete;
    PrefillWorkspace(PrefillWorkspace&&) = delete;
    PrefillWorkspace& operator=(PrefillWorkspace&&) = delete;

    void close();
    bool allow_peer_access(int peer_device);

    cudaStream_t stream;
    int capacity;
    void* data = nullptr;
    std::size_t bytes = 0;
    PairedPrefillScratch staging{};
    bool resident_staging = false;

  private:
    cudaError_t release() noexcept;
    cudaError_t release_status_ = cudaSuccess;
    std::shared_ptr<DeviceArena> arena_;
};

class PrefillPeerNorm {
  public:
    PrefillPeerNorm() noexcept;
    ~PrefillPeerNorm();
    PrefillPeerNorm(const PrefillPeerNorm&) = delete;
    PrefillPeerNorm& operator=(const PrefillPeerNorm&) = delete;
    PrefillPeerNorm(PrefillPeerNorm&&) = delete;
    PrefillPeerNorm& operator=(PrefillPeerNorm&&) = delete;

    void prepare(PrefillWorkspace& root, PrefillWorkspace& peer, int root_device, int peer_device);
    bool enqueue(const std::array<PrefillPeerNormRow, 2>& norms, int rows, bool vector,
                 bool full_causal, bool full_group_prefill) const;

  private:
    struct Rank {
        int device = -1;
        cudaStream_t stream = nullptr;
        cudaEvent_t produced = nullptr;
        cudaEvent_t consumed = nullptr;
    };
    std::array<Rank, 2> ranks_{};
    bool ready_ = false;
};

std::size_t prefill_workspace_bytes(int rows);

namespace prefill_detail {

struct PrefillGroup {
    int grants;
    int rows;
};

enum class PrefillAttentionMode { native, batched, full_group, serial_segments, causal_segments };

struct ScratchLayout {
    std::byte* data = nullptr;
    std::size_t bytes = 0;
};

struct PrefillDims {
    int q_gate_width = text_gqa_q_gate_width;
    int kv_width = text_gqa_kv_width;
    int q_width = text_gqa_q_width;
    int gdn_qkv_width = text_gdn_qkv_width;
    int gdn_value_width = text_gdn_value_width;
    int gdn_heads = text_gdn_value_heads;
    int intermediate = intermediate_size;
    static PrefillDims from_layers(const std::array<Layer, layer_count>& layers);
};

struct TileBuffers {
    PrefillDims dims;
    Bf16* hidden;
    Bf16* normalized;
    Bf16* residual;
    Bf16* projected_attention;
    Bf16* attention;
    Bf16* mlp_gate;
    Bf16* mlp_up;
    Bf16* q_gate;
    Bf16* keys;
    Bf16* values;
    Bf16* rope_queries;
    Bf16* rope_keys;
    Bf16* gdn_qkv;
    Bf16* gdn_z;
    Bf16* gdn_b;
    Bf16* gdn_a;
    Bf16* gdn_scratch;
    TextFp8Activation activation;
    TileBuffers(ScratchLayout& layout, int rows, const PrefillDims& dims = PrefillDims{});
};

struct PrefillGqaStaging {
    PairedPrefillScratch scratch{};
    bool resident = false;
};

using PrefillPartners = std::array<int, staged_prefill_batch_size>;

struct PrefillGroupPlan {
    bool native = false;
    bool causal = false;
    bool full_causal = false;
    bool serial_attention = false;
    bool wide_partial = false;
    bool staged_group = false;
    bool packed_preparation = false;
    std::optional<PrefillPartners> partners;
};

struct Chunk : PrefillProjections {
    TileBuffers work;
    int position = 0;
    const MropePosition* mrope = nullptr;
    int cached_gqa_tokens = 0;
    PrefillGqaStaging long_staging{};
    void seed_draft(MtpDraftRequest& draft, const int* shifted_tokens, int seed_rows,
                    const Bf16* final_norm, bool wmma, const MediaPrefill* media) const;
    void gdn_input(const GdnLayer& layer) const;
    void gqa_input(const GqaLayer& layer, bool reuse_all = false) const;
    void mlp(const Layer& layer) const;
    void normalize(const Bf16* branch, Bf16* residual, const Bf16* weight,
                   bool full_group_prefill = false) const;
    void normalize_tp(const Bf16* branch, Bf16* residual, const Bf16* weight,
                      bool full_group_prefill, bool save_normalized) const;
};

bool wants_resident_gqa_staging(int cached, int pos, int rows, bool allow_short_tail = false);
PrefillGqaStaging select_gqa_staging(const PrefillWorkspace& target,
                                     const PrefillWorkspace* peer = nullptr);
PrefillGroupPlan plan_group(const PrefillGrant* grants, PrefillGroup group,
                            PrefillAttentionMode mode);
void run_group_gqa(const Chunk& chunk, const GqaLayer& layer, int bank, const PrefillGrant* grants,
                   int count, const PrefillGroupPlan& plan, int serial_cap);
void project_group_gqa(const Chunk& chunk, const GqaLayer& layer, const PrefillGrant* grants,
                       int count, const PrefillGroupPlan& plan, bool scaled_out);
void run_group_gdn(const Chunk& chunk, const GdnLayer& layer, int bank, const PrefillGrant* grants,
                   int count, const PrefillGroupPlan& plan, bool scaled_out);
void gather_embeddings(const Bf16* embedding, const int* tokens, int rows, Bf16* residual,
                       cudaStream_t stream);
void stage_prefill_row(const Request& request, const TileBuffers& work, int row,
                       cudaStream_t stream);
void seed_ranked_prefill_draft(const std::array<const DecoderModel*, 2>& models,
                               const std::array<const PrefillGrant*, 2>& grants,
                               const std::array<const Chunk*, 2>& chunks, int offset,
                               TensorParallel& group);
void seed_scalar_prefill_draft_tp(const DecoderModel& model, const DecoderModel& peer,
                                  const PrefillGrant& grant, const PrefillGrant& pg,
                                  cudaStream_t stream, cudaStream_t ps, TensorParallel& group);
PrefillCheckpoints prefill_checkpoints(const PrefillGrant& grant);
void capture_prefill_checkpoints(const PrefillGrant& grant, const TileBuffers* work, int offset,
                                 cudaStream_t stream);
void capture_prefill_scores(const DecoderModel& model, const PrefillGrant& grant,
                            const TileBuffers* bufs, int offset, cudaStream_t stream);
}
}
