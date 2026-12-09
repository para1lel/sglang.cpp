#pragma once

#include "sglang/decoder_verify.h"
#include "sglang/text/mtp/draft_depth.h"

namespace sglang::decoder {

struct DraftDepthScratch;
struct PrefillProjections;

inline constexpr int draft_projection_rows = 16;

struct MtpPrefillBuffers {
    Bf16* normalized_hidden;
    Bf16* embedding;
    Bf16* concatenated;
    Bf16* layer_input;
    Bf16* keys;
    Bf16* values;
    Bf16* rope_keys;
};

struct MtpDraftInput {
    MtpDraftRequest* request = nullptr;
    int position = 0;
    int token = 0;
    const Bf16* hidden = nullptr;
    const MropePosition* mrope = nullptr;
    int rotary_position = -1;
};

using DraftRepairs = std::array<MtpDraftInput, decoder_batch_max_mtp_steps>;

struct MtpDraftWeights {
    MtpDraftWeights(const std::filesystem::path& checkpoint, int device,
                    std::shared_ptr<const Allocations> target_weights, const Bf16* embedding,
                    Bf16Weight lm_head, WeightSharding shard = WeightSharding());
    ~MtpDraftWeights();
    MtpDraftWeights(const MtpDraftWeights&) = delete;
    MtpDraftWeights& operator=(const MtpDraftWeights&) = delete;
    MtpDraftWeights(MtpDraftWeights&&) = delete;
    MtpDraftWeights& operator=(MtpDraftWeights&&) = delete;

    int device;
    WeightSharding shard;
    GqaGeometry geometry;
    int vocab_begin;
    bool streaming = false;
    std::shared_ptr<const Allocations> target_weights;
    QwenAllocations memory;
    const Bf16* embedding;
    Bf16Weight lm_head;
    const std::uint8_t* quantized_head = nullptr;
    const float* quantized_head_maxima = nullptr;
    std::shared_ptr<const TcVocabWeights> shared_vocab;
    const Bf16* embedding_norm;
    const Bf16* hidden_norm;
    Bf16Weight fc;
    const Bf16* input_norm;
    const Bf16* attention_norm;
    GqaLayer gqa;
    Fp8Weight mlp_gate;
    Fp8Weight mlp_up;
    Fp8Weight mlp_down;
    const Bf16* final_norm;
};

struct DraftWork {
    static constexpr int score_floats = vocab_size * sizeof(Bf16) / sizeof(float);
    static_assert(score_floats * sizeof(float) == vocab_size * sizeof(Bf16));

    Bf16* staged_embedding = nullptr;
    Bf16* concatenated = nullptr;
    Bf16* residual = nullptr;
    Bf16* normalized = nullptr;
    Bf16* branch = nullptr;
    Bf16* q_gate = nullptr;
    Bf16* keys = nullptr;
    Bf16* values = nullptr;
    Bf16* rope_queries = nullptr;
    Bf16* rope_keys = nullptr;
    Bf16* attention = nullptr;
    Bf16* gate = nullptr;
    Bf16* up = nullptr;
    float* score_storage = nullptr;
    Bf16* logits = nullptr;
    TextFp8Activation activation{};
    TextLogitCandidate* argmax_scratch = nullptr;
    TextLogitCandidate* argmax = nullptr;
};

struct DraftPrefixStorage {
    const PrefixSlab* slab = nullptr;
    PrefixPages pages;
    const ResidentPrefixRead* reuse = nullptr;
    int slab_rank = 0;
};

struct MtpDraftRequest {
    using PrefixStorage = DraftPrefixStorage;

    MtpDraftRequest(std::shared_ptr<const MtpDraftWeights> weights, int capacity,
                    RequestBlockCache* cache = nullptr, PrefixStorage storage = PrefixStorage());
    ~MtpDraftRequest();
    MtpDraftRequest(const MtpDraftRequest&) = delete;
    MtpDraftRequest& operator=(const MtpDraftRequest&) = delete;
    MtpDraftRequest(MtpDraftRequest&&) = delete;
    MtpDraftRequest& operator=(MtpDraftRequest&&) = delete;

    void validate(int pos, int tok, const Bf16* hidden) const;
    bool prepare_mapped_score(cudaStream_t stream);
    void embed(int tok, const Bf16* hidden, cudaStream_t stream, const Bf16* feat = nullptr);
    void append(int pos, bool score, const MropePosition* mrope, int rot, cudaStream_t stream);

    const Bf16* enqueue(int position, int shifted_token, const Bf16* hidden, bool score,
                        cudaStream_t stream, const ConstraintWorkspace* scratch = nullptr,
                        const ConstraintCandidates* allowed = nullptr,
                        const MropePosition* mrope = nullptr, int rotary_position = -1,
                        const Bf16* feature = nullptr);
    static void enqueue_wave(MtpDraftInput* rows, int count, bool score, cudaStream_t stream);
    static bool prepare_depth(MtpDraftRequest& lane, DraftDepthScratch& scratch,
                              std::uint8_t* activation, bool tensor_parallel, cudaStream_t stream);
    static void enqueue_depth(MtpDraftInput* rows, int count, const DraftDepthScratch& scratch,
                              cudaStream_t stream);
    static void repair_wave(const DraftRepairs* repairs, int count, Bf16* packed,
                            cudaStream_t stream, bool exact = false);
    static void enqueue_tp(MtpDraftInput* const (&rows)[2], int count, bool score,
                           const cudaStream_t (&streams)[2], const TpPartials (&partials)[2],
                           std::uint8_t* const (&packed)[2], TensorParallel& group,
                           const ConstraintWorkspace* scratch = nullptr,
                           const ConstraintCandidates* const* allowed = nullptr);
    static void enqueue_tp_repair_flat(MtpDraftInput* const (&rows)[2], int count,
                                       const cudaStream_t (&streams)[2],
                                       const TpPartials (&partials)[2],
                                       std::uint8_t* const (&packed)[2]);
    static void seed_tp(MtpDraftInput primary, MtpDraftInput peer, TensorParallel& group,
                        cudaStream_t stream, cudaStream_t peer_stream);

    void seed_prefill(int position, const int* shifted_tokens, const Bf16* hidden,
                      const Bf16* residual, const Bf16* final_norm,
                      const PrefillProjections& projections, MtpPrefillBuffers buffers,
                      const MediaPrefill* media = nullptr);
    static void seed_prefill_tp(MtpDraftRequest& primary, MtpDraftRequest& peer, int position,
                                const int* shifted_tokens, const Bf16* (&hidden)[2],
                                const Bf16* (&residual)[2], const Bf16* (&final_norm)[2],
                                const PrefillProjections (&projections)[2],
                                MtpPrefillBuffers (&buffers)[2], TensorParallel& group);

    int read_token() const;
    bool retry_invalid_int8(cudaStream_t stream);
    void rewind(int valid_tokens);

    std::shared_ptr<const MtpDraftWeights> weights;
    PrefixPages resident_pages;
    mutable QwenAllocations memory;
    DraftWork work{};
    int capacity;
    Mxfp8KvCache cache{};
    Mxfp8PageTable pages{};
    int prefix = 0;
    bool scored = false;
    bool constrained_score = false;
    bool int8_score = false;
    bool retried_score = false;
    bool mapped_score = false;
    TextLogitCandidate* device_score = nullptr;
    TextLogitCandidate retry_winner{};
    bool failed = false;
};

void check_draft(cudaError_t direct, const char* op);
void interleave_draft_fc(const Bf16* gathered, Bf16* out, int rows, cudaStream_t stream);
void project_draft_scores(MtpDraftRequest* const* batch, int count, bool int8, cudaStream_t stream,
                          int offset = 0);
void select_draft_single(MtpDraftRequest& st, cudaStream_t stream,
                         const ConstraintWorkspace* scratch, const ConstraintCandidates* allowed);
void select_draft_wave(MtpDraftRequest* const* batch, int count, cudaStream_t stream,
                       bool tp = false, bool int8 = false);

using PrefillRows = std::array<int, decoder_batch_max_lanes>;
using Selection = std::array<bool, decoder_batch_max_lanes>;
using Steps = std::array<DecoderBatchStep, decoder_batch_max_lanes>;
static_assert(decoder_batch_max_lanes <= prefill_chunk_rows);
static_assert(prefill_chunk_rows == mxfp8_page_size);

struct Lane {
    std::unique_ptr<Request> request;
    std::vector<int> prompt;
    DecoderOptions options;
    int prompt_size = 0;
    std::array<int, text_gdn_max_prefill_checkpoints> prefill_endpoints{};
    int prefill_endpoint_count = -1;
    int resident_target_end = 0;
    int resident_draft_end = 0;
    bool resident_prefix = false;
    RequestProgress progress{};
    std::unique_ptr<MtpDraftRequest> draft;
    std::unique_ptr<TargetVerification> verification;
    std::unique_ptr<Request> peer_request;
    std::unique_ptr<MtpDraftRequest> peer_draft;
    std::unique_ptr<TargetVerification> peer_verification;
    std::optional<SamplingParameters> sampling;
    std::optional<MtpConstraintRound> constraint_round;
    bool restored_prompt = false;
    std::shared_ptr<const MultimodalInput> media;
    DecoderPromptLogprobs prompt_logprobs;
    MediaPrefill media_prefill{};
    std::array<std::size_t, 2> resident_bytes{};

    int remaining_prompt() const;
    int remaining_output() const;
    int capacity() const;
    int proposals() const;
    void finish_round(MtpRound& round, DecoderBatchStep& result, cudaStream_t stream,
                      const MtpRound::Cancel& cancel, MtpDraftInput* repair);
};

struct BatchStorage {
    BatchStorage(int device, std::shared_ptr<const Allocations> memory, bool resident);
    std::shared_ptr<const Allocations> weights;
    RequestBlockCache retired;
    std::optional<RequestBlockCache> peer_retired;
    std::array<std::optional<Lane>, decoder_batch_max_lanes> slots;
    std::array<int, decoder_batch_max_lanes> native_priority{};
    DecodeGraphs decode_graphs;
    std::optional<VerificationGraph> verification_graph;
    std::shared_ptr<const TcVocabScratch> tc_vocab;
    std::shared_ptr<TextLogitCandidate> verification_winners;
};

std::size_t request_bytes(const BatchStorage& storage);
}

namespace sglang {

struct DecoderBatch::State {
    State(const Decoder::Model& owner, DecoderBatchOptions opts,
          Decoder::TpRuntime* parallel = nullptr);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    struct PrefillCheckpointBatch {
        std::array<decoder::PrefillCheckpointList, decoder_batch_max_lanes> local;
        std::array<decoder::PrefillCheckpointList, decoder_batch_max_lanes> peer;
        std::array<int, decoder_batch_max_lanes> counts{};
        std::array<int, decoder_batch_max_lanes> retained{};
    };

    decoder::Steps advance(const decoder::Selection& requested, std::span<const int> priority,
                           bool chunked, DecoderBatchStepStats* stats);
    void ensure_verification(int slot, decoder::Lane& lane, int prefix, cudaStream_t stream,
                             int rows) const;
    bool sync_peer_stream() const noexcept;
    bool tp_propose(decoder::MtpRound* rounds, decoder::MtpRound* peer_rounds, int count,
                    cudaStream_t stream) const;
    void tp_repair(const decoder::MtpRound* rounds, const decoder::DraftRepairs* repairs,
                   const decoder::MtpRound* peer_rounds, int count, cudaStream_t stream) const;
    void tp_seed_draft(decoder::Lane& lane, int position, int token, cudaStream_t stream) const;
    void retire(std::optional<decoder::Lane>& lane, bool pub_gen = false) const;
    void plan_prefill_checkpoints(decoder::Lane& lane);
    PrefillCheckpointBatch prepare_prefill_checkpoints(decoder::PrefillRows& rows);
    void publish_resident_prefill(const decoder::PrefillRows& rows,
                                  PrefillCheckpointBatch& entries);
    void drain(const char* operation, std::optional<decoder::Lane>* lane = nullptr);
    void fail_step(bool recoverable);
    void require_ready();
    void disable(bool retain_unfenced_slots = false) noexcept;

    const Decoder::Model& model;
    const DecoderBatchOptions options;
    decoder::KvResidencyPolicy residency;
    std::optional<decoder::KvResidencyPolicy> peer_residency;
    std::unique_ptr<decoder::PrefixResidency> prefix_pool;
    std::optional<bool> checkpoint_loans;
    std::shared_ptr<decoder::BatchStorage> storage;
    decoder::Allocations execution;
    Decoder::TpRuntime* tp = nullptr;
    std::uint8_t* wide_mtp_activation = nullptr;
    decoder::DraftDepthScratch draft_depth;
    DecoderPrefixCacheStats prefix_stats;
    int wide_mtp_capacity = 0;
    int wide_mtp_limit = 0;
    std::byte* sampling_workspace = nullptr;
    std::byte* logprob_workspace = nullptr;
    decoder::GeneratedLogprobReadback* logprob_readback = nullptr;
    decoder::ConstraintWorkspace constraint_workspace;
    decoder::AdjustedLogitsWorkspace adjusted_workspace;
    bool failed = false;
    decoder::MtpRound::Cancel no_cancel;
};

void collect_label_score(const std::vector<__nv_bfloat16>& logits, const std::vector<int>& labels,
                         DecoderBatchStep& step);
}
