#pragma once

#include "sglang/decoder_batch.h"
#include "sglang/decoder_internal.h"
#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_mtp.h"
#include "sglang/decoder_prefill.h"
#include "sglang/decoder_verify.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/mxfp8_gqa.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/text/mtp/draft_depth.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace sglang {
namespace decoder {

using PrefillRows = std::array<int, decoder_batch_max_lanes>;

struct Lane {
    std::unique_ptr<Request> request;
    std::vector<int> prompt;
    DecoderOptions options;
    int prompt_size = static_cast<int>(prompt.size());
    std::array<int, text_gdn_max_prefill_checkpoints> prefill_endpoints{};
    int prefill_endpoint_count = -1;
    int resident_target_end = 0;
    int resident_draft_end = 0;
    bool resident_prefix = false;
    RequestProgress progress{};
    std::unique_ptr<MtpDraftRequest> draft = nullptr;
    std::unique_ptr<TargetVerification> verification = nullptr;
    std::unique_ptr<Request> peer_request = nullptr;
    std::unique_ptr<MtpDraftRequest> peer_draft = nullptr;
    std::unique_ptr<TargetVerification> peer_verification = nullptr;
    std::optional<SamplingParameters> sampling = std::nullopt;
    std::optional<MtpConstraintRound> constraint_round = std::nullopt;
    bool restored_prompt = false;
    std::shared_ptr<const MultimodalInput> media = nullptr;
    DecoderPromptLogprobs prompt_logprobs;
    MediaPrefill media_prefill{};
    std::array<std::size_t, 2> resident_bytes{};

    int remaining_prompt() const;
    int remaining_output() const;
    int capacity() const;
    int prefill_rows() const;
    int proposals() const;
    ForwardLane input() const;
    void record_decode_input(cudaStream_t stream);
    void finish_round(MtpRound& round, DecoderBatchStep& result, cudaStream_t stream,
                      const MtpRound::Cancel& cancel, MtpDraftInput* repair);
};
}

namespace decoder::batch_detail {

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

using Selection = std::array<bool, decoder_batch_max_lanes>;
using Steps = std::array<DecoderBatchStep, decoder_batch_max_lanes>;
static_assert(decoder_batch_max_lanes <= prefill_chunk_rows);
static_assert(prefill_chunk_rows == mxfp8_page_size);
}

struct DecoderBatch::TpDriver {
    TpDriver(const Decoder::Model& owner, Decoder::TpRuntime& runtime);
    void create_peer_request(decoder::Lane& lane, decoder::RequestBlockCache* retired) const;
    void initialize_peer(decoder::Lane& lane, int cap, int res_lim, const decoder::PrefixSlab* slab,
                         const decoder::ResidentPrefixRead& reuse, const decoder::PrefixSlab* dslab,
                         decoder::RequestBlockCache* dcache) const;
    void grow_peer_kv(decoder::Lane& lane, int positions, int written) const;
    bool sync_peer_stream() const noexcept;
    void drain_peer(const decoder::Lane& lane) const;
    static decoder::ForwardLane mirror_lane(decoder::ForwardLane lane,
                                            decoder::Request* peer_request);
    void forward_decode(decoder::ForwardLane* work, decoder::ForwardLane* peer_work, int count,
                        cudaStream_t stream, bool regular_graph, bool capture,
                        decoder::DecodeRun& run) const;
    void forward_single(decoder::ForwardLane* single, decoder::ForwardLane* peer_single, int count,
                        cudaStream_t stream) const;
    void prefill(const decoder::PrefillGrant* grants, const decoder::PrefillGrant* peer_grants,
                 int count, cudaStream_t stream, DecoderBatchStepStats& stats) const;
    void prepare_peer_verification(decoder::Lane& lane, int prefix, int rows) const;
    static decoder::MtpRound peer_round(const decoder::Lane& lane, int rows);
    bool propose(decoder::MtpRound* rounds, decoder::MtpRound* peer_rounds, int count,
                 cudaStream_t stream, const decoder::ConstraintWorkspace& scratch,
                 const std::function<bool()>& cancel) const;
    void repair(const decoder::MtpRound* rounds, const decoder::DraftRepairs* repairs,
                const decoder::MtpRound* peer_rounds, int count, cudaStream_t stream) const;
    void seed_draft(decoder::Lane& lane, int position, int token, cudaStream_t stream) const;
    bool verify(decoder::MtpRound* rounds, decoder::MtpRound* peer_rounds, int count,
                cudaStream_t stream, decoder::ConstraintWorkspace& constraints,
                std::byte* sampling_ws, std::byte* logprob_ws, const decoder::TcVocabScratch* vocab,
                bool capture) const;
    void commit_peer_round(decoder::Lane& lane, const decoder::MtpRound& round) const;

    const Decoder::Model* model = nullptr;
    Decoder::TpRuntime* tp = nullptr;
};

using namespace decoder;
using namespace decoder::batch_detail;

struct DecoderBatch::State {
    State(const Decoder::Model& owner, DecoderBatchOptions options,
          Decoder::TpRuntime* parallel = nullptr);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    struct PrefillCheckpointBatch {
        std::array<PrefillCheckpointList, decoder_batch_max_lanes> local;
        std::array<PrefillCheckpointList, decoder_batch_max_lanes> peer;
        std::array<int, decoder_batch_max_lanes> counts{};
        std::array<int, decoder_batch_max_lanes> retained{};
    };

    Steps advance(const Selection& requested, std::span<const int> priority, bool chunked,
                  DecoderBatchStepStats* stats);
    void retire(std::optional<Lane>& lane, bool pub_gen = false) const;
    void plan_prefill_checkpoints(Lane& lane);
    PrefillCheckpointBatch prepare_prefill_checkpoints(PrefillRows& rows);
    void publish_resident_prefill(const PrefillRows& rows, PrefillCheckpointBatch& entries);
    void publish_resident_decode_pages(Lane& lane) const;
    void drain(const char* operation, std::optional<Lane>* lane = nullptr);
    void fail_step(bool recoverable);
    void require_ready();
    void disable(bool retain_unfenced_slots = false) noexcept;

    const Decoder::Model& model;
    const DecoderBatchOptions options;
    KvResidencyPolicy residency;
    std::optional<KvResidencyPolicy> peer_residency;
    std::unique_ptr<PrefixResidency> prefix_pool;
    std::optional<bool> checkpoint_loans;
    std::shared_ptr<BatchStorage> storage;
    Allocations execution;
    Decoder::TpRuntime* tp = nullptr;
    std::unique_ptr<TpDriver> tp_driver;
    std::uint8_t* wide_mtp_activation = nullptr;
    DraftDepthScratch draft_depth;
    DecoderPrefixCacheStats prefix_stats;
    int wide_mtp_capacity = 0;
    int wide_mtp_limit = 0;
    std::byte* sampling_workspace = nullptr;
    std::byte* logprob_workspace = nullptr;
    GeneratedLogprobReadback* logprob_readback = nullptr;
    ConstraintWorkspace constraint_workspace;
    AdjustedLogitsWorkspace adjusted_workspace;
    bool failed = false;
    MtpRound::Cancel no_cancel;
};

void collect_label_score(const std::vector<__nv_bfloat16>& logits, const std::vector<int>& labels,
                         DecoderBatchStep& step);
}
