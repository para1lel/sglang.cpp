#pragma once

#include "sglang/runtime/execution/decoder_tp.h"
#include "sglang/decoder_internal.h"
#include "sglang/decoder_batch.h"
#include "sglang/text/decoder_batch_plan.h"
#include "sglang/text/label_logprobs.h"
#include "sglang/decoder_mtp.h"
#include "sglang/decoder_verify.h"
#include "sglang/decoder_prefill.h"
#include "sglang/runtime/model/decoder_batch_lane.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/text/mtp/draft_depth.h"
#include "sglang/text/mtp/tc_vocab.h"
#include "sglang/mxfp8_gqa.h"
#include "sglang/decoder_sampling.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include <cstdlib>
#include <array>
#include <memory>
#include <optional>
#include <span>

namespace sglang {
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

StepPlan plan_step(const BatchStorage& storage, std::span<const bool> selected,
                   std::span<const int> priority, int budget, bool chunked, WideMtpCandidates* wide,
                   bool tensor_parallel);

}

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

    struct PrefillCheckpointBatch;

    struct StepLanes {
        std::array<ForwardLane, decoder_batch_max_lanes> work;
        std::array<ForwardLane, decoder_batch_max_lanes> single_prefill;
        std::array<ForwardLane, decoder_batch_max_lanes> peer_work;
        std::array<ForwardLane, decoder_batch_max_lanes> peer_single;
        std::array<Request*, decoder_batch_max_lanes> scoring{};
        std::array<int, decoder_batch_max_lanes> packed_slots{};
        PrefillRows speculative{};
        int count = 0;
        int single_count = 0;
        bool contains_mtp = false;
    };

    struct LaneStepRows {
        int prefill = 0;
        int decode = 0;
    };

    struct SpeculativeWave {
        std::array<MtpRound, max_wide_mtp_lanes> rounds;
        std::array<MtpRound, max_wide_mtp_lanes> peer_rounds;
        std::array<int, max_wide_mtp_lanes> slots{};
        int count = 0;
        bool joined_replay = false;
        bool joined_sampled = false;
        bool depth_scoring = false;
    };

    void rotate_native_priority(int slot);
    Steps advance(const Selection& requested, std::span<const int> priority, bool chunked,
                  DecoderBatchStepStats* stats);
    Selection prepare_step_selection(const Selection& requested);
    void submit(const Selection& selected, const PrefillRows& decode, Steps& results,
                DecoderBatchStepStats& stats, bool& contains_mtp, const WideMtpGroups& wide_groups);
    void collect_step_lanes(const Selection& selected, const PrefillRows& decode,
                            const DecoderBatchStepStats& stats, Steps& results, StepLanes& lanes);
    void collect_step_lane(Lane& lane, int slot, LaneStepRows rows, DecoderBatchStep& result,
                           StepLanes& lanes) const;
    void prepare_step_prefill(Lane& lane, cudaStream_t stream) const;
    void append_step_decode(Lane& lane, int slot, StepLanes& lanes) const;
    void dispatch_step_lanes(StepLanes& lanes, int max_rows, Steps& results,
                             DecoderBatchStepStats& stats, const WideMtpGroups& wide_groups,
                             const PrefillCheckpointBatch& checkpoints);
    bool score_step_lanes(const StepLanes& lanes, const DecodeRun& run, const Steps& results,
                          DecoderBatchStepStats& stats);
    void commit_step_lane(std::optional<Lane>& active, DecoderBatchStep& result, int rows);
    void prefill(const PrefillRows& rows, DecoderBatchStepStats& stats,
                 const PrefillCheckpointBatch& checkpoints);
    void retire(std::optional<Lane>& lane, bool publish_generated_pages = false) const;
    void finish_lane(std::optional<Lane>& lane, DecoderBatchStep& result) const;
    void plan_prefill_checkpoints(Lane& lane);
    void configure_checkpoint_loans(const Lane& lane);
    ResidentPrefixRead prepare_resident_read(const Lane& lane) const;
    void apply_resident_read(Lane& lane, const ResidentPrefixRead& hit);
    void restore_resident_checkpoint(Lane& lane, const PrefixSnapshots& snapshots) const;
    void publish_resident_pages(Lane& lane, int target_rows, int draft_rows,
                                bool include_tail) const;
    void publish_resident_decode_pages(Lane& lane) const;
    struct PrefillCheckpointBatch {
        std::array<PrefillCheckpointList, decoder_batch_max_lanes> local;
        std::array<PrefillCheckpointList, decoder_batch_max_lanes> peer;
        std::array<int, decoder_batch_max_lanes> counts{};
        std::array<int, decoder_batch_max_lanes> retained{};
    };
    void publish_resident_prefill(const PrefillRows& rows, PrefillCheckpointBatch& entries);
    PrefillCheckpointBatch prepare_prefill_checkpoints(PrefillRows& rows);
    void prepare_lane_checkpoints(const Lane& lane, int slot, PrefillCheckpointBatch& batch,
                                  int& rows);
    void finish_restore(Lane& lane, int restored);
    void score(int slot, Lane& lane, Workspace& work, bool logits_ready, bool decode);
    void speculate_group(const PrefillRows& verification_rows, int& next_slot, Steps& results,
                         DecoderBatchStepStats& stats, const WideMtpGroups& wide_groups);
    int speculative_commit_width(int width, bool depth_scoring) const;
    void verify_speculative_wave(SpeculativeWave& wave, Steps& results,
                                 DecoderBatchStepStats& stats, const MtpRound::Cancel& cancel);
    bool verify_wave_packet(SpeculativeWave& wave, int first, int size, std::uint8_t* activation,
                            DecoderBatchStepStats& stats);
    void commit_verification(MtpRound* rounds, const int* slots, MtpRound* peer_rounds, int size,
                             Steps& results, DecoderBatchStepStats& stats, cudaStream_t stream,
                             const MtpRound::Cancel& cancel);
    void repair_verification_group(const DraftRepairs* repairs, int count,
                                   cudaStream_t stream) const;
    int collect_rounds(const PrefillRows& verification_rows, int& next_slot,
                       std::array<MtpRound, max_wide_mtp_lanes>& rounds,
                       std::array<int, max_wide_mtp_lanes>& slots,
                       std::array<MtpRound, max_wide_mtp_lanes>& peer_rounds,
                       const WideMtpGroups& wide_groups);
    bool prepare_wide_mtp(int lanes);
    WideMtpGroups prepare_wide_groups(const PrefillRows& decode,
                                      const WideMtpCandidates& candidates, bool& contains_mtp);
    void collect_scores(const std::array<Request*, decoder_batch_max_lanes>& scoring,
                        Steps& results);
    std::array<std::size_t, 2> reserve(int prompt, DecoderOptions& request,
                                       std::size_t extra_bytes) const;
    RequestBlockCache* request_cache();
    RequestBlockCache* peer_request_cache(const Lane& lane);
    void validate_admission(DecoderOptions& options, const std::vector<int>& prompt,
                            bool multimodal) const;
    void prepare_admission(Lane& lane, int slot);
    [[noreturn]] void fail_admission(const CudaError& error, std::optional<Lane>& lane);
    void initialize(Lane& lane, int slot, ResidentPrefixRead& reuse);
    void initialize_request_workspace(Lane& lane, int slot);
    void drain(const char* operation, std::optional<Lane>* lane = nullptr);
    void fail_step(bool recoverable);
    std::optional<Lane>& slot_at(int slot);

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
    SerialOutput* output = nullptr;
    MtpRound::Cancel no_cancel;
    const MtpRound::Cancel& cancel_probe() const;
    bool cancelled() const;
};

}
