#pragma once

#include "sglang/checkpoint.h"
#include "sglang/decoder.h"
#include "sglang/decoder_constraint.h"
#include "sglang/decoder_cuda.cuh"
#include "sglang/decoder_sampling.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/model/qwen_layers.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/text/gdn/replay_ssm.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sglang::decoder {

struct TransferBuffers {
    std::unique_ptr<Checkpoint> checkpoint;
    std::vector<std::int32_t> logical_pages;
    int winner = -1;
    std::vector<Bf16> logits;
    std::vector<float> adjusted_logits;
    std::vector<DecoderLogit> repetition_logits;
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
    explicit Workspace(Allocations& allocations, Bf16* verification_attention = nullptr,
                       TextLogitCandidate* verification_winner = nullptr);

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
void allocate_gdn(Allocations& memory, GdnBank& states,
                  std::size_t history_elements = gdn_history_elements,
                  std::size_t state_elements = gdn_state_elements);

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

void select_constrained(LogitSelection work, const ConstraintWorkspace& scratch,
                        ConstraintCandidates allowed, const SamplingParameters* sampling,
                        int position, void* sampling_workspace, cudaStream_t stream);

void select_constrained(const Workspace& work, const ConstraintWorkspace& scratch,
                        const ConstraintCursor& cursor, const SamplingParameters* sampling,
                        int position, void* sampling_workspace, cudaStream_t stream);

struct RequestKvStorage {
    int limit = 0;
    int heads = mxfp8_kv_heads;
    const PrefixSlab* slab = nullptr;
    int rank = 0;
    PrefixPages pages;
    const ResidentPrefixRead* reuse = nullptr;
};

struct Request {
    struct StorageOptions {
        int capacity;
        bool reusable;
        int kv_limit;
    };

    explicit Request(int device, bool reusable = false, RequestBlockCache* cache = nullptr);
    Request(int device, StorageOptions storage, std::shared_ptr<const void> owners);

    void initialize(int capacity, cudaStream_t stream, int kv_limit = 0);
    void initialize(int capacity, cudaStream_t stream, RequestKvStorage storage);
    void grow_kv(int positions, int written, cudaStream_t stream);
    void initialize_kv(int capacity, cudaStream_t stream, RequestKvStorage storage);
    void reset(cudaStream_t stream);
    void reset();
    void reset_gdn_replay(cudaStream_t stream);
    void materialize_gdn(cudaStream_t stream);
    void prepare_minimum_stops(const DecoderOptions& options, cudaStream_t stream);
    void prepare_logit_adjustments(const DecoderOptions& options, cudaStream_t stream);

    std::vector<std::uint32_t> minimum_stop_upload;
    PrefixPages shared_prefix_pages;
    QwenAllocations memory;
    Workspace work;
    int* decode_position;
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

inline constexpr int singleton_score_min_visible = 32768;
inline constexpr int singleton_score_max_visible = 36864;
static_assert(singleton_score_max_visible % mxfp8_page_size == 0 &&
              singleton_score_max_visible <= text_attention_max_tokens);

}
