#pragma once

#include "sglang/decoder_internal.h"
#include "sglang/text/prefill_attn_sm100.h"

#include <array>
#include <functional>
#include <memory>

namespace sglang::decoder {

inline constexpr int batch_prefill_tile_rows = 1024;
inline constexpr int min_partial_prefill_rows = 256;

class DeviceArena;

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

class PrefixPrefillSnapshot;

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
    const std::function<void(int)>* checkpoint = nullptr;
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
                     PrefillStagingPlan staging = PrefillStagingPlan());
    ~PrefillWorkspace();
    PrefillWorkspace(const PrefillWorkspace&) = delete;
    PrefillWorkspace& operator=(const PrefillWorkspace&) = delete;
    PrefillWorkspace(PrefillWorkspace&&) = delete;
    PrefillWorkspace& operator=(PrefillWorkspace&&) = delete;

    std::size_t bytes() const;
    void close();

    cudaStream_t stream() const;
    int capacity() const;
    void* data() const;
    PairedPrefillScratch long_gqa_staging() const;
    bool resident_gqa_staging() const;

  private:
    friend class PrefillPeerNorm;
    bool allow_peer_access(int peer_device);
    cudaError_t release() noexcept;

    cudaStream_t stream_;
    int capacity_;
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
    PairedPrefillScratch staging_{};
    cudaError_t release_status_ = cudaSuccess;
    std::shared_ptr<DeviceArena> arena_;
    bool resident_staging_ = false;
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
                 bool full_causal, RmsQuantizeLaunch launch) const;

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

struct PrefillTileSpan {
    int offset = 0;
    int rows = batch_prefill_tile_rows;
};

PrefillGrant prefill_tile(PrefillGrant grant, PrefillTileSpan span);

bool try_prefill_projection_groups(const DecoderModel& model, const PrefillGrant* grants, int count,
                                   cudaStream_t stream, DecoderBatchStepStats& stats);

}
