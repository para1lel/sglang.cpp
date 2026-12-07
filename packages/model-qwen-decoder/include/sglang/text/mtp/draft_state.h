#pragma once

#include "sglang/decoder_cuda.cuh"
#include "sglang/decoder_mtp.h"

namespace sglang::decoder {

struct MtpDraftWeights::State {
    State(const std::filesystem::path& dir, int dev, std::shared_ptr<const Allocations> tw,
          const Bf16* emb, Bf16Weight head, WeightSharding sh);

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

    DraftWork(Allocations& mem, WeightSharding sh, int vrows, const Bf16* emb);
    ExactGqaWorkspace scores(GqaGeometry g) const;

    Bf16* staged_embedding;
    Bf16* concatenated;
    Bf16* residual;
    Bf16* normalized;
    Bf16* branch;
    Bf16* q_gate;
    Bf16* keys;
    Bf16* values;
    Bf16* rope_queries;
    Bf16* rope_keys;
    Bf16* attention;
    Bf16* gate;
    Bf16* up;
    float* score_storage;
    Bf16* logits;
    TextFp8Activation activation;
    TextLogitCandidate* argmax_scratch;
    TextLogitCandidate* argmax;
};

struct MtpDraftRequest::State {
    State(std::shared_ptr<const MtpDraftWeights> w, int cap, RequestBlockCache* bc,
          PrefixStorage st);
    void validate(int pos, int tok, const Bf16* hidden) const;
    const MtpDraftWeights::State& model() const;
    DraftAttentionRow attn_row(int pos);
    int score_token() const;
    TextLogitCandidate tp_winner() const;
    bool prepare_mapped_score(cudaStream_t stream);
    void embed(int tok, const Bf16* hidden, cudaStream_t stream, const Bf16* feat = nullptr);
    void append(int pos, bool score, const MropePosition* mrope, int rot, cudaStream_t stream);
    void append_prefill(int first, int n, const MtpPrefillBuffers& b, cudaStream_t stream,
                        const MediaPrefill* media);

    std::shared_ptr<const MtpDraftWeights> weights;
    PrefixPages resident_pages;
    mutable QwenAllocations memory;
    DraftWork work;
    int capacity;
    Mxfp8KvCache cache;
    Mxfp8PageTable pages;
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
void project_draft_scores(MtpDraftRequest::State* const* batch, int count, bool int8,
                          cudaStream_t stream, int offset = 0);
void select_draft_single(MtpDraftRequest::State& st, cudaStream_t stream,
                         const ConstraintWorkspace* scratch, const ConstraintCandidates* allowed);
void select_draft_wave(MtpDraftRequest::State* const* batch, int count, cudaStream_t stream);
void select_draft_tp_wave(MtpDraftRequest::State* const* batch, int count, bool int8,
                          cudaStream_t stream);
}
