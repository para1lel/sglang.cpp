#pragma once

#include "sglang/decoder_prefill.h"
#include "sglang/prefill_fp8.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>

namespace sglang::decoder::prefill_detail {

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
    void validate() const;
    int attention_width() const;
    bool is_local_gdn() const;
    GqaGeometry gqa_geometry() const;
    std::size_t gdn_workspace_bytes(int rows) const;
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
    PairedPrefillScratch gqa_scratch() const;
    TileBuffers attention_segment(int offset) const;
};

struct PrefillGqaStaging {
    PairedPrefillScratch scratch{};
    bool resident = false;
};

struct Chunk : PrefillProjections {
    TileBuffers work;
    int position = 0;
    const MropePosition* mrope = nullptr;
    int cached_gqa_tokens = 0;
    PrefillGqaStaging long_staging{};

    Chunk(PrefillProjections projections, const TileBuffers& buffers, int position = 0,
          const MropePosition* mrope = nullptr, int cached_gqa_tokens = 0,
          PrefillGqaStaging staging = PrefillGqaStaging{});

    bool project_packed(TextFp8ActivationView input,
                        std::initializer_list<PrefillFp8Projection> projections) const;
    void seed_draft(MtpDraftRequest& draft, const int* shifted_tokens, int seed_rows,
                    const Bf16* final_norm, bool wmma, const MediaPrefill* media) const;
    void gdn_input(const GdnLayer& layer) const;
    void gdn_recur(const GdnLayer& layer, TextGdnState state, int bank, TextFp8Activation quantized,
                   TextGdnPrefillCheckpoints checkpoints) const;
    void gdn_attention(const GdnLayer& layer, TextGdnState state, int bank,
                       TextGdnPrefillCheckpoints checkpoints) const;
    void gqa_input(const GqaLayer& layer, bool reuse_all = false) const;
    void gqa_append(const GqaLayer& layer, Mxfp8KvCache cache, Mxfp8PageTable pages) const;
    void gqa_gate() const;
    void gqa_read(Mxfp8KvCache cache, Mxfp8PageTable pages, PairedPrefillScratch scratch) const;
    void gqa_attention(const GqaLayer& layer, Mxfp8KvCache cache, Mxfp8PageTable pages,
                       PairedPrefillScratch scratch, bool postgate = true) const;
    void project_scaled(Fp8Weight weight, TextFp8ActivationView input, Bf16* output,
                        bool eligible) const;
    void mlp(const Layer& layer) const;
    void normalize(const Bf16* branch, Bf16* residual, const Bf16* weight,
                   bool full_group_prefill = false) const;
    void normalize_tp(const Bf16* branch, Bf16* residual, const Bf16* weight,
                      bool full_group_prefill, bool save_normalized) const;
};

struct GdnPrefillCheckpoints {
    GdnPrefillCheckpoints();
    GdnPrefillCheckpoints(const PrefillGrant& grant, int bank);
    TextGdnPrefillCheckpoints view() const;
    std::array<TextGdnPrefillCheckpoint, text_gdn_max_prefill_checkpoints> items{};
    int count = 0;
};

using PrefillPartners = std::array<int, staged_prefill_batch_size>;

PrefillGqaStaging select_gqa_staging(const PrefillWorkspace& target,
                                     const PrefillWorkspace* peer = nullptr);
void gather_embeddings(const Bf16* embedding, const int* tokens, int rows, Bf16* residual,
                       cudaStream_t stream);
void stage_prefill_row(const Request& request, const TileBuffers& work, int row,
                       cudaStream_t stream);
void seed_ranked_prefill_draft(const std::array<const DecoderModel*, 2>& models,
                               const std::array<const PrefillGrant*, 2>& grants,
                               const std::array<const Chunk*, 2>& chunks, int offset,
                               TensorParallel& group);
void seed_scalar_prefill_draft_tp(const DecoderModel& model, const DecoderModel& peer,
                                  const PrefillGrant& grant, const PrefillGrant& peer_grant,
                                  cudaStream_t stream, cudaStream_t peer_stream,
                                  TensorParallel& group);
PrefillCheckpoints prefill_checkpoints(const PrefillGrant& grant);
void capture_prefill_checkpoints(const PrefillGrant& grant, const TileBuffers* work, int offset,
                                 cudaStream_t stream);
void capture_prefill_scores(const DecoderModel& model, const PrefillGrant& grant,
                            const TileBuffers* buffers, int offset, cudaStream_t stream);
Chunk prefill_attention_segment(const Chunk& chunk, const PrefillGrant& grant, int offset);
bool wants_resident_gqa_staging(int cached_tokens, int position, int rows,
                                bool allow_short_tail = false);
void prefill_group_gdn(const Chunk& chunk, const GdnLayer& layer, int bank,
                       std::span<const PrefillGrant> grants, int offset);
bool is_full_partial_prefill_group(const PrefillGrant* grants, PrefillGroup group);
void prefill_partial_gdn(const Chunk& chunk, const GdnLayer& layer, int bank,
                         const PrefillGrant* grants, int count, bool grouped);
void prefill_serial_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                        std::span<const PrefillGrant> grants, int serial_capacity, bool causal,
                        bool postgate);
void prefill_group_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                       std::span<const PrefillGrant> grants, int offset, bool staged_batch = false);
std::optional<PrefillPartners> mixed_prefill_partners(const PrefillGrant* grants, int count);
void prefill_mixed_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                       const PrefillGrant* grants, int count, const PrefillPartners& partners);
bool can_batch_staged_gqa(const PrefillGrant* grants, int count);
}
