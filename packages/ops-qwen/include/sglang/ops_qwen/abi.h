#pragma once

#include "sglang/core/plugin_api.h"
#include "sglang/decoder_cuda.cuh"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/ops/verify_launch.h"
#include "sglang/prefill_fp8.h"
#include "sglang/text/bf16_head_projection.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/gdn/replay_ssm.h"
#include "sglang/text/gdn_local.h"
#include "sglang/text/gqa/gqa_decode_long.cuh"
#include "sglang/text/mtp/draft_depth.h"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/mtp/tc_vocab_launch.h"
#include "sglang/text/prefill_attn_sm100.h"
#include "sglang/text/row_copy.h"
#include "sglang/text/target_fp8.h"
#include "sglang/vision/device.h"

#include <cstddef>
#include <cstdint>

#define SGLANG_OPS_QWEN_CAPABILITY "sglang.ops.qwen"
#define SGLANG_OPS_QWEN_VERSION "1.0.0"
#define SGLANG_OPS_QWEN_ABI_V1 UINT32_C(1)
#define SGLANG_OPS_QWEN_DECLINED (-INT32_C(1))

struct SglangOpsQwenGemmV1 {
    cudaError_t (*fp8_gemv)(const uint8_t* w, const __nv_bfloat16* ws,
                            sglang::TextFp8ActivationView in, int ow, int iw, __nv_bfloat16* o,
                            cudaStream_t s);
    cudaError_t (*fp8_gemm)(const uint8_t* w, const __nv_bfloat16* ws, int ow, int iw,
                            const sglang::TextFp8Projection* p, int n, cudaStream_t s);
    cudaError_t (*fp8_gemv_rows)(const uint8_t* w, const __nv_bfloat16* ws,
                                 sglang::TextFp8ActivationView in, int ow, int iw, int r,
                                 __nv_bfloat16* o, cudaStream_t s);
    int32_t (*try_fp8_gemm_sm100)(const uint8_t* w, const __nv_bfloat16* ws,
                                  sglang::TextFp8ActivationView in, int r, int ow, int iw,
                                  __nv_bfloat16* o, cudaStream_t s, int32_t large, int32_t grp);
    int32_t (*try_prefill_scaled_sm100)(sglang::TextFp8ActivationView in, const uint8_t* w,
                                        const __nv_bfloat16* ws, sglang::PrefillScaledShape sh,
                                        __nv_bfloat16* o, __nv_bfloat16* gs, __nv_bfloat16* us,
                                        cudaStream_t s);
    int32_t (*try_prefill_fp8_packed_sm100)(sglang::TextFp8ActivationView in, int r, int iw,
                                            const sglang::PrefillFp8Projection* p, size_t cnt,
                                            cudaStream_t s, int32_t grp);
    int32_t (*try_target_fp8_tc)(const sglang::TextFp8DecodeTarget* t, int nt, int iw,
                                 const sglang::TextFp8Projection* r, int n, __nv_bfloat16* sc,
                                 cudaStream_t s);
    int32_t (*try_target_fp8_gate_up)(const sglang::TextFp8DecodeTarget* t, int iw,
                                      sglang::TargetFp8GateActivations a, int count,
                                      cudaStream_t s);
    cudaError_t (*bf16_gemv)(const __nv_bfloat16* w, const __nv_bfloat16* in, int ow, int iw,
                             __nv_bfloat16* o, cudaStream_t s);
    cudaError_t (*bf16_gemv_rows)(const __nv_bfloat16* w, const __nv_bfloat16* in, int ow, int iw,
                                  int r, __nv_bfloat16* o, cudaStream_t s);
    cudaError_t (*bf16_seed_fc)(const __nv_bfloat16* w, const __nv_bfloat16* in, int ow, int iw,
                                int r, __nv_bfloat16* o, cudaStream_t s);
    cudaError_t (*bf16_gemm)(const __nv_bfloat16* w, int ow, int iw,
                             const sglang::TextBf16Projection* p, int cnt, cudaStream_t s);
    int32_t (*try_bf16_decode_sm100)(const __nv_bfloat16* w, const __nv_bfloat16* x, int ow, int iw,
                                     int rows, __nv_bfloat16* o, cudaStream_t s);
    cudaError_t (*decode_bf16_lm_head)(const __nv_bfloat16* w, const __nv_bfloat16* in, int r,
                                       int d, __nv_bfloat16* o, cudaStream_t s);
    cudaError_t (*decode_bf16_lm_head_batch)(const __nv_bfloat16* w, int r, int d,
                                             const sglang::TextBf16Projection* p, cudaStream_t s);
    int32_t (*project_bf16_head)(const __nv_bfloat16* w, int ow, int iw,
                                 const sglang::Bf16HeadRow* r, int n, __nv_bfloat16* packed,
                                 __nv_bfloat16* logits, cudaStream_t s);
    int32_t (*project_bf16_head_wide)(const __nv_bfloat16* w, int ow, int iw,
                                      const sglang::Bf16HeadRow* r, int n, __nv_bfloat16* packed,
                                      cudaStream_t s);
    cudaError_t (*decode_bf16_gdn_gates)(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                         const __nv_bfloat16* in, int r, int w, __nv_bfloat16* ob,
                                         __nv_bfloat16* oa, cudaStream_t s);
    cudaError_t (*decode_bf16_gdn_gates_local)(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                               const __nv_bfloat16* in, int r, int w,
                                               __nv_bfloat16* ob, __nv_bfloat16* oa,
                                               cudaStream_t s);
    int32_t (*try_verify_bf16_gdn_gates)(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                         const sglang::decoder::VerifyGdnGateRow* r, int n,
                                         cudaStream_t s);
    int32_t (*try_verify_bf16_gdn_gates_local)(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                               const sglang::decoder::VerifyGdnGateRow* r, int n,
                                               cudaStream_t s);
    int32_t (*try_prefill_bf16_gdn_gates)(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                          const __nv_bfloat16* in, int r, __nv_bfloat16* ob,
                                          __nv_bfloat16* oa, cudaStream_t s);
    int32_t (*try_prefill_bf16_gdn_gates_local)(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                                const __nv_bfloat16* in, int r, __nv_bfloat16* ob,
                                                __nv_bfloat16* oa, cudaStream_t s);
    int32_t (*try_prefill_bf16_gdn_gates_sm100)(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                                const __nv_bfloat16* in, int rows,
                                                __nv_bfloat16* ob, __nv_bfloat16* oa, void* sc,
                                                size_t sb, cudaStream_t s);
    int32_t (*try_prefill_bf16_gdn_gates_sm100_local)(const __nv_bfloat16* wb,
                                                      const __nv_bfloat16* wa,
                                                      const __nv_bfloat16* in, int rows,
                                                      __nv_bfloat16* ob, __nv_bfloat16* oa,
                                                      void* sc, size_t sb, cudaStream_t s);
    cudaError_t (*mtp_seed_project_kv)(const sglang::decoder::Fp8Weight* k,
                                       const sglang::decoder::Fp8Weight* v,
                                       sglang::TextFp8ActivationView in, int rows,
                                       __nv_bfloat16* keys, __nv_bfloat16* vals, cudaStream_t s);
    cudaError_t (*draft_stream_prepare)();
    cudaError_t (*draft_stream_project_fc)(const __nv_bfloat16* weight,
                                           const sglang::TextBf16Projection* rows, int n,
                                           cudaStream_t s);
    cudaError_t (*draft_stream_project_kv)(const uint8_t* key, const __nv_bfloat16* ks,
                                           const uint8_t* value, const __nv_bfloat16* vs,
                                           const sglang::TextFp8Projection* rows, int n,
                                           cudaStream_t s);
    int32_t (*prepare_launch)(cudaStream_t s, sglang::decode_proj::LaunchTarget* tgt);
    int32_t (*prepare_bf16_single_split)(const sglang::decode_proj::LaunchTarget* tgt, int rbs,
                                         int chunks);
    CUresult (*encode_map)(const sglang::decode_proj::LaunchTarget* tgt, CUtensorMap* m,
                           const void* d, CUtensorMapDataType t, int eb, int rows, int w, int br);
    int32_t (*aligned16)(const void* p);
};

struct SglangOpsQwenGqaV1 {
    int32_t (*geometry_valid)(sglang::GqaGeometry g);
    int32_t (*geometry_matches)(sglang::GqaGeometry g, const sglang::Mxfp8KvCache* c);
    int (*query_heads)(int kv_heads);
    size_t (*payload_bytes_per_page)(int kv_heads);
    size_t (*scale_bytes_per_page)(int kv_heads);
    int32_t (*cache_covers)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p, int64_t tok);
    int32_t (*wants_long_serial_staging)(int pos, int rows);
    int32_t (*target_split_position)(int pos, int end);
    int32_t (*short_verify_supported)(const sglang::decoder::PagedDecodeLane* l, int n);
    sglang::gqa_decode::SplitVariant (*split_variant)(const sglang::decoder::PagedDecodeLane* l,
                                                      int count, int end, int32_t reuse);
    sglang::gqa_decode::LongDecodeShape (*long_decode_shape)(const sglang::gqa_decode::LongBatch* b,
                                                             int reqs);
    cudaError_t (*long_decode_status)(cudaError_t s);
    sglang::decoder::PagedDecodeLane (*long_request_lane)(const sglang::gqa_decode::LongRequest* r,
                                                          int row);
    int32_t (*supports_eager_wide_split)(int pos);
    int32_t (*valid_buffers)(const sglang::decoder::PagedDecodeBuffers* b);
    int32_t (*readable)(const sglang::decoder::PagedDecodeLane* l);
    int32_t (*tensor_aligned)(const sglang::decoder::PagedDecodeLane* l);
    int (*split_count)(int pos);
    cudaError_t (*preprocess)(int fp, int n, const __nv_bfloat16* qg, const __nv_bfloat16* k,
                              const __nv_bfloat16* qn, const __nv_bfloat16* kn, __nv_bfloat16* rq,
                              __nv_bfloat16* rk, cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*preprocess_keys)(int fp, int n, const __nv_bfloat16* k, const __nv_bfloat16* kn,
                                   __nv_bfloat16* rk, cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*postgate)(int n, const __nv_bfloat16* qg, const __nv_bfloat16* a,
                            __nv_bfloat16* o, cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*decode_preprocess)(const int* pos, const __nv_bfloat16* qg,
                                     const __nv_bfloat16* k, const __nv_bfloat16* qn,
                                     const __nv_bfloat16* kn, __nv_bfloat16* rq, __nv_bfloat16* rk,
                                     cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*mrope_preprocess)(const sglang::MropePosition* ps, int rows,
                                    const __nv_bfloat16* qg, const __nv_bfloat16* k,
                                    const __nv_bfloat16* qn, const __nv_bfloat16* kn,
                                    __nv_bfloat16* rq, __nv_bfloat16* rk, cudaStream_t s,
                                    sglang::GqaGeometry g);
    cudaError_t (*mrope_preprocess_keys)(const sglang::MropePosition* ps, int rows,
                                         const __nv_bfloat16* k, const __nv_bfloat16* kn,
                                         __nv_bfloat16* rk, cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*prefill_queries)(int pos, const sglang::MropePosition* ps, int rows,
                                   const __nv_bfloat16* qg, const __nv_bfloat16* nm,
                                   __nv_bfloat16* q, cudaStream_t s, sglang::GqaGeometry g);
    int32_t (*try_prefill_postgate_quantize)(int rows, const __nv_bfloat16* qg,
                                             const __nv_bfloat16* a, sglang::TextFp8Activation act,
                                             cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*kv_append)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p, int fp, int n,
                             const __nv_bfloat16* k, const __nv_bfloat16* v, cudaStream_t s,
                             sglang::GqaGeometry g);
    cudaError_t (*decode_kv_append)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p,
                                    const int* pos, const __nv_bfloat16* k, const __nv_bfloat16* v,
                                    cudaStream_t s);
    cudaError_t (*decode_kv_append_bound)(const sglang::Mxfp8KvCache* c,
                                          const sglang::Mxfp8PageTable* p, const int* pos,
                                          const __nv_bfloat16* k, const __nv_bfloat16* v,
                                          cudaStream_t s);
    cudaError_t (*attention)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p, int vt, int fqp,
                             int qn, const __nv_bfloat16* q, __nv_bfloat16* o, cudaStream_t s,
                             sglang::GqaGeometry g);
    int32_t (*try_chunked_ordered)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p, int pos,
                                   const __nv_bfloat16* q, __nv_bfloat16* o,
                                   sglang::decoder::ExactGqaWorkspace ws, cudaStream_t s);
    cudaError_t (*vector_decode)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p, int pos,
                                 const __nv_bfloat16* q, __nv_bfloat16* o,
                                 sglang::decoder::ExactGqaWorkspace ws, cudaStream_t s);
    cudaError_t (*vector_decode_ptr)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p,
                                     const int* pos, const __nv_bfloat16* q, __nv_bfloat16* o,
                                     sglang::decoder::ExactGqaWorkspace ws, cudaStream_t s);
    cudaError_t (*vector_decode_bound)(const sglang::Mxfp8KvCache* c,
                                       const sglang::Mxfp8PageTable* p, const int* pos,
                                       const __nv_bfloat16* q, __nv_bfloat16* o,
                                       const sglang::decoder::ExactGqaWorkspace* ws,
                                       cudaStream_t s);
    cudaError_t (*mtp_attention_batch)(const sglang::decoder::DraftAttentionRow* r, int n,
                                       cudaStream_t s);
    cudaError_t (*read_short_graph)(const sglang::decoder::PagedDecodeLane* r, const int* i,
                                    int rows, int qh, cudaStream_t s);
    cudaError_t (*short_verify)(const sglang::decoder::PagedDecodeLane* l, int n, cudaStream_t s);
    cudaError_t (*short_verify_shared)(const sglang::decoder::PagedDecodeLane* l,
                                       const void* const* r, int n, cudaStream_t s);
    cudaError_t (*short_verify_shared_indexed)(const sglang::decoder::PagedDecodeLane* dl,
                                               const int* i, const void* const* r, int n,
                                               sglang::GqaGeometry g, cudaStream_t s);
    cudaError_t (*target_short_split)(const sglang::decoder::PagedDecodeLane* l, int n,
                                      cudaStream_t s);
    cudaError_t (*target_short_split_bound)(const sglang::decoder::BoundPagedDecodeLane* l, int n,
                                            int kvh, cudaStream_t s);
    cudaError_t (*target_split_lane)(sglang::decoder::PagedDecodeLane l, cudaStream_t s, int end);
    cudaError_t (*target_split_bound_lane)(sglang::decoder::BoundPagedDecodeLane l, cudaStream_t s,
                                           int end);
    cudaError_t (*target_split_lanes)(const sglang::decoder::PagedDecodeLane* l, int n, int end,
                                      cudaStream_t s);
    cudaError_t (*target_split_bound_lanes)(const sglang::decoder::BoundPagedDecodeLane* l, int n,
                                            int end, cudaStream_t s);
    cudaError_t (*target_split_graph)(const sglang::decoder::BoundPagedDecodeLane* l, int n,
                                      sglang::gqa_decode::SplitVariant v, int kvh, cudaStream_t s);
    cudaError_t (*verify_preprocess_20)(const sglang::decoder::GqaPrepR<>* b, int n,
                                        const __nv_bfloat16* qn, const __nv_bfloat16* kn,
                                        cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*verify_preprocess_160)(
        const sglang::decoder::GqaPrepR<sglang::decoder::sm100_verify_max_rows>* b, int n,
        const __nv_bfloat16* qn, const __nv_bfloat16* kn, cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*verify_preprocess_bound)(
        const sglang::decoder::GqaPrepR<sglang::decoder::sm100_verify_max_rows>* b, int rows,
        const int* rot, sglang::GqaGeometry g, const __nv_bfloat16* qn, const __nv_bfloat16* kn,
        cudaStream_t s);
    cudaError_t (*verify_append_20)(const sglang::decoder::GqaAppR<>* b, int n, cudaStream_t s);
    cudaError_t (*verify_append_160)(
        const sglang::decoder::GqaAppR<sglang::decoder::sm100_verify_max_rows>* b, int n,
        cudaStream_t s);
    cudaError_t (*verify_append_bound)(
        const sglang::decoder::GqaAppR<sglang::decoder::sm100_verify_max_rows>* b,
        const sglang::decoder::PagedDecodeLane* r, int rows, int kvh, cudaStream_t s);
    cudaError_t (*verify_postgate_20)(const sglang::decoder::GqaGateR<>* b, int n, cudaStream_t s,
                                      sglang::GqaGeometry g);
    cudaError_t (*verify_postgate_160)(
        const sglang::decoder::GqaGateR<sglang::decoder::sm100_verify_max_rows>* b, int n,
        cudaStream_t s, sglang::GqaGeometry g);
    cudaError_t (*draft_verify_preprocess_keys)(const sglang::decoder::GqaPrepR<>* b, int n,
                                                const __nv_bfloat16* kn, cudaStream_t s,
                                                sglang::GqaGeometry g);
    int32_t (*launch_long_decode)(sglang::gqa_decode::LongBatch* b, int reqs, cudaStream_t s);
    int32_t (*prepare_long_decode_binding)(sglang::gqa_decode::LongGraphBinding* b);
    int32_t (*launch_long_decode_bound)(sglang::gqa_decode::BoundLongBatch* b, int reqs,
                                        int kv_heads, sglang::gqa_decode::LongDecodeShape sh,
                                        cudaStream_t s);
    int32_t (*try_pair_raw_prefill)(const sglang::decoder::PagedPrefillSequence* seqs,
                                    cudaStream_t s);
    int32_t (*try_batched_prefill)(const sglang::decoder::PagedPrefillSequence* seqs, int n,
                                   cudaStream_t s);
    int32_t (*try_batched_partial_prefill)(const sglang::decoder::PagedPrefillSequence* seqs, int n,
                                           cudaStream_t s);
    int32_t (*try_long_serial_staged_prefill)(const sglang::decoder::PagedPrefillSequence* sq,
                                              cudaStream_t s,
                                              sglang::decoder::PairedPrefillScratch sc);
    int32_t (*try_resident_staged_prefill)(const sglang::decoder::PagedPrefillSequence* sq,
                                           cudaStream_t s,
                                           sglang::decoder::PairedPrefillScratch sc);
    int32_t (*try_batched_staged_prefill)(const sglang::decoder::PagedPrefillSequence* seqs, int n,
                                          cudaStream_t s, sglang::decoder::PairedPrefillScratch sc);
    int32_t (*try_long_staged_prefill)(const sglang::decoder::PagedPrefillSequence* seqs, int n,
                                       cudaStream_t s, sglang::decoder::PairedPrefillScratch sc);
    cudaError_t (*tensor_core_multirow_prefill)(sglang::Mxfp8KvCache c, sglang::Mxfp8PageTable p,
                                                int pos, int rows, const __nv_bfloat16* q,
                                                __nv_bfloat16* o, cudaStream_t s,
                                                sglang::decoder::PairedPrefillScratch sc);
    int32_t (*launch_partial_staged_tmem_prefill)(const sglang::decoder::PagedPrefillSequence* seqs,
                                                  int n, cudaStream_t s,
                                                  sglang::decoder::PairedPrefillScratch sc);
    int32_t (*launch_causal_group_staged_tmem_prefill)(
        const sglang::decoder::PagedPrefillSequence* sq, cudaStream_t s,
        sglang::decoder::PairedPrefillScratch sc);
};

struct SglangOpsQwenGdnV1 {
    size_t (*workspace_bytes)(int rows);
    size_t (*local_workspace_bytes)(int rows);
    cudaError_t (*forward)(int n, sglang::TextGdnMode mode, const __nv_bfloat16* qkv,
                           const __nv_bfloat16* z, const __nv_bfloat16* b, const __nv_bfloat16* a,
                           sglang::TextGdnWeights w, sglang::TextGdnState st, __nv_bfloat16* ws,
                           size_t cb, __nv_bfloat16* o, cudaStream_t s,
                           sglang::TextGdnPrefillCheckpoints cp);
    cudaError_t (*forward_local)(int n, sglang::TextGdnMode mode, const __nv_bfloat16* qkv,
                                 const __nv_bfloat16* z, const __nv_bfloat16* b,
                                 const __nv_bfloat16* a, sglang::TextGdnWeights w,
                                 sglang::TextGdnState st, __nv_bfloat16* ws, size_t cb,
                                 __nv_bfloat16* o, cudaStream_t s,
                                 sglang::TextGdnPrefillCheckpoints cp);
    cudaError_t (*prefill)(int r, const __nv_bfloat16* qkv, const __nv_bfloat16* z,
                           const __nv_bfloat16* b, const __nv_bfloat16* a, sglang::TextGdnWeights w,
                           sglang::TextGdnState st, __nv_bfloat16* ws, float2* g,
                           sglang::TextFp8Activation o, cudaStream_t s, void* sc, size_t cb,
                           sglang::TextGdnPrefillCheckpoints cp);
    cudaError_t (*prefill_local)(int r, const __nv_bfloat16* qkv, const __nv_bfloat16* z,
                                 const __nv_bfloat16* b, const __nv_bfloat16* a,
                                 sglang::TextGdnWeights w, sglang::TextGdnState st,
                                 __nv_bfloat16* ws, float2* g, sglang::TextFp8Activation o,
                                 cudaStream_t s, void* sc, size_t cb,
                                 sglang::TextGdnPrefillCheckpoints cp);
    int32_t (*prefill_group)(const sglang::decoder::GdnPrefillSegment* in, int n,
                             sglang::TextGdnWeights w, cudaStream_t s);
    int32_t (*prefill_group_local)(const sglang::decoder::GdnPrefillSegment* in, int n,
                                   sglang::TextGdnWeights w, cudaStream_t s);
    cudaError_t (*replay_launch_one)(int32_t loc, sglang::gdn_replay_ssm::Lane l,
                                     sglang::TextGdnWeights w, cudaStream_t s,
                                     const sglang::gdn_replay_ssm::State* dev);
    cudaError_t (*replay_launch_packed)(int32_t loc, const sglang::gdn_replay_ssm::Lanes* l,
                                        int cnt, int mr, sglang::TextGdnWeights w, cudaStream_t s);
    cudaError_t (*replay_launch_ptr)(int32_t loc, const sglang::gdn_replay_ssm::Lane* lanes,
                                     int cnt, int mr, sglang::TextGdnWeights w, cudaStream_t s);
    cudaError_t (*replay_commit_cursors)(sglang::gdn_replay_ssm::Cursor* cursors, int layers,
                                         int acc, cudaStream_t s);
    cudaError_t (*replay_commit_lanes)(const sglang::gdn_replay_ssm::Lane* lanes, const int* acc,
                                       int cnt, cudaStream_t s);
    cudaError_t (*replay_materialize)(int32_t loc, sglang::gdn_replay_ssm::State st,
                                      sglang::TextGdnState dst, cudaStream_t s, int bnd);
};

struct SglangOpsQwenNormQuantV1 {
    int (*fp8_group_count)(int w);
    int32_t (*aligned_prefill_peer_norm)(const sglang::decoder::PrefillPeerNormRow* r);
    cudaError_t (*quantize_fp8_one)(const __nv_bfloat16* in, int w, sglang::TextFp8Activation o,
                                    cudaStream_t s);
    cudaError_t (*quantize_fp8_batch)(const sglang::TextFp8QuantizeRow* r, int cnt, int w,
                                      cudaStream_t s);
    cudaError_t (*quantize_fp8_rows)(const __nv_bfloat16* in, int w, int r,
                                     sglang::TextFp8Activation o, cudaStream_t s);
    cudaError_t (*decode_quantize_fp8)(const __nv_bfloat16* in, int w, sglang::TextFp8Activation o,
                                       cudaStream_t s);
    cudaError_t (*verify_quantize_fp8)(sglang::decoder::VerifyQuantizeRows r, int w,
                                       cudaStream_t s);
    cudaError_t (*verify_quantize_partial_fp8)(sglang::decoder::VerifyQuantizeRows r, int n, int w,
                                               cudaStream_t s);
    cudaError_t (*verify_quantize_fp8_wide)(const sglang::decoder::WideVerifyQuantizeRows* r, int n,
                                            int w, cudaStream_t s);
    cudaError_t (*verify_rms_quantize)(sglang::decoder::VerifyRmsQuantizeRows r,
                                       const __nv_bfloat16* w, cudaStream_t s);
    cudaError_t (*verify_rms_quantize_partial)(sglang::decoder::VerifyRmsQuantizeRows r, int n,
                                               const __nv_bfloat16* w, cudaStream_t s);
    cudaError_t (*verify_rms_quantize_wide)(const sglang::decoder::WideVerifyRmsQuantizeRows* r,
                                            int n, const __nv_bfloat16* w, cudaStream_t s);
    cudaError_t (*prefill_rms_quantize)(const __nv_bfloat16* b, __nv_bfloat16* res,
                                        const __nv_bfloat16* w, int width, int rows,
                                        __nv_bfloat16* norm, sglang::TextFp8Activation act,
                                        cudaStream_t s, int32_t fg);
    int32_t (*try_prefill_rms_quantize_vector)(const __nv_bfloat16* b, __nv_bfloat16* res,
                                               const __nv_bfloat16* w, __nv_bfloat16* norm,
                                               sglang::TextFp8Activation act, cudaStream_t s);
    cudaError_t (*prefill_peer_rms_quantize)(sglang::decoder::PrefillPeerNormRow r,
                                             const __nv_bfloat16* peer, cudaStream_t s);
    cudaError_t (*prefill_peer_rms_quantize_rows)(sglang::decoder::PrefillPeerNormRow r,
                                                  const __nv_bfloat16* peer, int rank, int rows,
                                                  int32_t vec, int32_t fg, cudaStream_t s);
    cudaError_t (*prefill_swiglu_quantize)(const __nv_bfloat16* g, const __nv_bfloat16* u, int w,
                                           int rows, sglang::TextFp8Activation act, cudaStream_t s);
    cudaError_t (*rms_norm)(const __nv_bfloat16* b, const __nv_bfloat16* res,
                            const __nv_bfloat16* w, int width, __nv_bfloat16* o, __nv_bfloat16* ro,
                            cudaStream_t s);
    cudaError_t (*final_rms_bound)(const __nv_bfloat16* b, const __nv_bfloat16* res,
                                   const __nv_bfloat16* w, __nv_bfloat16* o,
                                   const sglang::TextModelStateRow* dst, cudaStream_t s);
    cudaError_t (*final_rms_batch)(const sglang::TextFinalRmsRow* r, int cnt,
                                   const __nv_bfloat16* w, __nv_bfloat16* packed, cudaStream_t s);
    cudaError_t (*rms_norm_rows)(const __nv_bfloat16* b, const __nv_bfloat16* res,
                                 const __nv_bfloat16* w, int width, int r, __nv_bfloat16* o,
                                 __nv_bfloat16* ro, cudaStream_t s);
    cudaError_t (*rms_norm_pair_rows)(const __nv_bfloat16* f, const __nv_bfloat16* sc,
                                      const __nv_bfloat16* fw, const __nv_bfloat16* sw, int width,
                                      int r, __nv_bfloat16* o, cudaStream_t s);
    cudaError_t (*swiglu)(const __nv_bfloat16* g, const __nv_bfloat16* u, int w, __nv_bfloat16* o,
                          cudaStream_t s);
    cudaError_t (*normalize_draft_inputs)(sglang::decoder::DraftRmsInputRows r,
                                          const __nv_bfloat16* ew, const __nv_bfloat16* hw, int n,
                                          cudaStream_t s);
    cudaError_t (*normalize_draft_output)(const sglang::decoder::DraftRmsRows* r,
                                          const __nv_bfloat16* w, int n, cudaStream_t s);
    cudaError_t (*pack_tc_vocab_rms)(const sglang::decoder::TcVocabRmsRows* r,
                                     const __nv_bfloat16* w, __nv_bfloat16* pk, cudaStream_t s);
};

struct SglangOpsQwenMtpVocabV1 {
    int (*argmax_scratch_count)(int v);
    cudaError_t (*argmax_bf16)(const __nv_bfloat16* l, int v, sglang::TextLogitCandidate* sc,
                               sglang::TextLogitCandidate* o, cudaStream_t s);
    cudaError_t (*argmax_f32)(const float* l, int v, sglang::TextLogitCandidate* sc,
                              sglang::TextLogitCandidate* o, cudaStream_t s);
    cudaError_t (*argmax_finite)(const __nv_bfloat16* l, int v, sglang::TextLogitCandidate* sc,
                                 sglang::TextLogitCandidate* o, cudaStream_t s);
    cudaError_t (*draft_argmax_wave)(sglang::decoder::DraftArgmaxRows r, int cnt, int w, int32_t f,
                                     cudaStream_t s);
    cudaError_t (*quantize_draft_head_int8)(const __nv_bfloat16* in, int r, uint8_t* v, float* m,
                                            cudaStream_t s);
    cudaError_t (*decode_draft_head_int8)(const uint8_t* w, const float* wm,
                                          const __nv_bfloat16* in, uint8_t* v, float* mi,
                                          __nv_bfloat16* o, cudaStream_t s, int vr);
    cudaError_t (*decode_draft_head_int8_batch)(const uint8_t* w, const float* wm,
                                                const sglang::decoder::DraftInt8Projection* r,
                                                int n, cudaStream_t s, int vr);
    int32_t (*prepare_draft_depth)(sglang::decoder::DraftDepthScratch* sc, const uint8_t* w,
                                   int32_t tp, cudaStream_t s, int vr);
    cudaError_t (*project_draft_depth)(const sglang::decoder::DraftDepthScratch* sc, const float* m,
                                       const sglang::decoder::DraftDepthRows* r, int cnt,
                                       cudaStream_t s, int vr);
    cudaError_t (*score_draft_depth_fused)(const sglang::decoder::DraftDepthScratch* sc,
                                           const float* m, const sglang::decoder::DraftDepthRows* r,
                                           int cnt, sglang::TextLogitCandidate* const* w,
                                           cudaStream_t s, int vr);
    cudaError_t (*configure_packet_scores)(int count);
    cudaError_t (*configure_paired_scores)();
    cudaError_t (*configure_short_screen)();
    cudaError_t (*configure_short_seeds)();
    cudaError_t (*configure_short_replay)();
    cudaError_t (*launch_pack_inputs)(int count, const sglang::decoder::tc_vocab::Inputs* in,
                                      __nv_bfloat16* o, cudaStream_t s);
    cudaError_t (*launch_shared_stats)(int count, const __nv_bfloat16* orig, const uint8_t* q,
                                       const float* mx, sglang::decoder::tc_vocab::Stats* o,
                                       cudaStream_t s);
    cudaError_t (*launch_vocabulary_scores)(const CUtensorMap* w, const CUtensorMap* in, int* sc,
                                            int count, cudaStream_t s);
    cudaError_t (*launch_paired_scores)(const CUtensorMap* w, const CUtensorMap* in, int* sc,
                                        cudaStream_t s);
    cudaError_t (*launch_lower_bounds)(int count, int* sc,
                                       const sglang::decoder::tc_vocab::Stats* w,
                                       const sglang::decoder::tc_vocab::Stats* in,
                                       sglang::decoder::tc_vocab::Winner* seeds, cudaStream_t s);
    cudaError_t (*launch_thresholds)(int count, const sglang::decoder::tc_vocab::Winner* seeds,
                                     const __nv_bfloat16* w,
                                     const sglang::decoder::tc_vocab::Inputs* in, float* th,
                                     cudaStream_t s);
    cudaError_t (*launch_candidates)(int count, const int* b, const float* th, int* c, int* id,
                                     cudaStream_t s);
    cudaError_t (*launch_refine)(int count, const __nv_bfloat16* w,
                                 const sglang::decoder::tc_vocab::Inputs* in, const int* c,
                                 const int* id, sglang::decoder::tc_vocab::Winner* p,
                                 cudaStream_t s);
    cudaError_t (*launch_finish)(int count, const sglang::decoder::tc_vocab::Winner* p,
                                 const sglang::decoder::tc_vocab::Outputs* o, cudaStream_t s);
    cudaError_t (*launch_screen_short)(const CUtensorMap* w, const CUtensorMap* in,
                                       const sglang::decoder::tc_vocab::Stats* ws,
                                       const sglang::decoder::tc_vocab::Stats* is, int* up,
                                       float* lo, cudaStream_t s);
    cudaError_t (*launch_select_short)(const float* lo, float* th, int* seeds, cudaStream_t s);
    cudaError_t (*launch_improve_short)(const CUtensorMap* w, const CUtensorMap* in,
                                        const int* seeds, float* th, cudaStream_t s);
    cudaError_t (*launch_collect_short)(const int* up, const float* th,
                                        sglang::decoder::tc_vocab::ShortCandidates* c,
                                        cudaStream_t s);
    cudaError_t (*launch_replay_short)(const CUtensorMap* w, const CUtensorMap* in, const int* up,
                                       const float* th,
                                       const sglang::decoder::tc_vocab::ShortCandidates* c,
                                       sglang::decoder::tc_vocab::Winner* p, cudaStream_t s);
    cudaError_t (*launch_finish_short)(const sglang::decoder::tc_vocab::ShortCandidates* c,
                                       const sglang::decoder::tc_vocab::Winner* p,
                                       const sglang::decoder::tc_vocab::Outputs* o, cudaStream_t s);
};

struct SglangOpsQwenSamplingV1 {
    size_t (*workspace_bytes)();
    size_t (*biased_workspace_bytes)(int vocabulary);
    size_t (*repetition_workspace_bytes)(int vocabulary, int32_t ranked);
    size_t (*generated_logprob_workspace_bytes)();
    cudaError_t (*sample_bf16)(const __nv_bfloat16* scores, int vocabulary, int* token,
                               sglang::decoder::SamplingParameters parameters, int position,
                               void* workspace, cudaStream_t stream);
    cudaError_t (*sample_f32)(const float* scores, int vocabulary, int* token,
                              sglang::decoder::SamplingParameters parameters, int position,
                              void* workspace, size_t workspace_bytes, cudaStream_t stream);
    cudaError_t (*sample_rows)(const sglang::decoder::SamplingRow* rows, int count, int vocabulary,
                               void* single_workspace, size_t batch_bytes, void* batch_workspace,
                               cudaStream_t stream);
    cudaError_t (*adjust_logits)(const __nv_bfloat16* source, float* scores, int vocabulary,
                                 const sglang::decoder::DecoderLogitBias* bias, int count,
                                 sglang::decoder::LogitMasks masks,
                                 sglang::decoder::OutputPenalties penalties, int previous_token,
                                 cudaStream_t stream);
    cudaError_t (*select_repetition_logits)(const __nv_bfloat16* source, int vocabulary,
                                            const sglang::decoder::DecoderLogitBias* bias,
                                            int bias_count, sglang::decoder::LogitMasks masks,
                                            sglang::decoder::OutputPenalties penalties,
                                            int previous_token,
                                            sglang::decoder::RepetitionSelection selection,
                                            void* workspace, size_t bytes, cudaStream_t stream);
    cudaError_t (*check_allowed_logit)(const float* scores, int* token, cudaStream_t stream);
    cudaError_t (*enqueue_generated_logprobs)(const __nv_bfloat16* logits, int vocabulary,
                                              const sglang::TextLogitCandidate* winner, int top,
                                              void* workspace,
                                              sglang::decoder::GeneratedLogprobReadback* host,
                                              cudaStream_t stream, const float* biased_logits);
    cudaError_t (*enqueue_prompt_logprobs)(const __nv_bfloat16* logits, int vocabulary, int token,
                                           int top, void* workspace,
                                           sglang::decoder::GeneratedLogprobReadback* host,
                                           cudaStream_t stream);
    cudaError_t (*mask_constrained_logits)(const __nv_bfloat16* source, const uint32_t* mask,
                                           __nv_bfloat16* logits, int count, cudaStream_t stream);
    cudaError_t (*remap_constrained_token)(const __nv_bfloat16* logits, const int* ids, int count,
                                           int* token, cudaStream_t stream);
    cudaError_t (*gather_constrained_logits)(const __nv_bfloat16* source, const int* ids,
                                             __nv_bfloat16* logits, int count, cudaStream_t stream);
};

struct SglangOpsQwenVisionV1 {
    cudaError_t (*cast_patches)(const float* in, __nv_bfloat16* o, int n, cudaStream_t s);
    cudaError_t (*linear)(const __nv_bfloat16* in, sglang::vision_detail::Affine w,
                          __nv_bfloat16* o, int r, sglang::vision_detail::LinearWidths ws,
                          cudaStream_t s);
    cudaError_t (*positions)(const __nv_bfloat16* tbl, __nv_bfloat16* o,
                             sglang::vision_detail::Grid g, cudaStream_t s);
    cudaError_t (*add)(__nv_bfloat16* dst, const __nv_bfloat16* v, int n, cudaStream_t s);
    cudaError_t (*normalize)(const __nv_bfloat16* in, sglang::vision_detail::Affine w,
                             __nv_bfloat16* o, int r, cudaStream_t s);
    cudaError_t (*gelu)(__nv_bfloat16* d, int n, int32_t approx, cudaStream_t s);
    cudaError_t (*make_rotary)(float2* tbl, sglang::vision_detail::Grid g, cudaStream_t s);
    cudaError_t (*rotate)(const __nv_bfloat16* qkv, const float2* tbl, __nv_bfloat16* qk,
                          sglang::vision_detail::Grid g, cudaStream_t s);
    cudaError_t (*attend)(const __nv_bfloat16* qk, const __nv_bfloat16* qkv, __nv_bfloat16* ctx,
                          sglang::vision_detail::Grid g, cudaStream_t s);
};

struct SglangOpsQwenRowsV1 {
    cudaError_t (*embedding)(const __nv_bfloat16* wts, int vocab, int w, int tok,
                             __nv_bfloat16* out, cudaStream_t s);
    cudaError_t (*embedding_rows)(const __nv_bfloat16* wts, int vocab, int w, const int* toks,
                                  int cnt, __nv_bfloat16* out, cudaStream_t s);
    cudaError_t (*gather)(const void* w, int32_t v, const int32_t* t, void* const* d, int32_t n,
                          size_t b, cudaStream_t s);
    cudaError_t (*gather_device)(const void* w, const int32_t* t, void* const* d, int32_t n,
                                 size_t b, cudaStream_t s);
    cudaError_t (*scatter)(const void* src, void* const* d, int32_t n, size_t b, cudaStream_t s);
    cudaError_t (*paired_device)(const sglang::decoder::RowCopyPair* src,
                                 const sglang::decoder::RowCopyPair* dst, int32_t n, size_t b,
                                 int32_t first, cudaStream_t s);
};

struct SglangOpsQwenV1 {
    uint32_t abi_version;
    uint32_t struct_size;
    SglangOpsQwenGemmV1 gemm;
    SglangOpsQwenGqaV1 gqa;
    SglangOpsQwenGdnV1 gdn;
    SglangOpsQwenNormQuantV1 norm_quant;
    SglangOpsQwenMtpVocabV1 mtp_vocab;
    SglangOpsQwenSamplingV1 sampling;
    SglangOpsQwenVisionV1 vision;
    SglangOpsQwenRowsV1 rows;
};
