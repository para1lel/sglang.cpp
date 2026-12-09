#include "sglang/model_qwen/detail/ops_qwen_client.h"

namespace sglang {
namespace {

constexpr OptErr from_opt(int32_t rc) noexcept {
    return rc == SGLANG_OPS_QWEN_DECLINED ? OptErr{} : OptErr{static_cast<cudaError_t>(rc)};
}

const SglangOpsQwenGqaV1& gqa() noexcept {
    return model_qwen::ops_qwen().gqa;
}

}

int gqa_query_heads(int kv_heads) {
    return gqa().query_heads(kv_heads);
}

std::size_t gqa_payload_bytes_per_page(int kv_heads) {
    return gqa().payload_bytes_per_page(kv_heads);
}

std::size_t gqa_scale_bytes_per_page(int kv_heads) {
    return gqa().scale_bytes_per_page(kv_heads);
}

bool gqa_geometry_valid(GqaGeometry g) {
    return gqa().geometry_valid(g) != 0;
}

bool gqa_geometry_matches(GqaGeometry g, const Mxfp8KvCache& c) {
    return gqa().geometry_matches(g, &c) != 0;
}

CuErr mxfp8_kv_append(Mxfp8KvCache c, Mxfp8PageTable p, int fp, int n, const CuBf16* k,
                      const CuBf16* v, CuSt s, GqaGeometry g) {
    return gqa().kv_append(c, p, fp, n, k, v, s, g);
}

CuErr mxfp8_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, int vt, int fqp, int qn,
                          const CuBf16* q, CuBf16* o, CuSt s, GqaGeometry g) {
    return gqa().attention(c, p, vt, fqp, qn, q, o, s, g);
}

CuErr text_gqa_preprocess(int fp, int n, const CuBf16* qg, const CuBf16* k, const CuBf16* qn,
                          const CuBf16* kn, CuBf16* rq, CuBf16* rk, CuSt s, GqaGeometry g) {
    return gqa().preprocess(fp, n, qg, k, qn, kn, rq, rk, s, g);
}

CuErr text_gqa_preprocess_keys(int fp, int n, const CuBf16* k, const CuBf16* kn, CuBf16* rk, CuSt s,
                               GqaGeometry g) {
    return gqa().preprocess_keys(fp, n, k, kn, rk, s, g);
}

CuErr text_gqa_postgate(int n, const CuBf16* qg, const CuBf16* a, CuBf16* o, CuSt s,
                        GqaGeometry g) {
    return gqa().postgate(n, qg, a, o, s, g);
}

OptErr launch_partial_staged_tmem_prefill(const decoder::PagedPrefillSequence* seqs, int n, CuSt s,
                                          decoder::PairedPrefillScratch sc) {
    return from_opt(gqa().launch_partial_staged_tmem_prefill(seqs, n, s, sc));
}

OptErr launch_causal_group_staged_tmem_prefill(const decoder::PagedPrefillSequence& sq, CuSt s,
                                               decoder::PairedPrefillScratch sc) {
    return from_opt(gqa().launch_causal_group_staged_tmem_prefill(&sq, s, sc));
}

namespace gqa_decode {

int split_count(int pos) {
    return gqa().split_count(pos);
}

bool readable(const decoder::PagedDecodeLane& l) {
    return gqa().readable(&l) != 0;
}

bool tensor_aligned(const decoder::PagedDecodeLane& l) {
    return gqa().tensor_aligned(&l) != 0;
}

bool supports_eager_wide_split(int pos) {
    return gqa().supports_eager_wide_split(pos) != 0;
}

bool valid_buffers(const decoder::PagedDecodeBuffers& b) {
    return gqa().valid_buffers(&b) != 0;
}

SplitVariant split_variant(const decoder::PagedDecodeLane* l, int count, int end, bool reuse) {
    return gqa().split_variant(l, count, end, static_cast<int32_t>(reuse));
}

decoder::PagedDecodeLane long_request_lane(const LongRequest& r, int row) {
    return gqa().long_request_lane(&r, row);
}

bool LongDecodeShape::operator==(const LongDecodeShape& other) const {
    return splits == other.splits;
}

CuErr long_decode_status(CuErr s) {
    return gqa().long_decode_status(s);
}

OptErr launch_long_decode(LongBatch& b, int reqs, CuSt s) {
    return from_opt(gqa().launch_long_decode(&b, reqs, s));
}

LongDecodeShape long_decode_shape(const LongBatch& b, int reqs) {
    return gqa().long_decode_shape(&b, reqs);
}

OptErr prepare_long_decode_binding(LongGraphBinding& b) {
    return from_opt(gqa().prepare_long_decode_binding(&b));
}

OptErr launch_long_decode(BoundLongBatch& b, int reqs, int kv_heads, LongDecodeShape sh, CuSt s) {
    return from_opt(gqa().launch_long_decode_bound(&b, reqs, kv_heads, sh, s));
}

}

namespace decoder {

OptErr try_prefill_gqa_postgate_quantize(int rows, const Bf16* qg, const Bf16* a,
                                         TextFp8Activation act, CuSt s, GqaGeometry g) {
    return from_opt(gqa().try_prefill_postgate_quantize(rows, qg, a, act, s, g));
}

CuErr decode_gqa_preprocess(const int* pos, const Bf16* qg, const Bf16* k, const Bf16* qn,
                            const Bf16* kn, Bf16* rq, Bf16* rk, CuSt s, GqaGeometry g) {
    return gqa().decode_preprocess(pos, qg, k, qn, kn, rq, rk, s, g);
}

CuErr mrope_gqa_preprocess(const MropePosition* ps, int rows, const Bf16* qg, const Bf16* k,
                           const Bf16* qn, const Bf16* kn, Bf16* rq, Bf16* rk, CuSt s,
                           GqaGeometry g) {
    return gqa().mrope_preprocess(ps, rows, qg, k, qn, kn, rq, rk, s, g);
}

CuErr prefill_gqa_queries(int pos, const MropePosition* ps, int rows, const Bf16* qg,
                          const Bf16* nm, Bf16* q, CuSt s, GqaGeometry g) {
    return gqa().prefill_queries(pos, ps, rows, qg, nm, q, s, g);
}

CuErr mrope_gqa_preprocess_keys(const MropePosition* ps, int rows, const Bf16* k, const Bf16* kn,
                                Bf16* rk, CuSt s, GqaGeometry g) {
    return gqa().mrope_preprocess_keys(ps, rows, k, kn, rk, s, g);
}

CuErr decode_kv_append(Mxfp8KvCache c, Mxfp8PageTable p, const int* pos, const Bf16* k,
                       const Bf16* v, CuSt s) {
    return gqa().decode_kv_append(c, p, pos, k, v, s);
}

CuErr decode_kv_append(const Mxfp8KvCache* c, const Mxfp8PageTable* p, const int* pos,
                       const Bf16* k, const Bf16* v, CuSt s) {
    return gqa().decode_kv_append_bound(c, p, pos, k, v, s);
}

OptErr try_chunked_ordered_gqa(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const Bf16* q, Bf16* o,
                               ExactGqaWorkspace ws, CuSt s) {
    return from_opt(gqa().try_chunked_ordered(c, p, pos, q, o, ws, s));
}

CuErr mtp_gqa_attention_batch(const DraftAttentionRow* r, int n, CuSt s) {
    return gqa().mtp_attention_batch(r, n, s);
}

CuErr vector_decode_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const Bf16* q, Bf16* o,
                                  ExactGqaWorkspace ws, CuSt s) {
    return gqa().vector_decode(c, p, pos, q, o, ws, s);
}

CuErr vector_decode_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, const int* pos, const Bf16* q,
                                  Bf16* o, ExactGqaWorkspace ws, CuSt s) {
    return gqa().vector_decode_ptr(c, p, pos, q, o, ws, s);
}

CuErr vector_decode_gqa_attention(const Mxfp8KvCache* c, const Mxfp8PageTable* p, const int* pos,
                                  const Bf16* q, Bf16* o, const ExactGqaWorkspace* ws, CuSt s) {
    return gqa().vector_decode_bound(c, p, pos, q, o, ws, s);
}

CuErr read_short_gqa_graph(const PagedDecodeLane* r, const int* i, int rows, int qh, CuSt s) {
    return gqa().read_short_graph(r, i, rows, qh, s);
}

bool target_split_position(int pos, int end) {
    return gqa().target_split_position(pos, end) != 0;
}

CuErr target_split_gqa(PagedDecodeLane l, CuSt s, int end) {
    return gqa().target_split_lane(l, s, end);
}

CuErr target_split_gqa(BoundPagedDecodeLane l, CuSt s, int end) {
    return gqa().target_split_bound_lane(l, s, end);
}

CuErr target_split_gqa(const BoundPagedDecodeLane* l, int n, int end, CuSt s) {
    return gqa().target_split_bound_lanes(l, n, end, s);
}

CuErr target_split_gqa(const PagedDecodeLane* l, int n, int end, CuSt s) {
    return gqa().target_split_lanes(l, n, end, s);
}

CuErr target_split_gqa_graph(const BoundPagedDecodeLane* l, int n, gqa_decode::SplitVariant v,
                             int kvh, CuSt s) {
    return gqa().target_split_graph(l, n, v, kvh, s);
}

bool short_verify_supported(const PagedDecodeLane* l, int n) {
    return gqa().short_verify_supported(l, n) != 0;
}

CuErr short_verify_gqa(const PagedDecodeLane* l, int n, CuSt s) {
    return gqa().short_verify(l, n, s);
}

CuErr short_verify_gqa_shared(const PagedDecodeLane* l, const void* const* r, int n, CuSt s) {
    return gqa().short_verify_shared(l, r, n, s);
}

CuErr short_verify_gqa_shared(const PagedDecodeLane* dl, const int* i, const void* const* r, int n,
                              GqaGeometry g, CuSt s) {
    return gqa().short_verify_shared_indexed(dl, i, r, n, g, s);
}

bool cache_covers(Mxfp8KvCache c, Mxfp8PageTable p, std::int64_t tok) {
    return gqa().cache_covers(c, p, tok) != 0;
}

CuErr target_short_split_gqa(const PagedDecodeLane* l, int n, CuSt s) {
    return gqa().target_short_split(l, n, s);
}

CuErr target_short_split_gqa(const BoundPagedDecodeLane* l, int n, int kvh, CuSt s) {
    return gqa().target_short_split_bound(l, n, kvh, s);
}

CuErr gqa_verify_preprocess(const GqaPrepR<>& b, int n, const Bf16* qn, const Bf16* kn, CuSt s,
                            GqaGeometry g) {
    return gqa().verify_preprocess_20(&b, n, qn, kn, s, g);
}

CuErr gqa_verify_preprocess(const GqaPrepR<sm100_verify_max_rows>& b, int n, const Bf16* qn,
                            const Bf16* kn, CuSt s, GqaGeometry g) {
    return gqa().verify_preprocess_160(&b, n, qn, kn, s, g);
}

CuErr gqa_verify_append(const GqaAppR<>& b, int n, CuSt s) {
    return gqa().verify_append_20(&b, n, s);
}

CuErr gqa_verify_append(const GqaAppR<sm100_verify_max_rows>& b, int n, CuSt s) {
    return gqa().verify_append_160(&b, n, s);
}

CuErr gqa_verify_postgate(const GqaGateR<>& b, int n, CuSt s, GqaGeometry g) {
    return gqa().verify_postgate_20(&b, n, s, g);
}

CuErr gqa_verify_postgate(const GqaGateR<sm100_verify_max_rows>& b, int n, CuSt s, GqaGeometry g) {
    return gqa().verify_postgate_160(&b, n, s, g);
}

CuErr gqa_verify_preprocess_bound(const GqaPrepR<sm100_verify_max_rows>& b, int rows,
                                  const int* rot, GqaGeometry g, const Bf16* qn, const Bf16* kn,
                                  CuSt s) {
    return gqa().verify_preprocess_bound(&b, rows, rot, g, qn, kn, s);
}

CuErr gqa_verify_append_bound(const GqaAppR<sm100_verify_max_rows>& b, const PagedDecodeLane* r,
                              int rows, int kvh, CuSt s) {
    return gqa().verify_append_bound(&b, r, rows, kvh, s);
}

CuErr draft_verify_preprocess_keys(const GqaPrepR<>& b, int n, const Bf16* kn, CuSt s,
                                   GqaGeometry g) {
    return gqa().draft_verify_preprocess_keys(&b, n, kn, s, g);
}

bool wants_long_serial_staging(int pos, int rows) {
    return gqa().wants_long_serial_staging(pos, rows) != 0;
}

OptErr try_pair_raw_paged_prefill(const PagedPrefillSequence* seqs, CuSt s) {
    return from_opt(gqa().try_pair_raw_prefill(seqs, s));
}

OptErr try_batched_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s) {
    return from_opt(gqa().try_batched_prefill(seqs, n, s));
}

OptErr try_batched_partial_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s) {
    return from_opt(gqa().try_batched_partial_prefill(seqs, n, s));
}

OptErr try_long_serial_staged_paged_prefill(const PagedPrefillSequence& sq, CuSt s,
                                            PairedPrefillScratch sc) {
    return from_opt(gqa().try_long_serial_staged_prefill(&sq, s, sc));
}

OptErr try_resident_staged_paged_prefill(const PagedPrefillSequence& sq, CuSt s,
                                         PairedPrefillScratch sc) {
    return from_opt(gqa().try_resident_staged_prefill(&sq, s, sc));
}

OptErr try_batched_staged_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s,
                                        PairedPrefillScratch sc) {
    return from_opt(gqa().try_batched_staged_prefill(seqs, n, s, sc));
}

OptErr try_long_staged_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s,
                                     PairedPrefillScratch sc) {
    return from_opt(gqa().try_long_staged_prefill(seqs, n, s, sc));
}

CuErr tensor_core_multirow_prefill_gqa(Mxfp8KvCache c, Mxfp8PageTable p, int pos, int rows,
                                       const CuBf16* q, CuBf16* o, CuSt s,
                                       PairedPrefillScratch sc) {
    return gqa().tensor_core_multirow_prefill(c, p, pos, rows, q, o, s, sc);
}

}
}
