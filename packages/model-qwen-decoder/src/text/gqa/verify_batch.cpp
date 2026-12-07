#include "sglang/text/gqa_verify_batch.h"

#include <algorithm>

namespace sglang::decoder {

PagedDecodeBuffers paged_gqa_buffers(const Workspace& w) {
    static_assert(vocab_size * sizeof(Bf16) >= paged_decode_scratch_bytes);
    return {w.rope_queries, w.attention, w.logits};
}

bool short_split_verify_position(const VerificationRow& r) {
    return r.position >= 1023 && r.position < target_split_first_position && !r.constrained;
}

namespace {

template <int Cap> struct VerifyGqaStage {
    GqaVerifyRows<GqaVerifyPreprocessRow, Cap> prep{};
    GqaVerifyRows<GqaVerifyAppendRow, Cap> app{};
    GqaVerifyRows<GqaVerifyGateRow, Cap> gate{};
    int count = 0;

    void push(const VerificationRow& r, int ci) {
        const auto& w = *r.work;
        prep.rows[count] = {
            w.q_gate,
            w.keys,
            w.rope_queries,
            w.rope_keys,
            r.rotary_position < 0 ? r.position : r.rotary_position,
        };
        app.rows[count] = {
            r.request->caches[ci], r.request->pages, w.rope_keys, w.values, r.position,
        };
        gate.rows[count++] = {w.q_gate, w.attention};
    }
};

GqaGeometry geometry_for(const VerificationRow& r, int ci) {
    const int kv = r.request->caches[ci].kv_heads;
    return {gqa_query_heads(kv), kv};
}

struct LongSeq {
    int indices[gqa_decode::long_rows]{};
    int count = 0;
};

using LongSeqs = std::array<LongSeq, gqa_decode::long_requests>;

int collect_long_seqs(const VerificationRow* rows, int n, LongSeqs& seqs) {
    int sc = 0;
    int pfirst = 0;
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[i];
        if (r.binding != nullptr)
            return 0;
        if (r.first) {
            if (i != 0 && !rows[i - 1].first)
                pfirst = sc;
            if (sc >= gqa_decode::long_requests ||
                std::any_of(seqs.begin(), seqs.begin() + sc, [&](const LongSeq& s) {
                    return rows[s.indices[0]].request->pages.device_pages ==
                           r.request->pages.device_pages;
                }))
                return 0;
            seqs[sc].indices[seqs[sc].count++] = i;
            ++sc;
            continue;
        }
        int lane = pfirst;
        while (lane < sc && rows[seqs[lane].indices[0]].request != r.request)
            ++lane;
        if (lane == sc)
            return 0;
        auto& s = seqs[lane];
        if (s.count == gqa_decode::long_rows || r.position != rows[s.indices[0]].position + s.count)
            return 0;
        s.indices[s.count++] = i;
    }
    return sc;
}

constexpr int rank_batch_min_pos = 8191;
}

bool try_gqa_verify_batch(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, cudaStream_t stream, bool short_split) {
    const auto [count, ci] = range;
    if (count < (short_split ? 1 : 2) || count > max_wide_mtp_rows)
        return false;
    VerifyGqaStage<max_wide_mtp_rows> st;
    std::array<PagedDecodeLane, max_wide_mtp_rows> reads;
    for (int i = 0; i < count; ++i) {
        const auto& r = rows[i];
        if (short_split ? !short_split_verify_position(r)
                        : !target_split_position(r.position, text_attention_max_tokens))
            return false;
        reads[i] = {
            r.request->caches[ci],
            r.request->pages,
            r.position,
            paged_gqa_buffers(*r.work),
        };
        if (short_split &&
            (!gqa_decode::readable(reads[i]) || !gqa_decode::valid_buffers(reads[i].buffers) ||
             !gqa_decode::tensor_aligned(reads[i])))
            return false;
        st.push(r, ci);
    }
    const auto geo = geometry_for(rows[0], ci);
    check(gqa_verify_preprocess(st.prep, count, layer.query_norm, layer.key_norm, stream, geo),
          "Normalize and rotate grouped target Q/K");
    check(gqa_verify_append(st.app, count, stream), "Append grouped target MXFP8 KV");
    for (int f = 0; f < count; f += target_split_eager_max_rows) {
        const int sz = std::min(target_split_eager_max_rows, count - f);
        check(short_split
                  ? target_short_split_gqa(reads.data() + f, sz, stream)
                  : target_split_gqa(reads.data() + f, sz, text_attention_max_tokens, stream),
              "Read grouped target MXFP8 attention");
    }
    check(gqa_verify_postgate(st.gate, count, stream, geo), "Gate grouped target attention");
    return true;
}

bool try_gqa_verify_short(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, cudaStream_t stream, bool share_kv) {
    const auto [count, ci] = range;
    if (count <= 1 || count > target_split_eager_max_rows || (rows[0].binding != nullptr))
        return false;
    const int kv = rows[0].request->caches[ci].kv_heads;
    std::array<PagedDecodeLane, target_split_eager_max_rows> reads;
    std::array<const void*, target_split_eager_max_rows> reqs{};
    for (int i = 0; i < count; ++i) {
        const auto& r = rows[i];
        if (r.constrained || (r.binding != nullptr) || r.request->caches[ci].kv_heads != kv)
            return false;
        reads[i] = {
            r.request->caches[ci],
            r.request->pages,
            r.position,
            paged_gqa_buffers(*r.work),
        };
        reqs[i] = r.request;
    }
    if (!short_verify_supported(reads.data(), count))
        return false;
    VerifyGqaStage<verification_packet_rows> st;
    for (int i = 0; i < count; ++i)
        st.push(rows[i], ci);
    const GqaGeometry geo{gqa_query_heads(kv), kv};
    check(gqa_verify_preprocess(st.prep, count, layer.query_norm, layer.key_norm, stream, geo),
          "Normalize and rotate grouped target Q/K");
    check(gqa_verify_append(st.app, count, stream), "Append grouped target MXFP8 KV");
    check(share_kv ? short_verify_gqa_shared(reads.data(), reqs.data(), count, stream)
                   : short_verify_gqa(reads.data(), count, stream),
          "Read grouped target MXFP8 attention");
    check(gqa_verify_postgate(st.gate, count, stream, geo), "Gate grouped target attention");
    return true;
}

int plan_gqa_verify_long(const VerificationRow* rows, GqaVerifyRowsRange range,
                         gqa_decode::LongBatch& read, GqaVerifySelection& sel) {
    using namespace gqa_decode;
    const int count = range.count;
    const int ci = range.cache_index;
    static_assert(max_wide_mtp_rows == long_requests * long_rows);
    if (count < 1 || count > max_wide_mtp_rows)
        return 0;
    LongSeqs seqs;
    const int sc = collect_long_seqs(rows, count, seqs);
    const bool rank_batch =
        count == wide_mtp_rows && sc == wide_mtp_lanes &&
        std::all_of(seqs.begin(), seqs.begin() + sc, [&](const LongSeq& s) {
            const auto& f = rows[s.indices[0]];
            return s.count == long_rows && f.position >= rank_batch_min_pos &&
                   supports_eager_wide_split(rows[s.indices[long_rows - 1]].position) &&
                   f.request->caches[ci].kv_heads == gqa_rank_geometry.kv_heads;
        });
    const int min_pos = rank_batch ? rank_batch_min_pos : long_min_position;
    int reqs = 0;
    int sel_cnt = 0;
    for (int l = 0; l < sc; ++l) {
        const auto& s = seqs[l];
        int b = 0;
        while (b < s.count && rows[s.indices[b]].position < min_pos)
            ++b;
        if (b == s.count)
            continue;
        const auto& seed = rows[s.indices[b]];
        auto& req = read.requests[reqs];
        req.cache = seed.request->caches[ci];
        req.pages = seed.request->pages;
        req.first = seed.position;
        req.count = s.count - b;
        bool ok = true;
        for (int d = 0; d < req.count; ++d) {
            const auto& r = rows[s.indices[b + d]];
            req.rows[d] = paged_gqa_buffers(*r.work);
            const auto in = long_request_lane(req, d);
            ok &= !r.constrained && readable(in) && tensor_aligned(in) && valid_buffers(in.buffers);
        }
        if (!ok)
            continue;
        ++reqs;
        for (int i = b; i < s.count; ++i)
            sel[s.indices[i]] = true;
        sel_cnt += req.count;
    }
    return rank_batch && sel_cnt != count ? 0 : reqs;
}

bool try_gqa_verify_long(const GqaLayer& layer, const VerificationRow* rows, int count, int ci,
                         cudaStream_t stream, GqaVerifyRemainder remainder) {
    using namespace gqa_decode;
    LongBatch read;
    GqaVerifySelection sel{};
    const int reqs = plan_gqa_verify_long(rows, {count, ci}, read, sel);
    if (reqs == 0)
        return false;
    const auto geo = geometry_for(rows[0], ci);
    check(cudaPeekAtLastError(), "Prepare long grouped target attention");
    if (std::count(sel.begin(), sel.begin() + count, true) != count)
        remainder.attend(remainder.context, sel);
    VerifyGqaStage<max_wide_mtp_rows> st;
    for (int i = 0; i < count; ++i)
        if (sel[i])
            st.push(rows[i], ci);
    check(long_decode_status(gqa_verify_preprocess(st.prep, st.count, layer.query_norm,
                                                   layer.key_norm, stream, geo)),
          "Normalize and rotate long grouped target Q/K");
    check(long_decode_status(gqa_verify_append(st.app, st.count, stream)),
          "Append long grouped target MXFP8 KV");
    if (const auto s = launch_long_decode(read, reqs, stream)) {
        check(*s, "Read long grouped target MXFP8 attention");
    } else {
        std::array<PagedDecodeLane, verification_packet_rows> fb;
        for (int f = 0; f < count; f += verification_packet_rows) {
            int sz = 0;
            for (int i = f; i < std::min(f + verification_packet_rows, count); ++i)
                if (sel[i])
                    fb[sz++] = {
                        rows[i].request->caches[ci],
                        rows[i].request->pages,
                        rows[i].position,
                        paged_gqa_buffers(*rows[i].work),
                    };
            if (sz != 0)
                check(long_decode_status(
                          target_split_gqa(fb.data(), sz, text_attention_max_tokens, stream)),
                      "Read grouped target MXFP8 attention");
        }
    }
    check(long_decode_status(gqa_verify_postgate(st.gate, st.count, stream, geo)),
          "Gate long grouped target attention");
    return true;
}
}
