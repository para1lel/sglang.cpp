#include "sglang/decoder_verify.h"

#include <bitset>
#include <span>
#include <type_traits>

namespace sglang::decoder {
namespace {

struct BoundGqaStage {
    GqaVerifyRows<GqaVerifyPreprocessRow, max_wide_mtp_rows> prep{};
    GqaVerifyRows<GqaVerifyAppendRow, max_wide_mtp_rows> app{};
    GqaVerifyRows<GqaVerifyGateRow, max_wide_mtp_rows> gate{};

    template <typename GetWs> void fill(int n, const GetWs& get_ws) {
        for (int i = 0; i < n; ++i) {
            const auto& w = get_ws(i);
            prep.rows[i] = {w.q_gate, w.keys, w.rope_queries, w.rope_keys, 0};
            app.rows[i].keys = w.rope_keys;
            app.rows[i].values = w.values;
            gate.rows[i] = {w.q_gate, w.attention};
        }
    }

    void preprocess_append(int n, const int* rotary, const PagedDecodeLane* reads,
                           const GqaLayer& layer, GqaGeometry geom, cudaStream_t s,
                           const char* prep_op, const char* app_op) const {
        check(
            gqa_verify_preprocess_bound(prep, n, rotary, geom, layer.query_norm, layer.key_norm, s),
            prep_op);
        check(gqa_verify_append_bound(app, reads, n, geom.kv_heads, s), app_op);
    }

    void postgate(int n, GqaGeometry geom, cudaStream_t s, const char* op) const {
        check(gqa_verify_postgate(gate, n, s, geom), op);
    }
};

BoundPagedDecodeLane bound_lane(const PagedDecodeLane& st, const ExactGqaWorkspace* sc,
                                const Workspace& w) {
    return {&st.cache, &st.pages, &st.position, sc, paged_gqa_buffers(w)};
}
}
}

namespace sglang::decoder::tp_verify_graph {
namespace {
void fill_bound_reads(BoundPagedDecodeLane* out, const PagedDecodeLane* reads,
                      const VerificationRow* pkt, const int* rows, int n) {
    for (int i = 0; i < n; ++i)
        out[i] = bound_lane(reads[rows[i]], nullptr, *pkt[rows[i]].work);
}
}

bool short_split_readable(const DeviceBinding& staging, const std::array<int, max_rows>& rows,
                          int count) {
    for (int i = 0; i < count; ++i) {
        for (const auto& layer : staging.gqa) {
            const auto& r = layer.reads[rows[i]];
            if (!gqa_geometry_matches(gqa_rank_geometry, r.cache) || !gqa_decode::readable(r) ||
                !gqa_decode::tensor_aligned(r))
                return false;
        }
    }
    return true;
}

bool run_gdn(cudaStream_t stream, int layer, TextGdnWeights weights) {
    auto* live = binding(stream);
    if (live == nullptr)
        return false;
    ++live->gdn_calls;
    check(gdn_replay_ssm::launch(true, live->device->gdn[layer], live->lanes, live->depth, weights,
                                 stream),
          "Capture bound GDN history");
    return true;
}

namespace {
void attend_gqa(HostBinding& live, const GqaLayer& layer, const VerificationRow* pkt, int ci,
                GqaGeometry geom) {
    BoundGqaStage st;
    st.fill(live.rows, [&](int r) -> const Workspace& { return *pkt[r].work; });
    const auto* cache = &live.device->gqa[ci];
    ++live.gqa_calls;
    st.preprocess_append(live.rows, live.device->rotary, cache->reads, layer, geom, live.stream,
                         "Capture bound rotary", "Capture bound KV append");
    if (live.short_count != 0)
        check(read(cache, live.short_rows, live.short_count, geom.query_heads, live.stream),
              "Capture bound short verifier attention");
    std::array<BoundPagedDecodeLane, verification_packet_rows> reads{};
    for (int off = 0; off < live.short_split_count; off += verification_packet_rows) {
        const int n = std::min(verification_packet_rows, live.short_split_count - off);
        fill_bound_reads(reads.data(), cache->reads, pkt, live.short_split_rows.data() + off, n);
        check(target_short_split_gqa(reads.data(), n, geom.kv_heads, live.stream),
              "Capture bound lower-span split attention");
    }
    for (int g = 0; g < live.split_groups; ++g) {
        const auto& sp = live.splits[g];
        fill_bound_reads(reads.data(), cache->reads, pkt, live.split_rows.data() + sp.first,
                         sp.count);
        check(
            target_split_gqa_graph(reads.data(), sp.count, sp.variant, geom.kv_heads, live.stream),
            "Capture bound split attention");
    }
    if (live.long_count != 0) {
        gqa_decode::BoundLongBatch b{};
        for (int l = 0; l < live.long_count; ++l)
            b.requests[l] = &cache->long_reads[l];
        check(gqa_decode::launch_long_decode(b, live.long_count, geom.kv_heads, live.long_shape,
                                             live.stream)
                  .value_or(cudaErrorNotSupported),
              "Capture bound long verifier attention");
    }
    st.postgate(live.rows, geom, live.stream, "Capture bound attention gate");
}
}
}

namespace sglang::decoder::forward_detail {
namespace {

void project_gdn_gates(const GdnLayer& layer, const LayerBatch<VerificationRow>& batch) {
    const int gate_heads = batch.tensor_parallel ? GdnLocal::value_heads : text_gdn_value_heads;
    const bool fast_ok = batch.count >= 2 && layer.b.rows == gate_heads &&
                         layer.a.rows == gate_heads && layer.b.columns == hidden_size &&
                         layer.a.columns == hidden_size;
    std::array<VerifyGdnGateRow, max_wide_mtp_rows> gates{};
    const auto fill = [&](int first, int rows) -> std::optional<cudaError_t> {
        for (int i = 0; i < rows; ++i) {
            const auto& w = workspace(batch.lanes[first + i]);
            gates[i] = {w.normalized, w.gdn_b, w.gdn_a};
        }
        if (!fast_ok)
            return std::nullopt;
        const auto fn =
            batch.tensor_parallel ? try_verify_bf16_gdn_gates_local : try_verify_bf16_gdn_gates;
        return fn(layer.b.values, layer.a.values, gates.data(), rows, batch.stream);
    };
    if (fast_ok && batch.count <= max_wide_mtp_rows) {
        if (const auto st = fill(0, batch.count)) {
            check(*st, "Run wide verification GDN gate projections");
            return;
        }
    }
    std::array<TextBf16Projection, text_fp8_max_batch> gb{};
    std::array<TextBf16Projection, text_fp8_max_batch> ga{};
    for (int first = 0, g = 0; first < batch.count; ++g) {
        const int rows = batch.projection_rows(g);
        if (const auto st = fill(first, rows)) {
            check(*st, "Run grouped BF16 verification GDN gate projections");
        } else {
            for (int i = 0; i < rows; ++i) {
                gb[i] = {gates[i].input, gates[i].output_b};
                ga[i] = {gates[i].input, gates[i].output_a};
            }
            check(text_bf16_gemm(layer.b.values, layer.b.rows, layer.b.columns, gb.data(), rows,
                                 batch.stream),
                  "Run batched BF16 GDN b projection");
            check(text_bf16_gemm(layer.a.values, layer.a.rows, layer.a.columns, ga.data(), rows,
                                 batch.stream),
                  "Run batched BF16 GDN a projection");
        }
        first += rows;
    }
}

bool full_gdn_graph_packet(const LayerBatch<VerificationRow>& batch) {
    if (batch.tensor_parallel || batch.count < target_verify_max_rows ||
        batch.count >= verification_packet_rows || batch.count % target_verify_max_rows != 0 ||
        batch.lanes[0].binding == nullptr)
        return false;
    const auto* bind = batch.lanes[0].binding;
    const int first_lane = batch.lanes[0].binding_lane;
    const int lanes = batch.count / target_verify_max_rows;
    for (int i = 0; i < batch.count; ++i) {
        const auto& r = batch.lanes[i];
        const int d = i / lanes;
        if (r.binding != bind || r.binding_row != d || r.first != (d == 0) ||
            r.binding_lane != first_lane + (i % lanes))
            return false;
    }
    return true;
}

cudaGraphNode_t gdn_capture_tail(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* nodes = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    std::size_t n = 0;
    check(cudaStreamGetCaptureInfo(stream, &st, nullptr, nullptr, &nodes, &edges, &n),
          "Query verification graph dependencies");
    return st == cudaStreamCaptureStatusActive && n == 1 ? nodes[0] : nullptr;
}

void project_gdn_inputs(const GdnLayer& layer, const LayerBatch<VerificationRow>& batch) {
    auto* const norm = full_gdn_graph_packet(batch) ? gdn_capture_tail(batch.stream) : nullptr;
    batch.project_group({{layer.qkv, &Workspace::gdn_qkv}, {layer.z, &Workspace::gdn_z}});
    auto* qkv = norm != nullptr ? gdn_capture_tail(batch.stream) : nullptr;
    if (qkv == nullptr || qkv == norm) {
        project_gdn_gates(layer, batch);
        return;
    }
    auto* ready = norm;
    check(cudaStreamUpdateCaptureDependencies(batch.stream, &ready, nullptr, 1,
                                              cudaStreamSetCaptureDependencies),
          "Fork verification GDN input projections");
    project_gdn_gates(layer, batch);
    check(cudaStreamUpdateCaptureDependencies(batch.stream, &qkv, nullptr, 1,
                                              cudaStreamAddCaptureDependencies),
          "Join verification GDN input projections");
}

void bind_packed_gdn_fp8(gdn_replay_ssm::Lane& job, const LayerBatch<VerificationRow>& batch,
                         int width, std::uint8_t* pk, int start) {
    int row_slot = 0;
    for (int j = start; j < batch.count && row_slot < job.rows; ++j)
        if (batch.lanes[j].verification == batch.lanes[start].verification)
            job.fp8[row_slot++] = {
                pk + (static_cast<std::ptrdiff_t>(j) * width),
                batch.lanes[j].work->activation.scales,
            };
}

bool run_gdn_verification(const GdnLayer& layer, const LayerBatch<VerificationRow>& batch, int si) {
    const auto& first = batch.lanes[0];
    if (first.binding != nullptr) {
        int lanes = 0;
        int longest = 0;
        for (int i = 0; i < batch.count; ++i) {
            lanes += static_cast<int>(batch.lanes[i].first);
            longest = std::max(longest, batch.lanes[i].binding_row + 1);
        }
        check(gdn_replay_ssm::launch(batch.tensor_parallel,
                                     first.binding->gdn[si] + first.binding_lane, lanes, longest,
                                     layer.recurrent, batch.stream),
              "Advance bound verification GDN history");
        return batch.count >= fused_verify_rows;
    }
    if (tp_verify_graph::run_gdn(batch.stream, si, layer.recurrent))
        return true;
    const bool fuse = batch.tensor_parallel || batch.count >= fused_verify_rows ||
                      batch.singleton_verify_activation;
    const int width = batch.tensor_parallel ? GdnLocal::value_width : GdnFull::value_width;
    auto* pk = batch.packed_activation != nullptr
                   ? batch.packed_activation
                   : reinterpret_cast<std::uint8_t*>(batch.lanes[0].work->logits);
    if (batch.count == first.verification->pending_rows) {
        auto job = first.verification->gdn_lane(si);
        if (fuse)
            for (int r = 0; r < job.rows; ++r)
                job.fp8[r] = {
                    pk + (static_cast<std::ptrdiff_t>(r) * width),
                    batch.lanes[r].work->activation.scales,
                };
        check(gdn_replay_ssm::launch(batch.tensor_parallel, job, layer.recurrent, batch.stream),
              "Advance verification GDN history");
        return fuse;
    }
    gdn_replay_ssm::Lanes jobs{};
    int count = 0;
    int rows = 0;
    const auto submit = [&] {
        check(gdn_replay_ssm::launch(batch.tensor_parallel, jobs, count, rows, layer.recurrent,
                                     batch.stream),
              "Advance packed verification GDN history");
        count = rows = 0;
    };
    for (int i = 0; i < batch.count; ++i) {
        if (!batch.lanes[i].first)
            continue;
        auto job = batch.lanes[i].verification->gdn_lane(si);
        if (fuse)
            bind_packed_gdn_fp8(job, batch, width, pk, i);
        jobs.lanes[count++] = job;
        rows = std::max(rows, job.rows);
        if (count == gdn_replay_ssm::max_packed_lanes)
            submit();
    }
    if (count != 0)
        submit();
    return fuse;
}

cudaError_t read_gqa(const Workspace& w, Mxfp8PageTable pages, Mxfp8KvCache cache, int pos,
                     TextGdnMode mode, cudaStream_t s) {
    const auto scores = w.gqa_scores(pages.page_count * mxfp8_page_size);
    if (mode == TextGdnMode::prefill) {
        if (const auto st =
                try_chunked_ordered_gqa(cache, pages, pos, w.rope_queries, w.attention, scores, s))
            return *st;
    } else if (pos < scores.capacity) {
        return vector_decode_gqa_attention(cache, pages, pos, w.rope_queries, w.attention, scores,
                                           s);
    }
    return mxfp8_gqa_attention(cache, pages, pos + 1, pos, 1, w.rope_queries, w.attention, s,
                               {gqa_query_heads(cache.kv_heads), cache.kv_heads});
}

void gate_gqa(const Workspace& w, cudaStream_t s, GqaGeometry g) {
    check(text_gqa_postgate(1, w.q_gate, w.attention, w.attention, s, g),
          "Gate grouped-query attention");
}

void attend_bound_gqa(const GqaLayer& layer, const LayerBatch<BatchGraphLane>& batch, int ci) {
    const auto geom = batch.gqa_geometry();
    auto* tp = tp_verify_graph::binding(batch.stream);
    if (tp != nullptr)
        ++tp->gqa_calls;
    const auto* live = batch.lanes[0].batch;
    BoundGqaStage st;
    st.fill(batch.count, [&](int i) -> const Workspace& { return workspace(batch.lanes[i]); });
    std::array<BoundPagedDecodeLane, decoder_batch_max_lanes> reads{};
    for (int i = 0; i < batch.count; ++i) {
        const auto& lane = batch.lanes[i];
        const auto* bind = lane.binding;
        const auto* cache = &bind->caches[ci];
        const auto* pos = &bind->position;
        const auto& w = workspace(lane);
        if (live == nullptr) {
            check(decode_gqa_preprocess(&bind->rotary_position, w.q_gate, w.keys, layer.query_norm,
                                        layer.key_norm, w.rope_queries, w.rope_keys, batch.stream,
                                        geom),
                  "Normalize and rotate bound Q/K");
            check(decode_kv_append(cache, &bind->pages, pos, w.rope_keys, w.values, batch.stream),
                  "Append bound decode MXFP8 KV");
        }
        reads[i] = {cache, &bind->pages, pos, &bind->scores, paged_gqa_buffers(w)};
    }
    if (live != nullptr)
        st.preprocess_append(batch.count, live->rotary, live->reads[ci], layer, geom, batch.stream,
                             "Normalize and rotate bound decode Q/K",
                             "Append packed decode MXFP8 KV");
    std::array<BoundPagedDecodeLane, target_split_eager_max_rows> split{};
    int sn = 0;
    const auto flush = [&] {
        if (sn == 0)
            return;
        check(target_split_gqa_graph(split.data(), sn, gqa_decode::SplitVariant::multi_stage,
                                     geom.kv_heads, batch.stream),
              "Read bound split decode attention");
        sn = 0;
    };
    for (int i = 0; i < batch.count; ++i) {
        auto attn = batch.lanes[i].attention;
        if (tp != nullptr)
            attn = (tp->decode_split & (std::uint32_t{1} << static_cast<unsigned int>(i))) != 0
                       ? BatchGraphAttention::split
                       : BatchGraphAttention::direct;
        if (attn == BatchGraphAttention::split) {
            split[sn++] = reads[i];
            if (sn == target_split_eager_max_rows)
                flush();
        } else {
            const auto& r = reads[i];
            check(vector_decode_gqa_attention(r.cache, r.pages, r.position, r.buffers.queries,
                                              r.buffers.output, r.scores, batch.stream),
                  "Read bound direct decode attention");
        }
    }
    flush();
    st.postgate(batch.count, geom, batch.stream, "Gate bound decode attention");
}

using ShortVerifyRows = std::bitset<verification_packet_rows>;
ShortVerifyRows shared_short_rows(const VerificationRow* rows, int n, bool bound) {
    const auto ok = [bound](const VerificationRow& r) {
        return bound ? r.graph_attention == VerificationAttention::direct
                     : r.position < target_split_first_position && !r.constrained &&
                           !short_split_verify_position(r);
    };
    ShortVerifyRows sel;
    for (int i = 0; i < n; ++i) {
        if (!ok(rows[i]))
            continue;
        for (int p = 0; p < i; ++p) {
            if (ok(rows[p]) && rows[p].request == rows[i].request &&
                rows[p].position < rows[i].position) {
                sel.set(static_cast<std::size_t>(p));
                sel.set(static_cast<std::size_t>(i));
            }
        }
    }
    return sel;
}

void read_bound_long_verification(const LayerBatch<VerificationRow>& batch, int ci,
                                  const std::array<int, max_wide_mtp_lanes>& long_lanes) {
    const auto* bind = batch.lanes[0].binding;
    gqa_decode::BoundLongBatch reads{};
    int n = 0;
    int group = -1;
    gqa_decode::LongDecodeShape shape{};
    const auto flush = [&] {
        if (!n)
            return;
        check(gqa_decode::launch_long_decode(reads, n, batch.gqa_geometry().kv_heads, shape,
                                             batch.stream)
                  .value_or(cudaErrorNotSupported),
              "Read bound long verification attention");
        n = 0;
    };
    for (const int idx : long_lanes) {
        if (idx == 0)
            continue;
        const auto& r = batch.lanes[idx - 1];
        if (r.graph_long_group != group) {
            flush();
            group = r.graph_long_group;
            shape = r.graph_long_shape;
        }
        reads.requests[n++] = &bind->history[r.binding_lane][ci];
    }
    flush();
}

LayerBatch<VerificationRow> verification_packet(const LayerBatch<VerificationRow>& b, int first) {
    auto pkt = b;
    pkt.lanes += first;
    pkt.count = (pkt.lanes->binding != nullptr || b.tensor_parallel)
                    ? tp_verify_graph::packet_rows(pkt.lanes, b.count - first)
                    : std::min(verification_packet_rows, b.count - first);
    return pkt;
}

void attend_verify_packet(const LayerBatch<VerificationRow>& batch, const PagedDecodeLane* live,
                          GqaGeometry geom, int off, int width,
                          std::array<int, max_wide_mtp_lanes>& long_lanes) {
    std::array<BoundPagedDecodeLane, verification_packet_rows> split{};
    std::array<BoundPagedDecodeLane, verification_packet_rows> short_sp{};
    std::array<int, verification_packet_rows> sh_idx{};
    std::array<const void*, verification_packet_rows> sh_req{};
    int sn = 0;
    int ssn = 0;
    int shn = 0;
    const auto shared = !batch.tensor_parallel ? shared_short_rows(batch.lanes + off, width, true)
                                               : ShortVerifyRows{};
    for (int i = off; i < off + width; ++i) {
        const auto& r = batch.lanes[i];
        if (r.graph_attention == VerificationAttention::long_context) {
            long_lanes[r.binding_lane] = i + 1;
        } else if (shared.test(static_cast<std::size_t>(i - off))) {
            sh_idx[shn] = i;
            sh_req[shn++] = r.request;
        } else {
            const auto rd = bound_lane(live[i], &r.binding->scores[r.binding_index], *r.work);
            if (r.graph_attention == VerificationAttention::split)
                split[sn++] = rd;
            else if (r.graph_attention == VerificationAttention::short_split)
                short_sp[ssn++] = rd;
            else
                check(vector_decode_gqa_attention(rd.cache, rd.pages, rd.position,
                                                  rd.buffers.queries, rd.buffers.output, rd.scores,
                                                  batch.stream),
                      "Read bound verification MXFP8 attention");
        }
    }
    if (shn != 0)
        check(short_verify_gqa_shared(live, sh_idx.data(), sh_req.data(), shn, geom, batch.stream),
              "Read shared bound target MXFP8 attention");
    if (ssn != 0)
        check(target_short_split_gqa(short_sp.data(), ssn, geom.kv_heads, batch.stream),
              "Read bound lower-span split attention");
    if (sn != 0) {
        const auto var = batch.lanes[off].graph_split;
        const int grp = var == gqa_decode::SplitVariant::multi_stage ? target_verify_max_rows : sn;
        for (int i = 0; i < sn; i += grp)
            check(target_split_gqa_graph(split.data() + i, std::min(grp, sn - i), var,
                                         geom.kv_heads, batch.stream),
                  "Read bound split attention");
    }
}

void attend_verify_gqa(const GqaLayer& layer, const LayerBatch<VerificationRow>& batch, int ci) {
    const auto& first = batch.lanes[0];
    const auto* live = first.binding->reads[ci] + first.binding_index;
    const auto geom = batch.gqa_geometry();
    BoundGqaStage st;
    st.fill(batch.count, [&](int i) -> const Workspace& { return workspace(batch.lanes[i]); });
    st.preprocess_append(batch.count, first.binding->rotary + first.binding_index, live, layer,
                         geom, batch.stream, "Normalize and rotate bound verification Q/K",
                         "Append bound verification MXFP8 KV");
    std::array<int, max_wide_mtp_lanes> long_lanes{};
    for (int off = 0; off < batch.count;) {
        const int width = verification_packet(batch, off).count;
        attend_verify_packet(batch, live, geom, off, width, long_lanes);
        off += width;
    }
    read_bound_long_verification(batch, ci, long_lanes);
    st.postgate(batch.count, geom, batch.stream, "Gate bound grouped-query attention");
}

template <int Cap> struct EagerGqaReads {
    std::array<PagedDecodeLane, Cap> reads{};
    std::array<Workspace*, Cap> pending{};
    int count = 0;
    template <typename Lane, typename Fn>
    void flush(const LayerBatch<Lane>& batch, const Fn& fn, const char* op) {
        if (!count)
            return;
        check(fn(reads.data(), count), op);
        for (int i = 0; i < count; ++i)
            gate_gqa(*pending[i], batch.stream, batch.gqa_geometry());
        count = 0;
    }
    template <typename Fn> void push(const PagedDecodeLane& r, Workspace& w, const Fn& on_full) {
        reads[count] = r;
        pending[count++] = &w;
        if (count == Cap)
            on_full();
    }
};

template <typename Lane>
void prepare_eager_gqa_kv(const GqaLayer& layer, const LayerBatch<Lane>& batch, const Lane& lane,
                          const Mxfp8KvCache& cache, const GqaGeometry& geom) {
    const auto& w = workspace(lane);
    const auto& req = *lane.request;
    const MropePosition* mrope = nullptr;
    const int rp = lane.rotary_position < 0 ? lane.position : lane.rotary_position;
    if constexpr (std::is_same_v<Lane, ForwardLane>) {
        mrope = lane.mrope;
        if (lane.mode == TextGdnMode::prefill && lane.position < req.cached_gqa_tokens) {
            check(prefill_gqa_queries(rp, mrope, 1, w.q_gate, layer.query_norm, w.rope_queries,
                                      batch.stream, geom),
                  "Normalize cached prefill Q");
            return;
        }
    }
    check(mrope ? mrope_gqa_preprocess(mrope, 1, w.q_gate, w.keys, layer.query_norm, layer.key_norm,
                                       w.rope_queries, w.rope_keys, batch.stream, geom)
                : text_gqa_preprocess(rp, 1, w.q_gate, w.keys, layer.query_norm, layer.key_norm,
                                      w.rope_queries, w.rope_keys, batch.stream, geom),
          "Normalize and rotate Q/K");
    check(mxfp8_kv_append(cache, req.pages, lane.position, 1, w.rope_keys, w.values, batch.stream,
                          geom),
          "Append MXFP8 KV");
}

template <typename Lane>
void attend_eager_gqa(const GqaLayer& layer, const LayerBatch<Lane>& batch, int ci,
                      const ShortVerifyRows& skip = ShortVerifyRows{}) {
    EagerGqaReads<target_split_eager_max_rows> split;
    EagerGqaReads<verification_packet_rows> lower;
    const auto geom = batch.gqa_geometry();
    const bool grouped = std::is_same_v<Lane, VerificationRow> && batch.count > 1;
    const auto flush_sp = [&] {
        split.flush(
            batch,
            [&](const auto* r, int n) {
                return target_split_gqa(r, n, text_attention_max_tokens, batch.stream);
            },
            "Read grouped target MXFP8 attention");
    };
    const auto flush_lo = [&] {
        lower.flush(
            batch, [&](const auto* r, int n) { return target_short_split_gqa(r, n, batch.stream); },
            "Read lower-span split target attention");
    };
    for (int row = 0; row < batch.count; ++row) {
        if (std::is_same_v<Lane, VerificationRow> && skip.test(static_cast<std::size_t>(row)))
            continue;
        const auto& lane = batch.lanes[row];
        auto& w = workspace(lane);
        const auto& req = *lane.request;
        const auto cache = req.caches[ci];
        prepare_eager_gqa_kv(layer, batch, lane, cache, geom);
        const PagedDecodeLane rd{cache, req.pages, lane.position, paged_gqa_buffers(w)};
        if constexpr (std::is_same_v<Lane, VerificationRow>) {
            if (short_split_verify_position(lane) && gqa_decode::readable(rd) &&
                gqa_decode::valid_buffers(rd.buffers) && gqa_decode::tensor_aligned(rd)) {
                lower.push(rd, w, flush_lo);
                continue;
            }
        }
        if (lane.mode == TextGdnMode::decode &&
            target_split_position(lane.position, text_attention_max_tokens)) {
            if (grouped) {
                split.push(rd, w, flush_sp);
                continue;
            }
            check(target_split_gqa(rd, batch.stream, text_attention_max_tokens),
                  "Read split target MXFP8 attention");
        } else {
            check(read_gqa(w, req.pages, cache, lane.position, lane.mode, batch.stream),
                  "Read causal MXFP8 attention");
        }
        gate_gqa(w, batch.stream, geom);
    }
    flush_sp();
    if constexpr (std::is_same_v<Lane, VerificationRow>)
        flush_lo();
}

void attend_eager_verification_packet(const GqaLayer& layer, const LayerBatch<VerificationRow>& pkt,
                                      int ci) {
    const bool lower = std::any_of(pkt.lanes, pkt.lanes + pkt.count,
                                   [](const auto& r) { return short_split_verify_position(r); });
    const GqaVerifyRowsRange range{pkt.count, ci};
    if (lower
            ? try_gqa_verify_batch(layer, pkt.lanes, range, pkt.stream, true)
            : ((pkt.tensor_parallel && try_gqa_verify_short(layer, pkt.lanes, range, pkt.stream)) ||
               try_gqa_verify_batch(layer, pkt.lanes, range, pkt.stream)))
        return;
    ShortVerifyRows skip{};
    if (!pkt.tensor_parallel) {
        const auto sel = shared_short_rows(pkt.lanes, pkt.count, false);
        if (sel.any()) {
            std::array<VerificationRow, verification_packet_rows> rows;
            int n = 0;
            for (int i = 0; i < pkt.count; ++i)
                if (sel.test(static_cast<std::size_t>(i)))
                    rows[n++] = pkt.lanes[i];
            if (try_gqa_verify_short(layer, rows.data(), {n, ci}, pkt.stream, true))
                skip = sel;
        }
    }
    attend_eager_gqa(layer, pkt, ci, skip);
}

void attend_eager_verification(const GqaLayer& layer, const LayerBatch<VerificationRow>& batch,
                               int ci) {
    if (auto* live = tp_verify_graph::binding(batch.stream)) {
        tp_verify_graph::attend_gqa(*live, layer, batch.lanes, ci, batch.gqa_geometry());
        return;
    }
    const auto remainder = [&](const GqaVerifySelection& sel) {
        std::array<VerificationRow, verification_packet_rows> rows;
        for (int first = 0; first < batch.count;) {
            auto pkt = verification_packet(batch, first);
            const int w = pkt.count;
            pkt.lanes = rows.data();
            pkt.count = 0;
            for (int i = first; i < first + w; ++i)
                if (!sel[i])
                    rows[pkt.count++] = batch.lanes[i];
            if (pkt.count)
                attend_eager_verification_packet(layer, pkt, ci);
            first += w;
        }
    };
    const GqaVerifyRemainder pending{
        &remainder,
        [](const void* ctx, const GqaVerifySelection& sel) {
            (*static_cast<const decltype(remainder)*>(ctx))(sel);
        },
    };
    if (try_gqa_verify_long(layer, batch.lanes, batch.count, ci, batch.stream, pending))
        return;
    if (batch.packed_activation == nullptr) {
        attend_eager_verification_packet(layer, batch, ci);
        return;
    }
    for (int first = 0; first < batch.count;) {
        const auto pkt = verification_packet(batch, first);
        attend_eager_verification_packet(layer, pkt, ci);
        first += pkt.count;
    }
}

template <typename Lane>
void advance_gdn_lane(const GdnLayer& layer, const LayerBatch<Lane>& batch, const Lane& lane,
                      int si) {
    const auto& w = workspace(lane);
    const auto s = batch.stream;
    if (batch.single_decode() && layer.b.rows == layer.a.rows &&
        layer.b.columns == layer.a.columns) {
        const auto fn = batch.tensor_parallel ? decode_bf16_gdn_gates_local : decode_bf16_gdn_gates;
        check(fn(layer.b.values, layer.a.values, w.normalized, layer.b.rows, layer.b.columns,
                 w.gdn_b, w.gdn_a, s),
              "Run decode Gated DeltaNet gate projections");
    } else {
        project(layer.b, w.normalized, w.gdn_b, s);
        project(layer.a, w.normalized, w.gdn_a, s);
    }
    if constexpr (!std::is_same_v<Lane, BatchGraphLane>) {
        if (lane.mode == TextGdnMode::prefill) {
            check(batch.tensor_parallel
                      ? text_gdn_forward_local(1, lane.mode, w.gdn_qkv, w.gdn_z, w.gdn_b, w.gdn_a,
                                               layer.recurrent, lane.request->states[si],
                                               w.gdn_scratch, text_gdn_local_workspace_bytes(1),
                                               w.attention, s)
                      : text_gdn_forward(1, lane.mode, w.gdn_qkv, w.gdn_z, w.gdn_b, w.gdn_a,
                                         layer.recurrent, lane.request->states[si], w.gdn_scratch,
                                         text_gdn_workspace_bytes(1), w.attention, s),
                  "Advance Gated DeltaNet state");
            return;
        }
    }
    const int qw = batch.tensor_parallel ? GdnLocal::qkv_width : GdnFull::qkv_width;
    const auto state = [&] {
        if constexpr (std::is_same_v<Lane, BatchGraphLane>)
            return gdn_replay_ssm::State{};
        else
            return lane.request->gdn_replay[si];
    }();
    const gdn_replay_ssm::State* bound = nullptr;
    if constexpr (std::is_same_v<Lane, BatchGraphLane>)
        bound = &lane.binding->gdn_replay[si];
    const gdn_replay_ssm::Lane job{
        state,       {w.gdn_qkv, w.gdn_scratch, w.gdn_b, w.gdn_a},
        w.gdn_z,     w.gdn_scratch + qw,
        w.attention, 1,
        true,
    };
    check(gdn_replay_ssm::launch(batch.tensor_parallel, job, layer.recurrent, s, bound),
          "Advance decode GDN history");
}
template <typename Lane> bool fused_verify_input(const LayerBatch<Lane>& b) {
    if constexpr (std::is_same_v<Lane, VerificationRow>)
        return b.packed_activation != nullptr ? b.lanes->binding == nullptr
                                              : b.singleton_verify_activation;
    else
        return false;
}
}

template <typename Lane>
void run_gdn(const GdnLayer& layer, const LayerBatch<Lane>& batch, int si) {
    if (!fused_verify_input(batch))
        batch.quantize(&Workspace::normalized, hidden_size);
    const bool fused_fp8 = [&] {
        if constexpr (std::is_same_v<Lane, VerificationRow>) {
            project_gdn_inputs(layer, batch);
            return run_gdn_verification(layer, batch, si);
        } else {
            if constexpr (std::is_same_v<Lane, BatchGraphLane>) {
                if (auto* live = tp_verify_graph::binding(batch.stream))
                    ++live->gdn_calls;
            }
            batch.project_group({{layer.qkv, &Workspace::gdn_qkv}, {layer.z, &Workspace::gdn_z}});
            for (int i = 0; i < batch.count; ++i)
                advance_gdn_lane(layer, batch, batch.lanes[i], si);
            return false;
        }
    }();
    if (!fused_fp8)
        batch.quantize(&Workspace::attention,
                       batch.tensor_parallel ? GdnLocal::value_width : text_gdn_value_width);
    batch.project(layer.output, &Workspace::projected_attention);
}

template <typename Lane>
void run_gqa(const GqaLayer& layer, const LayerBatch<Lane>& batch, int ci) {
    if (!fused_verify_input(batch))
        batch.quantize(&Workspace::normalized, hidden_size);
    const bool reuse = [&] {
        if constexpr (std::is_same_v<Lane, ForwardLane>)
            return std::all_of(batch.lanes, batch.lanes + batch.count, [](const ForwardLane& l) {
                return l.mode == TextGdnMode::prefill && l.position < l.request->cached_gqa_tokens;
            });
        else
            return false;
    }();
    if (reuse)
        batch.project(layer.q_gate, &Workspace::q_gate);
    else
        batch.project_group({
            {layer.q_gate, &Workspace::q_gate},
            {layer.key, &Workspace::keys},
            {layer.value, &Workspace::values},
        });
    if constexpr (std::is_same_v<Lane, BatchGraphLane>)
        attend_bound_gqa(layer, batch, ci);
    else if constexpr (std::is_same_v<Lane, VerificationRow>)
        batch.lanes[0].binding ? attend_verify_gqa(layer, batch, ci)
                               : attend_eager_verification(layer, batch, ci);
    else
        attend_eager_gqa(layer, batch, ci);
    batch.quantize(&Workspace::attention, batch.tensor_parallel
                                              ? gqa_rank_geometry.query_heads * mxfp8_head_dim
                                              : text_gqa_q_width);
    batch.project(layer.output, &Workspace::projected_attention);
}

template void run_gqa(const GqaLayer&, const LayerBatch<ForwardLane>&, int);
template void run_gdn(const GdnLayer&, const LayerBatch<ForwardLane>&, int);
template void run_gqa(const GqaLayer&, const LayerBatch<VerificationRow>&, int);
template void run_gdn(const GdnLayer&, const LayerBatch<VerificationRow>&, int);
template void run_gqa(const GqaLayer&, const LayerBatch<BatchGraphLane>&, int);
template void run_gdn(const GdnLayer&, const LayerBatch<BatchGraphLane>&, int);
}
