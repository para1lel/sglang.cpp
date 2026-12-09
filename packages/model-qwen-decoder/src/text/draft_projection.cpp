#include "sglang/decoder_mtp.h"
#include "sglang/runtime/backend/tensor_parallel.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/target_fp8.h"

namespace sglang::decoder {
namespace {
inline constexpr int draft_fc_input_values = draft_projection_rows * 2 * hidden_size;
static_assert(draft_fc_input_values * sizeof(Bf16) >=
              static_cast<std::size_t>(draft_projection_rows) * intermediate_size);
static_assert((draft_fc_input_values + (draft_projection_rows * hidden_size)) * sizeof(Bf16) <=
              static_cast<std::size_t>(draft_projection_rows) * target_verify_max_rows *
                  intermediate_size);
DraftAttentionRow draft_attn_row(MtpDraftRequest& st, int pos) {
    const auto g = st.weights->geometry;
    const int cap = (DraftWork::score_floats * g.query_heads / mxfp8_query_heads) / g.query_heads;
    return {
        st.cache,
        st.pages,
        pos,
        st.work.rope_queries,
        st.work.attention,
        {st.work.score_storage, cap},
    };
}
static_assert(draft_projection_rows % draft_wave_rows == 0);
static_assert(draft_wave_rows == decoder_batch_max_mtp_lanes);
bool use_streaming(bool supported, cudaStream_t stream) {
    if (!supported)
        return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &st), "Check draft projection capture status");
    return st == cudaStreamCaptureStatusNone;
}
bool can_group_rope(const MtpDraftInput* rows, int count) {
    return std::all_of(rows, rows + count, [](const MtpDraftInput& r) {
        return r.mrope == nullptr &&
               (r.rotary_position < 0 ? r.position : r.rotary_position) < text_attention_max_tokens;
    });
}
}
struct DraftBatch {
    enum class Slot { none, residual, branch, q_gate, keys, values, attention, gate, up };
    using Proj = std::pair<Fp8Weight, Slot>;
    MtpDraftRequest* const* states = nullptr;
    int count = 0;
    Bf16* packed = nullptr;
    cudaStream_t stream = nullptr;
    bool exact = false, streaming = false;
    Bf16 *dense_res = nullptr, *dense_br = nullptr;
    Bf16* out(Slot s, int lane) const {
        const auto off = static_cast<std::size_t>(lane) * hidden_size;
        const auto& w = states[lane]->work;
        const std::array<Bf16*, 9> ptrs{
            nullptr,
            dense_res != nullptr ? dense_res + off : w.residual,
            dense_br != nullptr ? dense_br + off : w.branch,
            w.q_gate,
            w.keys,
            w.values,
            w.attention,
            w.gate,
            w.up,
        };
        return ptrs[static_cast<std::size_t>(s)];
    }
    bool normalize_grouped_fc(const MtpDraftInput* in, const MtpDraftWeights& m, Bf16* dst) {
        DraftRmsRows emb{};
        DraftRmsRows hid{};
        for (int l = 0; l < count; ++l) {
            auto* cat = packed != nullptr
                            ? packed + (static_cast<std::ptrdiff_t>(l) * 2 * hidden_size)
                            : states[l]->work.concatenated;
            const auto* emb_row =
                m.embedding + (static_cast<std::size_t>(in[l].token) * hidden_size);
            emb.rows[l] = {emb_row, nullptr, cat};
            hid.rows[l] = {in[l].hidden, nullptr, cat + hidden_size};
        }
        check(cudaGetLastError(), "Check grouped MTP FC stream status");
        check_draft(
            normalize_draft_inputs({&emb, &hid}, m.embedding_norm, m.hidden_norm, count, stream),
            "Normalize grouped MTP FC inputs");
        if (packed == nullptr || exact)
            return false;
        auto* res = dst != nullptr ? dst : packed + draft_fc_input_values;
        if (const auto st = try_text_bf16_decode_sm100(m.fc.values, packed, m.fc.rows, m.fc.columns,
                                                       count, res, stream)) {
            check_draft(*st, "Run dense BF16 MTP FC");
            dense_res = res;
            return true;
        }
        check(cudaGetLastError(), "Check declined dense MTP FC status");
        return false;
    }
    void prepare_fc(const MtpDraftInput* in, const MtpDraftWeights& m, Bf16* dst = nullptr,
                    const Bf16* feat = nullptr) {
        if (dst != nullptr)
            dense_res = dst;
        if (count == 1 && dst == nullptr && packed == nullptr) {
            states[0]->embed(in[0].token, in[0].hidden, stream, feat);
            auto const& w = states[0]->work;
            if (streaming) {
                const TextBf16Projection r{w.concatenated, w.residual};
                check_draft(draft_stream::project_fc(m.fc.values, &r, 1, stream),
                            "Run streaming BF16 MTP FC");
            } else {
                check(text_bf16_gemv(m.fc.values, w.concatenated, m.fc.rows, m.fc.columns,
                                     w.residual, stream),
                      "Run BF16 MTP FC");
            }
            return;
        }
        const bool grp =
            packed != nullptr ||
            (states[0]->work.staged_embedding == nullptr &&
             std::all_of(in, in + count, [](const auto& r) {
                 return reinterpret_cast<std::uintptr_t>(r.hidden) % alignof(uint4) == 0;
             }));
        if (grp && normalize_grouped_fc(in, m, dst))
            return;
        std::array<TextBf16Projection, draft_projection_rows> proj{};
        for (int l = 0; l < count; ++l) {
            if (!grp)
                states[l]->embed(in[l].token, in[l].hidden, stream);
            const auto* cat = packed != nullptr
                                  ? packed + (static_cast<std::ptrdiff_t>(l) * 2 * hidden_size)
                                  : states[l]->work.concatenated;
            auto* out_row = dst != nullptr ? dst + (static_cast<std::size_t>(l) * m.fc.rows)
                                           : states[l]->work.residual;
            proj[l] = {cat, out_row};
        }
        if (streaming) {
            check_draft(draft_stream::project_fc(m.fc.values, proj.data(), 2, stream),
                        "Run streaming batched BF16 MTP FC");
            return;
        }
        const int w = exact ? count : draft_wave_rows;
        for (int f = 0; f < count; f += w)
            check_draft(text_bf16_gemm(m.fc.values, m.fc.rows, m.fc.columns, proj.data() + f,
                                       std::min(count - f, w), stream),
                        "Run batched BF16 MTP FC");
    }
    void project(std::initializer_list<Proj> stage) const {
        std::array<TextFp8DecodeTarget, text_decode_max_targets> tgts{};
        std::array<TextFp8Projection,
                   static_cast<std::size_t>(text_decode_max_targets) * draft_projection_rows>
            rows{};
        int nt = 0;
        for (const auto& [wt, member] : stage) {
            tgts[nt] = {wt.values, wt.scales, wt.rows, out(member, 0)};
            for (int i = 0; i < count; ++i) {
                const auto& w = states[i]->work;
                const TextFp8ActivationView act{w.activation.values, w.activation.scales};
                rows[(nt * count) + i] = {act, out(member, i)};
            }
            ++nt;
        }
        const int cols = stage.begin()->first.columns;
        if (packed != nullptr && !exact) {
            check(cudaGetLastError(), "Check draft projection stream status");
            if (const auto st =
                    try_target_fp8_tc(tgts.data(), nt, cols, rows.data(), count, packed, stream)) {
                check_draft(*st, "Run depth-major MTP FP8");
                return;
            }
        }
        if (streaming && (nt == 2 || nt == 3) && stage.begin()[nt - 2].second == Slot::keys &&
            stage.begin()[nt - 1].second == Slot::values) {
            const int kv = nt - 2;
            if (kv == 1) {
                const auto& q = tgts[0];
                const auto& act = states[0]->work.activation;
                check_draft(count == 1
                                ? text_fp8_gemv(q.weight, q.weight_scales, {act.values, act.scales},
                                                q.out_width, cols, rows[0].output, stream)
                                : text_fp8_gemm(q.weight, q.weight_scales, q.out_width, cols,
                                                rows.data(), count, stream),
                            "Run MTP Q");
            }
            check_draft(draft_stream::project_kv(
                            tgts[kv].weight, tgts[kv].weight_scales, tgts[kv + 1].weight,
                            tgts[kv + 1].weight_scales,
                            rows.data() + (static_cast<std::ptrdiff_t>(kv) * count), count, stream),
                        "Run joined MTP KV");
            return;
        }
        nt = 0;
        const int w = exact ? count : draft_wave_rows;
        for (const auto& [wt, member] : stage) {
            if (count == 1) {
                const auto& act = states[0]->work.activation;
                check(text_fp8_gemv(wt.values, wt.scales, {act.values, act.scales}, wt.rows,
                                    wt.columns, out(member, 0), stream),
                      "Run MTP FP8 projection");
            } else {
                for (int f = 0; f < count; f += w)
                    check_draft(
                        text_fp8_gemm(wt.values, wt.scales, wt.rows, wt.columns,
                                      rows.data() + (static_cast<std::ptrdiff_t>(nt) * count) + f,
                                      std::min(count - f, w), stream),
                        "Run batched MTP FP8");
            }
            ++nt;
        }
    }
    void rms(Slot in, const Bf16* wt, bool add_res) const {
        WideVerifyRmsQuantizeRows b{};
        for (int l = 0; l < count; ++l) {
            auto* res = add_res ? out(Slot::residual, l) : nullptr;
            const auto& wk = states[l]->work;
            b.entries[l] = {out(in, l), res, wk.normalized, wk.activation};
        }
        check_draft(verify_rms_quantize_wide(b, count, wt, stream),
                    "Prepare depth-major MTP RMS and FP8");
    }
    void quantize(Slot in, Slot up, int width) const {
        WideVerifyQuantizeRows b{};
        for (int l = 0; l < count; ++l)
            b.entries[l] = {out(in, l), out(up, l), states[l]->work.activation};
        check_draft(verify_quantize_fp8_wide(b, count, width, stream),
                    "Prepare depth-major MTP FP8 activation");
    }
    void append_kv(std::span<const MtpDraftInput> rows, const MtpDraftWeights& m, bool score,
                   bool grp_rope) const {
        const auto& gqa = m.gqa;
        const int n = static_cast<int>(rows.size());
        if (n > 1 && grp_rope) {
            GqaVerifyRows<GqaVerifyPreprocessRow> pre{};
            GqaVerifyRows<GqaVerifyAppendRow> app{};
            for (int l = 0; l < n; ++l) {
                const auto& r = rows[l];
                const auto& s = *states[l];
                const auto& w = s.work;
                const int rot = r.rotary_position < 0 ? r.position : r.rotary_position;
                pre.rows[l] = {w.q_gate, w.keys, w.rope_queries, w.rope_keys, rot};
                app.rows[l] = {s.cache, s.pages, w.rope_keys, w.values, r.position};
            }
            check_draft(
                score ? gqa_verify_preprocess(pre, n, gqa.query_norm, gqa.key_norm, stream,
                                              m.geometry)
                      : draft_verify_preprocess_keys(pre, n, gqa.key_norm, stream, m.geometry),
                score ? "Rotate depth-major MTP Q/K" : "Rotate depth-major MTP keys");
            check_draft(gqa_verify_append(app, n, stream), "Append depth-major MTP MXFP8 KV");
            return;
        }
        for (int l = 0; l < n; ++l)
            states[l]->append(rows[l].position, score, rows[l].mrope, rows[l].rotary_position,
                              stream);
    }
    void run_attn_prep(std::span<const MtpDraftInput> rows, const MtpDraftWeights& m, bool score,
                       bool grp_rope) const {
        rms(Slot::residual, m.input_norm, false);
        const auto& gqa = m.gqa;
        if (score)
            project({{gqa.q_gate, Slot::q_gate}, {gqa.key, Slot::keys}, {gqa.value, Slot::values}});
        else
            project({{gqa.key, Slot::keys}, {gqa.value, Slot::values}});
        append_kv(rows, m, score, grp_rope);
    }
    void run_attn_core(std::span<const MtpDraftInput> rows) const {
        const int w =
            count == draft_attention_batch_rows ? draft_attention_batch_rows : draft_wave_rows;
        std::array<DraftAttentionRow, draft_attention_batch_rows> a;
        for (int f = 0; f < count; f += w) {
            const int sz = std::min(count - f, w);
            for (int i = 0; i < sz; ++i)
                a[i] = draft_attn_row(*states[f + i], rows[f + i].position);
            check_draft(mtp_gqa_attention_batch(a.data(), sz, stream),
                        "Read batched MTP MXFP8 attention");
        }
    }
    void run_attn_out(const MtpDraftWeights& m) const {
        const auto& gqa = m.gqa;
        if (count == 1 && dense_br == nullptr) {
            const auto& wk = states[0]->work;
            check(text_gqa_postgate(1, wk.q_gate, wk.attention, wk.attention, stream, m.geometry),
                  "Gate MTP attention");
            check(text_quantize_fp8(wk.attention, m.geometry.query_heads * mxfp8_head_dim,
                                    wk.activation, stream),
                  "Quantize MTP activation");
        } else {
            GqaVerifyRows<GqaVerifyGateRow> gate{};
            for (int l = 0; l < count; ++l)
                gate.rows[l] = {states[l]->work.q_gate, states[l]->work.attention};
            check_draft(gqa_verify_postgate(gate, count, stream, m.geometry),
                        "Gate depth-major MTP attention");
            quantize(Slot::attention, Slot::none, m.geometry.query_heads * mxfp8_head_dim);
        }
        project({{gqa.output, Slot::branch}});
    }
    void run_attn(std::span<const MtpDraftInput> rows, const MtpDraftWeights& m, bool score,
                  bool grp_rope) const {
        run_attn_prep(rows, m, score, grp_rope);
        if (!score)
            return;
        run_attn_core(rows);
        run_attn_out(m);
    }
    bool run_mlp_fused_tp(const MtpDraftWeights& m, std::uint8_t* packed_buf) const {
        if (packed_buf == nullptr || count < 1 || count > draft_projection_rows)
            return false;
        const int width = intermediate_size / m.shard.world_size;
        const int groups = width / text_fp8_group_size;
        const auto norm_bytes = static_cast<std::size_t>(count) * hidden_size;
        const auto down_bytes = static_cast<std::size_t>(count) * width;
        auto* dv = packed_buf + norm_bytes;
        auto* ds = reinterpret_cast<float*>(dv + down_bytes);
        std::array<TextFp8Activation, draft_projection_rows> ins{};
        std::array<TextFp8Activation, draft_projection_rows> down{};
        for (int l = 0; l < count; ++l) {
            const auto lo = static_cast<std::ptrdiff_t>(l);
            ins[l] = {packed_buf + (lo * hidden_size), states[l]->work.activation.scales};
            down[l] = {dv + (lo * width), ds + (lo * groups)};
        }
        const TextFp8DecodeTarget targets[] = {
            {m.mlp_gate.values, m.mlp_gate.scales, m.mlp_gate.rows, nullptr},
            {m.mlp_up.values, m.mlp_up.scales, m.mlp_up.rows, nullptr},
        };
        const auto res =
            try_target_fp8_gate_up(targets, hidden_size, {ins.data(), down.data()}, count, stream);
        if (!res)
            return false;
        check_draft(*res, "Run fused TP MTP FP8 gate, up, and SwiGLU");
        const TextFp8DecodeTarget dt{
            m.mlp_down.values,
            m.mlp_down.scales,
            m.mlp_down.rows,
            out(Slot::branch, 0),
        };
        std::array<TextFp8Projection, draft_projection_rows> projs{};
        for (int l = 0; l < count; ++l)
            projs[l] = {{down[l].values, down[l].scales}, out(Slot::branch, l)};
        if (count >= 2) {
            if (const auto st = try_target_fp8_tc(&dt, 1, width, projs.data(), count,
                                                  reinterpret_cast<Bf16*>(dv), stream)) {
                check_draft(*st, "Run fused TP MTP FP8 down");
                return true;
            }
        }
        if (count == 1) {
            check(text_fp8_gemv(dt.weight, dt.weight_scales, {down[0].values, down[0].scales},
                                dt.out_width, width, projs[0].output, stream),
                  "Run TP MTP FP8 down");
            return true;
        }
        for (int f = 0; f < count; f += draft_wave_rows)
            check_draft(text_fp8_gemm(dt.weight, dt.weight_scales, dt.out_width, width,
                                      projs.data() + f, std::min(count - f, draft_wave_rows),
                                      stream),
                        "Run fallback TP MTP FP8 down");
        return true;
    }
    void run_mlp(const MtpDraftWeights& m, bool pre_normed = false,
                 std::uint8_t* packed_buf = nullptr) const {
        if (pre_normed) {
            if (run_mlp_fused_tp(m, packed_buf))
                return;
            for (int l = 0; l < count; ++l)
                copy_cuda_async(states[l]->work.activation.values,
                                packed_buf + (static_cast<std::ptrdiff_t>(l) * hidden_size),
                                hidden_size, cudaMemcpyDeviceToDevice, stream,
                                "Copy fused TP MTP activation");
        } else {
            rms(Slot::branch, m.attention_norm, true);
        }
        project({{m.mlp_gate, Slot::gate}, {m.mlp_up, Slot::up}});
        quantize(Slot::gate, Slot::up, intermediate_size / m.shard.world_size);
        project({{m.mlp_down, Slot::branch}});
    }
    void norm_out(const Bf16* wt) const {
        if (count == 1 && dense_br == nullptr && dense_res == nullptr) {
            const auto& w = states[0]->work;
            check(
                text_rms_norm(w.branch, w.residual, wt, hidden_size, w.normalized, nullptr, stream),
                "Normalize MTP output");
            return;
        }
        DraftRmsRows rows{};
        for (int l = 0; l < count; ++l)
            rows.rows[l] = {
                out(Slot::branch, l),
                out(Slot::residual, l),
                states[l]->work.normalized,
            };
        check_draft(normalize_draft_output(rows, wt, count, stream),
                    "Normalize depth-major MTP output");
    }
};
namespace {
std::array<MtpDraftRequest*, draft_projection_rows> bind_wave_states(const MtpDraftInput* rows,
                                                                     int count) {
    std::array<MtpDraftRequest*, draft_projection_rows> states{};
    const auto* weights = rows[0].request->weights.get();
    for (int i = 0; i < count; ++i) {
        auto& st = *rows[i].request;
        st.validate(rows[i].position, rows[i].token, rows[i].hidden);
        if (st.weights.get() != weights ||
            std::find(states.begin(), states.begin() + i, &st) != states.begin() + i)
            throw std::invalid_argument("Invalid MTP draft wave lanes");
        states[i] = &st;
    }
    return states;
}
void run_wave_impl(MtpDraftInput* rows, int count, bool score, cudaStream_t stream, bool defer,
                   Bf16* packed = nullptr, bool exact = false,
                   const ConstraintWorkspace* scratch = nullptr,
                   const ConstraintCandidates* allowed = nullptr, const Bf16* feat = nullptr) {
    if (count == 0)
        return;
    if (rows == nullptr || count < 0 ||
        (count > draft_wave_rows && (packed == nullptr || count > draft_projection_rows)))
        throw std::invalid_argument("Invalid MTP draft wave size");
    auto states = bind_wave_states(rows, count);
    const auto& m = *states[0]->weights;
    const bool grp_rope = count > 1 && can_group_rope(rows, count);
    try {
        const bool streaming =
            use_streaming((count == 1 || count == 2) && packed == nullptr && m.streaming, stream);
        DraftBatch batch{states.data(), count, packed, stream, exact, streaming};
        batch.prepare_fc(rows, m, nullptr, feat);
        batch.run_attn({rows, static_cast<std::size_t>(count)}, m, score, grp_rope);
        if (score) {
            batch.run_mlp(m);
            batch.norm_out(m.final_norm);
            if (!defer) {
                if (count == 1) {
                    project_draft_scores(states.data(), 1,
                                         m.quantized_head != nullptr && allowed == nullptr, stream);
                    select_draft_single(*states[0], stream, scratch, allowed);
                } else {
                    project_draft_scores(states.data(), count, m.quantized_head != nullptr, stream);
                    select_draft_wave(states.data(), count, stream);
                }
            }
        }
    } catch (...) {
        for (int i = 0; i < count; ++i)
            states[i]->failed = true;
        throw;
    }
    for (int i = 0; i < count; ++i) {
        ++states[i]->prefix;
        rows[i].hidden = score ? states[i]->work.normalized : nullptr;
    }
}
bool bind_tp_rows(MtpDraftInput* const (&inputs)[2], int rank, MtpDraftRequest** states,
                  int count) {
    const auto* rows = inputs[rank];
    const auto* primary = inputs[0];
    if (rows[0].request == nullptr)
        throw std::invalid_argument("Missing MTP rank");
    const auto* weights = rows[0].request->weights.get();
    if (weights->shard.world_size != 2 || weights->shard.rank != rank)
        throw std::invalid_argument("Invalid tensor-parallel MTP weights");
    bool grp = true;
    for (int l = 0; l < count; ++l) {
        const auto& r = rows[l];
        if (r.request == nullptr || r.position != primary[l].position ||
            r.token != primary[l].token)
            throw std::invalid_argument("Mismatched tensor-parallel MTP input");
        auto* st = r.request;
        st->validate(r.position, r.token, r.hidden);
        if (st->weights.get() != weights || std::find(states, states + l, st) != states + l)
            throw std::invalid_argument("Invalid tensor-parallel MTP lane");
        states[l] = st;
        grp &= r.mrope == nullptr &&
               (r.rotary_position < 0 ? r.position : r.rotary_position) < text_attention_max_tokens;
    }
    return grp;
}
struct CachedTpDraftDepth {
    int device = -1;
    const std::uint8_t* weight = nullptr;
    const std::uint8_t* packed = nullptr;
    int vocab_rows = 0;
    bool attempted = false;
    DraftDepthScratch scratch{};
};
void score_tp_rank(MtpDraftRequest* const* states, int count, const MtpDraftWeights& m,
                   cudaStream_t stream, std::uint8_t* packed, bool int8, bool wide,
                   const ConstraintCandidates* const* allowed) {
    const DeviceScope scope(m.device);
    bool projected = false;
    if (wide && packed != nullptr) {
        thread_local std::array<CachedTpDraftDepth, 2> cache{};
        auto& entry = cache[static_cast<std::size_t>(m.shard.rank)];
        if (entry.device != m.device || entry.weight != m.quantized_head ||
            entry.packed != packed || entry.vocab_rows != m.lm_head.rows) {
            entry = {m.device, m.quantized_head, packed, m.lm_head.rows, true, {}};
            entry.scratch.activation = packed;
            entry.scratch.maxima = reinterpret_cast<float*>(
                packed + (std::ptrdiff_t{decoder_batch_max_lanes} * hidden_size));
            if (const auto st = prepare_draft_depth(entry.scratch, m.quantized_head, true, stream,
                                                    m.lm_head.rows))
                check(*st, "Prepare rank-local INT8 MTP vocabulary head");
            else
                entry.scratch.ready = false;
        }
        if (entry.scratch.ready) {
            DraftDepthRows in{};
            for (int l = 0; l < count; ++l) {
                const auto& w = states[l]->work;
                in.row[l] = {w.normalized, w.activation.values, w.activation.scales, w.logits};
            }
            if (count <= draft_depth_winner_rows && entry.scratch.fused_winner &&
                std::all_of(states, states + count, [stream](MtpDraftRequest* r) {
                    return r->prepare_mapped_score(stream);
                })) {
                std::array<TextLogitCandidate*, draft_depth_winner_rows> winners{};
                for (int l = 0; l < count; ++l)
                    winners[l] = states[l]->device_score;
                check(score_draft_depth_fused(entry.scratch, m.quantized_head_maxima, in, count,
                                              winners.data(), stream, m.lm_head.rows),
                      "Score fused rank-local INT8 MTP vocabulary head");
                for (int l = 0; l < count; ++l) {
                    states[l]->mapped_score = states[l]->scored = states[l]->int8_score = true;
                    states[l]->constrained_score = states[l]->retried_score = false;
                }
                return;
            }
            check(project_draft_depth(entry.scratch, m.quantized_head_maxima, in, count, stream,
                                      m.lm_head.rows),
                  "Run rank-local INT8 MTP vocabulary head");
            projected = true;
        }
    }
    MtpDraftRequest* unc[draft_wave_rows];
    for (int f = 0; f < count; f += draft_wave_rows) {
        int sz = 0;
        for (int l = f; l < std::min(count, f + draft_wave_rows); ++l) {
            states[l]->retried_score = false;
            if (allowed != nullptr && allowed[l] != nullptr)
                project_draft_scores(&states[l], 1, false, stream, m.vocab_begin);
            else
                unc[sz++] = states[l];
        }
        if (sz != 0) {
            if (!projected)
                project_draft_scores(unc, sz, int8, stream);
            select_draft_wave(unc, sz, stream, true, int8);
        }
    }
}
int collect_repairs(std::span<const DraftRepairs> repairs, int depth, MtpDraftInput* rows) {
    int sz = 0;
    for (const auto& r : repairs) {
        if (r[depth].request != nullptr)
            rows[sz++] = r[depth];
    }
    return sz;
}
}
const Bf16* MtpDraftRequest::enqueue(int pos, int tok, const Bf16* hidden, bool score,
                                     cudaStream_t stream, const ConstraintWorkspace* scratch,
                                     const ConstraintCandidates* allowed,
                                     const MropePosition* mrope, int rot, const Bf16* feat) {
    MtpDraftInput row{this, pos, tok, hidden, mrope, rot};
    run_wave_impl(&row, 1, score, stream, false, nullptr, false, scratch, allowed, feat);
    return row.hidden;
}
void MtpDraftRequest::enqueue_wave(MtpDraftInput* rows, int count, bool score,
                                   cudaStream_t stream) {
    run_wave_impl(rows, count, score, stream, false);
}
bool MtpDraftRequest::prepare_depth(MtpDraftRequest& lane, DraftDepthScratch& scratch,
                                    std::uint8_t* activation, bool tp, cudaStream_t stream) {
    const auto& m = *lane.weights;
    if (m.quantized_head == nullptr || activation == nullptr)
        return false;
    if (scratch.activation == activation)
        return scratch.ready;
    constexpr auto max_off = static_cast<std::size_t>(decoder_batch_max_lanes) * hidden_size;
    static_assert(static_cast<std::size_t>(wide_mtp_rows) * intermediate_size >=
                  max_off + (decoder_batch_max_lanes * sizeof(float)) + draft_depth_winner_bytes);
    scratch.activation = activation;
    scratch.maxima = reinterpret_cast<float*>(activation + max_off);
    const auto st = prepare_draft_depth(scratch, m.quantized_head, tp, stream);
    if (st && *st != cudaSuccess) {
        scratch.activation = nullptr;
        check(*st, "Prepare depth-major INT8 MTP vocabulary projection");
    }
    return scratch.ready = st.has_value();
}
namespace {
void score_depth_rows(std::span<MtpDraftRequest*> active,
                      const std::array<int, decoder_batch_max_lanes / draft_wave_rows>& pkt_sz,
                      int count, const DraftDepthScratch& scratch, const DraftDepthRows& vocab,
                      cudaStream_t stream) {
    const int n_act = static_cast<int>(active.size());
    const auto& m = *active[0]->weights;
    if (n_act >= 1 && n_act <= draft_depth_winner_rows && scratch.fused_winner &&
        std::all_of(active.begin(), active.end(),
                    [stream](MtpDraftRequest* r) { return r->prepare_mapped_score(stream); })) {
        std::array<TextLogitCandidate*, draft_depth_winner_rows> winners{};
        for (int i = 0; i < n_act; ++i)
            winners[i] = active[i]->device_score;
        check(score_draft_depth_fused(scratch, m.quantized_head_maxima, vocab, n_act,
                                      winners.data(), stream),
              "Score fused draft vocabulary");
        for (int i = 0; i < n_act; ++i) {
            active[i]->mapped_score = active[i]->scored = active[i]->int8_score = true;
            active[i]->constrained_score = active[i]->retried_score = false;
        }
        return;
    }
    check(project_draft_depth(scratch, m.quantized_head_maxima, vocab, n_act, stream),
          "Run depth-major INT8 MTP vocabulary projection");
    int off = 0;
    for (const int sz : pkt_sz) {
        if (sz != 0)
            select_draft_wave(active.data() + off, sz, stream);
        off += sz;
    }
}
void finish_tp_scoring(MtpDraftRequest* (&states)[2][draft_projection_rows],
                       const MtpDraftWeights* const (&models)[2], int count,
                       const cudaStream_t (&streams)[2], std::uint8_t* const (&packed)[2],
                       TensorParallel& group, const ConstraintWorkspace* scratch,
                       const ConstraintCandidates* const* allowed) {
    const bool int8 = models[0]->quantized_head != nullptr && models[1]->quantized_head != nullptr;
    const bool wide =
        int8 && count >= 1 &&
        (allowed == nullptr ||
         std::none_of(allowed, allowed + count, [](const auto* v) { return v != nullptr; }));
    for (int r = 0; r < 2; ++r)
        score_tp_rank(states[r], count, *models[r], streams[r], packed[r], int8, wide, allowed);
    for (int l = 0; allowed != nullptr && l < count; ++l) {
        if (allowed[l] == nullptr)
            continue;
        auto& p = *states[0][l];
        const auto& o = *states[1][l];
        const Bf16* loc[] = {p.work.logits, o.work.logits + models[1]->vocab_begin};
        Bf16* const dst[] = {p.work.logits, o.work.logits};
        group.allgather_bf16(loc, dst, streams, models[0]->lm_head.rows);
        const DeviceScope scope(models[0]->device);
        select_draft_single(p, streams[0], scratch, allowed[l]);
    }
}
void run_sparse_depth_packet(std::span<MtpDraftInput> slice, cudaStream_t stream) {
    std::array<MtpDraftInput, draft_wave_rows> pkt;
    std::array<std::size_t, draft_wave_rows> slots{};
    int sz = 0;
    for (std::size_t i = 0; i < slice.size(); ++i) {
        if (slice[i].request != nullptr) {
            slots[sz] = i;
            pkt[sz++] = slice[i];
        }
    }
    run_wave_impl(pkt.data(), sz, true, stream, true);
    for (int i = 0; i < sz; ++i)
        slice[slots[i]].hidden = pkt[i].hidden;
}
}
void MtpDraftRequest::enqueue_depth(MtpDraftInput* rows, int count,
                                    const DraftDepthScratch& scratch, cudaStream_t stream) {
    if (rows == nullptr || count < 1 || count > decoder_batch_max_lanes)
        throw std::invalid_argument("Invalid wide MTP depth size");
    std::array<MtpDraftRequest*, decoder_batch_max_lanes> active{};
    std::array<int, decoder_batch_max_lanes / draft_wave_rows> pkt_sz{};
    DraftDepthRows vocab{};
    const MtpDraftWeights* wts = nullptr;
    int n_act = 0;
    for (int i = 0; i < count; ++i) {
        if (rows[i].request == nullptr)
            continue;
        auto* st = rows[i].request;
        if (wts == nullptr)
            wts = st->weights.get();
        if (st->weights.get() != wts ||
            std::find(active.begin(), active.begin() + n_act, st) != active.begin() + n_act)
            throw std::invalid_argument("Invalid wide MTP depth lanes");
        st->validate(rows[i].position, rows[i].token, rows[i].hidden);
        const auto& w = st->work;
        vocab.row[n_act] = {w.normalized, w.activation.values, w.activation.scales, w.logits};
        active[n_act++] = st;
        ++pkt_sz[i / draft_wave_rows];
    }
    if (n_act == 0)
        return;
    try {
        for (int f = 0; f < count;) {
            const int g = f / draft_wave_rows;
            const int pr = count == 2 * draft_wave_rows ? count : draft_projection_rows;
            const int ng = pr / draft_wave_rows;
            if (f + pr <= count && std::all_of(pkt_sz.begin() + g, pkt_sz.begin() + g + ng,
                                               [](int sz) { return sz == draft_wave_rows; })) {
                run_wave_impl(rows + f, pr, true, stream, true,
                              reinterpret_cast<Bf16*>(scratch.activation));
                f += pr;
                continue;
            }
            const int len = std::min(draft_wave_rows, count - f);
            run_sparse_depth_packet({rows + f, static_cast<std::size_t>(len)}, stream);
            f += draft_wave_rows;
        }
        score_depth_rows({active.data(), static_cast<std::size_t>(n_act)}, pkt_sz, count, scratch,
                         vocab, stream);
    } catch (...) {
        for (int i = 0; i < n_act; ++i)
            active[i]->failed = true;
        throw;
    }
}
void MtpDraftRequest::repair_wave(const DraftRepairs* repairs, int count, Bf16* packed,
                                  cudaStream_t stream, bool exact) {
    if (repairs == nullptr || count <= 0 ||
        (count > draft_wave_rows &&
         (packed == nullptr || count > draft_projection_rows || count % draft_wave_rows != 0)))
        throw std::invalid_argument("Invalid MTP draft repair size");
    std::array<MtpDraftInput, draft_projection_rows> rows;
    const std::span lanes(repairs, static_cast<std::size_t>(count));
    for (int d = 0; d < decoder_batch_max_mtp_steps; ++d) {
        const int sz = collect_repairs(lanes, d, rows.data());
        if (sz == 0)
            break;
        const bool grp = !exact || ((count == wide_mtp_lanes || count == draft_projection_rows) &&
                                    can_group_rope(rows.data(), sz));
        if (packed != nullptr && sz == count && grp) {
            run_wave_impl(rows.data(), sz, false, stream, false, packed, exact);
        } else if (count <= draft_wave_rows) {
            run_wave_impl(rows.data(), sz, false, stream, false);
        } else {
            for (int f = 0; f < count; f += draft_wave_rows)
                run_wave_impl(rows.data(),
                              collect_repairs(lanes.subspan(f, draft_wave_rows), d, rows.data()),
                              false, stream, false);
        }
    }
}
namespace {
constexpr int max_flat_repair_rows = draft_projection_rows * decoder_batch_max_mtp_steps;
bool fuse_tp_draft_ar(MtpDraftRequest* const (&states)[2][draft_projection_rows], int count,
                      const cudaStream_t (&streams)[2], const TpPartials (&partials)[2],
                      std::uint8_t* const (&packed)[2], TensorParallel& group, const Bf16* w0,
                      const Bf16* w1) {
    if (packed[0] == nullptr || packed[1] == nullptr)
        return false;
    Bf16* reduced[] = {partials[0].hidden, partials[1].hidden};
    const Bf16* gains[] = {w0, w1};
    const auto run_fused = [&]<typename Rows> {
        Rows r[2]{};
        r[0].count = r[1].count = count;
        for (int l = 0; l < count; ++l) {
            const auto off = static_cast<std::ptrdiff_t>(l) * hidden_size;
            for (int k = 0; k < 2; ++k) {
                const auto& wk = states[k][l]->work;
                r[k].entries[l] = {
                    partials[k].attention + off,
                    wk.normalized,
                    packed[k] + off,
                    wk.activation.scales,
                };
            }
        }
        if constexpr (std::is_same_v<Rows, MnnvlRmsQuantizeRows>)
            return group.try_allreduce_rms_quantize(reduced, streams, r, gains);
        else
            return group.try_allreduce_rms_quantize_wide(reduced, streams, r, gains);
    };
    return count <= MnnvlRmsQuantizeRows::size
               ? run_fused.template operator()<MnnvlRmsQuantizeRows>()
               : run_fused.template operator()<MnnvlWideRmsQuantizeRows<wide_mtp_rows>>();
}
void repair_flat_fc(const MtpDraftInput* in, int count, const MtpDraftWeights& m,
                    cudaStream_t stream, Bf16* cat_buf, Bf16* res_buf, Bf16* norm_buf,
                    std::uint8_t* fp8_vals, float* fp8_scales) {
    for (int f = 0; f < count; f += draft_projection_rows) {
        const int chunk = std::min(draft_projection_rows, count - f);
        DraftRmsRows emb{};
        DraftRmsRows hid{};
        for (int l = 0; l < chunk; ++l) {
            auto* cat = cat_buf + (static_cast<std::ptrdiff_t>(f + l) * 2 * hidden_size);
            const auto* erow =
                m.embedding + (static_cast<std::size_t>(in[f + l].token) * hidden_size);
            emb.rows[l] = {erow, nullptr, cat};
            hid.rows[l] = {in[f + l].hidden, nullptr, cat + hidden_size};
        }
        check_draft(
            normalize_draft_inputs({&emb, &hid}, m.embedding_norm, m.hidden_norm, chunk, stream),
            "Normalize flat MTP repair FC inputs");
    }
    check(cudaGetLastError(), "Check flat MTP repair stream status");
    if (const auto st = try_text_bf16_decode_sm100(m.fc.values, cat_buf, m.fc.rows, m.fc.columns,
                                                   count, res_buf, stream)) {
        check_draft(*st, "Run flat BF16 MTP repair FC");
    } else {
        std::array<TextBf16Projection, max_flat_repair_rows> proj{};
        for (int l = 0; l < count; ++l) {
            const auto lo = static_cast<std::ptrdiff_t>(l);
            proj[l] = {cat_buf + (lo * 2 * hidden_size), res_buf + (lo * m.fc.rows)};
        }
        for (int f = 0; f < count; f += draft_wave_rows)
            check_draft(text_bf16_gemm(m.fc.values, m.fc.rows, m.fc.columns, proj.data() + f,
                                       std::min(count - f, draft_wave_rows), stream),
                        "Run fallback flat BF16 MTP repair FC");
    }
    constexpr int fp8_groups = hidden_size / text_fp8_group_size;
    WideVerifyRmsQuantizeRows rms_rows{};
    for (int l = 0; l < count; ++l) {
        const auto ho = static_cast<std::ptrdiff_t>(l) * hidden_size;
        const TextFp8Activation act{
            fp8_vals + ho,
            fp8_scales + (static_cast<std::ptrdiff_t>(l) * fp8_groups),
        };
        rms_rows.entries[l] = {res_buf + ho, nullptr, norm_buf + ho, act};
    }
    check_draft(verify_rms_quantize_wide(rms_rows, count, m.input_norm, stream),
                "Prepare flat MTP repair RMS and FP8");
}
void repair_flat_kv(const MtpDraftInput* in, int count, const MtpDraftWeights& m,
                    cudaStream_t stream, Bf16* res_buf, std::uint8_t* fp8_vals,
                    const float* fp8_scales) {
    constexpr int fp8_groups = hidden_size / text_fp8_group_size;
    const int kv_w = m.geometry.kv_heads * mxfp8_head_dim;
    auto* keys_buf = res_buf;
    auto* vals_buf = keys_buf + (static_cast<std::ptrdiff_t>(count) * kv_w);
    auto* rope_buf = vals_buf + (static_cast<std::ptrdiff_t>(count) * kv_w);
    const TextFp8DecodeTarget tgts[] = {
        {m.gqa.key.values, m.gqa.key.scales, m.gqa.key.rows, keys_buf},
        {m.gqa.value.values, m.gqa.value.scales, m.gqa.value.rows, vals_buf},
    };
    std::array<TextFp8Projection, 2 * static_cast<std::size_t>(max_flat_repair_rows)> kv_rows{};
    for (int l = 0; l < count; ++l) {
        const auto lo = static_cast<std::ptrdiff_t>(l);
        const TextFp8ActivationView act{
            fp8_vals + (lo * hidden_size),
            fp8_scales + (lo * fp8_groups),
        };
        kv_rows[l] = {act, keys_buf + (lo * kv_w)};
        kv_rows[count + l] = {act, vals_buf + (lo * kv_w)};
    }
    const auto st = count >= 2 ? try_target_fp8_tc(tgts, 2, hidden_size, kv_rows.data(), count,
                                                   reinterpret_cast<Bf16*>(fp8_vals), stream)
                               : std::nullopt;
    if (st) {
        check_draft(*st, "Run flat MTP repair KV");
    } else {
        for (int t = 0; t < 2; ++t)
            for (int f = 0; f < count; f += draft_wave_rows)
                check_draft(
                    text_fp8_gemm(tgts[t].weight, tgts[t].weight_scales, tgts[t].out_width,
                                  hidden_size,
                                  kv_rows.data() + (static_cast<std::ptrdiff_t>(t) * count) + f,
                                  std::min(count - f, draft_wave_rows), stream),
                    "Run fallback flat MTP repair KV");
    }
    for (int f = 0; f < count; f += target_split_eager_max_rows) {
        const int chunk = std::min(target_split_eager_max_rows, count - f);
        GqaVerifyRows<GqaVerifyPreprocessRow> pre{};
        for (int l = 0; l < chunk; ++l) {
            const auto& row = in[f + l];
            const auto ko = static_cast<std::ptrdiff_t>(f + l) * kv_w;
            const int rot = row.rotary_position < 0 ? row.position : row.rotary_position;
            pre.rows[l] = {nullptr, keys_buf + ko, nullptr, rope_buf + ko, rot};
        }
        check_draft(draft_verify_preprocess_keys(pre, chunk, m.gqa.key_norm, stream, m.geometry),
                    "Rotate flat MTP repair keys");
    }
    GqaAppR<sm100_verify_max_rows> app{};
    for (int l = 0; l < count; ++l) {
        const auto& row = in[l];
        const auto& st_ref = *row.request;
        const auto ko = static_cast<std::ptrdiff_t>(l) * kv_w;
        app.rows[l] = {st_ref.cache, st_ref.pages, rope_buf + ko, vals_buf + ko, row.position};
    }
    check_draft(gqa_verify_append(app, count, stream), "Append flat MTP repair MXFP8 KV");
}
void commit_tp_rows(MtpDraftRequest* const (&states)[2][draft_projection_rows],
                    MtpDraftInput* const (&rows)[2], int count, bool score) {
    for (int r = 0; r < 2; ++r)
        for (int l = 0; l < count; ++l) {
            auto& st = *states[r][l];
            ++st.prefix;
            if (!score)
                st.scored = false;
            rows[r][l].hidden = score ? st.work.normalized : nullptr;
        }
}
}
void MtpDraftRequest::enqueue_tp(MtpDraftInput* const (&rows)[2], int count, bool score,
                                 const cudaStream_t (&streams)[2], const TpPartials (&partials)[2],
                                 std::uint8_t* const (&packed)[2], TensorParallel& group,
                                 const ConstraintWorkspace* scratch,
                                 const ConstraintCandidates* const* allowed) {
    if (count == 0)
        return;
    if (count < 0 || count > draft_projection_rows || rows[0] == nullptr || rows[1] == nullptr)
        throw std::invalid_argument("Invalid tensor-parallel MTP wave");
    MtpDraftRequest* states[2][draft_projection_rows];
    const MtpDraftWeights* models[2];
    bool grp_rope[2];
    for (int r = 0; r < 2; ++r) {
        grp_rope[r] = bind_tp_rows(rows, r, states[r], count);
        models[r] = states[r][0]->weights.get();
    }
    DraftBatch batch[2] = {
        {states[0], count, reinterpret_cast<Bf16*>(packed[0]), streams[0], false, false},
        {states[1], count, reinterpret_cast<Bf16*>(packed[1]), streams[1], false, false},
    };
    Bf16* const reduced[] = {partials[0].hidden, partials[1].hidden};
    const auto each = [&](const auto& fn) {
        for (int r = 0; r < 2; ++r) {
            const DeviceScope scope(models[r]->device);
            fn(r, *models[r], batch[r], streams[r]);
        }
    };
    const auto elems = static_cast<std::size_t>(count) * hidden_size;
    try {
        each([&](int r, const MtpDraftWeights& m, DraftBatch& b, cudaStream_t) {
            b.prepare_fc(rows[r], m, partials[r].attention);
            b.dense_res = partials[r].attention;
            b.dense_br = partials[r].hidden;
        });
        each([&](int r, const MtpDraftWeights& m, DraftBatch& b, cudaStream_t) {
            b.run_attn_prep({rows[r], static_cast<std::size_t>(count)}, m, score, grp_rope[r]);
        });
        if (score) {
            each([&](int r, const MtpDraftWeights&, DraftBatch& b, cudaStream_t) {
                b.run_attn_core({rows[r], static_cast<std::size_t>(count)});
            });
            each([&](int, const MtpDraftWeights& m, DraftBatch& b, cudaStream_t) {
                b.run_attn_out(m);
            });
            const bool attn_fused =
                fuse_tp_draft_ar(states, count, streams, partials, packed, group,
                                 models[0]->attention_norm, models[1]->attention_norm);
            if (!attn_fused)
                group.allreduce_bf16(reduced, streams, elems);
            each([&](int r, const MtpDraftWeights& m, DraftBatch& b, cudaStream_t) {
                b.run_mlp(m, attn_fused, packed[r]);
            });
            if (!fuse_tp_draft_ar(states, count, streams, partials, packed, group,
                                  models[0]->final_norm, models[1]->final_norm)) {
                group.allreduce_bf16(reduced, streams, elems);
                each([](int, const MtpDraftWeights& m, DraftBatch& b, cudaStream_t) {
                    b.norm_out(m.final_norm);
                });
            }
            finish_tp_scoring(states, models, count, streams, packed, group, scratch, allowed);
        }
    } catch (...) {
        for (const auto& r : states)
            for (int l = 0; l < count; ++l)
                r[l]->failed = true;
        throw;
    }
    commit_tp_rows(states, rows, count, score);
}
void MtpDraftRequest::enqueue_tp_repair_flat(MtpDraftInput* const (&rows)[2], int count,
                                             const cudaStream_t (&streams)[2],
                                             const TpPartials (&partials)[2],
                                             std::uint8_t* const (&packed)[2]) {
    static_assert(max_flat_repair_rows <= sm100_verify_max_rows &&
                  max_flat_repair_rows <= tp_max_forward_lanes);
    static_assert(static_cast<std::size_t>(max_flat_repair_rows) * 2 * hidden_size * sizeof(Bf16) <=
                  static_cast<std::size_t>(max_wide_mtp_rows) * intermediate_size);
    if (count <= 0)
        return;
    if (count > max_flat_repair_rows || rows[0] == nullptr || rows[1] == nullptr)
        throw std::invalid_argument("Invalid flat tensor-parallel MTP repair");
    for (int r = 0; r < 2; ++r) {
        const auto& m = *rows[r][0].request->weights;
        const DeviceScope scope(m.device);
        auto* fp8_scales =
            reinterpret_cast<float*>(packed[r] + (static_cast<std::size_t>(count) * hidden_size));
        repair_flat_fc(rows[r], count, m, streams[r], reinterpret_cast<Bf16*>(packed[r]),
                       partials[r].attention, partials[r].hidden, packed[r], fp8_scales);
        repair_flat_kv(rows[r], count, m, streams[r], partials[r].attention, packed[r], fp8_scales);
    }
    for (auto* const rank_rows : rows)
        for (int l = 0; l < count; ++l) {
            auto& st = *rank_rows[l].request;
            ++st.prefix;
            st.scored = false;
            rank_rows[l].hidden = nullptr;
        }
}
void MtpDraftRequest::seed_tp(MtpDraftInput primary, MtpDraftInput peer, TensorParallel& group,
                              cudaStream_t stream, cudaStream_t peer_stream) {
    MtpDraftInput* const rows[] = {&primary, &peer};
    const cudaStream_t streams[] = {stream, peer_stream};
    const auto& r0 = primary.request->work;
    const auto& r1 = peer.request->work;
    const TpPartials partials[] = {{r0.residual, r0.branch}, {r1.residual, r1.branch}};
    std::uint8_t* const packed[] = {
        reinterpret_cast<std::uint8_t*>(r0.concatenated),
        reinterpret_cast<std::uint8_t*>(r1.concatenated),
    };
    enqueue_tp(rows, 1, false, streams, partials, packed, group);
}
}
