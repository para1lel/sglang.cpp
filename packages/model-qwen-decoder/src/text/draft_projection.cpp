#include "sglang/text/mtp/draft_state.h"

#include "sglang/decoder_verify.h"
#include "sglang/parallel/client.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/mtp/draft_batch_ops.h"
#include "sglang/text/mtp/draft_depth.h"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/target_fp8.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {

using DState = MtpDraftRequest::State;
using DModel = MtpDraftWeights::State;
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
    static DState& state(MtpDraftRequest& r) {
        return *r.state_;
    }
    static const DModel& model(const MtpDraftWeights& w) {
        return *w.state_;
    }

    enum class Slot { none, residual, branch, q_gate, keys, values, gate, up, attention };
    using Proj = std::pair<Fp8Weight, Slot>;

    DState* const* states = nullptr;
    int count = 0;
    Bf16* packed = nullptr;
    cudaStream_t stream = nullptr;
    bool exact = false;
    bool streaming = false;
    Bf16* dense_res = nullptr;
    Bf16* dense_br = nullptr;

    Bf16* out(Slot s, int lane) const {
        const auto off = static_cast<std::size_t>(lane) * hidden_size;
        const auto& w = states[lane]->work;
        switch (s) {
        case Slot::residual:
            return dense_res != nullptr ? dense_res + off : w.residual;
        case Slot::branch:
            return dense_br != nullptr ? dense_br + off : w.branch;
        case Slot::q_gate:
            return w.q_gate;
        case Slot::keys:
            return w.keys;
        case Slot::values:
            return w.values;
        case Slot::gate:
            return w.gate;
        case Slot::up:
            return w.up;
        case Slot::attention:
            return w.attention;
        case Slot::none:
            return nullptr;
        }
        return nullptr;
    }

    bool normalize_grouped_fc(const MtpDraftInput* in, const DModel& m, Bf16* dst) {
        DraftRmsRows emb{};
        DraftRmsRows hid{};
        for (int l = 0; l < count; ++l) {
            auto* cat = packed != nullptr
                            ? packed + (static_cast<std::ptrdiff_t>(l) * 2 * hidden_size)
                            : states[l]->work.concatenated;
            emb.rows[l] = {
                m.embedding + (static_cast<std::size_t>(in[l].token) * hidden_size),
                nullptr,
                cat,
            };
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

    void prepare_fc(const MtpDraftInput* in, const DModel& m, Bf16* dst = nullptr,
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
            proj[l] = {
                cat,
                dst != nullptr ? dst + (static_cast<std::size_t>(l) * m.fc.rows)
                               : states[l]->work.residual,
            };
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
                rows[(nt * count) + i] = {
                    {w.activation.values, w.activation.scales},
                    out(member, i),
                };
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
        for (int l = 0; l < count; ++l)
            b.entries[l] = {
                out(in, l),
                add_res ? out(Slot::residual, l) : nullptr,
                states[l]->work.normalized,
                states[l]->work.activation,
            };
        check_draft(verify_rms_quantize_wide(b, count, wt, stream),
                    "Prepare depth-major MTP RMS and FP8");
    }

    void quantize(Slot in, Slot up, int width) const {
        WideVerifyQuantizeRows b{};
        for (int l = 0; l < count; ++l) {
            const auto& w = states[l]->work;
            b.entries[l] = {out(in, l), out(up, l), w.activation};
        }
        check_draft(verify_quantize_fp8_wide(b, count, width, stream),
                    "Prepare depth-major MTP FP8 activation");
    }

    void prepare_attn(std::span<const MtpDraftInput> rows, const GqaLayer& gqa, bool score,
                      GqaGeometry g, bool grp_rope) const {
        if (score)
            project({{gqa.q_gate, Slot::q_gate}, {gqa.key, Slot::keys}, {gqa.value, Slot::values}});
        else
            project({{gqa.key, Slot::keys}, {gqa.value, Slot::values}});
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
            check_draft(score
                            ? gqa_verify_preprocess(pre, n, gqa.query_norm, gqa.key_norm, stream, g)
                            : draft_verify_preprocess_keys(pre, n, gqa.key_norm, stream, g),
                        score ? "Rotate depth-major MTP Q/K" : "Rotate depth-major MTP keys");
            check_draft(gqa_verify_append(app, n, stream), "Append depth-major MTP MXFP8 KV");
            return;
        }
        for (int l = 0; l < n; ++l)
            states[l]->append(rows[l].position, score, rows[l].mrope, rows[l].rotary_position,
                              stream);
    }

    void read_attn(const MtpDraftInput* rows) const {
        const int w =
            count == draft_attention_batch_rows ? draft_attention_batch_rows : draft_wave_rows;
        std::array<DraftAttentionRow, draft_attention_batch_rows> a;
        for (int f = 0; f < count; f += w) {
            const int sz = std::min(count - f, w);
            for (int i = 0; i < sz; ++i)
                a[i] = states[f + i]->attn_row(rows[f + i].position);
            check_draft(mtp_gqa_attention_batch(a.data(), sz, stream),
                        "Read batched MTP MXFP8 attention");
        }
    }

    void gate_attn(GqaGeometry g) const {
        if (count == 1 && dense_br == nullptr) {
            const auto& w = states[0]->work;
            check(text_gqa_postgate(1, w.q_gate, w.attention, w.attention, stream, g),
                  "Gate MTP attention");
            check(text_quantize_fp8(w.attention, g.query_heads * mxfp8_head_dim, w.activation,
                                    stream),
                  "Quantize MTP activation");
            return;
        }
        GqaVerifyRows<GqaVerifyGateRow> gate{};
        for (int l = 0; l < count; ++l)
            gate.rows[l] = {states[l]->work.q_gate, states[l]->work.attention};
        check_draft(gqa_verify_postgate(gate, count, stream, g), "Gate depth-major MTP attention");
        quantize(Slot::attention, Slot::none, g.query_heads * mxfp8_head_dim);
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

std::array<DState*, draft_projection_rows> bind_wave_states(const MtpDraftInput* rows, int count) {
    std::array<DState*, draft_projection_rows> states{};
    const auto* weights = DraftBatch::state(*rows[0].request).weights.get();
    for (int i = 0; i < count; ++i) {
        auto& st = DraftBatch::state(*rows[i].request);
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
    const auto& m = DraftBatch::model(*states[0]->weights);
    const bool grp_rope = count > 1 && can_group_rope(rows, count);
    try {
        const bool streaming =
            use_streaming((count == 1 || count == 2) && packed == nullptr && m.streaming, stream);
        DraftBatch batch{states.data(), count, packed, stream, exact, streaming};
        batch.prepare_fc(rows, m, nullptr, feat);
        batch.rms(DraftBatch::Slot::residual, m.input_norm, false);
        batch.prepare_attn({rows, static_cast<std::size_t>(count)}, m.gqa, score, m.geometry,
                           grp_rope);
        if (score) {
            batch.read_attn(rows);
            batch.gate_attn(m.geometry);
            batch.project({{m.gqa.output, DraftBatch::Slot::branch}});
            batch.rms(DraftBatch::Slot::branch, m.attention_norm, true);
            batch.project({{m.mlp_gate, DraftBatch::Slot::gate}, {m.mlp_up, DraftBatch::Slot::up}});
            batch.quantize(DraftBatch::Slot::gate, DraftBatch::Slot::up,
                           m.shard.local_intermediate_size());
            batch.project({{m.mlp_down, DraftBatch::Slot::branch}});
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

bool bind_tp_rows(MtpDraftInput* const (&inputs)[2], int rank, DState** states, int count) {
    const auto* rows = inputs[rank];
    const auto* primary = inputs[0];
    if (rows[0].request == nullptr)
        throw std::invalid_argument("Missing MTP rank");
    const auto* weights = DraftBatch::state(*rows[0].request).weights.get();
    const auto& sh = DraftBatch::model(*weights).shard;
    if (sh.world_size != 2 || sh.rank != rank)
        throw std::invalid_argument("Invalid tensor-parallel MTP weights");
    bool grp = true;
    for (int l = 0; l < count; ++l) {
        const auto& r = rows[l];
        if (r.request == nullptr || r.position != primary[l].position ||
            r.token != primary[l].token)
            throw std::invalid_argument("Mismatched tensor-parallel MTP input");
        auto* st = &DraftBatch::state(*r.request);
        st->validate(r.position, r.token, r.hidden);
        if (st->weights.get() != weights || std::find(states, states + l, st) != states + l)
            throw std::invalid_argument("Invalid tensor-parallel MTP lane");
        states[l] = st;
        const int rot = r.rotary_position < 0 ? r.position : r.rotary_position;
        grp &= r.mrope == nullptr && rot < text_attention_max_tokens;
    }
    return grp;
}

void score_tp_rank(DState* const* states, int count, const DModel& m, cudaStream_t stream,
                   std::uint8_t* packed, bool int8, bool wide,
                   const ConstraintCandidates* const* allowed) {
    const DeviceScope scope(m.device);
    bool projected = false;
    if (wide && packed != nullptr) {
        DraftDepthScratch depth;
        depth.activation = packed;
        depth.maxima = reinterpret_cast<float*>(
            packed + (std::ptrdiff_t{decoder_batch_max_lanes} * hidden_size));
        if (const auto st =
                prepare_draft_depth(depth, m.quantized_head, false, stream, m.lm_head.rows)) {
            check(*st, "Prepare rank-local INT8 MTP vocabulary head");
            DraftDepthRows in{};
            for (int l = 0; l < count; ++l) {
                const auto& w = states[l]->work;
                in.row[l] = {w.normalized, w.activation.values, w.activation.scales, w.logits};
            }
            check(project_draft_depth(depth, m.quantized_head_maxima, in, count, stream,
                                      m.lm_head.rows),
                  "Run rank-local INT8 MTP vocabulary head");
            projected = true;
        }
    }
    DState* unc[draft_wave_rows];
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
            select_draft_tp_wave(unc, sz, int8, stream);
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
    const auto& m = *lane.state_->weights->state_;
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

void score_depth_rows(std::span<DState*> active,
                      const std::array<int, decoder_batch_max_lanes / draft_wave_rows>& pkt_sz,
                      int count, const DraftDepthScratch& scratch, const DraftDepthRows& vocab,
                      cudaStream_t stream) {
    const int n_act = static_cast<int>(active.size());
    const auto& m = DraftBatch::model(*active[0]->weights);
    if (count == draft_depth_winner_rows && n_act == draft_depth_winner_rows &&
        scratch.fused_winner && std::all_of(active.begin(), active.end(), [stream](DState* r) {
            return r->prepare_mapped_score(stream);
        })) {
        std::array<TextLogitCandidate*, draft_depth_winner_rows> winners{};
        for (int i = 0; i < draft_depth_winner_rows; ++i)
            winners[i] = active[i]->device_score;
        check(score_draft_depth16(scratch, m.quantized_head_maxima, vocab, winners.data(), stream),
              "Score fused M16 draft vocabulary");
        for (int i = 0; i < draft_depth_winner_rows; ++i) {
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

void finish_tp_scoring(DState* (&states)[2][draft_projection_rows],
                       const DModel* const (&models)[2], int count,
                       const cudaStream_t (&streams)[2], std::uint8_t* const (&packed)[2],
                       TensorParallel& group, const ConstraintWorkspace* scratch,
                       const ConstraintCandidates* const* allowed) {
    const bool int8 = models[0]->quantized_head != nullptr && models[1]->quantized_head != nullptr;
    const bool wide =
        int8 && count >= 2 * draft_wave_rows &&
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
    std::array<DState*, decoder_batch_max_lanes> active{};
    std::array<int, decoder_batch_max_lanes / draft_wave_rows> pkt_sz{};
    DraftDepthRows vocab{};
    const MtpDraftWeights* wts = nullptr;
    int n_act = 0;
    for (int i = 0; i < count; ++i) {
        if (rows[i].request == nullptr)
            continue;
        auto* st = rows[i].request->state_.get();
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

void MtpDraftRequest::enqueue_tp(MtpDraftInput* const (&rows)[2], int count, bool score,
                                 const cudaStream_t (&streams)[2], const TpPartials (&partials)[2],
                                 std::uint8_t* const (&packed)[2], TensorParallel& group,
                                 const ConstraintWorkspace* scratch,
                                 const ConstraintCandidates* const* allowed) {
    if (count == 0)
        return;
    if (count < 0 || count > draft_projection_rows || rows[0] == nullptr || rows[1] == nullptr)
        throw std::invalid_argument("Invalid tensor-parallel MTP wave");
    DState* states[2][draft_projection_rows];
    const DModel* models[2];
    bool grp_rope[2];
    for (int r = 0; r < 2; ++r) {
        grp_rope[r] = bind_tp_rows(rows, r, states[r], count);
        models[r] = states[r][0]->weights->state_.get();
    }
    DraftBatch batch[2] = {
        {states[0], count, reinterpret_cast<Bf16*>(packed[0]), streams[0], false, false},
        {states[1], count, reinterpret_cast<Bf16*>(packed[1]), streams[1], false, false},
    };
    const Bf16* shards[] = {partials[0].attention, partials[1].attention};
    Bf16* reduced[] = {partials[0].hidden, partials[1].hidden};
    const auto each = [&](const auto& fn) {
        for (int r = 0; r < 2; ++r) {
            const DeviceScope scope(models[r]->device);
            fn(r, *models[r], batch[r], streams[r]);
        }
    };
    const auto elems = static_cast<std::size_t>(count) * hidden_size;
    try {
        each([&](int r, const DModel& m, DraftBatch& b, cudaStream_t) {
            b.prepare_fc(rows[r], m, partials[r].attention);
        });
        group.allgather_bf16(shards, reduced, streams, elems / 2);
        each([&](int r, const DModel& m, DraftBatch& b, cudaStream_t s) {
            interleave_draft_fc(reduced[r], partials[r].attention, count, s);
            b.dense_res = partials[r].attention;
            b.dense_br = partials[r].hidden;
            b.rms(DraftBatch::Slot::residual, m.input_norm, false);
            b.prepare_attn({rows[r], static_cast<std::size_t>(count)}, m.gqa, score, m.geometry,
                           grp_rope[r]);
            if (score) {
                b.read_attn(rows[r]);
                b.gate_attn(m.geometry);
                b.project({{m.gqa.output, DraftBatch::Slot::branch}});
            }
        });
        if (score) {
            group.allreduce_bf16(reduced, streams, elems);
            each([](int, const DModel& m, DraftBatch& b, cudaStream_t) {
                b.rms(DraftBatch::Slot::branch, m.attention_norm, true);
                b.project({{m.mlp_gate, DraftBatch::Slot::gate}, {m.mlp_up, DraftBatch::Slot::up}});
                b.quantize(DraftBatch::Slot::gate, DraftBatch::Slot::up,
                           m.shard.local_intermediate_size());
                b.project({{m.mlp_down, DraftBatch::Slot::branch}});
            });
            group.allreduce_bf16(reduced, streams, elems);
            each([](int, const DModel& m, DraftBatch& b, cudaStream_t) {
                b.norm_out(m.final_norm);
            });
            finish_tp_scoring(states, models, count, streams, packed, group, scratch, allowed);
        }
    } catch (...) {
        for (const auto& r : states)
            for (int l = 0; l < count; ++l)
                r[l]->failed = true;
        throw;
    }
    for (int r = 0; r < 2; ++r)
        for (int l = 0; l < count; ++l) {
            auto& st = *states[r][l];
            ++st.prefix;
            if (!score)
                st.scored = false;
            rows[r][l].hidden = score ? st.work.normalized : nullptr;
        }
}

void MtpDraftRequest::seed_tp(MtpDraftInput primary, MtpDraftInput peer, TensorParallel& group,
                              cudaStream_t stream, cudaStream_t peer_stream) {
    MtpDraftInput* const rows[] = {&primary, &peer};
    const cudaStream_t streams[] = {stream, peer_stream};
    const auto& r0 = primary.request->state_->work;
    const auto& r1 = peer.request->state_->work;
    const TpPartials partials[] = {{r0.residual, r0.branch}, {r1.residual, r1.branch}};
    std::uint8_t* const packed[] = {
        reinterpret_cast<std::uint8_t*>(r0.concatenated),
        reinterpret_cast<std::uint8_t*>(r1.concatenated),
    };
    enqueue_tp(rows, 1, false, streams, partials, packed, group);
}
}
