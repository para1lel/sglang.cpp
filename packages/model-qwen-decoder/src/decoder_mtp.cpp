#include "sglang/text/mtp/draft_state.h"

#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_prefill.h"
#include "sglang/decoder_verify.h"
#include "sglang/parallel/client.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/text/mtp/draft_batch_ops.h"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sglang::decoder {
namespace {

bool prepare_streaming(int device) {
    static_cast<void>(require_sm100_device_name(device));
    check(cudaGetLastError(), "Check draft projection setup status");
    const auto st = draft_stream::prepare();
    if (st == cudaSuccess)
        return true;
    const auto rec = cudaGetLastError();
    if (CudaError::terminal(st))
        check(st, "Prepare Blackwell MTP projections");
    if (CudaError::terminal(rec))
        check(rec, "Prepare Blackwell MTP projections");
    return false;
}

void prep_seed_fc(const MtpDraftWeights::State& m, const PrefillProjections& tile,
                  const MtpPrefillBuffers& b, const Bf16* hidden, const Bf16* residual,
                  const Bf16* final_norm, const int* shifted, int pos, const MediaPrefill* media) {
    auto* const s = tile.stream;
    check(text_rms_norm_rows(hidden, residual, final_norm, hidden_size, tile.rows,
                             b.normalized_hidden, nullptr, s),
          "Normalize target prompt rows for MTP");
    check(text_embedding_rows(m.embedding, vocab_size, hidden_size, shifted, tile.rows, b.embedding,
                              s),
          "Gather shifted MTP tokens");
    if (media != nullptr)
        media->substitute(b.embedding, pos + 1, tile.rows, s);
    check(text_rms_norm_pair_rows(b.embedding, b.normalized_hidden, m.embedding_norm, m.hidden_norm,
                                  hidden_size, tile.rows, b.concatenated, s),
          "Normalize and concatenate MTP prefill inputs");
    tile.project_seed_fc(m.fc, b.concatenated, b.embedding);
}
}

void check_draft(cudaError_t direct, const char* op) {
    if (direct == cudaSuccess)
        return;
    const auto rec = cudaGetLastError();
    check(!CudaError::terminal(direct) && CudaError::terminal(rec) ? rec : direct, op);
}

void interleave_draft_fc(const Bf16* gathered, Bf16* out, int rows, cudaStream_t stream) {
    constexpr auto bytes = hidden_size * sizeof(Bf16) / 2;
    for (int r = 0; r < 2; ++r) {
        check(cudaMemcpy2DAsync(out + (r * hidden_size / 2), 2 * bytes,
                                gathered + (r * rows * hidden_size / 2), bytes, bytes, rows,
                                cudaMemcpyDeviceToDevice, stream),
              "Assemble tensor-parallel MTP FC rows");
    }
}

void project_draft_scores(MtpDraftRequest::State* const* batch, int count, bool int8,
                          cudaStream_t stream, int offset) {
    const auto& m = batch[0]->model();
    if (int8) {
        if (count == 1) {
            const auto& w = batch[0]->work;
            check(decode_draft_head_int8(m.quantized_head, m.quantized_head_maxima, w.normalized,
                                         w.activation.values, w.activation.scales, w.logits,
                                         stream),
                  "Run INT8 vocabulary head for MTP");
            return;
        }
        std::array<DraftInt8Projection, draft_wave_rows> p{};
        for (int i = 0; i < count; ++i) {
            const auto& w = batch[i]->work;
            p[i] = {w.normalized, w.activation.values, w.activation.scales, w.logits};
        }
        check(decode_draft_head_int8_batch(m.quantized_head, m.quantized_head_maxima, p.data(),
                                           count, stream, m.lm_head.rows),
              "Run batched INT8 MTP vocabulary head");
        return;
    }
    const auto& head = m.lm_head;
    if (count == 1) {
        check(text_bf16_gemv(head.values, batch[0]->work.normalized, head.rows, head.columns,
                             batch[0]->work.logits + offset, stream),
              "Run shared LM head for MTP");
        return;
    }
    std::array<TextBf16Projection, draft_wave_rows> p{};
    for (int i = 0; i < count; ++i)
        p[i] = {batch[i]->work.normalized, batch[i]->work.logits + offset};
    check(text_bf16_gemm(head.values, head.rows, head.columns, p.data(), count, stream),
          "Run batched BF16 MTP vocabulary head");
}

void select_draft_single(MtpDraftRequest::State& st, cudaStream_t stream,
                         const ConstraintWorkspace* scratch, const ConstraintCandidates* allowed) {
    st.int8_score = st.model().quantized_head != nullptr && allowed == nullptr;
    st.retried_score = st.mapped_score = false;
    st.constrained_score = allowed != nullptr;
    if (allowed != nullptr) {
        select_constrained({st.work.logits, st.work.argmax_scratch, st.work.argmax}, *scratch,
                           *allowed, nullptr, 0, nullptr, stream);
    } else {
        const auto s = st.int8_score
                           ? text_argmax_finite(st.work.logits, vocab_size, st.work.argmax_scratch,
                                                st.work.argmax, stream)
                           : text_argmax(st.work.logits, vocab_size, st.work.argmax_scratch,
                                         st.work.argmax, stream);
        check(s, "Select MTP token");
    }
    copy_cuda_async(&st.memory.transfers().winner, &st.work.argmax->token_id, sizeof(int),
                    cudaMemcpyDeviceToHost, stream, "Copy MTP token");
    st.scored = true;
}

void select_draft_wave(MtpDraftRequest::State* const* batch, int count, cudaStream_t stream) {
    const bool int8 = batch[0]->model().quantized_head != nullptr;
    if (count > 1 && std::all_of(batch, batch + count, [stream](MtpDraftRequest::State* r) {
            return r->prepare_mapped_score(stream);
        })) {
        DraftArgmaxRows winners{};
        for (int i = 0; i < count; ++i) {
            auto& r = *batch[i];
            winners.rows[i] = {r.work.logits, r.work.argmax_scratch, r.device_score};
            r.mapped_score = r.scored = true;
            r.int8_score = int8;
            r.constrained_score = r.retried_score = false;
        }
        check(draft_argmax_wave(winners, count, vocab_size, int8, stream),
              "Select grouped MTP draft winners");
        return;
    }
    for (int i = 0; i < count; ++i)
        select_draft_single(*batch[i], stream, nullptr, nullptr);
}

void select_draft_tp_wave(MtpDraftRequest::State* const* batch, int count, bool int8,
                          cudaStream_t stream) {
    const int width = batch[0]->model().lm_head.rows;
    DraftArgmaxRows w{};
    for (int i = 0; i < count; ++i) {
        auto& r = *batch[i];
        r.mapped_score = r.prepare_mapped_score(stream);
        r.scored = true;
        r.int8_score = int8;
        r.constrained_score = false;
        w.rows[i] = {
            r.work.logits,
            r.work.argmax_scratch,
            r.mapped_score ? r.device_score : r.work.argmax,
        };
    }
    if (count > 1) {
        check(draft_argmax_wave(w, count, width, int8, stream), "Select rank-local MTP winners");
    } else {
        const auto& r = w.rows[0];
        check(int8 ? text_argmax_finite(r.logits, width, r.scratch, r.winner, stream)
                   : text_argmax(r.logits, width, r.scratch, r.winner, stream),
              "Select rank-local MTP winner");
    }
    for (int i = 0; i < count; ++i) {
        if (!batch[i]->mapped_score)
            copy_cuda_async(&batch[i]->retry_winner, batch[i]->work.argmax,
                            sizeof(TextLogitCandidate), cudaMemcpyDeviceToHost, stream,
                            "Copy rank-local MTP winner");
    }
}

MtpDraftWeights::State::State(const std::filesystem::path& dir, int dev,
                              std::shared_ptr<const Allocations> tw, const Bf16* emb,
                              Bf16Weight head, WeightSharding sh)
    : device(dev), shard(sh), geometry{sh.local_query_heads(), sh.local_kv_heads()},
      vocab_begin(vocab_size * sh.rank / std::max(1, sh.world_size)), target_weights(std::move(tw)),
      memory(dev), embedding(emb) {
    shard.validate();
    if (!target_weights || embedding == nullptr)
        throw std::invalid_argument("Invalid MTP target embedding");
    const int vrows = (vocab_size * (shard.rank + 1) / shard.world_size) - vocab_begin;
    DeviceScope scope(device);
    streaming = shard.single_rank() && prepare_streaming(device);
    auto& ckpt = memory.transfers().checkpoint;
    ckpt = std::make_unique<Checkpoint>(dir);
    memory.open_stream();
    QwenWeightUpload up(*ckpt, memory, memory.stream());
    const bool primary = shard.primary_rank();
    if (primary) {
        if (head.values == nullptr || head.rows != vocab_size || head.columns != hidden_size)
            throw std::invalid_argument("Invalid shared MTP target LM head");
        lm_head = {head.values, vrows, hidden_size};
    } else {
        lm_head =
            up.bf16_matrix_rows("lm_head.weight", vocab_size, hidden_size, vocab_begin, vrows);
    }
    embedding_norm = up.bf16("mtp.pre_fc_norm_embedding.weight", {hidden_size});
    hidden_norm = up.bf16("mtp.pre_fc_norm_hidden.weight", {hidden_size});
    const int rc = hidden_size / shard.world_size;
    fc = up.bf16_matrix_rows("mtp.fc.weight", hidden_size, 2 * hidden_size, shard.rank * rc, rc);
    input_norm = up.bf16("mtp.layers.0.input_layernorm.weight", {hidden_size});
    attention_norm = up.bf16("mtp.layers.0.post_attention_layernorm.weight", {hidden_size});
    gqa = load_qwen_gqa(up, shard, "mtp.layers.0.self_attn.");
    std::tie(mlp_gate, mlp_up, mlp_down) = load_qwen_mlp(up, shard, "mtp.layers.0.");
    final_norm = up.bf16("mtp.norm.weight", {hidden_size});
    const int i8rows = primary ? vocab_size : vrows;
    auto* vals = memory.allocate<std::uint8_t>(static_cast<std::size_t>(i8rows) * hidden_size);
    auto* max_d = memory.allocate<float>(i8rows);
    check(quantize_draft_head_int8(lm_head.values, i8rows, vals, max_d, memory.stream()),
          "Quantize MTP vocabulary head");
    quantized_head = vals;
    quantized_head_maxima = max_d;
    if (primary)
        shared_vocab = prepare_tc_vocab(lm_head.values, vals, max_d, memory);
    memory.close_stream();
    std::vector<float> maxima(i8rows);
    check(cudaMemcpy(maxima.data(), max_d, maxima.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "Read INT8 MTP vocabulary row maxima");
    for (int t = 0; t < i8rows; ++t) {
        if (!std::isfinite(maxima[t]))
            throw std::runtime_error("Nonfinite INT8 MTP vocabulary weight at token " +
                                     std::to_string(vocab_begin + t));
    }
    scope.restore();
}

DraftWork::DraftWork(Allocations& mem, WeightSharding sh, int vrows, const Bf16* emb)
    : staged_embedding(reinterpret_cast<std::uintptr_t>(emb) % alignof(uint4) != 0
                           ? mem.allocate<Bf16>(hidden_size)
                           : nullptr),
      concatenated(mem.allocate<Bf16>(std::size_t{2} * hidden_size)),
      residual(mem.allocate<Bf16>(hidden_size)), normalized(mem.allocate<Bf16>(hidden_size)),
      branch(mem.allocate<Bf16>(hidden_size)), q_gate(mem.allocate<Bf16>(sh.local_q_gate_width())),
      keys(mem.allocate<Bf16>(sh.local_gqa_kv_width())),
      values(mem.allocate<Bf16>(sh.local_gqa_kv_width())),
      rope_queries(mem.allocate<Bf16>(sh.local_q_width())),
      rope_keys(mem.allocate<Bf16>(sh.local_gqa_kv_width())),
      attention(mem.allocate<Bf16>(sh.local_q_width())),
      gate(mem.allocate<Bf16>(sh.local_intermediate_size())),
      up(mem.allocate<Bf16>(sh.local_intermediate_size())),
      score_storage(mem.allocate<float>(score_floats)),
      logits(reinterpret_cast<Bf16*>(score_storage)),
      activation{
          mem.allocate<std::uint8_t>(sh.local_intermediate_size()),
          mem.allocate<float>(text_fp8_group_count(sh.local_intermediate_size())),
      },
      argmax_scratch(mem.allocate<TextLogitCandidate>(
          text_argmax_scratch_count(sh.primary_rank() ? vocab_size : vrows))),
      argmax(mem.allocate<TextLogitCandidate>(1)) {
}

ExactGqaWorkspace DraftWork::scores(GqaGeometry g) const {
    const int n = score_floats * g.query_heads / mxfp8_query_heads;
    return {score_storage, n / g.query_heads};
}

MtpDraftRequest::State::State(std::shared_ptr<const MtpDraftWeights> w, int cap,
                              RequestBlockCache* bc, PrefixStorage st)
    : weights(std::move(w)), resident_pages(std::move(st.pages)),
      memory(weights->state_->device, bc),
      work(memory, weights->state_->shard, weights->state_->lm_head.rows,
           weights->state_->embedding),
      capacity(cap), pages{} {
    const int np = (cap + mxfp8_page_size - 1) / mxfp8_page_size;
    auto* table = memory.allocate<std::int32_t>(np);
    pages = {table, np};
    auto& hp = memory.transfers().logical_pages;
    hp.resize(np);
    memory.open_stream();
    if (st.slab != nullptr) {
        cache = st.slab->cache({st.slab_rank});
        for (int i = 0; i < np; ++i)
            hp[i] = *resident_pages.at(i);
        const int r = st.reuse->draft_private_from;
        if (r % mxfp8_page_size != 0) {
            const int tail = r / mxfp8_page_size;
            st.slab->copy_tail(st.slab_rank,
                               {hp[tail], *st.reuse->draft.at(tail), r % mxfp8_page_size},
                               memory.stream());
        }
    } else {
        const int h = weights->state_->geometry.kv_heads;
        const auto el = static_cast<std::size_t>(np) * mxfp8_page_size * h;
        const auto pay = el * mxfp8_head_dim;
        const auto sc = el * mxfp8_groups;
        auto* base = memory.allocate_cache<std::uint8_t>(2 * (pay + sc));
        cache = {base, base + pay, base + (2 * pay), base + (2 * pay) + sc, np, h};
        std::iota(hp.begin(), hp.end(), 0);
    }
    copy_cuda_async(table, hp.data(), hp.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                    memory.stream(), "Upload MTP KV page table");
    memory.close_stream();
}

void MtpDraftRequest::State::validate(int pos, int tok, const Bf16* hidden) const {
    if (failed)
        throw std::logic_error("MTP draft request failed");
    if (pos != prefix || pos >= capacity || tok < 0 || tok >= vocab_size || hidden == nullptr)
        throw std::invalid_argument("Invalid MTP draft input");
}

const MtpDraftWeights::State& MtpDraftRequest::State::model() const {
    return *weights->state_;
}

DraftAttentionRow MtpDraftRequest::State::attn_row(int pos) {
    return {
        cache,
        pages,
        pos,
        work.rope_queries,
        work.attention,
        work.scores(weights->state_->geometry),
    };
}

int MtpDraftRequest::State::score_token() const {
    const auto& tr = memory.transfers();
    const auto* h = static_cast<const TextLogitCandidate*>(tr.verification_results.get());
    return mapped_score ? h->token_id : tr.winner;
}

TextLogitCandidate MtpDraftRequest::State::tp_winner() const {
    auto w =
        mapped_score
            ? *static_cast<const TextLogitCandidate*>(memory.transfers().verification_results.get())
            : retry_winner;
    const auto& m = *weights->state_;
    w.token_id = (w.token_id >= 0 && w.token_id < m.lm_head.rows) ? w.token_id + m.vocab_begin : -1;
    return w;
}

bool MtpDraftRequest::State::prepare_mapped_score(cudaStream_t stream) {
    if (device_score != nullptr)
        return true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &cap), "Check MTP draft capture status");
    if (cap != cudaStreamCaptureStatusNone)
        return false;
    auto owner = prepare_verification_winners(1);
    if (!owner)
        return false;
    void* dev = nullptr;
    check(cudaHostGetDevicePointer(&dev, owner.get(), 0), "Map MTP draft winner storage");
    memory.transfers().verification_results = std::move(owner);
    device_score = static_cast<TextLogitCandidate*>(dev);
    return true;
}

void MtpDraftRequest::State::embed(int tok, const Bf16* hidden, cudaStream_t stream,
                                   const Bf16* feat) {
    const auto& m = *weights->state_;
    const auto* e = feat;
    if (e == nullptr) {
        if (work.staged_embedding != nullptr) {
            check(text_embedding(m.embedding, vocab_size, hidden_size, tok, work.staged_embedding,
                                 stream),
                  "Look up shifted MTP token");
            e = work.staged_embedding;
        } else {
            e = m.embedding + (static_cast<std::size_t>(tok) * hidden_size);
        }
    }
    check(text_rms_norm(e, nullptr, m.embedding_norm, hidden_size, work.concatenated, nullptr,
                        stream),
          "Normalize MTP embedding");
    check(text_rms_norm(hidden, nullptr, m.hidden_norm, hidden_size,
                        work.concatenated + hidden_size, nullptr, stream),
          "Normalize MTP hidden");
}

void MtpDraftRequest::State::append(int pos, bool score, const MropePosition* mrope, int rot,
                                    cudaStream_t stream) {
    const auto& m = *weights->state_;
    const int r = rot < 0 ? pos : rot;
    if (score) {
        check(mrope != nullptr
                  ? mrope_gqa_preprocess(mrope, 1, work.q_gate, work.keys, m.gqa.query_norm,
                                         m.gqa.key_norm, work.rope_queries, work.rope_keys, stream,
                                         m.geometry)
                  : text_gqa_preprocess(r, 1, work.q_gate, work.keys, m.gqa.query_norm,
                                        m.gqa.key_norm, work.rope_queries, work.rope_keys, stream,
                                        m.geometry),
              "Rotate MTP Q/K");
    } else {
        check(mrope != nullptr ? mrope_gqa_preprocess_keys(mrope, 1, work.keys, m.gqa.key_norm,
                                                           work.rope_keys, stream, m.geometry)
                               : text_gqa_preprocess_keys(r, 1, work.keys, m.gqa.key_norm,
                                                          work.rope_keys, stream, m.geometry),
              "Rotate MTP key");
    }
    check(mxfp8_kv_append(cache, pages, pos, 1, work.rope_keys, work.values, stream, m.geometry),
          "Append MTP MXFP8 KV");
}

void MtpDraftRequest::State::append_prefill(int first, int n, const MtpPrefillBuffers& b,
                                            cudaStream_t stream, const MediaPrefill* media) {
    const auto& m = *weights->state_;
    check(media != nullptr
              ? mrope_gqa_preprocess_keys(media->positions + first, n, b.keys, m.gqa.key_norm,
                                          b.rope_keys, stream, m.geometry)
              : text_gqa_preprocess_keys(first, n, b.keys, m.gqa.key_norm, b.rope_keys, stream,
                                         m.geometry),
          "Rotate MTP prefill keys");
    check(mxfp8_kv_append(cache, pages, first, n, b.rope_keys, b.values, stream, m.geometry),
          "Append MTP prefill MXFP8 KV");
    prefix += n;
    scored = false;
}

MtpDraftWeights::MtpDraftWeights(const std::filesystem::path& ckpt, int dev,
                                 std::shared_ptr<const Allocations> tw, const Bf16* emb,
                                 Bf16Weight head, WeightSharding sh)
    : state_(std::make_unique<State>(ckpt, dev, std::move(tw), emb, head, sh)) {
}

MtpDraftWeights::~MtpDraftWeights() = default;
std::size_t MtpDraftWeights::device_allocation_bytes() const {
    return state_->memory.bytes();
}
int MtpDraftWeights::vocab_begin() const {
    return state_->vocab_begin;
}
int MtpDraftWeights::vocab_rows() const {
    return state_->lm_head.rows;
}
int MtpDraftWeights::kv_heads() const {
    return state_->geometry.kv_heads;
}
std::shared_ptr<const TcVocabWeights> MtpDraftWeights::shared_vocab() const {
    return state_->shared_vocab;
}

MtpDraftRequest::MtpDraftRequest(std::shared_ptr<const MtpDraftWeights> w, int cap,
                                 RequestBlockCache* bc)
    : MtpDraftRequest(std::move(w), cap, bc, {}) {
}

MtpDraftRequest::MtpDraftRequest(std::shared_ptr<const MtpDraftWeights> w, int cap,
                                 RequestBlockCache* bc, PrefixStorage st) {
    if (!w || cap < 1 || cap > text_attention_max_tokens)
        throw std::invalid_argument("Invalid MTP draft weights or capacity");
    DeviceScope scope(w->state_->device);
    state_ = std::make_unique<State>(std::move(w), cap, bc, std::move(st));
    scope.restore();
}

MtpDraftRequest::~MtpDraftRequest() = default;
void MtpDraftRequest::recycle_after_completion() {
    state_->memory.recycle_after_completion();
}
int MtpDraftRequest::valid_prefix() const {
    return state_->prefix;
}
int MtpDraftRequest::kv_elements_per_row() const {
    return state_->cache.kv_heads * mxfp8_head_dim;
}
const PrefixPages& MtpDraftRequest::resident_prefix_pages() const {
    return state_->resident_pages;
}
void MtpDraftRequest::commit_restored_prefix(int rows) {
    state_->prefix = rows;
}
std::size_t MtpDraftRequest::device_allocation_bytes() const {
    return state_->memory.bytes();
}

void MtpDraftRequest::rewind(int valid_tokens) {
    if (state_->failed)
        throw std::logic_error("MTP draft request failed");
    if (valid_tokens < 0 || valid_tokens > state_->prefix)
        throw std::invalid_argument("Invalid MTP draft rewind");
    state_->prefix = valid_tokens;
}

bool MtpDraftRequest::retry_invalid_tp(MtpDraftRequest& primary, MtpDraftRequest& peer,
                                       const cudaStream_t (&streams)[2]) {
    State* const pair[] = {primary.state_.get(), peer.state_.get()};
    if (!pair[0]->int8_score ||
        (pair[0]->tp_winner().token_id >= 0 && pair[1]->tp_winner().token_id >= 0))
        return false;
    static_cast<void>(std::fputs(
        "INT8 MTP scores are invalid; retrying draft vocabulary head in BF16\n", stderr));
    for (int r = 0; r < 2; ++r) {
        const DeviceScope scope(pair[r]->weights->state_->device);
        project_draft_scores(&pair[r], 1, false, streams[r]);
        select_draft_tp_wave(&pair[r], 1, false, streams[r]);
        pair[r]->retried_score = true;
    }
    return true;
}

int MtpDraftRequest::read_tp_token(MtpDraftRequest& primary, MtpDraftRequest& peer) {
    const auto& r0 = *primary.state_;
    const auto& r1 = *peer.state_;
    if (r0.constrained_score)
        return primary.read_token();
    if (r0.failed || r1.failed || !r0.scored || !r1.scored)
        throw std::logic_error("MTP draft ranks have no completed score to read");
    const auto a = r0.tp_winner();
    const auto b = r1.tp_winner();
    const auto w = a.token_id >= 0 && (b.token_id < 0 || a.score >= b.score) ? a : b;
    if (r0.retried_score && (w.token_id < 0 || !std::isfinite(w.score)))
        return -1;
    if (w.token_id < 0)
        throw std::runtime_error("MTP argmax did not return a valid token ID");
    return w.token_id;
}

int MtpDraftRequest::read_token() const {
    if (state_->failed || !state_->scored)
        throw std::logic_error("MTP draft has no completed score to read");
    if (state_->retried_score) {
        const auto& w = state_->retry_winner;
        if (w.token_id < 0 || w.token_id >= vocab_size || !std::isfinite(w.score)) {
            static_cast<void>(std::fputs(
                "INT8 MTP BF16 retry has no finite winner; dropping proposal\n", stderr));
            return -1;
        }
        return w.token_id;
    }
    const int tok = state_->score_token();
    if (tok == -1 && state_->constrained_score)
        return -1;
    if (tok < 0 || tok >= vocab_size)
        throw std::runtime_error("MTP argmax did not return a valid token ID");
    return tok;
}

bool MtpDraftRequest::retry_invalid_int8(cudaStream_t stream) {
    auto& st = *state_;
    if (!st.int8_score)
        return false;
    if (const int tok = st.score_token(); tok >= 0 && tok < vocab_size)
        return false;
    static_cast<void>(std::fputs(
        "INT8 MTP scores are invalid; retrying draft vocabulary head in BF16\n", stderr));
    State* const ptrs[] = {&st};
    project_draft_scores(ptrs, 1, false, stream);
    check(text_argmax(st.work.logits, vocab_size, st.work.argmax_scratch, st.work.argmax, stream),
          "Select BF16 MTP retry token");
    copy_cuda_async(&st.retry_winner, st.work.argmax, sizeof(st.retry_winner),
                    cudaMemcpyDeviceToHost, stream, "Copy BF16 MTP retry winner");
    st.int8_score = false;
    st.retried_score = true;
    return true;
}

void MtpDraftRequest::seed_prefill(int pos, const int* shifted, const Bf16* hidden,
                                   const Bf16* residual, const Bf16* final_norm,
                                   const PrefillProjections& full, MtpPrefillBuffers b,
                                   const MediaPrefill* media) {
    auto& st = *state_;
    if (st.failed)
        throw std::logic_error("MTP draft request failed");
    if (pos < 0 || full.rows <= 0 || full.rows > st.capacity - pos || pos > st.prefix ||
        (shifted == nullptr) || (hidden == nullptr) || (residual == nullptr) ||
        (final_norm == nullptr))
        throw std::invalid_argument("Invalid MTP draft prefill input");
    const int reused = st.prefix - pos;
    if (reused >= full.rows)
        return;
    auto proj = full;
    proj.rows -= reused;
    pos += reused;
    shifted += reused;
    hidden += static_cast<std::size_t>(reused) * hidden_size;
    residual += static_cast<std::size_t>(reused) * hidden_size;
    const int rows = proj.rows;
    const auto& m = *st.weights->state_;
    const bool paired = rows > 1;
    const auto flush = [&](int n) {
        if (!paired || n == 0)
            return;
        try {
            check(mtp_seed_project_kv(m.gqa.key, m.gqa.value,
                                      {proj.activation.values, proj.activation.scales}, n, b.keys,
                                      b.values, proj.stream),
                  "Run exact prefill FP8 projection");
            st.append_prefill(pos, n, b, proj.stream, media);
        } catch (...) {
            st.failed = true;
            throw;
        }
    };
    for (int off = 0; off < rows; off += prefill_chunk_rows) {
        auto tile = proj;
        tile.rows = std::min(prefill_chunk_rows, rows - off);
        const auto row_off = static_cast<std::ptrdiff_t>(off) * hidden_size;
        if (paired) {
            tile.activation.values += row_off;
            tile.activation.scales +=
                static_cast<std::ptrdiff_t>(off) * text_fp8_group_count(hidden_size);
        }
        try {
            prep_seed_fc(m, tile, b, hidden + row_off, residual + row_off, final_norm,
                         shifted + off, pos + off, media);
            check(text_rms_norm_rows(b.embedding, nullptr, m.input_norm, hidden_size, tile.rows,
                                     b.layer_input, nullptr, proj.stream),
                  "Normalize MTP prefill layer input");
            const auto in = tile.quantize(b.layer_input, hidden_size);
            if (!paired) {
                tile.project(m.gqa.key, in, b.keys);
                tile.project(m.gqa.value, in, b.values);
                st.append_prefill(pos + off, tile.rows, b, proj.stream, media);
            }
        } catch (...) {
            flush(off);
            st.failed = true;
            throw;
        }
    }
    flush(rows);
}

void MtpDraftRequest::seed_prefill_tp(MtpDraftRequest& primary, MtpDraftRequest& peer, int pos,
                                      const int* shifted, const Bf16* (&hidden)[2],
                                      const Bf16* (&residual)[2], const Bf16* (&final_norm)[2],
                                      const PrefillProjections (&projections)[2],
                                      MtpPrefillBuffers (&b)[2], TensorParallel& group) {
    State* const st[] = {primary.state_.get(), peer.state_.get()};
    const int total = projections[0].rows;
    if (pos < 0 || total <= 0 || projections[1].rows != total || (shifted == nullptr) ||
        st[0]->prefix != st[1]->prefix)
        throw std::invalid_argument("Invalid tensor-parallel MTP prefill interval");
    for (int r = 0; r < 2; ++r)
        if (st[r]->failed || pos > st[r]->prefix || total > st[r]->capacity - pos ||
            (hidden[r] == nullptr) || (residual[r] == nullptr) || (final_norm[r] == nullptr))
            throw std::invalid_argument("Invalid MTP prefill rank state");
    const cudaStream_t streams[] = {projections[0].stream, projections[1].stream};
    const Bf16* loc[] = {b[0].embedding, b[1].embedding};
    Bf16* const dst[] = {b[0].layer_input, b[1].layer_input};
    try {
        for (int off = st[0]->prefix - pos; off < total; off += prefill_chunk_rows) {
            const int rows = std::min(prefill_chunk_rows, total - off);
            const auto elems = static_cast<std::size_t>(rows) * hidden_size;
            const auto hoff = static_cast<std::size_t>(off) * hidden_size;
            for (int r = 0; r < 2; ++r) {
                const auto& m = *st[r]->weights->state_;
                const DeviceScope scope(m.device);
                auto tile = projections[r];
                tile.rows = rows;
                prep_seed_fc(m, tile, b[r], hidden[r] + hoff, residual[r] + hoff, final_norm[r],
                             shifted + off, pos + off, nullptr);
            }
            group.allgather_bf16(loc, dst, streams, elems / 2);
            for (int r = 0; r < 2; ++r) {
                const auto& m = *st[r]->weights->state_;
                const DeviceScope scope(m.device);
                auto tile = projections[r];
                tile.rows = rows;
                auto* assembled = b[r].layer_input + elems;
                interleave_draft_fc(b[r].layer_input, assembled, rows, streams[r]);
                check(text_rms_norm_rows(assembled, nullptr, m.input_norm, hidden_size, rows,
                                         b[r].embedding, nullptr, streams[r]),
                      "Normalize MTP layer input");
                const auto in = tile.quantize(b[r].embedding, hidden_size);
                tile.project(m.gqa.key, in, b[r].keys);
                tile.project(m.gqa.value, in, b[r].values);
                st[r]->append_prefill(pos + off, rows, b[r], streams[r], nullptr);
            }
        }
    } catch (...) {
        st[0]->failed = st[1]->failed = true;
        throw;
    }
}
}
