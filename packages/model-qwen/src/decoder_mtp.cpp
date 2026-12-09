#include "sglang/decoder_mtp.h"

#include "sglang/runtime/backend/tensor_parallel.h"
#include "sglang/text/mtp/draft_stream.h"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>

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

void prep_seed_fc(const MtpDraftWeights& m, const PrefillProjections& tile,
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

void append_prefill(MtpDraftRequest& r, int first, int n, const MtpPrefillBuffers& b,
                    cudaStream_t stream, const MediaPrefill* media) {
    const auto& m = *r.weights;
    check(media != nullptr
              ? mrope_gqa_preprocess_keys(media->positions + first, n, b.keys, m.gqa.key_norm,
                                          b.rope_keys, stream, m.geometry)
              : text_gqa_preprocess_keys(first, n, b.keys, m.gqa.key_norm, b.rope_keys, stream,
                                         m.geometry),
          "Rotate MTP prefill keys");
    check(mxfp8_kv_append(r.cache, r.pages, first, n, b.rope_keys, b.values, stream, m.geometry),
          "Append MTP prefill MXFP8 KV");
    r.prefix += n;
    r.scored = false;
}

int score_token(const MtpDraftRequest& r) {
    const auto& tr = r.memory.transfers();
    const auto* h = static_cast<const TextLogitCandidate*>(tr.verification_results.get());
    return r.mapped_score ? h->token_id : tr.winner;
}

TextLogitCandidate tp_winner(const MtpDraftRequest& r) {
    auto w = r.mapped_score ? *static_cast<const TextLogitCandidate*>(
                                  r.memory.transfers().verification_results.get())
                            : r.retry_winner;
    const auto& m = *r.weights;
    w.token_id = (w.token_id >= 0 && w.token_id < m.lm_head.rows) ? w.token_id + m.vocab_begin : -1;
    return w;
}

int validate_draft_request(const MtpDraftWeights* w, int cap) {
    if (w == nullptr || cap < 1 || cap > text_attention_max_tokens)
        throw std::invalid_argument("Invalid MTP draft weights or capacity");
    return w->device;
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

void project_draft_scores(MtpDraftRequest* const* batch, int count, bool int8, cudaStream_t stream,
                          int offset) {
    const auto& m = *batch[0]->weights;
    if (int8) {
        if (count == 1) {
            const auto& w = batch[0]->work;
            check(decode_draft_head_int8(m.quantized_head, m.quantized_head_maxima, w.normalized,
                                         w.activation.values, w.activation.scales, w.logits, stream,
                                         m.lm_head.rows),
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

void select_draft_single(MtpDraftRequest& st, cudaStream_t stream,
                         const ConstraintWorkspace* scratch, const ConstraintCandidates* allowed) {
    st.int8_score = st.weights->quantized_head != nullptr && allowed == nullptr;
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

void select_draft_wave(MtpDraftRequest* const* batch, int count, cudaStream_t stream, bool tp,
                       bool int8) {
    if (!tp) {
        int8 = batch[0]->weights->quantized_head != nullptr;
        if (count == 1 || !std::all_of(batch, batch + count, [stream](MtpDraftRequest* r) {
                return r->prepare_mapped_score(stream);
            })) {
            for (int i = 0; i < count; ++i)
                select_draft_single(*batch[i], stream, nullptr, nullptr);
            return;
        }
    }
    const int width = tp ? batch[0]->weights->lm_head.rows : vocab_size;
    DraftArgmaxRows w{};
    for (int i = 0; i < count; ++i) {
        auto& r = *batch[i];
        r.mapped_score = tp ? r.prepare_mapped_score(stream) : true;
        r.scored = true;
        r.int8_score = int8;
        r.constrained_score = false;
        if (!tp)
            r.retried_score = false;
        w.rows[i] = {
            r.work.logits,
            r.work.argmax_scratch,
            r.mapped_score ? r.device_score : r.work.argmax,
        };
    }
    if (count > 1) {
        check(draft_argmax_wave(w, count, width, int8, stream), "Select MTP draft winners");
    } else {
        const auto& r = w.rows[0];
        check(int8 ? text_argmax_finite(r.logits, width, r.scratch, r.winner, stream)
                   : text_argmax(r.logits, width, r.scratch, r.winner, stream),
              "Select rank-local MTP winner");
    }
    for (int i = 0; i < count && tp; ++i) {
        if (!batch[i]->mapped_score)
            copy_cuda_async(&batch[i]->retry_winner, batch[i]->work.argmax,
                            sizeof(TextLogitCandidate), cudaMemcpyDeviceToHost, stream,
                            "Copy rank-local MTP winner");
    }
}

MtpDraftWeights::MtpDraftWeights(const std::filesystem::path& dir, int dev,
                                 std::shared_ptr<const Allocations> tw, const Bf16* emb,
                                 Bf16Weight head, WeightSharding sh)
    : device(dev), shard(sh),
      geometry{QwenTextModel::query_heads / sh.world_size, QwenTextModel::kv_heads / sh.world_size},
      vocab_begin(vocab_size * sh.rank / std::max(1, sh.world_size)), target_weights(std::move(tw)),
      memory(dev), embedding(emb) {
    shard.validate();
    if (!target_weights || embedding == nullptr)
        throw std::invalid_argument("Invalid MTP target embedding");
    const int vrows = (vocab_size * (shard.rank + 1) / shard.world_size) - vocab_begin;
    DeviceScope scope(device);
    streaming = shard.world_size == 1 && prepare_streaming(device);
    auto& ckpt = memory.transfers().checkpoint;
    ckpt = std::make_unique<Checkpoint>(dir);
    memory.open_stream();
    const QwenWeightUpload up{ckpt.get(), &memory, memory.stream()};
    const bool primary = shard.rank == 0;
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
    fc = up.bf16_matrix_rows("mtp.fc.weight", hidden_size, 2 * hidden_size, 0, hidden_size);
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

namespace {
DraftWork make_draft_work(Allocations& mem, WeightSharding sh, int vrows, const Bf16* emb) {
    const int qw = text_gqa_q_width / sh.world_size;
    const int kvw = text_gqa_kv_width / sh.world_size;
    const int ffn = intermediate_size / sh.world_size;
    auto* ss = mem.allocate<float>(DraftWork::score_floats);
    return {
        reinterpret_cast<std::uintptr_t>(emb) % alignof(uint4) != 0
            ? mem.allocate<Bf16>(hidden_size)
            : nullptr,
        mem.allocate<Bf16>(std::size_t{2} * hidden_size),
        mem.allocate<Bf16>(hidden_size),
        mem.allocate<Bf16>(hidden_size),
        mem.allocate<Bf16>(hidden_size),
        mem.allocate<Bf16>(std::size_t{2} * qw),
        mem.allocate<Bf16>(kvw),
        mem.allocate<Bf16>(kvw),
        mem.allocate<Bf16>(qw),
        mem.allocate<Bf16>(kvw),
        mem.allocate<Bf16>(qw),
        mem.allocate<Bf16>(ffn),
        mem.allocate<Bf16>(ffn),
        ss,
        reinterpret_cast<Bf16*>(ss),
        {mem.allocate<std::uint8_t>(ffn), mem.allocate<float>(text_fp8_group_count(ffn))},
        mem.allocate<TextLogitCandidate>(
            text_argmax_scratch_count(sh.rank == 0 ? vocab_size : vrows)),
        mem.allocate<TextLogitCandidate>(1),
    };
}
}

MtpDraftRequest::MtpDraftRequest(std::shared_ptr<const MtpDraftWeights> w, int cap,
                                 RequestBlockCache* bc, PrefixStorage st)
    : weights(std::move(w)), resident_pages(std::move(st.pages)),
      memory(validate_draft_request(weights.get(), cap), bc), capacity(cap) {
    DeviceScope scope(weights->device);
    work = make_draft_work(memory, weights->shard, weights->lm_head.rows, weights->embedding);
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
        const int h = weights->geometry.kv_heads;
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
    scope.restore();
}

void MtpDraftRequest::validate(int pos, int tok, const Bf16* hidden) const {
    if (failed)
        throw std::logic_error("MTP draft request failed");
    if (pos != prefix || pos >= capacity || tok < 0 || tok >= vocab_size || hidden == nullptr)
        throw std::invalid_argument("Invalid MTP draft input");
}

bool MtpDraftRequest::prepare_mapped_score(cudaStream_t stream) {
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

void MtpDraftRequest::embed(int tok, const Bf16* hidden, cudaStream_t stream, const Bf16* feat) {
    const auto& m = *weights;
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

void MtpDraftRequest::append(int pos, bool score, const MropePosition* mrope, int rot,
                             cudaStream_t stream) {
    const auto& m = *weights;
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

void MtpDraftRequest::rewind(int valid_tokens) {
    if (failed)
        throw std::logic_error("MTP draft request failed");
    if (valid_tokens < 0 || valid_tokens > prefix)
        throw std::invalid_argument("Invalid MTP draft rewind");
    prefix = valid_tokens;
}

namespace {
bool retry_invalid_tp(MtpDraftRequest& primary, MtpDraftRequest& peer,
                      const cudaStream_t (&streams)[2]) {
    MtpDraftRequest* const pair[] = {&primary, &peer};
    if (!pair[0]->int8_score ||
        (tp_winner(*pair[0]).token_id >= 0 && tp_winner(*pair[1]).token_id >= 0))
        return false;
    static_cast<void>(std::fputs(
        "INT8 MTP scores are invalid; retrying draft vocabulary head in BF16\n", stderr));
    for (int r = 0; r < 2; ++r) {
        const DeviceScope scope(pair[r]->weights->device);
        project_draft_scores(&pair[r], 1, false, streams[r]);
        select_draft_wave(&pair[r], 1, streams[r], true, false);
        pair[r]->retried_score = true;
    }
    return true;
}

int read_tp_token(const MtpDraftRequest& primary, const MtpDraftRequest& peer) {
    if (primary.constrained_score)
        return primary.read_token();
    if (primary.failed || peer.failed || !primary.scored || !peer.scored)
        throw std::logic_error("MTP draft ranks have no completed score to read");
    const auto a = tp_winner(primary);
    const auto b = tp_winner(peer);
    const auto w = a.token_id >= 0 && (b.token_id < 0 || a.score >= b.score) ? a : b;
    if (primary.retried_score && (w.token_id < 0 || !std::isfinite(w.score)))
        return -1;
    if (w.token_id < 0)
        throw std::runtime_error("MTP argmax did not return a valid token ID");
    return w.token_id;
}
}

MtpDraftWeights::~MtpDraftWeights() = default;

MtpDraftRequest::~MtpDraftRequest() = default;

int MtpDraftRequest::read_token() const {
    if (failed || !scored)
        throw std::logic_error("MTP draft has no completed score to read");
    if (retried_score) {
        const auto& w = retry_winner;
        if (w.token_id < 0 || w.token_id >= vocab_size || !std::isfinite(w.score)) {
            static_cast<void>(std::fputs(
                "INT8 MTP BF16 retry has no finite winner; dropping proposal\n", stderr));
            return -1;
        }
        return w.token_id;
    }
    const int tok = score_token(*this);
    if (tok == -1 && constrained_score)
        return -1;
    if (tok < 0 || tok >= vocab_size)
        throw std::runtime_error("MTP argmax did not return a valid token ID");
    return tok;
}

bool MtpDraftRequest::retry_invalid_int8(cudaStream_t stream) {
    if (!int8_score || (score_token(*this) >= 0 && score_token(*this) < vocab_size))
        return false;
    static_cast<void>(std::fputs(
        "INT8 MTP scores are invalid; retrying draft vocabulary head in BF16\n", stderr));
    MtpDraftRequest* const ptrs[] = {this};
    project_draft_scores(ptrs, 1, false, stream);
    check(text_argmax(work.logits, vocab_size, work.argmax_scratch, work.argmax, stream),
          "Select BF16 MTP retry token");
    copy_cuda_async(&retry_winner, work.argmax, sizeof(retry_winner), cudaMemcpyDeviceToHost,
                    stream, "Copy BF16 MTP retry winner");
    int8_score = false;
    retried_score = true;
    return true;
}

void MtpDraftRequest::seed_prefill(int pos, const int* shifted, const Bf16* hidden,
                                   const Bf16* residual, const Bf16* final_norm,
                                   const PrefillProjections& full, MtpPrefillBuffers b,
                                   const MediaPrefill* media) {
    if (failed)
        throw std::logic_error("MTP draft request failed");
    if (pos < 0 || full.rows <= 0 || full.rows > capacity - pos || pos > prefix ||
        (shifted == nullptr) || (hidden == nullptr) || (residual == nullptr) ||
        (final_norm == nullptr))
        throw std::invalid_argument("Invalid MTP draft prefill input");
    const int reused = prefix - pos;
    if (reused >= full.rows)
        return;
    auto proj = full;
    proj.rows -= reused;
    pos += reused;
    shifted += reused;
    hidden += static_cast<std::size_t>(reused) * hidden_size;
    residual += static_cast<std::size_t>(reused) * hidden_size;
    const int rows = proj.rows;
    const auto& m = *weights;
    const bool paired = rows > 1;
    const auto flush = [&](int n) {
        if (!paired || n == 0)
            return;
        try {
            check(mtp_seed_project_kv(m.gqa.key, m.gqa.value,
                                      {proj.activation.values, proj.activation.scales}, n, b.keys,
                                      b.values, proj.stream),
                  "Run exact prefill FP8 projection");
            append_prefill(*this, pos, n, b, proj.stream, media);
        } catch (...) {
            failed = true;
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
                append_prefill(*this, pos + off, tile.rows, b, proj.stream, media);
            }
        } catch (...) {
            flush(off);
            failed = true;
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
    MtpDraftRequest* const st[] = {&primary, &peer};
    const int total = projections[0].rows;
    if (pos < 0 || total <= 0 || projections[1].rows != total || (shifted == nullptr) ||
        st[0]->prefix != st[1]->prefix)
        throw std::invalid_argument("Invalid tensor-parallel MTP prefill interval");
    for (int r = 0; r < 2; ++r)
        if (st[r]->failed || pos > st[r]->prefix || total > st[r]->capacity - pos ||
            (hidden[r] == nullptr) || (residual[r] == nullptr) || (final_norm[r] == nullptr))
            throw std::invalid_argument("Invalid MTP prefill rank state");
    (void)group;
    const cudaStream_t streams[] = {projections[0].stream, projections[1].stream};
    try {
        for (int off = st[0]->prefix - pos; off < total; off += prefill_chunk_rows) {
            const int rows = std::min(prefill_chunk_rows, total - off);
            const auto hoff = static_cast<std::size_t>(off) * hidden_size;
            for (int r = 0; r < 2; ++r) {
                const auto& m = *st[r]->weights;
                const DeviceScope scope(m.device);
                auto tile = projections[r];
                tile.rows = rows;
                prep_seed_fc(m, tile, b[r], hidden[r] + hoff, residual[r] + hoff, final_norm[r],
                             shifted + off, pos + off, nullptr);
                check(text_rms_norm_rows(b[r].embedding, nullptr, m.input_norm, hidden_size, rows,
                                         b[r].layer_input, nullptr, streams[r]),
                      "Normalize MTP layer input");
                const auto in = tile.quantize(b[r].layer_input, hidden_size);
                tile.project(m.gqa.key, in, b[r].keys);
                tile.project(m.gqa.value, in, b[r].values);
                append_prefill(*st[r], pos + off, rows, b[r], streams[r], nullptr);
            }
        }
    } catch (...) {
        st[0]->failed = st[1]->failed = true;
        throw;
    }
}
}

namespace sglang {
using namespace decoder;
namespace {

int collect_tp_draft_wave(const MtpRound* rounds, int count, const MtpRound* peer_rounds, int depth,
                          MtpDraftInput (&inputs)[2][draft_projection_rows],
                          const ConstraintCandidates** allowed, int* lanes) {
    const int wave = std::max(0, depth);
    int size = 0;
    for (int l = 0; l < count; ++l) {
        if (depth < 0 ? rounds[l].proposal_limit != 0 : depth >= rounds[l].proposal_limit)
            continue;
        const int pos = rounds[l].position - 1 + wave;
        const int tok = rounds[l].tokens[wave];
        inputs[0][size] = rounds[l].draft_input(pos, tok, rounds[l].draft_hidden);
        inputs[1][size] = peer_rounds[l].draft_input(pos, tok, peer_rounds[l].draft_hidden);
        allowed[size] = depth >= 0 && (rounds[l].constraint != nullptr)
                            ? &rounds[l].constraint->rows[wave]
                            : nullptr;
        lanes[size++] = l;
    }
    return size;
}

template <typename Sync>
void finish_tp_draft_wave(MtpRound* rounds, int count, MtpRound* peer_rounds, int depth,
                          const MtpDraftInput (&inputs)[2][draft_projection_rows], const int* lanes,
                          const cudaStream_t (&streams)[2], const Sync& sync) {
    sync();
    bool retried = false;
    for (int i = 0; i < count; ++i)
        retried |= retry_invalid_tp(*rounds[lanes[i]].draft, *peer_rounds[lanes[i]].draft, streams);
    if (retried)
        sync();
    for (int i = 0; i < count; ++i) {
        const int l = lanes[i];
        rounds[l].draft_hidden = inputs[0][i].hidden;
        peer_rounds[l].draft_hidden = inputs[1][i].hidden;
        const int tok = read_tp_token(*rounds[l].draft, *peer_rounds[l].draft);
        if (tok < 0) {
            rounds[l].proposal_limit = depth;
        } else {
            rounds[l].tokens[++rounds[l].drafted] = tok;
            if ((rounds[l].constraint != nullptr) && !rounds[l].constraint->advance(tok))
                rounds[l].proposal_limit = depth + 1;
        }
    }
}
}

bool DecoderBatch::State::sync_peer_stream() const noexcept {
    try {
        const DeviceScope peer(tp->peer_device);
        synchronize_cuda(tp->peer_stream, "Drain peer decoder stream");
        return true;
    } catch (const CudaError& err) {
        std::cerr << "sglang decoder: drain peer stream: " << err.what() << '\n';
    }
    return false;
}

bool DecoderBatch::State::tp_propose(MtpRound* rounds, MtpRound* peer_rounds, int count,
                                     cudaStream_t stream) const {
    if (count < 1 || count > draft_projection_rows)
        throw std::invalid_argument("Invalid tensor-parallel draft batch width");
    const cudaStream_t streams[2] = {stream, tp->peer_stream};
    const auto sync = [&] {
        synchronize_cuda(stream, "Complete primary MTP draft wave");
        const DeviceScope peer(tp->peer_device);
        synchronize_cuda(tp->peer_stream, "Complete peer MTP draft wave");
    };
    for (int l = 0; l < count; ++l) {
        rounds[l].draft_hidden = rounds[l].request->work.normalized;
        peer_rounds[l].draft_hidden = peer_rounds[l].request->work.normalized;
    }
    MtpDraftInput inputs[2][draft_projection_rows];
    const ConstraintCandidates* allowed[draft_projection_rows];
    int lanes[draft_projection_rows];
    MtpDraftInput* const rows[] = {inputs[0], inputs[1]};
    for (int depth = -1; depth < decoder_batch_max_mtp_steps; ++depth) {
        if (depth >= 0 && no_cancel && no_cancel())
            return false;
        const int size =
            collect_tp_draft_wave(rounds, count, peer_rounds, depth, inputs, allowed, lanes);
        if (size == 0) {
            if (depth < 0)
                continue;
            break;
        }
        MtpDraftRequest::enqueue_tp(rows, size, depth >= 0, streams, tp->partials, tp->packed,
                                    *tp->group, &constraint_workspace, allowed);
        if (depth >= 0)
            finish_tp_draft_wave(rounds, size, peer_rounds, depth, inputs, lanes, streams, sync);
    }
    return !no_cancel || !no_cancel();
}

static bool flat_repair_eligible(const MtpDraftInput& in, const MtpDraftInput& peer_in) {
    const int r0 = in.rotary_position < 0 ? in.position : in.rotary_position;
    const int r1 = peer_in.rotary_position < 0 ? peer_in.position : peer_in.rotary_position;
    return in.mrope == nullptr && peer_in.mrope == nullptr && r0 < text_attention_max_tokens &&
           r1 < text_attention_max_tokens;
}

static int collect_flat_tp_repairs(
    const DraftRepairs* repairs, const MtpRound* peer_rounds, int count,
    MtpDraftInput (&flat)[2][draft_projection_rows * decoder_batch_max_mtp_steps], bool& can_flat) {
    int total = 0;
    can_flat = true;
    for (int depth = 0; depth < decoder_batch_max_mtp_steps; ++depth) {
        int depth_rows = 0;
        for (int l = 0; l < count; ++l) {
            const auto& in = repairs[l][depth];
            if (in.request == nullptr)
                continue;
            const auto* h = peer_rounds[l].target->checkpoint_row(depth)->normalized;
            const auto peer_in = peer_rounds[l].draft_input(in.position, in.token, h);
            can_flat &= flat_repair_eligible(in, peer_in);
            flat[0][total] = in;
            flat[1][total++] = peer_in;
            ++depth_rows;
        }
        if (depth_rows == 0)
            break;
    }
    return total;
}

void DecoderBatch::State::tp_repair(const MtpRound* rounds, const DraftRepairs* repairs,
                                    const MtpRound* peer_rounds, int count,
                                    cudaStream_t stream) const {
    const cudaStream_t streams[] = {stream, tp->peer_stream};
    for (int l = 0; l < count; ++l)
        if (peer_rounds[l].draft->prefix > rounds[l].position)
            peer_rounds[l].draft->rewind(rounds[l].position);
    constexpr int max_flat = draft_projection_rows * decoder_batch_max_mtp_steps;
    MtpDraftInput flat[2][max_flat];
    bool can_flat = true;
    const int total = collect_flat_tp_repairs(repairs, peer_rounds, count, flat, can_flat);
    if (total == 0)
        return;
    if (can_flat && total >= 2 && total <= max_flat) {
        MtpDraftInput* const flat_rows[] = {flat[0], flat[1]};
        MtpDraftRequest::enqueue_tp_repair_flat(flat_rows, total, streams, tp->partials,
                                                tp->packed);
        return;
    }
    MtpDraftInput inputs[2][draft_projection_rows];
    MtpDraftInput* const rows[] = {inputs[0], inputs[1]};
    for (int depth = 0; depth < decoder_batch_max_mtp_steps; ++depth) {
        int size = 0;
        for (int l = 0; l < count; ++l) {
            const auto& in = repairs[l][depth];
            if (in.request == nullptr)
                continue;
            const auto* h = peer_rounds[l].target->checkpoint_row(depth)->normalized;
            inputs[0][size] = in;
            inputs[1][size++] = peer_rounds[l].draft_input(in.position, in.token, h);
        }
        if (size == 0)
            break;
        MtpDraftRequest::enqueue_tp(rows, size, false, streams, tp->partials, tp->packed,
                                    *tp->group);
    }
}

void DecoderBatch::State::tp_seed_draft(Lane& lane, int position, int token,
                                        cudaStream_t stream) const {
    auto& root = lane.request->work;
    auto& peer = lane.peer_request->work;
    if (lane.progress.position < lane.prompt_size) {
        model.normalize_final(root, stream);
        const DeviceScope scope(tp->peer_device);
        tp->peer->normalize_final(peer, tp->peer_stream);
    }
    MtpDraftRequest::seed_tp({lane.draft.get(), position, token, root.normalized},
                             {lane.peer_draft.get(), position, token, peer.normalized}, *tp->group,
                             stream, tp->peer_stream);
}
}
