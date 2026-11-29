#include "sglang/text/mtp/draft_state.h"

#include "sglang/model_qwen_decoder/detail/runtime/model/qwen_layer_weights.h"
#include "sglang/decoder_verify.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/runtime/model/qwen_weight_upload.h"
#include "sglang/text/mtp/draft_depth.h"
#include "sglang/text/mtp/draft_projection.h"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <span>
#include <string>
#include <utility>

namespace sglang::decoder {

DraftWorkspace::DraftWorkspace(Allocations& memory, WeightSharding shard, int vocab_rows)
    : embedding(memory.allocate<Bf16>(hidden_size)),
      concatenated(memory.allocate<Bf16>(std::size_t{2} * hidden_size)),
      residual(memory.allocate<Bf16>(hidden_size)), normalized(memory.allocate<Bf16>(hidden_size)),
      branch(memory.allocate<Bf16>(hidden_size)),
      q_gate(memory.allocate<Bf16>(shard.local_q_gate_width())),
      keys(memory.allocate<Bf16>(shard.local_gqa_kv_width())),
      values(memory.allocate<Bf16>(shard.local_gqa_kv_width())),
      rope_queries(memory.allocate<Bf16>(shard.local_q_width())),
      rope_keys(memory.allocate<Bf16>(shard.local_gqa_kv_width())),
      attention(memory.allocate<Bf16>(shard.local_q_width())),
      gate(memory.allocate<Bf16>(shard.local_intermediate_size())),
      up(memory.allocate<Bf16>(shard.local_intermediate_size())),
      score_storage(memory.allocate<float>(score_storage_count)),
      logits(reinterpret_cast<Bf16*>(score_storage)),
      activation{
          memory.allocate<std::uint8_t>(shard.local_intermediate_size()),
          memory.allocate<float>(text_fp8_group_count(shard.local_intermediate_size())),
      },
      argmax_scratch(memory.allocate<TextLogitCandidate>(
          text_argmax_scratch_count(shard.primary_rank() ? vocab_size : vocab_rows))),
      argmax(memory.allocate<TextLogitCandidate>(1)) {
}

ExactGqaWorkspace DraftWorkspace::attention_scores(GqaGeometry geometry) const {
    const int float_count = score_storage_count * geometry.query_heads / mxfp8_query_heads;
    return {score_storage, float_count / geometry.query_heads};
}

namespace {

static_assert(draft_projection_rows % draft_wave_rows == 0);

bool can_group_draft_rope(const MtpDraftInput* rows, int count) {
    return std::all_of(rows, rows + count, [](const MtpDraftInput& row) {
        const int rotary = row.rotary_position < 0 ? row.position : row.rotary_position;
        return row.mrope == nullptr && rotary < text_attention_max_tokens;
    });
}

int collect_draft_repairs(std::span<const DraftRepairs> repairs, int depth, MtpDraftInput* rows) {
    int size = 0;
    for (const auto& repair : repairs) {
        if (const auto& row = repair[depth]; row.request != nullptr)
            rows[size++] = row;
    }
    return size;
}

void quantize(const Bf16* input, int width, const DraftWorkspace& work, cudaStream_t stream) {
    check(text_quantize_fp8(input, width, work.activation, stream), "Quantize MTP activation");
}

void project(Fp8Weight weight, const DraftWorkspace& work, Bf16* output, cudaStream_t stream) {
    const TextFp8ActivationView input{work.activation.values, work.activation.scales};
    check(text_fp8_gemv(weight.values, weight.scales, input, weight.rows, weight.columns, output,
                        stream),
          "Run MTP FP8 projection");
}

bool prepare_streaming_projection(int device) {
    if (!read_cuda_backend_device(device).policy.uses_b200_operators)
        return false;
    check(cudaGetLastError(), "Check draft projection setup status");
    const auto status = draft_stream::prepare();
    if (status == cudaSuccess)
        return true;
    const auto recorded = cudaGetLastError();
    if (CudaError::terminal(status))
        check(status, "Prepare Blackwell MTP projections");
    if (CudaError::terminal(recorded))
        check(recorded, "Prepare Blackwell MTP projections");
    return false;
}

}

MtpDraftWeights::State::State(const std::filesystem::path& directory, int device,
                              std::shared_ptr<const Allocations> target_weights,
                              const Bf16* embedding, Bf16Weight lm_head,
                              DraftOperatorCapabilities capabilities, WeightSharding shard)
    : device(device), shard(shard), geometry{shard.local_query_heads(), shard.local_kv_heads()},
      vocab_begin(vocab_size * shard.rank / std::max(1, shard.world_size)),
      capabilities(capabilities), target_weights(std::move(target_weights)), memory(device),
      embedding(embedding) {
    shard.validate();
    if (!this->target_weights || embedding == nullptr) {
        throw std::invalid_argument("Invalid MTP target embedding");
    }
    const int vocab_rows = (vocab_size * (shard.rank + 1) / shard.world_size) - vocab_begin;
    DeviceScope selected_device(device);
    streaming_projection = shard.single_rank() && prepare_streaming_projection(device);
    auto& checkpoint = memory.transfers().checkpoint;
    checkpoint = std::make_unique<Checkpoint>(directory);
    memory.open_stream();
    QwenWeightUpload upload(*checkpoint, memory, memory.stream());
    const bool shared_target_head = shard.primary_rank();
    if (shared_target_head) {
        if (lm_head.values == nullptr || lm_head.rows != vocab_size ||
            lm_head.columns != hidden_size) {
            throw std::invalid_argument("Invalid shared MTP target LM head");
        }
        this->lm_head = {lm_head.values, vocab_rows, hidden_size};
    } else {
        this->lm_head = upload.bf16_matrix_rows("lm_head.weight", vocab_size, hidden_size,
                                                vocab_begin, vocab_rows);
    }
    embedding_norm = upload.bf16("mtp.pre_fc_norm_embedding.weight", {hidden_size});
    hidden_norm = upload.bf16("mtp.pre_fc_norm_hidden.weight", {hidden_size});
    const int full_rows = hidden_size;
    const int row_count = full_rows / shard.world_size;
    fc = upload.bf16_matrix_rows("mtp.fc.weight", full_rows, 2 * hidden_size,
                                 shard.rank * row_count, row_count);
    input_norm = upload.bf16("mtp.layers.0.input_layernorm.weight", {hidden_size});
    attention_norm = upload.bf16("mtp.layers.0.post_attention_layernorm.weight", {hidden_size});
    gqa = load_qwen_gqa(upload, shard, "mtp.layers.0.self_attn.");
    std::tie(mlp_gate, mlp_up, mlp_down) = load_qwen_mlp(upload, shard, "mtp.layers.0.");
    final_norm = upload.bf16("mtp.norm.weight", {hidden_size});
    const int int8_rows = shared_target_head ? vocab_size : vocab_rows;
    if (capabilities.int8_head) {
        const auto* head = this->lm_head.values;
        auto* values =
            memory.allocate<std::uint8_t>(static_cast<std::size_t>(int8_rows) * hidden_size);
        auto* maxima = memory.allocate<float>(int8_rows);
        check(quantize_draft_head_int8(head, int8_rows, values, maxima, memory.stream()),
              "Quantize MTP vocabulary head");
        quantized_head = values;
        quantized_head_maxima = maxima;
        if (shared_target_head)
            shared_vocab = prepare_tc_vocab(head, values, maxima, memory);
    }
    memory.close_stream();
    if (capabilities.int8_head) {
        std::vector<float> maxima(int8_rows);
        check(cudaMemcpy(maxima.data(), quantized_head_maxima, maxima.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "Read INT8 MTP vocabulary row maxima");
        for (int token = 0; token < int8_rows; ++token) {
            if (!std::isfinite(maxima[token])) {
                throw std::runtime_error("Nonfinite INT8 MTP vocabulary weight at token " +
                                         std::to_string(vocab_begin + token));
            }
        }
    }
    selected_device.restore();
}

MtpDraftRequest::State::State(std::shared_ptr<const MtpDraftWeights> weights, int capacity,
                              RequestBlockCache* block_cache, PrefixStorage storage)
    : weights(std::move(weights)), resident_pages(std::move(storage.pages)),
      memory(this->weights->state_->device, block_cache),
      work(memory, this->weights->state_->shard, this->weights->state_->lm_head.rows),
      capacity(capacity), pages{} {
    const int page_count = (capacity + mxfp8_page_size - 1) / mxfp8_page_size;
    auto* table = memory.allocate<std::int32_t>(page_count);
    pages = {table, page_count};
    auto& host_pages = memory.transfers().logical_pages;
    host_pages.resize(page_count);
    memory.open_stream();
    if (storage.slab != nullptr) {
        cache = storage.slab->cache({storage.slab_rank});
        for (int index = 0; index < page_count; ++index) {
            host_pages[index] = *resident_pages.at(index);
        }
        const int reusable = storage.reuse->draft_private_from;
        if (reusable % mxfp8_page_size != 0) {
            const int tail = reusable / mxfp8_page_size;
            storage.slab->copy_tail(storage.slab_rank,
                                    {
                                        host_pages[tail],
                                        *storage.reuse->draft.at(tail),
                                        reusable % mxfp8_page_size,
                                    },
                                    memory.stream());
        }
    } else {
        const int heads = this->weights->state_->geometry.kv_heads;
        const auto elements = static_cast<std::size_t>(page_count) * mxfp8_page_size * heads;
        const auto payload = elements * mxfp8_head_dim;
        const auto scales = elements * mxfp8_groups;
        auto* base = memory.allocate_cache<std::uint8_t>(2 * (payload + scales));
        auto* key_scales = base + (2 * payload);
        cache = {base, base + payload, key_scales, key_scales + scales, page_count, heads};
        std::iota(host_pages.begin(), host_pages.end(), 0);
    }
    copy_cuda_async(table, host_pages.data(), host_pages.size() * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice, memory.stream(), "Upload MTP KV page table");
    memory.close_stream();
}

void MtpDraftRequest::State::validate(int position, int token, const Bf16* hidden) const {
    if (failed) {
        throw std::logic_error("MTP draft request failed");
    }
    if (position != prefix || position >= capacity || token < 0 || token >= vocab_size ||
        hidden == nullptr) {
        throw std::invalid_argument("Invalid MTP draft input");
    }
}

void MtpDraftRequest::State::embed(int shifted_token, const Bf16* hidden, cudaStream_t stream,
                                   const Bf16* feature) {
    const auto& model = *weights->state_;
    if (feature == nullptr) {
        check(text_embedding(model.embedding, vocab_size, hidden_size, shifted_token,
                             work.embedding, stream),
              "Look up shifted MTP token");
    }
    check(text_rms_norm(feature != nullptr ? feature : work.embedding, nullptr,
                        model.embedding_norm, hidden_size, work.concatenated, nullptr, stream),
          "Normalize MTP embedding");
    check(text_rms_norm(hidden, nullptr, model.hidden_norm, hidden_size,
                        work.concatenated + hidden_size, nullptr, stream),
          "Normalize MTP hidden");
}

void MtpDraftRequest::State::prepare_attention(cudaStream_t stream) {
    const auto& model = *weights->state_;
    check(text_rms_norm(work.residual, nullptr, model.input_norm, hidden_size, work.normalized,
                        nullptr, stream),
          "Normalize MTP layer input");
    quantize(work.normalized, hidden_size, work, stream);
}

void MtpDraftRequest::State::gate_attention(cudaStream_t stream) {
    const auto geometry = weights->state_->geometry;
    check(text_gqa_postgate(1, work.q_gate, work.attention, work.attention, stream, geometry),
          "Gate MTP attention");
    quantize(work.attention, geometry.query_heads * mxfp8_head_dim, work, stream);
}

void MtpDraftRequest::State::prepare_mlp(cudaStream_t stream) {
    const auto& model = *weights->state_;
    check(text_rms_norm(work.branch, work.residual, model.attention_norm, hidden_size,
                        work.normalized, work.residual, stream),
          "Normalize MTP post-attention residual");
    quantize(work.normalized, hidden_size, work, stream);
}

void MtpDraftRequest::State::activate_mlp(cudaStream_t stream) {
    const int width = weights->state_->shard.local_intermediate_size();
    check(text_swiglu(work.gate, work.up, width, work.gate, stream), "Apply MTP SwiGLU");
    quantize(work.gate, width, work, stream);
}

void MtpDraftRequest::State::normalize_output(cudaStream_t stream) {
    const auto& model = *weights->state_;
    check(text_rms_norm(work.branch, work.residual, model.final_norm, hidden_size, work.normalized,
                        nullptr, stream),
          "Normalize MTP output");
}

void MtpDraftRequest::State::score(cudaStream_t stream, const ConstraintWorkspace* scratch,
                                   const ConstraintCandidates* allowed) {
    const auto& model = *weights->state_;
    const auto& head = model.lm_head;
    if (model.quantized_head != nullptr && allowed == nullptr) {
        check(decode_draft_head_int8(model.quantized_head, model.quantized_head_maxima,
                                     work.normalized, work.activation.values,
                                     work.activation.scales, work.logits, stream),
              "Run INT8 vocabulary head for MTP");
    } else {
        check(text_bf16_gemv(head.values, work.normalized, head.rows, head.columns, work.logits,
                             stream),
              "Run shared LM head for MTP");
    }
    select_score(stream, scratch, allowed);
}

void MtpDraftRequest::State::select_score(cudaStream_t stream, const ConstraintWorkspace* scratch,
                                          const ConstraintCandidates* allowed) {
    int8_score = weights->state_->quantized_head != nullptr && allowed == nullptr;
    retried_score = false;
    mapped_score = false;
    if (allowed != nullptr) {
        select_constrained({work.logits, work.argmax_scratch, work.argmax}, *scratch, *allowed,
                           nullptr, 0, nullptr, stream);
    } else if (int8_score) {
        check(text_argmax_finite(work.logits, vocab_size, work.argmax_scratch, work.argmax, stream),
              "Select finite INT8 MTP token");
    } else {
        check(text_argmax(work.logits, vocab_size, work.argmax_scratch, work.argmax, stream),
              "Select MTP token");
    }
    constrained_score = allowed != nullptr;
    auto& winner = memory.transfers().winner;
    copy_cuda_async(&winner, &work.argmax->token_id, sizeof(winner), cudaMemcpyDeviceToHost, stream,
                    "Copy MTP token");
    scored = true;
}

bool MtpDraftRequest::State::prepare_mapped_score(cudaStream_t stream) {
    if (device_score != nullptr)
        return true;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capture), "Check MTP draft capture status");
    if (capture != cudaStreamCaptureStatusNone)
        return false;
    auto owner = prepare_verification_winners(1);
    if (!owner)
        return false;
    void* device = nullptr;
    check(cudaHostGetDevicePointer(&device, owner.get(), 0), "Map MTP draft winner storage");
    memory.transfers().verification_results = std::move(owner);
    device_score = static_cast<TextLogitCandidate*>(device);
    return true;
}

int MtpDraftRequest::State::score_token() {
    const auto& transfer = memory.transfers();
    const auto* host = static_cast<const TextLogitCandidate*>(transfer.verification_results.get());
    return mapped_score ? host->token_id : transfer.winner;
}

void MtpDraftRequest::State::project_scores(State* const* batch, int count, bool int8,
                                            cudaStream_t stream, int output_offset) {
    const auto& model = *batch[0]->weights->state_;
    if (int8) {
        std::array<DraftInt8Projection, draft_wave_rows> projections{};
        for (int index = 0; index < count; ++index) {
            const auto& work = batch[index]->work;
            projections[index] = {
                work.normalized,
                work.activation.values,
                work.activation.scales,
                work.logits,
            };
        }
        check(decode_draft_head_int8_batch(model.quantized_head, model.quantized_head_maxima,
                                           projections.data(), count, stream, model.lm_head.rows),
              "Run batched INT8 MTP vocabulary head");
    } else {
        std::array<TextBf16Projection, draft_wave_rows> projections{};
        for (int index = 0; index < count; ++index) {
            const auto& work = batch[index]->work;
            projections[index] = {work.normalized, work.logits + output_offset};
        }
        const auto& head = model.lm_head;
        check(
            text_bf16_gemm(head.values, head.rows, head.columns, projections.data(), count, stream),
            "Run batched BF16 MTP vocabulary head");
    }
}

void MtpDraftRequest::State::score_wave(State* const* batch, int count, cudaStream_t stream) {
    project_scores(batch, count, batch[0]->weights->state_->quantized_head != nullptr, stream);
    select_wave(batch, count, stream);
}

void MtpDraftRequest::State::select_wave(State* const* batch, int count, cudaStream_t stream) {
    const auto& model = *batch[0]->weights->state_;
    DraftArgmaxRows winners{};
    if (count > 1 && model.capabilities.grouped_argmax &&
        std::all_of(batch, batch + count,
                    [stream](State* row) { return row->prepare_mapped_score(stream); })) {
        for (int index = 0; index < count; ++index) {
            auto& row = *batch[index];
            winners.rows[index] = {row.work.logits, row.work.argmax_scratch, row.device_score};
            row.mapped_score = row.scored = true;
            row.int8_score = model.quantized_head != nullptr;
            row.constrained_score = row.retried_score = false;
        }
        check(
            draft_argmax_wave(winners, count, vocab_size, model.quantized_head != nullptr, stream),
            "Select grouped MTP draft winners");
    } else {
        for (int index = 0; index < count; ++index) {
            batch[index]->select_score(stream, nullptr, nullptr);
        }
    }
}

void MtpDraftRequest::State::select_tp_wave(State* const* batch, int count, bool int8,
                                            cudaStream_t stream) {
    const auto& model = *batch[0]->weights->state_;
    DraftArgmaxRows winners{};
    for (int index = 0; index < count; ++index) {
        auto& row = *batch[index];
        row.mapped_score = row.prepare_mapped_score(stream);
        row.scored = true;
        row.int8_score = int8;
        row.constrained_score = false;
        winners.rows[index] = {
            row.work.logits,
            row.work.argmax_scratch,
            row.mapped_score ? row.device_score : row.work.argmax,
        };
    }
    const int width = model.lm_head.rows;
    if (count > 1) {
        check(draft_argmax_wave(winners, count, width, int8, stream),
              "Select rank-local MTP winners");
    } else {
        const auto& row = winners.rows[0];
        const auto status =
            int8 ? text_argmax_finite(row.logits, width, row.scratch, row.winner, stream)
                 : text_argmax(row.logits, width, row.scratch, row.winner, stream);
        check(status, "Select rank-local MTP winner");
    }
    for (int index = 0; index < count; ++index) {
        auto& row = *batch[index];
        if (!row.mapped_score) {
            copy_cuda_async(&row.retry_winner, row.work.argmax, sizeof(TextLogitCandidate),
                            cudaMemcpyDeviceToHost, stream, "Copy rank-local MTP winner");
        }
    }
}

TextLogitCandidate MtpDraftRequest::State::tp_winner() {
    auto winner =
        mapped_score
            ? *static_cast<const TextLogitCandidate*>(memory.transfers().verification_results.get())
            : retry_winner;
    const auto& model = *weights->state_;
    if (winner.token_id >= 0 && winner.token_id < model.lm_head.rows)
        winner.token_id += model.vocab_begin;
    else
        winner.token_id = -1;
    return winner;
}

MtpDraftWeights::MtpDraftWeights(const std::filesystem::path& checkpoint, int device,
                                 std::shared_ptr<const Allocations> target_weights,
                                 const Bf16* embedding, Bf16Weight lm_head,
                                 DraftOperatorCapabilities capabilities, WeightSharding shard)
    : state_(std::make_unique<State>(checkpoint, device, std::move(target_weights), embedding,
                                     lm_head, capabilities, shard)) {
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

MtpDraftRequest::MtpDraftRequest(std::shared_ptr<const MtpDraftWeights> weights, int capacity,
                                 RequestBlockCache* cache)
    : MtpDraftRequest(std::move(weights), capacity, cache, {}) {
}

MtpDraftRequest::MtpDraftRequest(std::shared_ptr<const MtpDraftWeights> weights, int capacity,
                                 RequestBlockCache* cache, PrefixStorage storage) {
    if (!weights || capacity < 1 || capacity > text_attention_max_tokens) {
        throw std::invalid_argument("Invalid MTP draft weights or capacity");
    }
    DeviceScope selected_device(weights->state_->device);
    state_ = std::make_unique<State>(std::move(weights), capacity, cache, std::move(storage));
    selected_device.restore();
}

MtpDraftRequest::~MtpDraftRequest() = default;

void MtpDraftRequest::recycle_after_completion() {
    state_->memory.recycle_after_completion();
}

const Bf16* MtpDraftRequest::enqueue(int position, int shifted_token, const Bf16* hidden,
                                     bool score, cudaStream_t stream,
                                     const ConstraintWorkspace* scratch,
                                     const ConstraintCandidates* allowed,
                                     const MropePosition* mrope, int rotary_position,
                                     const Bf16* feature) {
    return enqueue_impl(position, shifted_token, hidden, score, stream, scratch, allowed, false,
                        mrope, rotary_position, feature);
}

const Bf16* MtpDraftRequest::enqueue_impl(int position, int shifted_token, const Bf16* hidden,
                                          bool score, cudaStream_t stream,
                                          const ConstraintWorkspace* scratch,
                                          const ConstraintCandidates* allowed, bool defer_score,
                                          const MropePosition* mrope, int rotary_position,
                                          const Bf16* feature) {
    auto& request = *state_;
    request.validate(position, shifted_token, hidden);
    auto& work = request.work;
    const auto& model = *request.weights->state_;
    const auto& gqa = model.gqa;
    try {
        const bool streaming = use_streaming_projection(model.streaming_projection, stream);
        request.embed(shifted_token, hidden, stream, feature);
        if (streaming) {
            const TextBf16Projection row{work.concatenated, work.residual};
            check_draft_submission(draft_stream::project_fc(model.fc.values, &row, 1, stream),
                                   "Run streaming BF16 MTP FC");
        } else {
            check(text_bf16_gemv(model.fc.values, work.concatenated, model.fc.rows,
                                 model.fc.columns, work.residual, stream),
                  "Run BF16 MTP FC");
        }
        request.prepare_attention(stream);
        if (score) {
            project(gqa.q_gate, work, work.q_gate, stream);
        }
        if (streaming) {
            const TextFp8ActivationView input{work.activation.values, work.activation.scales};
            const TextFp8Projection rows[]{{input, work.keys}, {input, work.values}};
            check_draft_submission(draft_stream::project_kv(gqa.key.values, gqa.key.scales,
                                                            gqa.value.values, gqa.value.scales,
                                                            rows, 1, stream),
                                   "Run joined MTP KV");
        } else {
            project(gqa.key, work, work.keys, stream);
            project(gqa.value, work, work.values, stream);
        }
        request.append(position, score, mrope, rotary_position, stream);
        if (score) {
            const DraftAttentionRow attention = request.attention_row(position);
            check(
                mtp_gqa_attention_batch(&attention, 1, model.capabilities.online_attention, stream),
                "Read MTP MXFP8 attention");
            request.gate_attention(stream);
            project(gqa.output, work, work.branch, stream);
            request.prepare_mlp(stream);
            project(model.mlp_gate, work, work.gate, stream);
            project(model.mlp_up, work, work.up, stream);
            request.activate_mlp(stream);
            project(model.mlp_down, work, work.branch, stream);
            request.normalize_output(stream);
            if (!defer_score)
                request.score(stream, scratch, allowed);
        }
    } catch (...) {
        request.failed = true;
        throw;
    }
    ++request.prefix;
    return score ? request.work.normalized : nullptr;
}

void MtpDraftRequest::enqueue_wave(MtpDraftInput* rows, int count, bool score,
                                   cudaStream_t stream) {
    enqueue_wave_impl(rows, count, score, stream, false);
}

namespace {

template <typename State>
void run_draft_wave_output(DraftProjectionBatch<State, DraftWorkspace>& batch, const auto& model,
                           const MtpDraftInput* rows, bool packed, const auto& apply) {
    batch.read_attention(rows, model.capabilities.online_attention);
    if (packed)
        batch.gate_attention();
    else
        apply(&State::gate_attention);
    batch.project({{model.gqa.output, &DraftWorkspace::branch}});
    if (packed) {
        batch.rms_activation(&DraftWorkspace::branch, model.attention_norm, true);
    } else {
        apply(&State::prepare_mlp);
    }
    batch.project({
        {model.mlp_gate, &DraftWorkspace::gate},
        {model.mlp_up, &DraftWorkspace::up},
    });
    if (packed) {
        batch.quantize_activation(&DraftWorkspace::gate, &DraftWorkspace::up, intermediate_size);
    } else {
        apply(&State::activate_mlp);
    }
    batch.project({{model.mlp_down, &DraftWorkspace::branch}});
    if (packed)
        batch.normalize_output(model.final_norm);
    else
        apply(&State::normalize_output);
}

}

void MtpDraftRequest::enqueue_wave_impl(MtpDraftInput* rows, int count, bool score,
                                        cudaStream_t stream, bool defer_score, Bf16* packed,
                                        bool exact) {
    if (count == 0)
        return;
    static_assert(draft_wave_rows == decoder_batch_max_mtp_lanes);
    if (rows == nullptr || count < 0 ||
        (count > draft_wave_rows && (packed == nullptr || count > draft_projection_rows))) {
        throw std::invalid_argument("Invalid MTP draft wave size");
    }
    if (count == 1) {
        auto& row = rows[0];
        row.hidden = row.request->enqueue_impl(row.position, row.token, row.hidden, score, stream,
                                               nullptr, nullptr, defer_score, row.mrope,
                                               row.rotary_position, nullptr);
        return;
    }
    std::array<State*, draft_projection_rows> states{};
    const auto* const weights = rows[0].request->state_->weights.get();
    for (int index = 0; index < count; ++index) {
        const auto& row = rows[index];
        auto& request = *row.request->state_;
        request.validate(row.position, row.token, row.hidden);
        if (request.weights.get() != weights ||
            std::find(states.begin(), states.begin() + index, &request) != states.begin() + index) {
            throw std::invalid_argument("Invalid MTP draft wave lanes");
        }
        states[index] = &request;
    }
    const auto& model = *weights->state_;
    const auto apply = [&](void (State::*function)(cudaStream_t)) {
        for (int index = 0; index < count; ++index) {
            std::invoke(function, states[index], stream);
        }
    };
    const bool grouped_rope = packed != nullptr && can_group_draft_rope(rows, count);
    try {
        const bool streaming = use_streaming_projection(
            count == 2 && packed == nullptr && model.streaming_projection, stream);
        DraftProjectionBatch<State, DraftWorkspace> batch(states.data(), count, packed, stream,
                                                          exact, streaming);
        batch.prepare_fc(rows,
                         {model.embedding, model.embedding_norm, model.hidden_norm, model.fc});
        if (packed != nullptr) {
            batch.rms_activation(&DraftWorkspace::residual, model.input_norm, false);
        } else {
            apply(&State::prepare_attention);
        }
        batch.prepare_attention(rows, count, model.gqa, score, gqa_full_geometry, grouped_rope);
        if (score) {
            run_draft_wave_output(batch, model, rows, packed != nullptr, apply);
            if (!defer_score)
                State::score_wave(states.data(), count, stream);
        }
    } catch (...) {
        for (int index = 0; index < count; ++index) {
            states[index]->failed = true;
        }
        throw;
    }
    for (int index = 0; index < count; ++index) {
        ++states[index]->prefix;
        rows[index].hidden = score ? states[index]->work.normalized : nullptr;
    }
}

bool MtpDraftRequest::prepare_depth(MtpDraftRequest& lane, DraftDepthScratch& scratch,
                                    std::uint8_t* activation, bool tensor_parallel,
                                    cudaStream_t stream) {
    const auto& model = *lane.state_->weights->state_;
    if (model.quantized_head == nullptr || activation == nullptr)
        return false;
    if (scratch.activation == activation)
        return scratch.ready;
    constexpr auto maxima_offset = static_cast<std::size_t>(decoder_batch_max_lanes) * hidden_size;
    static_assert(static_cast<std::size_t>(wide_mtp_rows) * intermediate_size >=
                  maxima_offset + (decoder_batch_max_lanes * sizeof(float)) +
                      draft_depth_winner_bytes);
    static_assert(maxima_offset % alignof(float) == 0);
    scratch.activation = activation;
    scratch.maxima = reinterpret_cast<float*>(activation + maxima_offset);
    const auto status = prepare_draft_depth(scratch, model.quantized_head, tensor_parallel, stream);
    if (status && *status != cudaSuccess) {
        scratch.activation = nullptr;
        check(*status, "Prepare depth-major INT8 MTP vocabulary projection");
    }
    scratch.ready = status.has_value();
    return scratch.ready;
}

namespace {

template <typename State>
bool score_fused_draft_depth(const DraftDepthScratch& scratch, const auto& model,
                             State* const* active, const DraftDepthRows& vocab,
                             cudaStream_t stream) {
    constexpr int rows = draft_depth_winner_rows;
    if (!scratch.fused_winner || !model.capabilities.grouped_argmax ||
        !std::all_of(active, active + rows,
                     [stream](State* row) { return row->prepare_mapped_score(stream); })) {
        return false;
    }
    std::array<TextLogitCandidate*, rows> winners{};
    for (int row = 0; row < rows; ++row)
        winners[row] = active[row]->device_score;
    check(score_draft_depth16(scratch, model.quantized_head_maxima, vocab, winners.data(), stream),
          "Score fused M16 draft vocabulary");
    for (int row = 0; row < rows; ++row) {
        auto& state = *active[row];
        state.mapped_score = state.scored = state.int8_score = true;
        state.constrained_score = state.retried_score = false;
    }
    return true;
}

int compact_draft_packet(std::span<const MtpDraftInput> rows, MtpDraftInput* packet, int* slots) {
    int size = 0;
    for (std::size_t index = 0; index < rows.size(); ++index) {
        if (rows[index].request != nullptr) {
            slots[size] = static_cast<int>(index);
            packet[size++] = rows[index];
        }
    }
    return size;
}

}

void MtpDraftRequest::enqueue_compact_wave(std::span<MtpDraftInput> rows, cudaStream_t stream) {
    std::array<MtpDraftInput, draft_wave_rows> packet;
    std::array<int, draft_wave_rows> slots{};
    const int size = compact_draft_packet(rows, packet.data(), slots.data());
    enqueue_wave_impl(packet.data(), size, true, stream, true);
    for (int index = 0; index < size; ++index) {
        rows[slots[index]].hidden = packet[index].hidden;
    }
}

void MtpDraftRequest::enqueue_depth(MtpDraftInput* rows, int count,
                                    const DraftDepthScratch& scratch, cudaStream_t stream) {
    if (rows == nullptr || count < 1 || count > decoder_batch_max_lanes) {
        throw std::invalid_argument("Invalid wide MTP depth size");
    }
    std::array<State*, decoder_batch_max_lanes> active{};
    std::array<int, decoder_batch_max_lanes / draft_wave_rows> packet_sizes{};
    DraftDepthRows vocab{};
    const MtpDraftWeights* weights = nullptr;
    int active_count = 0;
    for (int index = 0; index < count; ++index) {
        if (rows[index].request == nullptr)
            continue;
        auto* state = rows[index].request->state_.get();
        if (weights == nullptr)
            weights = state->weights.get();
        auto* const end = active.begin() + active_count;
        if (state->weights.get() != weights || std::find(active.begin(), end, state) != end) {
            throw std::invalid_argument("Invalid wide MTP depth lanes");
        }
        state->validate(rows[index].position, rows[index].token, rows[index].hidden);
        const auto& work = state->work;
        vocab.row[active_count] = {
            work.normalized,
            work.activation.values,
            work.activation.scales,
            work.logits,
        };
        active[active_count++] = state;
        ++packet_sizes[index / draft_wave_rows];
    }
    if (active_count == 0)
        return;
    try {
        for (int first = 0; first < count;) {
            const int group = first / draft_wave_rows;
            const int projection_rows =
                count == 2 * draft_wave_rows ? count : draft_projection_rows;
            const int groups = projection_rows / draft_wave_rows;
            if (first + projection_rows <= count &&
                std::all_of(packet_sizes.begin() + group, packet_sizes.begin() + group + groups,
                            [](int size) { return size == draft_wave_rows; })) {
                enqueue_wave_impl(rows + first, projection_rows, true, stream, true,
                                  reinterpret_cast<Bf16*>(scratch.activation));
                first += projection_rows;
                continue;
            }
            const auto remaining =
                static_cast<std::size_t>(std::min(draft_wave_rows, count - first));
            enqueue_compact_wave(std::span(rows + first, remaining), stream);
            first += draft_wave_rows;
        }
        constexpr int winner_rows = draft_depth_winner_rows;
        if (count == winner_rows && active_count == winner_rows &&
            score_fused_draft_depth(scratch, *weights->state_, active.data(), vocab, stream)) {
            return;
        }
        check(project_draft_depth(scratch, weights->state_->quantized_head_maxima, vocab,
                                  active_count, stream),
              "Run depth-major INT8 MTP vocabulary projection");
        int offset = 0;
        for (const int size : packet_sizes) {
            if (size != 0)
                State::select_wave(active.data() + offset, size, stream);
            offset += size;
        }
    } catch (...) {
        for (int index = 0; index < active_count; ++index)
            active[index]->failed = true;
        throw;
    }
}

void MtpDraftRequest::repair_wave(const DraftRepairs* repairs, int count, Bf16* packed,
                                  cudaStream_t stream, bool exact) {
    if (repairs == nullptr || count <= 0 ||
        (count > draft_wave_rows &&
         (packed == nullptr || count > draft_projection_rows || count % draft_wave_rows != 0))) {
        throw std::invalid_argument("Invalid MTP draft repair size");
    }
    std::array<MtpDraftInput, draft_projection_rows> rows;
    const std::span lanes(repairs, static_cast<std::size_t>(count));
    for (int depth = 0; depth < decoder_batch_max_mtp_steps; ++depth) {
        const int size = collect_draft_repairs(lanes, depth, rows.data());
        if (size == 0)
            break;
        const bool grouped =
            !exact || ((count == wide_mtp_lanes || count == draft_projection_rows) &&
                       can_group_draft_rope(rows.data(), size));
        if (packed != nullptr && size == count && grouped) {
            enqueue_wave_impl(rows.data(), size, false, stream, false, packed, exact);
            continue;
        }
        if (count <= draft_wave_rows) {
            enqueue_wave(rows.data(), size, false, stream);
            continue;
        }
        for (int first = 0; first < count; first += draft_wave_rows) {
            const int packet =
                collect_draft_repairs(lanes.subspan(first, draft_wave_rows), depth, rows.data());
            enqueue_wave(rows.data(), packet, false, stream);
        }
    }
}

int MtpDraftRequest::read_token() const {
    if (state_->failed || !state_->scored) {
        throw std::logic_error("MTP draft has no completed score to read");
    }
    if (state_->retried_score) {
        const auto& winner = state_->retry_winner;
        if (winner.token_id < 0 || winner.token_id >= vocab_size || !std::isfinite(winner.score)) {
            static_cast<void>(std::fputs(
                "INT8 MTP BF16 retry has no finite winner; dropping proposal\n", stderr));
            return -1;
        }
        return winner.token_id;
    }
    const int token = state_->score_token();
    if (token == -1 && state_->constrained_score) {
        return -1;
    }
    if (token < 0 || token >= vocab_size) {
        throw std::runtime_error("MTP argmax did not return a valid token ID");
    }
    return token;
}

bool MtpDraftRequest::retry_invalid_int8(cudaStream_t stream) {
    auto& request = *state_;
    if (!request.int8_score)
        return false;
    const int token = request.score_token();
    if (token >= 0 && token < vocab_size) {
        return false;
    }
    static_cast<void>(std::fputs(
        "INT8 MTP scores are invalid; retrying draft vocabulary head in BF16\n", stderr));
    const auto& head = request.weights->state_->lm_head;
    const auto& work = request.work;
    check(
        text_bf16_gemv(head.values, work.normalized, head.rows, head.columns, work.logits, stream),
        "Retry MTP vocabulary head in BF16");
    check(text_argmax(work.logits, vocab_size, work.argmax_scratch, work.argmax, stream),
          "Select BF16 MTP retry token");
    copy_cuda_async(&request.retry_winner, work.argmax, sizeof(request.retry_winner),
                    cudaMemcpyDeviceToHost, stream, "Copy BF16 MTP retry winner");
    request.int8_score = false;
    request.retried_score = true;
    return true;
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

const std::vector<std::int32_t>& MtpDraftRequest::prefix_physical_pages() const {
    return state_->memory.transfers().logical_pages;
}

Mxfp8KvCache MtpDraftRequest::prefix_cache_view(int rows, bool storing) const {
    if (state_->failed || rows < 0 || rows >= state_->capacity ||
        (storing ? rows > state_->prefix : state_->prefix != 0)) {
        throw std::logic_error("Invalid MTP prefix view extent");
    }
    return state_->cache;
}

const Allocations& MtpDraftRequest::prefix_cache_memory() const {
    return state_->memory;
}

void MtpDraftRequest::commit_restored_prefix(int rows) {
    state_->prefix = rows;
}

void MtpDraftRequest::rewind(int valid_tokens) {
    if (state_->failed) {
        throw std::logic_error("MTP draft request failed");
    }
    if (valid_tokens < 0 || valid_tokens > state_->prefix) {
        throw std::invalid_argument("Invalid MTP draft rewind");
    }
    state_->prefix = valid_tokens;
}

std::size_t MtpDraftRequest::device_allocation_bytes() const {
    return state_->memory.bytes();
}

}
