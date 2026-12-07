#include "sglang/decoder_prefill.h"

#include "sglang/decoder_cuda.cuh"
#include "sglang/decoder_mtp.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace sglang {
namespace decoder {
namespace {

bool valid_token(int id) {
    return id >= 0 && id < vocab_size;
}

void validate_sampling(const DecoderOptions& o) {
    if (!std::isfinite(o.temperature) || o.temperature < 0)
        throw std::invalid_argument("temperature must be finite and nonnegative");
    if (o.top_p <= 0 || o.top_p > 1)
        throw std::invalid_argument("top_p must be in (0, 1]");
    if (o.min_p < 0 || o.min_p > 1)
        throw std::invalid_argument("min_p must be in [0, 1]");
    if (o.frequency_penalty < -2 || o.frequency_penalty > 2)
        throw std::invalid_argument("frequency_penalty must be finite and in [-2, 2]");
    if (o.presence_penalty < -2 || o.presence_penalty > 2)
        throw std::invalid_argument("presence_penalty must be finite and in [-2, 2]");
    if (o.repetition_penalty <= 0 || o.repetition_penalty > 2)
        throw std::invalid_argument("repetition_penalty must be finite and in (0, 2]");
    if (o.top_k != -1 && o.top_k < 1)
        throw std::invalid_argument("top_k must be -1 or at least 1");
}

bool needs_seen_history(const DecoderOptions& o) {
    return o.presence_penalty != 0 || o.repetition_penalty != 1;
}

void validate_request_extras(const DecoderOptions& o) {
    if (o.constraint) {
        if ((o.stop_token_id && !constraint_eos(*o.stop_token_id)) ||
            !std::all_of(o.additional_stop_token_ids.begin(), o.additional_stop_token_ids.end(),
                         constraint_eos))
            throw std::invalid_argument("Constrained decoding requires the model EOS stop tokens");
        if (o.max_new_tokens < o.constraint->minimum_tokens())
            throw std::invalid_argument(o.constraint->budget_error());
    }
    if (o.logit_bias) {
        int prev = -1;
        for (const auto [tok, bias] : *o.logit_bias) {
            if (tok <= prev || !valid_token(tok) || !std::isfinite(bias) || bias == 0.0F ||
                std::abs(bias) > 1e30F)
                throw std::invalid_argument("Invalid, duplicate or unsorted decoder logit bias");
            prev = tok;
        }
    }
}
}

void validate_request(const std::vector<int>& prompt, const DecoderOptions& o, bool allow_mtp) {
    if (prompt.empty() || !std::all_of(prompt.begin(), prompt.end(), valid_token))
        throw std::invalid_argument("Prompt must contain token IDs in [0, 248320)");
    if (o.score_prompt &&
        (o.prompt_logprob_start < 0 || o.prompt_logprob_start >= static_cast<int>(prompt.size())))
        throw std::invalid_argument("Prompt logprob start falls outside the prompt");
    if ((o.stop_token_id && !valid_token(*o.stop_token_id)) ||
        !std::all_of(o.additional_stop_token_ids.begin(), o.additional_stop_token_ids.end(),
                     valid_token))
        throw std::invalid_argument("Stop token ID falls outside the vocabulary");
    if (o.top_logits < 0 || o.top_logits > vocab_size)
        throw std::invalid_argument("Top-logit count falls outside the vocabulary");
    validate_sampling(o);
    if (o.mtp_steps < 0 || o.mtp_steps > decoder_max_mtp_steps)
        throw std::invalid_argument("MTP proposal count must be in [0, 4]");
    if (o.max_num_batched_tokens < 0)
        throw std::invalid_argument("Target step budget must be nonnegative");
    validate_request_extras(o);
    if (!allow_mtp && o.mtp_steps != 0)
        throw std::invalid_argument("MTP requires serial generation");
    if (o.max_new_tokens < 0 || o.max_new_tokens > text_attention_max_tokens ||
        prompt.size() > static_cast<std::size_t>(text_attention_max_tokens - o.max_new_tokens))
        throw std::invalid_argument("Prompt and output budget must fit the 262144-token context");
    if (o.min_new_tokens < 0 || o.min_new_tokens > o.max_new_tokens)
        throw std::invalid_argument("min_new_tokens must be in [0, max_new_tokens]");
}

SamplingParameters request_sampling(const DecoderOptions& o) {
    std::uint64_t seed = 0;
    if (o.seed) {
        seed = static_cast<std::uint64_t>(*o.seed);
    } else {
        std::random_device rng;
        seed = (static_cast<std::uint64_t>(rng()) << 32) | rng();
    }
    const int k =
        o.top_k == -1 ? vocab_size : static_cast<int>(std::min<std::int64_t>(o.top_k, vocab_size));
    return {o.temperature, o.top_p, k, seed, o.min_p};
}

std::size_t logit_adjustment_bytes(const DecoderOptions& o) {
    return (o.min_new_tokens > 0 ? constraint_mask_words * sizeof(std::uint32_t) : 0) +
           (vocab_size * ((o.frequency_penalty != 0 ? sizeof(float) : 0) +
                          (needs_seen_history(o) ? sizeof(std::uint8_t) : 0)));
}

void Request::prepare_minimum_stops(const DecoderOptions& o, cudaStream_t stream) {
    minimum_stop_upload.resize(constraint_mask_words);
    const auto mark = [this](int t) {
        minimum_stop_upload[t / 32] |= std::uint32_t{1} << static_cast<unsigned>(t % 32);
    };
    mark(end_of_text);
    mark(end_of_message);
    if (o.stop_token_id)
        mark(*o.stop_token_id);
    for (const int t : o.additional_stop_token_ids)
        mark(t);
    auto* buf = memory.allocate<std::uint32_t>(constraint_mask_words);
    copy_cuda_async(buf, minimum_stop_upload.data(), constraint_mask_words * sizeof(*buf),
                    cudaMemcpyHostToDevice, stream, "Upload minimum-output stop mask");
    minimum_stop_mask = buf;
}

void Request::prepare_logit_adjustments(const DecoderOptions& o, cudaStream_t stream) {
    if (o.min_new_tokens > 0)
        prepare_minimum_stops(o, stream);
    if (o.logit_bias && !o.logit_bias->empty()) {
        auto* buf = memory.allocate<DecoderLogitBias>(o.logit_bias->size());
        copy_cuda_async(buf, o.logit_bias->data(), o.logit_bias->size() * sizeof(*buf),
                        cudaMemcpyHostToDevice, stream, "Upload logit bias");
        logit_bias = buf;
    }
    if (o.frequency_penalty != 0) {
        output_penalties.frequency = static_cast<float>(o.frequency_penalty);
        output_penalties.frequency_totals = memory.allocate<float>(vocab_size);
        zero_cuda_async(output_penalties.frequency_totals, vocab_size * sizeof(float), stream,
                        "Initialize frequency penalties");
    }
    if (needs_seen_history(o)) {
        output_penalties.presence = static_cast<float>(o.presence_penalty);
        output_penalties.repetition = o.repetition_penalty;
        output_penalties.seen = memory.allocate<std::uint8_t>(vocab_size);
        zero_cuda_async(output_penalties.seen, vocab_size, stream, "Initialize seen-token history");
    }
}

void AdjustedLogitsWorkspace::prepare(Allocations& memory, Request& req, const DecoderOptions& o,
                                      cudaStream_t stream) {
    req.prepare_logit_adjustments(o, stream);
    if (o.constraint && mask == nullptr)
        mask = memory.allocate<std::uint32_t>(constraint_mask_words);
    if (o.repetition_penalty != 1) {
        const bool ranked = o.samples() || o.generated_top_logprobs >= 0;
        if (repetition == nullptr || (ranked && !repetition_ranked)) {
            repetition_bytes = repetition_workspace_bytes(vocab_size, ranked);
            repetition = memory.allocate<std::byte>(repetition_bytes);
            repetition_ranked = ranked;
        }
    } else {
        if (logits == nullptr)
            logits = memory.allocate<float>(vocab_size);
        if (o.samples() && sampling == nullptr) {
            sampling_bytes = biased_sampling_workspace_bytes(vocab_size);
            sampling = memory.allocate<std::byte>(sampling_bytes);
        }
    }
}

void AdjustedLogitsWorkspace::apply(const Request& req, const Workspace& work,
                                    const DecoderOptions& o, const std::uint32_t* allowed,
                                    DecodePosition pos, cudaStream_t stream) const {
    const int n = o.logit_bias ? static_cast<int>(o.logit_bias->size()) : 0;
    const auto* denied = pos.generated < o.min_new_tokens ? req.minimum_stop_mask : nullptr;
    check(adjust_logits(work.logits, logits, vocab_size, req.logit_bias, n, {allowed, denied},
                        req.output_penalties, pos.previous_token, stream),
          "Adjust decoder logits");
}

void AdjustedLogitsWorkspace::select(const Request& req, Workspace& work, const DecoderOptions& o,
                                     const ConstraintCursor* allowed,
                                     const SamplingParameters* params, int pos, int prev_tok,
                                     cudaStream_t stream,
                                     GeneratedLogprobReadback* logprobs) const {
    if (allowed != nullptr) {
        if (allowed->ids().empty())
            throw std::logic_error("Output constraint has no remaining continuation");
        copy_cuda_async(mask, allowed->mask().data(), constraint_mask_words * sizeof(*mask),
                        cudaMemcpyHostToDevice, stream, "Upload allowed token mask");
    }
    const auto* allow_mask = allowed != nullptr ? mask : nullptr;
    if (o.repetition_penalty != 1) {
        select_repetition(req, work, o, allow_mask, prev_tok,
                          {
                              params,
                              pos,
                              &work.argmax->token_id,
                              logprobs != nullptr ? o.generated_top_logprobs : -1,
                              logprobs,
                          },
                          stream);
        return;
    }
    apply(req, work, o, allow_mask, {pos, prev_tok}, stream);
    if (params != nullptr) {
        check(sample_logits(logits, vocab_size, &work.argmax->token_id, *params, pos, sampling,
                            sampling_bytes, stream),
              "Sample adjusted logits");
    } else {
        check(text_argmax(logits, vocab_size, work.argmax_scratch, work.argmax, stream),
              "Choose highest adjusted logit");
        if (allowed != nullptr || pos < o.min_new_tokens)
            check(check_allowed_logit(logits, &work.argmax->token_id, stream),
                  "Validate unmasked adjusted token");
    }
}

void AdjustedLogitsWorkspace::select_repetition(const Request& req, const Workspace& work,
                                                const DecoderOptions& o,
                                                const std::uint32_t* allowed, int prev_tok,
                                                RepetitionSelection sel,
                                                cudaStream_t stream) const {
    const int n = o.logit_bias ? static_cast<int>(o.logit_bias->size()) : 0;
    const auto* denied = sel.position < o.min_new_tokens ? req.minimum_stop_mask : nullptr;
    check(select_repetition_logits(work.logits, vocab_size, req.logit_bias, n, {allowed, denied},
                                   req.output_penalties, prev_tok, sel, repetition,
                                   repetition_bytes, stream),
          "Select from repetition-adjusted logits");
}

int RequestProgress::capacity(int prompt, const DecoderOptions& o) {
    return prompt +
           std::max(o.max_new_tokens, static_cast<int>(o.score_prompt || o.label_token_ids)) - 1;
}
int RequestProgress::remaining_prompt(int prompt) const {
    return position < prompt ? prompt - position : 0;
}
int RequestProgress::remaining_output(const DecoderOptions& o) const {
    return o.max_new_tokens - generated;
}
void RequestProgress::advance(int rows) {
    position += rows;
}

void RequestProgress::select(Request& req, Workspace& work, const DecoderOptions& o,
                             const ConstraintWorkspace& scratch, const SamplingParameters* sampling,
                             void* sampling_ws, cudaStream_t stream,
                             const AdjustedLogitsWorkspace* adjusted) {
    if (o.constraint)
        constraint.candidates(*o.constraint, remaining_output(o), adjusted != nullptr);
    if (adjusted != nullptr) {
        adjusted->select(req, work, o, o.constraint ? &constraint : nullptr, sampling, generated,
                         last_token, stream);
    } else if (o.constraint) {
        select_constrained(work, scratch, constraint, sampling, generated, sampling_ws, stream);
    } else if (sampling != nullptr) {
        check(sample_logits(work.logits, vocab_size, &work.argmax->token_id, *sampling, generated,
                            sampling_ws, stream),
              "Sample decoder logits");
    }
    auto& tx = req.memory.transfers();
    copy_cuda_async(&tx.winner, &work.argmax->token_id, sizeof(tx.winner), cudaMemcpyDeviceToHost,
                    stream, "Read selected token");
    if (!tx.logits.empty())
        copy_cuda_async(tx.logits.data(), work.logits, tx.logits.size() * sizeof(Bf16),
                        cudaMemcpyDeviceToHost, stream, "Read decoder step logits");
}

std::optional<DecoderFinishReason>
RequestProgress::finish_token(const DecoderOptions& o, ConstraintCursor& c, int token, int rem) {
    if (o.constraint) {
        if (c.commit(token, *o.constraint, rem))
            return DecoderFinishReason::constraint;
    } else if (o.stops_at(token)) {
        return DecoderFinishReason::stop;
    }
    return rem == 0 ? std::optional{DecoderFinishReason::length} : std::nullopt;
}

std::optional<DecoderFinishReason> RequestProgress::commit_single(const DecoderOptions& o,
                                                                  int token, bool check_text_stop) {
    last_token = token;
    ++generated;
    const auto finish = finish_token(o, constraint, token, remaining_output(o));
    if (check_text_stop && o.text_stop && o.text_stop(&token, 1, finish.has_value()) == 1)
        return DecoderFinishReason::stop;
    return finish;
}

int validate_winner(int winner, bool sampled, bool constrained) {
    if (!valid_token(winner)) {
        if (constrained && winner == -1)
            throw DecoderConstraintError();
        if (sampled && winner == -1)
            throw DecoderSamplingError();
        throw std::runtime_error("Greedy selection did not produce a valid token ID");
    }
    return winner;
}

int read_token(Request& req, bool sampled, bool constrained) {
    return validate_winner(req.memory.transfers().winner, sampled, constrained);
}
}

using namespace decoder;

bool Decoder::has_int8_draft_head() const {
    return model_->mtp_weights != nullptr;
}
bool Decoder::has_certified_vocab() const {
    return model_->tc_vocab != nullptr;
}
int Decoder::paired_prefill_threshold() {
    return 2 * batch_prefill_tile_rows;
}
std::string_view Decoder::accelerator_name() const {
    return model_->accelerator_name;
}

std::optional<int> Decoder::cuda_device_for_rank(int rank) const {
    if (rank == 0)
        return model_->device;
    if (rank == 1 && tp_)
        return tp_->peer_device;
    return std::nullopt;
}

void Decoder::Model::normalize_final(Workspace& work, cudaStream_t stream,
                                     const TextModelStateRow* state) const {
    if (state != nullptr)
        check(text_final_rms_bound(work.hidden, work.residual, final_norm, work.normalized, state,
                                   stream),
              "Normalize bound final residual");
    else
        check(text_rms_norm(work.hidden, work.residual, final_norm, hidden_size, work.normalized,
                            nullptr, stream),
              "Normalize final residual");
}

bool Decoder::Model::compute_eager_decode_logits(const ForwardLane* lanes, int count,
                                                 cudaStream_t stream) const {
    DecodeHeadRows rows;
    if (count != static_cast<int>(rows.size()))
        return false;
    for (int i = 0; i < count; ++i)
        rows[i] = &lanes[i].request->work;
    compute_decode_logits(rows, stream);
    return true;
}

void Decoder::Model::compute_decode_logits(const DecodeHeadRows& rows, cudaStream_t stream,
                                           const DecodeStateRows* states) const {
    DecodeHeadProjections proj;
    static_assert(std::tuple_size_v<DecodeHeadRows> == std::tuple_size_v<DecodeHeadProjections>);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& w = *rows[i];
        normalize_final(w, stream, states != nullptr ? (*states)[i] : nullptr);
        proj[i] = {w.normalized, w.logits};
    }
    check(decode_bf16_lm_head_batch(lm_head.values, lm_head.rows, lm_head.columns, proj, stream),
          "Run grouped decode LM head");
    for (const auto* w : rows)
        check(text_argmax(w->logits, vocab_size, w->argmax_scratch, w->argmax, stream),
              "Select greedy token");
}

void Decoder::Model::compute_prefill_logits(Workspace& work, cudaStream_t stream) const {
    normalize_final(work, stream);
    check(text_bf16_gemv(lm_head.values, work.normalized, lm_head.rows, lm_head.columns,
                         work.logits, stream),
          "Run BF16 projection");
}

void Decoder::Model::enqueue_label_logits(Request& req, cudaStream_t stream) const {
    compute_prefill_logits(req.work, stream);
    auto& logits = req.memory.transfers().logits;
    check(cudaMemcpyAsync(logits.data(), req.work.logits, logits.size() * sizeof(logits[0]),
                          cudaMemcpyDeviceToHost, stream),
          "Read final prompt logits");
}

void Decoder::Model::compute_logits(Workspace& work, cudaStream_t stream, bool decode,
                                    const TextModelStateRow* state) const {
    if (decode) {
        normalize_final(work, stream, state);
        check(decode_bf16_lm_head(lm_head.values, work.normalized, lm_head.rows, lm_head.columns,
                                  work.logits, stream),
              "Run decode LM head");
    } else {
        compute_prefill_logits(work, stream);
    }
    check(text_argmax(work.logits, vocab_size, work.argmax_scratch, work.argmax, stream),
          "Select greedy token");
}
}
