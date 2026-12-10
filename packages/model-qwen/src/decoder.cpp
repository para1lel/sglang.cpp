#include "sglang/decoder_mtp.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/backend/tensor_parallel.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <unistd.h>

namespace sglang::decoder {
namespace {

bool valid_token(int id) {
    return id >= 0 && id < vocab_size;
}

bool needs_seen_history(const DecoderOptions& o) {
    return o.presence_penalty != 0 || o.repetition_penalty != 1;
}

std::uint64_t u64(int n) {
    return static_cast<std::uint64_t>(n);
}

struct WeightSlice {
    int first;
    int count;
};

struct Fp8RowPack {
    std::string_view stem;
    int full_rows;
    std::initializer_list<WeightSlice> slices;
    Fp8Weight* weight;
};

enum class Axis { rows, columns };

WeightSlice rank_slice(const WeightSharding& sh, int extent) {
    const int n = extent / sh.world_size;
    return {sh.rank * n, n};
}

void check_fp8_slice(WeightSlice s, const std::string& label) {
    if (s.first % text_fp8_group_size != 0 || s.count % text_fp8_group_size != 0)
        throw std::invalid_argument(label + " must align to " +
                                    std::to_string(text_fp8_group_size));
}

const std::uint8_t* upload_slice(const QwenWeightUpload& u, const std::string& name,
                                 TensorDtype dtype, std::initializer_list<std::uint64_t> shape,
                                 WeightSlice s, Axis axis = Axis::rows,
                                 std::uint8_t* dst = nullptr) {
    const auto& t = u.checkpoint->tensor(name, dtype, shape);
    const auto rows = *shape.begin();
    const bool cols = axis == Axis::columns;
    const auto full = cols ? *(shape.begin() + 1) : rows;
    if (s.first < 0 || s.count < 0 || static_cast<std::uint64_t>(s.first) + s.count > full)
        throw std::invalid_argument((cols ? "column slice outside " : "row slice outside ") + name);
    const bool whole = static_cast<std::uint64_t>(s.count) == full;
    const bool strided = cols && rows != 0 && !whole;
    const auto pitch = strided ? t.size_bytes / rows : t.size_bytes;
    const auto unit = whole ? 0 : pitch / full;
    const auto width = whole ? t.size_bytes : unit * s.count;
    const auto* src = t.data + (unit * s.first);
    const auto bytes = strided ? width * rows : width;
    if (dst == nullptr)
        dst = u.memory->allocate<std::uint8_t>(bytes);
    if (strided)
        check(cudaMemcpy2DAsync(dst, width, src, pitch, width, rows, cudaMemcpyHostToDevice,
                                u.stream),
              name.c_str());
    else
        copy_cuda_async(dst, src, bytes, cudaMemcpyHostToDevice, u.stream, name.c_str());
    return dst;
}

Fp8Weight upload_fp8(const QwenWeightUpload& u, std::string& name, int rows, int cols,
                     WeightSlice s, Axis axis, std::uint8_t* vals = nullptr,
                     Bf16* scales = nullptr) {
    const auto base = name.size();
    const auto* dv = upload_slice(u, name.append(".weight"), TensorDtype::F8_E4M3,
                                  {u64(rows), u64(cols)}, s, axis, vals);
    name.resize(base);
    const auto* ds = reinterpret_cast<const Bf16*>(
        upload_slice(u, name.append(".weight_scale_inv"), TensorDtype::BF16,
                     {u64(text_fp8_group_count(rows)), u64(text_fp8_group_count(cols))},
                     {s.first / text_fp8_group_size, s.count / text_fp8_group_size}, axis,
                     reinterpret_cast<std::uint8_t*>(scales)));
    name.resize(base);
    return {dv, ds, axis == Axis::rows ? s.count : rows, axis == Axis::columns ? s.count : cols};
}

const Bf16* bf16_packed_rows(const QwenWeightUpload& u, const std::string& name,
                             std::initializer_list<std::uint64_t> shape,
                             std::initializer_list<WeightSlice> slices) {
    std::uint64_t row_elems = 1;
    for (const auto* d = shape.begin() + 1; d != shape.end(); ++d)
        row_elems *= *d;
    std::size_t rows = 0;
    for (const auto& s : slices) {
        if (s.count < 0)
            throw std::invalid_argument("negative row slice of " + name);
        rows += static_cast<std::size_t>(s.count);
    }
    auto* dst = u.memory->allocate<Bf16>(rows * row_elems);
    auto* cur = dst;
    for (const auto& s : slices) {
        upload_slice(u, name, TensorDtype::BF16, shape, s, Axis::rows,
                     reinterpret_cast<std::uint8_t*>(cur));
        cur += static_cast<std::size_t>(s.count) * row_elems;
    }
    return dst;
}

Fp8Weight fp8_matrix_columns(const QwenWeightUpload& u, std::string stem, int rows, int full_cols,
                             WeightSlice slice) {
    check_fp8_slice(slice, "FP8 column slice of " + stem);
    return upload_fp8(u, stem, rows, full_cols, slice, Axis::columns);
}

void packed_fp8(const QwenWeightUpload& u, const std::string& prefix, int cols,
                std::initializer_list<Fp8RowPack> packs) {
    if (cols % text_fp8_group_size != 0)
        throw std::invalid_argument("FP8 bank width misaligned");
    int total_rows = 0;
    for (const auto& p : packs) {
        p.weight->rows = 0;
        for (const auto& s : p.slices) {
            check_fp8_slice(s, "FP8 row slice of " + prefix + std::string(p.stem));
            p.weight->rows += s.count;
        }
        total_rows += p.weight->rows;
    }
    const int scols = text_fp8_group_count(cols);
    auto* vals = u.memory->allocate<std::uint8_t>(static_cast<std::size_t>(total_rows) * cols);
    auto* scales = u.memory->allocate<Bf16>(
        static_cast<std::size_t>(text_fp8_group_count(total_rows)) * scols);
    std::string name;
    for (const auto& p : packs) {
        *p.weight = {vals, scales, p.weight->rows, cols};
        name.assign(prefix).append(p.stem);
        for (const auto& s : p.slices) {
            upload_fp8(u, name, p.full_rows, cols, s, Axis::rows, vals, scales);
            vals += static_cast<std::size_t>(s.count) * cols;
            scales += static_cast<std::size_t>(s.count / text_fp8_group_size) * scols;
        }
    }
}

GdnLayer load_gdn(const QwenWeightUpload& w, const WeightSharding& sh, const std::string& p) {
    const auto qk = rank_slice(sh, text_gdn_qk_width);
    const auto z = rank_slice(sh, text_gdn_value_width);
    const auto h = rank_slice(sh, text_gdn_value_heads);
    const std::initializer_list<WeightSlice> qkv{
        qk,
        {text_gdn_qk_width + qk.first, qk.count},
        {(2 * text_gdn_qk_width) + z.first, z.count},
    };
    GdnLayer l{};
    packed_fp8(w, p, hidden_size,
               {
                   {"in_proj_qkv", text_gdn_qkv_width, qkv, &l.qkv},
                   {"in_proj_z", text_gdn_value_width, {z}, &l.z},
               });
    l.b = w.bf16_matrix_rows(p + "in_proj_b.weight", text_gdn_value_heads, hidden_size, h.first,
                             h.count);
    l.a = w.bf16_matrix_rows(p + "in_proj_a.weight", text_gdn_value_heads, hidden_size, h.first,
                             h.count);
    l.recurrent = {
        bf16_packed_rows(w, p + "conv1d.weight", {text_gdn_qkv_width, 1, text_gdn_history_taps + 1},
                         qkv),
        bf16_packed_rows(w, p + "A_log", {text_gdn_value_heads}, {h}),
        bf16_packed_rows(w, p + "dt_bias", {text_gdn_value_heads}, {h}),
        w.bf16(p + "norm.weight", {text_gdn_head_dim}),
    };
    l.output = fp8_matrix_columns(w, p + "out_proj", hidden_size, text_gdn_value_width, z);
    return l;
}

void validate_extras(const DecoderOptions& o) {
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

void validate_sampling_and_extras(const DecoderOptions& o) {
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
    validate_extras(o);
}

auto first_span(const MultimodalPrompt& p, int pos) {
    return std::lower_bound(
        p.spans.begin(), p.spans.end(), pos,
        [](const DecoderMediaSpan& s, int t) { return s.token_begin + s.rows <= t; });
}

const Bf16* feature_at(const MultimodalInput& in, const DecoderMediaSpan& s, int pos) {
    return in.features[s.media_index].get() +
           (static_cast<std::size_t>(s.feature_begin + pos - s.token_begin) * hidden_size);
}
}

std::string require_sm100_device_name(int device) {
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, device), "Read decoder CUDA device properties");
    if (p.major != 10 || p.minor != 0)
        throw std::invalid_argument("The decoder requires an sm_100 CUDA device");
    return p.name;
}

bool wide_mtp_width(int lanes) {
    return lanes == wide_mtp_lanes || lanes == 2 * wide_mtp_lanes || lanes == max_wide_mtp_lanes;
}

void WeightSharding::validate() const {
    if (world_size != 1 && world_size != 2)
        throw std::invalid_argument("Weight sharding supports world sizes 1 and 2");
    if (rank < 0 || rank >= world_size)
        throw std::invalid_argument("Weight sharding rank outside its world");
    if (QwenTextModel::query_heads % world_size != 0 || QwenTextModel::kv_heads % world_size != 0 ||
        QwenTextModel::gdn_key_heads % world_size != 0 ||
        QwenTextModel::gdn_value_heads % world_size != 0 ||
        qwen_text_model.intermediate_size % world_size != 0)
        throw std::invalid_argument("Weight sharding leaves a remainder on a parallel axis");
    if ((text_gqa_q_gate_width / world_size) % text_fp8_group_size != 0 ||
        (text_gqa_kv_width / world_size) % text_fp8_group_size != 0 ||
        (text_gdn_qkv_width / world_size) % text_fp8_group_size != 0 ||
        (text_gdn_value_width / world_size) % text_fp8_group_size != 0 ||
        (intermediate_size / world_size) % text_fp8_group_size != 0)
        throw std::invalid_argument("Weight sharding is not aligned to FP8 scale blocks");
}

const Bf16* QwenWeightUpload::bf16(const std::string& name,
                                   std::initializer_list<std::uint64_t> shape) const {
    return reinterpret_cast<const Bf16*>(
        upload_slice(*this, name, TensorDtype::BF16, shape, {0, static_cast<int>(*shape.begin())}));
}

Bf16Weight QwenWeightUpload::bf16_matrix_rows(const std::string& name, int full_rows, int cols,
                                              int first_row, int row_count) const {
    return {
        reinterpret_cast<const Bf16*>(upload_slice(
            *this, name, TensorDtype::BF16, {u64(full_rows), u64(cols)}, {first_row, row_count})),
        row_count,
        cols,
    };
}

GqaLayer load_qwen_gqa(const QwenWeightUpload& w, const WeightSharding& sh, const std::string& p) {
    const auto qg = rank_slice(sh, text_gqa_q_gate_width);
    const auto kv = rank_slice(sh, text_gqa_kv_width);
    GqaLayer l{};
    packed_fp8(w, p, hidden_size,
               {
                   {"q_proj", text_gqa_q_gate_width, {qg}, &l.q_gate},
                   {"k_proj", text_gqa_kv_width, {kv}, &l.key},
                   {"v_proj", text_gqa_kv_width, {kv}, &l.value},
               });
    l.query_norm = w.bf16(p + "q_norm.weight", {mxfp8_head_dim});
    l.key_norm = w.bf16(p + "k_norm.weight", {mxfp8_head_dim});
    l.output = fp8_matrix_columns(w, p + "o_proj", hidden_size, text_gqa_q_width,
                                  rank_slice(sh, text_gqa_q_width));
    return l;
}

std::tuple<Fp8Weight, Fp8Weight, Fp8Weight>
load_qwen_mlp(const QwenWeightUpload& w, const WeightSharding& sh, const std::string& p) {
    const auto ffn = rank_slice(sh, intermediate_size);
    Fp8Weight gate;
    Fp8Weight up;
    packed_fp8(w, p, hidden_size,
               {
                   {"mlp.gate_proj", intermediate_size, {ffn}, &gate},
                   {"mlp.up_proj", intermediate_size, {ffn}, &up},
               });
    return {gate, up,
            fp8_matrix_columns(w, p + "mlp.down_proj", hidden_size, intermediate_size, ffn)};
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
    validate_sampling_and_extras(o);
    if (o.mtp_steps < 0 || o.mtp_steps > decoder_max_mtp_steps)
        throw std::invalid_argument("MTP proposal count must be in [0, 4]");
    if (o.max_num_batched_tokens < 0)
        throw std::invalid_argument("Target step budget must be nonnegative");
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

void AdjustedLogitsWorkspace::prepare(Allocations& memory, Request& req, const DecoderOptions& o,
                                      cudaStream_t stream) {
    if (o.min_new_tokens > 0) {
        req.minimum_stop_upload.resize(constraint_mask_words);
        const auto mark = [&](int t) {
            req.minimum_stop_upload[t / 32] |= std::uint32_t{1} << static_cast<unsigned>(t % 32);
        };
        mark(end_of_text);
        mark(end_of_message);
        if (o.stop_token_id)
            mark(*o.stop_token_id);
        for (const int t : o.additional_stop_token_ids)
            mark(t);
        auto* buf = req.memory.allocate<std::uint32_t>(constraint_mask_words);
        copy_cuda_async(buf, req.minimum_stop_upload.data(), constraint_mask_words * sizeof(*buf),
                        cudaMemcpyHostToDevice, stream, "Upload minimum-output stop mask");
        req.minimum_stop_mask = buf;
    }
    if (o.logit_bias && !o.logit_bias->empty()) {
        auto* buf = req.memory.allocate<DecoderLogitBias>(o.logit_bias->size());
        copy_cuda_async(buf, o.logit_bias->data(), o.logit_bias->size() * sizeof(*buf),
                        cudaMemcpyHostToDevice, stream, "Upload logit bias");
        req.logit_bias = buf;
    }
    if (o.frequency_penalty != 0) {
        req.output_penalties.frequency = static_cast<float>(o.frequency_penalty);
        req.output_penalties.frequency_totals = req.memory.allocate<float>(vocab_size);
        zero_cuda_async(req.output_penalties.frequency_totals, vocab_size * sizeof(float), stream,
                        "Initialize frequency penalties");
    }
    if (needs_seen_history(o)) {
        req.output_penalties.presence = static_cast<float>(o.presence_penalty);
        req.output_penalties.repetition = o.repetition_penalty;
        req.output_penalties.seen = req.memory.allocate<std::uint8_t>(vocab_size);
        zero_cuda_async(req.output_penalties.seen, vocab_size, stream,
                        "Initialize seen-token history");
    }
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

void AdjustedLogitsWorkspace::select(const Request& req, Workspace& work, const DecoderOptions& o,
                                     const ConstraintCursor* allowed, int pos,
                                     const SamplingParameters* params, int prev_tok,
                                     cudaStream_t stream,
                                     GeneratedLogprobReadback* logprobs) const {
    if (allowed != nullptr) {
        if (allowed->ids().empty())
            throw std::logic_error("Output constraint has no remaining continuation");
        copy_cuda_async(mask, allowed->mask().data(), constraint_mask_words * sizeof(*mask),
                        cudaMemcpyHostToDevice, stream, "Upload allowed token mask");
    }
    const auto* allow_mask = allowed != nullptr ? mask : nullptr;
    const auto* denied = pos < o.min_new_tokens ? req.minimum_stop_mask : nullptr;
    const int n = o.logit_bias ? static_cast<int>(o.logit_bias->size()) : 0;
    if (o.repetition_penalty != 1) {
        const RepetitionSelection sel{
            params,
            pos,
            &work.argmax->token_id,
            logprobs != nullptr ? o.generated_top_logprobs : -1,
            logprobs,
        };
        check(select_repetition_logits(work.logits, vocab_size, req.logit_bias, n,
                                       {allow_mask, denied}, req.output_penalties, prev_tok, sel,
                                       repetition, repetition_bytes, stream),
              "Select from repetition-adjusted logits");
        return;
    }
    check(adjust_logits(work.logits, logits, vocab_size, req.logit_bias, n, {allow_mask, denied},
                        req.output_penalties, prev_tok, stream),
          "Adjust decoder logits");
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

void RequestProgress::select(Request& req, Workspace& work, const DecoderOptions& o,
                             const ConstraintWorkspace& scratch, const SamplingParameters* sampling,
                             void* sampling_ws, cudaStream_t stream,
                             const AdjustedLogitsWorkspace* adjusted) {
    if (o.constraint)
        constraint.candidates(*o.constraint, o.max_new_tokens - generated, adjusted != nullptr);
    if (adjusted != nullptr) {
        adjusted->select(req, work, o, o.constraint ? &constraint : nullptr, generated, sampling,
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
    const auto finish = finish_token(o, constraint, token, o.max_new_tokens - generated);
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

const Bf16* MediaPrefill::feature(int pos) const {
    const auto s = first_span(input->prompt, pos);
    return (s == input->prompt.spans.end() || pos < s->token_begin) ? nullptr
                                                                    : feature_at(*input, *s, pos);
}

void MediaPrefill::substitute(Bf16* emb, int pos, int rows, cudaStream_t stream) const {
    const auto& p = input->prompt;
    const int end = pos + rows;
    for (auto s = first_span(p, pos); s != p.spans.end() && s->token_begin < end; ++s) {
        const int start = std::max(pos, s->token_begin);
        const int count = std::min(end, s->token_begin + s->rows) - start;
        check(cudaMemcpyAsync(emb + (static_cast<std::size_t>(start - pos) * hidden_size),
                              feature_at(*input, *s, start),
                              static_cast<std::size_t>(count) * hidden_size * sizeof(Bf16),
                              cudaMemcpyDeviceToDevice, stream),
              "Substitute visual embeddings");
    }
}

MediaPrefill upload_media_positions(Request& req, const MultimodalInput& in, cudaStream_t stream) {
    const auto& pos = in.prompt.positions;
    auto* dev = req.memory.allocate<MropePosition>(pos.size());
    copy_cuda_async(dev, pos.data(), pos.size() * sizeof(MropePosition), cudaMemcpyHostToDevice,
                    stream, "Upload multimodal rotary positions");
    return {&in, dev};
}

std::shared_ptr<MultimodalInput> prepare_input(const std::vector<int>& template_ids,
                                               const std::vector<DecoderMedia>& media,
                                               std::shared_ptr<const Allocations> model) {
    auto in = std::make_shared<MultimodalInput>();
    in->model = std::move(model);
    std::vector<DecoderMediaLayout> layouts;
    layouts.reserve(media.size());
    in->features.reserve(media.size());
    for (const auto& item : media) {
        const auto rows = decoder_media_feature_rows(item.layout);
        const auto addr = reinterpret_cast<std::uintptr_t>(item.features.get());
        if (addr == 0 || item.features.use_count() == 0 || addr % alignof(Bf16) != 0 ||
            item.feature_elements != static_cast<std::size_t>(rows) * hidden_size)
            throw std::invalid_argument("Visual features must match the grid and model width");
        layouts.push_back(item.layout);
        in->features.push_back(std::static_pointer_cast<const Bf16>(item.features));
    }
    in->prompt = prepare_multimodal_prompt(template_ids, layouts);
    return in;
}

void validate_feature_device(const MultimodalInput& in, int device) {
    for (const auto& f : in.features) {
        cudaPointerAttributes attr{};
        check(cudaPointerGetAttributes(&attr, f.get()), "Inspect visual features");
        if (attr.type != cudaMemoryTypeDevice || attr.device != device)
            throw std::invalid_argument("Visual features must reside on the decoder CUDA device");
    }
}
}

namespace sglang {
namespace {

using namespace decoder;

void commit_arena(DeviceArena& arena) {
    if (arena.committed())
        return;
    constexpr auto min_ws = std::size_t{12} * 1024 * 1024 * 1024;
    const auto rem = arena.startup_remaining_bytes();
    arena.commit(rem - std::max(rem / 3, std::min(min_ws, rem / 2)));
}

void throw_parallel_cuda_error(int status, const char* msg) {
    check(static_cast<cudaError_t>(status), msg);
}

template <typename Model> void fill_rank_info(TpRuntimeInfo::Rank& e, int rank, const Model& m) {
    e.local_rank = rank;
    e.cuda_device = m.device;
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, m.device), "Read CUDA device UUID");
    std::memcpy(e.uuid, p.uuid.bytes, sizeof(e.uuid));
    e.pid = static_cast<long>(getpid());
    e.nccl_established = true;
    e.weight_bytes = m.memory->bytes();
    if (m.mtp_weights) {
        const auto& d = *m.mtp_weights;
        e.draft_weight_bytes = d.memory.bytes();
        e.weight_bytes += e.draft_weight_bytes;
        e.draft_vocab_begin = d.vocab_begin;
        e.draft_vocab_rows = d.lm_head.rows;
        e.draft_kv_heads = d.geometry.kv_heads;
    }
    e.lm_head = m.lm_head.values != nullptr;
    e.mtp = m.mtp_weights != nullptr;
}

template <typename Tp> void load_peer_and_staging(Tp& tp, const std::filesystem::path& ckpt) {
    constexpr auto rows = static_cast<std::size_t>(tp_max_forward_lanes) * hidden_size;
    constexpr auto packed_bytes = static_cast<std::size_t>(max_wide_mtp_rows) * intermediate_size;
    {
        const DeviceScope scope(tp.peer_device);
        tp.peer = std::make_unique<DecoderModel>(ckpt, tp.peer_device, WeightSharding{1, 2});
    }
    for (int r = 0; r < 2; ++r) {
        const int rdev = tp.group->device(r);
        const DeviceScope scope(rdev);
        auto& b = tp.staging[r];
        b = std::make_unique<Allocations>(rdev);
        tp.partials[r].attention = b->template allocate<Bf16>(rows);
        tp.partials[r].hidden = b->template allocate<Bf16>(rows);
        tp.packed[r] = b->template allocate<std::uint8_t>(packed_bytes);
        b->open_stream();
        zero_cuda_async(tp.partials[r].attention, rows * sizeof(Bf16), b->stream(),
                        "Initialize NCCL staging");
    }
    Bf16* const bufs[] = {tp.partials[0].attention, tp.partials[1].attention};
    const cudaStream_t streams[] = {tp.staging[0]->stream(), tp.staging[1]->stream()};
    tp.group->warm_nccl(bufs, streams, rows);
    for (const auto& b : tp.staging)
        b->close_stream();
    const DeviceScope scope(tp.peer_device);
    tp.staging[1]->open_stream(nullptr, cudaStreamDefault);
    tp.peer_stream = tp.staging[1]->stream();
}

template <typename Tp> void close_tp_gpu(Tp& tp, bool fenced) {
    if (tp.group && !tp_verify_graph::close(tp.verification_capture, *tp.group, fenced))
        throw std::runtime_error("Could not close the tensor-parallel verification graph");
    if (tp.peer_stream != nullptr) {
        DeviceScope scope(tp.peer_device);
        if (fenced)
            tp.staging[1]->close_stream_after_quiesce();
        else
            tp.staging[1]->close_stream();
        tp.peer_stream = nullptr;
        scope.restore();
    }
    if (tp.peer_head_ready != nullptr) {
        const DeviceScope peer(tp.peer_device);
        check(cudaEventDestroy(tp.peer_head_ready), "Destroy peer head completion event");
        tp.peer_head_ready = nullptr;
    }
    if (tp.draft_input_ready != nullptr) {
        const DeviceScope primary(tp.device);
        check(cudaEventDestroy(tp.draft_input_ready), "Destroy MTP input handoff event");
        tp.draft_input_ready = nullptr;
    }
}
}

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
    DecodeHeadProjections proj;
    if (count != static_cast<int>(proj.size()))
        return false;
    for (int i = 0; i < count; ++i) {
        auto& w = lanes[i].request->work;
        normalize_final(w, stream);
        proj[i] = {w.normalized, w.logits};
    }
    check(decode_bf16_lm_head_batch(lm_head.values, lm_head.rows, lm_head.columns, proj, stream),
          "Run grouped decode LM head");
    for (int i = 0; i < count; ++i) {
        const auto& w = lanes[i].request->work;
        check(text_argmax(w.logits, vocab_size, w.argmax_scratch, w.argmax, stream),
              "Select greedy token");
    }
    return true;
}

void Decoder::Model::compute_prefill_logits(Workspace& work, cudaStream_t stream) const {
    normalize_final(work, stream);
    check(text_bf16_gemv(lm_head.values, work.normalized, lm_head.rows, lm_head.columns,
                         work.logits, stream),
          "Run BF16 projection");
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

Decoder::Model::Model(const std::filesystem::path& directory, int cuda_device,
                      const decoder::WeightSharding& sharding)
    : device(cuda_device), memory(std::make_shared<decoder::QwenAllocations>(cuda_device)) {
    sharding.validate();
    DeviceScope dev(device);
    accelerator_name = require_sm100_device_name(device);
    auto& ckpt = memory->transfers().checkpoint;
    ckpt = std::make_unique<Checkpoint>(directory);
    const auto& m = ckpt->text_model();
    memory->open_stream();
    const QwenWeightUpload w{ckpt.get(), memory.get(), memory->stream()};
    const std::string root = "model.language_model.";
    embedding = w.bf16(root + "embed_tokens.weight", {u64(m.vocab_size), u64(m.hidden_size)});
    final_norm = w.bf16(root + "norm.weight", {u64(m.hidden_size)});
    if (sharding.rank == 0)
        lm_head =
            w.bf16_matrix_rows("lm_head.weight", m.vocab_size, m.hidden_size, 0, m.vocab_size);
    for (int i = 0; i < m.layer_count; ++i) {
        const auto p = root + "layers." + std::to_string(i) + ".";
        auto& l = layers[i];
        l.input_norm = w.bf16(p + "input_layernorm.weight", {hidden_size});
        l.attention_norm = w.bf16(p + "post_attention_layernorm.weight", {hidden_size});
        if (m.is_full_attention(i))
            l.gqa = load_qwen_gqa(w, sharding, p + "self_attn.");
        else
            l.gdn = load_gdn(w, sharding, p + "linear_attn.");
        std::tie(l.mlp_gate, l.mlp_up, l.mlp_down) = load_qwen_mlp(w, sharding, p);
    }
    memory->close_stream();
    dev.restore();
}

Decoder::Decoder(const std::filesystem::path& ckpt, int dev) : Decoder(ckpt, dev, false) {
}
Decoder::Decoder(const std::filesystem::path& ckpt, int dev, bool mtp)
    : Decoder(ckpt, dev, mtp, 1) {
}

static bool try_enable_peer_p2p(int device, int peer_device) {
    int can_peer = 0;
    if (cudaDeviceCanAccessPeer(&can_peer, device, peer_device) != cudaSuccess || can_peer == 0)
        return false;
    const auto p2p = cudaDeviceEnablePeerAccess(peer_device, 0);
    if (p2p == cudaSuccess || p2p == cudaErrorPeerAccessAlreadyEnabled) {
        if (p2p == cudaErrorPeerAccessAlreadyEnabled)
            (void)cudaGetLastError();
        return true;
    }
    (void)cudaGetLastError();
    return false;
}

Decoder::Decoder(const std::filesystem::path& ckpt, int dev, bool mtp, int tp_size,
                 DecoderMemoryOptions mem)
    : gpu_runtime_(mem.gpu_runtime) {
    if (tp_size != 1 && tp_size != 2)
        throw std::invalid_argument("Tensor parallel size must be 1 or 2");
    const auto devs = ((mem.gpu_runtime.api != nullptr) || tp_size == 2)
                          ? TensorParallel::place(mem.gpu_runtime, dev, tp_size)
                          : std::array{dev, -1};
    static std::mutex startup_mutex;
    const std::scoped_lock lock(startup_mutex);
    const auto root_arena = DeviceArena::start(mem.gpu_runtime, dev, mem.gpu_memory_utilization);
    std::shared_ptr<DeviceArena> peer_arena;
    if (tp_size == 2) {
        tp_ = std::make_unique<TpRuntime>();
        tp_->device = devs[0];
        tp_->peer_device = devs[1];
        peer_arena =
            DeviceArena::start(mem.gpu_runtime, tp_->peer_device, mem.gpu_memory_utilization);
        const std::size_t limits[]{
            root_arena->startup_remaining_bytes(),
            peer_arena->startup_remaining_bytes(),
        };
        tp_->group = TensorParallel::create(mem.gpu_runtime, devs.data(), tp_size, limits,
                                            throw_parallel_cuda_error);
        root_arena->enable_peer_access(tp_->peer_device);
        peer_arena->enable_peer_access(dev);
    } else if (mem.gpu_runtime.api != nullptr) {
        auto g = TensorParallel::create(mem.gpu_runtime, devs.data(), 1, nullptr,
                                        throw_parallel_cuda_error);
        single_rank_group_ = {g.release(), [](TensorParallel* v) { delete v; }};
    }
    model_ = std::make_unique<Model>(ckpt, dev, WeightSharding{0, tp_size});
    if (tp_) {
        load_peer_and_staging(*tp_, ckpt);
        model_->tp = tp_.get();
        tp_->peer->tp = tp_.get();
    }
    if (mtp) {
        model_->mtp_weights =
            std::make_shared<MtpDraftWeights>(ckpt, dev, model_->memory, model_->embedding,
                                              model_->lm_head, WeightSharding{0, tp_size});
        model_->tc_vocab = model_->mtp_weights->shared_vocab;
        if (tp_) {
            auto& peer = *tp_->peer;
            peer.mtp_weights =
                std::make_shared<MtpDraftWeights>(ckpt, peer.device, peer.memory, peer.embedding,
                                                  peer.lm_head, WeightSharding{1, tp_size});
            const DeviceScope root(dev);
            check(cudaEventCreateWithFlags(&tp_->draft_input_ready, cudaEventDisableTiming),
                  "Create MTP input handoff event");
            const DeviceScope peer_scope(peer.device);
            check(cudaEventCreateWithFlags(&tp_->peer_head_ready, cudaEventDisableTiming),
                  "Create peer head completion event");
            tp_->peer_logits_p2p = try_enable_peer_p2p(peer.device, dev);
        }
    }
    commit_arena(*root_arena);
    if (peer_arena) {
        commit_arena(*peer_arena);
        fill_rank_info(tp_info_.ranks[0], 0, *model_);
        fill_rank_info(tp_info_.ranks[1], 1, *tp_->peer);
        tp_info_.world_size = tp_size;
    }
}

Decoder::~Decoder() = default;
Decoder::TpRuntime::TpRuntime() = default;

void Decoder::quiesce() const {
    const std::array devs{model_->device, tp_ ? tp_->peer_device : -1};
    const std::span ranks(devs.data(), tp_ ? 2U : 1U);
    if (tp_)
        tp_->group->quiesce();
    if (single_rank_group_)
        single_rank_group_->quiesce();
    for (const int dev : ranks)
        quiesce_cuda_device(gpu_runtime_, dev);
    if (tp_)
        close_tp_gpu(*tp_, true);
    reclaim_deferred_after_quiesce(ranks);
}

Decoder::TpRuntime::~TpRuntime() {
    try {
        close_tp_gpu(*this, false);
    } catch (const std::exception& err) {
        static_cast<void>(std::fputs(
            (std::string("Tensor-parallel teardown: ") + err.what() + "\n").c_str(), stderr));
    }
    group.reset();
}

const decoder::TpRuntimeInfo* Decoder::tensor_parallel_info() const {
    return tp_info_.world_size > 1 ? &tp_info_ : nullptr;
}

decoder::TpArCounters Decoder::tp_ar_counters() const {
    TpArCounters c;
    if (tp_ && tp_->group)
        tp_->group->snapshot_transport(c);
    return c;
}
}
