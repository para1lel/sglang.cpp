#include "sglang/decoder_verify.h"

#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_mtp.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/runtime/execution/tp_verify_graph.h"
#include "sglang/text/bf16_head_projection.h"
#include "sglang/text/gdn_local.h"
#include "sglang/text/gqa_verify_batch.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <new>
#include <span>
#include <utility>

namespace sglang::decoder {
namespace {

void free_pinned(void* results) {
    if (const auto status = cudaFreeHost(results); status != cudaSuccess)
        std::cerr << "sglang decoder: Free verifier pinned storage: " << cudaGetErrorString(status)
                  << '\n';
}

bool enqueue_proposal_wave(std::span<MtpRound> rounds, int wave, const ConstraintWorkspace& scratch,
                           cudaStream_t stream) {
    std::array<MtpDraftInput, decoder_batch_max_mtp_lanes> rows;
    std::array<MtpRound*, decoder_batch_max_mtp_lanes> batched{};
    int size = 0;
    bool submitted = false;
    for (auto& round : rounds) {
        if (wave >= round.proposal_limit)
            continue;
        const auto input =
            round.draft_input(round.position - 1 + wave, round.tokens[wave], round.draft_hidden);
        if (round.constraint != nullptr) {
            round.draft_hidden = round.draft->enqueue(
                input.position, input.token, input.hidden, true, stream, &scratch,
                &round.constraint->candidates(wave), input.mrope, input.rotary_position);
            submitted = true;
        } else {
            rows[size] = input;
            batched[size++] = &round;
        }
    }
    MtpDraftRequest::enqueue_wave(rows.data(), size, true, stream);
    for (int i = 0; i < size; ++i)
        batched[i]->draft_hidden = rows[i].hidden;
    return submitted || size != 0;
}

void finish_draft_wave(std::span<MtpRound> rounds, int wave, cudaStream_t stream, const char* label,
                       const MtpDraftInput* active = nullptr) {
    synchronize_cuda(stream, label);
    bool retried = false;
    for (std::size_t i = 0; i < rounds.size(); ++i) {
        const bool on =
            active != nullptr ? active[i].request != nullptr : wave < rounds[i].proposal_limit;
        if (!on)
            continue;
        if (active != nullptr)
            rounds[i].draft_hidden = active[i].hidden;
        retried |= rounds[i].draft->retry_invalid_int8(stream);
    }
    if (retried)
        synchronize_cuda(stream, "Complete BF16 MTP draft score retries");
    for (std::size_t i = 0; i < rounds.size(); ++i) {
        const bool on =
            active != nullptr ? active[i].request != nullptr : wave < rounds[i].proposal_limit;
        if (!on)
            continue;
        auto& r = rounds[i];
        if (const int tok = r.draft->read_token(); tok == -1) {
            r.proposal_limit = wave;
        } else {
            r.tokens[++r.drafted] = tok;
            if (r.constraint != nullptr && !r.constraint->advance(tok))
                r.proposal_limit = wave + 1;
        }
    }
}
}

bool TargetVerification::can_begin(int position, int count, cudaStream_t stream) const {
    return stream == stream_ && pending_rows_ == 0 && position == valid_prefix_ &&
           eager_workspace_.has_value() && count >= 1 &&
           count <= static_cast<int>(eager_workspace_->work.size()) &&
           count <= capacity_ - position &&
           count <= (request_.get().pages.page_count * mxfp8_page_size) - position;
}

template <>
VerificationGraphBinding* Allocations::allocate<VerificationGraphBinding>(std::size_t count) {
    return static_cast<VerificationGraphBinding*>(
        allocate_elements(count, sizeof(VerificationGraphBinding)));
}

VerificationGraphScratch::VerificationGraphScratch(int device)
    : memory(device), device_binding(memory.allocate<VerificationGraphBinding>(1)) {
    void* pinned = nullptr;
    check(cudaMallocHost(&pinned, sizeof(VerificationGraphBinding)),
          "Allocate verifier graph bindings");
    host_binding = std::shared_ptr<VerificationGraphBinding>(
        ::new (pinned) VerificationGraphBinding(), free_pinned);
}

MtpConstraintRound::MtpConstraintRound(Request& request, const TokenConstraint& constraint,
                                       int rows)
    : constraint_(&constraint),
      stride_(constraint.uses_wide_mask() ? constraint_mask_words * sizeof(std::uint32_t)
                                          : constraint_max_candidates * sizeof(int)) {
    auto& owner = request.memory.transfers().mtp_constraint_inputs;
    if (owner || rows < 1 || rows > target_verify_max_rows)
        throw std::invalid_argument("Invalid MTP constraint storage");
    void* pinned = nullptr;
    check(cudaMallocHost(&pinned, stride_ * rows), "Allocate MTP constraint inputs");
    owner = std::shared_ptr<void>(pinned, free_pinned);
    staging_ = static_cast<std::byte*>(pinned);
}

void MtpConstraintRound::begin(const ConstraintCursor& committed, int remaining) {
    cursor_.reset_to(committed);
    remaining_ = remaining;
    prepare(0);
}

bool MtpConstraintRound::advance(int token) {
    if (cursor_.commit(token, *constraint_, remaining_ - prepared_rows_))
        return false;
    prepare(prepared_rows_);
    return true;
}

void MtpConstraintRound::prepare(int row) {
    cursor_.candidates(*constraint_, remaining_ - row);
    prepared_rows_ = row + 1;
    auto* dst = staging_ + (row * stride_);
    const auto& ids = cursor_.ids();
    const auto& mask = cursor_.mask();
    rows_[row] = {static_cast<int>(ids.size()), nullptr, nullptr};
    if (mask.empty()) {
        std::memcpy(dst, ids.data(), ids.size() * sizeof(int));
        rows_[row].ids = reinterpret_cast<const int*>(dst);
    } else {
        std::memcpy(dst, mask.data(), mask.size() * sizeof(std::uint32_t));
        rows_[row].mask = reinterpret_cast<const std::uint32_t*>(dst);
    }
}

int MtpRound::rows() const {
    return constraint != nullptr ? constraint->rows() : std::min(drafted + 1, remaining);
}

int MtpRound::rotary_delta() const {
    if (media == nullptr)
        return 0;
    const auto& prompt = media->input->prompt;
    return prompt.next_position - static_cast<int>(prompt.positions.size());
}

MtpDraftInput MtpRound::draft_input(int row_position, int token, const Bf16* hidden) const {
    MtpDraftInput input{draft, row_position, token, hidden};
    if (media != nullptr) {
        const int prompt_rows = static_cast<int>(media->input->prompt.positions.size());
        if (row_position < prompt_rows)
            input.mrope = media->positions + row_position;
        else
            input.rotary_position = row_position + rotary_delta();
    }
    return input;
}

bool MtpRound::propose_all(MtpRound* rounds, int count, const ConstraintWorkspace& scratch,
                           cudaStream_t stream, const Cancel& cancel) {
    std::array<MtpDraftInput, decoder_batch_max_mtp_lanes> unscored;
    int unscored_count = 0;
    int longest = 0;
    for (int i = 0; i < count; ++i) {
        auto& r = rounds[i];
        r.draft_hidden = r.request->work.normalized;
        longest = std::max(longest, r.proposal_limit);
        if (r.proposal_limit == 0)
            unscored[unscored_count++] =
                r.draft_input(r.position - 1, r.tokens.front(), r.draft_hidden);
    }
    MtpDraftRequest::enqueue_wave(unscored.data(), unscored_count, false, stream);
    const std::span packet(rounds, static_cast<std::size_t>(count));
    for (int wave = 0; wave < longest; ++wave) {
        if (cancel && cancel())
            return false;
        if (!enqueue_proposal_wave(packet, wave, scratch, stream))
            break;
        finish_draft_wave(packet, wave, stream, "Complete MTP draft wave");
    }
    return !cancel || !cancel();
}

bool MtpRound::propose_packets(MtpRound* rounds, int count, const ConstraintWorkspace& scratch,
                               cudaStream_t stream, const Cancel& cancel) {
    constexpr int pkt = decoder_batch_max_mtp_lanes;
    for (int first = 0; first < count; first += pkt) {
        if (!propose_all(rounds + first, std::min(count - first, pkt), scratch, stream, cancel))
            return false;
    }
    return true;
}

void MtpRound::propose_depth(MtpRound* rounds, int count, const DraftDepthScratch& scratch,
                             cudaStream_t stream) {
    std::array<MtpDraftInput, decoder_batch_max_lanes> inputs;
    for (int i = 0; i < count; ++i)
        rounds[i].draft_hidden = rounds[i].request->work.normalized;
    const std::span span(rounds, static_cast<std::size_t>(count));
    for (int depth = 0; depth < decoder_batch_max_mtp_steps; ++depth) {
        int active = 0;
        for (int i = 0; i < count; ++i) {
            inputs[i].request = nullptr;
            if (depth < rounds[i].proposal_limit) {
                inputs[i] = rounds[i].draft_input(rounds[i].position - 1 + depth,
                                                  rounds[i].tokens[depth], rounds[i].draft_hidden);
                ++active;
            }
        }
        if (active == 0)
            break;
        MtpDraftRequest::enqueue_depth(inputs.data(), count, scratch, stream);
        finish_draft_wave(span, depth, stream, "Complete depth-major MTP draft wave",
                          inputs.data());
    }
}

bool MtpRound::masks_stops(int row) const {
    return minimum_options != nullptr && first_output + row < minimum_options->min_new_tokens;
}

int MtpRound::winner(int row) const {
    return target->winner(row, sampling != nullptr || masks_stops(row), constraint != nullptr);
}

int MtpRound::text_stop_after(const DecoderOptions& options,
                              const RequestProgress& progress) const {
    ConstraintCursor preview;
    preview.reset_to(progress.constraint);
    std::array<int, target_verify_max_rows> winners{};
    int count = 0;
    bool terminal = false;
    const int pending = rows();
    while (count < pending) {
        const int tok = winner(count);
        winners[count++] = tok;
        terminal =
            RequestProgress::finish_token(options, preview, tok, remaining - count).has_value();
        if (terminal || count > drafted || tok != tokens[count])
            break;
    }
    const int stop = options.text_stop(winners.data(), count, terminal);
    return stop >= 1 && stop <= count ? stop : 0;
}

bool MtpRound::commit(const Emit& emit, cudaStream_t stream, const Cancel& cancel,
                      MtpDraftInput* repair) {
    if (draft->valid_prefix() > position)
        draft->rewind(position);
    const int count = rows();
    bool continuing = true;
    for (int i = 0; i < count; ++i) {
        if (cancel && cancel()) {
            target->commit(consumed);
            return false;
        }
        const int tok = winner(i);
        const bool accepted = i < drafted && tok == tokens[i + 1];
        ++consumed;
        continuing = emit(tok, nullptr, accepted, i);
        if (!accepted || !continuing)
            break;
        const auto r = target->row(i);
        const auto in = draft_input(r.position, tok, r.work->normalized);
        if (repair == nullptr)
            draft->enqueue(in.position, in.token, in.hidden, false, stream, nullptr, nullptr,
                           in.mrope, in.rotary_position);
        else
            repair[i] = in;
    }
    if (continuing) {
        copy_cuda_async(request->work.normalized, target->row(consumed - 1).work->normalized,
                        hidden_size * sizeof(Bf16), cudaMemcpyDeviceToDevice, stream,
                        "Carry committed MTP hidden row");
    }
    target->commit(consumed);
    return true;
}

TargetVerification::TargetVerification(Request& request, int capacity, int prefix, int rows,
                                       cudaStream_t stream,
                                       std::shared_ptr<TextLogitCandidate> winners,
                                       int generated_top_logprobs, bool rank_local_gdn)
    : request_(request), stream_(stream != nullptr ? stream : request.memory.stream()),
      capacity_(capacity), valid_prefix_(prefix), generated_top_logprobs_(generated_top_logprobs),
      rank_local_gdn_(rank_local_gdn) {
    auto& memory = request.memory;
    auto& host_owner = memory.transfers().verification_results;
    const int reserved = std::max(request.kv_limit, request.pages.page_count * mxfp8_page_size);
    if (stream_ == nullptr || (memory.stream() != nullptr && memory.stream() != stream_) ||
        memory.graph() != nullptr || host_owner || rows < 1 || rows > target_verify_max_rows ||
        prefix < 0 || prefix > capacity || capacity > reserved || generated_top_logprobs < -1 ||
        generated_top_logprobs > decoder_max_generated_top_logprobs) {
        throw std::invalid_argument("Invalid target verification storage");
    }
    eager_workspace_.emplace(memory, rows, rank_local_gdn_);
    const bool score = generated_top_logprobs >= 0;
    if (winners && !score) {
        host_winners_ = winners.get();
        host_owner = std::move(winners);
        return;
    }
    const auto winner_bytes = rows * sizeof(TextLogitCandidate);
    static_assert(sizeof(TextLogitCandidate) % alignof(GeneratedLogprobReadback) == 0);
    const auto score_bytes = score ? rows * sizeof(GeneratedLogprobReadback) : 0;
    void* host = nullptr;
    check(cudaMallocHost(&host, winner_bytes + score_bytes), "Allocate verifier results");
    host_owner = std::shared_ptr<void>(host, free_pinned);
    host_winners_ = static_cast<TextLogitCandidate*>(host);
    host_generated_logprobs_ = score ? reinterpret_cast<GeneratedLogprobReadback*>(
                                           static_cast<std::byte*>(host) + winner_bytes)
                                     : nullptr;
}

void TargetVerification::begin(int position, int count, cudaStream_t stream) {
    if (!can_begin(position, count, stream))
        throw std::invalid_argument("Invalid target verification interval");
    pending_rows_ = count;
    if (!eager_workspace_.has_value())
        throw std::logic_error("Missing verification workspace");
    active_workspace_ = &*eager_workspace_;
}

void TargetVerification::cancel_unlaunched() {
    pending_rows_ = 0;
    active_workspace_ = nullptr;
}

VerificationRow TargetVerification::row(int index) {
    return {&request_.get(), &workspace().work.at(index), valid_prefix_ + index, this, index == 0};
}

const Workspace* TargetVerification::checkpoint_row(int index) {
    if (!eager_workspace_.has_value())
        throw std::logic_error("Missing verification workspace");
    const auto& dst = eager_workspace_->work.at(index);
    if (active_workspace_ != nullptr && active_workspace_ != &*eager_workspace_) {
        const auto& src = active_workspace_->work[index];
        constexpr auto bytes = hidden_size * sizeof(Bf16);
        copy_cuda_async(dst.hidden, src.hidden, bytes, cudaMemcpyDeviceToDevice, stream_,
                        "Copy committed verification hidden row");
        copy_cuda_async(dst.residual, src.residual, bytes, cudaMemcpyDeviceToDevice, stream_,
                        "Copy committed verification residual row");
    }
    return &dst;
}

bool TargetVerification::graph_eligible(const VerificationSequence& seq, bool split) const {
    if (!eager_workspace_.has_value())
        return false;
    const int cap = request_.get().pages.page_count * mxfp8_page_size;
    const auto rot = static_cast<std::int64_t>(seq.position) + seq.rotary_delta;
    return rot >= 0 && rot + seq.count <= text_attention_max_tokens &&
           (split ||
            seq.position <= eager_workspace_->work.front().gqa_scores(cap).capacity - seq.count) &&
           std::all_of(seq.tokens, seq.tokens + seq.count,
                       [](int t) { return t >= 0 && t < vocab_size; });
}

void TargetVerification::use_graph_workspace(VerificationWorkspace& ws) {
    active_workspace_ = &ws;
}

gdn_replay_ssm::Lane TargetVerification::gdn_lane(int layer) {
    auto& s = workspace();
    const auto& w = s.work.front();
    return {
        request_.get().gdn_replay[layer], s.gdn, w.gdn_z, s.observable, w.attention, pending_rows_,
    };
}

std::shared_ptr<TextLogitCandidate> prepare_verification_winners(int slots) {
    check(cudaPeekAtLastError(), "Check CUDA status before allocating batch verifier results");
    void* pinned = nullptr;
    const auto bytes =
        static_cast<std::size_t>(slots) * target_verify_max_rows * sizeof(TextLogitCandidate);
    const auto status = cudaMallocHost(&pinned, bytes);
    if (status == cudaErrorMemoryAllocation) {
        if (const auto pending = cudaGetLastError(); pending != status)
            check(pending, "Check CUDA status before verifier fallback");
        return {};
    }
    check(status, "Allocate batch verifier results");
    return {static_cast<TextLogitCandidate*>(pinned), free_pinned};
}
}

namespace sglang {

using namespace decoder;

namespace {

void project_verification_bf16(Bf16Weight weight, const VerificationRow* rows, int count,
                               cudaStream_t stream) {
    std::array<TextBf16Projection, text_fp8_max_batch> proj{};
    const int groups = (count + text_fp8_max_batch - 1) / text_fp8_max_batch;
    for (int first = 0, g = 0; first < count; ++g) {
        const int sz = (count / groups) + static_cast<int>(g < count % groups);
        for (int i = 0; i < sz; ++i)
            proj[i] = {rows[first + i].work->normalized, rows[first + i].work->logits};
        check(text_bf16_gemm(weight.values, weight.rows, weight.columns, proj.data(), sz, stream),
              "Run batched BF16 projection");
        first += sz;
    }
}

static_assert(tc_vocab_short_rows == 2 * target_verify_max_rows);

bool samples_target_logits(const MtpRound& round) {
    return round.sampling != nullptr && round.constraint == nullptr;
}

bool needs_generated_logprobs(const VerificationRow& row) {
    return row.verification != nullptr && row.verification->needs_generated_logprobs();
}

void select_verification_winners(const VerificationRow* rows, int count, cudaStream_t stream,
                                 const MtpRound* rounds) {
    for (int i = 0; i < count; ++i) {
        const auto& row = rows[i];
        if (row.constrained)
            continue;
        if (rounds != nullptr) {
            const auto& r = rounds[row.binding_lane];
            if (samples_target_logits(r) && !r.masks_stops(row.position - r.position) &&
                !r.target->needs_generated_logprobs())
                continue;
        }
        const auto& w = *row.work;
        check(text_argmax(w.logits, vocab_size, w.argmax_scratch, w.argmax, stream),
              "Select target verification winner");
    }
}

bool score_wide_bf16_target_rows(const DecoderModel& model, const VerificationRow* rows, int count,
                                 cudaStream_t stream, bool packetized, const MtpRound* rounds) {
    static_assert(bf16_head_wide_rows * hidden_size <=
                  verification_packet_rows * (hidden_size + vocab_size));
    if (count < 2 || count > (packetized ? bf16_head_wide_rows : verification_packet_rows))
        return false;
    for (int first = 0; first < count;) {
        const int sz =
            packetized ? tp_verify_graph::packet_rows(&rows[first], count - first) : count;
        if (sz < 2 || rows[first].verification == nullptr ||
            rows[first].verification->bf16_head_staging() == nullptr)
            return false;
        first += sz;
    }
    std::array<Bf16HeadRow, bf16_head_wide_rows> proj{};
    for (int i = 0; i < count; ++i) {
        model.normalize_final(*rows[i].work, stream);
        proj[i] = {rows[i].work->normalized, rows[i].work->logits};
    }
    const auto st =
        project_bf16_head_wide(model.lm_head.values, model.lm_head.rows, model.lm_head.columns,
                               proj.data(), count, rows->verification->bf16_head_staging(), stream);
    if (!st)
        return false;
    check(*st, "Project target verification rows through the BF16 head");
    select_verification_winners(rows, count, stream, rounds);
    return true;
}

bool score_tc_verification_packet(const DecoderModel& model, const VerificationRow* rows, int size,
                                  const TcVocabScratch& vocab, cudaStream_t stream,
                                  bool short_rows) {
    std::array<VerificationRow, tc_vocab_rows> scored;
    const int n_scored = static_cast<int>(
        std::copy_if(rows, rows + size, scored.begin(), needs_generated_logprobs) - scored.begin());
    if (n_scored != 0 && (size != tc_vocab_rows || n_scored == size))
        return false;
    std::array<TcVocabRow, tc_vocab_rows> proj{};
    for (int i = 0; i < size; ++i)
        proj[i] = {rows[i].work->normalized, rows[i].work->argmax};
    const bool ok = short_rows ? try_tc_vocab_short(*model.tc_vocab, vocab, proj.data(), stream)
                               : try_tc_vocab(*model.tc_vocab, vocab, proj.data(), size, stream);
    if (ok && n_scored != 0)
        project_verification_bf16(model.lm_head, scored.data(), n_scored, stream);
    return ok;
}

bool project_bf16_verification_packet(Bf16Weight head, const VerificationRow* rows, int size,
                                      cudaStream_t stream) {
    if (size < 2 || size > verification_packet_rows || rows->verification == nullptr)
        return false;
    auto* stg = rows->verification->bf16_head_staging();
    auto* stg_logits = rows->verification->bf16_head_logits_staging();
    if (stg == nullptr || stg_logits == nullptr)
        return false;
    std::array<Bf16HeadRow, verification_packet_rows> proj{};
    for (int i = 0; i < size; ++i)
        proj[i] = {rows[i].work->normalized, rows[i].work->logits};
    const auto st = project_bf16_head(head.values, head.rows, head.columns, proj.data(), size, stg,
                                      stg_logits, stream);
    if (!st)
        return false;
    check(*st, "Project verification packet through the BF16 head");
    return true;
}

void score_verification_packet(const DecoderModel& model, const VerificationRow* rows, int size,
                               const TcVocabScratch* vocab, cudaStream_t stream, bool short_pkt,
                               const MtpRound* rounds) {
    for (int i = 0; i < size; ++i)
        model.normalize_final(*rows[i].work, stream);
    const bool short_rows = short_pkt && size == tc_vocab_short_rows;
    if (vocab != nullptr && (short_rows || size == tc_vocab_rows || size <= tc_vocab_narrow_rows) &&
        score_tc_verification_packet(model, rows, size, *vocab, stream, short_rows))
        return;
    if (!project_bf16_verification_packet(model.lm_head, rows, size, stream))
        project_verification_bf16(model.lm_head, rows, size, stream);
    select_verification_winners(rows, size, stream, rounds);
}

void read_round_results(const MtpRound* rounds, int count, void* sampling_scratch,
                        const ConstraintWorkspace& scratch, void* logprob_workspace,
                        TargetVerification* const* verifiers, cudaStream_t stream) {
    std::array<SamplingRow, max_wide_mtp_rows> sampling;
    int sampled = 0;
    for (int i = 0; i < count; ++i) {
        const auto& r = rounds[i];
        if (r.constraint != nullptr)
            r.target->constrain(*r.constraint, scratch, r.sampling, r.first_output,
                                sampling_scratch);
        for (int row = 0; row < r.target->pending_rows(); ++row) {
            auto& work = *r.target->row(row).work;
            const int pos = r.first_output + row;
            const float* adjusted = nullptr;
            if (r.masks_stops(row)) {
                r.adjustment->select(*r.request, work, *r.minimum_options, nullptr, r.sampling, pos,
                                     r.tokens[row], stream);
                adjusted = r.adjustment->logits;
            } else if (samples_target_logits(r)) {
                sampling[sampled++] = {work.logits, &work.argmax->token_id, *r.sampling, pos};
            }
            r.target->enqueue_generated_logprobs(row, logprob_workspace, adjusted);
        }
    }
    if (sampled != 0) {
        constexpr auto batch_bytes = static_cast<std::size_t>(verification_packet_rows) *
                                     (hidden_size + vocab_size) * sizeof(Bf16);
        check(sample_logits_rows(sampling.data(), sampled, vocab_size, sampling_scratch,
                                 batch_bytes, rounds[0].target->bf16_head_staging(), stream),
              "Sample target verification packet");
    }
    TargetVerification::read_all(verifiers, count, stream);
}

bool needs_exact_head(const MtpRound& r, int pkt_width, int rows) {
    return r.constraint != nullptr || r.sampling != nullptr || r.minimum_options != nullptr ||
           (pkt_width != 1 && rows != target_verify_max_rows);
}

VerificationSequence make_sequence(const MtpRound& r, int rows, bool exact_head = false) {
    return {
        r.target,         r.position, r.tokens.data(), rows, r.constraint != nullptr,
        r.rotary_delta(), exact_head,
    };
}

VerificationRow packet_row(const VerificationSequence& seq, TargetVerification& target, int depth) {
    auto r = target.row(depth);
    r.constrained = seq.constrained;
    r.rotary_position = r.position + seq.rotary_delta;
    return r;
}

struct PacketRowCoord {
    int lane;
    int depth;
    int index;
};

template <typename Gather>
int gather_packet_rows(std::span<const VerificationSequence> seqs, int max_depth,
                       const Gather& gather) {
    const int lanes = static_cast<int>(seqs.size());
    int next = 0;
    for (int first = 0; first < lanes; first += decoder_batch_max_mtp_lanes) {
        const int end = std::min(lanes, first + decoder_batch_max_mtp_lanes);
        for (int d = 0; d < max_depth; ++d) {
            for (int l = first; l < end; ++l) {
                if (d < seqs[l].count)
                    gather(seqs[l], PacketRowCoord{l, d, next++});
            }
        }
    }
    return next;
}

void gather_vocab_rows(const VerificationRow* in, TcVocabRow* out, TcVocabRmsRows& rms) {
    for (int i = 0; i < tc_vocab_wide_rows; ++i) {
        const auto& w = *in[i].work;
        out[i] = {w.normalized, w.argmax};
        rms.rows[i] = {w.hidden, w.residual, w.normalized};
    }
}

bool score_paired_target_rows(const DecoderModel& model, const VerificationRow* rows, int count,
                              const TcVocabScratch* vocab, cudaStream_t stream) {
    constexpr int paired = 2 * tc_vocab_wide_rows;
    if (vocab == nullptr || count != paired)
        return false;
    std::array<TcVocabRow, paired> proj{};
    TcVocabRmsRows rms[2];
    for (int h = 0; h < 2; ++h) {
        const auto off = static_cast<std::ptrdiff_t>(h) * tc_vocab_wide_rows;
        gather_vocab_rows(rows + off, proj.data() + off, rms[h]);
    }
    return try_tc_vocab_final_pair(*model.tc_vocab, *vocab, proj.data(), rms, model.final_norm,
                                   stream);
}

void score_target_rows(const DecoderModel& model, const VerificationRow* rows, int total,
                       const TcVocabScratch* vocab, cudaStream_t stream, bool packed,
                       const MtpRound* rounds) {
    if (vocab == nullptr && score_wide_bf16_target_rows(model, rows, total, stream, packed, rounds))
        return;
    if (!packed) {
        score_verification_packet(model, rows, total, vocab, stream, false, rounds);
        return;
    }
    static_assert(tc_vocab_wide_rows == 2 * verification_packet_rows);
    for (int first = 0; first < total;) {
        const auto* pkt = rows + first;
        if (vocab != nullptr && total - first >= tc_vocab_wide_rows &&
            std::none_of(pkt, pkt + tc_vocab_wide_rows, needs_generated_logprobs)) {
            std::array<TcVocabRow, tc_vocab_wide_rows> proj{};
            TcVocabRmsRows rms{};
            gather_vocab_rows(pkt, proj.data(), rms);
            if (try_tc_vocab_final(*model.tc_vocab, *vocab, proj.data(), rms, model.final_norm,
                                   stream)) {
                first += tc_vocab_wide_rows;
                continue;
            }
        }
        const int sz = tp_verify_graph::packet_rows(pkt, total - first);
        score_verification_packet(model, pkt, sz, vocab, stream, false, rounds);
        first += sz;
    }
}

void score_joined_target_rows(const DecoderModel& model, const VerificationRow* rows, int total,
                              const VerificationSequence* seqs, int count,
                              const TcVocabScratch* vocab, cudaStream_t stream,
                              const MtpRound* rounds) {
    const auto exact_fn = [](const auto& s) { return s.exact_head; };
    if ((vocab == nullptr || std::all_of(seqs, seqs + count, exact_fn)) &&
        score_wide_bf16_target_rows(model, rows, total, stream, true, rounds))
        return;
    for (int first = 0; first < total;) {
        const auto* pkt = &rows[first];
        const int sz = tp_verify_graph::packet_rows(pkt, total - first);
        bool exact = false;
        for (int i = 0; i < sz; ++i)
            exact |= seqs[pkt[i].binding_lane].exact_head;
        score_verification_packet(model, pkt, sz, exact ? nullptr : vocab, stream, false, rounds);
        first += sz;
    }
}
}

bool Decoder::Model::verify_mtp(MtpRound* rounds, int count, const ConstraintWorkspace& scratch,
                                void* sampling_scratch, cudaStream_t stream,
                                VerificationGraph* graph, const TcVocabScratch* vocabulary,
                                std::uint8_t* packed_activation, void* logprob_workspace) const {
    std::array<VerificationSequence, max_wide_mtp_lanes> seqs;
    std::array<TargetVerification*, max_wide_mtp_lanes> verifiers{};
    const bool joined = count > decoder_batch_max_mtp_lanes && packed_activation == nullptr;
    if (count < 1 || count > max_wide_mtp_lanes || (joined && graph == nullptr) ||
        (packed_activation != nullptr && (!wide_mtp_width(count) || vocabulary == nullptr)))
        throw std::invalid_argument("Invalid number of MTP rounds");
    for (int i = 0; i < count; ++i) {
        const int rows = rounds[i].rows();
        verifiers[i] = rounds[i].target;
        const int pkt_first = i - (i % decoder_batch_max_mtp_lanes);
        const int pkt_w = joined ? std::min(count - pkt_first, decoder_batch_max_mtp_lanes) : count;
        const bool exact = needs_exact_head(rounds[i], pkt_w, rows);
        seqs[i] = make_sequence(rounds[i], rows, exact);
        if (exact && !joined)
            vocabulary = nullptr;
    }
    if (packed_activation != nullptr && vocabulary == nullptr)
        throw std::invalid_argument("Wide MTP requires full greedy verification rows");
    const bool replayed = forward_verify_impl(seqs.data(), count, stream, graph, vocabulary,
                                              packed_activation, rounds);
    if (joined && !replayed)
        return false;
    read_round_results(rounds, count, sampling_scratch, scratch, logprob_workspace,
                       verifiers.data(), stream);
    return replayed;
}

bool Decoder::Model::verify_mtp_tp(
    const Model& peer, MtpRound* rounds, const MtpRound* peer_rounds, int count,
    const ConstraintWorkspace& scratch, void* sampling_scratch, cudaStream_t stream,
    cudaStream_t peer_stream, TensorParallel& group, const TpPartials& primary_partials,
    const TpPartials& peer_partials, const TcVocabScratch* vocabulary, std::uint8_t* primary_packed,
    std::uint8_t* peer_packed, void* logprob_workspace, bool capture) const {
    std::array<VerificationSequence, max_wide_mtp_lanes> seqs;
    std::array<TargetVerification*, max_wide_mtp_lanes> verifiers{};
    std::array<TargetVerification*, max_wide_mtp_lanes> peer_verifiers{};
    if (count < 1 || count > tp_verify_graph::max_lanes || rounds == nullptr ||
        peer_rounds == nullptr)
        throw std::invalid_argument("Invalid number of tensor-parallel MTP rounds");
    if (count > decoder_batch_max_mtp_lanes &&
        (primary_packed == nullptr || peer_packed == nullptr))
        throw std::invalid_argument("Wide tensor-parallel MTP requires packed activation staging");
    const bool sampled_wide = count > decoder_batch_max_mtp_lanes &&
                              std::all_of(rounds, rounds + count, samples_target_logits);
    int total = 0;
    int longest = 0;
    for (int i = 0; i < count; ++i) {
        const auto& r = rounds[i];
        const auto& pr = peer_rounds[i];
        const int rows = r.rows();
        if (r.target == nullptr || pr.target == nullptr || pr.constraint != nullptr ||
            pr.sampling != nullptr || pr.position != r.position ||
            !r.target->can_begin(r.position, rows, stream) ||
            !pr.target->can_begin(r.position, rows, peer_stream))
            throw std::invalid_argument("Invalid tensor-parallel MTP round");
        if (needs_exact_head(r, count, rows) || r.target->needs_generated_logprobs())
            vocabulary = nullptr;
        total += rows;
        longest = std::max(longest, rows);
    }
    if (count > decoder_batch_max_mtp_lanes && !sampled_wide &&
        (!wide_mtp_width(count) || vocabulary == nullptr))
        throw std::invalid_argument("Wide MTP requires full greedy verification rows");
    for (int i = 0; i < count; ++i) {
        seqs[i] = make_sequence(rounds[i], rounds[i].rows());
        verifiers[i] = rounds[i].target;
        peer_verifiers[i] = peer_rounds[i].target;
        rounds[i].target->begin(rounds[i].position, rounds[i].rows(), stream);
        peer_rounds[i].target->begin(rounds[i].position, rounds[i].rows(), peer_stream);
    }
    std::array<VerificationRow, max_wide_mtp_rows> rows;
    std::array<VerificationRow, max_wide_mtp_rows> peer_rows;
    static_assert(max_wide_mtp_rows <= VerificationCopyRows::capacity);
    VerificationEmbeddingTokens tokens{};
    VerificationCopyRows inputs{};
    VerificationCopyRows peer_inputs{};
    const int next =
        gather_packet_rows({seqs.data(), static_cast<std::size_t>(count)}, longest,
                           [&](const VerificationSequence& s, PacketRowCoord c) {
                               rows[c.index] = packet_row(s, *s.verification, c.depth);
                               peer_rows[c.index] = packet_row(s, *peer_verifiers[c.lane], c.depth);
                               rows[c.index].binding_lane = peer_rows[c.index].binding_lane =
                                   c.lane;
                               tokens.id[c.index] = s.tokens[c.depth];
                               inputs.destination[c.index] = rows[c.index].work->residual;
                               peer_inputs.destination[c.index] = peer_rows[c.index].work->residual;
                           });
    check(gather_verification_embeddings(embedding, vocab_size, tokens, inputs, next, stream),
          "Look up verification inputs");
    {
        DeviceScope peer_scope(peer.device);
        check(gather_verification_embeddings(peer.embedding, vocab_size, tokens, peer_inputs, next,
                                             peer_stream),
              "Look up peer verification inputs");
        peer_scope.restore();
    }
    bool eager_replicated = false;
    auto* const captured =
        forward_verification_tp(peer, rows.data(), peer_rows.data(), count, total, stream,
                                peer_stream, group, primary_partials, peer_partials, primary_packed,
                                peer_packed, vocabulary != nullptr, capture, eager_replicated);
    const tp_verify_graph::Submission submitted(group, captured);
    if (count <= decoder_batch_max_mtp_lanes) {
        if (vocabulary != nullptr ||
            !score_wide_bf16_target_rows(*this, rows.data(), total, stream, false, rounds))
            score_verification_packet(*this, rows.data(), total, vocabulary, stream, count == 2,
                                      rounds);
    } else if (!score_paired_target_rows(*this, rows.data(), total, vocabulary, stream)) {
        score_target_rows(*this, rows.data(), total, vocabulary, stream, true, rounds);
    }
    read_round_results(rounds, count, sampling_scratch, scratch, logprob_workspace,
                       verifiers.data(), stream);
    const DeviceScope peer_scope(peer.device);
    TargetVerification::read_all(peer_verifiers.data(), count, peer_stream);
    return captured != nullptr;
}

bool Decoder::Model::forward_verify_impl(const VerificationSequence* seqs, int count,
                                         cudaStream_t stream, VerificationGraph* graph,
                                         const TcVocabScratch* vocabulary,
                                         std::uint8_t* packed_activation,
                                         const MtpRound* rounds) const {
    const bool wide = packed_activation != nullptr;
    const bool joined = count > decoder_batch_max_mtp_lanes && !wide;
    if (seqs == nullptr || count < 1 || count > max_wide_mtp_lanes || (joined && graph == nullptr))
        throw std::invalid_argument("Invalid number of verification sequences");
    int total = 0;
    int longest = 0;
    for (int i = 0; i < count; ++i) {
        const auto& s = seqs[i];
        if (s.verification == nullptr || s.tokens == nullptr || s.count < 1 ||
            s.count > target_verify_max_rows)
            throw std::invalid_argument("Invalid number of verification rows");
        if (wide && (s.count != target_verify_max_rows || s.constrained))
            throw std::invalid_argument("Invalid wide verification packet");
        total += s.count;
        longest = std::max(longest, s.count);
        s.verification->begin(s.position, s.count, stream);
    }
    std::array<VerificationRow, max_wide_mtp_rows> rows;
    gather_packet_rows({seqs, static_cast<std::size_t>(count)}, longest,
                       [&](const VerificationSequence& s, PacketRowCoord c) {
                           auto r = packet_row(s, *s.verification, c.depth);
                           r.binding_lane = c.lane;
                           r.binding_row = c.depth;
                           r.binding_index = c.index;
                           rows[c.index] = r;
                       });
    if (graph != nullptr && graph->replay(*this, seqs, count, rows.data(), total, wide, stream)) {
        if (joined)
            score_joined_target_rows(*this, rows.data(), total, seqs, count, vocabulary, stream,
                                     rounds);
        else
            score_target_rows(*this, rows.data(), total, vocabulary, stream, wide, rounds);
        return true;
    }
    if (joined) {
        for (int i = 0; i < count; ++i)
            seqs[i].verification->cancel_unlaunched();
        return false;
    }
    for (int i = 0; i < total; ++i) {
        check(text_embedding(embedding, vocab_size, hidden_size,
                             seqs[rows[i].binding_lane].tokens[rows[i].binding_row],
                             rows[i].work->residual, stream),
              "Look up verification input");
    }
    forward_verification_layers(rows.data(), total, stream, packed_activation);
    score_target_rows(*this, rows.data(), total, vocabulary, stream, wide, rounds);
    return false;
}
}
