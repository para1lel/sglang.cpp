#include "sglang/decoder_mtp.h"
#include "sglang/text/bf16_head_projection.h"

#include <cassert>
#include <cstring>
#include <iostream>
#include <new>

namespace sglang::decoder {
void free_pinned_verifier(void* results) {
    if (const auto status = cudaFreeHost(results); status != cudaSuccess)
        std::cerr << "sglang decoder: Free verifier pinned storage: " << cudaGetErrorString(status)
                  << '\n';
}

namespace {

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
                &round.constraint->rows[wave], input.mrope, input.rotary_position);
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
bool can_begin_verify(const TargetVerification& v, int position, int count, cudaStream_t s) {
    return s == v.stream && v.pending_rows == 0 && position == v.valid_prefix &&
           v.eager_workspace.has_value() && count >= 1 &&
           count <= static_cast<int>(v.eager_workspace->work.size()) &&
           count <= v.capacity - position &&
           count <= (v.request.get().pages.page_count * mxfp8_page_size) - position;
}

int round_rotary_delta(const MtpRound& r) {
    if (r.media == nullptr)
        return 0;
    const auto& prompt = r.media->input->prompt;
    return prompt.next_position - static_cast<int>(prompt.positions.size());
}

bool round_masks_stops(const MtpRound& r, int row) {
    return r.minimum_options != nullptr && r.first_output + row < r.minimum_options->min_new_tokens;
}

bool propose_packet(MtpRound* rounds, int count, const ConstraintWorkspace& scratch,
                    cudaStream_t stream, const MtpRound::Cancel& cancel) {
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
}

MtpConstraintRound::MtpConstraintRound(Request& req, const TokenConstraint& c, int count)
    : constraint(&c), stride(c.uses_wide_mask() ? constraint_mask_words * sizeof(std::uint32_t)
                                                : constraint_max_candidates * sizeof(int)) {
    auto& owner = req.memory.transfers().mtp_constraint_inputs;
    if (owner || count < 1 || count > target_verify_max_rows)
        throw std::invalid_argument("Invalid MTP constraint storage");
    void* pinned = nullptr;
    check(cudaMallocHost(&pinned, stride * count), "Allocate MTP constraint inputs");
    owner = std::shared_ptr<void>(pinned, free_pinned_verifier);
    staging = static_cast<std::byte*>(pinned);
}

void MtpConstraintRound::begin(const ConstraintCursor& committed, int rem) {
    cursor.reset_to(committed);
    remaining = rem;
    prepare(0);
}

bool MtpConstraintRound::advance(int token) {
    if (cursor.commit(token, *constraint, remaining - prepared_rows))
        return false;
    prepare(prepared_rows);
    return true;
}

void MtpConstraintRound::prepare(int row) {
    cursor.candidates(*constraint, remaining - row);
    prepared_rows = row + 1;
    auto* dst = staging + (row * stride);
    const auto& ids = cursor.ids();
    const auto& mask = cursor.mask();
    rows[row] = {static_cast<int>(ids.size()), nullptr, nullptr};
    if (mask.empty()) {
        std::memcpy(dst, ids.data(), ids.size() * sizeof(int));
        rows[row].ids = reinterpret_cast<const int*>(dst);
    } else {
        std::memcpy(dst, mask.data(), mask.size() * sizeof(std::uint32_t));
        rows[row].mask = reinterpret_cast<const std::uint32_t*>(dst);
    }
}

int MtpRound::rows() const {
    return constraint != nullptr ? constraint->prepared_rows : std::min(drafted + 1, remaining);
}

MtpDraftInput MtpRound::draft_input(int row_position, int token, const Bf16* hidden) const {
    MtpDraftInput input{draft, row_position, token, hidden};
    if (media != nullptr) {
        const int prompt_rows = static_cast<int>(media->input->prompt.positions.size());
        if (row_position < prompt_rows)
            input.mrope = media->positions + row_position;
        else
            input.rotary_position = row_position + round_rotary_delta(*this);
    }
    return input;
}

bool MtpRound::propose_packets(MtpRound* rounds, int count, const ConstraintWorkspace& scratch,
                               cudaStream_t stream, const Cancel& cancel) {
    constexpr int pkt = decoder_batch_max_mtp_lanes;
    for (int first = 0; first < count; first += pkt) {
        if (!propose_packet(rounds + first, std::min(count - first, pkt), scratch, stream, cancel))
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

int MtpRound::winner(int row) const {
    return target->winner(row, sampling != nullptr || round_masks_stops(*this, row),
                          constraint != nullptr);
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
    if (draft->prefix > position)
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

TargetVerification::TargetVerification(Request& req, int cap, int prefix, int rows, cudaStream_t s,
                                       std::shared_ptr<TextLogitCandidate> winners,
                                       int gen_top_logprobs, bool rank_local)
    : request(req), stream(s != nullptr ? s : req.memory.stream()), capacity(cap),
      valid_prefix(prefix), generated_top_logprobs(gen_top_logprobs), rank_local_gdn(rank_local) {
    auto& memory = req.memory;
    auto& host_owner = memory.transfers().verification_results;
    const int reserved = std::max(req.kv_limit, req.pages.page_count * mxfp8_page_size);
    if (stream == nullptr || (memory.stream() != nullptr && memory.stream() != stream) ||
        memory.graph() != nullptr || host_owner || rows < 1 || rows > target_verify_max_rows ||
        prefix < 0 || prefix > cap || cap > reserved || gen_top_logprobs < -1 ||
        gen_top_logprobs > decoder_max_generated_top_logprobs) {
        throw std::invalid_argument("Invalid target verification storage");
    }
    eager_workspace.emplace(memory, rows, rank_local_gdn);
    const bool score = gen_top_logprobs >= 0;
    if (winners && !score) {
        host_winners = winners.get();
        host_owner = std::move(winners);
        return;
    }
    const auto winner_bytes = rows * sizeof(TextLogitCandidate);
    static_assert(sizeof(TextLogitCandidate) % alignof(GeneratedLogprobReadback) == 0);
    const auto score_bytes = score ? rows * sizeof(GeneratedLogprobReadback) : 0;
    void* host = nullptr;
    check(cudaMallocHost(&host, winner_bytes + score_bytes), "Allocate verifier results");
    host_owner = std::shared_ptr<void>(host, free_pinned_verifier);
    host_winners = static_cast<TextLogitCandidate*>(host);
    host_generated_logprobs = score ? reinterpret_cast<GeneratedLogprobReadback*>(
                                          static_cast<std::byte*>(host) + winner_bytes)
                                    : nullptr;
}

void TargetVerification::begin(int position, int count, cudaStream_t s) {
    if (!can_begin_verify(*this, position, count, s))
        throw std::invalid_argument("Invalid target verification interval");
    pending_rows = count;
    if (!eager_workspace.has_value())
        throw std::logic_error("Missing verification workspace");
    active_workspace = &*eager_workspace;
}

VerificationRow TargetVerification::row(int index) {
    return {
        &request.get(), &active_workspace->work.at(index), valid_prefix + index, this, index == 0,
    };
}

const Workspace* TargetVerification::checkpoint_row(int index) {
    if (!eager_workspace.has_value())
        throw std::logic_error("Missing verification workspace");
    const auto& dst = eager_workspace->work.at(index);
    if (active_workspace != nullptr && active_workspace != &*eager_workspace) {
        const auto& src = active_workspace->work[index];
        constexpr auto bytes = hidden_size * sizeof(Bf16);
        copy_cuda_async(dst.hidden, src.hidden, bytes, cudaMemcpyDeviceToDevice, stream,
                        "Copy committed verification hidden row");
        copy_cuda_async(dst.residual, src.residual, bytes, cudaMemcpyDeviceToDevice, stream,
                        "Copy committed verification residual row");
    }
    return &dst;
}

bool TargetVerification::graph_eligible(const VerificationSequence& seq, bool split) const {
    if (!eager_workspace.has_value())
        return false;
    const int cap = request.get().pages.page_count * mxfp8_page_size;
    const auto rot = static_cast<std::int64_t>(seq.position) + seq.rotary_delta;
    return rot >= 0 && rot + seq.count <= text_attention_max_tokens &&
           (split ||
            seq.position <= eager_workspace->work.front().gqa_scores(cap).capacity - seq.count) &&
           std::all_of(seq.tokens, seq.tokens + seq.count,
                       [](int t) { return t >= 0 && t < vocab_size; });
}

gdn_replay_ssm::Lane TargetVerification::gdn_lane(int layer) {
    auto& s = *active_workspace;
    const auto& w = s.work.front();
    return {
        request.get().gdn_replay[layer], s.gdn, w.gdn_z, s.observable, w.attention, pending_rows,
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
    return {static_cast<TextLogitCandidate*>(pinned), free_pinned_verifier};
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
    return row.verification != nullptr && row.verification->host_generated_logprobs != nullptr;
}

Bf16* head_staging(const TargetVerification* v) {
    return v != nullptr && v->active_workspace != nullptr ? v->active_workspace->bf16_head_packed
                                                          : nullptr;
}

void select_verification_winners(const VerificationRow* rows, int count, cudaStream_t stream,
                                 const MtpRound* rounds) {
    for (int i = 0; i < count; ++i) {
        const auto& row = rows[i];
        if (row.constrained)
            continue;
        if (rounds != nullptr) {
            const auto& r = rounds[row.binding_lane];
            if (samples_target_logits(r) && !round_masks_stops(r, row.position - r.position) &&
                r.target->host_generated_logprobs == nullptr)
                continue;
        }
        const auto& w = *row.work;
        check(text_argmax(w.logits, vocab_size, w.argmax_scratch, w.argmax, stream),
              "Select target verification winner");
    }
}

void normalize_final_batch(const DecoderModel& model, const VerificationRow* rows, int count,
                           Bf16* packed, cudaStream_t stream) {
    if (count == 1) {
        model.normalize_final(*rows[0].work, stream);
        if (packed != nullptr)
            copy_cuda_async(packed, rows[0].work->normalized, hidden_size * sizeof(Bf16),
                            cudaMemcpyDeviceToDevice, stream, "Pack single final norm row");
        return;
    }
    std::array<TextFinalRmsRow, max_wide_mtp_rows> rms{};
    for (int i = 0; i < count; ++i) {
        const auto& w = *rows[i].work;
        rms[i] = {w.hidden, w.residual, w.normalized};
    }
    check(text_final_rms_batch(rms.data(), count, model.final_norm, packed, stream),
          "Normalize target verification batch");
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
        if (sz < 2 || head_staging(rows[first].verification) == nullptr)
            return false;
        first += sz;
    }
    auto* staging = head_staging(rows->verification);
    normalize_final_batch(model, rows, count, staging, stream);
    std::array<Bf16HeadRow, bf16_head_wide_rows> proj{};
    for (int i = 0; i < count; ++i)
        proj[i] = {staging + (static_cast<std::ptrdiff_t>(i) * hidden_size), rows[i].work->logits};
    const auto st =
        project_bf16_head_wide(model.lm_head.values, model.lm_head.rows, model.lm_head.columns,
                               proj.data(), count, staging, stream);
    if (!st)
        return false;
    check(*st, "Project target verification rows through the BF16 head");
    select_verification_winners(rows, count, stream, rounds);
    return true;
}

bool score_wide_bf16_target_rows_tp(const DecoderModel& model, const DecoderModel& peer,
                                    const VerificationRow* rows, const VerificationRow* peer_rows,
                                    int count, cudaStream_t stream, cudaStream_t peer_stream,
                                    const MtpRound* rounds, Bf16* peer_staging) {
    if (model.tp == nullptr || !model.tp->peer_logits_p2p || model.tp->peer_head_ready == nullptr ||
        !peer.mtp_weights || count < 2 || count > bf16_head_wide_rows)
        return false;
    const int vbegin = peer.mtp_weights->vocab_begin;
    const int peer_vrows = peer.mtp_weights->lm_head.rows;
    if (vbegin <= 0 || peer_vrows <= 0 || vbegin + peer_vrows != model.lm_head.rows ||
        vbegin % 128 != 0 || peer_vrows % 128 != 0)
        return false;
    auto* staging0 = head_staging(rows->verification);
    auto* staging1 = head_staging(peer_rows->verification);
    if (staging1 == nullptr)
        staging1 = peer_staging;
    if (staging0 == nullptr || staging1 == nullptr)
        return false;
    normalize_final_batch(model, rows, count, staging0, stream);
    {
        const DeviceScope scope(peer.device);
        normalize_final_batch(peer, peer_rows, count, staging1, peer_stream);
    }
    std::array<Bf16HeadRow, bf16_head_wide_rows> proj0{};
    std::array<Bf16HeadRow, bf16_head_wide_rows> proj1{};
    for (int i = 0; i < count; ++i) {
        const auto off = static_cast<std::ptrdiff_t>(i) * hidden_size;
        proj0[i] = {staging0 + off, rows[i].work->logits};
        proj1[i] = {staging1 + off, rows[i].work->logits + vbegin};
    }
    const auto st0 = project_bf16_head_wide(model.lm_head.values, vbegin, model.lm_head.columns,
                                            proj0.data(), count, staging0, stream);
    if (!st0)
        return false;
    check(*st0, "Project primary TP verification rows through sharded BF16 head");
    {
        const DeviceScope scope(peer.device);
        const auto st1 = project_bf16_head_wide(peer.mtp_weights->lm_head.values, peer_vrows,
                                                peer.mtp_weights->lm_head.columns, proj1.data(),
                                                count, staging1, peer_stream);
        if (st1) {
            check(*st1, "Project peer TP verification rows through sharded BF16 head");
        } else {
            std::array<TextBf16Projection, bf16_head_wide_rows> fb{};
            for (int i = 0; i < count; ++i)
                fb[i] = {proj1[i].input, proj1[i].output};
            for (int f = 0; f < count; f += text_fp8_max_batch)
                check(text_bf16_gemm(peer.mtp_weights->lm_head.values, peer_vrows,
                                     peer.mtp_weights->lm_head.columns, fb.data() + f,
                                     std::min(count - f, text_fp8_max_batch), peer_stream),
                      "Fallback peer TP BF16 head projection");
        }
        check(cudaEventRecord(model.tp->peer_head_ready, peer_stream),
              "Record peer sharded BF16 head completion");
    }
    check(cudaStreamWaitEvent(stream, model.tp->peer_head_ready, 0),
          "Wait for peer sharded BF16 head");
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
    if (size < 2 || size > verification_packet_rows || rows->verification == nullptr ||
        rows->verification->active_workspace == nullptr)
        return false;
    const auto* ws = rows->verification->active_workspace;
    if (ws->bf16_head_packed == nullptr || ws->bf16_head_packed_logits == nullptr)
        return false;
    std::array<Bf16HeadRow, verification_packet_rows> proj{};
    for (int i = 0; i < size; ++i)
        proj[i] = {rows[i].work->normalized, rows[i].work->logits};
    const auto st = project_bf16_head(head.values, head.rows, head.columns, proj.data(), size,
                                      ws->bf16_head_packed, ws->bf16_head_packed_logits, stream);
    if (!st)
        return false;
    check(*st, "Project verification packet through the BF16 head");
    return true;
}

void score_verification_packet(const DecoderModel& model, const VerificationRow* rows, int size,
                               const TcVocabScratch* vocab, cudaStream_t stream, bool short_pkt,
                               const MtpRound* rounds) {
    normalize_final_batch(model, rows, size, nullptr, stream);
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
        for (int row = 0; row < r.target->pending_rows; ++row) {
            auto& work = *r.target->row(row).work;
            const int pos = r.first_output + row;
            const float* adjusted = nullptr;
            if (round_masks_stops(r, row)) {
                r.adjustment->select(*r.request, work, *r.minimum_options, nullptr, pos, r.sampling,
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
                                 batch_bytes, head_staging(rounds[0].target), stream),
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
        r.target,
        r.position,
        r.tokens.data(),
        rows,
        r.constraint != nullptr,
        round_rotary_delta(r),
        exact_head,
    };
}

VerificationRow packet_row(const VerificationSequence& seq, TargetVerification& target, int depth) {
    auto r = target.row(depth);
    r.constrained = seq.constrained;
    r.rotary_position = r.position + seq.rotary_delta;
    return r;
}

struct PacketSlot {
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
                    gather(seqs[l], PacketSlot{l, d, next++});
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
bool forward_verify_impl(const DecoderModel& model, const VerificationSequence* seqs, int count,
                         cudaStream_t stream, const VerificationGraph* graph,
                         const TcVocabScratch* vocabulary, std::uint8_t* packed_activation,
                         const MtpRound* rounds) {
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
                       [&](const VerificationSequence& s, PacketSlot slot) {
                           auto r = packet_row(s, *s.verification, slot.depth);
                           r.binding_lane = slot.lane;
                           r.binding_row = slot.depth;
                           r.binding_index = slot.index;
                           rows[slot.index] = r;
                       });
    if (graph != nullptr && graph->replay(model, seqs, count, rows.data(), total, wide, stream)) {
        if (joined)
            score_joined_target_rows(model, rows.data(), total, seqs, count, vocabulary, stream,
                                     rounds);
        else
            score_target_rows(model, rows.data(), total, vocabulary, stream, wide, rounds);
        return true;
    }
    if (joined) {
        for (int i = 0; i < count; ++i) {
            seqs[i].verification->pending_rows = 0;
            seqs[i].verification->active_workspace = nullptr;
        }
        return false;
    }
    for (int i = 0; i < total; ++i) {
        check(text_embedding(model.embedding, vocab_size, hidden_size,
                             seqs[rows[i].binding_lane].tokens[rows[i].binding_row],
                             rows[i].work->residual, stream),
              "Look up verification input");
    }
    model.forward_verification_layers(rows.data(), total, stream, packed_activation);
    score_target_rows(model, rows.data(), total, vocabulary, stream, wide, rounds);
    return false;
}
}
bool Decoder::Model::verify_mtp(MtpRound* rounds, int count, const ConstraintWorkspace& scratch,
                                void* sampling_scratch, cudaStream_t stream,
                                const VerificationGraph* graph, const TcVocabScratch* vocabulary,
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
    const bool replayed = forward_verify_impl(*this, seqs.data(), count, stream, graph, vocabulary,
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
            !can_begin_verify(*r.target, r.position, rows, stream) ||
            !can_begin_verify(*pr.target, r.position, rows, peer_stream))
            throw std::invalid_argument("Invalid tensor-parallel MTP round");
        if (needs_exact_head(r, count, rows) || r.target->host_generated_logprobs != nullptr)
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
    const int next = gather_packet_rows(
        {seqs.data(), static_cast<std::size_t>(count)}, longest,
        [&](const VerificationSequence& s, PacketSlot slot) {
            rows[slot.index] = packet_row(s, *s.verification, slot.depth);
            peer_rows[slot.index] = packet_row(s, *peer_verifiers[slot.lane], slot.depth);
            rows[slot.index].binding_lane = peer_rows[slot.index].binding_lane = slot.lane;
            tokens.id[slot.index] = s.tokens[slot.depth];
            inputs.destination[slot.index] = rows[slot.index].work->residual;
            peer_inputs.destination[slot.index] = peer_rows[slot.index].work->residual;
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
    bool peer_normed = false;
    if (vocabulary == nullptr &&
        score_wide_bf16_target_rows_tp(*this, peer, rows.data(), peer_rows.data(), total, stream,
                                       peer_stream, rounds, reinterpret_cast<Bf16*>(peer_packed))) {
        peer_normed = true;
    } else if (count <= decoder_batch_max_mtp_lanes) {
        if (vocabulary != nullptr ||
            !score_wide_bf16_target_rows(*this, rows.data(), total, stream, false, rounds))
            score_verification_packet(*this, rows.data(), total, vocabulary, stream, count == 2,
                                      rounds);
    } else if (!score_paired_target_rows(*this, rows.data(), total, vocabulary, stream)) {
        score_target_rows(*this, rows.data(), total, vocabulary, stream, true, rounds);
    }
    if (!peer_normed) {
        const DeviceScope peer_scope(peer.device);
        normalize_final_batch(peer, peer_rows.data(), total, nullptr, peer_stream);
    }
    read_round_results(rounds, count, sampling_scratch, scratch, logprob_workspace,
                       verifiers.data(), stream);
    const DeviceScope peer_scope(peer.device);
    TargetVerification::read_all(peer_verifiers.data(), count, peer_stream);
    return captured != nullptr;
}
}
