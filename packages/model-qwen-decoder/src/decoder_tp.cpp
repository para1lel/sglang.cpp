#include "sglang/decoder_internal.h"
#include "sglang/decoder_mtp.h"
#include "sglang/mxfp8_gqa.h"
#include "sglang/parallel/client.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/execution/decoder_batch_state.h"

#include <algorithm>
#include <iostream>
#include <utility>

namespace sglang {

using namespace decoder;

DecoderBatch::TpDriver::TpDriver(const Decoder::Model& owner, Decoder::TpRuntime& runtime)
    : model(&owner), tp(&runtime) {
}

void DecoderBatch::TpDriver::create_peer_request(Lane& lane, RequestBlockCache* retired) const {
    const DeviceScope peer(tp->peer_device);
    lane.peer_request = std::make_unique<Request>(tp->peer_device, retired);
}

void DecoderBatch::TpDriver::initialize_peer(Lane& lane, int cap, int res_lim,
                                             const PrefixSlab* slab,
                                             const ResidentPrefixRead& reuse,
                                             const PrefixSlab* dslab,
                                             RequestBlockCache* dcache) const {
    const DeviceScope peer(tp->peer_device);
    lane.peer_request->initialize(cap, tp->peer_stream,
                                  RequestKvStorage{
                                      res_lim,
                                      gqa_rank_geometry.kv_heads,
                                      slab,
                                      1,
                                      lane.request->shared_prefix_pages,
                                      &reuse,
                                  });
    lane.peer_request->prefix_checkpoint_outputs = lane.resident_prefix;
    lane.peer_request->reset(tp->peer_stream);
    if (lane.draft)
        lane.peer_draft = std::make_unique<MtpDraftRequest>(
            tp->peer->mtp_weights, lane.capacity(), dcache,
            MtpDraftRequest::PrefixStorage{dslab, lane.draft->resident_prefix_pages(), &reuse, 1});
    check(cudaStreamSynchronize(tp->peer_stream), "Initialize peer decoder batch slot");
}

void DecoderBatch::TpDriver::grow_peer_kv(Lane& lane, int positions, int written) const {
    const DeviceScope peer(tp->peer_device);
    lane.peer_request->grow_kv(positions, written, tp->peer_stream);
}

bool DecoderBatch::TpDriver::sync_peer_stream() const noexcept {
    try {
        const DeviceScope peer(tp->peer_device);
        synchronize_cuda(tp->peer_stream, "Drain peer decoder stream");
        return true;
    } catch (const CudaError& err) {
        std::cerr << "sglang decoder: drain peer stream: " << err.what() << '\n';
    }
    return false;
}

void DecoderBatch::TpDriver::drain_peer(const Lane& lane) const {
    if (!lane.peer_request)
        return;
    const DeviceScope peer(tp->peer_device);
    check(cudaStreamSynchronize(tp->peer_stream), "Drain peer decoder lane");
    lane.peer_request->memory.recycle_after_completion();
    if (lane.peer_draft && (lane.resident_bytes[1] != 0 || lane.resident_prefix))
        lane.peer_draft->recycle_after_completion();
}

ForwardLane DecoderBatch::TpDriver::mirror_lane(ForwardLane lane, Request* peer) {
    lane.request = peer;
    return lane;
}

void DecoderBatch::TpDriver::forward_decode(ForwardLane* work, ForwardLane* peer_work, int count,
                                            cudaStream_t stream, bool regular_graph, bool capture,
                                            DecodeRun& run) const {
    if (count == 0)
        return;
    if (model->forward_tp(*tp->peer, work, peer_work, count, stream, tp->peer_stream, *tp->group,
                          tp->partials[0], tp->partials[1], capture))
        run.graphed = (std::uint64_t{1} << static_cast<unsigned>(count)) - 1;
    if (regular_graph && model->compute_eager_decode_logits(work, count, stream))
        for (int i = 0; i < count; ++i)
            run.ready[i] = &work[i].request->work;
}

void DecoderBatch::TpDriver::forward_single(ForwardLane* single, ForwardLane* peer_single,
                                            int count, cudaStream_t stream) const {
    if (count != 0)
        model->forward_tp(*tp->peer, single, peer_single, count, stream, tp->peer_stream,
                          *tp->group, tp->partials[0], tp->partials[1]);
}

void DecoderBatch::TpDriver::prefill(const PrefillGrant* grants, const PrefillGrant* peer_grants,
                                     int count, cudaStream_t stream,
                                     DecoderBatchStepStats& stats) const {
    model->prefill_grants_tp(*tp->peer, grants, peer_grants, count, stream, tp->peer_stream,
                             *tp->group, stats);
}

void DecoderBatch::TpDriver::prepare_peer_verification(Lane& lane, int prefix, int rows) const {
    if (lane.peer_verification)
        return;
    const DeviceScope peer(tp->peer_device);
    lane.peer_verification = std::make_unique<TargetVerification>(
        *lane.peer_request, lane.capacity(), prefix, rows, tp->peer_stream, nullptr, -1, true);
}

MtpRound DecoderBatch::TpDriver::peer_round(const Lane& lane, int rows) {
    return {
        lane.peer_draft.get(),
        lane.peer_verification.get(),
        lane.peer_request.get(),
        nullptr,
        nullptr,
        {lane.progress.last_token},
        lane.progress.position,
        lane.progress.generated,
        lane.remaining_output(),
        rows,
    };
}

namespace {

struct TpWaveSlice {
    int count;
    int depth;
};

int collect_tp_draft_wave(const MtpRound* rounds, TpWaveSlice slice, const MtpRound* peer_rounds,
                          MtpDraftInput (&inputs)[2][draft_projection_rows],
                          const ConstraintCandidates** allowed, int* lanes) {
    const int wave = std::max(0, slice.depth);
    int size = 0;
    for (int l = 0; l < slice.count; ++l) {
        const bool skip = slice.depth < 0 ? rounds[l].proposal_limit != 0
                                          : slice.depth >= rounds[l].proposal_limit;
        if (skip)
            continue;
        const int pos = rounds[l].position - 1 + wave;
        const int tok = rounds[l].tokens[wave];
        inputs[0][size] = rounds[l].draft_input(pos, tok, rounds[l].draft_hidden);
        inputs[1][size] = peer_rounds[l].draft_input(pos, tok, peer_rounds[l].draft_hidden);
        allowed[size] = slice.depth >= 0 && (rounds[l].constraint != nullptr)
                            ? &rounds[l].constraint->candidates(wave)
                            : nullptr;
        lanes[size++] = l;
    }
    return size;
}

template <typename Sync>
void finish_tp_draft_wave(MtpRound* rounds, TpWaveSlice slice, MtpRound* peer_rounds,
                          const MtpDraftInput (&inputs)[2][draft_projection_rows], const int* lanes,
                          const cudaStream_t (&streams)[2], const Sync& sync) {
    sync();
    bool retried = false;
    for (int i = 0; i < slice.count; ++i)
        retried |= MtpDraftRequest::retry_invalid_tp(*rounds[lanes[i]].draft,
                                                     *peer_rounds[lanes[i]].draft, streams);
    if (retried)
        sync();
    for (int i = 0; i < slice.count; ++i) {
        const int l = lanes[i];
        rounds[l].draft_hidden = inputs[0][i].hidden;
        peer_rounds[l].draft_hidden = inputs[1][i].hidden;
        const int tok = MtpDraftRequest::read_tp_token(*rounds[l].draft, *peer_rounds[l].draft);
        if (tok < 0) {
            rounds[l].proposal_limit = slice.depth;
        } else {
            rounds[l].tokens[++rounds[l].drafted] = tok;
            if ((rounds[l].constraint != nullptr) && !rounds[l].constraint->advance(tok))
                rounds[l].proposal_limit = slice.depth + 1;
        }
    }
}
}

bool DecoderBatch::TpDriver::propose(MtpRound* rounds, MtpRound* peer_rounds, int count,
                                     cudaStream_t stream, const ConstraintWorkspace& scratch,
                                     const std::function<bool()>& cancel) const {
    if (count < 1 || count > draft_projection_rows)
        throw std::invalid_argument("Invalid tensor-parallel draft batch width");
    const cudaStream_t streams[2] = {stream, tp->peer_stream};
    const auto sync = [&] {
        synchronize_cuda(stream, "Complete primary MTP draft wave");
        const DeviceScope peer(tp->peer_device);
        synchronize_cuda(tp->peer_stream, "Complete peer MTP draft wave");
    };
    check(cudaEventRecord(tp->draft_input_ready, stream), "Record primary MTP carry readiness");
    {
        const DeviceScope peer(tp->peer_device);
        check(cudaStreamWaitEvent(tp->peer_stream, tp->draft_input_ready, 0), "Wait for MTP carry");
        for (int l = 0; l < count; ++l) {
            rounds[l].draft_hidden = rounds[l].request->work.normalized;
            auto* h = peer_rounds[l].request->work.normalized;
            check(cudaMemcpyPeerAsync(h, tp->peer_device, rounds[l].draft_hidden, tp->device,
                                      hidden_size * sizeof(Bf16), tp->peer_stream),
                  "Replicate MTP carry input");
            peer_rounds[l].draft_hidden = h;
        }
    }
    MtpDraftInput inputs[2][draft_projection_rows];
    const ConstraintCandidates* allowed[draft_projection_rows];
    int lanes[draft_projection_rows];
    MtpDraftInput* const rows[] = {inputs[0], inputs[1]};
    for (int depth = -1; depth < decoder_batch_max_mtp_steps; ++depth) {
        if (depth >= 0 && cancel && cancel())
            return false;
        const int size =
            collect_tp_draft_wave(rounds, {count, depth}, peer_rounds, inputs, allowed, lanes);
        if (size == 0) {
            if (depth < 0)
                continue;
            break;
        }
        MtpDraftRequest::enqueue_tp(rows, size, depth >= 0, streams, tp->partials, tp->packed,
                                    *tp->group, &scratch, allowed);
        if (depth >= 0)
            finish_tp_draft_wave(rounds, {size, depth}, peer_rounds, inputs, lanes, streams, sync);
    }
    return !cancel || !cancel();
}

void DecoderBatch::TpDriver::repair(const MtpRound* rounds, const DraftRepairs* repairs,
                                    const MtpRound* peer_rounds, int count,
                                    cudaStream_t stream) const {
    const cudaStream_t streams[] = {stream, tp->peer_stream};
    MtpDraftInput inputs[2][draft_projection_rows];
    MtpDraftInput* const rows[] = {inputs[0], inputs[1]};
    for (int l = 0; l < count; ++l)
        if (peer_rounds[l].draft->valid_prefix() > rounds[l].position)
            peer_rounds[l].draft->rewind(rounds[l].position);
    for (int depth = 0; depth < decoder_batch_max_mtp_steps; ++depth) {
        int size = 0;
        {
            const DeviceScope peer(tp->peer_device);
            for (int l = 0; l < count; ++l) {
                const auto& in = repairs[l][depth];
                if (in.request == nullptr)
                    continue;
                auto* h = peer_rounds[l].target->checkpoint_row(depth)->normalized;
                check(cudaMemcpyPeerAsync(h, tp->peer_device, in.hidden, tp->device,
                                          hidden_size * sizeof(Bf16), tp->peer_stream),
                      "Replicate verified MTP repair input");
                inputs[0][size] = in;
                inputs[1][size++] = peer_rounds[l].draft_input(in.position, in.token, h);
            }
        }
        if (size == 0)
            break;
        MtpDraftRequest::enqueue_tp(rows, size, false, streams, tp->partials, tp->packed,
                                    *tp->group);
    }
}

void DecoderBatch::TpDriver::seed_draft(Lane& lane, int position, int token,
                                        cudaStream_t stream) const {
    auto& root = lane.request->work;
    const auto& peer = lane.peer_request->work;
    if (lane.progress.position < lane.prompt_size)
        model->normalize_final(root, stream);
    check(cudaEventRecord(tp->draft_input_ready, stream), "Record primary MTP seed input");
    {
        const DeviceScope scope(tp->peer_device);
        check(cudaStreamWaitEvent(tp->peer_stream, tp->draft_input_ready, 0), "Wait for MTP seed");
        check(cudaMemcpyPeerAsync(peer.normalized, tp->peer_device, root.normalized, tp->device,
                                  hidden_size * sizeof(Bf16), tp->peer_stream),
              "Replicate MTP seed input");
    }
    MtpDraftRequest::seed_tp({lane.draft.get(), position, token, root.normalized},
                             {lane.peer_draft.get(), position, token, peer.normalized}, *tp->group,
                             stream, tp->peer_stream);
}

bool DecoderBatch::TpDriver::verify(MtpRound* rounds, MtpRound* peer_rounds, int count,
                                    cudaStream_t stream, ConstraintWorkspace& constraints,
                                    std::byte* sampling_ws, std::byte* logprob_ws,
                                    const TcVocabScratch* vocab, bool capture) const {
    const bool wide = count > decoder_batch_max_mtp_lanes;
    return model->verify_mtp_tp(*tp->peer, rounds, peer_rounds, count, constraints, sampling_ws,
                                stream, tp->peer_stream, *tp->group, tp->partials[0],
                                tp->partials[1], vocab, wide ? tp->packed[0] : nullptr,
                                wide ? tp->packed[1] : nullptr, logprob_ws, capture);
}

void DecoderBatch::TpDriver::commit_peer_round(Lane& lane, const MtpRound& round) const {
    if (!lane.peer_verification)
        return;
    const DeviceScope peer(tp->peer_device);
    lane.peer_verification->commit(round.consumed);
}
}
