#include "sglang/decoder_verify.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/runtime/cache/kv_residency_policy.h"
#include "sglang/text/gdn_local.h"
#include "sglang/text/gqa_verify_batch.h"

#include <algorithm>
#include <span>
#include <tuple>

namespace sglang::decoder {
namespace {

constexpr auto verify_row_bytes = hidden_size * sizeof(__nv_bfloat16);

const SglangCudaRowsV1& row_api() {
    return *cuda_execution_api(current_cuda_execution()).rows;
}
}

cudaError_t gather_verification_embeddings(const __nv_bfloat16* w, int vocab,
                                           const VerificationEmbeddingTokens& tok,
                                           const VerificationCopyRows& out, int n, cudaStream_t s) {
    return static_cast<cudaError_t>(
        row_api().gather(w, vocab, tok.id, out.destination, n, verify_row_bytes, s));
}

cudaError_t gather_verification_embeddings(const __nv_bfloat16* w, const int* dev_tok,
                                           const VerificationCopyRows& out, int n, cudaStream_t s) {
    return static_cast<cudaError_t>(
        row_api().gather_device(w, dev_tok, out.destination, n, verify_row_bytes, s));
}

cudaError_t scatter_verification_hidden(const __nv_bfloat16* src, const VerificationCopyRows& out,
                                        int n, cudaStream_t s) {
    return static_cast<cudaError_t>(
        row_api().scatter(src, out.destination, n, verify_row_bytes, s));
}

bool VerificationGraphLaneShape::operator==(const VerificationGraphLaneShape& o) const {
    return std::tie(rows, short_split_begin, split_begin, long_begin) ==
           std::tie(o.rows, o.short_split_begin, o.split_begin, o.long_begin);
}

bool VerificationGraphShape::operator==(const VerificationGraphShape& o) const {
    return std::tie(lanes, packet_rows, split, long_decode, packed) ==
           std::tie(o.lanes, o.packet_rows, o.split, o.long_decode, o.packed);
}

VerificationWorkspace::VerificationWorkspace(Allocations& memory, int rows, bool rank_local,
                                             const VerificationWorkspace* shared_head)
    : bf16_head_packed(
          shared_head != nullptr
              ? shared_head->bf16_head_packed
              : memory.allocate<Bf16>(static_cast<std::size_t>(verification_packet_rows) *
                                      (hidden_size + vocab_size))),
      bf16_head_packed_logits(bf16_head_packed +
                              (static_cast<std::size_t>(verification_packet_rows) * hidden_size)),
      winners(memory.allocate<TextLogitCandidate>(rows)) {
    const int qkv_w = rank_local ? GdnLocal::qkv_width : GdnFull::qkv_width;
    const int gate_h = rank_local ? GdnLocal::value_heads : GdnFull::value_heads;
    const int val_w = rank_local ? GdnLocal::value_width : GdnFull::value_width;
    const auto n = static_cast<std::size_t>(rows);
    const auto qkv = n * qkv_w;
    const auto gates = n * gate_h;
    const auto vals = n * val_w;
    auto* storage = memory.allocate<Bf16>(2 * (qkv + gates));
    auto* gate_buf = storage + (2 * qkv);
    gdn = {storage, storage + qkv, gate_buf, gate_buf + gates};
    auto* z = memory.allocate<Bf16>(vals);
    auto* attn = memory.allocate<Bf16>(vals);
    observable = memory.allocate<Bf16>(vals);
    work.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto& row = work.emplace_back(memory, attn + (i * val_w), winners + i);
        row.gdn_z = z + (i * val_w);
        row.gdn_qkv = gdn.qkv + (i * qkv_w);
        row.gdn_b = gdn.b + (i * gate_h);
        row.gdn_a = gdn.a + (i * gate_h);
    }
}

VerificationGraph::VerificationGraph(Allocations& owner) : execution(owner) {
}

namespace {

auto tensor_map_identity(const Mxfp8KvCache& c) {
    return std::tie(c.key_payload, c.value_payload, c.key_scales, c.value_scales, c.page_count,
                    c.kv_heads);
}

gqa_decode::SplitVariant packet_split_shape(VerificationGraphShape& shape,
                                            const VerificationRow* rows,
                                            std::span<const bool> history) {
    std::array<PagedDecodeLane, verification_packet_rows> split;
    int split_count = 0;
    for (std::size_t i = 0; i < history.size(); ++i) {
        const auto& row = rows[i];
        auto& lane = shape.lanes[row.binding_lane];
        ++lane.rows;
        if (history[i])
            continue;
        ++lane.long_begin;
        if (target_split_position(row.position, text_attention_max_tokens)) {
            split[split_count++] = {
                row.request->caches.front(),
                row.request->pages,
                row.position,
                paged_gqa_buffers(*row.work),
            };
        } else {
            ++lane.split_begin;
            if (!short_split_verify_position(row))
                ++lane.short_split_begin;
        }
    }
    return gqa_decode::split_variant(split.data(), split_count, text_attention_max_tokens);
}

VerificationGraphShape graph_shape(const VerificationRow* rows, int total, int sequences,
                                   bool packed, bool wide_forward) {
    VerificationGraphShape shape{};
    shape.packed = packed;
    for (int first = 0; first < total;) {
        const int pkt = rows[first].binding_lane / decoder_batch_max_mtp_lanes;
        int end = first + 1;
        while (end < total && rows[end].binding_lane / decoder_batch_max_mtp_lanes == pkt)
            ++end;
        shape.packet_rows[pkt] = end - first;
        first = end;
    }
    GqaVerifySelection history{};
    const auto plan_long = [&](int pkt, const VerificationRow* start, int count) {
        GqaVerifySelection selected{};
        gqa_decode::LongBatch reqs;
        if (const int lanes = plan_gqa_verify_long(start, {count, 0}, reqs, selected); lanes != 0) {
            shape.long_decode[pkt] = gqa_decode::long_decode_shape(reqs, lanes);
            std::copy_n(selected.begin(), count, history.begin() + (start - rows));
        }
    };
    if (packed)
        plan_long(0, rows, total);
    for (int pkt = 0, first = 0;
         pkt < VerificationGraphShape::packets && (shape.packet_rows[pkt] != 0); ++pkt) {
        const int w = shape.packet_rows[pkt];
        if (!packed)
            plan_long(pkt, rows + first, w);
        shape.split[pkt] =
            packet_split_shape(shape, rows + first, std::span{history}.subspan(first, w));
        first += w;
    }
    if (!packed && wide_forward && sequences == wide_mtp_lanes && total == wide_mtp_rows &&
        shape.long_decode[0].splits == gqa_decode::max_splits &&
        shape.long_decode[1] == shape.long_decode[0] &&
        std::all_of(history.begin(), history.begin() + total, [](bool s) { return s; })) {
        shape.long_decode[1] = {};
    }
    return shape;
}

bool bind_verification_gqa(VerificationGraphBinding& host, const VerificationSequence& seq,
                           const VerificationRow& row, int idx, int begin, const Workspace& work,
                           bool short_split) {
    const auto& req = *row.request;
    for (int layer = 0; layer < full_attention_layers; ++layer) {
        const auto& cache = req.caches[layer];
        auto& read = host.reads[layer][idx];
        read = {cache, req.pages, row.position, paged_gqa_buffers(work)};
        if (!gqa_decode::readable(read) || !gqa_geometry_matches(gqa_full_geometry, cache))
            return false;
        if ((short_split || row.binding_row >= begin) && !gqa_decode::tensor_aligned(read))
            return false;
        if (row.binding_row < begin)
            continue;
        auto& hist = host.history[row.binding_lane][layer];
        if (tensor_map_identity(cache) != tensor_map_identity(hist.request.cache)) {
            hist.request.cache = cache;
            const auto st = gqa_decode::prepare_long_decode_binding(hist);
            if (!st || *st != cudaSuccess)
                hist.request.cache = {};
            if (!st)
                return false;
            check(*st, "Encode verifier graph tensor maps");
        }
        hist.request.pages = req.pages;
        hist.request.first = seq.position + begin;
        hist.request.count = seq.count - begin;
        hist.request.rows[row.binding_row - begin] = read.buffers;
    }
    return true;
}

VerificationWorkspace& active_ws(std::optional<VerificationWorkspace>& ws) {
    if (!ws.has_value())
        throw std::bad_optional_access();
    return *ws;
}

VerificationRow bind_verification_row(VerificationRow row, const VerificationGraphShape& shape,
                                      VerificationGraphScratch& scratch) {
    const auto& lane = shape.lanes[row.binding_lane];
    row.work = &active_ws(scratch.workspaces[row.binding_lane]).work[row.binding_row];
    row.binding = scratch.device_binding;
    if (row.binding_row >= lane.long_begin)
        row.graph_attention = VerificationAttention::long_context;
    else if (row.binding_row >= lane.split_begin)
        row.graph_attention = VerificationAttention::split;
    else if (row.binding_row >= lane.short_split_begin)
        row.graph_attention = VerificationAttention::short_split;
    else
        row.graph_attention = VerificationAttention::direct;
    const int pkt = row.binding_lane / decoder_batch_max_mtp_lanes;
    row.graph_split = shape.split[pkt];
    const bool shared_long = row.graph_attention == VerificationAttention::long_context &&
                             shape.long_decode[pkt].splits == 0;
    row.graph_long_group = shape.packed || shared_long ? 0 : pkt;
    row.graph_long_shape = shape.long_decode[row.graph_long_group];
    return row;
}

void upload_long_history(const VerificationSequence* seqs, int count,
                         const VerificationGraphShape& shape, const VerificationGraphBinding& host,
                         VerificationGraphBinding* dev, cudaStream_t stream) {
    const auto send = [&](int dst, int src) {
        copy_cuda_async(dev->history[dst], host.history[src], sizeof(host.history[0]),
                        cudaMemcpyHostToDevice, stream, "Upload verifier graph tensor maps");
    };
    if (count >= 3 && count <= decoder_batch_max_mtp_lanes &&
        shape.long_decode[0].splits == gqa_decode::max_splits) {
        std::array<int, decoder_batch_max_mtp_lanes> lanes{};
        int n = 0;
        for (int i = 0; i < count; ++i)
            if (shape.lanes[i].long_begin != seqs[i].count)
                lanes[n++] = i;
        if (n >= 3) {
            auto order = lanes;
            const auto pos = [&](int l) { return seqs[l].position + shape.lanes[l].long_begin; };
            std::stable_sort(order.begin(), order.begin() + n,
                             [&](int a, int b) { return pos(a) > pos(b); });
            for (int i = 0; i < n; ++i)
                send(lanes[i], order[i]);
            return;
        }
    }
    for (int i = 0; i < count; ++i)
        if (shape.lanes[i].long_begin != seqs[i].count)
            send(i, i);
}
}

void VerificationGraphScratch::prepare(const DecoderModel& model, int lanes, bool packed) {
    static_assert(max_wide_mtp_lanes <= gdn_replay_ssm::max_device_lanes);
    if (lanes > prepared_lanes) {
        auto added = std::make_unique<Allocations>(model.device);
        try {
            for (int lane = prepared_lanes; lane < lanes; ++lane) {
                const auto* head = lane == 0 ? nullptr : &active_ws(workspaces.front());
                workspaces[lane].emplace(*added, target_verify_max_rows, false, head);
            }
            if (available_device_bytes() < decoder_shared_reserve)
                check(cudaErrorMemoryAllocation, "Reserve device headroom for target verification");
        } catch (...) {
            for (int lane = prepared_lanes; lane < lanes; ++lane)
                workspaces[lane].reset();
            throw;
        }
        workspace_allocations[prepared_lanes] = std::move(added);
        prepared_lanes = lanes;
    }
    if (packed && packed_activation == nullptr) {
        constexpr auto bytes = static_cast<std::size_t>(max_wide_mtp_rows) * intermediate_size;
        if (available_device_bytes() < decoder_shared_reserve + bytes)
            check(cudaErrorMemoryAllocation,
                  "Reserve device headroom for packed target verification");
        packed_activation = memory.allocate<std::uint8_t>(bytes);
    }
}

bool VerificationGraphScratch::upload(const VerificationSequence* seqs, int count,
                                      const VerificationRow* rows, int total,
                                      const VerificationGraphShape& shape, cudaStream_t stream) {
    auto& host = *host_binding;
    for (int lane = 0; lane < count; ++lane) {
        const auto& ws = active_ws(workspaces[lane]);
        const auto& work = ws.work.front();
        for (int layer = 0; layer < gdn_layers; ++layer) {
            host.gdn[layer][lane] = {
                seqs[lane].verification->gdn_lane(layer).state,
                ws.gdn,
                work.gdn_z,
                ws.observable,
                work.attention,
                seqs[lane].count,
            };
        }
    }
    for (int i = 0; i < total; ++i) {
        const auto& row = rows[i];
        const auto& seq = seqs[row.binding_lane];
        const auto& ls = shape.lanes[row.binding_lane];
        const auto& work = active_ws(workspaces[row.binding_lane]).work[row.binding_row];
        host.tokens[i] = seq.tokens[row.binding_row];
        host.scores[i] = work.gqa_scores(row.request->pages.page_count * mxfp8_page_size);
        host.rotary[i] = row.rotary_position;
        const bool short_split =
            row.binding_row >= ls.short_split_begin && row.binding_row < ls.split_begin;
        if (!bind_verification_gqa(host, seq, row, i, ls.long_begin, work, short_split))
            return false;
    }
    auto* dev = device_binding;
    copy_cuda_async(dev->tokens, host.tokens, total * sizeof(host.tokens[0]),
                    cudaMemcpyHostToDevice, stream, "Upload verifier graph token IDs");
    copy_cuda_async(dev->scores, host.scores, total * sizeof(host.scores[0]),
                    cudaMemcpyHostToDevice, stream, "Upload verifier graph score scratch");
    copy_cuda_async(dev->rotary, host.rotary, total * sizeof(host.rotary[0]),
                    cudaMemcpyHostToDevice, stream, "Upload verifier graph positions");
    check(cudaMemcpy2DAsync(dev->gdn, sizeof(host.gdn[0]), host.gdn, sizeof(host.gdn[0]),
                            count * sizeof(host.gdn[0][0]), gdn_layers, cudaMemcpyHostToDevice,
                            stream),
          "Upload verifier graph GDN state");
    check(cudaMemcpy2DAsync(dev->reads, sizeof(host.reads[0]), host.reads, sizeof(host.reads[0]),
                            total * sizeof(host.reads[0][0]), full_attention_layers,
                            cudaMemcpyHostToDevice, stream),
          "Upload verifier graph cache state");
    upload_long_history(seqs, count, shape, host, dev, stream);
    return true;
}

bool VerificationGraph::replay(const DecoderModel& model, const VerificationSequence* seqs,
                               int count, VerificationRow* rows, int total, bool packed,
                               cudaStream_t stream) {
    if (!std::all_of(seqs, seqs + count,
                     [](const auto& s) { return s.verification->graph_eligible(s, true); }))
        return false;
    const bool wide_fwd = packed || count > decoder_batch_max_mtp_lanes;
    const auto shape = graph_shape(rows, total, count, packed, wide_fwd);
    auto* slot = std::find_if(slots.begin(), slots.end(),
                              [&](const Slot& s) { return s.used && s.shape == shape; });
    if (slot == slots.end()) {
        slot = std::min_element(slots.begin(), slots.end(),
                                [](const auto& a, const auto& b) { return a.used < b.used; });
        if (slot->used != 0)
            execution.get().reset_verification_graph(static_cast<int>(slot - slots.begin()));
        *slot = {shape, ++clock};
        return false;
    }
    slot->used = ++clock;
    const auto bind_row = [&](VerificationRow r) {
        return bind_verification_row(r, shape, *scratch);
    };
    const bool replayed = execution.get().replay_verification_graph(
        static_cast<int>(slot - slots.begin()), total,
        [&] {
            if (!scratch)
                scratch = std::make_unique<VerificationGraphScratch>(model.device);
            scratch->prepare(model, count, wide_fwd);
        },
        [&] {
            std::array<VerificationRow, max_wide_mtp_rows> captured;
            VerificationCopyRows inputs{};
            for (int i = 0; i < total; ++i) {
                captured[i] = bind_row(rows[i]);
                inputs.destination[i] = captured[i].work->residual;
            }
            check(gather_verification_embeddings(model.embedding, scratch->device_binding->tokens,
                                                 inputs, total, stream),
                  "Look up bound verification inputs");
            if (wide_fwd) {
                model.forward_verification_layers(captured.data(), total, stream,
                                                  scratch->packed_activation);
                return;
            }
            for (int first = 0, p = 0; p < VerificationGraphShape::packets && shape.packet_rows[p];
                 ++p) {
                const int w = shape.packet_rows[p];
                model.forward_verification_layers(captured.data() + first, w, stream, nullptr);
                first += w;
            }
        },
        [&] { return scratch->upload(seqs, count, rows, total, shape, stream); });
    if (!replayed)
        return false;
    for (int lane = 0; lane < count; ++lane)
        seqs[lane].verification->use_graph_workspace(active_ws(scratch->workspaces[lane]));
    for (int i = 0; i < total; ++i)
        rows[i] = bind_row(rows[i]);
    return true;
}

const ConstraintCandidates& MtpConstraintRound::candidates(int row) const {
    return rows_[row];
}
int MtpConstraintRound::rows() const {
    return prepared_rows_;
}
bool TargetVerification::needs_generated_logprobs() const {
    return host_generated_logprobs_ != nullptr;
}
int TargetVerification::pending_rows() const {
    return pending_rows_;
}
bool TargetVerification::rank_local_gdn() const {
    return rank_local_gdn_;
}
cudaStream_t TargetVerification::stream() const {
    return stream_;
}
Bf16* TargetVerification::bf16_head_staging() const {
    return active_workspace_ != nullptr ? active_workspace_->bf16_head_packed : nullptr;
}
Bf16* TargetVerification::bf16_head_logits_staging() const {
    return active_workspace_ != nullptr ? active_workspace_->bf16_head_packed_logits : nullptr;
}
VerificationWorkspace& TargetVerification::workspace() {
    return *active_workspace_;
}

void TargetVerification::commit(int count) {
    if (!ready_ || count < 0 || count > pending_rows_)
        throw std::logic_error("Invalid target verification commit");
    check(gdn_replay_ssm::commit(request_.get().gdn_replay.front().cursor, gdn_layers, count,
                                 stream_),
          "Commit accepted target GDN history");
    valid_prefix_ += count;
    ready_ = false;
    pending_rows_ = 0;
    active_workspace_ = nullptr;
}

void TargetVerification::constrain(const MtpConstraintRound& constraint,
                                   const ConstraintWorkspace& scratch,
                                   const SamplingParameters* sampling, int first_output,
                                   void* sampling_scratch) {
    for (int i = 0; i < pending_rows_; ++i) {
        const auto& work = workspace().work[i];
        select_constrained({work.logits, work.argmax_scratch, work.argmax}, scratch,
                           constraint.candidates(i), sampling, first_output + i, sampling_scratch,
                           stream_);
    }
}

void TargetVerification::enqueue_generated_logprobs(int row, void* scratch, const float* adjusted) {
    if (!needs_generated_logprobs())
        return;
    const auto& work = workspace().work[row];
    check(decoder::enqueue_generated_logprobs(work.logits, vocab_size, work.argmax,
                                              generated_top_logprobs_, scratch,
                                              host_generated_logprobs_ + row, stream_, adjusted),
          "Score target verification row");
}

void TargetVerification::read_all(TargetVerification* const* verifiers, int count,
                                  cudaStream_t stream) {
    for (int i = 0; i < count; ++i) {
        const auto* v = verifiers[i];
        if (v == nullptr || v->stream_ != stream || v->pending_rows_ == 0 || v->ready_)
            throw std::logic_error("No target verification results pending on this stream");
    }
    for (int i = 0; i < count; ++i)
        verifiers[i]->enqueue_results();
    synchronize_cuda(stream, "Complete target verification round");
    for (int i = 0; i < count; ++i)
        verifiers[i]->ready_ = true;
}

void TargetVerification::enqueue_results() {
    copy_cuda_async(host_winners_, workspace().winners, pending_rows_ * sizeof(TextLogitCandidate),
                    cudaMemcpyDeviceToHost, stream_, "Read target verification winners");
}

int TargetVerification::winner(int index, bool sampled, bool constrained) const {
    return validate_winner(host_winners_[index].token_id, sampled, constrained);
}

std::shared_ptr<const DecoderTokenLogprobs>
TargetVerification::generated_logprobs(int index) const {
    return needs_generated_logprobs() ? collect_generated_logprobs(host_generated_logprobs_[index],
                                                                   generated_top_logprobs_)
                                      : nullptr;
}
}
