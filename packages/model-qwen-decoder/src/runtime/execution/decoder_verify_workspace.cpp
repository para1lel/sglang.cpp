#include "sglang/decoder_verify.h"

namespace sglang::decoder {

template <>
VerificationGraphBinding* Allocations::allocate<VerificationGraphBinding>(std::size_t count) {
    return static_cast<VerificationGraphBinding*>(
        allocate_elements(count, sizeof(VerificationGraphBinding)));
}

namespace {

constexpr auto verify_row_bytes = hidden_size * sizeof(__nv_bfloat16);

const SglangCudaRowsV1& row_api() {
    return *cuda_execution_api(current_cuda_execution()).rows;
}

struct LaneShape {
    int rows = 0;
    int short_split_begin = 0;
    int split_begin = 0;
    int long_begin = 0;
    bool operator==(const LaneShape&) const = default;
};

struct GraphShape {
    std::array<LaneShape, max_wide_mtp_lanes> lanes;
    static constexpr int packets = max_wide_mtp_rows / verification_packet_rows;
    std::array<int, packets> packet_rows{};
    std::array<gqa_decode::SplitVariant, packets> split{};
    std::array<gqa_decode::LongDecodeShape, packets> long_decode{};
    bool packed = false;
    bool operator==(const GraphShape&) const = default;
};

struct GraphScratch {
    explicit GraphScratch(int device)
        : memory(device), device_binding(memory.allocate<VerificationGraphBinding>(1)) {
        void* pinned = nullptr;
        check(cudaMallocHost(&pinned, sizeof(VerificationGraphBinding)),
              "Allocate verifier graph bindings");
        host_binding = std::shared_ptr<VerificationGraphBinding>(
            ::new (pinned) VerificationGraphBinding(), free_pinned_verifier);
    }

    Allocations memory;
    std::array<std::unique_ptr<Allocations>, max_wide_mtp_lanes> workspace_allocations;
    int prepared_lanes = 0;
    std::array<std::optional<VerificationWorkspace>, max_wide_mtp_lanes> workspaces;
    std::uint8_t* packed_activation = nullptr;
    VerificationGraphBinding* device_binding;
    std::shared_ptr<VerificationGraphBinding> host_binding;
};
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

struct VerificationGraph::Impl {
    std::reference_wrapper<Allocations> execution;
    struct Slot {
        GraphShape shape{};
        std::uint64_t used = 0;
    };
    std::array<Slot, Allocations::verification_graph_slots> slots{};
    std::uint64_t clock = 0;
    std::unique_ptr<GraphScratch> scratch;
};

VerificationGraph::VerificationGraph(Allocations& owner) : impl(std::make_unique<Impl>(owner)) {
}

VerificationGraph::~VerificationGraph() = default;

namespace {

auto tensor_map_identity(const Mxfp8KvCache& c) {
    return std::tie(c.key_payload, c.value_payload, c.key_scales, c.value_scales, c.page_count,
                    c.kv_heads);
}

gqa_decode::SplitVariant packet_split_shape(GraphShape& shape, const VerificationRow* rows,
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

GraphShape graph_shape(const VerificationRow* rows, int total, int sequences, bool packed,
                       bool wide_forward) {
    GraphShape shape{};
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
    for (int pkt = 0, first = 0; pkt < GraphShape::packets && (shape.packet_rows[pkt] != 0);
         ++pkt) {
        const int w = shape.packet_rows[pkt];
        if (!packed)
            plan_long(pkt, rows + first, w);
        shape.split[pkt] =
            packet_split_shape(shape, rows + first, std::span{history}.subspan(first, w));
        first += w;
    }
    if (!packed && wide_forward && sequences == wide_mtp_lanes && total == wide_mtp_rows &&
        shape.long_decode[0].splits != 0 && shape.long_decode[1] == shape.long_decode[0] &&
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

VerificationRow bind_verification_row(VerificationRow row, const GraphShape& shape,
                                      GraphScratch& scratch) {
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

void upload_long_history(const VerificationSequence* seqs, int count, const GraphShape& shape,
                         const VerificationGraphBinding& host, VerificationGraphBinding* dev,
                         cudaStream_t stream) {
    const auto send = [&](int dst, int src) {
        copy_cuda_async(dev->history[dst], host.history[src], sizeof(host.history[0]),
                        cudaMemcpyHostToDevice, stream, "Upload verifier graph tensor maps");
    };
    if (count >= 3 && count <= decoder_batch_max_mtp_lanes && shape.long_decode[0].splits != 0) {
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

void prepare_graph_scratch(GraphScratch& s, const DecoderModel& model, int lanes, bool packed) {
    static_assert(max_wide_mtp_lanes <= gdn_replay_ssm::max_device_lanes);
    if (lanes > s.prepared_lanes) {
        auto added = std::make_unique<Allocations>(model.device);
        try {
            for (int lane = s.prepared_lanes; lane < lanes; ++lane) {
                const auto* head = lane == 0 ? nullptr : &active_ws(s.workspaces.front());
                s.workspaces[lane].emplace(*added, target_verify_max_rows, false, head);
            }
            if (available_device_bytes() < decoder_shared_reserve)
                check(cudaErrorMemoryAllocation, "Reserve device headroom for target verification");
        } catch (...) {
            for (int lane = s.prepared_lanes; lane < lanes; ++lane)
                s.workspaces[lane].reset();
            throw;
        }
        s.workspace_allocations[s.prepared_lanes] = std::move(added);
        s.prepared_lanes = lanes;
    }
    if (packed && s.packed_activation == nullptr) {
        constexpr auto bytes = static_cast<std::size_t>(max_wide_mtp_rows) * intermediate_size;
        if (available_device_bytes() < decoder_shared_reserve + bytes)
            check(cudaErrorMemoryAllocation,
                  "Reserve device headroom for packed target verification");
        s.packed_activation = s.memory.allocate<std::uint8_t>(bytes);
    }
}

bool upload_graph_scratch(GraphScratch& s, const VerificationSequence* seqs, int count,
                          const VerificationRow* rows, int total, const GraphShape& shape,
                          cudaStream_t stream) {
    auto& host = *s.host_binding;
    for (int lane = 0; lane < count; ++lane) {
        const auto& ws = active_ws(s.workspaces[lane]);
        const auto& work = ws.work.front();
        for (int layer = 0; layer < gdn_layers; ++layer)
            host.gdn[layer][lane] = {
                seqs[lane].verification->gdn_lane(layer).state,
                ws.gdn,
                work.gdn_z,
                ws.observable,
                work.attention,
                seqs[lane].count,
            };
    }
    const bool wide_fwd = shape.packed || count > decoder_batch_max_mtp_lanes;
    for (int first = 0, p = 0; first < total;) {
        const int w = wide_fwd ? total : shape.packet_rows[p++];
        if (w >= fused_verify_rows) {
            auto* base = wide_fwd ? s.packed_activation
                                  : reinterpret_cast<std::uint8_t*>(
                                        active_ws(s.workspaces[rows[first].binding_lane])
                                            .work[rows[first].binding_row]
                                            .logits);
            for (int i = 0; i < w; ++i) {
                const auto& r = rows[first + i];
                const auto& wk = active_ws(s.workspaces[r.binding_lane]).work[r.binding_row];
                const TextFp8Activation act{
                    base + (static_cast<std::ptrdiff_t>(i) * GdnFull::value_width),
                    wk.activation.scales,
                };
                for (auto& layer : host.gdn)
                    layer[r.binding_lane].fp8[r.binding_row] = act;
            }
        }
        first += w;
    }
    for (int i = 0; i < total; ++i) {
        const auto& row = rows[i];
        const auto& seq = seqs[row.binding_lane];
        const auto& ls = shape.lanes[row.binding_lane];
        const auto& work = active_ws(s.workspaces[row.binding_lane]).work[row.binding_row];
        host.tokens[i] = seq.tokens[row.binding_row];
        host.scores[i] = work.gqa_scores(row.request->pages.page_count * mxfp8_page_size);
        host.rotary[i] = row.rotary_position;
        const bool short_split =
            row.binding_row >= ls.short_split_begin && row.binding_row < ls.split_begin;
        if (!bind_verification_gqa(host, seq, row, i, ls.long_begin, work, short_split))
            return false;
    }
    auto* dev = s.device_binding;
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
}

bool VerificationGraph::replay(const DecoderModel& model, const VerificationSequence* seqs,
                               int count, VerificationRow* rows, int total, bool packed,
                               cudaStream_t stream) {
    if (!std::all_of(seqs, seqs + count,
                     [](const auto& s) { return s.verification->graph_eligible(s, true); }))
        return false;
    const bool wide_fwd = packed || count > decoder_batch_max_mtp_lanes;
    const auto shape = graph_shape(rows, total, count, packed, wide_fwd);
    auto& g = *impl;
    auto* slot = std::find_if(g.slots.begin(), g.slots.end(),
                              [&](const auto& s) { return s.used && s.shape == shape; });
    if (slot == g.slots.end()) {
        slot = std::min_element(g.slots.begin(), g.slots.end(),
                                [](const auto& a, const auto& b) { return a.used < b.used; });
        if (slot->used != 0)
            g.execution.get().reset_verification_graph(static_cast<int>(slot - g.slots.begin()));
        *slot = {shape, ++g.clock};
    } else {
        slot->used = ++g.clock;
    }
    const auto bind_row = [&](VerificationRow r) {
        return bind_verification_row(r, shape, *g.scratch);
    };
    const bool replayed = g.execution.get().replay_verification_graph(
        static_cast<int>(slot - g.slots.begin()), total,
        [&] {
            if (!g.scratch)
                g.scratch = std::make_unique<GraphScratch>(model.device);
            prepare_graph_scratch(*g.scratch, model, count, wide_fwd);
        },
        [&] {
            std::array<VerificationRow, max_wide_mtp_rows> captured;
            VerificationCopyRows inputs{};
            for (int i = 0; i < total; ++i) {
                captured[i] = bind_row(rows[i]);
                inputs.destination[i] = captured[i].work->residual;
            }
            check(gather_verification_embeddings(model.embedding, g.scratch->device_binding->tokens,
                                                 inputs, total, stream),
                  "Look up bound verification inputs");
            if (wide_fwd) {
                model.forward_verification_layers(captured.data(), total, stream,
                                                  g.scratch->packed_activation);
                return;
            }
            for (int first = 0, p = 0; p < GraphShape::packets && shape.packet_rows[p]; ++p) {
                const int w = shape.packet_rows[p];
                model.forward_verification_layers(captured.data() + first, w, stream, nullptr);
                first += w;
            }
        },
        [&] { return upload_graph_scratch(*g.scratch, seqs, count, rows, total, shape, stream); });
    if (!replayed)
        return false;
    for (int lane = 0; lane < count; ++lane)
        seqs[lane].verification->active_workspace = &active_ws(g.scratch->workspaces[lane]);
    for (int i = 0; i < total; ++i)
        rows[i] = bind_row(rows[i]);
    return true;
}

void TargetVerification::commit(int count) {
    if (!ready || count < 0 || count > pending_rows)
        throw std::logic_error("Invalid target verification commit");
    check(
        gdn_replay_ssm::commit(request.get().gdn_replay.front().cursor, gdn_layers, count, stream),
        "Commit accepted target GDN history");
    valid_prefix += count;
    ready = false;
    pending_rows = 0;
    active_workspace = nullptr;
}

void TargetVerification::constrain(const MtpConstraintRound& constraint,
                                   const ConstraintWorkspace& scratch,
                                   const SamplingParameters* sampling, int first_output,
                                   void* sampling_scratch) {
    for (int i = 0; i < pending_rows; ++i) {
        const auto& work = active_workspace->work[i];
        select_constrained({work.logits, work.argmax_scratch, work.argmax}, scratch,
                           constraint.rows[i], sampling, first_output + i, sampling_scratch,
                           stream);
    }
}

void TargetVerification::enqueue_generated_logprobs(int row, void* scratch, const float* adjusted) {
    if (host_generated_logprobs == nullptr)
        return;
    const auto& work = active_workspace->work[row];
    check(decoder::enqueue_generated_logprobs(work.logits, vocab_size, work.argmax,
                                              generated_top_logprobs, scratch,
                                              host_generated_logprobs + row, stream, adjusted),
          "Score target verification row");
}

void TargetVerification::read_all(TargetVerification* const* verifiers, int count,
                                  cudaStream_t stream) {
    for (int i = 0; i < count; ++i) {
        const auto* v = verifiers[i];
        if (v == nullptr || v->stream != stream || v->pending_rows == 0 || v->ready)
            throw std::logic_error("No target verification results pending on this stream");
    }
    for (int i = 0; i < count; ++i)
        copy_cuda_async(verifiers[i]->host_winners, verifiers[i]->active_workspace->winners,
                        verifiers[i]->pending_rows * sizeof(TextLogitCandidate),
                        cudaMemcpyDeviceToHost, stream, "Read target verification winners");
    synchronize_cuda(stream, "Complete target verification round");
    for (int i = 0; i < count; ++i)
        verifiers[i]->ready = true;
}

int TargetVerification::winner(int index, bool sampled, bool constrained) const {
    return validate_winner(host_winners[index].token_id, sampled, constrained);
}

std::shared_ptr<const DecoderTokenLogprobs>
TargetVerification::generated_logprobs(int index) const {
    return host_generated_logprobs != nullptr
               ? collect_generated_logprobs(host_generated_logprobs[index], generated_top_logprobs)
               : nullptr;
}

PagedDecodeBuffers paged_gqa_buffers(const Workspace& w) {
    static_assert(vocab_size * sizeof(Bf16) >= paged_decode_scratch_bytes);
    return {w.rope_queries, w.attention, w.logits};
}

bool short_split_verify_position(const VerificationRow& r) {
    return r.position >= 1023 && r.position < target_split_first_position && !r.constrained;
}

namespace {

PagedDecodeLane verify_read_lane(const VerificationRow& r, int ci) {
    return {r.request->caches[ci], r.request->pages, r.position, paged_gqa_buffers(*r.work)};
}

template <int Cap> struct VerifyGqaStage {
    GqaVerifyRows<GqaVerifyPreprocessRow, Cap> prep{};
    GqaVerifyRows<GqaVerifyAppendRow, Cap> app{};
    GqaVerifyRows<GqaVerifyGateRow, Cap> gate{};
    int count = 0;

    void push(const VerificationRow& r, int ci) {
        const auto& w = *r.work;
        prep.rows[count] = {
            w.q_gate,
            w.keys,
            w.rope_queries,
            w.rope_keys,
            r.rotary_position < 0 ? r.position : r.rotary_position,
        };
        app.rows[count] = {
            r.request->caches[ci], r.request->pages, w.rope_keys, w.values, r.position,
        };
        gate.rows[count++] = {w.q_gate, w.attention};
    }
};

template <int Cap, typename ReadFn, typename MapStatus>
void run_verify_gqa_stage(const GqaLayer& layer, const VerifyGqaStage<Cap>& st, GqaGeometry geo,
                          cudaStream_t stream, const ReadFn& read, const MapStatus& map_status) {
    check(map_status(gqa_verify_preprocess(st.prep, st.count, layer.query_norm, layer.key_norm,
                                           stream, geo)),
          "Normalize and rotate grouped target Q/K");
    check(map_status(gqa_verify_append(st.app, st.count, stream)),
          "Append grouped target MXFP8 KV");
    read();
    check(map_status(gqa_verify_postgate(st.gate, st.count, stream, geo)),
          "Gate grouped target attention");
}

GqaGeometry geometry_for(const VerificationRow& r, int ci) {
    const int kv = r.request->caches[ci].kv_heads;
    return {gqa_query_heads(kv), kv};
}

struct LongSeq {
    int indices[gqa_decode::long_rows]{};
    int count = 0;
};

using LongSeqs = std::array<LongSeq, gqa_decode::long_requests>;

int collect_long_seqs(const VerificationRow* rows, int n, LongSeqs& seqs) {
    int sc = 0;
    int pfirst = 0;
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[i];
        if (r.binding != nullptr)
            return 0;
        if (r.first) {
            if (i != 0 && !rows[i - 1].first)
                pfirst = sc;
            if (sc >= gqa_decode::long_requests ||
                std::any_of(seqs.begin(), seqs.begin() + sc, [&](const LongSeq& s) {
                    return rows[s.indices[0]].request->pages.device_pages ==
                           r.request->pages.device_pages;
                }))
                return 0;
            seqs[sc].indices[seqs[sc].count++] = i;
            ++sc;
            continue;
        }
        int lane = pfirst;
        while (lane < sc && rows[seqs[lane].indices[0]].request != r.request)
            ++lane;
        if (lane == sc)
            return 0;
        auto& s = seqs[lane];
        if (s.count == gqa_decode::long_rows || r.position != rows[s.indices[0]].position + s.count)
            return 0;
        s.indices[s.count++] = i;
    }
    return sc;
}

constexpr int rank_batch_min_pos = gqa_decode::long_min_position;
}

bool try_gqa_verify_batch(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, cudaStream_t stream, bool short_split) {
    const auto [count, ci] = range;
    if (count < (short_split ? 1 : 2) || count > max_wide_mtp_rows)
        return false;
    VerifyGqaStage<max_wide_mtp_rows> st;
    std::array<PagedDecodeLane, max_wide_mtp_rows> reads;
    for (int i = 0; i < count; ++i) {
        const auto& r = rows[i];
        if (short_split ? !short_split_verify_position(r)
                        : !target_split_position(r.position, text_attention_max_tokens))
            return false;
        reads[i] = verify_read_lane(r, ci);
        if (short_split &&
            (!gqa_decode::readable(reads[i]) || !gqa_decode::valid_buffers(reads[i].buffers) ||
             !gqa_decode::tensor_aligned(reads[i])))
            return false;
        st.push(r, ci);
    }
    run_verify_gqa_stage(
        layer, st, geometry_for(rows[0], ci), stream,
        [&] {
            for (int f = 0; f < count; f += target_split_eager_max_rows) {
                const int sz = std::min(target_split_eager_max_rows, count - f);
                check(short_split ? target_short_split_gqa(reads.data() + f, sz, stream)
                                  : target_split_gqa(reads.data() + f, sz,
                                                     text_attention_max_tokens, stream),
                      "Read grouped target MXFP8 attention");
            }
        },
        [](cudaError_t s) { return s; });
    return true;
}

bool try_gqa_verify_short(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, cudaStream_t stream, bool share_kv) {
    const auto [count, ci] = range;
    if (count <= 1 || count > target_split_eager_max_rows || (rows[0].binding != nullptr))
        return false;
    const int kv = rows[0].request->caches[ci].kv_heads;
    std::array<PagedDecodeLane, target_split_eager_max_rows> reads;
    std::array<const void*, target_split_eager_max_rows> reqs{};
    for (int i = 0; i < count; ++i) {
        const auto& r = rows[i];
        if (r.constrained || (r.binding != nullptr) || r.request->caches[ci].kv_heads != kv)
            return false;
        reads[i] = verify_read_lane(r, ci);
        reqs[i] = r.request;
    }
    if (!short_verify_supported(reads.data(), count))
        return false;
    VerifyGqaStage<verification_packet_rows> st;
    for (int i = 0; i < count; ++i)
        st.push(rows[i], ci);
    run_verify_gqa_stage(
        layer, st, {gqa_query_heads(kv), kv}, stream,
        [&] {
            check(share_kv ? short_verify_gqa_shared(reads.data(), reqs.data(), count, stream)
                           : short_verify_gqa(reads.data(), count, stream),
                  "Read grouped target MXFP8 attention");
        },
        [](cudaError_t s) { return s; });
    return true;
}

int plan_gqa_verify_long(const VerificationRow* rows, GqaVerifyRowsRange range,
                         gqa_decode::LongBatch& read, GqaVerifySelection& sel) {
    using namespace gqa_decode;
    const auto [count, ci] = range;
    static_assert(max_wide_mtp_rows == long_requests * long_rows);
    if (count < 1 || count > max_wide_mtp_rows)
        return 0;
    LongSeqs seqs;
    const int sc = collect_long_seqs(rows, count, seqs);
    const bool rank_batch =
        count == wide_mtp_rows && sc == wide_mtp_lanes &&
        std::all_of(seqs.begin(), seqs.begin() + sc, [&](const LongSeq& s) {
            const auto& f = rows[s.indices[0]];
            return s.count == long_rows && f.position >= rank_batch_min_pos &&
                   supports_eager_wide_split(rows[s.indices[long_rows - 1]].position) &&
                   f.request->caches[ci].kv_heads == gqa_rank_geometry.kv_heads;
        });
    const int min_pos = rank_batch ? rank_batch_min_pos : long_min_position;
    int reqs = 0;
    int sel_cnt = 0;
    for (int l = 0; l < sc; ++l) {
        const auto& s = seqs[l];
        int b = 0;
        while (b < s.count && rows[s.indices[b]].position < min_pos)
            ++b;
        if (b == s.count)
            continue;
        const auto& seed = rows[s.indices[b]];
        auto& req = read.requests[reqs];
        req.cache = seed.request->caches[ci];
        req.pages = seed.request->pages;
        req.first = seed.position;
        req.count = s.count - b;
        bool ok = true;
        for (int d = 0; d < req.count; ++d) {
            const auto& r = rows[s.indices[b + d]];
            req.rows[d] = paged_gqa_buffers(*r.work);
            const auto in = long_request_lane(req, d);
            ok &= !r.constrained && readable(in) && tensor_aligned(in) && valid_buffers(in.buffers);
        }
        if (!ok)
            continue;
        ++reqs;
        for (int i = b; i < s.count; ++i)
            sel[s.indices[i]] = true;
        sel_cnt += req.count;
    }
    return rank_batch && sel_cnt != count ? 0 : reqs;
}

bool try_gqa_verify_long(const GqaLayer& layer, const VerificationRow* rows, int count, int ci,
                         cudaStream_t stream, GqaVerifyRemainder remainder) {
    using namespace gqa_decode;
    LongBatch read;
    GqaVerifySelection sel{};
    const int reqs = plan_gqa_verify_long(rows, {count, ci}, read, sel);
    if (reqs == 0)
        return false;
    check(cudaPeekAtLastError(), "Prepare long grouped target attention");
    if (std::count(sel.begin(), sel.begin() + count, true) != count)
        remainder.attend(remainder.context, sel);
    VerifyGqaStage<max_wide_mtp_rows> st;
    for (int i = 0; i < count; ++i)
        if (sel[i])
            st.push(rows[i], ci);
    run_verify_gqa_stage(
        layer, st, geometry_for(rows[0], ci), stream,
        [&] {
            if (const auto s = launch_long_decode(read, reqs, stream)) {
                check(*s, "Read long grouped target MXFP8 attention");
                return;
            }
            std::array<PagedDecodeLane, verification_packet_rows> fb;
            for (int f = 0; f < count; f += verification_packet_rows) {
                int sz = 0;
                for (int i = f; i < std::min(f + verification_packet_rows, count); ++i)
                    if (sel[i])
                        fb[sz++] = verify_read_lane(rows[i], ci);
                if (sz != 0)
                    check(long_decode_status(
                              target_split_gqa(fb.data(), sz, text_attention_max_tokens, stream)),
                          "Read grouped target MXFP8 attention");
            }
        },
        long_decode_status);
    return true;
}
}
