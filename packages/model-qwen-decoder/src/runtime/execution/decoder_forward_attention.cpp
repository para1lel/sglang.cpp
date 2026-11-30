#include "sglang/runtime/execution/decoder_forward_layers.h"
#include "sglang/runtime/execution/tp_verify_graph.h"
#include <algorithm>
#include <bitset>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace sglang::decoder::tp_verify_graph {
bool short_split_readable(const DeviceBinding& staging, const std::array<int, max_rows>& rows,
                          int count) {
    for (int index = 0; index < count; ++index) {
        const int row = rows[index];
        for (const auto& layer : staging.gqa) {
            const auto& read = layer.reads[row];
            if (!gqa_geometry_matches(gqa_rank_geometry, read.cache) ||
                !gqa_decode::readable(read) || !gqa_decode::tensor_aligned(read)) {
                return false;
            }
        }
    }
    return true;
}

bool run_gdn(cudaStream_t stream, int layer, TextGdnWeights weights) {
    auto* live = binding(stream);
    if (live == nullptr)
        return false;
    ++live->gdn_calls;
    check(gdn_replay_ssm::launch(true, live->device->gdn[layer], live->lanes, live->depth, weights,
                                 stream),
          "Capture bound GDN history");
    return true;
}

void attend_gqa(HostBinding& live, const GqaLayer& layer, const VerificationRow* packet,
                int cache_index, GqaGeometry geometry) {
    GqaVerifyRows<GqaVerifyPreprocessRow, max_wide_mtp_rows> prep{};
    GqaVerifyRows<GqaVerifyAppendRow, max_wide_mtp_rows> append_rows{};
    GqaVerifyRows<GqaVerifyGateRow, max_wide_mtp_rows> gate{};
    for (int row = 0; row < live.rows; ++row) {
        const auto& work = *packet[row].work;
        prep.rows[row] = {work.q_gate, work.keys, work.rope_queries, work.rope_keys, 0};
        append_rows.rows[row].keys = work.rope_keys;
        append_rows.rows[row].values = work.values;
        gate.rows[row] = {work.q_gate, work.attention};
    }
    const auto* cache = &live.device->gqa[cache_index];
    ++live.gqa_calls;
    check(gqa_verify_preprocess_bound(prep, live.rows, live.device->rotary, geometry,
                                      layer.query_norm, layer.key_norm, live.stream),
          "Capture bound rotary");
    check(gqa_verify_append_bound(append_rows, cache->reads, live.rows, geometry.kv_heads,
                                  live.stream),
          "Capture bound KV append");
    if (live.short_count != 0) {
        check(read(cache, live.short_rows, live.short_count, geometry.query_heads, live.stream),
              "Capture bound short verifier attention");
    }
    for (int offset = 0; offset < live.short_split_count; offset += verification_packet_rows) {
        std::array<BoundPagedDecodeLane, verification_packet_rows> reads{};
        const int count = std::min(verification_packet_rows, live.short_split_count - offset);
        for (int index = 0; index < count; ++index) {
            const int row = live.short_split_rows[offset + index];
            const auto& state = cache->reads[row];
            reads[index] = {
                &state.cache,
                &state.pages,
                &state.position,
                nullptr,
                paged_gqa_buffers(*packet[row].work),
            };
        }
        check(target_short_split_gqa(reads.data(), count, geometry.kv_heads, live.stream),
              "Capture bound lower-span split attention");
    }
    for (int group = 0; group < live.split_groups; ++group) {
        const auto& split = live.splits[group];
        std::array<BoundPagedDecodeLane, verification_packet_rows> reads{};
        for (int index = 0; index < split.count; ++index) {
            const int row = live.split_rows[split.first + index];
            const auto& state = cache->reads[row];
            reads[index] = {
                &state.cache,
                &state.pages,
                &state.position,
                nullptr,
                paged_gqa_buffers(*packet[row].work),
            };
        }
        check(target_split_gqa_graph(reads.data(), split.count, split.variant, geometry.kv_heads,
                                     live.stream),
              "Capture bound split attention");
    }
    if (live.long_count != 0) {
        gqa_decode::BoundLongBatch batch{};
        for (int lane = 0; lane < live.long_count; ++lane) {
            batch.requests[lane] = &cache->long_reads[lane];
        }
        const auto status = gqa_decode::launch_long_decode(
            batch, live.long_count, geometry.kv_heads, live.long_shape, live.stream);
        check(status.value_or(cudaErrorNotSupported), "Capture bound long verifier attention");
    }
    check(gqa_verify_postgate(gate, live.rows, live.stream, geometry),
          "Capture bound attention gate");
}
}

namespace sglang::decoder::forward_detail {
namespace {
template <typename Lane, typename Function>
void each_lane(const LayerBatch<Lane>& batch, Function function) {
    for (int index = 0; index < batch.count; ++index) {
        function(batch.lanes[index], workspace(batch.lanes[index]));
    }
}

void project_gdn_gates(const GdnLayer& layer, const LayerBatch<VerificationRow>& batch) {
    if (!batch.target_tc || batch.count < 2 || layer.b.rows != batch.gdn_gate_heads() ||
        layer.a.rows != batch.gdn_gate_heads() || layer.b.columns != hidden_size ||
        layer.a.columns != hidden_size) {
        project_verification_bf16(layer.b, batch.lanes, batch.count, &Workspace::gdn_b,
                                  batch.stream);
        project_verification_bf16(layer.a, batch.lanes, batch.count, &Workspace::gdn_a,
                                  batch.stream);
        return;
    }
    std::array<VerifyGdnGateRow, max_wide_mtp_rows> gates{};
    const auto fill = [&](int first, int rows) {
        for (int index = 0; index < rows; ++index) {
            const auto& work = workspace(batch.lanes[first + index]);
            gates[index] = {work.normalized, work.gdn_b, work.gdn_a};
        }
        const auto gates_kernel =
            batch.tensor_parallel ? try_verify_bf16_gdn_gates_local : try_verify_bf16_gdn_gates;
        return gates_kernel(layer.b.values, layer.a.values, gates.data(), rows, batch.stream);
    };
    if (batch.count <= max_wide_mtp_rows) {
        if (const auto status = fill(0, batch.count)) {
            check(*status, "Run wide verification GDN gate projections");
            return;
        }
    }
    std::array<TextBf16Projection, text_fp8_max_batch> gate_b{};
    std::array<TextBf16Projection, text_fp8_max_batch> gate_a{};
    for (int first = 0, group = 0; first < batch.count; ++group) {
        const int rows = batch.projection_rows(group);
        if (const auto status = fill(first, rows)) {
            check(*status, "Run grouped BF16 verification GDN gate projections");
        } else {
            for (int index = 0; index < rows; ++index) {
                const auto& gate = gates[index];
                gate_b[index] = {gate.input, gate.output_b};
                gate_a[index] = {gate.input, gate.output_a};
            }
            check(text_bf16_gemm(layer.b.values, layer.b.rows, layer.b.columns, gate_b.data(), rows,
                                 batch.stream),
                  "Run batched BF16 GDN b projection");
            check(text_bf16_gemm(layer.a.values, layer.a.rows, layer.a.columns, gate_a.data(), rows,
                                 batch.stream),
                  "Run batched BF16 GDN a projection");
        }
        first += rows;
    }
}

bool full_gdn_graph_packet(const LayerBatch<VerificationRow>& batch) {
    if (batch.tensor_parallel || !batch.target_tc || batch.count < target_verify_max_rows ||
        batch.count >= verification_packet_rows || batch.count % target_verify_max_rows != 0 ||
        batch.lanes[0].binding == nullptr) {
        return false;
    }
    const auto* binding = batch.lanes[0].binding;
    const int first_lane = batch.lanes[0].binding_lane;
    const int lanes = batch.count / target_verify_max_rows;
    for (int index = 0; index < batch.count; ++index) {
        const auto& row = batch.lanes[index];
        const int depth = index / lanes;
        if (row.binding != binding || row.binding_row != depth || row.first != (depth == 0) ||
            row.binding_lane != first_lane + (index % lanes)) {
            return false;
        }
    }
    return true;
}

cudaGraphNode_t gdn_capture_tail(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* nodes = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    std::size_t count = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, &edges, &count),
          "Query verification graph dependencies");
    return status == cudaStreamCaptureStatusActive && count == 1 ? nodes[0] : nullptr;
}

void project_gdn_inputs(const GdnLayer& layer, const LayerBatch<VerificationRow>& batch) {
    auto* const normalized =
        full_gdn_graph_packet(batch) ? gdn_capture_tail(batch.stream) : nullptr;
    batch.project_group({{layer.qkv, &Workspace::gdn_qkv}, {layer.z, &Workspace::gdn_z}});
    auto* qkv = normalized != nullptr ? gdn_capture_tail(batch.stream) : nullptr;
    if (qkv == nullptr || qkv == normalized) {
        project_gdn_gates(layer, batch);
        return;
    }
    auto* ready = normalized;
    check(cudaStreamUpdateCaptureDependencies(batch.stream, &ready, nullptr, 1,
                                              cudaStreamSetCaptureDependencies),
          "Fork verification GDN input projections");
    project_gdn_gates(layer, batch);
    check(cudaStreamUpdateCaptureDependencies(batch.stream, &qkv, nullptr, 1,
                                              cudaStreamAddCaptureDependencies),
          "Join verification GDN input projections");
}

void run_gdn_verification(const GdnLayer& layer, const LayerBatch<VerificationRow>& batch,
                          int state_index) {
    const auto& first = batch.lanes[0];
    if (first.binding != nullptr) {
        int lanes = 0;
        int longest = 0;
        for (int index = 0; index < batch.count; ++index) {
            const auto& row = batch.lanes[index];
            lanes += static_cast<int>(row.first);
            longest = std::max(longest, row.binding_row + 1);
        }
        check(gdn_replay_ssm::launch(batch.tensor_parallel,
                                     first.binding->gdn[state_index] + first.binding_lane, lanes,
                                     longest, layer.recurrent, batch.stream),
              "Advance bound verification GDN history");
        return;
    }
    if (tp_verify_graph::run_gdn(batch.stream, state_index, layer.recurrent))
        return;
    if (batch.count == first.verification->pending_rows()) {
        check(gdn_replay_ssm::launch(batch.tensor_parallel,
                                     first.verification->gdn_lane(state_index), layer.recurrent,
                                     batch.stream),
              "Advance verification GDN history");
        return;
    }

    gdn_replay_ssm::Lanes jobs{};
    int count = 0;
    int rows = 0;
    const auto submit = [&] {
        check(gdn_replay_ssm::launch(batch.tensor_parallel, jobs, count, rows, layer.recurrent,
                                     batch.stream),
              "Advance packed verification GDN history");
        count = 0;
        rows = 0;
    };
    for (int index = 0; index < batch.count; ++index) {
        const auto& row = batch.lanes[index];
        if (!row.first)
            continue;
        const auto job = row.verification->gdn_lane(state_index);
        jobs.lanes[count++] = job;
        rows = std::max(rows, job.rows);
        if (count == gdn_replay_ssm::max_packed_lanes)
            submit();
    }
    if (count != 0)
        submit();
}

template <typename Position>
cudaError_t read_gqa(Workspace& work, Mxfp8PageTable pages, Mxfp8KvCache cache, Position position,
                     TextGdnMode mode, bool narrow_gqa, ExactGqaWorkspace singleton_scores,
                     bool vector, cudaStream_t stream) {
    const int capacity = pages.page_count * mxfp8_page_size;
    const auto scores = work.gqa_scores(capacity);
    const GqaGeometry geometry{gqa_query_heads(cache.kv_heads), cache.kv_heads};
    if constexpr (std::is_same_v<Position, int>) {
        if (singleton_scores.scores) {
            return exact_decode_gqa_attention(cache, pages, position, work.rope_queries,
                                              work.attention, singleton_scores, stream, 0,
                                              mode == TextGdnMode::prefill);
        }
        if (mode == TextGdnMode::prefill && vector) {
            const auto status = try_chunked_ordered_gqa(cache, pages, position, work.rope_queries,
                                                        work.attention, scores, stream);
            if (status)
                return *status;
        }
        if (mode == TextGdnMode::prefill || position >= scores.capacity) {
            return mxfp8_gqa_attention(cache, pages, position + 1, position, 1, work.rope_queries,
                                       work.attention, stream, geometry);
        }
        if (vector) {
            return vector_decode_gqa_attention(cache, pages, position, work.rope_queries,
                                               work.attention, scores, stream);
        }
    } else {
        if (capacity > scores.capacity) {
            return decode_gqa_attention(cache, pages, position, work.rope_queries, work.attention,
                                        stream);
        }
    }
    return exact_decode_gqa_attention(cache, pages, position, work.rope_queries, work.attention,
                                      scores, stream, narrow_gqa ? vocab_size * sizeof(Bf16) : 0);
}

template <typename Position>
void append_gqa(const GqaLayer& layer, Workspace& work, Mxfp8PageTable pages, Mxfp8KvCache cache,
                Position position, cudaStream_t stream, const MropePosition* mrope,
                Position rotary_position, GqaGeometry geometry) {
    if constexpr (std::is_same_v<Position, int>) {
        const auto status =
            mrope ? mrope_gqa_preprocess(mrope, 1, work.q_gate, work.keys, layer.query_norm,
                                         layer.key_norm, work.rope_queries, work.rope_keys, stream,
                                         geometry)
                  : text_gqa_preprocess(rotary_position < 0 ? position : rotary_position, 1,
                                        work.q_gate, work.keys, layer.query_norm, layer.key_norm,
                                        work.rope_queries, work.rope_keys, stream, geometry);
        check(status, "Normalize and rotate Q/K");
        check(mxfp8_kv_append(cache, pages, position, 1, work.rope_keys, work.values, stream,
                              geometry),
              "Append MXFP8 KV");
    } else {
        check(decode_gqa_preprocess(rotary_position, work.q_gate, work.keys, layer.query_norm,
                                    layer.key_norm, work.rope_queries, work.rope_keys, stream,
                                    geometry),
              "Normalize and rotate decode Q/K");
        check(decode_kv_append(cache, pages, position, work.rope_keys, work.values, stream),
              "Append decode MXFP8 KV");
    }
}

void gate_gqa(Workspace const& work, cudaStream_t stream, GqaGeometry geometry) {
    check(text_gqa_postgate(1, work.q_gate, work.attention, work.attention, stream, geometry),
          "Gate grouped-query attention");
}

cudaError_t read_bound_gqa(const BoundPagedDecodeLane& read, bool vector, int narrow_bytes,
                           cudaStream_t stream) {
    if (vector) {
        return vector_decode_gqa_attention(read.cache, read.pages, read.position,
                                           read.buffers.queries, read.buffers.output, read.scores,
                                           stream);
    }
    return exact_decode_gqa_attention(read.cache, read.pages, read.position, read.buffers.queries,
                                      read.buffers.output, read.scores, stream, narrow_bytes);
}

void attend_bound_gqa(const GqaLayer& layer, const LayerBatch<BatchGraphLane>& batch,
                      int cache_index) {
    const auto geometry = batch.gqa_geometry();
    auto* tp = tp_verify_graph::binding(batch.stream);
    if (tp != nullptr)
        ++tp->gqa_calls;
    const auto* live = batch.lanes[0].batch;
    GqaVerifyRows<GqaVerifyPreprocessRow, max_wide_mtp_rows> preprocess{};
    GqaVerifyRows<GqaVerifyAppendRow, max_wide_mtp_rows> append{};
    GqaVerifyRows<GqaVerifyGateRow, max_wide_mtp_rows> gate{};
    std::array<BoundPagedDecodeLane, decoder_batch_max_lanes> reads{};
    for (int index = 0; index < batch.count; ++index) {
        const auto& lane = batch.lanes[index];
        const auto* binding = lane.binding;
        const auto* cache = &binding->caches[cache_index];
        const auto* position = &binding->position;
        const auto& work = workspace(lane);
        if (live != nullptr) {
            preprocess.rows[index] = {work.q_gate, work.keys, work.rope_queries, work.rope_keys, 0};
            append.rows[index].keys = work.rope_keys;
            append.rows[index].values = work.values;
        } else {
            check(decode_gqa_preprocess(&binding->rotary_position, work.q_gate, work.keys,
                                        layer.query_norm, layer.key_norm, work.rope_queries,
                                        work.rope_keys, batch.stream, geometry),
                  "Normalize and rotate bound Q/K");
            check(decode_kv_append(cache, &binding->pages, position, work.rope_keys, work.values,
                                   batch.stream),
                  "Append bound decode MXFP8 KV");
        }
        reads[index] = {
            cache, &binding->pages, position, &binding->scores, paged_gqa_buffers(work),
        };
        gate.rows[index] = {work.q_gate, work.attention};
    }
    if (live != nullptr) {
        check(gqa_verify_preprocess_bound(preprocess, batch.count, live->rotary, geometry,
                                          layer.query_norm, layer.key_norm, batch.stream),
              "Normalize and rotate bound decode Q/K");
        check(gqa_verify_append_bound(append, live->reads[cache_index], batch.count,
                                      geometry.kv_heads, batch.stream),
              "Append packed decode MXFP8 KV");
    }

    std::array<BoundPagedDecodeLane, target_split_eager_max_rows> split{};
    std::array<BoundPagedDecodeLane, paged_decode_lanes> paged{};
    int split_count = 0;
    int paged_count = 0;
    const auto flush_split = [&] {
        if (split_count) {
            check(target_split_gqa_graph(split.data(), split_count,
                                         gqa_decode::SplitVariant::multi_stage, geometry.kv_heads,
                                         batch.stream),
                  "Read bound split decode attention");
            split_count = 0;
        }
    };
    for (int index = 0; index < batch.count; ++index) {
        auto attention = batch.lanes[index].attention;
        if (tp != nullptr) {
            const auto mask = std::uint32_t{1} << static_cast<unsigned int>(index);
            attention = (tp->decode_split & mask) != 0 ? BatchGraphAttention::split
                                                       : BatchGraphAttention::direct;
        }
        const auto& read = reads[index];
        switch (attention) {
        case BatchGraphAttention::split:
            split[split_count++] = read;
            if (split_count == target_split_eager_max_rows)
                flush_split();
            break;
        case BatchGraphAttention::paged:
            paged[paged_count++] = read;
            break;
        case BatchGraphAttention::direct:
            check(read_bound_gqa(read, batch.vector_attention,
                                 batch.single_decode() && !batch.ordered_attention
                                     ? vocab_size * sizeof(Bf16)
                                     : 0,
                                 batch.stream),
                  "Read bound direct decode attention");
            break;
        }
    }
    flush_split();
    if (paged_count != 0) {
        check(paged_decode_gqa(paged.data(), paged_count, batch.stream),
              "Read bound paged decode attention");
    }
    check(gqa_verify_postgate(gate, batch.count, batch.stream, geometry),
          "Gate bound decode attention");
}

using ShortVerifyRows = std::bitset<verification_packet_rows>;
ShortVerifyRows shared_short_rows(const VerificationRow* rows, int count, bool bound,
                                  int split_end = 0) {
    const auto eligible = [bound, split_end](const VerificationRow& row) {
        return bound ? row.graph_attention == VerificationAttention::direct
                     : row.position < target_split_first_position && !row.constrained &&
                           !short_split_verify_position(row, split_end);
    };
    ShortVerifyRows selected;
    for (int index = 0; index < count; ++index) {
        const auto& row = rows[index];
        if (!eligible(row))
            continue;
        for (int previous = 0; previous < index; ++previous) {
            const auto& other = rows[previous];
            if (eligible(other) && other.request == row.request && other.position < row.position) {
                selected.set(static_cast<std::size_t>(previous));
                selected.set(static_cast<std::size_t>(index));
            }
        }
    }
    return selected;
}

void read_bound_long_verification(const LayerBatch<VerificationRow>& batch, int cache_index,
                                  const std::array<int, max_wide_mtp_lanes>& long_lanes) {
    const auto* binding = batch.lanes[0].binding;
    gqa_decode::BoundLongBatch reads{};
    int count = 0;
    int group = -1;
    gqa_decode::LongDecodeShape shape{};
    const auto flush = [&] {
        if (count == 0)
            return;
        const auto status = gqa_decode::launch_long_decode(
            reads, count, batch.gqa_geometry().kv_heads, shape, batch.stream);
        check(status.value_or(cudaErrorNotSupported), "Read bound long verification attention");
        count = 0;
    };
    for (const int index : long_lanes) {
        if (index == 0)
            continue;
        const auto& row = batch.lanes[index - 1];
        if (row.graph_long_group != group) {
            flush();
            group = row.graph_long_group;
            shape = row.graph_long_shape;
        }
        reads.requests[count++] = &binding->history[row.binding_lane][cache_index];
    }
    flush();
}

void read_bound_split_verification(std::span<const BoundPagedDecodeLane> split,
                                   const VerificationRow& first, const GqaGeometry& geometry,
                                   cudaStream_t stream) {
    if (split.empty()) {
        return;
    }
    const auto variant = first.graph_split;
    const int count = static_cast<int>(split.size());
    const int group =
        variant == gqa_decode::SplitVariant::multi_stage ? target_verify_max_rows : count;
    for (int index = 0; index < count; index += group) {
        check(target_split_gqa_graph(split.data() + index, std::min(group, count - index), variant,
                                     geometry.kv_heads, stream),
              "Read bound split attention");
    }
}

void attend_verify_gqa(const GqaLayer& layer, const LayerBatch<VerificationRow>& batch,
                       int cache_index) {
    const auto& first = batch.lanes[0];
    const auto* live = first.binding->reads[cache_index] + first.binding_index;
    const auto geometry = batch.gqa_geometry();
    GqaVerifyRows<GqaVerifyPreprocessRow, max_wide_mtp_rows> preprocess{};
    GqaVerifyRows<GqaVerifyAppendRow, max_wide_mtp_rows> append{};
    GqaVerifyRows<GqaVerifyGateRow, max_wide_mtp_rows> gate{};
    for (int index = 0; index < batch.count; ++index) {
        auto const& work = workspace(batch.lanes[index]);
        preprocess.rows[index] = {work.q_gate, work.keys, work.rope_queries, work.rope_keys, 0};
        append.rows[index].keys = work.rope_keys;
        append.rows[index].values = work.values;
        gate.rows[index] = {work.q_gate, work.attention};
    }
    check(gqa_verify_preprocess_bound(preprocess, batch.count,
                                      first.binding->rotary + first.binding_index, geometry,
                                      layer.query_norm, layer.key_norm, batch.stream),
          "Normalize and rotate bound verification Q/K");
    check(gqa_verify_append_bound(append, live, batch.count, geometry.kv_heads, batch.stream),
          "Append bound verification MXFP8 KV");
    std::array<int, max_wide_mtp_lanes> long_lanes{};
    const bool share_short = !batch.tensor_parallel && batch.ordered_attention &&
                             batch.vector_attention &&
                             batch.target_split_end == text_attention_max_tokens;
    for (int offset = 0; offset < batch.count;) {
        const int width = batch.verification_packet(offset).count;
        std::array<BoundPagedDecodeLane, verification_packet_rows> split{};
        int split_count = 0;
        std::array<BoundPagedDecodeLane, verification_packet_rows> short_split{};
        int short_split_count = 0;
        std::array<int, verification_packet_rows> short_indices{};
        std::array<const void*, verification_packet_rows> short_requests{};
        int short_count = 0;
        const int end = offset + width;
        const auto shared =
            share_short ? shared_short_rows(batch.lanes + offset, width, true) : ShortVerifyRows{};
        for (int index = offset; index < end; ++index) {
            const auto& row = batch.lanes[index];
            if (row.graph_attention == VerificationAttention::long_context) {
                long_lanes[row.binding_lane] = index + 1;
                continue;
            }
            if (shared.test(static_cast<std::size_t>(index - offset))) {
                short_indices[short_count] = index;
                short_requests[short_count++] = row.request;
                continue;
            }
            const BoundPagedDecodeLane read{
                &live[index].cache,           &live[index].pages,
                &live[index].position,        &row.binding->scores[row.binding_index],
                paged_gqa_buffers(*row.work),
            };
            if (row.graph_attention == VerificationAttention::split) {
                split[split_count++] = read;
            } else if (row.graph_attention == VerificationAttention::short_split) {
                short_split[short_split_count++] = read;
            } else {
                check(read_bound_gqa(read, batch.vector_attention, 0, batch.stream),
                      "Read bound verification MXFP8 attention");
            }
        }
        if (short_count != 0) {
            check(short_verify_gqa_shared(live, short_indices.data(), short_requests.data(),
                                          short_count, geometry, batch.stream),
                  "Read shared bound target MXFP8 attention");
        }
        if (short_split_count != 0) {
            check(target_short_split_gqa(short_split.data(), short_split_count, geometry.kv_heads,
                                         batch.stream),
                  "Read bound lower-span split attention");
        }
        const auto requests = std::span(split.data(), static_cast<std::size_t>(split_count));
        read_bound_split_verification(requests, batch.lanes[offset], geometry, batch.stream);
        offset = end;
    }
    read_bound_long_verification(batch, cache_index, long_lanes);
    check(gqa_verify_postgate(gate, batch.count, batch.stream, geometry),
          "Gate bound grouped-query attention");
}

template <typename Lane>
void prepare_eager_gqa(const GqaLayer& layer, const LayerBatch<Lane>& batch, const Lane& lane,
                       Workspace& work, Mxfp8KvCache cache) {
    const auto& request = *lane.request;
    const auto geometry = batch.gqa_geometry();
    const MropePosition* mrope = nullptr;
    if constexpr (std::is_same_v<Lane, ForwardLane>) {
        mrope = lane.mrope;
        if (lane.mode == TextGdnMode::prefill && lane.position < request.cached_gqa_tokens) {
            const int position = lane.rotary_position < 0 ? lane.position : lane.rotary_position;
            check(prefill_gqa_queries(position, mrope, 1, work.q_gate, layer.query_norm,
                                      work.rope_queries, batch.stream, geometry),
                  "Normalize cached prefill Q");
            return;
        }
    }
    append_gqa(layer, work, request.pages, cache, lane.position, batch.stream, mrope,
               lane.rotary_position, geometry);
}

template <typename Lane>
void read_direct_eager_gqa(const LayerBatch<Lane>& batch, const Lane& lane, Workspace& work,
                           Mxfp8KvCache cache) {
    const bool narrow_gqa = [&] {
        if constexpr (std::is_same_v<Lane, VerificationRow>) {
            return false;
        } else {
            return lane.narrow_gqa && !batch.ordered_attention;
        }
    }();
    const auto singleton_scores = [&] {
        if constexpr (std::is_same_v<Lane, ForwardLane>) {
            return lane.singleton_scores;
        } else {
            return ExactGqaWorkspace{};
        }
    }();
    check(read_gqa(work, lane.request->pages, cache, lane.position, lane.mode, narrow_gqa,
                   singleton_scores, batch.vector_attention, batch.stream),
          "Read causal MXFP8 attention");
    gate_gqa(work, batch.stream, batch.gqa_geometry());
}

template <typename Lane>
std::optional<PagedDecodeLane> eager_paged_read(const LayerBatch<Lane>& batch, const Lane& lane,
                                                Workspace& work, Mxfp8KvCache cache) {
    if constexpr (std::is_same_v<Lane, ForwardLane>) {
        if (!batch.ordered_attention && lane.mode == TextGdnMode::decode && batch.count > 1 &&
            batch.count <= paged_decode_lanes && paged_decode_position(lane.position)) {
            return PagedDecodeLane{
                cache,
                lane.request->pages,
                lane.position,
                paged_gqa_buffers(work),
            };
        }
    }
    return std::nullopt;
}

template <typename Lane>
std::optional<PagedDecodeLane> eager_split_read(const LayerBatch<Lane>& batch, const Lane& lane,
                                                Workspace& work, Mxfp8KvCache cache) {
    if constexpr (std::is_same_v<decltype(lane.position), int>) {
        if (batch.target_split_end != 0 && batch.vector_attention &&
            lane.mode == TextGdnMode::decode &&
            target_split_position(lane.position, batch.target_split_end)) {
            return PagedDecodeLane{
                cache,
                lane.request->pages,
                lane.position,
                paged_gqa_buffers(work),
            };
        }
    }
    return std::nullopt;
}

std::optional<PagedDecodeLane> eager_short_split_read(const LayerBatch<VerificationRow>& batch,
                                                      const VerificationRow& lane,
                                                      const Workspace& work, Mxfp8KvCache cache) {
    if (!batch.vector_attention || !short_split_verify_position(lane, batch.target_split_end)) {
        return std::nullopt;
    }
    const PagedDecodeLane read{cache, lane.request->pages, lane.position, paged_gqa_buffers(work)};
    if (!gqa_decode::readable(read) || !gqa_decode::valid_buffers(read.buffers) ||
        !gqa_decode::tensor_aligned(read)) {
        return std::nullopt;
    }
    return read;
}

template <int Capacity> struct EagerGqaReads {
    std::array<PagedDecodeLane, Capacity> reads{};
    std::array<Workspace*, Capacity> pending{};
    int count = 0;
    bool enqueue(const PagedDecodeLane& read, Workspace& work) {
        reads[count] = read;
        pending[count++] = &work;
        return count == Capacity;
    }

    void enqueue_and_flush(const PagedDecodeLane& read, Workspace& work, const auto& flush) {
        if (enqueue(read, work)) {
            flush();
        }
    }

    template <typename Lane, typename Read>
    void flush(const LayerBatch<Lane>& batch, const Read& read, const char* operation) {
        if (count == 0) {
            return;
        }
        check(read(reads.data(), count), operation);
        for (int index = 0; index < count; ++index) {
            gate_gqa(*pending[index], batch.stream, batch.gqa_geometry());
        }
        count = 0;
    }
};

template <typename Lane>
void attend_eager_gqa(const GqaLayer& layer, const LayerBatch<Lane>& batch, int cache_index,
                      const ShortVerifyRows& skip = ShortVerifyRows{}) {
    EagerGqaReads<decoder_batch_max_lanes> paged;
    EagerGqaReads<target_split_eager_max_rows> split;
    EagerGqaReads<verification_packet_rows> lower;
    const bool grouped =
        std::is_same_v<Lane, VerificationRow> && batch.grouped_target_attention && batch.count > 1;
    const auto flush_split = [&] {
        split.flush(
            batch,
            [&](const auto* reads, int count) {
                return target_split_gqa(reads, count, batch.target_split_end, batch.stream);
            },
            "Read grouped target MXFP8 attention");
    };
    const auto flush_lower = [&] {
        lower.flush(
            batch,
            [&](const auto* reads, int count) {
                return target_short_split_gqa(reads, count, batch.stream);
            },
            "Read lower-span split target attention");
    };
    for (int row = 0; row < batch.count; ++row) {
        if (std::is_same_v<Lane, VerificationRow> && skip.test(static_cast<std::size_t>(row))) {
            continue;
        }
        const auto& lane = batch.lanes[row];
        auto& work = workspace(lane);
        const auto& request = *lane.request;
        const auto cache = request.caches[cache_index];
        prepare_eager_gqa(layer, batch, lane, work, cache);
        if constexpr (std::is_same_v<Lane, VerificationRow>) {
            if (const auto read = eager_short_split_read(batch, lane, work, cache)) {
                lower.enqueue_and_flush(*read, work, flush_lower);
                continue;
            }
        }
        if (const auto read = eager_paged_read(batch, lane, work, cache)) {
            paged.enqueue(*read, work);
            continue;
        }
        if (const auto read = eager_split_read(batch, lane, work, cache)) {
            if (grouped) {
                split.enqueue_and_flush(*read, work, flush_split);
                continue;
            }
            check(target_split_gqa(*read, batch.stream, batch.target_split_end),
                  "Read split target MXFP8 attention");
            gate_gqa(work, batch.stream, batch.gqa_geometry());
            continue;
        }
        read_direct_eager_gqa(batch, lane, work, cache);
    }
    flush_split();
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        flush_lower();
    }
    paged.flush(
        batch,
        [&](const auto* reads, int count) { return paged_decode_gqa(reads, count, batch.stream); },
        "Read paged MXFP8 attention");
}

ShortVerifyRows attend_shared_short(const GqaLayer& layer,
                                    const LayerBatch<VerificationRow>& packet, int cache_index) {
    if (packet.tensor_parallel || !packet.ordered_attention || !packet.vector_attention)
        return {};
    const auto selected =
        shared_short_rows(packet.lanes, packet.count, false, packet.target_split_end);
    if (selected.none())
        return {};
    std::array<VerificationRow, verification_packet_rows> rows;
    int count = 0;
    for (int index = 0; index < packet.count; ++index) {
        if (selected.test(static_cast<std::size_t>(index)))
            rows[count++] = packet.lanes[index];
    }
    return try_gqa_verify_short(layer, rows.data(), {count, cache_index}, true, packet.stream, true)
               ? selected
               : ShortVerifyRows{};
}

void attend_eager_verification_packet(const GqaLayer& layer,
                                      const LayerBatch<VerificationRow>& packet, int cache_index) {
    const bool lower = packet.vector_attention &&
                       std::any_of(packet.lanes, packet.lanes + packet.count, [&](const auto& row) {
                           return short_split_verify_position(row, packet.target_split_end);
                       });
    const GqaVerifyRowsRange range{packet.count, cache_index};
    if (lower && try_gqa_verify_batch(layer, packet.lanes, range, true, packet.target_split_end,
                                      packet.stream, true)) {
        return;
    }
    if (!lower && packet.tensor_parallel &&
        try_gqa_verify_short(layer, packet.lanes, range, packet.vector_attention, packet.stream)) {
        return;
    }
    if (lower || !try_gqa_verify_batch(layer, packet.lanes, range, packet.vector_attention,
                                       packet.target_split_end, packet.stream)) {
        attend_eager_gqa(layer, packet, cache_index,
                         attend_shared_short(layer, packet, cache_index));
    }
}

void attend_eager_verification(const GqaLayer& layer, const LayerBatch<VerificationRow>& batch,
                               int cache_index) {
    if (auto* live = tp_verify_graph::binding(batch.stream)) {
        tp_verify_graph::attend_gqa(*live, layer, batch.lanes, cache_index, batch.gqa_geometry());
        return;
    }
    const auto remainder = [&](const GqaVerifySelection& selected) {
        std::array<VerificationRow, verification_packet_rows> rows;
        for (int first = 0; first < batch.count;) {
            auto packet = batch.verification_packet(first);
            const int width = packet.count;
            packet.lanes = rows.data();
            packet.count = 0;
            for (int index = first; index < first + width; ++index) {
                if (!selected[index])
                    rows[packet.count++] = batch.lanes[index];
            }
            if (packet.count != 0) {
                attend_eager_verification_packet(layer, packet, cache_index);
            }
            first += width;
        }
    };
    const GqaVerifyRemainder pending{
        &remainder,
        [](const void* context, const GqaVerifySelection& selected) {
            (*static_cast<const decltype(remainder)*>(context))(selected);
        },
    };
    if (try_gqa_verify_long(layer, batch.lanes, batch.count, cache_index, batch.vector_attention,
                            batch.target_split_end, batch.stream, pending))
        return;
    if (batch.packed_activation == nullptr) {
        attend_eager_verification_packet(layer, batch, cache_index);
        return;
    }
    for (int first = 0; first < batch.count;) {
        const auto packet = batch.verification_packet(first);
        attend_eager_verification_packet(layer, packet, cache_index);
        first += packet.count;
    }
}
}

template <typename Lane>
void run_gdn(const GdnLayer& layer, const LayerBatch<Lane>& batch, int state_index) {
    if constexpr (std::is_same_v<Lane, BatchGraphLane>) {
        if (auto* live = tp_verify_graph::binding(batch.stream))
            ++live->gdn_calls;
    }
    batch.quantize(&Workspace::normalized, hidden_size);
    batch.project_group({{layer.qkv, &Workspace::gdn_qkv}, {layer.z, &Workspace::gdn_z}});
    each_lane(batch, [&](const Lane& lane, Workspace& work) {
        const auto stream = batch.stream;
        if (batch.single_decode() && layer.b.rows == layer.a.rows &&
            layer.b.columns == layer.a.columns) {
            const auto gate_kernel =
                batch.tensor_parallel ? decode_bf16_gdn_gates_local : decode_bf16_gdn_gates;
            check(gate_kernel(layer.b.values, layer.a.values, work.normalized, layer.b.rows,
                              layer.b.columns, work.gdn_b, work.gdn_a, stream),
                  "Run decode Gated DeltaNet gate projections");
        } else {
            project(layer.b, work.normalized, work.gdn_b, stream);
            project(layer.a, work.normalized, work.gdn_a, stream);
        }
        if constexpr (!std::is_same_v<Lane, BatchGraphLane>) {
            if (lane.mode == TextGdnMode::prefill) {
                check(batch.tensor_parallel
                          ? text_gdn_forward_local(
                                1, lane.mode, work.gdn_qkv, work.gdn_z, work.gdn_b, work.gdn_a,
                                layer.recurrent, lane.request->states[state_index],
                                work.gdn_scratch, text_gdn_local_workspace_bytes(1), work.attention,
                                stream)
                          : text_gdn_forward(1, lane.mode, work.gdn_qkv, work.gdn_z, work.gdn_b,
                                             work.gdn_a, layer.recurrent,
                                             lane.request->states[state_index], work.gdn_scratch,
                                             text_gdn_workspace_bytes(1), work.attention, stream),
                      "Advance Gated DeltaNet state");
                return;
            }
        }
        const int qkv_width = batch.tensor_parallel ? GdnLocal::qkv_width : GdnFull::qkv_width;
        using ReplayState = gdn_replay_ssm::State;
        using ReplayBinding = std::pair<ReplayState, const ReplayState*>;
        const auto [state, bound] = [&] {
            if constexpr (std::is_same_v<Lane, BatchGraphLane>) {
                return ReplayBinding{{}, &lane.binding->gdn_replay[state_index]};
            } else {
                return ReplayBinding{lane.request->gdn_replay[state_index], nullptr};
            }
        }();
        const gdn_replay_ssm::Lane job{
            state,          {work.gdn_qkv, work.gdn_scratch, work.gdn_b, work.gdn_a},
            work.gdn_z,     work.gdn_scratch + qkv_width,
            work.attention, 1,
            true,
        };
        check(gdn_replay_ssm::launch(batch.tensor_parallel, job, layer.recurrent, stream, bound),
              "Advance decode GDN history");
    });
    batch.quantize(&Workspace::attention, batch.gdn_attention_width());
    batch.project(layer.output, &Workspace::projected_attention);
}

void run_gdn(const GdnLayer& layer, const LayerBatch<VerificationRow>& batch, int state_index) {
    if (!batch.fuse_verify_activation() && !batch.fuse_wide_verify_norm()) {
        batch.quantize(&Workspace::normalized, hidden_size);
    }
    project_gdn_inputs(layer, batch);
    run_gdn_verification(layer, batch, state_index);
    batch.quantize(&Workspace::attention, batch.gdn_attention_width());
    batch.project(layer.output, &Workspace::projected_attention);
}

template <typename Lane>
void run_gqa(const GqaLayer& layer, const LayerBatch<Lane>& batch, int cache_index) {
    if (!batch.fuse_verify_activation() && !batch.fuse_wide_verify_norm()) {
        batch.quantize(&Workspace::normalized, hidden_size);
    }
    const bool reuse = [&] {
        if constexpr (std::is_same_v<Lane, ForwardLane>) {
            return std::all_of(batch.lanes, batch.lanes + batch.count, [](const ForwardLane& lane) {
                return lane.mode == TextGdnMode::prefill &&
                       lane.position < lane.request->cached_gqa_tokens;
            });
        }
        return false;
    }();
    if (reuse) {
        batch.project(layer.q_gate, &Workspace::q_gate);
    } else if (!batch.tensor_core_lane(0) && batch.single_decode() &&
               layer.q_gate.columns == hidden_size && layer.key.columns == hidden_size &&
               layer.value.columns == hidden_size) {
        const auto& work = workspace(batch.lanes[0]);
        check(decode_fp8_qkv({work.activation.values, work.activation.scales},
                             decode_projection(layer.q_gate, work.q_gate),
                             decode_projection(layer.key, work.keys),
                             decode_projection(layer.value, work.values), hidden_size,
                             batch.stream),
              "Run decode QKV projections");
    } else {
        batch.project_group({
            {layer.q_gate, &Workspace::q_gate},
            {layer.key, &Workspace::keys},
            {layer.value, &Workspace::values},
        });
    }
    if constexpr (std::is_same_v<Lane, BatchGraphLane>) {
        attend_bound_gqa(layer, batch, cache_index);
    } else if constexpr (std::is_same_v<Lane, VerificationRow>) {
        if (batch.lanes[0].binding) {
            attend_verify_gqa(layer, batch, cache_index);
        } else {
            attend_eager_verification(layer, batch, cache_index);
        }
    } else {
        attend_eager_gqa(layer, batch, cache_index);
    }
    batch.quantize(&Workspace::attention, batch.gqa_attention_width());
    batch.project(layer.output, &Workspace::projected_attention);
}

template void run_gqa(const GqaLayer&, const LayerBatch<ForwardLane>&, int);
template void run_gdn(const GdnLayer&, const LayerBatch<ForwardLane>&, int);
template void run_gqa(const GqaLayer&, const LayerBatch<GraphLane>&, int);
template void run_gdn(const GdnLayer&, const LayerBatch<GraphLane>&, int);
template void run_gqa(const GqaLayer&, const LayerBatch<VerificationRow>&, int);
template void run_gqa(const GqaLayer&, const LayerBatch<BatchGraphLane>&, int);
template void run_gdn(const GdnLayer&, const LayerBatch<BatchGraphLane>&, int);
}
