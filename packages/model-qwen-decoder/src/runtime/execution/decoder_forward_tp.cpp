#include "sglang/decoder_internal.h"

#include "sglang/decoder_cuda.cuh"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/parallel/client.h"
#include "sglang/runtime/execution/tp_verify_graph.h"
#include "sglang/runtime/execution/decoder_forward_layers.h"
#include "sglang/runtime/execution/verification_row_copy.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <type_traits>

namespace sglang {
namespace {

using namespace decoder;
using namespace decoder::forward_detail;

struct TpOutputRows {
    std::array<Bf16*, tp_max_forward_lanes> attention{};
    std::array<Bf16*, tp_max_forward_lanes> hidden{};

    TpOutputRows(const TpPartials& partials, int count) {
        for (int index = 0; index < count; ++index) {
            const auto offset = static_cast<std::ptrdiff_t>(index) * hidden_size;
            attention[index] = partials.attention + offset;
            hidden[index] = partials.hidden + offset;
        }
    }
};

template <typename Lane>
LayerBatch<Lane> tp_build_batch(const Lane* lanes, int count, cudaStream_t lane_stream,
                                const CudaBackendPolicy& policy, const TpOutputRows& output,
                                bool tensor_parallel, std::uint8_t* packed_activation) {
    LayerBatch<Lane> batch{
        lanes,
        count,
        lane_stream,
        policy.ordered_attention,
        policy.tensor_core_decode,
        policy.vector_decode_attention,
        policy.grouped_target_attention,
        policy.target_split_end,
        packed_activation,
    };
    batch.attention_output = output.attention.data();
    batch.hidden_output = output.hidden.data();
    batch.tensor_parallel = tensor_parallel;
    return batch;
}

template <typename Rows = MnnvlRmsQuantizeRows>
Rows tp_mnnvl_rms_rows(const LayerBatch<VerificationRow>& batch) {
    Rows rows{};
    if constexpr (std::is_same_v<Rows, MnnvlRmsQuantizeRows>)
        rows.count = batch.count;
    for (int index = 0; index < batch.count; ++index) {
        const auto& work = workspace(batch.lanes[index]);
        const auto activation = batch.projection_activation(index, hidden_size);
        rows.entries[index] = {
            work.residual,
            work.normalized,
            {activation.values, activation.scales},
        };
    }
    return rows;
}

int capture_rows(const cudaStream_t streams[], int rows) {
    if (tp_verify_graph::binding(streams[0]) == nullptr) {
        return 0;
    }
    return tp_verify_graph::owns_collective(streams, rows) ? rows : -1;
}

struct TpReduceNorm {
    TensorParallel* group = nullptr;
    cudaStream_t streams[2]{};
    std::size_t count = 0;
    int capture = 0;
    bool fused = false;
    bool all_replicated = true;
    MnnvlRmsQuantizeRows rows[2]{};

    template <typename Lane>
    void prepare(const LayerBatch<Lane>& primary, const LayerBatch<Lane>& peer) {
        if constexpr (std::is_same_v<Lane, VerificationRow>) {
            fused = (primary.count == MnnvlRmsQuantizeRows::size ||
                     (primary.singleton_verify_activation && peer.singleton_verify_activation)) &&
                    primary.packs_projection_activation(hidden_size) &&
                    peer.packs_projection_activation(hidden_size);
            if (fused) {
                rows[0] = tp_mnnvl_rms_rows(primary);
                rows[1] = tp_mnnvl_rms_rows(peer);
            }
        }
    }

    bool operator()(Bf16* const buffers[], const Bf16* gain, const Bf16* peer_gain) {
        if (fused && (gain != nullptr)) {
            const Bf16* gains[] = {gain, peer_gain};
            fused = group->try_allreduce_rms_quantize(buffers, streams, rows, gains, capture,
                                                      tp_verify_graph::record_collective);
            if (fused) {
                all_replicated = false;
                return true;
            }
        }
        constexpr auto one_shot_count = static_cast<std::size_t>(tc_vocab_wide_rows) * hidden_size;
        constexpr auto two_shot_count = 2 * one_shot_count;
        const auto route = group->allreduce_bf16(buffers, streams, count, capture,
                                                 tp_verify_graph::record_collective);
        all_replicated &= (count == one_shot_count && route == TpAllReduceRoute::mnnvl_one_shot) ||
                          (count == two_shot_count && route == TpAllReduceRoute::mnnvl_two_shot);
        return false;
    }
};

template <int Width> struct TpWideReduceNorm {
    TensorParallel* group = nullptr;
    cudaStream_t streams[2]{};
    MnnvlWideRmsQuantizeRows<Width> rows[2];
    int capture = 0;
    bool fused = true;
    int fused_calls = 0;
    int ordinary_calls = 0;

    bool replicated() const {
        constexpr int reductions = 2 * layer_count;
        return (fused_calls == reductions - 1 && ordinary_calls == 1) ||
               (fused_calls == 0 && ordinary_calls == reductions);
    }

    bool operator()(Bf16* const buffers[], const Bf16* gain, const Bf16* peer_gain) {
        if (fused && (gain != nullptr)) {
            const Bf16* gains[] = {gain, peer_gain};
            fused = group->try_allreduce_rms_quantize_wide(buffers, streams, rows, gains, capture,
                                                           tp_verify_graph::record_collective);
            if (fused) {
                ++fused_calls;
                return true;
            }
        }
        const auto route = group->allreduce_bf16(buffers, streams, std::size_t{Width} * hidden_size,
                                                 capture, tp_verify_graph::record_collective);
        constexpr auto ordinary = Width == wide_mtp_rows ? TpAllReduceRoute::mnnvl_one_shot
                                                         : TpAllReduceRoute::mnnvl_two_shot;
        ordinary_calls += static_cast<int>(route == ordinary);
        return false;
    }
};

template <int Width, typename Run>
[[gnu::noinline]] bool tp_run_wide(TensorParallel& group,
                                   const LayerBatch<VerificationRow>& primary,
                                   const LayerBatch<VerificationRow>& peer, const Run& run) {
    using Rows = MnnvlWideRmsQuantizeRows<Width>;
    TpWideReduceNorm<Width> reduce{
        &group,
        {primary.stream, peer.stream},
        {tp_mnnvl_rms_rows<Rows>(primary), tp_mnnvl_rms_rows<Rows>(peer)},
    };
    reduce.capture = capture_rows(reduce.streams, Width);
    run(reduce);
    return reduce.replicated();
}

template <typename Lane, typename Run>
bool tp_run_reductions(TensorParallel& group, const LayerBatch<Lane>& primary,
                       const LayerBatch<Lane>& peer, const Run& run) {
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        if (primary.packed_activation != nullptr && peer.packed_activation != nullptr &&
            primary.packs_projection_activation(hidden_size) &&
            peer.packs_projection_activation(hidden_size)) {
            if (primary.count == wide_mtp_rows) {
                return tp_run_wide<wide_mtp_rows>(group, primary, peer, run);
            }
            if (primary.count == 2 * wide_mtp_rows) {
                return tp_run_wide<2 * wide_mtp_rows>(group, primary, peer, run);
            }
        }
    }
    TpReduceNorm reduce{
        &group,
        {primary.stream, peer.stream},
        static_cast<std::size_t>(primary.count) * hidden_size,
    };
    reduce.capture = capture_rows(reduce.streams, primary.count);
    reduce.prepare(primary, peer);
    run(reduce);
    return reduce.all_replicated;
}

template <typename Lane>
void tp_scatter(LayerBatch<Lane>& batch, int count, cudaStream_t lane_stream, const Bf16* reduced) {
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        static_assert(tp_max_forward_lanes <= VerificationCopyRows::capacity);
        VerificationCopyRows destinations{};
        for (int lane = 0; lane < count; ++lane) {
            destinations.destination[lane] = workspace(batch.lanes[lane]).hidden;
        }
        check(scatter_verification_hidden(reduced, destinations, count, lane_stream),
              "Scatter tensor-parallel verification hidden states");
    } else {
        for (int lane = 0; lane < count; ++lane) {
            const auto offset = static_cast<std::ptrdiff_t>(lane) * hidden_size;
            copy_cuda_async(workspace(batch.lanes[lane]).hidden, reduced + offset,
                            hidden_size * sizeof(Bf16), cudaMemcpyDeviceToDevice, lane_stream,
                            "Scatter tensor-parallel hidden state");
        }
    }
}

template <typename Lane>
void tp_run_attention(const Layer& layer, const LayerBatch<Lane>& batch, bool full_attention,
                      int bank) {
    if (full_attention) {
        run_gqa(layer.gqa, batch, bank);
    } else {
        run_gdn(layer.gdn, batch, bank);
    }
}

template <typename Lane, typename ReduceNorm>
void tp_forward_layers(const DecoderModel& model, const LayerBatch<Lane>& primary,
                       const DecoderModel& peer, const LayerBatch<Lane>& peer_batch,
                       const TpPartials& primary_partials, const TpPartials& peer_partials,
                       ReduceNorm& reduce_norm) {
    Bf16* const attention_reduce[] = {primary_partials.attention, peer_partials.attention};
    Bf16* const hidden_reduce[] = {primary_partials.hidden, peer_partials.hidden};
    bool input_fused = false;
    for (int index = 0; index < layer_count; ++index) {
        const auto [full_attention, bank] = qwen_text_model.layer_mapping(index);
        const auto& layer = model.layers[index];
        const auto& peer_layer = peer.layers[index];
        const auto branch = index == 0 ? nullptr : &Workspace::hidden;
        if (!input_fused) {
            primary.normalize(layer.input_norm, "Normalize layer input", branch);
        }
        {
            const DeviceScope peer_scope(peer.device);
            if (!input_fused) {
                peer_batch.normalize(peer_layer.input_norm, "Normalize peer layer input", branch);
            }
            tp_run_attention(peer_layer, peer_batch, full_attention, bank);
        }
        tp_run_attention(layer, primary, full_attention, bank);
        const bool attention_fused =
            reduce_norm(attention_reduce, layer.attention_norm, peer_layer.attention_norm);
        if (!attention_fused) {
            primary.normalize(layer.attention_norm, "Normalize attention output",
                              &Workspace::projected_attention);
        }
        {
            const DeviceScope peer_scope(peer.device);
            if (!attention_fused) {
                peer_batch.normalize(peer_layer.attention_norm, "Normalize peer attention output",
                                     &Workspace::projected_attention);
            }
            run_mlp(peer_layer, peer_batch);
        }
        run_mlp(layer, primary);
        const bool last = index + 1 == layer_count;
        input_fused =
            reduce_norm(hidden_reduce, last ? nullptr : model.layers[index + 1].input_norm,
                        last ? nullptr : peer.layers[index + 1].input_norm);
    }
}

}

template <typename Lane>
bool Decoder::Model::forward_layers_tp(const Model& peer, const Lane* primary_lanes,
                                       const Lane* peer_lanes, int count, cudaStream_t stream,
                                       decoder::TensorParallel& group, cudaStream_t peer_stream,
                                       const decoder::TpPartials& primary_partials,
                                       const decoder::TpPartials& peer_partials,
                                       std::uint8_t* primary_packed, std::uint8_t* peer_packed,
                                       bool singleton_verify) const {
    if (primary_lanes == nullptr || peer_lanes == nullptr || count < 1 ||
        count > tp_max_forward_lanes) {
        throw std::invalid_argument("Invalid tensor-parallel batch width");
    }
    static_assert(tp_max_forward_lanes >= verification_packet_rows);
    const TpOutputRows primary_output(primary_partials, count);
    const TpOutputRows peer_output(peer_partials, count);
    auto primary = tp_build_batch(primary_lanes, count, stream, backend, primary_output,
                                  tp != nullptr, primary_packed);
    auto peer_batch = tp_build_batch(peer_lanes, count, peer_stream, peer.backend, peer_output,
                                     tp != nullptr, peer_packed);
    if constexpr (std::is_same_v<Lane, VerificationRow>) {
        const bool narrow = singleton_verify && count >= 3 && count <= fused_verify_rows &&
                            primary.tensor_parallel && peer_batch.tensor_parallel &&
                            primary.target_tc && peer_batch.target_tc &&
                            primary_packed == nullptr && peer_packed == nullptr &&
                            primary_lanes[0].binding == nullptr && peer_lanes[0].binding == nullptr;
        primary.singleton_verify_activation = narrow;
        peer_batch.singleton_verify_activation = narrow;
    }
    const auto run = [&](auto& reduce_norm) {
        tp_forward_layers(*this, primary, peer, peer_batch, primary_partials, peer_partials,
                          reduce_norm);
    };
    const bool replicated = tp_run_reductions(group, primary, peer_batch, run);

    tp_scatter(primary, count, stream, primary_partials.hidden);
    decoder::DeviceScope peer_scope(peer.device);
    tp_scatter(peer_batch, count, peer_stream, peer_partials.hidden);
    peer_scope.restore();
    return replicated;
}

template bool Decoder::Model::forward_layers_tp<decoder::ForwardLane>(
    const Model&, const decoder::ForwardLane*, const decoder::ForwardLane*, int, cudaStream_t,
    decoder::TensorParallel&, cudaStream_t, const decoder::TpPartials&, const decoder::TpPartials&,
    std::uint8_t*, std::uint8_t*, bool) const;
template bool Decoder::Model::forward_layers_tp<decoder::BatchGraphLane>(
    const Model&, const decoder::BatchGraphLane*, const decoder::BatchGraphLane*, int, cudaStream_t,
    decoder::TensorParallel&, cudaStream_t, const decoder::TpPartials&, const decoder::TpPartials&,
    std::uint8_t*, std::uint8_t*, bool) const;
template bool Decoder::Model::forward_layers_tp<decoder::VerificationRow>(
    const Model&, const decoder::VerificationRow*, const decoder::VerificationRow*, int,
    cudaStream_t, decoder::TensorParallel&, cudaStream_t, const decoder::TpPartials&,
    const decoder::TpPartials&, std::uint8_t*, std::uint8_t*, bool) const;

}
