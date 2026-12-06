#include "sglang/model_deepseek_v41/detail/attention/state.h"

#include <algorithm>

namespace sglang::deepseek_v41 {

void TargetAttentionState::build_window(int32_t layer, const AttentionPlan& batch,
                                        const void* input, cudaStream_t stream, void* query) {
    constexpr int32_t minimum_tail_rows = 64;
    const auto& weights = layers[layer];
    const auto count = batch.rows();
    const auto tile =
        batch.retained_rows.empty() ? attention_projection_tile_rows(count) : attention_tile_rows;
    auto* kv = static_cast<uint8_t*>(work.attended.data());
    const auto* rope = frequencies(cache_owner(layer));
    if (query != nullptr) {
        check_cuda(operators.linear_pair_mxfp8(
                       input, {weights.query_a, query}, {weights.window_kv, kv}, count,
                       static_cast<uint8_t*>(work.projection_packed.data()),
                       static_cast<uint8_t*>(work.projection_scales.data()), stream),
                   "Project target query rank and sliding-window KV");
    } else {
        const auto* source = static_cast<const uint8_t*>(input);
        for (int32_t row = 0; row < count;) {
            const auto remaining = count - row;
            const auto rows =
                remaining <= tile ? remaining : std::min(tile, remaining - minimum_tail_rows);
            const auto offset = static_cast<size_t>(row) * bf16_bytes;
            const WideProjectionBatch projection{
                source + (offset * hidden_width),
                kv + (offset * head_width),
                rows,
                stream,
            };
            project_prefill(weights.window_kv, projection, wide_weights[layer].window_kv);
            row += rows;
        }
    }
    check_cuda(
        operators.rms_norm(kv, weights.window_norm, kv, count, head_width, rms_epsilon, stream),
        "Normalize target sliding-window KV");
    check_cuda(operators.rope(kv, rope, batch.positions.data(), count, 1, head_width, rotary_width,
                              false, stream),
               "Rotate target sliding-window KV");
    auto* packed = static_cast<uint8_t*>(work.window.data());
    check_cuda(operators.pack(kv, nullptr, packed, count, CacheFormat::swa_mxfp8, stream),
               "Pack target sliding-window KV");
    if (!batch.media_copies.empty())
        capture_media_roots(layer, batch, packed, stream);
    check_cuda(operators.copy_cache_rows(
                   packed, batch.window_sources.data(), nullptr, staged_window_at(layer),
                   static_cast<int32_t>(batch.window_sources.host.size()), swa_row_bytes, stream),
               "Stage target sliding-window KV");
}

void TargetAttentionState::capture_media_roots(int32_t layer, const AttentionPlan& batch,
                                               const uint8_t* packed, cudaStream_t stream) const {
    for (const auto& copy : batch.media_copies) {
        const auto* ring =
            ring_at(layer) + (static_cast<size_t>(copy.lane) * attention_window * swa_row_bytes);
        auto* output = media_root_at(copy.slot, layer);
        for (auto position = copy.begin; position < copy.fresh;) {
            const auto offset = position % attention_window;
            const auto count = std::min(copy.fresh - position, attention_window - offset);
            const auto destination = static_cast<size_t>(position - copy.begin) * swa_row_bytes;
            const auto source = static_cast<size_t>(offset) * swa_row_bytes;
            const auto bytes = static_cast<size_t>(count) * swa_row_bytes;
            check_cuda(cudaMemcpyAsync(output + destination, ring + source, bytes,
                                       cudaMemcpyDeviceToDevice, stream),
                       "Save retained media prefix sliding window");
            position += count;
        }
        const auto destination = static_cast<size_t>(copy.fresh - copy.begin) * swa_row_bytes;
        const auto source = static_cast<size_t>(copy.row) * swa_row_bytes;
        const auto bytes = static_cast<size_t>(copy.end - copy.fresh) * swa_row_bytes;
        check_cuda(cudaMemcpyAsync(output + destination, packed + source, bytes,
                                   cudaMemcpyDeviceToDevice, stream),
                   "Save fresh media prefix sliding window");
    }
}

void TargetAttentionState::project_fresh(const void* input, Matrix weight, float* output,
                                         cudaStream_t stream) {
    const auto* source = static_cast<const uint8_t*>(input);
    for (const auto& range : plan.fresh) {
        const auto input_offset = static_cast<size_t>(range.input_row) * hidden_width * bf16_bytes;
        const auto output_offset = static_cast<size_t>(range.output_row) * weight.rows;
        check_cuda(operators.linear_bf16(source + input_offset, weight, output + output_offset,
                                         range.count, Scalar::fp32, stream),
                   "Project fresh target compressor rows");
    }
}

void TargetAttentionState::pool_pairs(const AttentionWeights& weights, int32_t owner_id,
                                      const void* input, int32_t count, cudaStream_t stream) {
    const auto& owner = owners[owner_id];
    const auto index = static_cast<size_t>(owner_id);
    auto* values = static_cast<float*>(work.compressor_values.data());
    auto* gates = static_cast<float*>(work.pair_gates.data());
    project_fresh(input, weights.compressor, values, stream);
    project_fresh(input, weights.gate, gates, stream);
    check_cuda(operators.compress_pairs(
                   values, gates, static_cast<const float*>(owner.saved.data()),
                   static_cast<const float*>(owner.saved_gates.data()), plan.pairs.data(),
                   weights.compressor_norm, work.latent.data(), count, rms_epsilon, stream),
               "Pool target compressor pairs");
    const auto tails = static_cast<int32_t>(plan.tail_sources.host.size());
    check_cuda(operators.copy_cache_rows(values, plan.tail_sources.data(), nullptr,
                                         work.tails[index].data(), tails,
                                         head_width * sizeof(float), stream),
               "Stage target compressor values");
    check_cuda(operators.copy_cache_rows(gates, plan.tail_sources.data(), nullptr,
                                         work.tail_gates[index].data(), tails,
                                         head_width * sizeof(float), stream),
               "Stage target compressor gates");
}

void TargetAttentionState::append_cache(int32_t owner_id, const void* input, cudaStream_t stream) {
    const int32_t ratio = cache_ratio(owner_id);
    const auto& emissions = plan.emissions[ratio - 1];
    const auto count = static_cast<int32_t>(emissions.slots.host.size());
    const auto& weights = layers[kv_owner_layers[owner_id]];
    auto& owner = owners[owner_id];
    void* latent = work.latent.data();
    if (ratio == 2) {
        if (count != 0 || !plan.tail_sources.host.empty())
            pool_pairs(weights, owner_id, input, count, stream);
    } else if (count != 0) {
        auto* values = static_cast<float*>(work.compressor_values.data());
        project_fresh(input, weights.compressor, values, stream);
        check_cuda(operators.rms_norm_fp32(values, weights.compressor_norm, latent, count,
                                           head_width, rms_epsilon, stream),
                   "Normalize target compressed latent");
    }
    if (count == 0)
        return;
    void* key = work.index_vectors.data();
    check_cuda(
        operators.linear(latent, weights.index_key, key, count, Scalar::bf16, Scalar::bf16, stream),
        "Project target index keys");
    check_cuda(
        operators.rms_norm(key, weights.index_norm, key, count, index_width, rms_epsilon, stream),
        "Normalize target index keys");
    const auto* coefficients = frequencies(owner_id);
    check_cuda(operators.rope(key, coefficients, emissions.positions.data(), count, 1, index_width,
                              rotary_width, false, stream),
               "Rotate target index keys");
    const auto format = owner.page_rows % index_subpage_rows == 0 ? CacheFormat::index_mxfp4_page64
                                                                  : CacheFormat::index_mxfp4;
    check_cuda(operators.pack(key, emissions.slots.data(), static_cast<uint8_t*>(owner.keys.data()),
                              count, format, stream),
               "Pack target index keys");
    check_cuda(operators.pack_global_nvfp4(
                   latent, coefficients, emissions.positions.data(), emissions.slots.data(),
                   static_cast<uint8_t*>(owner.global.data()), count, stream),
               "Pack target global KV");
}

}
