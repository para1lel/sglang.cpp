#include "sglang/model_deepseek_v41/detail/attention/state.h"

namespace sglang::deepseek_v41 {

void TargetAttentionState::build_window(int32_t layer, const void* input, cudaStream_t stream) {
    const auto& weights = layers[layer];
    const auto count = plan.rows();
    void* kv = work.attended.data();
    const auto* rope = frequencies(cache_owner(layer));
    check_cuda(linear(input, weights.window_kv, kv, count, Scalar::bf16, Scalar::bf16, stream),
               "Project target sliding-window KV");
    check_cuda(rms_norm(kv, weights.window_norm, kv, count, head_width, rms_epsilon, stream),
               "Normalize target sliding-window KV");
    check_cuda(deepseek_v41::rope(kv, rope, plan.positions.data(), count, 1, head_width,
                                  rotary_width, false, stream),
               "Rotate target sliding-window KV");
    auto* packed = static_cast<uint8_t*>(work.window.data());
    check_cuda(pack(kv, nullptr, packed, count, CacheFormat::swa_mxfp8, stream),
               "Pack target sliding-window KV");
    check_cuda(copy_cache_rows(packed, plan.window_sources.data(), nullptr, staged_window_at(layer),
                               static_cast<int32_t>(plan.window_sources.host.size()), swa_row_bytes,
                               stream),
               "Stage target sliding-window KV");
}

void TargetAttentionState::project_fresh(const void* input, Matrix weight, void* output,
                                         Scalar type, cudaStream_t stream) {
    const auto* source = static_cast<const uint8_t*>(input);
    auto* destination = static_cast<uint8_t*>(output);
    const auto bytes =
        static_cast<size_t>(weight.rows) * (type == Scalar::bf16 ? bf16_bytes : sizeof(float));
    for (const auto& range : plan.fresh) {
        const auto input_offset = static_cast<size_t>(range.input_row) * hidden_width * bf16_bytes;
        const auto output_offset = static_cast<size_t>(range.output_row) * bytes;
        check_cuda(linear(source + input_offset, weight, destination + output_offset, range.count,
                          Scalar::bf16, type, stream),
                   "Project fresh target compressor rows");
    }
}

void TargetAttentionState::pool_pairs(const AttentionWeights& weights, AttentionOwner& owner,
                                      const void* input, int32_t count, cudaStream_t stream) {
    project_fresh(input, weights.compressor, work.pair_values.data(), Scalar::fp32, stream);
    project_fresh(input, weights.gate, work.pair_gates.data(), Scalar::fp32, stream);
    const auto* values = static_cast<const float*>(work.pair_values.data());
    const auto* gates = static_cast<const float*>(work.pair_gates.data());
    check_cuda(compress_pairs(values, gates, static_cast<const float*>(owner.saved.data()),
                              static_cast<const float*>(owner.saved_gates.data()),
                              plan.pairs.data(), weights.compressor_norm, work.latent.data(), count,
                              rms_epsilon, stream),
               "Pool target compressor pairs");
    const auto tails = static_cast<int32_t>(plan.tail_sources.host.size());
    check_cuda(copy_cache_rows(values, plan.tail_sources.data(), nullptr, owner.tail.data(), tails,
                               head_width * sizeof(float), stream),
               "Stage target compressor values");
    check_cuda(copy_cache_rows(gates, plan.tail_sources.data(), nullptr, owner.tail_gates.data(),
                               tails, head_width * sizeof(float), stream),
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
            pool_pairs(weights, owner, input, count, stream);
    } else if (count != 0) {
        project_fresh(input, weights.compressor, latent, Scalar::bf16, stream);
        check_cuda(rms_norm(latent, weights.compressor_norm, latent, count, head_width, rms_epsilon,
                            stream),
                   "Normalize target compressed latent");
    }
    if (count == 0)
        return;
    void* key = work.index_vectors.data();
    check_cuda(linear(latent, weights.index_key, key, count, Scalar::bf16, Scalar::bf16, stream),
               "Project target index keys");
    check_cuda(rms_norm(key, weights.index_norm, key, count, index_width, rms_epsilon, stream),
               "Normalize target index keys");
    const auto* coefficients = frequencies(owner_id);
    check_cuda(rope(key, coefficients, emissions.positions.data(), count, 1, index_width,
                    rotary_width, false, stream),
               "Rotate target index keys");
    check_cuda(pack(key, emissions.slots.data(), static_cast<uint8_t*>(owner.keys.data()), count,
                    CacheFormat::index_mxfp4, stream),
               "Pack target index keys");
    check_cuda(rope(latent, coefficients, emissions.positions.data(), count, 1, head_width,
                    rotary_width, false, stream),
               "Rotate target compressed latent");
    check_cuda(pack(latent, emissions.slots.data(), static_cast<uint8_t*>(owner.global.data()),
                    count, CacheFormat::global_nvfp4, stream),
               "Pack target global KV");
}

}
