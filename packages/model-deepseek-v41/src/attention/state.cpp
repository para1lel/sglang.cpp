#include "sglang/model_deepseek_v41/detail/attention/state.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

AttentionWeights load_attention(const RankWeights& rank, int32_t layer) {
    const auto prefix = "layers." + std::to_string(layer) + ".attn.";
    const auto weight = [&](const char* name) { return rank.at(prefix + name); };
    AttentionWeights result{};
    result.query_a = weight("wq_a.weight");
    result.query_b = weight("wq_b.weight");
    result.window_kv = weight("wkv.weight");
    result.output_a = weight("wo_a.weight");
    result.output_b = weight("wo_b.weight");
    result.query_norm = weight("q_norm.weight").data;
    result.window_norm = weight("kv_norm.weight").data;
    result.sink = static_cast<const float*>(weight("attn_sink").data);
    const auto owner = cache_owner(layer);
    if (owner >= 0 && layer == kv_owner_layers[owner]) {
        result.compressor = weight("compressor.wkv.weight");
        result.compressor_norm = weight("compressor.norm.weight").data;
        result.index_key = weight("indexer.wk.weight");
        result.index_norm = weight("indexer.k_norm.weight").data;
        if (cache_ratio(owner) == 2)
            result.gate = weight("compressor.wgate.weight");
    }
    if (indexes_at(layer)) {
        result.index_query = weight("indexer.wq_b.weight");
        result.index_weights = weight("indexer.weights_proj.weight");
    }
    return result;
}

std::array<float, rotary_width> rotary_frequencies() {
    constexpr float base = 10000.0F;
    constexpr float compressed_base = 160000.0F;
    constexpr float factor = 16.0F;
    const auto correction = [](double rotations) {
        return rotary_width * std::log(65536.0 / (rotations * 2.0 * std::numbers::pi)) /
               (2.0 * std::log(compressed_base));
    };
    const auto low = static_cast<float>(std::max(0.0, std::floor(correction(32.0))));
    const auto high = static_cast<float>(
        std::min(static_cast<double>(rotary_width - 1), std::ceil(correction(1.0))));
    std::array<float, rotary_width> result{};
    for (int32_t pair = 0; pair < rotary_width / 2; ++pair) {
        const auto exponent = static_cast<float>(pair * 2) / rotary_width;
        result[pair] = 1.0F / std::pow(base, exponent);
        const float frequency = 1.0F / std::pow(compressed_base, exponent);
        const auto point = static_cast<float>(pair);
        const float ramp = std::clamp((point - low) / (high - low), 0.0F, 1.0F);
        result[pair + (rotary_width / 2)] =
            ((frequency / factor) * ramp) + (frequency * (1.0F - ramp));
    }
    return result;
}

}

int32_t cache_owner(int32_t layer) {
    return static_cast<int32_t>(
               std::upper_bound(kv_owner_layers.begin(), kv_owner_layers.end(), layer) -
               kv_owner_layers.begin()) -
           1;
}

int32_t cache_ratio(int32_t owner) {
    return owner == static_cast<int32_t>(kv_owner_layers.size()) - 1 ? 1 : 2;
}

bool indexes_at(int32_t layer) {
    return std::find(kv_owner_layers.begin(), kv_owner_layers.end(), layer) !=
               kv_owner_layers.end() ||
           (layer > candidate_layer && layer % 4 == 0);
}

int32_t attention_projection_tile_rows(int32_t rows) noexcept {
    return rows >= attention_projection_prefill_rows ? attention_projection_wide_rows
                                                     : attention_tile_rows;
}

TargetAttentionState::TargetAttentionState(const RankWeights& weights, int32_t active_slots,
                                           int32_t tokens, int32_t capacity, cublasContext* handle)
    : device(weights.device()), page_tokens(tokens), page_capacity(capacity),
      projection_handle(handle), wide_projection(device) {
    if (active_slots <= 0 || tokens <= 0 || tokens % 2 != 0 || capacity <= 0)
        throw std::invalid_argument("Invalid target attention cache geometry");
    const DeviceGuard guard(device);
    cursors.resize(active_slots);
    for (int32_t layer = 0; layer < target_layers; ++layer) {
        auto& loaded = layers[layer];
        loaded = load_attention(weights, layer);
        wide_weights[layer] = {
            loaded.query_a, loaded.query_b, loaded.window_kv, loaded.output_a, loaded.output_b,
        };
    }
    for (int32_t owner = 0; owner < static_cast<int32_t>(owners.size()); ++owner) {
        auto& cache = owners[owner];
        cache.page_rows = page_tokens / cache_ratio(owner);
        const auto rows = static_cast<size_t>(page_capacity) * cache.page_rows;
        cache.global.reserve(device, rows * global_row_bytes);
        cache.keys.reserve(device, rows * index_row_bytes);
        if (cache_ratio(owner) == 2) {
            const auto bytes = cursors.size() * head_width * sizeof(float);
            cache.saved.reserve(device, bytes);
            cache.saved_gates.reserve(device, bytes);
        }
    }
    work.ring.reserve(device, cursors.size() * target_layers * attention_window * swa_row_bytes);
    const auto coefficients = rotary_frequencies();
    rope_frequencies.reserve(device, sizeof(coefficients));
    check_cuda(cudaMemcpy(rope_frequencies.data(), coefficients.data(), sizeof(coefficients),
                          cudaMemcpyHostToDevice),
               "Initialize target rotary frequencies");
}

void TargetAttentionState::reserve() {
    const auto rows = static_cast<size_t>(plan.rows());
    const auto tile = std::min(rows, static_cast<size_t>(attention_tile_rows));
    const auto projection_tile =
        std::min(rows, static_cast<size_t>(attention_projection_tile_rows(plan.rows())));
    const auto fresh_rows = static_cast<size_t>(plan.fresh_rows);
    const auto pair_rows =
        plan.pairs.host.empty() && plan.tail_sources.host.empty() ? size_t{0} : fresh_rows;
    const auto tail_bytes = plan.tail_sources.host.size() * head_width * sizeof(float);
    work.window.reserve(device, rows * swa_row_bytes);
    work.staged_window.reserve(device,
                               plan.window_sources.host.size() * target_layers * swa_row_bytes);
    work.query_a.reserve(device, projection_tile * query_rank * bf16_bytes);
    const auto query_tile = wide_projection.enabled(plan.rows()) ? projection_tile : tile;
    work.query_b.reserve(device, query_tile * query_heads * head_width * bf16_bytes);
    work.projection_packed.reserve(device, projection_tile * hidden_width);
    work.projection_scales.reserve(device, projection_tile * (hidden_width / 32));
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    reserve_fused(rows, tile);
#else
    work.attended.reserve(device, std::max(rows, tile * query_heads) * head_width * bf16_bytes);
    work.output_a.reserve(device, tile * output_groups * output_rank * bf16_bytes);
#endif
    work.latent.reserve(device, fresh_rows * head_width * bf16_bytes);
    work.compressor_values.reserve(device, fresh_rows * head_width * sizeof(float));
    work.pair_gates.reserve(device, pair_rows * head_width * sizeof(float));
    for (int32_t owner = 0; owner < static_cast<int32_t>(owners.size()) - 1; ++owner) {
        owners[owner].tail.reserve(device, tail_bytes);
        owners[owner].tail_gates.reserve(device, tail_bytes);
    }
    const auto index_rows = std::max(fresh_rows, tile * index_heads);
    work.index_vectors.reserve(device, index_rows * index_width * bf16_bytes);
    work.index_queries.reserve(device, tile * index_heads * index_row_bytes);
    work.index_weights.reserve(device, tile * index_heads * bf16_bytes);
    const auto max_visible = static_cast<size_t>(plan.max_visible[0]);
    const auto score_stride = std::max(
        max_visible, static_cast<size_t>(plan.max_candidate_width()) * candidate_block_width);
    const auto score_elements =
        std::min(tile * score_stride, static_cast<size_t>(index_score_elements));
    work.scores.reserve(device, score_elements * sizeof(float));
    if (score_elements != 0)
        work.selection_scratch.reserve(
            device, index_selection_scratch_bytes(static_cast<int32_t>(tile),
                                                  static_cast<int32_t>(score_elements)));
    work.selected.reserve(device, rows *
                                      std::min(max_visible, static_cast<size_t>(max_index_topk)) *
                                      sizeof(int32_t));
    work.candidates.reserve(device, queries(candidate_layer).candidate_elements * sizeof(int32_t));
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
    reserve_paged_index();
#endif
}

#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
int32_t attention_output_tile_rows(size_t rows) noexcept {
    constexpr size_t minimum_prefill_rows = 4096;
    constexpr int32_t prefill_output_tile_rows = 1024;
    return rows >= minimum_prefill_rows ? prefill_output_tile_rows : attention_tile_rows;
}

void TargetAttentionState::reserve_fused(size_t rows, size_t tile) {
    const auto attended_width = query_heads * head_width;
    const auto projected_width = output_groups * output_rank;
    constexpr int32_t block_width = 32;
    const auto output_tile = std::min(rows, static_cast<size_t>(attention_output_tile_rows(rows)));
    work.attended.reserve(device,
                          std::max(rows * head_width * bf16_bytes, output_tile * attended_width));
    work.attended_scales.reserve(device, output_tile * (attended_width / block_width));
    work.output_a.reserve(device, output_tile * projected_width);
    work.output_a_scales.reserve(device, output_tile * (projected_width / block_width));
    for (auto& buffer : work.rotary_rows)
        buffer.reserve(device, rows * rotary_width * sizeof(float));
    const auto top_k = std::min(max_index_topk, plan.max_visible[0]);
    size_t scratch_bytes = 0;
    if (!gather.pages.host.empty()) {
        const auto count = static_cast<int32_t>(tile);
        const auto bank_rows =
            gather.pages.host.size() * page_tokens + gather.ring_rows.host.size() + rows;
        const auto bank_bytes = bank_rows * head_width * bf16_bytes;
        work.fused_scratch.reserve(
            device, std::max(bank_bytes + flashmla_gathered_workspace(count, top_k),
                             flashmla_fused_workspace(count, 0, FlashMlaMode::prefill)));
        return;
    }
    int32_t start = 0;
    for (const auto& range : plan.mode_ranges) {
        const auto count = std::min(static_cast<int32_t>(tile), range.end - start);
        scratch_bytes = std::max(scratch_bytes, flashmla_fused_workspace(count, top_k, range.mode));
        start = range.end;
    }
    work.fused_scratch.reserve(device, scratch_bytes);
}
#endif

const float* TargetAttentionState::frequencies(int32_t owner) const noexcept {
    return static_cast<const float*>(rope_frequencies.data()) + (owner >= 0 ? rotary_width / 2 : 0);
}

uint8_t* TargetAttentionState::ring_at(int32_t layer) const noexcept {
    const auto stride = cursors.size() * attention_window * swa_row_bytes;
    return static_cast<uint8_t*>(work.ring.data()) + (static_cast<size_t>(layer) * stride);
}

uint8_t* TargetAttentionState::staged_window_at(int32_t layer) const noexcept {
    const auto stride = plan.window_sources.host.size() * swa_row_bytes;
    return static_cast<uint8_t*>(work.staged_window.data()) + (static_cast<size_t>(layer) * stride);
}

size_t AttentionWorkspace::device_bytes() const noexcept {
    const auto bytes = ring.size() + window.size() + staged_window.size() + query_a.size() +
                       query_b.size() + projection_packed.size() + projection_scales.size() +
                       attended.size() + output_a.size() + latent.size() +
                       compressor_values.size() + pair_gates.size() + index_vectors.size() +
                       index_queries.size() + index_weights.size() + scores.size() +
                       selection_scratch.size() + selected.size() + candidates.size();
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
    const auto index_bytes = bytes + paged_index_scratch.size();
#else
    const auto index_bytes = bytes;
#endif
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    return index_bytes + rotary_rows[0].size() + rotary_rows[1].size() + fused_scratch.size() +
           attended_scales.size() + output_a_scales.size();
#else
    return index_bytes;
#endif
}

AttentionMemory TargetAttentionState::memory() const noexcept {
    size_t pages = 0;
    for (const auto& owner : owners)
        pages += owner.global.size() + owner.keys.size();
    return {work.ring.size(), work.window.size(), work.staged_window.size(), pages};
}

size_t TargetAttentionState::device_bytes() const noexcept {
    auto bytes = rope_frequencies.size() + work.device_bytes() + plan.device_bytes() +
                 upper.device_bytes() + cut_spans.device.size() + wide_projection.device_bytes();
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    bytes += gather.pages.device.size() + gather.page_slots.device.size() +
             gather.ring_rows.device.size();
#endif
    for (const auto& owner : owners)
        bytes += owner.global.size() + owner.keys.size() + owner.saved.size() +
                 owner.saved_gates.size() + owner.tail.size() + owner.tail_gates.size();
    return bytes;
}

TargetAttention::TargetAttention(const RankWeights& weights, int32_t active_slots,
                                 int32_t page_tokens, int32_t page_capacity,
                                 cublasContext* projection_handle)
    : state_(std::make_unique<TargetAttentionState>(weights, active_slots, page_tokens,
                                                    page_capacity, projection_handle)) {
}

TargetAttention::~TargetAttention() = default;

void TargetAttention::prepare(std::span<const AttentionLane> lanes, cudaStream_t stream) {
    state_->prepare(lanes, stream);
}

const int32_t* TargetAttention::positions() const noexcept {
    return state_->plan.positions.data();
}

std::span<const int32_t> TargetAttention::retained_rows() const noexcept {
    return state_->upper.retained_rows;
}

int32_t TargetAttention::retained_row(int32_t row) const {
    return state_->upper.retained_row(row);
}

void TargetAttention::write_upper_prefill_cache(const void* input, cudaStream_t stream) {
    state_->write_upper_prefill_cache(input, stream);
}

void TargetAttention::forward_layer(int32_t layer, const void* input, void* output,
                                    cudaStream_t stream) {
    state_->forward(layer, input, output, stream);
}

void TargetAttention::commit(std::span<const int32_t> committed_ends, cudaStream_t stream) {
    state_->commit(committed_ends, stream);
}

size_t TargetAttention::device_bytes() const noexcept {
    return state_->device_bytes();
}

AttentionMemory TargetAttention::memory() const noexcept {
    return state_->memory();
}
}
