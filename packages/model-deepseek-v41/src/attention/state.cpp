#include "sglang/model_deepseek_v41/detail/attention/state.h"

#include "sglang/ops/detail/sparse_prefill.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

namespace sglang::deepseek_v41 {
namespace {

constexpr std::array retained_decode_widths{6, 12, 48, 64, 72, 96};
constexpr int32_t retained_page_tokens = 256;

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

TargetAttentionState::TargetAttentionState(const RankWeights& weights, const Operators& ops,
                                           int32_t active_slots, int32_t tokens, int32_t capacity)
    : device(weights.device()), page_tokens(tokens), page_capacity(capacity), operators(ops),
      wide_projection(device) {
    if (active_slots <= 0 || tokens <= 0 || tokens % 2 != 0 || capacity <= 0)
        throw std::invalid_argument("Invalid target attention cache geometry");
    const DeviceGuard guard(device);
    if (operators.supports_wide_sparse_prefill())
        check_cuda(operators.wide_sparse_prefill_initialize(), "Initialize wide sparse prefill");
    const bool fused_prefill = operators.supports_fused_sparse_prefill();
    if (fused_prefill || page_tokens == retained_page_tokens) {
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "Read target attention device");
        const bool blackwell = properties.major == 10 && properties.minor == 0 &&
                               properties.multiProcessorCount == 148;
        banked_prefill = blackwell && fused_prefill;
        retained_decode = blackwell && page_tokens == retained_page_tokens;
    }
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
        if (cache_ratio(owner) == 2) {
            const auto bytes = cursors.size() * head_width * sizeof(float);
            cache.saved.reserve(device, bytes);
            cache.saved_gates.reserve(device, bytes);
        }
    }
    allocate_pages(capacity);
    ring.reserve(device, cursors.size() * target_layers * attention_window * swa_row_bytes);
    media_roots.reserve(device, size_t{SGLANG_MODEL_DEP_MEDIA_ROOTS} * target_layers *
                                    (attention_window - 1) * swa_row_bytes);
    const auto coefficients = rotary_frequencies();
    rope_frequencies.reserve(device, sizeof(coefficients));
    check_cuda(cudaMemcpy(rope_frequencies.data(), coefficients.data(), sizeof(coefficients),
                          cudaMemcpyHostToDevice),
               "Initialize target rotary frequencies");
}

void TargetAttentionState::allocate_pages(int32_t capacity) {
    const DeviceGuard guard(device);
    if (capacity < page_capacity) {
        for (auto& cache : owners) {
            cache.global = {};
            cache.keys = {};
        }
    }
    for (auto& cache : owners) {
        const auto rows = static_cast<size_t>(capacity) * cache.page_rows;
        cache.global.reserve(device, rows * global_row_bytes);
        cache.keys.reserve(device, rows * index_row_bytes);
    }
    page_capacity = capacity;
}

void TargetAttentionState::reserve_workspace(int32_t rows, cudaStream_t stream) {
    const DeviceGuard guard(device);
    const auto capacity = static_cast<size_t>(rows);
    const size_t lanes = cursors.size();
    const size_t pages = (static_cast<size_t>(max_positions - 1) / page_tokens) + 1;
    const auto windows = std::min(capacity, lanes * attention_window);
    const auto tails = std::min(capacity, lanes * 4);
    plan.pad_decode(rows);
    plan.window_sources.host.resize(windows);
    plan.tail_sources.host.resize(tails);
    plan.legacy_sparse_rows = rows;
    if (banked_prefill && rows >= attention_projection_prefill_rows) {
        const auto gathered_bytes =
            static_cast<size_t>(fused_sparse_prefill_kv_limit) * head_width * bf16_bytes;
        fused_kv.reserve(device, gathered_bytes);
        fast_prefill_tile_bytes =
            operators.fast_sparse_prefill_workspace(attention_projection_wide_rows);
    }
    reserve();
    plan.reset();

    plan.positions.device.reserve(device, capacity * sizeof(int32_t));
    plan.pages.device.reserve(device, lanes * pages * sizeof(int32_t));
    for (auto& spans : plan.spans)
        spans.device.reserve(device, capacity * sizeof(QuerySpan));
    for (auto& emission : plan.emissions) {
        emission.positions.device.reserve(device, capacity * sizeof(int32_t));
        emission.slots.device.reserve(device, capacity * sizeof(int64_t));
    }
    plan.pairs.device.reserve(device, capacity * sizeof(PairEmission));
    plan.window_sources.device.reserve(device, windows * sizeof(int32_t));
    plan.tail_sources.device.reserve(device, tails * sizeof(int32_t));
    plan.window_commit_sources.device.reserve(device, windows * sizeof(int32_t));
    plan.window_commit_slots.device.reserve(device, windows * sizeof(int64_t));
    plan.tail_commit_sources.device.reserve(device, lanes * sizeof(int32_t));
    plan.tail_commit_slots.device.reserve(device, lanes * sizeof(int64_t));
    cut_spans.device.reserve(device, capacity * sizeof(QuerySpan));
    upper.positions.device.reserve(device, capacity * sizeof(int32_t));
    upper.spans[0].device.reserve(device, capacity * sizeof(QuerySpan));
    upper.window_sources.device.reserve(device, windows * sizeof(int32_t));
    if (wide_projection.enabled(rows)) {
        wide_projection.reserve();
        wide_projection.prepare(wide_weights, stream);
    }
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
    reserve_attention(rows);
    work.latent.reserve(device, fresh_rows * head_width * bf16_bytes);
    work.compressor_values.reserve(device, fresh_rows * head_width * sizeof(float));
    work.pair_gates.reserve(device, pair_rows * head_width * sizeof(float));
    for (int32_t owner = 0; owner < static_cast<int32_t>(owners.size()) - 1; ++owner) {
        work.tails[owner].reserve(device, tail_bytes);
        work.tail_gates[owner].reserve(device, tail_bytes);
    }
    const auto index_rows = std::max(fresh_rows, tile * index_heads);
    work.index_vectors.reserve(device, index_rows * index_width * bf16_bytes);
    work.index_queries.reserve(device, tile * index_heads * index_row_bytes);
    work.index_weights.reserve(device, tile * index_heads * bf16_bytes);
    const auto scratch = tile_scratch_shape();
    tile_scratch.reserve(device, std::max(tile_scratch_bytes(scratch), fast_prefill_tile_bytes));
    const auto max_visible = plan.max_visible[0];
    work.selected.reserve(device, rows *
                                      static_cast<size_t>(std::min(max_visible, max_index_topk)) *
                                      sizeof(int32_t));
    work.candidates.reserve(device, queries(candidate_layer).candidate_elements * sizeof(int32_t));
}

TargetAttentionState::TileScratchShape TargetAttentionState::tile_scratch_shape() const noexcept {
    const auto rows =
        graph_workspace ? attention_tile_rows : std::min(plan.rows(), attention_tile_rows);
    const auto legacy_rows = std::max(plan.legacy_sparse_rows, upper.legacy_sparse_rows);
    const auto legacy = plan.sparse_prefill_runs.empty() ? rows : std::min(rows, legacy_rows);
    return {rows, plan.max_visible[0], legacy};
}

size_t TargetAttentionState::tile_scratch_bytes(TileScratchShape shape) const noexcept {
    if (shape.rows == 0)
        return 0;
    const auto index_bytes =
        std::max(operators.index_workspace(shape.rows, shape.max_visible, false),
                 operators.index_workspace(shape.rows, shape.max_visible, true));
    const auto top_k = std::min(max_index_topk, shape.max_visible);
    const auto sparse_bytes = operators.sparse_attention_workspace(shape.legacy_sparse_rows, top_k);
    const auto window_bytes = operators.sparse_attention_workspace(shape.rows, 0);
    return std::max({index_bytes, sparse_bytes, window_bytes});
}

int32_t TargetAttentionState::output_projection_tile_rows(int32_t rows,
                                                          int32_t row) const noexcept {
    if (rows >= wide_projection_threshold)
        return wide_projection_tile;
    if (rows < wide_projection_tile || !wide_projection.prepared())
        return attention_tile_rows;
    const auto bank_start = row - (row % wide_projection_tile);
    return rows - bank_start >= wide_projection_min_rows ? wide_projection_tile
                                                         : attention_tile_rows;
}

void TargetAttentionState::reserve_attention(size_t rows) {
    const auto attended_width = query_heads * head_width;
    const auto projected_width = output_groups * output_rank;
    constexpr int32_t block_width = 32;
    const auto tile = output_projection_tile_rows(static_cast<int32_t>(rows), 0);
    const auto output_tile = std::min(rows, static_cast<size_t>(tile));
    work.attended.reserve(device,
                          std::max(rows * head_width * bf16_bytes, output_tile * attended_width));
    work.attended_scales.reserve(device, output_tile * (attended_width / block_width));
    work.output_a.reserve(device, output_tile * projected_width);
    work.output_a_scales.reserve(device, output_tile * (projected_width / block_width));
    for (auto& buffer : work.rotary_rows)
        buffer.reserve(device, rows * rotary_width * sizeof(float));
}

const float* TargetAttentionState::frequencies(int32_t owner) const noexcept {
    return static_cast<const float*>(rope_frequencies.data()) + (owner >= 0 ? rotary_width / 2 : 0);
}

uint8_t* TargetAttentionState::ring_at(int32_t layer) const noexcept {
    const auto stride = cursors.size() * attention_window * swa_row_bytes;
    return static_cast<uint8_t*>(ring.data()) + (static_cast<size_t>(layer) * stride);
}

uint8_t* TargetAttentionState::media_root_at(int32_t slot, int32_t layer) const noexcept {
    const auto index = (size_t{target_layers} * static_cast<size_t>(slot)) + layer;
    return static_cast<uint8_t*>(media_roots.data()) +
           (index * (attention_window - 1) * swa_row_bytes);
}

uint8_t* TargetAttentionState::staged_window_at(int32_t layer) const noexcept {
    const auto stride = plan.window_sources.host.size() * swa_row_bytes;
    return static_cast<uint8_t*>(work.staged_window.data()) + (static_cast<size_t>(layer) * stride);
}

size_t AttentionWorkspace::device_bytes() const noexcept {
    size_t bytes = window.size() + staged_window.size() + query_a.size() + query_b.size() +
                   projection_packed.size() + projection_scales.size() + attended.size() +
                   output_a.size() + latent.size() + compressor_values.size() + pair_gates.size() +
                   index_vectors.size() + index_queries.size() + index_weights.size() +
                   selected.size() + candidates.size() + rotary_rows[0].size() +
                   rotary_rows[1].size() + attended_scales.size() + output_a_scales.size();
    for (size_t i = 0; i < tails.size(); ++i)
        bytes += tails[i].size() + tail_gates[i].size();
    return bytes;
}

AttentionMemory TargetAttentionState::memory() const noexcept {
    size_t pages = 0;
    for (const auto& owner : owners)
        pages += owner.global.size() + owner.keys.size();
    return {
        ring.size(),
        work.window.size() + inactive_work.window.size(),
        work.staged_window.size() + inactive_work.staged_window.size(),
        pages,
        media_roots.size(),
    };
}

size_t TargetAttentionState::device_bytes() const noexcept {
    auto bytes = ring.size() + tile_scratch.size() + fused_kv.size() + rope_frequencies.size() +
                 work.device_bytes() + inactive_work.device_bytes() + plan.device_bytes() +
                 inactive_plan.device_bytes() + upper.device_bytes() + cut_spans.device.size() +
                 wide_projection.device_bytes();
    bytes += media_roots.size();
    for (const auto& owner : owners)
        bytes +=
            owner.global.size() + owner.keys.size() + owner.saved.size() + owner.saved_gates.size();
    return bytes;
}

TargetAttention::TargetAttention(const RankWeights& weights, const Operators& operators,
                                 int32_t active_slots, int32_t page_tokens, int32_t page_capacity)
    : state_(std::make_unique<TargetAttentionState>(weights, operators, active_slots, page_tokens,
                                                    page_capacity)) {
}

TargetAttention::~TargetAttention() = default;

void TargetAttention::allocate_pages(int32_t capacity) {
    state_->allocate_pages(capacity);
}

int32_t TargetAttention::media_floor(int32_t replay) noexcept {
    return std::max(0, replay - (attention_window - 1));
}

void TargetAttention::restore_media_root(int32_t lane, SglangModelDepMediaCaptureV1 root,
                                         int32_t hit, cudaStream_t stream) {
    const DeviceGuard guard(state_->device);
    const auto replay = root.replay_begin;
    const auto first = media_floor(replay);
    for (int32_t layer = 0; layer < target_layers; ++layer) {
        auto* ring =
            state_->ring_at(layer) + (static_cast<size_t>(lane) * attention_window * swa_row_bytes);
        const auto* saved = state_->media_root_at(root.slot, layer);
        for (auto position = first; position < replay;) {
            const auto offset = position % attention_window;
            const auto count = std::min(replay - position, attention_window - offset);
            const auto destination = static_cast<size_t>(offset) * swa_row_bytes;
            const auto source = static_cast<size_t>(position - first) * swa_row_bytes;
            const auto bytes = static_cast<size_t>(count) * swa_row_bytes;
            check_cuda(cudaMemcpyAsync(ring + destination, saved + source, bytes,
                                       cudaMemcpyDeviceToDevice, stream),
                       "Restore media prefix sliding window");
            position += count;
        }
    }
    state_->cursors[lane] = {replay, first, hit};
}

void TargetAttention::reserve_workspace(int32_t rows, cudaStream_t stream) {
    state_->reserve_workspace(rows, stream);
}

void TargetAttention::reserve_retained_decode(int32_t graph_rows) {
    size_t bytes = 0;
    for (const auto rows : retained_decode_widths) {
        if (rows > graph_rows)
            break;
        if (!supports_retained_decode(rows))
            continue;
        const auto required = state_->operators.retained_sparse_workspace(rows);
        if (required == 0)
            throw std::runtime_error("DeepSeek CUDA provider returned zero retained sparse "
                                     "attention workspace for " +
                                     std::to_string(rows) + " rows");
        bytes = std::max(bytes, required);
    }
    if (bytes != 0) {
        state_->tile_scratch.reserve(state_->device, bytes);
        state_->retained_workspace_rows = std::max(state_->retained_workspace_rows, graph_rows);
    }
}

void TargetAttention::prepare(std::span<const AttentionLane> lanes, cudaStream_t stream,
                              int32_t padded_rows, bool use_graph_workspace) {
    state_->prepare(lanes, stream, padded_rows, use_graph_workspace);
}

uint64_t TargetAttention::graph_generation() const noexcept {
    const auto& plan = state_->graph_workspace ? state_->plan : state_->inactive_plan;
    const auto& work = state_->graph_workspace ? state_->work : state_->inactive_work;
    return state_->tile_scratch.size() + plan.device_bytes() + work.device_bytes();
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

bool TargetAttention::supports_retained_decode(int32_t rows) const noexcept {
    return state_->retained_decode && state_->page_capacity > 0 &&
           state_->page_capacity <= std::numeric_limits<int32_t>::max() / retained_page_tokens &&
           std::ranges::binary_search(retained_decode_widths, rows);
}

bool TargetAttention::can_replay_retained_decode(
    int32_t rows, size_t active_rows, std::span<const AttentionLane> lanes) const noexcept {
    constexpr int32_t verifier_rows = 6;
    constexpr int32_t narrow_min_window = 58;
    constexpr int32_t narrow_min_visible = 58;
    const bool narrow = rows <= 12;
    return active_rows != 0 && std::cmp_less_equal(active_rows, rows) &&
           (!narrow || std::cmp_equal(active_rows, rows)) &&
           active_rows == lanes.size() * verifier_rows && supports_retained_decode(rows) &&
           std::ranges::all_of(lanes, [narrow](const AttentionLane& lane) {
               return !lane.prefill && lane.end - lane.begin == verifier_rows && lane.begin > 0 &&
                      lane.begin >= lane.prefix_hit &&
                      (!narrow || (lane.begin - lane.swa_floor >= narrow_min_window - 1 &&
                                   (lane.begin + 1) / 2 >= narrow_min_visible));
           });
}

void TargetAttention::forward_layer(int32_t layer, const void* input, void* output,
                                    cudaStream_t stream, bool retained_decode) {
    state_->forward(layer, {input, output, retained_decode}, stream);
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
