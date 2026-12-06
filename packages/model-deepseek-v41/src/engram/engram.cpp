#include "sglang/model_deepseek_v41/engram/engram.h"

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/detail/operators.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/engram/kernels.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

constexpr int projection_width = (hc_streams + 1) * hidden_width;
constexpr int projection_tile_rows = 2048;
constexpr int packed_projection_min_rows = 17;
constexpr int packed_projection_max_rows = 256;
constexpr int projection_scale_columns = engram_columns * engram_scale_width;
constexpr size_t bf16_bytes = sizeof(uint16_t);

using RankCounts = std::array<uint32_t, SGLANG_DEP_RANKS>;
using WaveCounts = std::array<RankCounts, SGLANG_DEP_RANKS>;
using WaveBatches = std::array<EngramRankBatch, SGLANG_DEP_RANKS>;
using Exchange = std::array<SglangDepRankExchangeV1, SGLANG_DEP_RANKS>;

struct LayerWeights {
    Matrix table;
    Matrix projection;
    Matrix query_gain;
    Matrix key_gain;
};

struct RankScratch {
    int device;
    DeviceBuffer token_map;
    DeviceBuffer counts;
    DeviceBuffer routes;
    DeviceBuffer requests;
    DeviceBuffer incoming_ids;
    DeviceBuffer outgoing_rows;
    DeviceBuffer incoming_rows;
    DeviceBuffer gathered;
    DeviceBuffer projection_packed;
    DeviceBuffer projected;
    std::array<LayerWeights, engram_layers.size()> layers;
};

struct ExchangeLayout {
    EngramOffsets requests;
    EngramOffsets responses;
    int received_requests;
};

void validate_matrix(Matrix matrix, int rows, int columns, WeightFormat format) {
    if (matrix.rows != rows || matrix.cols != columns || matrix.data == nullptr ||
        matrix.format != format || (format == WeightFormat::mxfp8 && matrix.scales == nullptr)) {
        throw std::runtime_error("Invalid DeepSeek V4.1 Engram checkpoint tensor");
    }
}

LayerWeights layer_weights(int layer, const RankWeights& weights, int table_rows) {
    const std::string prefix = "layers." + std::to_string(layer) + ".engram.";
    LayerWeights result{
        weights.at(prefix + "embed.weight"),
        weights.at(prefix + "wkv.weight"),
        weights.at(prefix + "q_weight"),
        weights.at(prefix + "k_weight"),
    };
    validate_matrix(result.table, table_rows, engram_row_width, WeightFormat::mxfp8);
    validate_matrix(result.projection, projection_width, engram_input_width, WeightFormat::mxfp8);
    validate_matrix(result.query_gain, hc_streams, hidden_width, WeightFormat::bf16);
    validate_matrix(result.key_gain, hc_streams, hidden_width, WeightFormat::bf16);
    return result;
}

void allocate_scratch(RankScratch& scratch, int device, const std::vector<uint32_t>& map,
                      int max_rows) {
    const auto max_ids = static_cast<size_t>(max_rows) * engram_columns;
    const auto tile_rows = static_cast<size_t>(std::min(max_rows, projection_tile_rows));
    scratch.device = device;
    scratch.token_map.reserve(device, map.size() * sizeof(uint32_t));
    scratch.counts.reserve(device, sizeof(RankCounts));
    scratch.routes.reserve(device, max_ids * sizeof(uint32_t));
    scratch.requests.reserve(device, SGLANG_DEP_RANKS * max_ids * sizeof(uint32_t));
    scratch.gathered.reserve(device, tile_rows * engram_input_width * bf16_bytes);
    const auto packed_rows = std::min(tile_rows, size_t{packed_projection_max_rows});
    const size_t packed_bytes = packed_rows * (engram_input_width + projection_scale_columns);
    scratch.projection_packed.reserve(device, packed_bytes);
    scratch.projected.reserve(device, tile_rows * projection_width * bf16_bytes);
    const DeviceGuard guard(device);
    check_cuda(cudaMemcpy(scratch.token_map.data(), map.data(), scratch.token_map.size(),
                          cudaMemcpyHostToDevice),
               "upload DeepSeek V4.1 Engram token map");
}

void submit_exchange(const SglangDepV1& dep, SglangDepGroupV1* group, const Exchange& exchange) {
    SglangErrorV1 error{};
    if (dep.exchange(group, exchange.data(), &error) != 0) {
        throw std::runtime_error(error.message);
    }
}

ExchangeLayout exchange_layout(int rank, const WaveCounts& counts) {
    ExchangeLayout layout{};
    int sending = 0;
    for (int peer = 0; peer < SGLANG_DEP_RANKS; ++peer) {
        layout.requests.start[peer] = layout.received_requests;
        layout.responses.start[peer] = sending;
        layout.received_requests += static_cast<int>(counts[peer][rank]);
        sending += static_cast<int>(counts[rank][peer]);
    }
    return layout;
}

void reserve_exchange(int rank, RankScratch& scratch,
                      const std::array<EngramHashLayout, engram_layers.size()>& layouts,
                      int max_rows) {
    size_t incoming_columns = 0;
    size_t outgoing_columns = 0;
    for (const auto& layout : layouts) {
        const uint32_t first = rank == 0 ? 0 : layout.shard_end[rank - 1];
        const uint32_t last = layout.shard_end[rank];
        size_t incoming = 0;
        size_t outgoing = 0;
        for (const auto& column : layout.columns) {
            const uint32_t end = column.offset + column.prime;
            incoming += static_cast<size_t>(column.offset < last && end > first);
            outgoing += static_cast<size_t>(column.offset < first || end > last);
        }
        incoming_columns = std::max(incoming_columns, incoming);
        outgoing_columns = std::max(outgoing_columns, outgoing);
    }
    const auto rows = static_cast<size_t>(max_rows);
    const size_t received = rows * (SGLANG_DEP_RANKS - 1) * incoming_columns;
    const size_t sent = rows * outgoing_columns;
    scratch.incoming_ids.reserve(scratch.device, received * sizeof(uint32_t));
    scratch.outgoing_rows.reserve(scratch.device, received * sizeof(EngramPackedRow));
    scratch.incoming_rows.reserve(scratch.device, sent * sizeof(EngramPackedRow));
}

void set_request_peers(SglangDepRankExchangeV1& exchange, const RankScratch& scratch,
                       const ExchangeLayout& layout, const WaveCounts& counts,
                       const EngramRankBatch& batch, int rank) {
    const auto stride = static_cast<size_t>(batch.rows) * engram_columns;
    const auto* requests = static_cast<const uint32_t*>(scratch.requests.data());
    auto* incoming = static_cast<uint32_t*>(scratch.incoming_ids.data());
    for (int peer = 0; peer < SGLANG_DEP_RANKS; ++peer) {
        const auto send = counts[rank][peer];
        const auto receive = counts[peer][rank];
        exchange.peers[peer] = {
            send != 0 ? requests + (static_cast<size_t>(peer) * stride) : nullptr,
            send * sizeof(uint32_t),
            receive != 0 ? incoming + layout.requests.start[peer] : nullptr,
            receive * sizeof(uint32_t),
        };
    }
}

void set_response_peers(SglangDepRankExchangeV1& exchange, const RankScratch& scratch,
                        const ExchangeLayout& layout, const WaveCounts& counts, int rank) {
    const auto* outgoing = static_cast<const EngramPackedRow*>(scratch.outgoing_rows.data());
    auto* incoming = static_cast<EngramPackedRow*>(scratch.incoming_rows.data());
    for (int peer = 0; peer < SGLANG_DEP_RANKS; ++peer) {
        const auto send = counts[peer][rank];
        const auto receive = counts[rank][peer];
        exchange.peers[peer] = {
            send != 0 ? outgoing + layout.requests.start[peer] : nullptr,
            send * sizeof(EngramPackedRow),
            receive != 0 ? incoming + layout.responses.start[peer] : nullptr,
            receive * sizeof(EngramPackedRow),
        };
    }
}

void hash_requests(const RankScratch& scratch, const EngramRankBatch& batch,
                   EngramHashLayout layout, RankCounts& counts, int rank) {
    if (batch.rows == 0) {
        counts.fill(0);
        return;
    }
    const DeviceGuard guard(scratch.device);
    const EngramRoutes routes{
        static_cast<uint32_t*>(scratch.requests.data()),
        static_cast<uint32_t*>(scratch.routes.data()),
        static_cast<uint32_t*>(scratch.counts.data()),
    };
    const auto* map = static_cast<const uint32_t*>(scratch.token_map.data());
    check_cuda(cudaMemsetAsync(routes.counts, 0, sizeof(counts), batch.stream),
               "reset DeepSeek V4.1 Engram request counts");
    check_cuda(engram_pack_requests(batch.ids_history, map, layout, batch.rows, rank, routes,
                                    batch.stream),
               "hash DeepSeek V4.1 Engram n-grams");
    check_cuda(cudaMemcpyAsync(counts.data(), routes.counts, sizeof(counts), cudaMemcpyDeviceToHost,
                               batch.stream),
               "read DeepSeek V4.1 Engram request counts");
}

void pack_responses(const RankScratch& scratch, Matrix shard, int count, cudaStream_t stream) {
    if (count == 0) {
        return;
    }
    const DeviceGuard guard(scratch.device);
    const auto* ids = static_cast<const uint32_t*>(scratch.incoming_ids.data());
    auto* outgoing = static_cast<EngramPackedRow*>(scratch.outgoing_rows.data());
    check_cuda(engram_pack_responses(ids, shard, outgoing, count, stream),
               "gather DeepSeek V4.1 Engram packed shard rows");
}

cudaError_t project_engram(const Operators& operators, const RankScratch& scratch,
                           Matrix projection, int rows, cudaStream_t stream) {
    const auto* input = static_cast<const uint16_t*>(scratch.gathered.data());
    auto* output = static_cast<uint16_t*>(scratch.projected.data());
    auto* packed = static_cast<uint8_t*>(scratch.projection_packed.data());
    for (int first = 0; first < rows;) {
        const int remaining = rows - first;
        int count = std::min(remaining, packed_projection_max_rows);
        if (remaining > count && remaining - count < packed_projection_min_rows) {
            count = remaining - packed_projection_min_rows;
        }
        const auto offset = static_cast<size_t>(first);
        auto* scales = packed + (static_cast<size_t>(count) * engram_input_width);
        const auto status = operators.linear_prefill_mxfp8(
            input + (offset * engram_input_width), projection, output + (offset * projection_width),
            count, packed, scales, stream);
        if (status != cudaSuccess) {
            return status;
        }
        first += count;
    }
    return cudaSuccess;
}

void apply_rank(const Operators& operators, const RankScratch& scratch,
                const EngramRankBatch& batch, const LayerWeights& weights, EngramOffsets offsets,
                int tile_rows) {
    const DeviceGuard guard(scratch.device);
    const auto* routes = static_cast<const uint32_t*>(scratch.routes.data());
    const auto* incoming = static_cast<const EngramPackedRow*>(scratch.incoming_rows.data());
    auto* residual = static_cast<uint16_t*>(batch.residual);
    for (int first = 0; first < batch.rows; first += tile_rows) {
        const int rows = std::min(tile_rows, batch.rows - first);
        const auto first_route = static_cast<size_t>(first) * engram_columns;
        check_cuda(engram_unpack(routes + first_route, batch.rows * engram_columns, offsets,
                                 weights.table, incoming, scratch.gathered.data(), rows,
                                 batch.stream),
                   "unpack DeepSeek V4.1 Engram rows in hash-column order");
        check_cuda(project_engram(operators, scratch, weights.projection, rows, batch.stream),
                   "project DeepSeek V4.1 Engram keys and value");
        const auto first_residual = static_cast<size_t>(first) * hc_streams * hidden_width;
        const auto* mask = batch.image_mask == nullptr ? nullptr : batch.image_mask + first;
        check_cuda(engram_gate(residual + first_residual, scratch.projected.data(),
                               weights.query_gain, weights.key_gain, mask, rows, batch.stream),
                   "apply DeepSeek V4.1 Engram residual gate");
    }
}
}

struct Engram::Storage {
    Operators operators;
    std::array<RankScratch, SGLANG_DEP_RANKS> scratch{};
    std::array<EngramHashLayout, engram_layers.size()> layouts = engram_hash_layouts();
    std::unique_ptr<WaveCounts, decltype(&cudaFreeHost)> counts{nullptr, &cudaFreeHost};
    const SglangDepV1* dep = nullptr;
    SglangDepGroupV1* group = nullptr;
    int max_rows = 0;
    int tile_rows = 0;
};

Engram::Engram(const Operators& operators, const Tokenizer& tokenizer,
               const std::array<const RankWeights*, SGLANG_DEP_RANKS>& weights,
               const std::array<int, SGLANG_DEP_RANKS>& devices, int max_rows,
               const SglangDepV1& dep, SglangDepGroupV1* group)
    : storage_(new Storage{operators}) {
    if (group == nullptr || dep.exchange == nullptr || max_rows <= 0 ||
        max_rows > std::numeric_limits<int>::max() / SGLANG_DEP_RANKS / engram_columns) {
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram DEP4 configuration");
    }
    auto& state = *storage_;
    state.dep = &dep;
    state.group = group;
    state.max_rows = max_rows;
    state.tile_rows = std::min(max_rows, projection_tile_rows);
    void* counts = nullptr;
    check_cuda(cudaMallocHost(&counts, sizeof(WaveCounts)), "allocate Engram pinned counts");
    state.counts.reset(std::construct_at(static_cast<WaveCounts*>(counts)));
    const auto map = engram_token_map(tokenizer);
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        auto& scratch = state.scratch[rank];
        for (size_t l = 0; l < engram_layers.size(); ++l) {
            const auto& layout = state.layouts[l];
            const auto begin = rank == 0 ? 0 : layout.shard_end[rank - 1];
            const auto table_rows = static_cast<int>(layout.shard_end[rank] - begin);
            scratch.layers[l] = layer_weights(engram_layers[l], *weights[rank], table_rows);
        }
        allocate_scratch(scratch, devices[rank], map, max_rows);
        reserve_exchange(rank, scratch, state.layouts, max_rows);
    }
}

Engram::~Engram() = default;

void Engram::apply(int layer, const WaveBatches& batches) {
    const auto* const layer_id = std::ranges::find(engram_layers, layer);
    if (layer_id == engram_layers.end()) {
        throw std::invalid_argument("DeepSeek V4.1 Engram layer is not present");
    }
    const size_t index = layer_id - engram_layers.begin();
    auto& state = *storage_;
    auto& counts = *state.counts;
    for (const auto& batch : batches) {
        if (batch.rows < 0 || batch.rows > state.max_rows || batch.stream == nullptr ||
            (batch.rows != 0 && (batch.ids_history == nullptr || batch.residual == nullptr))) {
            throw std::invalid_argument("Invalid DeepSeek V4.1 Engram rank batch");
        }
    }
    if (std::ranges::none_of(batches, [](const auto& batch) { return batch.rows != 0; })) {
        return;
    }
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        hash_requests(state.scratch[rank], batches[rank], state.layouts[index], counts[rank], rank);
    }
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        const DeviceGuard guard(state.scratch[rank].device);
        check_cuda(cudaStreamSynchronize(batches[rank].stream),
                   "synchronize DeepSeek V4.1 Engram request counts");
    }
    std::array<ExchangeLayout, SGLANG_DEP_RANKS> layouts{};
    Exchange exchanges{};
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        auto& scratch = state.scratch[rank];
        const auto& batch = batches[rank];
        auto& transfer = exchanges[rank];
        layouts[rank] = exchange_layout(rank, counts);
        transfer.stream = batch.stream;
        set_request_peers(transfer, scratch, layouts[rank], counts, batch, rank);
    }
    submit_exchange(*state.dep, state.group, exchanges);
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        auto& scratch = state.scratch[rank];
        pack_responses(scratch, scratch.layers[index].table, layouts[rank].received_requests,
                       batches[rank].stream);
        set_response_peers(exchanges[rank], scratch, layouts[rank], counts, rank);
    }
    submit_exchange(*state.dep, state.group, exchanges);
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        if (batches[rank].rows != 0) {
            const auto& scratch = state.scratch[rank];
            apply_rank(state.operators, scratch, batches[rank], scratch.layers[index],
                       layouts[rank].responses, state.tile_rows);
        }
    }
}

size_t Engram::device_bytes() const noexcept {
    size_t bytes = 0;
    for (const auto& rank : storage_->scratch) {
        bytes += rank.token_map.size() + rank.counts.size() + rank.routes.size() +
                 rank.requests.size() + rank.incoming_ids.size() + rank.outgoing_rows.size() +
                 rank.incoming_rows.size() + rank.gathered.size() + rank.projection_packed.size() +
                 rank.projected.size();
    }
    return bytes;
}

}
