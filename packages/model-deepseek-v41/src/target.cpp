#include "sglang/model_deepseek_v41/target.h"

#include "sglang/model_deepseek_v41/detail/attention/state.h"
#include "sglang/model_deepseek_v41/detail/decode_graph.h"
#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"
#include "sglang/model_deepseek_v41/detail/media.h"
#include "sglang/model_deepseek_v41/detail/megamoe.h"
#include "sglang/model_deepseek_v41/detail/mhc_prenorm.h"
#include "sglang/model_deepseek_v41/detail/runtime.h"
#include "sglang/model_deepseek_v41/detail/score.h"
#include "sglang/model_deepseek_v41/detail/vision/kernels.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/dspark/model.h"
#include "sglang/model_deepseek_v41/engram/engram.h"
#include "sglang/model_deepseek_v41/ffn/forward.h"
#include "sglang/model_deepseek_v41/ffn/mhc.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sglang::deepseek_v41 {
namespace {

constexpr int score_lanes = 24;
constexpr int score_decode_width = 6;
constexpr int score_batch_size = score_lanes * score_decode_width;
constexpr size_t row_bytes = size_t{hidden_width} * 2;
constexpr int first_tap = target_layers - 3;
constexpr std::array decode_buckets{1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 72, 96, 144};

constexpr bool has_engram(int32_t layer) {
    return layer == 1 || layer == 14;
}

struct Layer {
    MhcWeights attention;
    MhcWeights ffn;
    FfnWeights weights;
};

struct ScoreHead {
    explicit ScoreHead(Matrix matrix);
    void project(const Operators& operators, const void* input, void* output, int32_t rows,
                 cudaStream_t stream) const;

    Matrix weight;
};

ScoreHead::ScoreHead(Matrix matrix) : weight(matrix) {
    if (weight.format != WeightFormat::bf16 || weight.rows != vocabulary ||
        weight.cols != hidden_width)
        throw std::invalid_argument("Invalid DeepSeek target vocabulary weight");
}

void ScoreHead::project(const Operators& operators, const void* input, void* output, int32_t rows,
                        cudaStream_t stream) const {
    check_cuda(operators.linear_bf16(input, weight, output, rows, Scalar::bf16, stream),
               "Project DeepSeek target logits");
}

struct PinnedRelease {
    void operator()(void* data) const noexcept;
};

void PinnedRelease::operator()(void* data) const noexcept {
    static_cast<void>(cudaFreeHost(data));
}

struct PinnedSamples {
    std::array<OrdinarySample, score_lanes> inputs;
    std::array<int32_t, score_lanes> tokens;
};

struct TargetScoreBuffers {
    TargetScoreBuffers(int device, size_t lanes, bool use_draft);
    void reserve(int device, size_t capacity);
    size_t bytes() const noexcept;

    DeviceBuffer indices;
    DeviceBuffer residual;
    DeviceBuffer hidden;
    DeviceBuffer mix;
    DeviceBuffer bf16;
    DeviceBuffer logits;
};

TargetScoreBuffers::TargetScoreBuffers(int device, size_t lanes, bool use_draft) {
    reserve(device, lanes * (use_draft ? score_decode_width : 1));
}

void TargetScoreBuffers::reserve(int device, size_t capacity) {
    indices.reserve(device, capacity * sizeof(int32_t));
    residual.reserve(device, capacity * row_bytes * hc_streams);
    hidden.reserve(device, capacity * row_bytes);
    mix.reserve(device, capacity * hc_coefficients * sizeof(float));
    const size_t elements = capacity * vocabulary;
    bf16.reserve(device, elements * sizeof(uint16_t));
    logits.reserve(device, elements * sizeof(float));
}

size_t TargetScoreBuffers::bytes() const noexcept {
    return indices.size() + residual.size() + hidden.size() + mix.size() + bf16.size() +
           logits.size();
}

struct TargetWorkspace {
    explicit TargetWorkspace(int device);
    size_t bytes() const noexcept;

    TargetMhcPrenorm prenorm;
    DeviceBuffer ids;
    DeviceBuffer residual;
    DeviceBuffer input;
    DeviceBuffer output;
    DeviceBuffer attention_mix;
    DeviceBuffer ffn_mix;
    std::array<DeviceBuffer, 3> taps;
};

TargetWorkspace::TargetWorkspace(int device) : prenorm(device) {
}

size_t TargetWorkspace::bytes() const noexcept {
    size_t total = ids.size() + residual.size() + input.size() + output.size() +
                   attention_mix.size() + ffn_mix.size() + prenorm.device_bytes();
    for (const auto& tap : taps)
        total += tap.size();
    return total;
}
}

struct RankState {
    RankState(const Operators& ops, const RankWeights& weights, int rank, int lanes,
              int page_tokens, int page_capacity, bool use_draft);
    bool prepare(const TargetRankBatch& batch, int32_t padded_rows, const DecodeBucket* bucket);
    TargetGraphRun prepare_graphs(int32_t max_rows, bool capture);
    const DecodeBucket* decode_bucket(const TargetRankBatch& batch, bool replay,
                                      bool& retained) const;
    size_t graph_storage_size() const noexcept;
    void select_workspace(bool decode) noexcept;
    void reserve_compute(int32_t capacity, std::span<const int32_t> retained);
    void embed_tokens(int32_t count, std::span<const ImageSlice> images);
    void embed_images(std::span<const ImageSlice> images);
    const uint16_t* image_mask() const noexcept;
    void compact_upper_rows();
    void compact_buffer(int32_t width, DeviceBuffer& buffer, int32_t count,
                        const int32_t* indices) const;
    void input_mhc(const MhcWeights& weights, bool attention_branch, bool shifted, int32_t count);
    void forward_attention(int32_t layer, int32_t count, bool padded, bool retained_decode = false);
    void prepare_ffn(int32_t layer, int32_t count);
    void prepare_host_scores(size_t indices_bytes);
    void finish_mhc(const DeviceBuffer& mix, int32_t count, bool standalone);
    void tap(int32_t layer, int32_t count);
    float* launch_logits(std::span<const int32_t> selected,
                         std::span<const TargetScoreRange> host_ranges,
                         std::span<const OrdinarySample> ordinary, bool verify);
    void launch_samples(std::span<const OrdinarySample> ordinary);
    std::span<const int32_t> read_samples() const;
    std::span<const float> read_sample_logits(int32_t offset);
    std::span<const float> read_logits() const;
    void commit(std::span<const int32_t> ends, std::span<const TargetContext> contexts);
    size_t device_bytes() const noexcept;

    const Operators& operators;
    int device;
    int rows = 0;
    bool has_images = false;
    const Matrix& embed;
    const Matrix& norm;
    DeviceStream stream;
    const RankWeights& rank_weights;
    std::unique_ptr<VisionEncoder> vision;
    ScoreHead head;
    TargetWorkspace work;
    TargetWorkspace inactive_work;
    bool graph_workspace = false;
    TargetAttention attention;
    FfnWorkspace ffn;
    std::unique_ptr<DraftModel> draft;
    std::vector<Layer> layers;
    DeviceBuffer history;
    DeviceBuffer image_rows;
    DeviceBuffer retained_indices;
    TargetScoreBuffers scores;
    DeviceBuffer sample_inputs;
    DeviceBuffer sample_tokens;
    DeviceBuffer sample_tiles;
    std::unique_ptr<void, PinnedRelease> host_scores;
    std::unique_ptr<PinnedSamples, PinnedRelease> host_samples;
    std::unique_ptr<void, PinnedRelease> fallback_scores;
    bool scores_pending = false;
    size_t host_capacity = 0;
    size_t score_count = 0;
    size_t sample_count = 0;
    std::vector<DecodeBucket> graphs;
    int32_t graph_capacity = 0;
    uint32_t graph_resident = 0;
    std::optional<size_t> graph_storage;
    bool retained_verification = false;
};

RankState::RankState(const Operators& ops, const RankWeights& weights, int rank, int lanes,
                     int page_tokens, int page_capacity, bool use_draft)
    : operators(ops), device(weights.device()), embed(weights.at("embed.weight")),
      norm(weights.at("norm.weight")), stream(device), rank_weights(weights),
      head(weights.at("head.weight")), work(device), inactive_work(device),
      attention(weights, operators, lanes, page_tokens, page_capacity),
      scores(device, static_cast<size_t>(lanes), use_draft) {
    layers.reserve(target_layers);
    for (int layer = 0; layer < target_layers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer);
        layers.push_back({
            load_mhc(weights, prefix, MhcBranch::attention),
            load_mhc(weights, prefix, MhcBranch::ffn),
            load_ffn(weights, prefix, rank, &ops),
        });
    }
    if (use_draft)
        draft = std::make_unique<DraftModel>(operators, weights, rank, device, lanes, stream.get(),
                                             ffn);
}

bool RankState::prepare(const TargetRankBatch& batch, int32_t padded_rows,
                        const DecodeBucket* bucket) {
    const DeviceGuard guard(device);
    rows = static_cast<int>(batch.tokens.size());
    has_images = !batch.images.empty();
    select_workspace(bucket != nullptr);
    attention.prepare(batch.lanes, stream.get(), padded_rows, bucket != nullptr);
    if (rows == 0)
        return false;
    const auto count = std::max(rows, padded_rows);
    reserve_compute(count, attention.retained_rows());
    history.reserve(device, batch.history.size_bytes());
    check_cuda(cudaMemcpyAsync(work.ids.data(), batch.tokens.data(), batch.tokens.size_bytes(),
                               cudaMemcpyHostToDevice, stream.get()),
               "Upload target tokens");
    check_cuda(cudaMemcpyAsync(history.data(), batch.history.data(), batch.history.size_bytes(),
                               cudaMemcpyHostToDevice, stream.get()),
               "Upload Engram history");
    if (count > rows) {
        auto* padding = static_cast<int32_t*>(work.ids.data()) + rows;
        check_cuda(cudaMemsetAsync(padding, 0, (count - rows) * sizeof(int32_t), stream.get()),
                   "Pad DeepSeek target tokens");
    }
    if (bucket != nullptr && bucket->segments[0] && graph_storage == graph_storage_size()) {
        bucket->segments[0]->launch();
        return true;
    }
    embed_tokens(count, batch.images);
    return false;
}

void RankState::select_workspace(bool decode) noexcept {
    if (graph_workspace != decode) {
        std::swap(work, inactive_work);
        graph_workspace = decode;
    }
}

void RankState::reserve_compute(int32_t capacity, std::span<const int32_t> retained) {
    const auto count = static_cast<size_t>(capacity);
    work.ids.reserve(device, count * sizeof(int32_t));
    work.residual.reserve(device, count * row_bytes * hc_streams);
    work.input.reserve(device, count * row_bytes);
    work.output.reserve(device, count * row_bytes);
    work.attention_mix.reserve(device, count * hc_coefficients * sizeof(float));
    work.ffn_mix.reserve(device, count * hc_coefficients * sizeof(float));
    work.prenorm.reserve(capacity);
    if (draft) {
        const auto tap_rows = retained.empty() ? count : retained.size();
        for (auto& tap : work.taps)
            tap.reserve(device, tap_rows * row_bytes);
    }
}

size_t RankState::graph_storage_size() const noexcept {
    const auto& storage = graph_workspace ? work : inactive_work;
    return attention.graph_generation() + storage.bytes();
}

TargetGraphRun RankState::prepare_graphs(int32_t max_rows, bool capture) {
    const DeviceGuard guard(device);
    graph_capacity = max_rows;
    graphs.clear();
    graph_resident = 0;
    graph_storage.reset();
    if (max_rows == 0 || (!capture && !retained_verification))
        return {};
    if (capture) {
        select_workspace(true);
        attention.prepare({}, stream.get(), max_rows, true);
        reserve_compute(max_rows, {});
    }
    TargetGraphRun run{};
    for (const auto limit : decode_buckets) {
        const int32_t count = std::min(limit, max_rows);
        DecodeBucket bucket{};
        bucket.rows = count;
        bucket.retained_decode = retained_verification && attention.supports_retained_decode(count);
        if (capture) {
            attention.prepare({}, stream.get(), count, true);
            const auto captured = bucket.capture(
                device, stream.get(), kv_owner_layers.front(), [&](int32_t segment, bool retained) {
                    if (segment == 0) {
                        embed_tokens(count, {});
                    } else {
                        forward_attention(segment - 1, count, true, retained);
                        prepare_ffn(segment - 1, count);
                    }
                });
            run.captured_segments += captured;
            if (bucket.segments.back() || bucket.retained_decode)
                graph_resident += captured;
            else
                bucket.segments = {};
        }
        graphs.push_back(std::move(bucket));
        if (count == max_rows)
            break;
    }
    if (capture)
        graph_storage = graph_storage_size();
    run.resident_segments = graph_resident;
    return run;
}

const DecodeBucket* RankState::decode_bucket(const TargetRankBatch& batch, bool replay,
                                             bool& retained) const {
    if (batch.tokens.empty() || !batch.images.empty() || (!replay && !batch.full_verification))
        return nullptr;
    const auto first = std::ranges::find_if(graphs, [&](const auto& bucket) {
        return std::cmp_greater_equal(bucket.rows, batch.tokens.size());
    });
    if (first == graphs.end())
        return nullptr;
    retained = retained_verification && batch.full_verification &&
               attention.can_replay_retained_decode(first->rows, batch.tokens.size(), batch.lanes);
    if (retained)
        return &*first;
    if (!replay)
        return nullptr;
    const auto ordinary = std::find_if(
        first, graphs.end(), [](const auto& bucket) { return bucket.segments.back() != nullptr; });
    return ordinary == graphs.end() ? nullptr : &*ordinary;
}

const uint16_t* RankState::image_mask() const noexcept {
    return has_images ? static_cast<const uint16_t*>(image_rows.data()) : nullptr;
}

void RankState::embed_images(std::span<const ImageSlice> images) {
    auto* const active = stream.get();
    const size_t mask_bytes = static_cast<size_t>(rows) * sizeof(uint16_t);
    image_rows.reserve(device, mask_bytes);
    auto* mask = static_cast<uint16_t*>(image_rows.data());
    check_cuda(cudaMemsetAsync(mask, 0, mask_bytes, active), "Clear DeepSeek image row mask");
    auto* target = static_cast<uint8_t*>(work.input.data());
    for (const auto& slice : images) {
        auto& image = *slice.image;
        if (image.embedding.data() == nullptr) {
            const auto& input = *image.input;
            image.embedding.reserve(device, static_cast<size_t>(input.rows) * row_bytes);
            vision->encode(input.patches, {&input.grid, 1}, image.embedding.data(), active);
        }
        const auto* source = static_cast<const uint8_t*>(image.embedding.data());
        check_cuda(cudaMemcpyAsync(target + (slice.target * row_bytes),
                                   source + (slice.source * row_bytes), slice.rows * row_bytes,
                                   cudaMemcpyDeviceToDevice, active),
                   "Insert DeepSeek image embedding rows");
        check_cuda(
            cudaMemsetAsync(mask + slice.target, 0xff, slice.rows * sizeof(uint16_t), active),
            "Mark DeepSeek image rows");
    }
}

void RankState::embed_tokens(int32_t count, std::span<const ImageSlice> images) {
    check_cuda(operators.embedding(embed.data, vocabulary, hidden_width,
                                   static_cast<int32_t*>(work.ids.data()), work.input.data(), count,
                                   stream.get()),
               "Embed target tokens");
    if (!images.empty())
        embed_images(images);
    check_cuda(operators.mhc_expand(work.input.data(), work.residual.data(),
                                    static_cast<float*>(work.ffn_mix.data()), count, hidden_width,
                                    stream.get()),
               "Expand target residual");
    work.prenorm.initial(operators, layers.front().attention, work.input.data(),
                         static_cast<float*>(work.attention_mix.data()), count, stream.get());
}

void RankState::compact_buffer(int32_t width, DeviceBuffer& buffer, int32_t count,
                               const int32_t* indices) const {
    const size_t bytes = static_cast<size_t>(width) * sizeof(uint16_t);
    const auto batch = static_cast<int32_t>(work.output.size() / bytes);
    auto* destination = static_cast<uint8_t*>(buffer.data());
    for (int32_t first = 0; first < count; first += batch) {
        const auto kept = std::min(batch, count - first);
        check_cuda(operators.gather_rows(destination, indices + first, work.output.data(), kept,
                                         width, stream.get()),
                   "Gather retained DeepSeek target rows");
        check_cuda(cudaMemcpyAsync(destination + (first * bytes), work.output.data(), kept * bytes,
                                   cudaMemcpyDeviceToDevice, stream.get()),
                   "Compact retained DeepSeek target rows");
    }
}

void RankState::compact_upper_rows() {
    const auto retained = attention.retained_rows();
    if (retained.empty())
        return;
    auto* const active = stream.get();
    attention.write_upper_prefill_cache(work.input.data(), active);
    const DeviceBuffer* index_buffer = &work.ids;
    if (has_images) {
        retained_indices.reserve(device, retained.size_bytes());
        index_buffer = &retained_indices;
    }
    auto* indices = static_cast<int32_t*>(index_buffer->data());
    check_cuda(cudaMemcpyAsync(indices, retained.data(), retained.size_bytes(),
                               cudaMemcpyHostToDevice, active),
               "Upload retained DeepSeek target row indices");
    const auto count = static_cast<int32_t>(retained.size());
    compact_buffer(hc_streams * hidden_width, work.residual, count, indices);
    compact_buffer(2 * hc_coefficients, work.attention_mix, count, indices);
    if (has_images) {
        compact_buffer(sizeof(int32_t) / sizeof(uint16_t), work.ids, count, indices);
        compact_buffer(sizeof(std::array<int32_t, 4>) / sizeof(uint16_t), history, count, indices);
        compact_buffer(1, image_rows, count, indices);
    }
    check_cuda(operators.gather_rows(work.input.data(), indices, work.output.data(), count,
                                     hidden_width, active),
               "Gather retained DeepSeek attention input");
    check_cuda(cudaMemcpyAsync(work.input.data(), work.output.data(),
                               static_cast<size_t>(count) * row_bytes, cudaMemcpyDeviceToDevice,
                               active),
               "Compact retained DeepSeek attention input");
    rows = count;
}

void RankState::input_mhc(const MhcWeights& weights, bool attention_branch, bool shifted,
                          int32_t count) {
    const auto& prior = attention_branch ? work.ffn_mix : work.attention_mix;
    const auto& mix = attention_branch ? work.attention_mix : work.ffn_mix;
    const MhcPrenormBatch batch{
        work.residual.data(),
        static_cast<const float*>(prior.data()),
        static_cast<float*>(mix.data()),
        work.input.data(),
        count,
        stream.get(),
    };
    if (shifted)
        work.prenorm.shifted(weights, batch);
    else
        work.prenorm.delayed(weights, batch);
}

void RankState::forward_attention(int32_t layer, int32_t count, bool padded, bool retained_decode) {
    tap(layer, count);
    if (layer > 0)
        input_mhc(layers[layer].attention, true, !has_engram(layer), count);
    if (!padded && layer == upper_prefill_layer())
        compact_upper_rows();
    attention.forward_layer(layer, work.input.data(), work.output.data(), stream.get(),
                            retained_decode);
}

void RankState::prepare_ffn(int32_t layer, int32_t count) {
    const MhcPrenormBatch batch{
        work.residual.data(),
        static_cast<const float*>(work.attention_mix.data()),
        static_cast<float*>(work.ffn_mix.data()),
        work.input.data(),
        count,
        stream.get(),
    };
    if (TargetMhcPrenorm::shifted_post(layers[layer].ffn, batch, work.output.data(),
                                       work.residual.data()))
        return;
    finish_mhc(work.attention_mix, count, false);
    input_mhc(layers[layer].ffn, false, true, count);
}

void RankState::finish_mhc(const DeviceBuffer& mix, int32_t count, bool standalone) {
    const auto post = standalone ? &Operators::mhc_post_standalone : &Operators::mhc_post;
    check_cuda((operators.*post)(work.output.data(), work.residual.data(),
                                 static_cast<const float*>(mix.data()), work.residual.data(), count,
                                 hidden_width, stream.get()),
               "Expand DeepSeek sublayer output");
}

void RankState::tap(int32_t layer, int32_t count) {
    if (!draft || layer < first_tap)
        return;
    check_cuda(operators.mhc_mean(work.residual.data(), work.taps[layer - first_tap].data(), count,
                                  hidden_width, hidden_width, stream.get()),
               "Read target DSpark context");
}

void RankState::prepare_host_scores(size_t indices_bytes) {
    const size_t requested_rows = score_count / vocabulary;
    if (host_scores && requested_rows <= host_capacity)
        return;
    const size_t rows_to_keep =
        requested_rows == 0
            ? 0
            : std::max(requested_rows,
                       std::min(static_cast<size_t>(score_batch_size),
                                std::max(static_cast<size_t>(score_lanes), 2 * host_capacity)));
    const size_t host_bytes = indices_bytes + (rows_to_keep * vocabulary * sizeof(float));
    void* staging = nullptr;
    check_cuda(cudaMallocHost(&staging, host_bytes), "Allocate pinned DeepSeek scores");
    host_scores.reset(staging);
    host_capacity = rows_to_keep;
}

float* RankState::launch_logits(std::span<const int32_t> selected,
                                std::span<const TargetScoreRange> host_ranges,
                                std::span<const OrdinarySample> ordinary, bool verify) {
    if (selected.size() > score_batch_size)
        throw std::invalid_argument("Too many target score rows");
    score_count = 0;
    sample_count = ordinary.size();
    scores_pending = !selected.empty();
    if (!scores_pending)
        return nullptr;
    for (const auto& range : host_ranges)
        score_count += range.count * vocabulary;
    const DeviceGuard guard(device);
    const auto count = static_cast<int32_t>(selected.size());
    auto* const active = stream.get();
    const size_t indices_bytes = score_batch_size * sizeof(int32_t);
    prepare_host_scores(indices_bytes);
    auto* staging = static_cast<uint8_t*>(host_scores.get());
    std::ranges::transform(selected, reinterpret_cast<int32_t*>(staging),
                           [&](int32_t row) { return attention.retained_row(row); });
    scores.reserve(device, selected.size());
    check_cuda(cudaMemcpyAsync(scores.indices.data(), staging, selected.size_bytes(),
                               cudaMemcpyHostToDevice, active),
               "Upload target output rows");
    const auto* indices = static_cast<const int32_t*>(scores.indices.data());
    check_cuda(operators.gather_rows(work.residual.data(), indices, scores.residual.data(), count,
                                     hc_streams * hidden_width, active),
               "Select target residual rows");
    check_cuda(operators.gather_rows(work.ffn_mix.data(), indices, scores.mix.data(), count,
                                     2 * hc_coefficients, active),
               "Select target mHC mix rows");
    check_cuda(operators.mhc_pre(scores.residual.data(),
                                 static_cast<const float*>(scores.mix.data()), scores.hidden.data(),
                                 count, hidden_width, active),
               "Collapse target rows");
    check_cuda(operators.rms_norm(scores.hidden.data(), norm.data, scores.hidden.data(), count,
                                  hidden_width, rms_epsilon, active),
               "Normalize target outputs");
    head.project(operators, scores.hidden.data(), scores.bf16.data(), count, active);
    if (!ordinary.empty())
        launch_samples(ordinary);
    if (score_count == 0 && !verify)
        return nullptr;
    auto* const logits = static_cast<float*>(scores.logits.data());
    check_cuda(widen_target_scores(scores.bf16.data(), logits, count, active),
               "Widen DeepSeek target logits for sampling");
    auto* destination = reinterpret_cast<float*>(staging + indices_bytes);
    for (const auto& range : host_ranges) {
        const size_t elements = range.count * vocabulary;
        check_cuda(cudaMemcpyAsync(destination, logits + (range.offset * vocabulary),
                                   elements * sizeof(float), cudaMemcpyDeviceToHost, active),
                   "Read target logits");
        destination += elements;
    }
    return logits;
}

void RankState::launch_samples(std::span<const OrdinarySample> ordinary) {
    if (!host_samples) {
        void* staging = nullptr;
        check_cuda(cudaMallocHost(&staging, sizeof(PinnedSamples)), "Allocate sampler staging");
        host_samples.reset(static_cast<PinnedSamples*>(staging));
    }
    const bool stochastic =
        std::ranges::any_of(ordinary, [](const auto& item) { return !item.greedy; });
    std::ranges::copy(ordinary, host_samples->inputs.begin());
    auto* active = stream.get();
    check_cuda(cudaMemcpyAsync(sample_inputs.data(), host_samples->inputs.data(),
                               ordinary.size_bytes(), cudaMemcpyHostToDevice, active),
               "Upload ordinary sampling inputs");
    const OrdinarySampling batch{
        static_cast<const uint16_t*>(scores.bf16.data()),
        static_cast<const OrdinarySample*>(sample_inputs.data()),
        static_cast<int32_t*>(sample_tokens.data()),
        sample_tiles.data(),
        stochastic ? static_cast<float*>(scores.logits.data()) : nullptr,
    };
    check_cuda(sample_ordinary(batch, static_cast<int32_t>(ordinary.size()), active),
               "Sample ordinary DeepSeek tokens");
    check_cuda(cudaMemcpyAsync(host_samples->tokens.data(), sample_tokens.data(),
                               ordinary.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, active),
               "Read ordinary DeepSeek tokens");
}

std::span<const int32_t> RankState::read_samples() const {
    if (sample_count == 0)
        return {};
    return {host_samples->tokens.data(), sample_count};
}

std::span<const float> RankState::read_sample_logits(int32_t offset) {
    constexpr size_t bytes = size_t{vocabulary} * sizeof(float);
    const DeviceGuard guard(device);
    if (!fallback_scores) {
        void* staging = nullptr;
        check_cuda(cudaMallocHost(&staging, bytes), "Allocate ordinary fallback scores");
        fallback_scores.reset(staging);
    }
    auto* active = stream.get();
    const size_t row = static_cast<size_t>(offset) * vocabulary;
    const auto* bf16 = static_cast<const uint16_t*>(scores.bf16.data()) + row;
    check_cuda(widen_target_scores(bf16, static_cast<float*>(scores.logits.data()), 1, active),
               "Widen ordinary fallback scores");
    check_cuda(cudaMemcpyAsync(fallback_scores.get(), scores.logits.data(), bytes,
                               cudaMemcpyDeviceToHost, active),
               "Read ordinary fallback scores");
    stream.synchronize();
    return {static_cast<const float*>(fallback_scores.get()), vocabulary};
}

std::span<const float> RankState::read_logits() const {
    if (scores_pending)
        stream.synchronize();
    if (score_count == 0)
        return {};
    const auto* staging = static_cast<const uint8_t*>(host_scores.get());
    return {reinterpret_cast<const float*>(staging + (score_batch_size * sizeof(int32_t))),
            score_count};
}

void RankState::commit(std::span<const int32_t> ends, std::span<const TargetContext> contexts) {
    const DeviceGuard guard(device);
    attention.commit(ends, stream.get());
    if (!draft)
        return;
    std::array<DraftContext, lane_limit> pending{};
    size_t count = 0;
    for (const auto& context : contexts) {
        if (context.count == 0)
            continue;
        const int32_t skipped = std::max(context.count - draft_window, 0);
        const auto retained = attention.retained_row(context.row + skipped);
        std::array<const void*, 3> views{};
        for (size_t tap = 0; tap < views.size(); ++tap)
            views[tap] =
                static_cast<const uint8_t*>(work.taps[tap].data()) + (retained * row_bytes);
        pending[count++] = {
            views,
            context.lane,
            context.position + skipped,
            context.count - skipped,
        };
    }
    draft->record_context({pending.data(), count});
}

size_t RankState::device_bytes() const noexcept {
    size_t bytes = attention.device_bytes() + history.size() + work.bytes() +
                   inactive_work.bytes() + scores.bytes() + ffn.device_bytes() +
                   sample_inputs.size() + sample_tokens.size() + sample_tiles.size();
    bytes += image_rows.size() + retained_indices.size();
    if (vision)
        bytes += vision->device_bytes();
    for (const auto& layer : layers) {
        bytes += layer.weights.routed.size() + layer.weights.routed_maps.size();
    }
    if (draft)
        bytes += draft->device_bytes();
    return bytes;
}

namespace {

struct TargetLayout {
    int32_t lanes;
    int32_t page_tokens;
    int32_t page_capacity;
    int32_t max_rows;
    bool draft;
};

}

struct TargetState {
    TargetState(const Checkpoint& checkpoint, const Tokenizer& tokenizer,
                const Operators& operators, const SglangDepV1& api, SglangDepGroupV1* transport,
                const TargetLayout& layout);
    void inject_engram(int32_t index);
    void layer(int32_t index, const std::array<const DecodeBucket*, dep_ranks>& selected,
               const std::array<bool, dep_ranks>& retained_decode,
               std::array<TargetGraphRun, dep_ranks>& graph_runs);

    const SglangDepV1* dep;
    SglangDepGroupV1* group;
    std::array<std::unique_ptr<RankState>, dep_ranks> ranks;
    std::unique_ptr<Engram> engram;
    std::unique_ptr<MegaMoeWorkspace> mega_ffn;
};

TargetState::TargetState(const Checkpoint& checkpoint, const Tokenizer& tokenizer,
                         const Operators& operators, const SglangDepV1& api,
                         SglangDepGroupV1* transport, const TargetLayout& layout)
    : dep(&api), group(transport) {
    std::array<const RankWeights*, dep_ranks> weights{};
    std::array<int, dep_ranks> devices{};
    std::array<cudaStream_t, dep_ranks> streams{};
    for (int rank = 0; rank < dep_ranks; ++rank) {
        weights[rank] = &checkpoint.rank(rank);
        devices[rank] = weights[rank]->device();
        ranks[rank] =
            std::make_unique<RankState>(operators, *weights[rank], rank, layout.lanes,
                                        layout.page_tokens, layout.page_capacity, layout.draft);
        streams[rank] = ranks[rank]->stream.get();
    }
    engram = std::make_unique<Engram>(operators, tokenizer, weights, devices, layout.max_rows, api,
                                      group);
    if (checkpoint.target_ffn() == TargetFfn::mega_moe) {
        mega_ffn = std::make_unique<MegaMoeWorkspace>(devices, streams, layout.draft);
        for (int layer = 0; layer < target_layers; ++layer) {
            std::array<const MegaMoeWeights*, dep_ranks> packed{};
            for (int rank = 0; rank < dep_ranks; ++rank)
                packed[rank] = ranks[rank]->layers[layer].weights.packed;
            mega_ffn->bind(layer, packed, devices);
        }
        if (layout.draft) {
            std::array<DraftModel*, dep_ranks> drafts{};
            for (int i = 0; i < dep_ranks; ++i)
                drafts[i] = ranks[i]->draft.get();
            DraftModel::bind_ffn(*mega_ffn, drafts);
        }
    }
}

void TargetState::inject_engram(int32_t index) {
    std::array<EngramRankBatch, dep_ranks> batches{};
    for (size_t i = 0; i < ranks.size(); ++i) {
        const auto& rank = *ranks[i];
        batches[i] = {
            static_cast<const int32_t*>(rank.history.data()),
            rank.work.residual.data(),
            rank.rows,
            rank.stream.get(),
            rank.image_mask(),
        };
    }
    engram->apply(index, batches);
}

void TargetState::layer(int32_t index, const std::array<const DecodeBucket*, dep_ranks>& selected,
                        const std::array<bool, dep_ranks>& retained_decode,
                        std::array<TargetGraphRun, dep_ranks>& graph_runs) {
    if (has_engram(index))
        inject_engram(index);
    std::array<FfnRank, dep_ranks> ffn{};
    for (size_t i = 0; i < ranks.size(); ++i) {
        auto& rank = *ranks[i];
        const auto& layer = rank.layers[index];
        const auto* bucket = selected[i];
        const bool retained = retained_decode[i] && index >= kv_owner_layers.front();
        const DecodeGraph* segment = nullptr;
        if (bucket != nullptr)
            segment = retained ? bucket->retained[index].get() : bucket->segments[index + 1].get();
        auto& run = graph_runs[i];
        if (rank.rows != 0 && segment != nullptr) {
            segment->launch();
            run.retained_replayed_layers += static_cast<uint32_t>(retained);
            ++run.replayed_layers;
            ++run.replayed_segments;
        } else if (rank.rows != 0) {
            const DeviceGuard guard(rank.device);
            const auto count = std::max(static_cast<int32_t>(run.bucket_rows), rank.rows);
            rank.forward_attention(index, count, run.bucket_rows != 0, retained);
            rank.prepare_ffn(index, count);
            run.retained_eager_layers += static_cast<uint32_t>(retained);
        }
        ffn[i] = {
            &layer.weights,          &rank.ffn,       rank.device,
            rank.stream.get(),       rank.rows,       rank.work.input.data(),
            rank.work.output.data(), &rank.operators, rank.image_mask(),
        };
        if (index < upper_prefill_layer())
            ffn[i].output_capacity = static_cast<int>(rank.work.output.size() / row_bytes);
    }
    if (mega_ffn != nullptr)
        mega_ffn->forward(index, ffn);
    else
        forward_ffn(*dep, group, ffn);
    const int32_t next = index + 1;
    const bool standalone = has_engram(next) || next == target_layers;
    for (const auto& rank : ranks) {
        if (rank->rows != 0) {
            const DeviceGuard guard(rank->device);
            rank->finish_mhc(rank->work.ffn_mix, rank->rows, standalone);
        }
    }
}

TargetModel::TargetModel(const Checkpoint& checkpoint, const Tokenizer& tokenizer,
                         const Operators& operators, const SglangDepV1& api,
                         SglangDepGroupV1* group, int32_t lanes, int32_t page_tokens,
                         int32_t page_capacity, int32_t max_rows, bool draft)
    : state_(std::make_unique<TargetState>(
          checkpoint, tokenizer, operators, api, group,
          TargetLayout{lanes, page_tokens, page_capacity, max_rows, draft})) {
}

TargetModel::~TargetModel() = default;

void TargetModel::allocate_pages(int32_t capacity) {
    for (const auto& rank : state_->ranks)
        rank->attention.allocate_pages(capacity);
}

void TargetModel::reserve_workspace(int32_t rows) {
    for (const auto& rank : state_->ranks) {
        const DeviceGuard guard(rank->device);
        rank->select_workspace(false);
        rank->reserve_compute(rows, {});
        const auto count = static_cast<size_t>(rows);
        rank->history.reserve(rank->device, count * sizeof(std::array<int32_t, 4>));
        rank->image_rows.reserve(rank->device, count * sizeof(uint16_t));
        rank->retained_indices.reserve(rank->device, count * sizeof(int32_t));
        rank->sample_inputs.reserve(rank->device, sizeof(PinnedSamples::inputs));
        rank->sample_tokens.reserve(rank->device, sizeof(PinnedSamples::tokens));
        rank->sample_tiles.reserve(rank->device, ordinary_sampling_tile_bytes(score_lanes));
        rank->vision = std::make_unique<VisionEncoder>(rank->rank_weights);
        rank->vision->reserve_workspace();
        rank->attention.reserve_workspace(rows, rank->stream.get());
        rank->scores.reserve(rank->device, target_prompt_score_rows);
        if (state_->mega_ffn != nullptr) {
            MegaMoeWorkspace::reserve_routes({
                &rank->layers.front().weights,
                &rank->ffn,
                rank->device,
                rank->stream.get(),
                rows,
                nullptr,
                nullptr,
                &rank->operators,
            });
        } else {
            reserve_ffn_workspace(rank->ffn, rank->layers.front().weights, {rank->device, rows});
        }
        if (rank->draft)
            rank->draft->reserve_workspace();
    }
}

void TargetModel::prepare_transport() {
    std::array<SglangDepRankExchangeV1, dep_ranks> transfers{};
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const auto& state = *state_->ranks[rank];
        const DeviceGuard guard(state.device);
        auto* const stream = state.stream.get();
        const auto* input = static_cast<const uint8_t*>(state.work.input.data());
        auto* output = static_cast<uint8_t*>(state.work.output.data());
        check_cuda(cudaMemsetAsync(state.work.input.data(), 0, 1, stream),
                   "Initialize DeepSeek DEP transport probe");
        transfers[rank].stream = stream;
        for (int peer = 0; peer < dep_ranks; ++peer) {
            if (peer != rank)
                transfers[rank].peers[peer] = {input, 1, output + peer, 1};
        }
    }
    SglangErrorV1 error{};
    if (state_->dep->exchange(state_->group, transfers.data(), &error) != 0 ||
        state_->dep->quiesce(state_->group, &error) != 0)
        throw std::runtime_error(error.message);
}

size_t TargetModel::workspace_reserve(TargetWorkspaceShape shape) const {
    const auto count = static_cast<size_t>(shape.rows);
    const auto lanes = static_cast<size_t>(shape.lanes);
    const auto image_halo = 2 * lanes * (vision::max_image_rows - 1);
    const auto largest_image = static_cast<size_t>(vision::max_image_rows) * row_bytes;
    return ((count + image_halo) * row_bytes) + (lanes * largest_image);
}

std::array<TargetGraphRun, dep_ranks>
TargetModel::prepare_decode_graphs(int32_t max_rows, bool capture, bool retained_verification) {
    if (max_rows < 0 || max_rows > decode_buckets.back())
        throw std::invalid_argument("Invalid DeepSeek target graph capacity");
    std::array<TargetGraphRun, dep_ranks> runs{};
    for (size_t rank = 0; rank < runs.size(); ++rank) {
        auto& state = *state_->ranks[rank];
        state.retained_verification = retained_verification;
        if (retained_verification)
            state.attention.reserve_retained_decode(max_rows);
        runs[rank] = state.prepare_graphs(max_rows, capture);
    }
    return runs;
}

std::array<TargetGraphRun, dep_ranks>
TargetModel::forward(const std::array<TargetRankBatch, dep_ranks>& batches,
                     bool pure_decode_graph) {
    std::array<TargetGraphRun, dep_ranks> runs{};
    std::array<const DecodeBucket*, dep_ranks> selected{};
    std::array<bool, dep_ranks> retained_decode{};
    for (size_t i = 0; i < batches.size(); ++i) {
        auto& rank = *state_->ranks[i];
        const auto& batch = batches[i];
        const bool replay = pure_decode_graph && rank.graph_storage && batch.images.empty() &&
                            !batch.tokens.empty() &&
                            decode_graph_eligible(batch.lanes, rank.graph_capacity);
        if (replay && rank.graph_storage != rank.graph_storage_size())
            runs[i] = rank.prepare_graphs(rank.graph_capacity, true);
        const auto* bucket = rank.decode_bucket(batch, replay, retained_decode[i]);
        const auto padded_rows = bucket == nullptr ? 0 : bucket->rows;
        selected[i] = replay ? bucket : nullptr;
        runs[i].bucket_rows = static_cast<uint32_t>(padded_rows);
        runs[i].resident_segments = rank.graph_resident;
        if (!rank.prepare(batch, padded_rows, selected[i]))
            selected[i] = nullptr;
        runs[i].replayed_segments += static_cast<uint32_t>(selected[i] != nullptr);
    }
    for (int32_t layer = 0; layer < target_layers; ++layer)
        state_->layer(layer, selected, retained_decode, runs);
    return runs;
}

std::span<const float> TargetModel::logits(int32_t rank, std::span<const int32_t> rows) {
    const TargetScoreRange all{0, rows.size()};
    launch_logits(rank, rows, {&all, 1});
    return read_logits(rank);
}

float* TargetModel::launch_logits(int32_t rank, std::span<const int32_t> rows,
                                  std::span<const TargetScoreRange> host_ranges,
                                  std::span<const OrdinarySample> ordinary, bool verify) {
    return state_->ranks[rank]->launch_logits(rows, host_ranges, ordinary, verify);
}

std::span<const float> TargetModel::read_logits(int32_t rank) {
    return state_->ranks[rank]->read_logits();
}

std::span<const int32_t> TargetModel::read_samples(int32_t rank) const {
    return state_->ranks[rank]->read_samples();
}

std::span<const float> TargetModel::read_sample_logits(int32_t rank, int32_t offset) {
    return state_->ranks[rank]->read_sample_logits(offset);
}

void TargetModel::commit(int32_t rank, std::span<const int32_t> ends,
                         std::span<const TargetContext> contexts) {
    state_->ranks[rank]->commit(ends, contexts);
}

void TargetModel::restore_media_root(int32_t rank, int32_t lane, int32_t slot, int32_t replay,
                                     int32_t hit) {
    const auto& state = *state_->ranks[rank];
    state_->ranks[rank]->attention.restore_media_root(lane, {slot, replay}, hit,
                                                      state.stream.get());
}

std::array<DraftModel*, dep_ranks> TargetModel::draft() const noexcept {
    std::array<DraftModel*, dep_ranks> result{};
    for (size_t rank = 0; rank < result.size(); ++rank)
        result[rank] = state_->ranks[rank]->draft.get();
    return result;
}

AttentionMemory TargetModel::attention_memory(int32_t rank) const noexcept {
    return state_->ranks[rank]->attention.memory();
}

size_t TargetModel::device_bytes() const noexcept {
    size_t bytes = state_->engram->device_bytes();
    if (state_->mega_ffn != nullptr)
        bytes += state_->mega_ffn->bytes();
    for (const auto& rank : state_->ranks)
        bytes += rank->device_bytes();
    return bytes;
}

std::array<cudaStream_t, dep_ranks> TargetModel::streams() const noexcept {
    std::array<cudaStream_t, dep_ranks> streams{};
    for (size_t rank = 0; rank < streams.size(); ++rank)
        streams[rank] = state_->ranks[rank]->stream.get();
    return streams;
}

void TargetModel::synchronize() const {
    for (const auto& rank : state_->ranks)
        rank->stream.synchronize();
}

}
