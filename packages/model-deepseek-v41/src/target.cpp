#include "sglang/model_deepseek_v41/target.h"

#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"
#include "sglang/model_deepseek_v41/detail/mhc_prenorm.h"
#include "sglang/model_deepseek_v41/detail/runtime.h"
#include "sglang/model_deepseek_v41/detail/score.h"
#include "sglang/model_deepseek_v41/detail/shifted_mhc.h"
#include "sglang/model_deepseek_v41/detail/wide_mhc.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/dspark/model.h"
#include "sglang/model_deepseek_v41/engram/engram.h"
#include "sglang/model_deepseek_v41/ffn/forward.h"
#include "sglang/model_deepseek_v41/ffn/mhc.h"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace sglang::deepseek_v41 {
namespace {

constexpr int score_lanes = 24;
constexpr int score_decode_width = 6;
constexpr int score_batch_size = score_lanes * score_decode_width;
constexpr size_t blas_workspace_bytes = size_t{4} * 1024 * 1024;
constexpr size_t row_bytes = size_t{hidden_width} * 2;
constexpr int first_tap = target_layers - 3;

constexpr bool has_engram(int32_t layer) {
    return layer == 1 || layer == 14;
}

struct Layer {
    MhcWeights attention;
    MhcWeights ffn;
    FfnWeights weights;
    DeviceBuffer attention_fragments;
    DeviceBuffer ffn_fragments;
};

void check_blas(cublasStatus_t result, const char* operation) {
    if (result != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(result));
}

struct ScoreHead {
    ScoreHead(int ordinal, cudaStream_t stream, Matrix matrix);
    ~ScoreHead();
    ScoreHead(const ScoreHead&) = delete;
    ScoreHead& operator=(const ScoreHead&) = delete;
    ScoreHead(ScoreHead&&) = delete;
    ScoreHead& operator=(ScoreHead&&) = delete;
    void project(const void* input, void* output, int32_t rows) const;

    int device;
    Matrix weight;
    DeviceBuffer workspace;
    cublasHandle_t handle = nullptr;
};

ScoreHead::ScoreHead(int ordinal, cudaStream_t stream, Matrix matrix)
    : device(ordinal), weight(matrix), workspace(device, blas_workspace_bytes) {
    if (weight.format != WeightFormat::bf16 || weight.rows != vocabulary ||
        weight.cols != hidden_width)
        throw std::invalid_argument("Invalid DeepSeek target vocabulary weight");
    const DeviceGuard guard(device);
    check_blas(cublasCreate(&handle), "Create DeepSeek score handle");
    try {
        check_blas(cublasSetStream(handle, stream), "Bind DeepSeek score stream");
        check_blas(cublasSetWorkspace(handle, workspace.data(), workspace.size()),
                   "Bind DeepSeek score workspace");
    } catch (...) {
        static_cast<void>(cublasDestroy(handle));
        throw;
    }
}

ScoreHead::~ScoreHead() {
    int previous = -1;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device) == cudaSuccess) {
        static_cast<void>(cublasDestroy(handle));
        static_cast<void>(cudaSetDevice(previous));
    }
}

void ScoreHead::project(const void* input, void* output, int32_t rows) const {
    const float alpha = 1.0F;
    const float beta = 0.0F;
    check_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, vocabulary, rows, hidden_width,
                            &alpha, weight.data, CUDA_R_16BF, hidden_width, input, CUDA_R_16BF,
                            hidden_width, &beta, output, CUDA_R_16BF, vocabulary,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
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
}

struct RankState {
    RankState(const RankWeights& weights, int rank, int lanes, int page_tokens, int page_capacity,
              bool use_draft);
    void prepare(const TargetRankBatch& batch);
    void compact_upper_rows();
    void compact_buffer(int32_t width, DeviceBuffer& buffer, int32_t count) const;
    void input_mhc(const MhcWeights& weights) const;
    void delayed_mhc(const MhcWeights& weights);
    void shift_mhc(const MhcWeights& weights, const DeviceBuffer& fragments);
    bool can_shift_mhc() const noexcept;
    bool shift_attention(int32_t layer) const;
    void prepare_host_scores(size_t indices_bytes);
    void finish_mhc(bool standalone);
    void tap(int32_t layer);
    float* launch_logits(std::span<const int32_t> selected,
                         std::span<const TargetScoreRange> host_ranges,
                         std::span<const OrdinarySample> ordinary, bool verify);
    void launch_samples(std::span<const OrdinarySample> ordinary);
    std::span<const int32_t> read_samples() const;
    std::span<const float> read_sample_logits(int32_t offset);
    std::span<const float> read_logits() const;
    void commit(std::span<const int32_t> ends, std::span<const TargetContext> contexts);
    size_t device_bytes() const noexcept;

    int device;
    int rows = 0;
    const Matrix& embed;
    const Matrix& norm;
    DeviceStream stream;
    ScoreHead head;
    TargetMhcPrenorm prenorm;
    ShiftedMhc shifted_mhc;
    WideMhc wide_mhc;
    TargetAttention attention;
    FfnWorkspace ffn;
    std::unique_ptr<DraftModel> draft;
    std::vector<Layer> layers;
    DeviceBuffer ids;
    DeviceBuffer history;
    DeviceBuffer residual;
    DeviceBuffer input;
    DeviceBuffer output;
    DeviceBuffer previous;
    DeviceBuffer current;
    std::array<DeviceBuffer, 3> taps;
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
};

RankState::RankState(const RankWeights& weights, int rank, int lanes, int page_tokens,
                     int page_capacity, bool use_draft)
    : device(weights.device()), embed(weights.at("embed.weight")), norm(weights.at("norm.weight")),
      stream(device), head(device, stream.get(), weights.at("head.weight")), prenorm(device),
      shifted_mhc(device), wide_mhc(device),
      attention(weights, lanes, page_tokens, page_capacity, head.handle),
      scores(device, static_cast<size_t>(lanes), use_draft) {
    layers.reserve(target_layers);
    for (int layer = 0; layer < target_layers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer);
        layers.push_back({
            load_mhc(weights, prefix, MhcBranch::attention),
            load_mhc(weights, prefix, MhcBranch::ffn),
            load_ffn(weights, prefix, rank),
            {},
            {},
        });
        auto& loaded = layers.back();
        if (layer > 0 && !has_engram(layer) && (!use_draft || layer < first_tap))
            loaded.attention_fragments = shifted_mhc.pack(loaded.attention, stream.get());
        loaded.ffn_fragments = shifted_mhc.pack(loaded.ffn, stream.get());
    }
    if (use_draft)
        draft = std::make_unique<DraftModel>(weights, rank, device, lanes, stream.get(), ffn);
}

void RankState::prepare(const TargetRankBatch& batch) {
    const DeviceGuard guard(device);
    rows = static_cast<int>(batch.tokens.size());
    attention.prepare(batch.lanes, stream.get());
    if (rows == 0)
        return;
    if (rows > shifted_mhc_max_rows && wide_mhc.available())
        wide_mhc.reserve(stream.get());
    ids.reserve(device, batch.tokens.size_bytes());
    history.reserve(device, batch.history.size_bytes());
    shifted_mhc.reserve_residual(residual, rows * row_bytes * hc_streams);
    input.reserve(device, rows * row_bytes);
    output.reserve(device, rows * row_bytes);
    previous.reserve(device, static_cast<size_t>(rows) * hc_coefficients * sizeof(float));
    current.reserve(device, static_cast<size_t>(rows) * hc_coefficients * sizeof(float));
    if (draft) {
        const auto retained = attention.retained_rows();
        const auto tap_rows = retained.empty() ? batch.tokens.size() : retained.size();
        for (auto& tap : taps)
            tap.reserve(device, tap_rows * row_bytes);
    }
    check_cuda(cudaMemcpyAsync(ids.data(), batch.tokens.data(), batch.tokens.size_bytes(),
                               cudaMemcpyHostToDevice, stream.get()),
               "Upload target tokens");
    check_cuda(cudaMemcpyAsync(history.data(), batch.history.data(), batch.history.size_bytes(),
                               cudaMemcpyHostToDevice, stream.get()),
               "Upload Engram history");
    check_cuda(embedding(embed.data, vocabulary, hidden_width, static_cast<int32_t*>(ids.data()),
                         input.data(), rows, stream.get()),
               "Embed target tokens");
    check_cuda(mhc_expand(input.data(), residual.data(), static_cast<float*>(previous.data()), rows,
                          hidden_width, stream.get()),
               "Expand target residual");
    prenorm.initial(layers.front().attention, input.data(), static_cast<float*>(current.data()),
                    rows, stream.get());
}

void RankState::compact_buffer(int32_t width, DeviceBuffer& buffer, int32_t count) const {
    const size_t bytes = static_cast<size_t>(width) * sizeof(uint16_t);
    const auto batch = static_cast<int32_t>(output.size() / bytes);
    const auto* indices = static_cast<const int32_t*>(ids.data());
    auto* destination = static_cast<uint8_t*>(buffer.data());
    for (int32_t first = 0; first < count; first += batch) {
        const auto kept = std::min(batch, count - first);
        check_cuda(
            gather_rows(destination, indices + first, output.data(), kept, width, stream.get()),
            "Gather retained DeepSeek target rows");
        check_cuda(cudaMemcpyAsync(destination + (first * bytes), output.data(), kept * bytes,
                                   cudaMemcpyDeviceToDevice, stream.get()),
                   "Compact retained DeepSeek target rows");
    }
}

void RankState::compact_upper_rows() {
    const auto retained = attention.retained_rows();
    if (retained.empty())
        return;
    auto* const active = stream.get();
    attention.write_upper_prefill_cache(input.data(), active);
    check_cuda(cudaMemcpyAsync(ids.data(), retained.data(), retained.size_bytes(),
                               cudaMemcpyHostToDevice, active),
               "Upload retained DeepSeek target row indices");
    const auto count = static_cast<int32_t>(retained.size());
    compact_buffer(hc_streams * hidden_width, residual, count);
    compact_buffer(2 * hc_coefficients, current, count);
    check_cuda(gather_rows(input.data(), static_cast<const int32_t*>(ids.data()), output.data(),
                           count, hidden_width, active),
               "Gather retained DeepSeek attention input");
    std::swap(input, output);
    rows = count;
}

void RankState::input_mhc(const MhcWeights& weights) const {
    const DeviceGuard guard(device);
    begin_mhc(weights, residual.data(), static_cast<const float*>(previous.data()),
              static_cast<float*>(current.data()), input.data(), rows, stream.get(),
              MhcPrecision::tf32);
}

void RankState::delayed_mhc(const MhcWeights& weights) {
    prenorm.delayed(weights, {
                                 residual.data(),
                                 static_cast<const float*>(previous.data()),
                                 static_cast<float*>(current.data()),
                                 input.data(),
                                 rows,
                                 stream.get(),
                             });
}

void RankState::shift_mhc(const MhcWeights& weights, const DeviceBuffer& fragments) {
    std::swap(previous, current);
    const ShiftedMhcBatch batch{
        output.data(),
        static_cast<const float*>(previous.data()),
        static_cast<float*>(current.data()),
        input.data(),
        rows,
        stream.get(),
    };
    if (rows <= shifted_mhc_max_rows)
        shifted_mhc.forward(weights, fragments, residual, batch);
    else
        wide_mhc.forward(weights, residual, batch);
}

bool RankState::can_shift_mhc() const noexcept {
    return rows <= shifted_mhc_max_rows || wide_mhc.available();
}

bool RankState::shift_attention(int32_t layer) const {
    return can_shift_mhc() && layer < target_layers &&
           layers[layer].attention_fragments.data() != nullptr;
}

void RankState::finish_mhc(bool standalone) {
    const DeviceGuard guard(device);
    const auto post = standalone ? mhc_post_standalone : mhc_post;
    check_cuda(post(output.data(), residual.data(), static_cast<const float*>(current.data()),
                    residual.data(), rows, hidden_width, stream.get()),
               "Expand DeepSeek sublayer output");
    std::swap(previous, current);
}

void RankState::tap(int32_t layer) {
    if (!draft || layer < first_tap)
        return;
    const DeviceGuard guard(device);
    check_cuda(mhc_mean(residual.data(), taps[layer - first_tap].data(), rows, hidden_width,
                        hidden_width, stream.get()),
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
    check_cuda(gather_rows(residual.data(), indices, scores.residual.data(), count,
                           hc_streams * hidden_width, active),
               "Select target residual rows");
    check_cuda(gather_rows(previous.data(), indices, scores.mix.data(), count, 2 * hc_coefficients,
                           active),
               "Select target mHC mix rows");
    check_cuda(mhc_pre(scores.residual.data(), static_cast<const float*>(scores.mix.data()),
                       scores.hidden.data(), count, hidden_width, active),
               "Collapse target rows");
    check_cuda(rms_norm(scores.hidden.data(), norm.data, scores.hidden.data(), count, hidden_width,
                        rms_epsilon, active),
               "Normalize target outputs");
    head.project(scores.hidden.data(), scores.bf16.data(), count);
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
        sample_inputs.reserve(device, sizeof(host_samples->inputs));
        sample_tokens.reserve(device, sizeof(host_samples->tokens));
        sample_tiles.reserve(device, ordinary_sampling_tile_bytes(score_lanes));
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
            views[tap] = static_cast<const uint8_t*>(taps[tap].data()) + (retained * row_bytes);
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
    size_t bytes = attention.device_bytes() + ids.size() + history.size() + residual.size() +
                   input.size() + output.size() + previous.size() + current.size() +
                   scores.bytes() + ffn.device_bytes() + head.workspace.size() +
                   prenorm.device_bytes() + shifted_mhc.device_bytes() + wide_mhc.device_bytes() +
                   sample_inputs.size() + sample_tokens.size() + sample_tiles.size();
    for (const auto& tap : taps)
        bytes += tap.size();
    for (const auto& layer : layers)
        bytes += layer.weights.routed.size() + layer.attention_fragments.size() +
                 layer.ffn_fragments.size();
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
    TargetState(const Checkpoint& checkpoint, const Tokenizer& tokenizer, const SglangDepV1& api,
                SglangDepGroupV1* transport, const TargetLayout& layout);
    void layer(int32_t index);

    const SglangDepV1* dep;
    SglangDepGroupV1* group;
    std::array<std::unique_ptr<RankState>, dep_ranks> ranks;
    std::unique_ptr<Engram> engram;
};

TargetState::TargetState(const Checkpoint& checkpoint, const Tokenizer& tokenizer,
                         const SglangDepV1& api, SglangDepGroupV1* transport,
                         const TargetLayout& layout)
    : dep(&api), group(transport) {
    std::array<const RankWeights*, dep_ranks> weights{};
    std::array<int, dep_ranks> devices{};
    for (int rank = 0; rank < dep_ranks; ++rank) {
        weights[rank] = &checkpoint.rank(rank);
        devices[rank] = weights[rank]->device();
        ranks[rank] =
            std::make_unique<RankState>(*weights[rank], rank, layout.lanes, layout.page_tokens,
                                        layout.page_capacity, layout.draft);
    }
    engram = std::make_unique<Engram>(tokenizer, weights, devices, layout.max_rows, api, group);
}

void TargetState::layer(int32_t index) {
    const bool inject_engram = has_engram(index);
    if (inject_engram) {
        std::array<EngramRankBatch, dep_ranks> batches{};
        for (size_t i = 0; i < ranks.size(); ++i) {
            const auto& rank = *ranks[i];
            batches[i] = {
                static_cast<const int32_t*>(rank.history.data()),
                rank.residual.data(),
                rank.rows,
                rank.stream.get(),
            };
        }
        engram->apply(index, batches);
    }
    std::array<FfnRank, dep_ranks> ffn{};
    for (size_t i = 0; i < ranks.size(); ++i) {
        auto& rank = *ranks[i];
        const auto& layer = rank.layers[index];
        if (rank.rows != 0) {
            const DeviceGuard guard(rank.device);
            if (rank.shift_attention(index)) {
                rank.shift_mhc(layer.attention, layer.attention_fragments);
            } else {
                rank.tap(index);
                if (inject_engram)
                    rank.delayed_mhc(layer.attention);
                else if (index > 0)
                    rank.input_mhc(layer.attention);
            }
            if (index == upper_prefill_layer())
                rank.compact_upper_rows();
            rank.attention.forward_layer(index, rank.input.data(), rank.output.data(),
                                         rank.stream.get());
            if (rank.can_shift_mhc()) {
                rank.shift_mhc(layer.ffn, layer.ffn_fragments);
            } else {
                rank.finish_mhc(false);
                rank.input_mhc(layer.ffn);
            }
        }
        ffn[i] = {
            &layer.weights, &rank.ffn,         rank.device,        rank.stream.get(),
            rank.rows,      rank.input.data(), rank.output.data(),
        };
    }
    forward_ffn(*dep, group, ffn);
    const int32_t next = index + 1;
    const bool standalone = has_engram(next) || next == target_layers;
    for (const auto& rank : ranks) {
        if (rank->rows != 0 && !rank->shift_attention(next))
            rank->finish_mhc(standalone);
    }
}

TargetModel::TargetModel(const Checkpoint& checkpoint, const Tokenizer& tokenizer,
                         const SglangDepV1& api, SglangDepGroupV1* group, int32_t lanes,
                         int32_t page_tokens, int32_t page_capacity, int32_t max_rows, bool draft)
    : state_(std::make_unique<TargetState>(
          checkpoint, tokenizer, api, group,
          TargetLayout{lanes, page_tokens, page_capacity, max_rows, draft})) {
}

TargetModel::~TargetModel() = default;

void TargetModel::forward(const std::array<TargetRankBatch, dep_ranks>& batches) {
    for (size_t rank = 0; rank < batches.size(); ++rank)
        state_->ranks[rank]->prepare(batches[rank]);
    for (int layer = 0; layer < target_layers; ++layer)
        state_->layer(layer);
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
    for (const auto& rank : state_->ranks)
        bytes += rank->device_bytes();
    return bytes;
}

void TargetModel::synchronize() const {
    for (const auto& rank : state_->ranks)
        rank->stream.synchronize();
}

}
