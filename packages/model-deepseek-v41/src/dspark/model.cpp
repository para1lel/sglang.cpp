#include "sglang/model_deepseek_v41/dspark/model.h"

#include "sglang/model_deepseek_v41/detail/decode_graph.h"
#include "sglang/model_deepseek_v41/detail/dspark/attention_project.h"
#include "sglang/model_deepseek_v41/detail/dspark/context_scratch.h"
#include "sglang/model_deepseek_v41/detail/dspark/device_verifier.h"
#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"
#include "sglang/model_deepseek_v41/detail/dspark/wave_scratch.h"
#include "sglang/model_deepseek_v41/detail/megamoe.h"
#include "sglang/model_deepseek_v41/detail/runtime.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/dspark/graph.h"
#include "sglang/model_deepseek_v41/ffn/forward.h"
#include "sglang/model_deepseek_v41/ffn/mhc.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

using detail::bf16_bytes;
using detail::ContextScratch;
using detail::draft_layers;
using detail::WaveScratch;

constexpr int32_t draft_noise = 128799;
constexpr int32_t heads = WaveScratch::heads;
constexpr int32_t rotary_width = 64;
static_assert(draft_output_width + (draft_output_width / 32) <= bf16_bytes * heads * head_width);
constexpr float softmax_scale = 0.0441941738F;
constexpr size_t draft_bucket_count = 6;
constexpr int32_t head_segment = draft_layers;
constexpr int32_t sampling_segment = head_segment + 1;

void project(const Operators& operators, const void* input, const Matrix& weight, void* output,
             int32_t rows, cudaStream_t stream, Scalar output_type = Scalar::bf16) {
    check_cuda(operators.linear(input, weight, output, rows, Scalar::bf16, output_type, stream),
               "project DSpark rows");
}

void normalize(const Operators& operators, const void* input, const Matrix& weight, void* output,
               int32_t rows, int32_t width, cudaStream_t stream) {
    check_cuda(operators.rms_norm(input, weight.data, output, rows, width, rms_epsilon, stream),
               "normalize DSpark rows");
}

template <class T> T* as(const DeviceBuffer& buffer) {
    return static_cast<T*>(buffer.data());
}

template <class T>
void upload(DeviceBuffer& device, const std::vector<T>& host, cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(device.data(), host.data(), host.size() * sizeof(T),
                               cudaMemcpyHostToDevice, stream),
               "upload DSpark metadata");
}

struct DraftStage {
    DraftStage(const Operators& ops, const RankWeights& weights, int32_t rank,
               const std::string& prefix, int32_t lanes)
        : wq_a(weights.at(prefix + ".attn.wq_a.weight")),
          wq_b(weights.at(prefix + ".attn.wq_b.weight")),
          wkv(weights.at(prefix + ".attn.wkv.weight")),
          wo_a(weights.at(prefix + ".attn.wo_a.weight")),
          wo_b(weights.at(prefix + ".attn.wo_b.weight")),
          q_norm(weights.at(prefix + ".attn.q_norm.weight")),
          kv_norm(weights.at(prefix + ".attn.kv_norm.weight")),
          sink(static_cast<const float*>(weights.at(prefix + ".attn.attn_sink").data)),
          attention_mhc(load_mhc(weights, prefix, MhcBranch::attention)),
          ffn_mhc(load_mhc(weights, prefix, MhcBranch::ffn)),
          ffn(load_ffn(weights, prefix, rank, &ops)),
          ring(weights.device(), static_cast<size_t>(lanes) * draft_window * swa_row_bytes) {
    }

    Matrix wq_a;
    Matrix wq_b;
    Matrix wkv;
    Matrix wo_a;
    Matrix wo_b;
    Matrix q_norm;
    Matrix kv_norm;
    const float* sink;
    MhcWeights attention_mhc;
    MhcWeights ffn_mhc;
    FfnWeights ffn;
    DeviceBuffer ring;
};

struct ContextRange {
    int32_t first = 0;
    int32_t end = -1;

    bool ready(int32_t anchor) const {
        return anchor >= 0 && anchor < max_positions &&
               ((anchor == 0 && end < 0) ||
                (end == anchor && first <= std::max(0, anchor - draft_window)));
    }
};

template <class T> class PinnedBuffer {
  public:
    ~PinnedBuffer() {
        if (data_ != nullptr) {
            cudaFreeHost(data_);
        }
    }
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&&) = delete;
    PinnedBuffer& operator=(PinnedBuffer&&) = delete;

    void reserve(size_t count) {
        if (count <= size_) {
            return;
        }
        T* replacement = nullptr;
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&replacement), count * sizeof(T)),
                   "allocate DSpark readback buffer");
        if (data_ != nullptr) {
            cudaFreeHost(data_);
        }
        data_ = replacement;
        size_ = count;
    }

    T* data() const noexcept {
        return data_;
    }

  private:
    T* data_ = nullptr;
    size_t size_ = 0;
};

struct VerificationScratch {
    void reserve(int32_t device, size_t count) {
        items.reserve(device, count * sizeof(VerificationDraws));
        rows.reserve(device, count * (draft_block_size + 1) * sizeof(VerificationRow));
        results.reserve(device, count * sizeof(DraftVerificationResult));
        host_items.reserve(count);
        host_results.reserve(count);
    }

    size_t device_bytes() const noexcept {
        return items.size() + rows.size() + results.size();
    }

    DeviceBuffer items;
    DeviceBuffer rows;
    DeviceBuffer results;
    PinnedBuffer<VerificationDraws> host_items;
    PinnedBuffer<DraftVerificationResult> host_results;
};

struct DraftGraphBucket {
    int32_t lanes = 0;
    std::array<std::unique_ptr<DraftGraphSwitch>, head_segment + 1> compute;
    std::array<std::unique_ptr<DecodeGraph>, sampling_segment + 1> proposal;
    std::unique_ptr<DecodeGraph> verification;
};
}

struct DraftModelState {
    DraftModelState(const Operators& ops, const RankWeights& weights, int32_t rank,
                    FfnWorkspace& workspace, int32_t device_id, cudaStream_t rank_stream,
                    int32_t lanes)
        : operators(ops), device(device_id), stream(rank_stream), ffn(workspace),
          embed(weights.at("embed.weight")), head(weights.at("head.weight")),
          main_projection(weights.at("mtp.0.main_proj.weight")),
          main_norm(weights.at("mtp.0.main_norm.weight")),
          head_norm(weights.at("mtp.2.norm.weight")),
          markov_embed(weights.at("mtp.2.markov_head.embed.weight")),
          markov_head(weights.at("mtp.2.markov_head.head.weight")),
          stages(std::array<DraftStage, draft_layers>{
              DraftStage(ops, weights, rank, "mtp.0", lanes),
              DraftStage(ops, weights, rank, "mtp.1", lanes),
              DraftStage(ops, weights, rank, "mtp.2", lanes),
          }),
          frequencies(device, (rotary_width / 2) * sizeof(float)), context(lanes),
          lane_used(lanes) {
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "Read DSpark device properties");
        if (properties.major == 10 && properties.minor == 0 &&
            properties.multiProcessorCount == 148)
            head_sm_count = properties.multiProcessorCount;
        std::array<float, rotary_width / 2> host{};
        for (size_t index = 0; index < host.size(); ++index) {
            const double exponent = -2.0 * static_cast<double>(index) / rotary_width;
            host[index] = static_cast<float>(std::pow(10000.0, exponent));
        }
        check_cuda(
            cudaMemcpy(frequencies.data(), host.data(), sizeof(host), cudaMemcpyHostToDevice),
            "upload DSpark rotary frequencies");
    }

    void record(std::span<const DraftContext> contexts);
    void record_block(std::span<const DraftContext> contexts, size_t total, bool batch);
    void prepare(std::span<const DraftRequest> requests);
    void submit_inputs();
    void expand_inputs() const;
    void attend(int32_t layer);
    void prepare_ffn(int32_t layer);
    void finish_ffn() const;
    void submit_head() const;
    void submit_markov() const;
    void read_proposals() const;
    void finish_proposals();
    void read_proposal_weights() const;
    void prepare_graphs();
    void submit_layer_input(int32_t layer);
    void submit_proposals();
    bool launch_proposal(int32_t segment);
    void submit_verification(float* target_logits, int32_t count, bool cuda_graphs);
    DeviceVerification verification_batch(float* target_logits) const;
    const DraftGraphBucket* select_bucket(int32_t count) const;
    std::unique_ptr<DecodeGraph> capture(const std::function<void()>& enqueue,
                                         uint64_t& count) const;

    const Operators& operators;
    int32_t device;
    cudaStream_t stream;
    int32_t head_sm_count = 0;
    FfnWorkspace& ffn;
    const MegaMoeWorkspace* mega_ffn = nullptr;
    const Matrix& embed;
    const Matrix& head;
    const Matrix& main_projection;
    const Matrix& main_norm;
    const Matrix& head_norm;
    const Matrix& markov_embed;
    const Matrix& markov_head;
    std::array<DraftStage, draft_layers> stages;
    DeviceBuffer frequencies;
    std::vector<ContextRange> context;
    ContextScratch context_work;
    WaveScratch wave;
    VerificationScratch verification;
    std::vector<uint8_t> lane_used;
    std::vector<DraftDraws> draws;
    std::vector<int32_t> anchors;
    std::vector<int32_t> positions;
    std::vector<QuerySpan> spans;
    std::vector<int32_t> head_order;
    PinnedBuffer<int32_t> proposed_ids;
    std::vector<DraftTokens> result;
    std::vector<int32_t> fallback_ids;
    std::vector<int32_t> fallback_rows;
    PinnedBuffer<float> probabilities;
    size_t device_count = 0;
    size_t verification_count = 0;
    int32_t rows = 0;
    int32_t host_active = 0;
    VerificationGeometry host_geometry{};
    DeviceBuffer active_lanes;
    DeviceBuffer verification_geometry;
    std::array<DraftGraphBucket, draft_bucket_count> buckets{};
    DraftGraphStats stats;
    bool use_graphs = false;
};

void DraftModelState::record(std::span<const DraftContext> contexts) {
    constexpr int small_limit = 8;
    std::array<DraftContext, lane_limit> pending{};
    size_t count = 0;
    size_t total = 0;
    for (const auto& item : contexts) {
        if (item.count == 0)
            continue;
        const auto& recorded = context.at(item.lane);
        if (item.count < 0 || item.count > draft_window || item.first < 0 ||
            item.first > max_positions - item.count ||
            (recorded.end >= 0 && recorded.end != item.first && item.count < draft_window)) {
            throw std::invalid_argument("invalid DSpark committed context range");
        }
        if (item.count >= small_limit) {
            record_block({&item, 1}, item.count, false);
        } else {
            pending[count++] = item;
            total += item.count;
        }
    }
    if (count != 0)
        record_block({pending.data(), count}, total, true);
}

void DraftModelState::record_block(std::span<const DraftContext> contexts, size_t total,
                                   bool batch) {
    context_work.reserve(device, std::max(static_cast<size_t>(draft_window), total), batch);
    const auto& work = context_work;
    size_t offset = 0;
    for (const auto& [taps, lane, first, count] : contexts) {
        check_cuda(
            draft_context_inputs(taps[0], taps[1], taps[2],
                                 as<uint16_t>(work.joined) + (offset * draft_layers * hidden_width),
                                 as<int32_t>(work.positions) + offset,
                                 as<int64_t>(work.slots) + offset, lane, first, count, stream),
            "assemble DSpark context taps");
        offset += count;
    }
    const auto rows = static_cast<int32_t>(total);
    if (batch && rows >= ContextScratch::packed_projection_min_rows) {
        auto* const packed = as<uint8_t>(work.quantized);
        auto* const scales = packed + (total * ContextScratch::tap_width);
        check_cuda(operators.linear_prefill_mxfp8_wide(work.joined.data(), main_projection,
                                                       work.projected.data(), rows, packed, scales,
                                                       stream),
                   "project packed DSpark context taps");
    } else if (batch) {
        check_cuda(draft_project_context(work.joined.data(), main_projection, work.projected.data(),
                                         as<float>(work.quantized), rows, stream),
                   "project batched DSpark context taps");
    } else {
        project(operators, work.joined.data(), main_projection, work.projected.data(), rows,
                stream);
    }
    normalize(operators, work.projected.data(), main_norm, work.projected.data(), rows,
              hidden_width, stream);
    const bool batch_kv = batch && contexts.size() > 1;
    const bool joined_kv = batch_kv && rows >= 27 && rows <= 51;
    const auto* context_input = as<float>(work.quantized);
    if (batch_kv) {
        check_cuda(
            draft_quantize_context(work.projected.data(), as<float>(work.quantized), rows, stream),
            "quantize DSpark context keys");
    }
    if (joined_kv) {
        static_assert(draft_layers == 3 && draft_layers * head_width <= hidden_width);
        const Matrix weights[draft_layers]{stages[0].wkv, stages[1].wkv, stages[2].wkv};
        check_cuda(draft_project_context_kv_joined(context_input, weights, work.projected.data(),
                                                   rows, stream),
                   "project joined DSpark context keys");
    }
    for (int32_t layer = 0; layer < draft_layers; ++layer) {
        const auto& stage = stages[layer];
        auto* keys = as<uint16_t>(work.kv);
        if (joined_kv) {
            keys =
                as<uint16_t>(work.projected) + static_cast<ptrdiff_t>((layer * rows) * head_width);
        } else if (batch_kv) {
            check_cuda(draft_project_context_kv(context_input, stage.wkv, keys, rows, stream),
                       "project batched DSpark context keys");
        } else {
            project(operators, work.projected.data(), stage.wkv, keys, rows, stream);
        }
        normalize(operators, keys, stage.kv_norm, keys, rows, head_width, stream);
        check_cuda(operators.rope(keys, as<float>(frequencies), as<int32_t>(work.positions), rows,
                                  1, head_width, rotary_width, false, stream),
                   "rotate DSpark context keys");
        check_cuda(operators.pack(keys, as<int64_t>(work.slots), as<uint8_t>(stage.ring), rows,
                                  CacheFormat::swa_mxfp8, stream),
                   "store DSpark committed context keys");
    }
    for (const auto& item : contexts) {
        auto& recorded = context[item.lane];
        const int32_t end = item.first + item.count;
        const int32_t earliest = recorded.end == item.first ? recorded.first : item.first;
        recorded = {std::max(earliest, end - draft_window), end};
    }
}

void DraftModelState::prepare(std::span<const DraftRequest> requests) {
    if (requests.size() > context.size()) {
        throw std::invalid_argument("too many requests for the DSpark rank");
    }
    const auto count = static_cast<int32_t>(requests.size());
    rows = count * draft_block_size;
    result.resize(count);
    device_count = 0;
    verification_count = 0;
    fallback_ids.clear();
    fallback_rows.assign(count, -1);
    if (count == 0) {
        return;
    }

    std::fill(lane_used.begin(), lane_used.end(), 0);
    draws.resize(count);
    anchors.resize(count);
    positions.resize(rows);
    spans.resize(rows);
    head_order.resize(rows);
    for (int32_t request = 0; request < count; ++request) {
        const auto& item = requests[request];
        const auto& available = context.at(item.lane);
        if (lane_used[item.lane] != 0 || !std::isfinite(item.temperature) ||
            item.temperature < 0.0 || item.anchor < 0 || item.anchor >= vocabulary ||
            (item.device_verify && item.temperature != 1.0) ||
            !available.ready(item.anchor_position)) {
            throw std::invalid_argument("invalid DSpark draft request or missing committed taps");
        }
        lane_used[item.lane] = 1;
        anchors[request] = item.anchor;
        result[request].random = item.random;
        draws[request] = {item.temperature, {}};
        if (item.temperature > 0.0) {
            if (item.device_verify) {
                ++device_count;
            } else {
                fallback_rows[request] = static_cast<int32_t>(fallback_ids.size());
                fallback_ids.push_back(request);
            }
            for (auto& uniform : draws[request].uniform) {
                uniform = result[request].random.uniform();
            }
        }
        const int32_t block = request * draft_block_size;
        const QuerySpan span{
            static_cast<int64_t>(item.lane) * draft_window,
            block,
            draft_window,
            available.first,
            item.anchor_position + draft_block_size,
            item.anchor_position,
            -1,
            0,
            SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL,
        };
        for (int32_t step = 0; step < draft_block_size; ++step) {
            positions[block + step] = item.anchor_position + step;
            spans[block + step] = span;
            head_order[(step * count) + request] = block + step;
        }
    }
    wave.reserve(device, count);
    proposed_ids.reserve(rows);
    probabilities.reserve(fallback_ids.size() * draft_block_size * vocabulary);
    verification.reserve(device, device_count);
}

void DraftModelState::submit_inputs() {
    if (rows == 0) {
        return;
    }
    if (use_graphs) {
        host_active = rows / draft_block_size;
        check_cuda(cudaMemcpyAsync(active_lanes.data(), &host_active, sizeof(host_active),
                                   cudaMemcpyHostToDevice, stream),
                   "upload DSpark active lane count");
    }
    upload(wave.draws, draws, stream);
    upload(wave.anchors, anchors, stream);
    upload(wave.positions, positions, stream);
    upload(wave.spans, spans, stream);
    upload(wave.head_order, head_order, stream);
}

void DraftModelState::expand_inputs() const {
    const int32_t count = rows / draft_block_size;
    check_cuda(operators.dspark_tokens(as<int32_t>(wave.anchors), draft_noise,
                                       as<int32_t>(wave.input_ids), count, draft_block_size,
                                       stream),
               "form DSpark draft block");
    check_cuda(operators.embedding(embed.data, vocabulary, hidden_width,
                                   as<int32_t>(wave.input_ids), wave.input.data(), rows, stream),
               "embed DSpark draft block");
    check_cuda(operators.mhc_expand(wave.input.data(), wave.residual.data(), as<float>(wave.pre),
                                    rows, hidden_width, stream),
               "expand DSpark residual streams");
}

void DraftModelState::attend(int32_t layer) {
    const auto& stage = stages[layer];
    begin_mhc(operators, stage.attention_mhc, wave.residual.data(), as<float>(wave.pre),
              as<float>(wave.mix), wave.input.data(), rows, stream);
    check_cuda(draft_project_qkv(operators, wave.input.data(),
                                 {stage.wq_a, stage.wq_b, stage.wkv, stage.q_norm, stage.kv_norm},
                                 {
                                     wave.query_latent.data(),
                                     wave.query.data(),
                                     wave.kv.data(),
                                     wave.attended.data(),
                                 },
                                 rows, stream),
               "project and normalize DSpark query and keys");

    const auto* frequency = as<float>(frequencies);
    const auto* position = as<int32_t>(wave.positions);
    check_cuda(operators.rope(wave.query.data(), frequency, position, rows, heads, head_width,
                              rotary_width, false, stream),
               "rotate DSpark queries");
    check_cuda(operators.rope(wave.kv.data(), frequency, position, rows, 1, head_width,
                              rotary_width, false, stream),
               "rotate DSpark draft keys");
    check_cuda(operators.pack(wave.kv.data(), nullptr, as<uint8_t>(wave.packed), rows,
                              CacheFormat::swa_mxfp8, stream),
               "pack DSpark draft keys");
    const CacheView cache{as<uint8_t>(stage.ring), as<uint8_t>(wave.packed), nullptr, nullptr, 0};
    check_cuda(operators.sparse_attention(wave.query.data(), stage.sink, as<QuerySpan>(wave.spans),
                                          cache, nullptr, wave.attended.data(), rows, heads, 0,
                                          softmax_scale, stream),
               "attend to DSpark context and draft block");
    check_cuda(operators.rope(wave.attended.data(), frequency, position, rows, heads, head_width,
                              rotary_width, true, stream),
               "undo rotary transform on DSpark attention");
    if (rows >= expert_tensor_min_rows && stage.wo_a.format == WeightFormat::mxfp8 &&
        stage.wo_a.rows == draft_output_width && stage.wo_a.cols == draft_output_reduction) {
        check_cuda(draft_project_attention_groups(wave.attended.data(), stage.wo_a,
                                                  {wave.query.data(), wave.grouped_weight.data()},
                                                  wave.grouped_output.data(), rows, stream),
                   "project DSpark attention groups");
    } else {
        check_cuda(operators.grouped_linear_compact(wave.attended.data(), stage.wo_a,
                                                    wave.grouped_output.data(), rows,
                                                    draft_output_groups, stream),
                   "project DSpark attention groups");
    }
    const auto& wo_b = stage.wo_b;
    const bool checkpoint = wo_b.format == WeightFormat::mxfp8 && wo_b.rows == hidden_width &&
                            wo_b.cols == draft_output_width;
    if (checkpoint && (rows == draft_block_size || rows == 40 || rows == 80)) {
        auto* packed = as<uint8_t>(wave.query);
        auto* scales = packed + (static_cast<size_t>(rows) * draft_output_width);
        check_cuda(operators.linear_prefill_mxfp8(wave.grouped_output.data(), wo_b,
                                                  wave.output.data(), rows, packed, scales, stream),
                   "project packed DSpark attention output");
    } else if (checkpoint && rows >= 45 && rows <= 75) {
        check_cuda(operators.dspark_output_mxfp8(wave.grouped_output.data(), wo_b,
                                                 wave.output.data(), rows, wave.query.data(),
                                                 wave.query.size(), stream),
                   "project DSpark attention output");
    } else {
        project(operators, wave.grouped_output.data(), wo_b, wave.output.data(), rows, stream);
    }
    finish_mhc(operators, wave.output.data(), wave.residual.data(), as<float>(wave.mix), rows,
               stream);
}

void DraftModelState::prepare_ffn(int32_t layer) {
    begin_mhc(operators, stages[layer].ffn_mhc, wave.residual.data(), as<float>(wave.mix),
              as<float>(wave.pre), wave.input.data(), rows, stream);
}

void DraftModelState::finish_ffn() const {
    finish_mhc(operators, wave.output.data(), wave.residual.data(), as<float>(wave.pre), rows,
               stream);
}

void DraftModelState::submit_head() const {
    finish_ffn();
    check_cuda(operators.mhc_pre(wave.residual.data(), as<float>(wave.pre), wave.input.data(), rows,
                                 hidden_width, stream),
               "collapse DSpark residual streams");
    normalize(operators, wave.input.data(), head_norm, wave.output.data(), rows, hidden_width,
              stream);
    check_cuda(operators.gather_rows(wave.output.data(), as<int32_t>(wave.head_order),
                                     wave.input.data(), rows, hidden_width, stream),
               "order DSpark logits by Markov step");
    const auto* input = wave.input.data();
    auto* logits = as<float>(wave.probabilities);
    constexpr uintptr_t alignment_mask = 15;
    const auto addresses = reinterpret_cast<uintptr_t>(input) |
                           reinterpret_cast<uintptr_t>(head.data) |
                           reinterpret_cast<uintptr_t>(logits);
    if (head_sm_count != 0 && rows >= 40 && rows <= 80 && (addresses & alignment_mask) == 0) {
        draft_project_wide_head({input, head.data, logits, rows, head_sm_count}, stream);
    } else {
        check_cuda(draft_project_head(input, head.data, logits, rows, stream),
                   "project DSpark vocabulary");
    }
}

void DraftModelState::submit_markov() const {
    const int32_t count = rows / draft_block_size;
    const auto* previous = as<int32_t>(wave.anchors);
    for (int32_t step = 0; step < draft_block_size; ++step) {
        const size_t offset = static_cast<size_t>(step) * count;
        auto* output = as<float>(wave.probabilities) + (offset * vocabulary);
        auto* tokens = as<int32_t>(wave.proposals) + offset;
        check_cuda(
            draft_markov(output, previous, {markov_embed.data, markov_head.data}, count, stream),
            "apply DSpark Markov bias");
        check_cuda(draft_sample(output, as<DraftDraws>(wave.draws), tokens, wave.output.data(),
                                count, step, stream),
                   "sample DSpark proposal");
        previous = tokens;
    }
}

void DraftModelState::read_proposals() const {
    read_proposal_weights();
    check_cuda(cudaMemcpyAsync(proposed_ids.data(), wave.proposals.data(),
                               static_cast<size_t>(rows) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream),
               "read DSpark proposal tokens");
}

std::unique_ptr<DecodeGraph> DraftModelState::capture(const std::function<void()>& enqueue,
                                                      uint64_t& count) const {
    auto graph = std::make_unique<DecodeGraph>(device, stream);
    if (!graph->capture(enqueue)) {
        return nullptr;
    }
    ++count;
    return graph;
}

void DraftModelState::prepare_graphs() {
    const auto capacity = static_cast<int32_t>(context.size());
    if (capacity == 0 || active_lanes.data() != nullptr) {
        return;
    }
    wave.reserve(device, capacity);
    verification.reserve(device, capacity);
    active_lanes.reserve(device, sizeof(host_active));
    verification_geometry.reserve(device, sizeof(host_geometry));
    const DraftSamplingBatch sample{
        .logits = as<float>(wave.probabilities),
        .anchors = as<int32_t>(wave.anchors),
        .draws = as<DraftDraws>(wave.draws),
        .tokens = as<int32_t>(wave.proposals),
        .scratch = wave.output.data(),
        .active = as<int32_t>(active_lanes),
        .weights = {markov_embed.data, markov_head.data},
    };
    auto verify = verification_batch(nullptr);
    verify.geometry = as<VerificationGeometry>(verification_geometry);
    int32_t lanes = 1;
    int32_t first = 1;
    const auto saved_rows = rows;
    for (auto& bucket : buckets) {
        bucket.lanes = lanes;
        for (int32_t segment = 0; segment <= head_segment; ++segment) {
            const auto enqueue = [&](int32_t count) {
                rows = count * draft_block_size;
                if (segment == head_segment) {
                    submit_head();
                } else {
                    submit_layer_input(segment);
                }
            };
            if (first < lanes) {
                auto graph = std::make_unique<DraftGraphSwitch>(device, stream);
                if (graph->capture(as<int32_t>(active_lanes), first, lanes, enqueue)) {
                    bucket.compute[segment] = std::move(graph);
                    ++stats.proposal_captures;
                    continue;
                }
            }
            bucket.proposal[segment] = capture([&] { enqueue(lanes); }, stats.proposal_captures);
        }
        bucket.proposal[sampling_segment] = capture(
            [&] {
                check_cuda(draft_sample_bucket(sample, lanes, stream),
                           "capture DSpark Markov sampling");
            },
            stats.proposal_captures);
        bucket.verification = capture(
            [&] {
                check_cuda(draft_verify_device(verify, lanes, stream),
                           "capture DSpark device verification");
            },
            stats.verification_captures);
        if (lanes == capacity) {
            break;
        }
        first = lanes + 1;
        lanes = std::min(lanes * 2, capacity);
    }
    rows = saved_rows;
}

const DraftGraphBucket* DraftModelState::select_bucket(int32_t count) const {
    const auto* const found = std::ranges::find_if(
        buckets, [count](const DraftGraphBucket& bucket) { return bucket.lanes >= count; });
    return found == buckets.end() ? nullptr : &*found;
}

void DraftModelState::submit_layer_input(int32_t layer) {
    if (layer == 0) {
        expand_inputs();
    } else {
        finish_ffn();
    }
    attend(layer);
    prepare_ffn(layer);
}

bool DraftModelState::launch_proposal(int32_t segment) {
    if (!use_graphs) {
        return false;
    }
    const auto count = rows / draft_block_size;
    const auto* bucket = select_bucket(count);
    if (bucket == nullptr) {
        return false;
    }
    if (segment < sampling_segment && bucket->compute[segment] != nullptr) {
        bucket->compute[segment]->launch();
    } else {
        const auto& graph = bucket->proposal[segment];
        if (graph == nullptr || (segment != sampling_segment && bucket->lanes != count)) {
            return false;
        }
        graph->launch();
    }
    ++stats.proposal_replays;
    stats.proposal_bucket = bucket->lanes;
    stats.proposal_segments |= uint32_t{1} << static_cast<uint32_t>(segment);
    return true;
}

void DraftModelState::submit_proposals() {
    if (!launch_proposal(head_segment)) {
        submit_head();
    }
    if (!launch_proposal(sampling_segment)) {
        submit_markov();
    }
    read_proposals();
}

DeviceVerification DraftModelState::verification_batch(float* target_logits) const {
    return {
        .target_logits = target_logits,
        .proposal_weights = as<float>(wave.probabilities),
        .tokens = as<int32_t>(wave.proposals),
        .items = as<VerificationDraws>(verification.items),
        .rows = as<VerificationRow>(verification.rows),
        .results = as<DraftVerificationResult>(verification.results),
        .proposal_count = rows / draft_block_size,
    };
}

void DraftModelState::submit_verification(float* target_logits, int32_t count, bool cuda_graphs) {
    const auto* bucket = cuda_graphs ? select_bucket(count) : nullptr;
    if (bucket == nullptr || bucket->verification == nullptr) {
        check_cuda(draft_verify_device(verification_batch(target_logits), count, stream),
                   "verify DSpark blocks on device");
        return;
    }
    host_geometry = {target_logits, rows / draft_block_size, count};
    check_cuda(cudaMemcpyAsync(verification_geometry.data(), &host_geometry, sizeof(host_geometry),
                               cudaMemcpyHostToDevice, stream),
               "upload DSpark verification geometry");
    bucket->verification->launch();
    ++stats.verification_replays;
    stats.verification_bucket = bucket->lanes;
}

void DraftModelState::read_proposal_weights() const {
    const auto count = static_cast<size_t>(rows / draft_block_size);
    const size_t row_bytes = vocabulary * sizeof(float);
    size_t begin = 0;
    while (begin < fallback_ids.size()) {
        size_t end = begin + 1;
        while (end < fallback_ids.size() && fallback_ids[end] == fallback_ids[end - 1] + 1) {
            ++end;
        }
        const auto* source =
            as<float>(wave.probabilities) + (static_cast<size_t>(fallback_ids[begin]) * vocabulary);
        check_cuda(cudaMemcpy2DAsync(probabilities.data() + (begin * vocabulary),
                                     fallback_ids.size() * row_bytes, source, count * row_bytes,
                                     (end - begin) * row_bytes, draft_block_size,
                                     cudaMemcpyDeviceToHost, stream),
                   "read DSpark fallback weights");
        begin = end;
    }
}

void DraftModelState::finish_proposals() {
    if (rows == 0) {
        return;
    }
    check_cuda(cudaStreamSynchronize(stream), "finish DSpark proposals");
    const int32_t count = rows / draft_block_size;
    for (int32_t step = 0; step < draft_block_size; ++step) {
        for (int32_t request = 0; request < count; ++request) {
            const int32_t token = proposed_ids.data()[(step * count) + request];
            if (token < 0 || token >= vocabulary) {
                throw std::runtime_error("DSpark produced an invalid proposal token");
            }
            result[request].tokens[step] = token;
        }
    }
}

DraftModel::DraftModel(const Operators& operators, const RankWeights& weights, int32_t rank,
                       int32_t device, int32_t lanes, cudaStream_t stream, FfnWorkspace& ffn) {
    const DeviceGuard guard(device);
    state_ =
        std::make_unique<DraftModelState>(operators, weights, rank, ffn, device, stream, lanes);
}

DraftModel::~DraftModel() = default;

void DraftModel::reset(int32_t lane) {
    state_->context.at(lane) = {};
}

bool DraftModel::ready(int32_t lane, int32_t anchor_position) const {
    return state_->context.at(lane).ready(anchor_position);
}

void DraftModel::record_context(std::span<const DraftContext> contexts) {
    const DeviceGuard guard(state_->device);
    state_->record(contexts);
}

void DraftModel::reserve_workspace() {
    const DeviceGuard guard(state_->device);
    const size_t lanes = state_->context.size();
    constexpr size_t max_batched_context_rows_per_lane = 7;
    const auto rows = std::max(size_t{draft_window}, lanes * max_batched_context_rows_per_lane);
    state_->context_work.reserve(state_->device, rows, true);
    state_->wave.reserve(state_->device, lanes);
    state_->verification.reserve(state_->device, lanes);
    const auto& weights = state_->stages.front().ffn;
    const int32_t ffn_rows = static_cast<int32_t>(lanes) * draft_block_size;
    if (state_->mega_ffn != nullptr) {
        MegaMoeWorkspace::reserve_routes({
            &weights,
            &state_->ffn,
            state_->device,
            state_->stream,
            ffn_rows,
            nullptr,
            nullptr,
            &state_->operators,
        });
    } else {
        reserve_ffn_workspace(state_->ffn, weights, {state_->device, ffn_rows});
    }
}

size_t DraftModel::window_bytes() const noexcept {
    size_t bytes = 0;
    for (const auto& stage : state_->stages)
        bytes += stage.ring.size();
    return bytes;
}

void DraftModel::prepare_graphs() {
    const DeviceGuard guard(state_->device);
    state_->prepare_graphs();
}

DraftGraphStats DraftModel::graph_stats() const noexcept {
    return state_->stats;
}

size_t DraftModel::device_bytes() const noexcept {
    size_t bytes = state_->frequencies.size() + state_->context_work.device_bytes() +
                   state_->wave.device_bytes() + state_->verification.device_bytes() +
                   state_->active_lanes.size() + state_->verification_geometry.size();
    for (const auto& stage : state_->stages) {
        bytes += stage.ring.size() + stage.ffn.routed.size() + stage.ffn.routed_maps.size();
    }
    return bytes;
}

void DraftModel::bind_ffn(MegaMoeWorkspace& workspace,
                          const std::array<DraftModel*, dep_ranks>& ranks) {
    std::array<int, dep_ranks> devices{};
    for (int rank = 0; rank < dep_ranks; ++rank) {
        ranks[rank]->state_->mega_ffn = &workspace;
        devices[rank] = ranks[rank]->state_->device;
    }
    for (int layer = 0; layer < draft_layers; ++layer) {
        std::array<const MegaMoeWeights*, dep_ranks> packed{};
        for (int rank = 0; rank < dep_ranks; ++rank)
            packed[rank] = ranks[rank]->state_->stages[layer].ffn.packed;
        workspace.bind(layer, packed, devices, MegaMoePass::draft);
    }
}

std::array<std::vector<DraftTokens>, dep_ranks>
DraftModel::propose_wave(const SglangDepV1& dep, SglangDepGroupV1* group,
                         const std::array<DraftModel*, dep_ranks>& ranks,
                         const std::array<std::span<const DraftRequest>, dep_ranks>& requests,
                         bool cuda_graphs) {
    bool active = false;
    for (size_t rank = 0; rank < ranks.size(); ++rank) {
        auto& state = *ranks[rank]->state_;
        const DeviceGuard guard(state.device);
        state.prepare(requests[rank]);
        state.use_graphs = cuda_graphs && state.active_lanes.data() != nullptr;
        state.stats.proposal_bucket = 0;
        state.stats.proposal_segments = 0;
        state.stats.verification_bucket = 0;
        active |= state.rows > 0;
    }
    for (auto* draft : ranks) {
        auto& state = *draft->state_;
        const DeviceGuard guard(state.device);
        state.submit_inputs();
    }
    for (int32_t layer = 0; active && layer < draft_layers; ++layer) {
        std::array<FfnRank, dep_ranks> submissions{};
        for (size_t rank = 0; rank < ranks.size(); ++rank) {
            auto& state = *ranks[rank]->state_;
            const DeviceGuard guard(state.device);
            if (state.rows > 0) {
                if (!state.launch_proposal(layer)) {
                    state.submit_layer_input(layer);
                }
            }
            submissions[rank] = {
                &state.stages[layer].ffn,
                &state.ffn,
                state.device,
                state.stream,
                state.rows,
                state.wave.input.data(),
                state.wave.output.data(),
                &state.operators,
            };
        }
        if (const auto* mega_ffn = ranks.front()->state_->mega_ffn)
            mega_ffn->forward(layer, submissions, MegaMoePass::draft);
        else
            forward_ffn(dep, group, submissions);
    }
    for (auto* draft : ranks) {
        auto& state = *draft->state_;
        const DeviceGuard guard(state.device);
        if (state.rows > 0) {
            state.submit_proposals();
        }
    }
    std::array<std::vector<DraftTokens>, dep_ranks> results;
    for (size_t rank = 0; rank < ranks.size(); ++rank) {
        auto& state = *ranks[rank]->state_;
        const DeviceGuard guard(state.device);
        state.finish_proposals();
        results[rank] = state.result;
    }
    return results;
}

DraftCommit DraftModel::verify(size_t proposal_row, std::span<const float> target_rows,
                               DraftRandom& random) const {
    const auto& token_block = state_->result.at(proposal_row);
    const bool greedy = state_->draws[proposal_row].temperature == 0.0;
    std::array<std::span<const float>, draft_block_size> proposal_rows{};
    if (!greedy) {
        const auto fallback = state_->fallback_rows[proposal_row];
        if (fallback < 0) {
            throw std::logic_error("DSpark verification proposal belongs to the device path");
        }
        for (size_t step = 0; step < proposal_rows.size(); ++step) {
            const size_t offset =
                ((step * state_->fallback_ids.size()) + static_cast<size_t>(fallback)) * vocabulary;
            proposal_rows[step] = {state_->probabilities.data() + offset, vocabulary};
        }
    }
    return verify_draft(token_block.tokens, target_rows, proposal_rows, vocabulary, greedy, random);
}

void DraftModel::launch_verification(float* target_logits, std::span<const DraftVerification> items,
                                     bool cuda_graphs) {
    auto& state = *state_;
    state.verification_count = 0;
    state.stats.verification_bucket = 0;
    if (items.empty()) {
        return;
    }
    if (items.size() > state.device_count) {
        throw std::logic_error("too many DSpark device verification requests");
    }
    const auto& work = state.verification;
    for (size_t index = 0; index < items.size(); ++index) {
        const auto item = items[index];
        const auto& proposal = state.result.at(item.proposal_row);
        if (item.score_offset < 0 || state.draws[item.proposal_row].temperature != 1.0 ||
            state.fallback_rows[item.proposal_row] >= 0) {
            throw std::logic_error("invalid DSpark device verification request");
        }
        auto& input = work.host_items.data()[index];
        input.item = item;
        input.random = proposal.random;
        for (auto& uniform : input.uniform) {
            uniform = input.random.uniform();
        }
    }
    const DeviceGuard guard(state.device);
    check_cuda(cudaMemcpyAsync(work.items.data(), work.host_items.data(),
                               items.size() * sizeof(VerificationDraws), cudaMemcpyHostToDevice,
                               state.stream),
               "upload DSpark device verification inputs");
    state.submit_verification(target_logits, static_cast<int32_t>(items.size()), cuda_graphs);
    check_cuda(cudaMemcpyAsync(work.host_results.data(), work.results.data(),
                               items.size() * sizeof(DraftVerificationResult),
                               cudaMemcpyDeviceToHost, state.stream),
               "read DSpark device verification results");
    state.verification_count = items.size();
}

std::span<const DraftVerificationResult> DraftModel::verification_results() const {
    return {state_->verification.host_results.data(), state_->verification_count};
}
}
