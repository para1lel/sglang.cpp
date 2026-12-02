#include "sglang/ops/deepseek_v41.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace op = sglang::deepseek_v41;
using Bf16 = uint16_t;

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <class T> class Device {
  public:
    explicit Device(size_t size) : size_(size) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), size_ * sizeof(T)));
    }

    explicit Device(std::span<const T> values) : Device(values.size()) {
        cuda_check(cudaMemcpy(data_, values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
    }

    ~Device() {
        cudaFree(data_);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;
    T* get() const {
        return data_;
    }

    std::vector<T> read() const {
        std::vector<T> values(size_);
        cuda_check(cudaMemcpy(values.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }

  private:
    T* data_{};
    size_t size_;
};

float decode(Bf16 bits) {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16U);
}

Bf16 encode(double value) {
    const auto bits = std::bit_cast<uint32_t>(static_cast<float>(value));
    return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

void near(const char* label, size_t index, double actual, double expected, double tolerance) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(label) + "[" + std::to_string(index) + "] expected " +
                                 std::to_string(expected) + ", actual " + std::to_string(actual));
    }
}

void check_bf16(const char* label, size_t index, std::span<const Bf16> actual, double reference) {
    const Bf16 expected = encode(reference);
    const double ulp = std::abs(static_cast<double>(decode(expected + 1)) - decode(expected));
    near(label, index, decode(actual[index]), decode(expected), ulp);
}

void routing(int32_t experts, int32_t k) {
    constexpr size_t rows = 2;
    constexpr float scale = 1.5F;
    std::vector<float> logits(rows * experts, -24.0F);
    std::vector<float> bias(experts);
    const std::array candidates{
        3, 15, 42, 97, experts - 30, experts - 15, experts - 8, experts - 1,
    };
    constexpr std::array<float, candidates.size()> values{-2, 1, 0, 3, -4, 5, 2, 24};
    for (size_t i = 0; i < candidates.size(); ++i) {
        logits[candidates[i]] = values[i];
        logits[experts + candidates[i]] = values[candidates.size() - i - 1];
    }
    bias[experts - 30] = 6.0F;
    bias[experts - 1] = -5.0F;
    const Device<float> input(logits);
    const Device<float> biases(bias);
    const Device<int32_t> ids(rows * k);
    const Device<float> weights(rows * k);
    cuda_check(op::route(input.get(), biases.get(), ids.get(), weights.get(), rows, experts, k,
                         1.0F, scale, nullptr));
    const auto actual_ids = ids.read();
    const auto actual_weights = weights.read();
    for (size_t row = 0; row < rows; ++row) {
        std::vector<double> scores(experts);
        std::vector<int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        for (int32_t i = 0; i < experts; ++i) {
            const double logit = logits[(row * experts) + i];
            scores[i] = std::sqrt(std::log1p(std::exp(logit)));
        }
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return scores[a] + bias[a] > scores[b] + bias[b];
        });
        double sum = 0;
        for (int32_t i = 0; i < k; ++i) {
            sum += scores[order[i]];
        }
        for (int32_t i = 0; i < k; ++i) {
            const size_t slot = (row * k) + i;
            near("route expert", slot, actual_ids[slot], order[i], 0);
            near("route weight", slot, actual_weights[slot], scale * scores[order[i]] / sum, 2e-6);
        }
    }
}

void compressor() {
    constexpr size_t width = op::head_width;
    constexpr float eps = 1e-6F;
    std::array<float, 3 * width> projected{};
    std::array<float, 3 * width> gates{};
    std::array<float, 2 * width> saved{};
    std::array<float, 2 * width> saved_gates{};
    std::array<Bf16, width> norm{};
    for (size_t c = 0; c < width; ++c) {
        projected[c] = 0.7F + (static_cast<float>(c % 13) * 0.0625F);
        projected[width + c] = -0.25F + (static_cast<float>(c % 17) * 0.125F);
        projected[(2 * width) + c] = -1.5F + (static_cast<float>(c % 11) * 0.03125F);
        gates[c] = 50.0F + (static_cast<float>(c % 7) * 0.25F);
        gates[width + c] = 50.0F - (static_cast<float>(c % 5) * 0.125F);
        gates[(2 * width) + c] = -50.0F + (static_cast<float>(c % 3) * 0.5F);
        saved[c] = 4.0F;
        saved[width + c] = 0.2F - (static_cast<float>(c % 23) * 0.03125F);
        saved_gates[c] = -50.0F;
        saved_gates[width + c] = -50.0F - (static_cast<float>(c % 5) * 0.25F);
        norm[c] = encode(0.5 + (static_cast<double>(c % 9) * 0.1875));
    }
    constexpr std::array<op::PairEmission, 3> emissions{{{-2, 2}, {0, -1}, {0, 1}}};
    std::array<Bf16, emissions.size() * width> sentinel{};
    sentinel.fill(encode(-9.0));
    const Device<float> values(projected);
    const Device<float> scores(gates);
    const Device<float> history(saved);
    const Device<float> history_scores(saved_gates);
    const Device<Bf16> norm_gpu(norm);
    const Device<Bf16> latent(sentinel);
    const Device<op::PairEmission> plan(emissions);
    cuda_check(op::compress_pairs(values.get(), scores.get(), history.get(), history_scores.get(),
                                  plan.get(), norm_gpu.get(), latent.get(), emissions.size(), eps,
                                  nullptr));
    const auto actual = latent.read();
    for (const size_t row : {0U, 2U}) {
        std::array<double, width> pooled{};
        for (size_t c = 0; c < width; ++c) {
            const double a = row == 0 ? saved[width + c] : projected[c];
            const double b = projected[((row == 0 ? 2 : 1) * width) + c];
            const double ga = row == 0 ? saved_gates[width + c] : gates[c];
            const double gb = gates[((row == 0 ? 2 : 1) * width) + c];
            const double p = 1.0 / (1.0 + std::exp(gb - ga));
            pooled[c] = std::lerp(b, a, p);
        }
        const double square_sum =
            std::inner_product(pooled.begin(), pooled.end(), pooled.begin(), 0.0);
        const double rms = std::sqrt((square_sum / width) + eps);
        size_t rounded_mismatches = 0;
        for (size_t c = 0; c < width; ++c) {
            const size_t index = (row * width) + c;
            const double expected = pooled[c] / rms * decode(norm[c]);
            check_bf16("compress latent", index, actual, expected);
            rounded_mismatches += static_cast<size_t>(actual[index] != encode(expected));
        }
        near("compress rounded mismatches", row, static_cast<double>(rounded_mismatches), 0.0,
             static_cast<double>(width) / 16.0);
    }
    for (size_t i = width; i < 2 * width; ++i) {
        near("non-emitting pair", i, actual[i], sentinel[i], 0);
    }
}

void sparse_attention() {
    constexpr size_t width = op::head_width;
    constexpr float scale = 0.375F;
    constexpr std::array<float, 2> sink{0.25F, -0.5F};
    constexpr std::array<int32_t, 2> pages{-1, 1};
    constexpr std::array<int32_t, 4> selected{2, -1, 0, 4};
    constexpr std::array span{
        op::QuerySpan{1, 1, 3, 5, 8, 6, 0, 4, SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL},
    };
    constexpr size_t swa_bytes = op::swa_row_bytes;
    constexpr size_t global_bytes = op::global_row_bytes;
    std::array<uint8_t, 4 * swa_bytes> ring{};
    std::array<uint8_t, 4 * swa_bytes> chunk{};
    std::array<uint8_t, 4 * global_bytes> global{};
    constexpr std::array<std::array<double, 2>, 4> records{{{1, -2}, {2, 0.5}, {-1, 1}, {-1.5, 3}}};
    const auto swa_row = [](uint8_t* row, std::array<uint8_t, 2> values, uint8_t scale_code) {
        for (size_t i = 0; i < width; i += 2) {
            row[i] = values[0];
            row[i + 1] = values[1];
        }
        std::fill(row + width, row + swa_bytes, scale_code);
    };
    swa_row(ring.data() + (3 * swa_bytes), {0x38, 0xc0}, 127);
    swa_row(chunk.data() + swa_bytes, {0x38, 0x28}, 128);
    swa_row(chunk.data() + (2 * swa_bytes), {0xc0, 0x40}, 126);
    auto* global_row = global.data() + (2 * global_bytes);
    std::fill(global_row, global_row + (width / 2), 0x5b);
    std::fill(global_row + (width / 2), global_row + global_bytes, 0x38);
    std::array<Bf16, sink.size() * width> query{};
    query[0] = encode(1);
    query[1] = encode(2);
    query[width] = encode(-1.5);
    query[width + 1] = encode(0.5);
    const Device<Bf16> q(query);
    const Device<Bf16> output(query.size());
    const Device<uint8_t> r(ring);
    const Device<uint8_t> c(chunk);
    const Device<uint8_t> g(global);
    const Device<float> s(sink);
    const Device<int32_t> p(pages);
    const Device<int32_t> topk(selected);
    const Device<op::QuerySpan> spans(span);
    cuda_check(op::sparse_attention(q.get(), s.get(), spans.get(),
                                    {r.get(), c.get(), g.get(), p.get(), 2}, topk.get(),
                                    output.get(), 1, sink.size(), selected.size(), scale, nullptr));
    const auto actual = output.read();
    for (size_t head = 0; head < sink.size(); ++head) {
        double denominator = std::exp(sink[head]);
        std::array<double, 2> numerators{};
        for (const auto& record : records) {
            const double dot = (record[0] * decode(query[head * width])) +
                               (record[1] * decode(query[(head * width) + 1]));
            const double mass = std::exp(dot * scale);
            denominator += mass;
            numerators[0] += mass * record[0];
            numerators[1] += mass * record[1];
        }
        for (size_t c = 0; c < width; ++c) {
            const size_t index = (head * width) + c;
            check_bf16("sparse attention", index, actual, numerators[c % 2] / denominator);
        }
    }
}

using Mix = std::array<double, op::hc_coefficients>;

template <size_t stride> void normalize_mix(Mix& mix, double eps) {
    for (size_t i = 0; i < 4; ++i) {
        const size_t first = 8 + (i * (stride == 1 ? 4 : 1));
        double sum = eps;
        for (size_t j = 0; j < 4; ++j) {
            sum += mix[first + (j * stride)];
        }
        for (size_t j = 0; j < 4; ++j) {
            mix[first + (j * stride)] /= sum;
        }
    }
}

constexpr float mix_eps = 1e-6F;
constexpr int32_t mix_iterations = 20;

struct MixWeights {
    std::span<const float> projection;
    std::span<const float> scales;
    std::span<const float> bias;
};

Mix mix_reference(std::span<const Bf16> residual, MixWeights weights) {
    const auto n = residual.size();
    double squares = 0;
    for (const Bf16 value : residual) {
        const double decoded = decode(value);
        squares += decoded * decoded;
    }
    const double rms = std::sqrt((squares / static_cast<double>(n)) + mix_eps);
    Mix mix{};
    for (size_t i = 0; i < mix.size(); ++i) {
        double projected = 0;
        for (size_t j = 0; j < n; ++j) {
            projected += static_cast<double>(decode(residual[j])) * weights.projection[(i * n) + j];
        }
        const double logit =
            (projected / rms * weights.scales[std::min(i / 4, size_t{2})]) + weights.bias[i];
        const double sigmoid = 1.0 / (1.0 + std::exp(-logit));
        if (i < 4) {
            mix[i] = sigmoid + mix_eps;
        } else {
            mix[i] = i < 8 ? 2 * sigmoid : std::exp(logit);
        }
    }
    normalize_mix<1>(mix, 0);
    for (size_t i = 8; i < mix.size(); ++i) {
        mix[i] += mix_eps;
    }
    normalize_mix<4>(mix, mix_eps);
    for (int32_t iteration = 1; iteration < mix_iterations; ++iteration) {
        normalize_mix<1>(mix, mix_eps);
        normalize_mix<4>(mix, mix_eps);
    }
    return mix;
}

void multi_hyper_connection() {
    constexpr size_t width = 16;
    constexpr size_t streams = op::hc_streams;
    constexpr size_t coefficients = op::hc_coefficients;
    constexpr size_t elements = streams * width;
    constexpr size_t rows = 2;
    constexpr std::array scales{1.5F, -0.5F, 2.25F};
    std::array<Bf16, rows * elements> residual{};
    std::array<Bf16, rows * width> branch{};
    std::array<float, elements * coefficients> projection{};
    std::array<float, coefficients> bias{};
    for (size_t i = 0; i < residual.size(); ++i) {
        const auto value = static_cast<int>((i * 7) % 29) - 15;
        residual[i] = encode(0.375 + (value / 8.0));
    }
    for (size_t i = 0; i < branch.size(); ++i) {
        branch[i] = encode((static_cast<int>(i % 5) - 3) / 8.0);
    }
    for (size_t i = 0; i < coefficients; ++i) {
        bias[i] = static_cast<float>(static_cast<int>((i * i) % 17) - 8) * 0.125F;
        for (size_t j = 0; j < elements; ++j) {
            const auto value = static_cast<int>(((i + 3) * j) % 19) - 9;
            projection[(i * elements) + j] = static_cast<float>(value) * 0.0078125F;
        }
    }
    const Device<Bf16> input(residual);
    const Device<Bf16> sublayer(branch);
    const Device<Bf16> pre(branch.size());
    const Device<Bf16> post(residual.size());
    const Device<float> weights(projection);
    const Device<float> factors(scales);
    const Device<float> base(bias);
    const Device<float> mix(rows * coefficients);
    cuda_check(op::mhc_mix(input.get(), weights.get(), factors.get(), base.get(), mix.get(), rows,
                           width, mix_eps, mix_eps, mix_iterations, nullptr));
    cuda_check(op::mhc_pre(input.get(), mix.get(), pre.get(), rows, width, nullptr));
    cuda_check(
        op::mhc_post(sublayer.get(), input.get(), mix.get(), post.get(), rows, width, nullptr));
    const auto actual = mix.read();
    const auto actual_pre = pre.read();
    const auto actual_post = post.read();
    for (size_t row = 0; row < rows; ++row) {
        const auto values = std::span(residual).subspan(row * elements, elements);
        const auto expected = mix_reference(values, {projection, scales, bias});
        for (size_t i = 0; i < coefficients; ++i) {
            const size_t index = (row * coefficients) + i;
            near("mHC coefficient", index, actual[index], expected[i], 3e-6);
        }
        for (size_t c = 0; c < width; ++c) {
            double pre_value = 0;
            for (size_t src = 0; src < streams; ++src) {
                pre_value += expected[src] * decode(values[(src * width) + c]);
            }
            const size_t pre_index = (row * width) + c;
            check_bf16("mHC pre", pre_index, actual_pre, pre_value);
            for (size_t dest = 0; dest < streams; ++dest) {
                double post_value = expected[4 + dest] * decode(branch[pre_index]);
                for (size_t src = 0; src < streams; ++src) {
                    post_value +=
                        expected[8 + (src * streams) + dest] * decode(values[(src * width) + c]);
                }
                const size_t post_index = (row * elements) + (dest * width) + c;
                check_bf16("mHC post", post_index, actual_post, post_value);
            }
        }
    }
}

struct PackedCase {
    op::CacheFormat format;
    size_t width;
    size_t group;
    uint8_t values[2];
    uint8_t scales[2];
};

void pack_records() {
    constexpr std::array cases{
        PackedCase{op::CacheFormat::swa_mxfp8, 512, 32, {0x7e, 0xfe}, {126, 127}},
        PackedCase{op::CacheFormat::global_nvfp4, 512, 16, {0xf7, 0xf7}, {0x30, 0x38}},
        PackedCase{op::CacheFormat::index_mxfp4, 128, 32, {0xf7, 0xf7}, {126, 127}},
    };
    constexpr std::array<int64_t, 2> slots{1, -1};
    constexpr uint8_t sentinel = 0x69;
    const Device<int64_t> locations(slots);
    for (const auto& spec : cases) {
        const bool fp8 = spec.format == op::CacheFormat::swa_mxfp8;
        const size_t value_bytes = fp8 ? spec.width : spec.width / 2;
        const size_t row_bytes = value_bytes + (spec.width / spec.group);
        const double maximum = fp8 ? 448.0 : 6.0;
        std::vector<Bf16> input(2 * spec.width, encode(-1.0));
        std::vector<uint8_t> initial(3 * row_bytes, sentinel);
        for (size_t c = 0; c < spec.width; ++c) {
            const double magnitude = maximum * (c / spec.group % 2 == 0 ? 0.5 : 1.0);
            input[c] = encode(c % 2 == 0 ? magnitude : -magnitude);
        }
        const Device<Bf16> values(input);
        const Device<uint8_t> output(initial);
        cuda_check(op::pack(values.get(), locations.get(), output.get(), slots.size(), spec.format,
                            nullptr));
        const auto actual = output.read();
        for (size_t i = 0; i < 3 * row_bytes; ++i) {
            uint8_t expected = sentinel;
            if (i / row_bytes == 1) {
                const size_t pos = i % row_bytes;
                expected =
                    pos < value_bytes ? spec.values[pos % 2] : spec.scales[(pos - value_bytes) % 2];
            }
            near("packed cache byte", i, actual[i], expected, 0);
        }
    }
}

std::vector<int32_t> select_reference(std::vector<int32_t> ids, std::span<const float> scores,
                                      size_t count) {
    std::stable_sort(ids.begin(), ids.end(),
                     [&](int32_t lhs, int32_t rhs) { return scores[lhs] > scores[rhs]; });
    ids.resize(std::min(count, ids.size()));
    std::sort(ids.begin(), ids.end());
    ids.resize(count, -1);
    return ids;
}

void check_index_scores(std::span<const float> actual, std::span<const float> expected) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            near("index score", i, actual[i], expected[i], 0);
        }
    }
}

void check_selected_ids(const char* label, const Device<int32_t>& selected,
                        std::span<const int32_t> expected) {
    const auto actual = selected.read();
    for (size_t i = 0; i < expected.size(); ++i) {
        near(label, i, actual[i], expected[i], 0);
    }
}

constexpr size_t index_page_rows = 8;
constexpr float masked_index_score = -std::numeric_limits<float>::infinity();

std::vector<float> reordered_index_scores(std::span<const int32_t> blocks,
                                          std::span<const float> scores) {
    std::vector<float> expected;
    expected.reserve(blocks.size() * index_page_rows);
    for (const int32_t block : blocks) {
        const size_t start = block * index_page_rows;
        for (size_t i = start; i < start + index_page_rows; ++i) {
            expected.push_back(i < scores.size() ? scores[i] : masked_index_score);
        }
    }
    return expected;
}

void index_selection() {
    constexpr int32_t visible = 27;
    constexpr size_t heads = 33;
    constexpr size_t k = 7;
    constexpr size_t bytes = op::index_row_bytes;
    constexpr size_t values_bytes = op::index_width / 2;
    constexpr float scale = 0.5F;
    constexpr std::array<int32_t, 5> pages{0, 2, -1, 0, 1};
    constexpr std::array spans{
        op::QuerySpan{0, 0, 0, 0, 0, 0, 1, visible, SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL},
    };
    constexpr std::array<uint8_t, 4> codes{2, 4, 10, 12};
    constexpr std::array<float, 4> levels{1, 2, -1, -2};
    std::array<uint8_t, 3 * index_page_rows * bytes> keys{};
    std::array<uint8_t, heads * bytes> queries{};
    std::array<Bf16, heads> weights{};
    std::array<float, visible> expected{};
    std::vector<int32_t> valid;
    using ActiveQuery = std::pair<size_t, uint8_t>;
    constexpr std::array active_queries{
        ActiveQuery{0, 0xa2},
        ActiveQuery{1, 0x4a},
        ActiveQuery{32, 0x22},
    };
    for (const auto& [offset, code] : active_queries) {
        auto* query = queries.data() + (offset * bytes);
        query[0] = code;
        std::fill(query + values_bytes, query + bytes, 127);
    }
    weights[0] = encode(1);
    weights[1] = encode(-0.5);
    weights[32] = encode(2);
    expected.fill(masked_index_score);
    for (int32_t i = 0; i < visible; ++i) {
        const int32_t page = pages[1 + (i / index_page_rows)];
        if (page < 0) {
            continue;
        }
        valid.push_back(i);
        const size_t slot = (static_cast<size_t>(page) * index_page_rows) + (i % index_page_rows);
        auto* key = keys.data() + (slot * bytes);
        const int32_t first = i % 4;
        const int32_t second = (i / 3) % 4;
        const int32_t exponent = ((i / 4) % 3) - 1;
        key[0] = codes[first] | (static_cast<unsigned>(codes[second]) << 4U);
        std::fill(key + values_bytes, key + bytes, 127 + exponent);
        const float a = std::ldexp(levels[first], exponent);
        const float b = std::ldexp(levels[second], exponent);
        expected[i] = scale * (std::max(a - b, 0.0F) - (0.5F * std::max(-a + (2 * b), 0.0F)) +
                               (2 * std::max(a + b, 0.0F)));
    }
    const Device<uint8_t> key_gpu(keys);
    const Device<uint8_t> query_gpu(queries);
    const Device<Bf16> weight_gpu(weights);
    const Device<int32_t> page_gpu(pages);
    const Device<int32_t> selected(k);
    const Device<int32_t> candidate_gpu(2);
    const Device<op::QuerySpan> span_gpu(spans);
    const Device<float> scores(32);
    op::IndexPlan plan{
        key_gpu.get(),
        page_gpu.get(),
        span_gpu.get(),
        nullptr,
        candidate_gpu.get(),
        selected.get(),
        scores.get(),
        index_page_rows,
        1,
        heads,
        k,
        2,
        32,
        nullptr,
        0,
        0,
        -1,
        0,
    };
    cuda_check(op::index_select(query_gpu.get(), weight_gpu.get(), plan, scale, nullptr));
    check_index_scores(scores.read(), expected);
    check_selected_ids("index selected id", selected, select_reference(valid, expected, k));
    const auto blocks = candidate_gpu.read();
    const auto best = [&](size_t block) {
        const auto group = std::span(expected).subspan(block * index_page_rows, index_page_rows);
        return *std::max_element(group.begin(), group.end());
    };
    near("index candidate block", 0, blocks[0], best(0) >= best(2) ? 0 : 2, 0);
    near("index candidate block", 1, blocks[1], 3, 0);
    constexpr std::array<int32_t, 3> reordered_blocks{3, 0, 1};
    const Device<int32_t> reordered_gpu(reordered_blocks);
    plan.candidates = reordered_gpu.get();
    plan.candidate_output = nullptr;
    plan.candidate_count = reordered_blocks.size();
    cuda_check(op::index_select(query_gpu.get(), weight_gpu.get(), plan, scale, nullptr));
    check_index_scores(scores.read(), reordered_index_scores(reordered_blocks, expected));
    std::erase_if(valid, [](int32_t i) { return i >= 16 && i < 24; });
    check_selected_ids("index selected candidate", selected, select_reference(valid, expected, k));
}

void draft_markov() {
    constexpr size_t vocab = 17;
    constexpr size_t rank = 256;
    constexpr size_t rows = 3;
    constexpr int32_t noise = 128799;
    constexpr size_t block = 6;
    constexpr std::array<int32_t, rows> previous{3, 11, -1};
    constexpr std::array<int32_t, rows> anchors{1, 10, 13};
    std::array<Bf16, vocab * rank> embed{};
    std::array<Bf16, vocab * rank> head{};
    std::array<float, rows * vocab> base{};
    for (int32_t i = 0; i < static_cast<int32_t>(vocab); ++i) {
        embed[(i * rank) + 13] = encode((i - 9) * 0.25);
        embed[(i * rank) + 193] = encode((i - 4) * 0.5);
        head[(i * rank) + 13] = encode(((i % 5) - 2) * 0.5);
        head[(i * rank) + 193] = encode(0.125 * i);
    }
    for (int32_t i = 0; i < static_cast<int32_t>(base.size()); ++i) {
        base[i] = static_cast<float>((i % 13) - 7) * 0.0625F;
    }
    const Device<Bf16> from(embed);
    const Device<Bf16> to(head);
    const Device<float> logits(base);
    const Device<float> output(base.size());
    const Device<int32_t> prior(previous);
    const Device<int32_t> seed(anchors);
    const Device<int32_t> draft(rows * block);
    cuda_check(op::dspark_tokens(seed.get(), noise, draft.get(), rows, block, nullptr));
    cuda_check(op::dspark_markov(logits.get(), prior.get(), from.get(), to.get(), output.get(),
                                 rows, vocab, rank, nullptr));
    const auto tokens = draft.read();
    const auto actual = output.read();
    for (size_t row = 0; row < rows; ++row) {
        for (size_t i = 0; i < block; ++i) {
            const size_t index = (row * block) + i;
            near("draft anchor or noise", index, tokens[index], i == 0 ? anchors[row] : noise, 0);
        }
        for (int32_t i = 0; i < static_cast<int32_t>(vocab); ++i) {
            const size_t index = (row * vocab) + i;
            double expected = base[index];
            if (const int32_t p = previous[row]; p >= 0) {
                expected += ((p - 9) * 0.25 * ((i % 5) - 2) * 0.5) + ((p - 4) * 0.5 * i * 0.125);
            }
            near("draft Markov logit", index, actual[index], expected, 0);
        }
    }
}

constexpr size_t linear_patterns = 10;
constexpr size_t scale_width = 32;
constexpr std::array<size_t, 6> linear_positions{0, 1, 2, 3, 30, 31};
constexpr std::array linear_activations{1.75, -1.1875, 0.5625, -0.3125, 0.0, 1.0625};
constexpr std::array rounded_activations{1.75, -1.25, 0.5625, -0.3125, 0.0, 1.0};

double activation_factor(size_t row, size_t group) {
    const int32_t exponent = (static_cast<int32_t>(row % 5) - 2) * (group == 0 ? 1 : -1);
    return std::ldexp(row % 2 == 0 ? 1.0 : -1.0, exponent);
}

struct ProjectionCase {
    op::WeightFormat format{};
    int32_t rows{};
    int32_t cols{};
    int32_t channels{};
    bool check_fp32 = false;
    bool check_experts = false;
};

struct ProjectionWeights {
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> scales;
    std::vector<double> expected;
};

ProjectionWeights projection_weights(const ProjectionCase& spec) {
    constexpr std::array<uint8_t, 4> fp8_codes{0x38, 0xc0, 0x30, 0xa0};
    constexpr std::array<uint8_t, 4> fp4_codes{2, 12, 1, 9};
    constexpr std::array fp8_levels{1.0, -2.0, 0.5, -0.125};
    constexpr std::array fp4_levels{1.0, -2.0, 0.5, -0.5};
    const bool fp8 = spec.format == op::WeightFormat::mxfp8;
    const auto& codes = fp8 ? fp8_codes : fp4_codes;
    const auto& levels = fp8 ? fp8_levels : fp4_levels;
    const auto cols = static_cast<size_t>(spec.cols);
    const auto channels = static_cast<size_t>(spec.channels);
    const size_t groups = cols / scale_width;
    const size_t scale_rows = fp8 ? (channels + scale_width - 1) / scale_width : channels;
    ProjectionWeights fixture{
        std::vector<uint8_t>(channels * cols / (fp8 ? 1 : 2)),
        std::vector<uint8_t>(scale_rows * groups),
        std::vector<double>(linear_patterns * channels),
    };
    for (size_t n = 0; n < channels; ++n) {
        for (size_t group = 0; group < groups; ++group) {
            const size_t scale_row = fp8 ? n / scale_width : n;
            const auto row_exponent = static_cast<int32_t>(scale_row % 3) - 1;
            const auto col_exponent = static_cast<int32_t>((group * 3) % 5) - 2;
            const int32_t exponent = (row_exponent * 3) + col_exponent;
            fixture.scales[(scale_row * groups) + group] = 127 + exponent;
            for (size_t i = 0; i < linear_positions.size(); ++i) {
                const size_t code = (n + group + i) % codes.size();
                const size_t col = (group * scale_width) + linear_positions[i];
                const size_t offset = (n * cols) + col;
                if (fp8) {
                    fixture.bytes[offset] = codes[code];
                } else {
                    fixture.bytes[offset / 2] |= static_cast<unsigned>(codes[code])
                                                 << (4U * (col % 2U));
                }
                const double weight = std::ldexp(levels[code], exponent);
                for (size_t pattern = 0; pattern < linear_patterns; ++pattern) {
                    const double activation =
                        rounded_activations[i] * activation_factor(pattern, group);
                    fixture.expected[(pattern * channels) + n] += activation * weight;
                }
            }
        }
    }
    return fixture;
}

std::vector<Bf16> projection_input(const ProjectionCase& spec) {
    const auto rows = static_cast<size_t>(spec.rows);
    const auto cols = static_cast<size_t>(spec.cols);
    std::vector<Bf16> input(rows * cols);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t group = 0; group < cols / scale_width; ++group) {
            const double factor = activation_factor(row, group);
            const size_t offset = (row * cols) + (group * scale_width);
            for (size_t i = 0; i < linear_activations.size(); ++i) {
                input[offset + linear_positions[i]] = encode(factor * linear_activations[i]);
            }
        }
    }
    return input;
}

void check_expert_projection(const ProjectionCase& spec, const Device<Bf16>& values,
                             op::Matrix matrix, ProjectionWeights& fixture,
                             const Device<Bf16>& output) {
    for (auto& exponent : fixture.scales) {
        ++exponent;
    }
    const Device<uint8_t> doubled_scales(fixture.scales);
    auto doubled_matrix = matrix;
    doubled_matrix.scales = doubled_scales.get();
    const std::array expert_weights{matrix, doubled_matrix};
    std::vector<op::ExpertTile> jobs;
    for (int32_t end = spec.rows; end > 0; --end) {
        jobs.push_back({end % 2, end - 1, end});
    }
    const Device<op::Matrix> experts(expert_weights);
    const Device<op::ExpertTile> tiles(jobs);
    const size_t count = static_cast<size_t>(spec.rows) * spec.channels;
    cuda_check(cudaMemset(output.get(), 0xff, count * sizeof(Bf16)));
    cuda_check(op::linear_experts(values.get(), experts.get(), output.get(), tiles.get(), spec.rows,
                                  spec.channels, false, nullptr));
    const auto actual = output.read();
    for (size_t i = 0; i < count; ++i) {
        const double multiplier = i / spec.channels % 2 == 0 ? 2.0 : 1.0;
        check_bf16("expert linear BF16", i, actual,
                   multiplier * fixture.expected[i % fixture.expected.size()]);
    }
}

void linear_projection(const ProjectionCase& spec) {
    auto fixture = projection_weights(spec);
    const Device<uint8_t> weights(fixture.bytes);
    const Device<uint8_t> weighting(fixture.scales);
    const Device<Bf16> values(projection_input(spec));
    const op::Matrix matrix{weights.get(), weighting.get(), spec.channels, spec.cols, spec.format};
    const size_t count = static_cast<size_t>(spec.rows) * spec.channels;
    if (spec.check_fp32) {
        const Device<float> fp32(count);
        cuda_check(op::linear(values.get(), matrix, fp32.get(), spec.rows, op::Scalar::bf16,
                              op::Scalar::fp32, nullptr));
        const auto actual = fp32.read();
        for (size_t i = 0; i < count; ++i) {
            near("linear FP32", i, actual[i], fixture.expected[i % fixture.expected.size()], 1e-5);
        }
    }
    const Device<Bf16> bf16(count);
    cuda_check(op::linear(values.get(), matrix, bf16.get(), spec.rows, op::Scalar::bf16,
                          op::Scalar::bf16, nullptr));
    const auto rounded = bf16.read();
    for (size_t i = 0; i < count; ++i) {
        check_bf16("linear BF16", i, rounded, fixture.expected[i % fixture.expected.size()]);
    }
    if (spec.check_experts) {
        check_expert_projection(spec, values, matrix, fixture, bf16);
    }
}

double router_activation(size_t row, size_t group, size_t lane) {
    return (static_cast<int32_t>(((row * 3) + group + (lane * 7)) % 17) - 8) * 0.25;
}

double router_weight(size_t channel, size_t group, size_t lane) {
    return (static_cast<int32_t>(((channel * 5) + (group * 3) + lane) % 19) - 9) * 0.125;
}

void router_projection(int32_t rows, int32_t channels) {
    constexpr int32_t width = 5120;
    constexpr size_t groups = width / scale_width;
    std::vector<Bf16> activations(static_cast<size_t>(rows) * width);
    std::vector<Bf16> weights(static_cast<size_t>(channels) * width);
    for (size_t group = 0; group < groups; ++group) {
        for (const size_t lane : linear_positions) {
            const size_t col = (group * scale_width) + lane;
            for (int32_t row = 0; row < rows; ++row) {
                const size_t offset = (static_cast<size_t>(row) * width) + col;
                activations[offset] = encode(router_activation(row, group, lane));
            }
            for (int32_t channel = 0; channel < channels; ++channel) {
                const size_t offset = (static_cast<size_t>(channel) * width) + col;
                weights[offset] = encode(router_weight(channel, group, lane));
            }
        }
    }
    const Device<Bf16> input(activations);
    const Device<Bf16> weight(weights);
    const Device<float> output(static_cast<size_t>(rows) * channels);
    const op::Matrix matrix{weight.get(), nullptr, channels, width, op::WeightFormat::bf16};
    cuda_check(op::linear(input.get(), matrix, output.get(), rows, op::Scalar::bf16,
                          op::Scalar::fp32, nullptr));
    const auto actual = output.read();
    for (int32_t row = 0; row < rows; ++row) {
        for (int32_t channel = 0; channel < channels; ++channel) {
            double expected = 0;
            for (size_t group = 0; group < groups; ++group) {
                for (const size_t lane : linear_positions) {
                    expected +=
                        router_activation(row, group, lane) * router_weight(channel, group, lane);
                }
            }
            const size_t i = (static_cast<size_t>(row) * channels) + channel;
            near("router projection FP32", i, actual[i], expected, 0);
        }
    }
}
}

int main() {
    try {
        routing(384, 6);
        routing(128, 3);
        compressor();
        sparse_attention();
        multi_hyper_connection();
        pack_records();
        index_selection();
        draft_markov();
        for (const auto format : {op::WeightFormat::mxfp8, op::WeightFormat::mxfp4}) {
            for (const int32_t rows : {7, 33}) {
                linear_projection({format, rows, 64, 33, true});
            }
            linear_projection({format, 129, 512, 257, false});
        }
        for (const int32_t rows : {24, 96}) {
            router_projection(rows, 384);
            router_projection(rows, 128);
        }
        for (const int32_t rows : {4, 8, 24}) {
            linear_projection({op::WeightFormat::mxfp8, rows, 5120, 2304});
            linear_projection({op::WeightFormat::mxfp8, rows, 2304, 5120});
        }
        linear_projection({op::WeightFormat::mxfp4, 7, 5120, 257, true, true});
        linear_projection({op::WeightFormat::mxfp4, 65536, 64, 33, true});
        std::cout
            << "DeepSeek V4.1 operators passed: route 384/6 and 128/3, compressor, sparse MLA,\n"
               "mHC, cache packing, index selection, DSpark Markov, MXFP8/MXFP4 projection,\n"
               "and production-shape router and shared projections\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
