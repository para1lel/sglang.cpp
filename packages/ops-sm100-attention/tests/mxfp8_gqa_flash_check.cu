#include "sglang/ops_sm100_attention/testing/mxfp8_gqa_checks.h"

#include "sglang/mxfp8_gqa.h"
#include "sglang/text/prefill_attn_sm100.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iomanip>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gqa_test {

namespace {

using namespace sglang;
using Byte = std::uint8_t;
using BFloat = __nv_bfloat16;

constexpr int channels = mxfp8_head_dim;
constexpr int row_width = mxfp8_query_heads * channels;
constexpr int queries_per_kv = mxfp8_query_heads / mxfp8_kv_heads;
constexpr int rows = 1024;
constexpr int guard = 32;
constexpr int first_scale = 116;
constexpr int scale_count = 12;
constexpr unsigned head_blocks = mxfp8_query_heads / 2;
constexpr std::size_t output_elements = static_cast<std::size_t>(rows) * row_width;

struct InputShape {
    int tokens{};
    int count = rows;
    std::mt19937::result_type seed = 1729;
};

struct Input {
    int physical_pages;
    std::vector<std::int32_t> pages;
    std::vector<Byte> keys, values, key_scales, value_scales;
    std::vector<BFloat> queries;

    explicit Input(InputShape shape)
        : physical_pages(((shape.tokens + mxfp8_page_size - 1) / mxfp8_page_size) + 3),
          keys(physical_pages * mxfp8_payload_bytes_per_page, 0x7f), values(keys),
          key_scales(physical_pages * mxfp8_scale_bytes_per_page, 255), value_scales(key_scales),
          queries(static_cast<std::size_t>(shape.count) * row_width) {
        pages = identity_page_mapping(physical_pages);
        std::mt19937 random(shape.seed);
        std::shuffle(pages.begin(), pages.end(), random);
        pages.resize(physical_pages - 3);
        for (int token = 0; token < shape.tokens; ++token) {
            for (int head = 0; head < mxfp8_kv_heads; ++head) {
                const auto payload = payload_offset(token, head);
                const auto scale = scale_offset(token, head);
                for (int channel = 0; channel < channels; ++channel) {
                    const auto key = random() % 254;
                    const auto value = random() % 254;
                    keys[payload + channel] = static_cast<Byte>(key + (key >= 127 ? 1 : 0));
                    values[payload + channel] = static_cast<Byte>(value + (value >= 127 ? 1 : 0));
                }
                for (int group = 0; group < mxfp8_groups; ++group) {
                    key_scales[scale + group] = static_cast<Byte>(first_scale + (random() % 6));
                    value_scales[scale + group] = static_cast<Byte>(first_scale + (random() % 8));
                }
            }
        }
        for (auto& query : queries) {
            query = __float2bfloat16_rn((static_cast<float>(random() % 513) - 256.0F) / 128.0F);
        }
    }

    std::size_t payload_offset(int token, int head) const {
        const auto page = static_cast<std::size_t>(pages[token / mxfp8_page_size]);
        return (page * mxfp8_payload_bytes_per_page) +
               (row_index(token % mxfp8_page_size, head, mxfp8_kv_heads) * channels);
    }

    std::size_t scale_offset(int token, int head) const {
        const auto page_head = row_index(pages[token / mxfp8_page_size], head, mxfp8_kv_heads);
        return scale_index(page_head, {token % mxfp8_page_size, 0});
    }

    void add_causal_marker(int position, int row) {
        const auto marker = payload_offset(position + row, 0);
        const auto scale = scale_offset(position + row, 0);
        std::fill_n(keys.data() + marker, mxfp8_group_size, 0);
        std::fill_n(values.data() + marker, mxfp8_group_size, 0);
        keys[marker] = 0x7e;
        values[marker] = 0x48;
        key_scales[scale] = 127;
        value_scales[scale] = 127;
        for (int query_row : {row - 1, row}) {
            auto* const query = queries.data() + (static_cast<std::size_t>(query_row) * row_width);
            std::fill_n(query, channels, __float2bfloat16_rn(0));
            *query = __float2bfloat16_rn(2);
        }
    }

    void add_score_overflow(int position, int row = 1) {
        for (int token = 0; token <= position + row; ++token) {
            std::fill_n(keys.data() + payload_offset(token, 0), channels, 0);
        }
        const auto key = payload_offset(position + row, 0);
        const auto scale = scale_offset(position + row, 0);
        std::fill_n(keys.data() + key, channels, 0x40);
        std::fill_n(key_scales.data() + scale, mxfp8_groups, 127);
        std::fill_n(queries.data() + (static_cast<std::size_t>(row) * row_width), channels,
                    __float2bfloat16_rn(0x1p126F));
    }
};

using DecodeTable = std::array<std::array<double, 256>, scale_count>;

DecodeTable make_decode_table() {
    DecodeTable table{};
    for (int scale = 0; scale < scale_count; ++scale) {
        for (int code = 0; code < 256; ++code) {
            table[scale][code] =
                decode_value({static_cast<Byte>(code), static_cast<Byte>(scale + first_scale)});
        }
    }
    return table;
}

struct Sample {
    std::size_t offset;
    std::array<double, channels> reference;
};

template <class Keys, class Values>
void reference_head(const __nv_bfloat16* queries, Keys keys, Values values,
                    std::span<double> scores, Normalize normalize, double* result) {
    std::array<double, channels> query{};
    std::transform(queries, queries + query.size(), query.begin(), __bfloat162float);
    for (std::size_t token = 0; token < scores.size(); ++token) {
        const auto row = keys(token);
        double dot = 0;
        for (std::size_t channel = 0; channel < query.size(); ++channel) {
            dot += query[channel] * static_cast<double>(row[channel]);
        }
        scores[token] = dot / 16;
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double mass = 0;
    for (auto& score : scores) {
        score = std::exp(score - maximum);
        mass += score;
    }
    for (std::size_t token = 0; token < scores.size(); ++token) {
        const auto row = values(token);
        const double weight =
            normalize == Normalize::weights ? scores[token] / mass : scores[token];
        for (std::size_t channel = 0; channel < query.size(); ++channel) {
            result[channel] += weight * static_cast<double>(row[channel]);
        }
    }
    if (normalize == Normalize::output) {
        for (std::size_t channel = 0; channel < query.size(); ++channel) {
            result[channel] /= mass;
        }
    }
}

struct PackedReferenceRow {
    const DecodeTable* table;
    const Byte* payload;
    const Byte* scales;

    double operator[](std::size_t channel) const {
        return (*table)[scales[channel / mxfp8_group_size] - first_scale][payload[channel]];
    }
};

std::vector<Sample> attention_samples(const Input& input, QueryRows query) {
    const auto table = make_decode_table();
    std::vector<Sample> samples;
    for (int row : {0, 1, 62, 63, 64, 65, 66, 67, query.count - 2, query.count - 1}) {
        for (int head : {0, 1, queries_per_kv, 2 * queries_per_kv, mxfp8_query_heads - 1}) {
            const auto offset = row_index(row, head, mxfp8_query_heads) * channels;
            auto& sample = samples.emplace_back(Sample{offset, {}});
            const int kv_head = head / queries_per_kv;
            const int visible = query.start + row + 1;
            const auto map = [&](int token, const auto& payload, const auto& scales) {
                return PackedReferenceRow{
                    &table,
                    payload.data() + input.payload_offset(token, kv_head),
                    scales.data() + input.scale_offset(token, kv_head),
                };
            };
            const auto key = [&](std::size_t token) {
                return map(static_cast<int>(token), input.keys, input.key_scales);
            };
            const auto value = [&](std::size_t token) {
                return map(static_cast<int>(token), input.values, input.value_scales);
            };
            std::vector<double> scores(visible);
            reference_head(input.queries.data() + offset, key, value, scores, Normalize::output,
                           sample.reference.data());
        }
    }
    return samples;
}

struct Dispatch {
    const char* kernel;
    unsigned grid_width;
    unsigned grid_height = head_blocks;
    unsigned grid_depth = 1;
    unsigned block_width = 0;
    int cluster_width = 0;
};

constexpr Dispatch flash{"flash_prefill_attentionILi88ELb1ELb1EE", 12, head_blocks, 1, 352};
constexpr Dispatch tmem_paired{"tmem_pair_attentionILb0EE", rows / 64, head_blocks, 1, 416, 2};
constexpr Dispatch tmem_paired_tail{"tmem_pair_attentionILb1EE", rows / 64, head_blocks, 1, 416, 2};
constexpr Dispatch exact{"tiled_prefill_attention", rows, head_blocks, 1, 256};
constexpr Dispatch multirow{"multirow_prefill_attention", rows / 4};
constexpr Dispatch protected_rows{"protected_prefill_attention", rows};

constexpr Dispatch flash_dispatch(int count) {
    return {
        count % 64 == 0 ? "flash_prefill_attentionILi64ELb0E" : "flash_prefill_attentionILi64ELb1E",
        static_cast<unsigned>((count + 63) / 64),
    };
}

constexpr Dispatch ordered_dispatch(int count) {
    return {"multirow_prefill_attention", static_cast<unsigned>((count / 4) + (count % 4))};
}

void check_dispatch_errors(cudaStream_t stream) {
    struct Case {
        const char* label;
        int position;
        int count;
        cudaError_t expected;
    };
    constexpr std::array cases{
        Case{"empty input", 0, 0, cudaSuccess},
        Case{"negative position", -1, rows, cudaErrorInvalidValue},
        Case{"negative row count", 0, -1, cudaErrorInvalidValue},
        Case{
            "visible length overflow",
            std::numeric_limits<int>::max(),
            rows,
            cudaErrorInvalidValue,
        },
        Case{
            "first overflowing visible length",
            std::numeric_limits<int>::max() - rows + 1,
            rows,
            cudaErrorInvalidValue,
        },
        Case{"paired missing cache and page table", 8192, rows, cudaErrorInvalidValue},
    };
    std::array<cudaError_t, cases.size()> statuses{};
    const Mxfp8KvCache cache{};
    const Mxfp8PageTable pages{};
    Graph graph(stream, "Begin invalid prefill capture");
    for (std::size_t index = 0; index < cases.size(); ++index) {
        const auto& request = cases[index];
        statuses[index] = decoder::tensor_core_multirow_prefill_gqa(
            cache, pages, request.position, request.count, nullptr, nullptr, stream);
    }
    check_cuda(graph.end_capture(stream), "End invalid prefill capture");
    if (graph.node_count("Count invalid prefill launches") != 0) {
        throw std::runtime_error("Empty or invalid prefill dispatched a kernel");
    }
    for (std::size_t index = 0; index < cases.size(); ++index) {
        const auto& request = cases[index];
        if (statuses[index] != request.expected) {
            throw std::runtime_error(std::string(request.label) + ": expected " +
                                     cudaGetErrorName(request.expected) + ", got " +
                                     cudaGetErrorName(statuses[index]));
        }
        std::cout << "MXFP8 prefill " << request.label
                  << " status=" << cudaGetErrorName(statuses[index]) << " launches=0\n";
    }
}

void check_kernel(const char* label, cudaGraphNode_t node, Dispatch expected) {
    cudaKernelNodeParams params{};
    check_cuda(cudaGraphKernelNodeGetParams(node, &params), "Get Flash check kernel parameters");
    const char* name = nullptr;
    check_cuda(cudaFuncGetName(&name, params.func), "Name Flash check kernel");
    std::cout << "MXFP8 prefill " << label << " launch " << name << " grid=" << params.gridDim.x
              << 'x' << params.gridDim.y << 'x' << params.gridDim.z
              << " block=" << params.blockDim.x << 'x' << params.blockDim.y << 'x'
              << params.blockDim.z << " shared_bytes=" << params.sharedMemBytes << '\n';
    if (std::string_view(name).find(expected.kernel) == std::string_view::npos ||
        params.gridDim.x != expected.grid_width || params.gridDim.y != expected.grid_height ||
        params.gridDim.z != expected.grid_depth ||
        ((expected.block_width != 0U) && (params.blockDim.x != expected.block_width ||
                                          params.blockDim.y != 1 || params.blockDim.z != 1))) {
        throw std::runtime_error(std::string(label) + ": expected " + expected.kernel +
                                 " grid=" + std::to_string(expected.grid_width) + "x" +
                                 std::to_string(expected.grid_height) + "x" +
                                 std::to_string(expected.grid_depth));
    }
    if (expected.cluster_width != 0) {
        cudaFuncAttributes attributes{};
        check_cuda(cudaFuncGetAttributes(&attributes, params.func), "Read prefill cluster shape");
        if (attributes.requiredClusterWidth != expected.cluster_width ||
            attributes.requiredClusterHeight != 1 || attributes.requiredClusterDepth != 1) {
            throw std::runtime_error(std::string(label) + ": unexpected prefill cluster shape");
        }
    }
}

void check_dispatch(const char* label, const Graph& graph, Dispatch expected) {
    if (graph.node_count("Count Flash check launch nodes") != 1) {
        throw std::runtime_error(std::string(label) + ": expected one prefill CUDA graph node");
    }
    check_kernel(label, graph.first_node("Get Flash check launch node"), expected);
}

void check_guards(const char* label, const std::vector<BFloat>& output, int count) {
    const auto elements = static_cast<std::size_t>(count) * row_width;
    if (!poisoned(output, 0, guard)) {
        throw std::runtime_error(std::string(label) + ": prefix output guard overwritten");
    }
    if (!poisoned(output, guard + elements, output.size())) {
        throw std::runtime_error(std::string(label) + ": inactive output overwritten");
    }
}

void check_output(const char* label, const std::vector<BFloat>& output,
                  const std::vector<Sample>& samples, int count) {
    check_guards(label, output, count);
    const auto elements = static_cast<std::size_t>(count) * row_width;
    for (std::size_t index = 0; index < elements; ++index) {
        if (!std::isfinite(__bfloat162float(output[guard + index]))) {
            throw std::runtime_error(std::string(label) + ": nonfinite output at " +
                                     std::to_string(index));
        }
    }
    std::vector<double> absolute_errors;
    double squared_error = 0;
    double squared_reference = 0;
    std::size_t worst_offset = 0;
    for (const auto& sample : samples) {
        for (int channel = 0; channel < channels; ++channel) {
            const auto offset = sample.offset + channel;
            const double actual = __bfloat162float(output[guard + offset]);
            const double reference = sample.reference[channel];
            const double error = std::abs(actual - reference);
            if (absolute_errors.empty() || error > absolute_errors[worst_offset]) {
                worst_offset = absolute_errors.size();
            }
            absolute_errors.push_back(error);
            squared_error += error * error;
            squared_reference += reference * reference;
        }
    }
    const auto offset = samples[worst_offset / channels].offset + (worst_offset % channels);
    std::sort(absolute_errors.begin(), absolute_errors.end());
    const double max_abs = absolute_errors.back();
    const double p99_abs = absolute_errors[((absolute_errors.size() * 99) - 1) / 100];
    const double nrmse = std::sqrt(squared_error / squared_reference);
    std::cout << "MXFP8 prefill " << label << " FP64 samples=" << absolute_errors.size()
              << std::setprecision(8) << " p99_abs=" << p99_abs << " max_abs=" << max_abs
              << " nrmse=" << nrmse << " worst_row=" << offset / row_width
              << " head=" << offset % row_width / channels << " channel=" << offset % channels
              << '\n';
    if (max_abs >= 0.08 || nrmse >= 0.005) {
        throw std::runtime_error(std::string(label) + ": FP64 error exceeds regression tolerance");
    }
}

struct RunOptions {
    int count = rows;
    CacheOffsets offset{};
    bool use_exact = false;
    bool repeat_graph = false;
};

struct DispatchCase {
    const char* label = nullptr;
    int first = 0;
    Dispatch dispatch;
    RunOptions options{};
};

struct DeviceInput {
    const Input& input;
    cudaStream_t stream;
    RawCache raw;
    DeviceBuffer<std::int32_t> pages;
    DeviceBuffer<BFloat> queries;
    DeviceBuffer<BFloat> output{output_elements + (std::size_t{2} * guard)};

    DeviceInput(const Input& source, cudaStream_t execution_stream)
        : input(source), stream(execution_stream), raw(input.physical_pages, {1, 1, 1, 8}),
          pages(input.pages.size()), queries(input.queries.size()) {
    }

    void check_missing_tail_page(int position) const {
        const int floor_pages = (position + rows) / mxfp8_page_size;
        for (bool short_table : {false, true}) {
            auto cache = raw.view();
            cache.page_count = floor_pages + static_cast<int>(short_table);
            const Mxfp8PageTable table{pages.get(), floor_pages + static_cast<int>(!short_table)};
            Graph graph(stream, "Begin missing tail page capture");
            const auto status = decoder::tensor_core_multirow_prefill_gqa(
                cache, table, position, rows, queries.get(), output.get() + guard, stream);
            check_cuda(graph.end_capture(stream), "End missing tail page capture");
            const auto count = graph.node_count("Count missing page nodes");
            if (status != cudaErrorInvalidValue || (count != 0U)) {
                throw std::runtime_error("Short page count admitted an unaligned paired tile");
            }
        }
        std::puts("MXFP8 paired tail rejects short physical cache and logical page table");
    }

    std::vector<BFloat> run(const char* label, int position, Dispatch expected,
                            const std::vector<Sample>& samples,
                            RunOptions options = RunOptions{}) const {
        raw.keys.upload(input.keys, stream, options.offset.key);
        raw.values.upload(input.values, stream, options.offset.value);
        raw.key_scales.upload(input.key_scales, stream, options.offset.key_scale);
        raw.value_scales.upload(input.value_scales, stream, options.offset.value_scale);
        pages.upload(input.pages, stream);
        queries.upload(input.queries, stream);
        output.fill(attention_sentinel, stream);
        const auto cache = raw.view(options.offset);
        const Mxfp8PageTable page_table{pages.get(), static_cast<int>(input.pages.size())};
        Graph graph(stream, "Begin Flash check capture");
        const auto dispatch =
            options.use_exact
                ? mxfp8_gqa_attention(cache, page_table, position + options.count, position,
                                      options.count, queries.get(), output.get() + guard, stream)
                : decoder::tensor_core_multirow_prefill_gqa(cache, page_table, position,
                                                            options.count, queries.get(),
                                                            output.get() + guard, stream);
        const auto capture = graph.end_capture(stream);
        check_cuda(dispatch, "Dispatch captured prefill");
        check_cuda(capture, "End Flash check capture");
        check_dispatch(label, graph, expected);
        graph.instantiate();
        graph.replay(stream);
        auto result = output.download(stream);
        if (options.repeat_graph) {
            output.fill(attention_sentinel, stream);
            graph.replay(stream);
            require_same(output.download(stream), result, "TMEM graph reuse changed its output");
            std::cout << "MXFP8 prefill " << label << " repeated graph matched "
                      << (result.size() * sizeof(BFloat)) << " output bytes\n";
        }
        if (samples.empty()) {
            check_guards(label, result, options.count);
        } else {
            check_output(label, result, samples, options.count);
        }
        return result;
    }

    std::vector<BFloat> run(const char* label, int position, Dispatch expected,
                            RunOptions options = RunOptions{}) const {
        return run(label, position, expected, attention_samples(input, {position, options.count}),
                   options);
    }

    void run_cases(std::initializer_list<DispatchCase> cases) const {
        for (const auto& [label, first, dispatch, options] : cases) {
            run(label, first, dispatch, options);
        }
    }

    void check_unaligned_payloads(const std::string& prefix, int first, Dispatch expected,
                                  const std::vector<Sample>& samples, int count = rows) const {
        run((prefix + "unaligned key").c_str(), first, expected, samples,
            {.count = count, .offset = {.key = 1}});
        run((prefix + "unaligned value").c_str(), first, expected, samples,
            {.count = count, .offset = {.value = 1}});
    }

    void check_staged_scratch(int position, const std::vector<BFloat>& raw_output,
                              Dispatch raw_capture) const {
        constexpr std::size_t scratch_guard = 128;
        constexpr Byte poison = 0xa5;
        const auto page_heads =
            static_cast<std::size_t>((position + rows) / mxfp8_page_size) * mxfp8_kv_heads;
        const auto key_bytes = page_heads * mxfp8_page_size * channels * sizeof(BFloat);
        const auto value_bytes = key_bytes + (page_heads * sizeof(int));
        DeviceBuffer<Byte> key_scratch(key_bytes + (2 * scratch_guard));
        DeviceBuffer<Byte> value_scratch(value_bytes + (2 * scratch_guard));
        const auto cache = raw.view();
        const Mxfp8PageTable table{pages.get(), static_cast<int>(input.pages.size())};
        const auto check_scratch = [&](const DeviceBuffer<Byte>& buffer, std::size_t bytes,
                                       bool written) {
            const auto contents = buffer.download(stream);
            if (!poisoned(contents, 0, scratch_guard, poison) ||
                !poisoned(contents, scratch_guard + bytes, contents.size(), poison) ||
                poisoned(contents, scratch_guard, scratch_guard + bytes, poison) == written) {
                throw std::runtime_error("Paired prefill wrote the wrong scratch span");
            }
        };
        for (const auto mode :
             {std::string_view("fit"), std::string_view("short"), std::string_view("capture")}) {
            key_scratch.fill(poison, stream);
            value_scratch.fill(poison, stream);
            output.fill(attention_sentinel, stream);
            const decoder::PairedPrefillScratch scratch{
                reinterpret_cast<std::byte*>(key_scratch.get() + scratch_guard),
                key_bytes,
                reinterpret_cast<std::byte*>(value_scratch.get() + scratch_guard),
                value_bytes - static_cast<unsigned long>(mode == "short"),
            };
            Graph graph;
            if (mode == "capture") {
                check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                           "Begin paired capture with scratch");
            }
            check_cuda(decoder::tensor_core_multirow_prefill_gqa(
                           cache, table, position, rows, queries.get(), output.get() + guard,
                           stream, scratch),
                       "Dispatch paired attention with scratch");
            if (mode == "capture") {
                check_cuda(graph.end_capture(stream), "End paired capture with scratch");
                check_dispatch(position % mxfp8_page_size == 0 ? "early tile capture with scratch"
                                                               : "staged tile capture with scratch",
                               graph, raw_capture);
                graph.instantiate();
                graph.replay(stream);
            }
            require_same(output.download(stream), raw_output,
                         "Paired workspace changed the raw attention output");
            check_scratch(key_scratch, key_bytes, mode == "fit");
            check_scratch(value_scratch, value_bytes, mode == "fit");
        }
        std::puts("MXFP8 paired scratch exact-fit, one-byte-short and capture matched raw");
    }
};

void check_future_values(const char* label, Input& input, const DeviceInput& device, int position,
                         const std::vector<BFloat>& baseline, int first_changed_row,
                         Dispatch dispatch) {
    for (int row = first_changed_row; row < std::min(rows, first_changed_row + 64); ++row) {
        const auto payload = input.payload_offset(position + row, 0);
        const auto scale = input.scale_offset(position + row, 0);
        std::fill_n(input.values.data() + payload, channels, 0x48);
        std::fill_n(input.value_scales.data() + scale, mxfp8_groups, 127);
    }
    const auto changed = device.run(label, position, dispatch);
    const auto prefix = static_cast<std::size_t>(first_changed_row) * row_width;
    std::size_t suffix_differences = 0;
    for (std::size_t index = 0; index < output_elements; ++index) {
        if (__bfloat16_as_ushort(baseline[guard + index]) ==
            __bfloat16_as_ushort(changed[guard + index])) {
            continue;
        }
        if (index < prefix) {
            throw std::runtime_error(std::string(label) + ": changed a causally masked row");
        }
        ++suffix_differences;
    }
    if (suffix_differences == 0) {
        throw std::runtime_error(std::string(label) + ": visible rows ignored the changed values");
    }
    std::cout << "MXFP8 prefill " << label << " unchanged_prefix=" << prefix
              << " changed_suffix=" << suffix_differences << '\n';
}

Dispatch long_1023_dispatch(Dispatch fallback = ordered_dispatch(1023)) {
    int device = 0;
    int multiprocessors = 0;
    int shared_limit = 0;
    check_cuda(cudaGetDevice(&device), "Get Flash check device");
    check_cuda(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device),
               "Read Flash check multiprocessor count");
    check_cuda(
        cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
        "Read Flash check shared memory limit");
    if (multiprocessors >= 384 && shared_limit >= 137776) {
        return {"flash_prefill_attentionILi32ELb1ELb1EE", 32, head_blocks, 1, 256};
    }
    if (multiprocessors >= 264 && shared_limit >= 154800) {
        return {"flash_prefill_attentionILi48ELb1ELb1EE", 22, head_blocks, 1, 256};
    }
    if (multiprocessors >= 144 && multiprocessors < 192 && shared_limit >= 197360) {
        return {"flash_prefill_attentionILi88ELb1ELb1EE", 12, head_blocks, 1, 352};
    }
    if (shared_limit >= 171824) {
        return {"flash_prefill_attentionILi64ELb1ELb1EE", 16, head_blocks, 1, 256};
    }
    if (shared_limit >= 138032) {
        return {"flash_prefill_attentionILi64ELb1ELb0EE", 16, head_blocks, 1, 256};
    }
    return fallback;
}

void check_paired_prefill(cudaStream_t stream) {
    constexpr int position = 8192;
    constexpr int partial = rows - 1;
    constexpr Dispatch synchronous{"flash_prefill_attentionILi64ELb0ELb0EE", rows / 64};
    Input input({position + rows + mxfp8_page_size});
    input.add_causal_marker(position, 64);
    input.add_causal_marker(position, rows - 1);
    const DeviceInput device(input, stream);
    const auto samples = attention_samples(input, {position, rows});
    const auto baseline =
        device.run("default paired start", position, tmem_paired, samples, {.repeat_graph = true});
    device.run("paired value scales aligned to eight bytes", position, flash, samples,
               {.offset = {.value_scale = 8}});
    device.run("paired unaligned value scales", position, synchronous, samples,
               {.offset = {.value_scale = 1}});
    device.run_cases({
        {"paired page-aligned before staging bound", position - mxfp8_page_size, tmem_paired},
        {"paired page-aligned nonchunk start", position + mxfp8_page_size, tmem_paired},
    });
    const auto partial_samples = attention_samples(input, {position, partial});
    const auto aligned_partial = device.run("paired partial tile", position, long_1023_dispatch(),
                                            partial_samples, {.count = partial});
    constexpr Dispatch synchronous_partial{
        "flash_prefill_attentionILi64ELb1ELb0EE", 16, head_blocks, 1, 256,
    };
    const auto unaligned_partial =
        device.run("paired partial tile with unaligned value scales", position, synchronous_partial,
                   partial_samples, {.count = partial, .offset = {.value_scale = 1}});
    require_same(aligned_partial, unaligned_partial,
                 "Unaligned scales changed the partial Flash output");
    check_future_values("paired final page causality", input, device, position, baseline,
                        rows - (mxfp8_page_size / 2), tmem_paired);
}

std::vector<BFloat> check_paired_tail_matches_wide(const char* label, const DeviceInput& device,
                                                   int position,
                                                   const std::vector<Sample>& samples) {
    const auto paired =
        device.run(label, position, tmem_paired_tail, samples, {.repeat_graph = true});
    const auto control = std::string(label) + " scale-alignment fallback";
    const auto wide =
        device.run(control.c_str(), position, flash, {}, {.offset = {.value_scale = 8}});
    const auto mismatch = std::string(label) + ": unaligned paired output differs from wide";
    require_same(paired, wide, mismatch.c_str());
    return paired;
}

void check_paired_tail_repair(Input& input, const DeviceInput& device, int position,
                              const std::vector<BFloat>& clean) {
    constexpr int rows_per_cta = 64;
    constexpr int keys_per_rank = 32;
    const int partial_start = position + 1;
    for (int rank : {0, 1}) {
        const int token = partial_start + (rank * keys_per_rank);
        const auto offset = input.payload_offset(token, 0);
        const auto saved = input.keys[offset];
        input.keys[offset] = 0x7f;
        const auto repaired = check_paired_tail_matches_wide(rank == 0 ? "rank zero dirty tail key"
                                                                       : "rank one dirty tail key",
                                                             device, position, {});
        input.keys[offset] = saved;
        const auto prefix = static_cast<std::size_t>(token - position) * row_width;
        if (std::memcmp(clean.data() + guard, repaired.data() + guard, prefix * sizeof(BFloat)) !=
            0) {
            throw std::runtime_error("Dirty tail key changed a causally masked row");
        }
        for (int row : {token - position, rows_per_cta}) {
            for (int head : {0, queries_per_kv - 1, queries_per_kv}) {
                const auto index = guard + (row_index(row, head, mxfp8_query_heads) * channels);
                if (std::isfinite(__bfloat162float(repaired[index])) == (head < queries_per_kv)) {
                    throw std::runtime_error("Dirty tail key repaired the wrong CTA row or head");
                }
            }
        }
    }
}

void check_unaligned_paired_prefill(cudaStream_t stream) {
    constexpr int aligned = 8192;
    for (int offset : {1, 63, 64, 127}) {
        const int position = aligned + offset;
        Input input({position + rows});
        input.add_causal_marker(position, 64);
        input.add_causal_marker(position, rows - 1);
        const DeviceInput device(input, stream);
        const auto label = "paired page offset " + std::to_string(offset);
        const auto clean = check_paired_tail_matches_wide(
            label.c_str(), device, position, attention_samples(input, {position, rows}));
        if (offset == 1) {
            device.check_missing_tail_page(position);
        }
        if (offset == 127) {
            check_paired_tail_repair(input, device, position, clean);
        }
    }
}

void check_paired_lower_edge(cudaStream_t stream) {
    constexpr int first = 4096;
    constexpr int key_tile = 64;
    Input input({first + rows + 1});
    const DeviceInput device(input, stream);
    device.run_cases({
        {"TMEM unaligned start before 4096", first - key_tile, tmem_paired_tail},
        {"TMEM lower edge predecessor", first - 1, tmem_paired_tail},
    });
    const auto samples = attention_samples(input, {first, rows});
    const auto raw =
        device.run("TMEM first aligned start", first, tmem_paired, samples, {.repeat_graph = true});
    device.check_staged_scratch(first, raw, tmem_paired);
    device.run("TMEM nonaligned start", first + 1, tmem_paired_tail);
    device.check_unaligned_payloads("TMEM ", first, multirow, samples);
}

void check_long_flash(cudaStream_t stream) {
    constexpr int ordered_visible = 32768;
    constexpr int flash_visible = 131072;
    constexpr int page_aligned_above = flash_visible + mxfp8_page_size;
    constexpr int partial = rows - 1;
    constexpr Dispatch long_ragged{"tmem_flash_attentionILb1ELb1EE", 16, head_blocks};
    Input input({page_aligned_above});
    const DeviceInput device(input, stream);
    for (int visible : {ordered_visible, ordered_visible + 1}) {
        const int position = visible - rows;
        const auto label = std::to_string(visible) + " visible";
        const auto samples = attention_samples(input, {position, rows});
        const auto expected = visible == ordered_visible ? tmem_paired : tmem_paired_tail;
        device.run(label.c_str(), position, expected, samples);
        if (visible == ordered_visible + 1) {
            constexpr Dispatch sync{"flash_prefill_attentionILi64ELb0ELb0EE", rows / 64};
            const auto baseline = device.run("32769 with eight-byte-aligned value scales", position,
                                             flash, samples, {.offset = {.value_scale = 8}});
            const auto scale_label = label + " with unaligned key scales";
            const auto unaligned = device.run(scale_label.c_str(), position, sync, samples,
                                              {.offset = {.key_scale = 1}});
            require_same(unaligned, baseline,
                         "Unaligned Flash scales changed the wide tile output");
            device.check_unaligned_payloads("32769 ", position, protected_rows, samples);
        }
    }
    device.run_cases({
        {"32768 partial tile", ordered_visible - partial, long_1023_dispatch(), {.count = partial}},
        {"32769 partial tile", ordered_visible + 1 - partial, long_ragged, {.count = partial}},
        {"TMEM first long aligned start", ordered_visible, tmem_paired, {.repeat_graph = true}},
    });
    for (int visible : {65536, 98304}) {
        const int position = visible - rows;
        const auto label = std::to_string(visible) + " visible";
        device.run(label.c_str(), position, tmem_paired);
    }
    const int position = flash_visible - rows;
    const auto samples = attention_samples(input, {position, rows});
    const auto baseline = device.run("131072 visible", position, tmem_paired, samples);
    device.run("131072 exact", position, exact, samples, {.use_exact = true});
    device.run_cases({
        {"131073 visible", position + 1, tmem_paired_tail},
        {"TMEM page-aligned nonchunk long start", page_aligned_above - rows, tmem_paired},
    });
    check_future_values("131072 future value perturbation", input, device, position, baseline, 65,
                        tmem_paired);
    input.add_score_overflow(position);
    device.run("131072 score overflow recovery", position, tmem_paired);
}

void check_partial_boundaries(cudaStream_t stream) {
    constexpr int position = 61;
    for (int count : {143, 144, 191, 192, 193, 1023, rows}) {
        Input input({position + count, count});
        input.add_causal_marker(position, count - 1);
        const DeviceInput device(input, stream);
        const auto samples = attention_samples(input, {position, count});
        const auto label = std::to_string(count) + " query rows";
        auto expected = flash_dispatch(count);
        if (count == 143) {
            expected = ordered_dispatch(count);
        } else if (count == rows) {
            expected = tmem_paired_tail;
        }
        const auto baseline =
            device.run(label.c_str(), position, expected, samples, {.count = count});
        if (count == 144) {
            device.check_unaligned_payloads("144 rows ", position, ordered_dispatch(count), samples,
                                            count);
        }
        if (count == 193) {
            constexpr Dispatch sync{"flash_prefill_attentionILi64ELb1ELb0EE", 4};
            for (const auto& test : {
                     DispatchCase{
                         "193 rows unaligned key scales",
                         position,
                         sync,
                         {.count = count, .offset = {.key_scale = 1}},
                     },
                     DispatchCase{
                         "193 rows unaligned value scales",
                         position,
                         sync,
                         {.count = count, .offset = {.value_scale = 1}},
                     },
                 }) {
                const auto control =
                    device.run(test.label, test.first, test.dispatch, samples, test.options);
                require_same(control, baseline, "Unaligned Flash scales changed the output");
            }
        }
    }
}

void check_tail_recovery(cudaStream_t stream, int position, int count, Dispatch expected) {
    const int last = count - 1;
    Input input({position + count, count});
    const DeviceInput device(input, stream);
    const RunOptions options{.count = count};
    input.add_score_overflow(position, last);
    const auto baseline = device.run("final row score overflow", position, expected, options);
    const auto changed_value = input.payload_offset(position + last, 0);
    input.values[changed_value] = 0x7f;
    input.queries[(last * row_width) + (2 * queries_per_kv * channels)] =
        __ushort_as_bfloat16(0x7f80);
    const auto changed = device.run("final row nonfinite inputs", position, expected, {}, options);
    const auto last_offset = static_cast<std::size_t>(last) * row_width;
    for (std::size_t index = 0; index < last_offset; ++index) {
        if (__bfloat16_as_ushort(baseline[guard + index]) !=
            __bfloat16_as_ushort(changed[guard + index])) {
            throw std::runtime_error("Nonfinite future input changed a causal prefix output");
        }
    }
    std::size_t nonfinite = 0;
    for (int head = 0; head < mxfp8_query_heads; ++head) {
        for (int channel = 0; channel < channels; ++channel) {
            const bool poisoned =
                head == 2 * queries_per_kv || (head < queries_per_kv && channel == 0);
            const auto value =
                changed[guard + last_offset + (std::size_t{channels} * head) + channel];
            if (std::isfinite(__bfloat162float(value)) == poisoned) {
                throw std::runtime_error("Nonfinite recovery affected the wrong output channel");
            }
            nonfinite += static_cast<std::size_t>(poisoned);
        }
    }
    std::cout << "MXFP8 prefill tail nonfinite causal_prefix=" << last_offset
              << " nonfinite_outputs=" << nonfinite << '\n';
}

void check_exceptional_repair(const char* label, int position, Dispatch dispatch,
                              cudaStream_t stream, RunOptions options = RunOptions()) {
    const int count = options.count;
    Input input({position + count, count});
    std::fill(input.keys.begin(), input.keys.end(), 0);
    std::fill(input.values.begin(), input.values.end(), 0x38);
    std::fill(input.value_scales.begin(), input.value_scales.end(), 127);
    std::fill(input.queries.begin(), input.queries.end(), __float2bfloat16_rn(0.0F));
    const int key_row = count - 2;
    input.keys[input.payload_offset(position + key_row, 0)] = 0x7f;
    const int query = ((count - 1) * row_width) + (queries_per_kv * channels);
    input.queries[query] = __ushort_as_bfloat16(0x7fc0);
    const DeviceInput device(input, stream);
    const auto repaired = device.run(label, position, dispatch, {}, options);
    for (int row = 0; row < count; ++row) {
        for (int head = 0; head < mxfp8_query_heads; ++head) {
            const bool bad_key = row >= key_row && head < queries_per_kv;
            const bool bad_query = row == count - 1 && head == queries_per_kv;
            const auto offset = (row * row_width) + (head * channels);
            const auto first = repaired.begin() + guard + offset;
            const auto correct = [bad = bad_query || bad_key](BFloat value) {
                return bad ? std::isnan(__bfloat162float(value)) &&
                                 __bfloat16_as_ushort(value) != 0xffff
                           : __bfloat162float(value) == 1.0F;
            };
            if (!std::all_of(first, first + channels, correct)) {
                throw std::runtime_error(std::string(label) + ": exceptional repair mismatch at " +
                                         std::to_string(row) + "/" + std::to_string(head));
            }
        }
    }
    std::cout << "MXFP8 prefill " << label << " repaired exceptional query and key\n";
}

void check_tmem_repair(cudaStream_t stream) {
    constexpr int pipeline_rows = 144;
    constexpr Dispatch pipeline{"tmem_pipeline_attention", 5, head_blocks, 1, 416};
    check_mixed_grouped_prefill(stream);
    for (const auto& [label, first, dispatch, options] : {
             DispatchCase{"paired exceptional repair", 4096, tmem_paired},
             DispatchCase{"pipeline exceptional repair", 8192, pipeline, {.count = pipeline_rows}},
             DispatchCase{
                 "wide Flash exceptional repair",
                 1025,
                 flash,
                 {.offset = {.value_scale = 8}},
             },
         }) {
        check_exceptional_repair(label, first, dispatch, stream, options);
    }
}
}

template <class Kv>
std::vector<double> reference_attention(const std::vector<BFloat>& queries, ReferenceKv<Kv> cache,
                                        int first, int count, Normalize normalize) {
    std::vector<double> result(queries.size());
    std::vector<double> scores(first + count);
    for (int row = 0; row < count; ++row) {
        const int visible = first + row + 1;
        for (int head = 0; head < mxfp8_query_heads; ++head) {
            const int kv_head = head / queries_per_kv;
            const auto offset = row_index(row, head, mxfp8_query_heads) * channels;
            const auto key = [=](std::size_t token) {
                return cache.keys + ((token * mxfp8_kv_heads) + kv_head) * channels;
            };
            const auto value = [=](std::size_t token) {
                return cache.values + ((token * mxfp8_kv_heads) + kv_head) * channels;
            };
            reference_head(queries.data() + offset, key, value, std::span(scores).first(visible),
                           normalize, result.data() + offset);
        }
    }
    return result;
}

template std::vector<double> reference_attention(const std::vector<BFloat>&, ReferenceKv<float>,
                                                 int, int, Normalize);

void check_flash_prefill(cudaStream_t stream, bool repair_only) {
    check_tmem_repair(stream);
    if (repair_only)
        return;
    check_dispatch_errors(stream);
    check_paired_lower_edge(stream);
    check_unaligned_paired_prefill(stream);
    check_paired_prefill(stream);
    check_tail_recovery(stream, 8192, rows, tmem_paired);
    {
        constexpr int position = 8193;
        Input input({position + rows});
        const DeviceInput device(input, stream);
        const auto raw = device.run("paired scratch raw reference", position, tmem_paired_tail);
        device.check_staged_scratch(position, raw, tmem_paired_tail);
    }
    check_partial_boundaries(stream);
    check_tail_recovery(stream, 61, 193, flash_dispatch(193));
    constexpr int position = 61;
    {
        Input input({position + rows});
        input.add_causal_marker(position, 1);
        input.add_causal_marker(position, 63);
        input.add_causal_marker(position, 64);
        input.add_causal_marker(position, 67);
        input.add_causal_marker(position, rows - 1);
        const auto samples = attention_samples(input, {position, rows});
        const DeviceInput device(input, stream);
        device.run("aligned causal tail", position, tmem_paired_tail, samples);
        device.run("aligned exact", position, exact, samples, {.use_exact = true});
        device.check_unaligned_payloads("", position, multirow, samples);
        input.add_score_overflow(position);
        device.run("Early paired score overflow recovery", position, tmem_paired_tail);
    }
    check_long_flash(stream);
}

template std::vector<double> reference_attention(const std::vector<BFloat>&, ReferenceKv<double>,
                                                 int, int, Normalize);
}
