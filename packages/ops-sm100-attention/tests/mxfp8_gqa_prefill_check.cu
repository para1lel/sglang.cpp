#include "sglang/ops_sm100_attention/testing/mxfp8_gqa_checks.h"
#include "sglang/decoder_cuda.cuh"
#include "sglang/mxfp8_gqa.h"
#include "sglang/text/gdn/replay_ssm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace gqa_test;

using BFloat = __nv_bfloat16;
using Byte = std::uint8_t;

constexpr int head_width = 256;
constexpr int kv_heads = 4;
constexpr int query_heads = 24;
constexpr int page_tokens = 128;
constexpr int physical_pages = 18;
constexpr int query_elements = query_heads * head_width;
constexpr std::size_t kv_elements_per_token = std::size_t{kv_heads} * head_width;

unsigned check_grid(const Graph& graph, int visible, unsigned width) {
    if (graph.node_count("Count attention graph nodes") != 1) {
        throw std::runtime_error("Expected one attention graph kernel");
    }
    auto* const node = graph.first_node("Get attention graph node");
    cudaKernelNodeParams kernel{};
    check_cuda(cudaGraphKernelNodeGetParams(node, &kernel), "Get attention graph grid");
    if (kernel.gridDim.x != width || kernel.gridDim.y != query_heads / 2) {
        throw std::runtime_error("Unexpected prefill dispatch grid at " + std::to_string(visible) +
                                 " visible tokens: " + std::to_string(kernel.gridDim.x) + "x" +
                                 std::to_string(kernel.gridDim.y) + ", expected " +
                                 std::to_string(width) + "x" + std::to_string(query_heads / 2));
    }
    return kernel.gridDim.x;
}

using sglang::decoder::BoundPagedDecodeLane;
using sglang::decoder::ExactGqaWorkspace;
using sglang::decoder::paged_decode_gqa;
using sglang::decoder::PagedDecodeLane;

constexpr int paged_lanes = 4;
constexpr int paged_layers = 2;
constexpr int paged_pages = 131;
constexpr int group_width = sglang::mxfp8_group_size;
constexpr int score_stride = paged_pages * page_tokens;
constexpr int split_guard = 16;
constexpr auto split_bytes = sglang::decoder::paged_decode_scratch_bytes;

bool paged_position(int position) {
    return position >= 8191 && position < 16384;
}

bool aliased_scores(int position) {
    return position == 127 || position == 128;
}

struct PagedBinding {
    sglang::Mxfp8KvCache cache;
    sglang::Mxfp8PageTable pages{};
    int position{};
    ExactGqaWorkspace scores{};
};

struct PackedRows {
    DeviceBuffer<Byte> payload{paged_pages * sglang::mxfp8_payload_bytes_per_page};
    DeviceBuffer<Byte> scales{paged_pages * sglang::mxfp8_scale_bytes_per_page};
    std::vector<Byte> expected_payload =
        std::vector<Byte>(paged_pages * sglang::mxfp8_payload_bytes_per_page, attention_sentinel);
    std::vector<Byte> expected_scales =
        std::vector<Byte>(paged_pages * sglang::mxfp8_scale_bytes_per_page, attention_sentinel);
    std::vector<float> logical;

    struct Pattern {
        int position;
        int seed;
        Byte appended_exponent;
    };

    void encode_token(const std::vector<std::int32_t>& pages, int token, int seed,
                      Byte appended_exponent) {
        const int page = pages[token / page_tokens];
        const bool appended = appended_exponent != 0;
        const int slot = token % page_tokens;
        for (int head = 0; head < kv_heads; ++head) {
            const auto logical_row = row_index(token, head, kv_heads) * head_width;
            const auto payload_row =
                row_index((page * page_tokens) + slot, head, kv_heads) * head_width;
            for (int group = 0; group < sglang::mxfp8_groups; ++group) {
                const auto exponent =
                    appended
                        ? appended_exponent
                        : static_cast<Byte>(124 + (((token * 7) + (head * 3) + group + seed) % 4));
                expected_scales[scale_index(row_index(page, head, kv_heads), {slot, group})] =
                    exponent;
                for (int index = 0; index < group_width; ++index) {
                    const int channel = (group * group_width) + index;
                    const int sample =
                        ((token * 13) + (head * 31) + (channel * 5) + (seed * (index + 1))) % 23;
                    const int sign = (sample % 2) == 0 ? 0 : 0x80;
                    const auto code =
                        static_cast<Byte>(appended ? 0x78 : 0x30 + (sample % 8) + sign);
                    expected_payload[payload_row + channel] = code;
                    logical[logical_row + channel] =
                        static_cast<float>(decode_value({code, exponent}));
                }
            }
        }
    }

    void load(const std::vector<std::int32_t>& pages, Pattern pattern, cudaStream_t stream) {
        std::fill(expected_payload.begin(), expected_payload.end(), attention_sentinel);
        std::fill(expected_scales.begin(), expected_scales.end(), attention_sentinel);
        logical.resize((pattern.position + 1) * kv_elements_per_token);
        for (int token = 0; token < pattern.position; ++token) {
            encode_token(pages, token, pattern.seed, 0);
        }
        payload.upload(expected_payload, stream);
        scales.upload(expected_scales, stream);
        check_cuda(cudaStreamSynchronize(stream), "Complete paged prefix upload");
        encode_token(pages, pattern.position, pattern.seed, pattern.appended_exponent);
    }
};

struct PagedBank {
    PackedRows keys, values;
    DeviceBuffer<std::int32_t> page_table{paged_pages};
    DeviceBuffer<float> scores{(query_heads * score_stride) + 2};
    std::vector<std::int32_t> mapping = std::vector<std::int32_t>(paged_pages);
    std::vector<BFloat> queries;

    PagedBinding binding(int position) const {
        const int padding = aliased_scores(position) ? 0 : paged_pages % (1 + (position % 29));
        return {
            {
                keys.payload.get(),
                values.payload.get(),
                keys.scales.get(),
                values.scales.get(),
                paged_pages,
            },
            {page_table.get(), paged_pages},
            position,
            {scores.get() + 1, position + 1 + padding},
        };
    }

    void prepare(int position, int seed, cudaStream_t stream) {
        std::fill(mapping.begin(), mapping.end(), std::numeric_limits<int>::max());
        for (int page = 0; page <= position / page_tokens; ++page) {
            mapping[page] = ((page * (3 + (2 * (seed % 9)))) + seed) % paged_pages;
        }
        page_table.upload(mapping.data(), stream);
        keys.load(mapping, {position, seed, 121}, stream);
        values.load(mapping, {position, seed + 17, 123}, stream);
        queries = make_queries({position + (seed * 5), 1});
        scores.fill(attention_sentinel, stream);
    }
};

struct PagedSlot {
    DeviceBuffer<PagedBinding> device_binding{1};
    DeviceBuffer<BFloat> keys{kv_elements_per_token}, values{kv_elements_per_token};
    DeviceBuffer<BFloat> queries{query_elements}, output{query_elements + 2};
    DeviceBuffer<Byte> split{split_bytes + (std::size_t{2} * split_guard)};

    BoundPagedDecodeLane lane() const {
        const auto* binding = device_binding.get();
        return {
            &binding->cache,
            &binding->pages,
            &binding->position,
            &binding->scores,
            {queries.get(), output.get() + 1, split.get() + split_guard},
        };
    }

    cudaError_t append(cudaStream_t stream) const {
        const auto binding = lane();
        return sglang::decoder::decode_kv_append(binding.cache, binding.pages, binding.position,
                                                 keys.get(), values.get(), stream);
    }

    void prepare(const PagedBank& bank, int position, cudaStream_t stream) const {
        auto binding = bank.binding(position);
        if (paged_position(binding.position)) {
            binding.scores = {};
        } else if (aliased_scores(binding.position)) {
            binding.scores.scores = reinterpret_cast<float*>(split.get() + split_guard);
        }
        const std::vector<BFloat> append_keys(kv_elements_per_token, __float2bfloat16_rn(4.0F));
        const std::vector<BFloat> append_values(kv_elements_per_token, __float2bfloat16_rn(16.0F));
        keys.upload(append_keys.data(), stream);
        values.upload(append_values.data(), stream);
        queries.upload(bank.queries.data(), stream);
        device_binding.upload(&binding, stream);
        output.fill(attention_sentinel, stream);
        split.fill(attention_sentinel, stream);
        check_cuda(cudaStreamSynchronize(stream), "Complete paged lane binding");
    }
};

namespace replay = sglang::gdn_replay_ssm;
struct GdnBuffers {
    static constexpr auto history_size =
        std::size_t{sglang::text_gdn_qkv_width} * sglang::text_gdn_history_taps;
    static constexpr auto state_size =
        std::size_t{sglang::text_gdn_value_width} * sglang::text_gdn_head_dim;
    static constexpr std::size_t capacity = replay::capacity;
    DeviceBuffer<BFloat> history{history_size}, materialized_history{history_size};
    DeviceBuffer<float> recurrent{state_size}, materialized_recurrent{state_size};
    DeviceBuffer<float> keys{capacity * sglang::text_gdn_qk_width};
    DeviceBuffer<float> updates{capacity * sglang::text_gdn_value_width};
    DeviceBuffer<float> decay{capacity * sglang::text_gdn_value_heads};
    DeviceBuffer<BFloat> raw{capacity * sglang::text_gdn_qkv_width};
    DeviceBuffer<replay::Cursor> cursor{1};

    replay::State state() const {
        return {
            {history.get(), recurrent.get()},
            keys.get(),
            updates.get(),
            decay.get(),
            raw.get(),
            cursor.get(),
        };
    }

    void initialize(cudaStream_t stream) const {
        history.fill(0, stream);
        recurrent.fill(0, stream);
        cursor.fill(0, stream);
    }
    void materialize(cudaStream_t stream) const {
        const sglang::TextGdnState target{materialized_history.get(), materialized_recurrent.get()};
        check_cuda(replay::materialize(false, state(), target, stream),
                   "Materialize rebound GDN state");
    }
};

void verify_paged_fp64(const PagedBank& bank, int position, const std::vector<BFloat>& actual) {
    const ReferenceKv<float> cache{bank.keys.logical.data(), bank.values.logical.data()};
    const auto expected = reference_attention(bank.queries, cache, position, 1, Normalize::output);
    for (int index = 0; index < query_elements; ++index) {
        const double tolerance = output_tolerance(expected[index]);
        const double output = __bfloat162float(actual[index]);
        if (!std::isfinite(output) || std::abs(output - expected[index]) > tolerance) {
            std::cerr << "Paged FP64 position=" << position << " head=" << index / head_width
                      << " channel=" << index % head_width << std::setprecision(9) << " got "
                      << output << " expected " << expected[index] << " tolerance " << tolerance
                      << '\n';
            throw std::runtime_error("Paged decode differs from independent causal reference");
        }
    }
}

std::vector<BFloat> paged_output(const PagedSlot& slot, cudaStream_t stream) {
    return download_prefill(slot.output, stream, 1, "Paged decode overwrote an output guard");
}

template <class Element>
void check_ordered_score_tail(const std::vector<Element>& storage, std::size_t first, int position,
                              int stride) {
    constexpr auto factor = std::is_same_v<Element, float> ? 1U : sizeof(float);
    for (int head = 0; head < query_heads; ++head) {
        const auto row = first + (static_cast<std::size_t>(head) * stride * factor);
        if (!poisoned(storage, row + ((position + 1) * factor), row + (stride * factor))) {
            throw std::runtime_error("Ordered decode overwrote an inactive score tail");
        }
    }
    if (!poisoned(storage, first + (std::size_t{query_heads} * stride * factor), storage.size())) {
        throw std::runtime_error("Ordered decode overwrote inactive scratch");
    }
}

void check_paged_scratch(const PagedSlot& slot, const PagedBank& bank, int position,
                         cudaStream_t stream) {
    const auto split = slot.split.download(stream);
    const auto scores = bank.scores.download(stream);
    const bool paged = paged_position(position);
    const bool alias = aliased_scores(position);
    const int stride = bank.binding(position).scores.capacity;
    if (!poisoned(split, 0, split_guard) ||
        !poisoned(split, split_guard + split_bytes, split.size()) ||
        (paged || alias) == poisoned(split, split_guard, split_guard + split_bytes)) {
        throw std::runtime_error("Paged split scratch writes disagree with position or guards");
    }
    if (paged || alias) {
        if (!poisoned(scores, 0, scores.size())) {
            throw std::runtime_error("Paged lane wrote inactive ordered scratch");
        }
    } else {
        if (!poisoned(scores, 0, 1) || poisoned(scores, 1, position + 2)) {
            throw std::runtime_error("Ordered lane failed to write only active scratch");
        }
        check_ordered_score_tail(scores, 1, position, stride);
    }
    if (alias) {
        check_ordered_score_tail(split, split_guard, position, stride);
    }
}

void check_paged_eager(const PagedSlot& slot, PagedBinding binding,
                       const std::vector<BFloat>& expected, cudaStream_t stream) {
    const DeviceBuffer<BFloat> output(query_elements);
    if (paged_position(binding.position)) {
        const DeviceBuffer<Byte> scratch(split_bytes + (std::size_t{2} * split_guard));
        scratch.fill(attention_sentinel, stream);
        const PagedDecodeLane lane{
            binding.cache,
            binding.pages,
            binding.position,
            {slot.queries.get(), output.get(), scratch.get() + split_guard},
        };
        auto invalid = lane;
        invalid.buffers.scratch = scratch.get() + split_guard + 1;
        if (paged_decode_gqa(&invalid, 1, stream) != cudaErrorInvalidValue) {
            throw std::runtime_error("Paged decode accepted misaligned scratch");
        }
        invalid.buffers.scratch = nullptr;
        if (paged_decode_gqa(&invalid, 1, stream) != cudaErrorInvalidValue) {
            throw std::runtime_error("Paged decode accepted missing scratch");
        }
        invalid = lane;
        invalid.pages.page_count = binding.position / page_tokens;
        if (paged_decode_gqa(&invalid, 1, stream) != cudaErrorInvalidValue) {
            throw std::runtime_error("Paged decode accepted insufficient page capacity");
        }
        check_cuda(paged_decode_gqa(&lane, 1, stream), "Launch paged eager");
        const auto bytes = scratch.download(stream);
        if (!poisoned(bytes, 0, split_guard) ||
            !poisoned(bytes, split_guard + split_bytes, bytes.size())) {
            throw std::runtime_error("Paged eager overwrote a scratch guard");
        }
    } else {
        check_cuda(sglang::decoder::exact_decode_gqa_attention(
                       binding.cache, binding.pages, binding.position, slot.queries.get(),
                       output.get(), binding.scores, stream),
                   "Launch ordered eager fallback");
    }
    require_same(output.download(stream), expected, "Bound and eager decode differ bitwise");
}

void check_paged_replay(cudaStream_t stream) {
    std::array<PagedSlot, static_cast<std::size_t>(paged_lanes * paged_layers)> slots;
    std::array<PagedBank, static_cast<std::size_t>(paged_lanes * paged_layers)> banks;
    const auto submit = [&] {
        for (int layer = 0; layer < paged_layers; ++layer) {
            std::array<BoundPagedDecodeLane, paged_lanes> lanes{};
            for (int lane = 0; lane < paged_lanes; ++lane) {
                const auto& slot = slots[(layer * paged_lanes) + lane];
                const auto status = slot.append(stream);
                if (status != cudaSuccess) {
                    return status;
                }
                lanes[lane] = slot.lane();
            }
            const auto status = paged_decode_gqa(lanes.data(), paged_lanes, stream);
            if (status != cudaSuccess) {
                return status;
            }
        }
        return cudaSuccess;
    };
    Graph graph(stream);
    graph.finish(stream, submit());
    constexpr int positions[][paged_lanes] = {
        {8190, 8191, 16383, 16384},
        {8192, 8190, 16384, 16383},
        {8319, 8320, 127, 128},
    };
    for (int trial = 0; trial < 3; ++trial) {
        const auto bank_index = [trial](int index) {
            return (index + (trial * 3)) % (paged_lanes * paged_layers);
        };
        for (int index = 0; index < paged_lanes * paged_layers; ++index) {
            const int position = positions[trial][index % paged_lanes];
            auto& bank = banks[bank_index(index)];
            bank.prepare(position, 9 + index + (trial * 19), stream);
            slots[index].prepare(bank, position, stream);
        }
        graph.replay(stream);
        for (int index = 0; index < paged_lanes * paged_layers; ++index) {
            const int position = positions[trial][index % paged_lanes];
            const auto& bank = banks[bank_index(index)];
            const auto& slot = slots[index];
            const auto result = paged_output(slot, stream);
            check_paged_scratch(slot, bank, position, stream);
            verify_paged_fp64(bank, position, result);
            check_paged_eager(slot, bank.binding(position), result, stream);
            for (const auto* plane : {&bank.keys, &bank.values}) {
                require_same(plane->payload.download(stream), plane->expected_payload,
                             "Bound decode changed a packed payload outside its append");
                require_same(plane->scales.download(stream), plane->expected_scales,
                             "Bound decode changed packed scales outside its append");
            }
            require_same(bank.page_table.download(stream), bank.mapping,
                         "Bound decode changed the page table");
            require_same(slot.queries.download(stream), bank.queries,
                         "Bound decode changed a query");
        }
    }
    std::puts("Paged decode matched FP64 and eager across 24 rebound layer-lanes");
}

void check_paged_escape_markers(const PagedSlot& slot, int first_head, int escaped_heads,
                                cudaStream_t stream) {
    const auto scratch = slot.split.download(stream);
    const auto head_bytes = split_bytes / sglang::mxfp8_query_heads;
    for (int head = 0; head < sglang::mxfp8_query_heads; ++head) {
        float maximum = NAN;
        const auto offset =
            split_guard + (head * head_bytes) + (sglang::mxfp8_head_dim * sizeof(float));
        std::memcpy(&maximum, scratch.data() + offset, sizeof(maximum));
        const bool escaped = head >= first_head && head < first_head + escaped_heads;
        if ((escaped && !std::isnan(maximum)) || (!escaped && !std::isfinite(maximum))) {
            throw std::runtime_error("Paged escape did not stay within the affected query heads");
        }
    }
}

constexpr int finite_position = 8191;
constexpr int finite_hostile_kv_head = 1;
constexpr auto finite_elements = (finite_position + 1) * kv_elements_per_token;

struct FiniteCase {
    const char* name;
    float query, key, value;
    bool cancellation;
};

struct FiniteInputs {
    std::vector<BFloat> keys;
    std::vector<BFloat> values;
};

FiniteInputs paged_finite_inputs(const FiniteCase& test) {
    const auto bf16 = [](float value) { return __float2bfloat16_rn(value); };
    FiniteInputs input{
        std::vector<BFloat>(finite_elements, bf16(0.0F)),
        std::vector<BFloat>(finite_elements, bf16(2.0F)),
    };
    const auto head_offset = [](int token) {
        return (token * kv_elements_per_token) +
               (std::size_t{finite_hostile_kv_head} * sglang::mxfp8_head_dim);
    };
    for (int token = 0; token <= finite_position; ++token) {
        std::fill_n(input.values.data() + head_offset(token), sglang::mxfp8_head_dim, bf16(1.0F));
    }
    if (test.cancellation) {
        std::fill_n(input.values.data() + head_offset(0), sglang::mxfp8_head_dim, bf16(test.value));
        std::fill_n(input.values.data() + head_offset(1), sglang::mxfp8_head_dim,
                    bf16(-test.value));
    } else {
        for (int token = 1024; token < 1536; ++token) {
            std::fill_n(input.keys.data() + head_offset(token), sglang::mxfp8_head_dim,
                        bf16(test.key));
            std::fill_n(input.values.data() + head_offset(token), sglang::mxfp8_head_dim,
                        bf16(test.value));
        }
    }
    return input;
}

void check_paged_finite_range(cudaStream_t stream) {
    constexpr int position = finite_position;
    constexpr int heads_per_kv = sglang::mxfp8_query_heads / sglang::mxfp8_kv_heads;
    constexpr int first_hostile = finite_hostile_kv_head * heads_per_kv;
    const PagedBank bank;
    const std::array<PagedSlot, paged_lanes> slots;
    const auto mapping = reverse_page_mapping({paged_pages, (position / page_tokens) + 1});
    bank.page_table.upload(mapping.data(), stream);
    const auto binding = bank.binding(position);
    auto active = binding;
    active.scores = {};
    std::array<BoundPagedDecodeLane, paged_lanes> lanes{};
    for (int index = 0; index < paged_lanes; ++index) {
        slots[index].device_binding.upload(&active, stream);
        lanes[index] = slots[index].lane();
    }
    Graph graph(stream);
    graph.finish(stream, paged_decode_gqa(lanes.data(), paged_lanes, stream));
    const DeviceBuffer<BFloat> input_keys(finite_elements);
    const DeviceBuffer<BFloat> input_values(finite_elements);
    const DeviceBuffer<BFloat> ordered(query_elements);
    const auto bf16 = [](float value) { return __float2bfloat16_rn(value); };
    constexpr auto rows_to_test = position + 1;
    for (const auto& test : {
             FiniteCase{"Paged score overflow recovery mismatch", -0x1p120F, 0x1p20F, 16.0F, false},
             FiniteCase{"Paged numerator overflow recovery mismatch", 1.0F, -8.0F, 0x1p125F, false},
             FiniteCase{"Paged value cancellation mismatch", 1.0F, 0.0F, 0x1p125F, true},
         }) {
        const auto input = paged_finite_inputs(test);
        input_keys.upload(input.keys.data(), stream);
        input_values.upload(input.values.data(), stream);
        check_cuda(sglang::mxfp8_kv_append(binding.cache, binding.pages, 0, rows_to_test,
                                           input_keys.get(), input_values.get(), stream),
                   "Append paged finite-range fixture");
        const bool score_overflow = test.query < 0.0F;
        std::array<std::vector<BFloat>, paged_lanes> queries;
        for (int index = 0; index < paged_lanes; ++index) {
            const auto& slot = slots[index];
            queries[index].assign(query_elements, bf16(1.0F));
            if (score_overflow) {
                std::fill_n(queries[index].data() +
                                (static_cast<std::size_t>(first_hostile + index) * head_width),
                            head_width, bf16(test.query));
            }
            slot.queries.upload(queries[index].data(), stream);
            slot.output.fill(attention_sentinel, stream);
            slot.split.fill(attention_sentinel, stream);
        }
        graph.replay(stream);
        for (int index = 0; index < paged_lanes; ++index) {
            const auto& slot = slots[index];
            const int first = first_hostile + (score_overflow ? index : 0);
            const int count = score_overflow ? 1 : heads_per_kv;
            std::vector<BFloat> expected(query_elements, bf16(2.0F));
            std::fill_n(expected.data() + (std::size_t{first_hostile} * head_width),
                        heads_per_kv * head_width, bf16(score_overflow ? test.value : 1.0F));
            std::fill_n(expected.data() + (static_cast<std::size_t>(first) * head_width),
                        count * head_width, bf16(1.0F));
            const auto actual = paged_output(slot, stream);
            require_same(actual, expected, test.name);
            check_paged_escape_markers(slot, first, count, stream);
            check_cuda(sglang::decoder::exact_decode_gqa_attention(
                           binding.cache, binding.pages, position, slot.queries.get(),
                           ordered.get(), binding.scores, stream),
                       "Launch ordered finite-range control");
            require_same(ordered.download(stream), expected,
                         "Ordered finite-range control mismatch");
            check_paged_eager(slot, binding, actual, stream);
        }
    }
    std::puts("Paged decode recovered from finite-input overflow and value cancellation");
}

void check_ordered_prefill_geometry(cudaStream_t stream) {
    using sglang::decoder::tensor_core_multirow_prefill_gqa;
    const sglang::Mxfp8KvCache cache{};
    const sglang::Mxfp8PageTable pages{};
    check_cuda(tensor_core_multirow_prefill_gqa(cache, pages, 0, 0, nullptr, nullptr, stream),
               "Launch empty multirow prefill");
    constexpr int last = std::numeric_limits<int>::max();
    for (const auto [first, rows] : {std::pair{-1, 1}, {0, -1}, {last, 1}}) {
        if (tensor_core_multirow_prefill_gqa(cache, pages, first, rows, nullptr, nullptr, stream) !=
            cudaErrorInvalidValue) {
            throw std::runtime_error("Multirow prefill accepted invalid row geometry");
        }
    }
}

void poison_unused_values(Byte* values, int page_count, int used_tokens, cudaStream_t stream) {
    constexpr auto bytes_per_page = sglang::mxfp8_payload_bytes_per_page;
    constexpr auto bytes_per_token = bytes_per_page / page_tokens;
    const int last_physical = page_count - 1 - ((used_tokens - 1) / page_tokens);
    const int used_in_page = ((used_tokens - 1) % page_tokens) + 1;
    check_cuda(cudaMemsetAsync(values, 0x50, last_physical * bytes_per_page, stream),
               "Poison unused reverse-mapped pages");
    auto* tail = values + (last_physical * bytes_per_page) + (used_in_page * bytes_per_token);
    check_cuda(cudaMemsetAsync(tail, 0x50, (page_tokens - used_in_page) * bytes_per_token, stream),
               "Poison unused final page tokens");
}

void check_ordered_prefill_extent(cudaStream_t stream) {
    constexpr int limit = 8192;
    constexpr int page_count = (limit / page_tokens) + 1;
    constexpr int rows = 64;
    const Pages pages{reverse_page_mapping({page_count, page_count}), stream};
    const RawCache raw{page_count};
    raw.fill(0x38, 0x38, stream);
    const auto cache = raw.view();
    constexpr int masked_rows = 135;
    for (const auto [first, count] : {
             std::pair{128, 1},
             {31, 63},
             {31, 64},
             {31, 66},
             {31, 127},
             {31, 128},
             {31, 129},
             {31, 130},
             {limit - rows, rows},
             {limit - rows + 1, rows},
             {page_tokens - 1, masked_rows},
         }) {
        if (count == masked_rows) {
            poison_unused_values(raw.values.get(), page_count, first + count, stream);
        }
        const auto host_queries = make_queries({first, count});
        const MultirowPrefill run{count, stream, query_elements};
        run.queries.upload(host_queries, stream);
        run.reset();
        check_cuda(run.launch(cache, pages.view(), first), "Launch prefill at dispatch edge");
        const auto actual = run.result();
        if (!std::all_of(actual.begin(), actual.end(),
                         [](BFloat value) { return __bfloat162float(value) == 1.0F; })) {
            throw std::runtime_error("Constant-value prefill failed at dispatch edge");
        }
        verify_ordered_prefill("prefill dispatch edge", cache, pages.view(), first, count,
                               run.queries.get(), actual, stream);
        std::cout << "Ordered prefill dispatch edge first=" << first << " rows=" << count << '\n';
    }
}

void check_ordered_prefill_precision(cudaStream_t stream) {
    constexpr int rows = page_tokens;
    const Pages pages{{5}, stream};
    const RawCache cache{physical_pages};
    const auto view = cache.view();
    const MultirowPrefill run{rows, stream};
    run.queries.fill(0, stream);
    cache.keys.fill(0, stream);
    cache.key_scales.fill(127, stream);
    auto* const first_payload =
        view.value_payload +
        (static_cast<std::size_t>(pages.mapping.front() * page_tokens) * kv_elements_per_token);
    for (const Byte scale : {0, 48, 127, 160, 252, 255}) {
        const bool sparse = scale == 255;
        const bool rounding = scale == 48 || scale == 127 || scale == 160;
        const Byte background = sparse ? 0 : 0x38;
        const Byte rounded_leading = rounding ? 0x39 : background;
        const Byte leading = sparse ? 0x01 : rounded_leading;
        cache.values.fill(background, stream);
        cache.value_scales.fill(scale, stream);
        check_cuda(cudaMemsetAsync(first_payload, leading, kv_elements_per_token, stream),
                   "Set leading token payload");
        run.reset();
        check_cuda(run.launch(view, pages.view(), 0), "Launch precision-boundary prefill");
        const auto actual = run.result();
        const double baseline = decode_value({background, scale});
        const double first_token = decode_value({leading, scale});
        for (int row = 0; row < rows; ++row) {
            const double mean = baseline + ((first_token - baseline) / (row + 1));
            const float expected = __bfloat162float(__float2bfloat16_rn(static_cast<float>(mean)));
            const auto* begin = actual.data() + (static_cast<std::size_t>(row) * query_elements);
            if (!std::all_of(begin, begin + query_elements, [expected](BFloat value) {
                    return __bfloat162float(value) == expected;
                })) {
                throw std::runtime_error("Multirow prefill precision mismatch at scale " +
                                         std::to_string(scale) + ", row " + std::to_string(row));
            }
        }
        if (scale != 252) {
            verify_ordered_prefill("prefill scale boundary", view, pages.view(), 0, rows,
                                   run.queries.get(), actual, stream);
        }
    }
    std::puts("Multirow prefill matches BF16 tie-to-even, extreme scales and overflow recovery");
}

void check_ordered_prefill_score_overflow(cudaStream_t stream) {
    constexpr int rows = 65;
    constexpr std::array cases{
        std::pair{65, 33U},    std::pair{32768, 17U}, std::pair{32769, 2U},
        std::pair{131072, 2U}, std::pair{131073, 2U},
    };
    constexpr int page_count = (cases.back().first + page_tokens - 1) / page_tokens;
    const Pages pages{reverse_page_mapping({page_count, page_count}), stream};
    const RawCache cache{page_count};
    const DeviceBuffer<Byte> unaligned_keys(cache.payload + 1);
    const auto view = cache.view();
    const auto offset = pages.mapping.front() * sglang::mxfp8_payload_bytes_per_page;
    cache.fill(0, 0x38, stream);
    check_cuda(cudaMemsetAsync(view.key_payload + offset, 0x58, head_width, stream),
               "Set leading overflow key");
    check_cuda(cudaMemsetAsync(view.value_payload + offset, 0x40, head_width, stream),
               "Set leading overflow value");
    auto control = view;
    control.key_payload = unaligned_keys.get() + 1;
    check_cuda(cudaMemcpyAsync(control.key_payload, view.key_payload, cache.payload,
                               cudaMemcpyDeviceToDevice, stream),
               "Copy unaligned overflow keys");
    std::vector<BFloat> input(std::size_t{rows} * query_elements, __float2bfloat16_rn(0.0F));
    for (int row = 0; row < rows; ++row) {
        std::fill_n(input.data() + (static_cast<std::size_t>(row) * query_elements), head_width,
                    __float2bfloat16_rn(0x1p126F));
    }
    const MultirowPrefill run{rows, stream};
    run.queries.upload(input, stream);
    for (const auto [visible, expected_width] : cases) {
        const int first = visible - rows;
        Graph graph(stream);
        graph.finish(stream, run.launch(view, pages.view(), first));
        const auto width = check_grid(graph, visible, expected_width);
        run.reset();
        graph.replay(stream);
        const auto actual = run.result();
        run.reset();
        check_cuda(run.launch(control, pages.view(), first), "Launch unaligned overflow control");
        require_same(actual, run.result(), "Protected overflow parity");
        for (int row = 0; row < rows; ++row) {
            const float mean = __bfloat162float(__double2bfloat16(1.0 + (1.0 / (first + row + 1))));
            for (int head = 0; head < query_heads; ++head) {
                const float ordinary = head < query_heads / kv_heads ? mean : 1.0F;
                const float expected = head == 0 ? 2.0F : ordinary;
                const auto* begin =
                    actual.data() + (row_index(row, head, query_heads) * head_width);
                if (!std::all_of(begin, begin + head_width, [expected](BFloat value) {
                        return __bfloat162float(value) == expected;
                    })) {
                    throw std::runtime_error("Score overflow at first=" + std::to_string(first) +
                                             ", row=" + std::to_string(row) +
                                             ", head=" + std::to_string(head));
                }
            }
        }
        std::cout << "Prefill overflow visible=" << visible << " grid=" << width
                  << " matched unaligned and FP64 reference\n";
    }
}
}

namespace gqa_test {

template <class Element>
DeviceBuffer<Element>::DeviceBuffer(std::size_t count)
    : storage_(count * sizeof(Element), "Allocate test buffer") {
}

template <class Element> Element* DeviceBuffer<Element>::get() const {
    return reinterpret_cast<Element*>(storage_.data);
}

template <class Element>
void DeviceBuffer<Element>::upload(const Element* source, cudaStream_t stream) const {
    const auto* bytes = reinterpret_cast<const std::byte*>(source);
    storage_.upload_async(bytes, storage_.count, stream, "Upload test buffer");
}

template <class Element>
void DeviceBuffer<Element>::upload(const std::vector<Element>& source, cudaStream_t stream,
                                   std::size_t offset) const {
    check_cuda(cudaMemcpyAsync(get() + offset, source.data(), source.size() * sizeof(Element),
                               cudaMemcpyHostToDevice, stream),
               "Upload test buffer");
}

template <class Element>
void DeviceBuffer<Element>::fill(std::uint8_t sentinel, cudaStream_t stream) const {
    check_cuda(cudaMemsetAsync(get(), sentinel, storage_.count, stream), "Fill test buffer");
}

template <class Element>
std::vector<Element> DeviceBuffer<Element>::download(cudaStream_t stream) const {
    std::vector<Element> result(storage_.count / sizeof(Element));
    storage_.download_async(reinterpret_cast<std::byte*>(result.data()), storage_.count, stream,
                            "Download test buffer");
    check_cuda(cudaStreamSynchronize(stream), "Complete test stream");
    return result;
}

template class DeviceBuffer<Byte>;
template class DeviceBuffer<BFloat>;
template class DeviceBuffer<std::byte>;
template class DeviceBuffer<std::int32_t>;
template class DeviceBuffer<float>;
template class DeviceBuffer<sglang::Mxfp8KvCache>;
template class DeviceBuffer<sglang::Mxfp8PageTable>;
template class DeviceBuffer<PagedBinding>;
template class DeviceBuffer<replay::Cursor>;
template class DeviceBuffer<replay::State>;

RawCache::RawCache(int pages, CacheOffsets padding)
    : page_count(pages), keys(payload + padding.key), values(payload + padding.value),
      key_scales(scales + padding.key_scale), value_scales(scales + padding.value_scale) {
}

sglang::Mxfp8KvCache RawCache::view(CacheOffsets offset) const {
    return {
        keys.get() + offset.key,
        values.get() + offset.value,
        key_scales.get() + offset.key_scale,
        value_scales.get() + offset.value_scale,
        page_count,
    };
}

void RawCache::fill(std::uint8_t key, std::uint8_t value, cudaStream_t stream) const {
    keys.fill(key, stream);
    values.fill(value, stream);
    key_scales.fill(127, stream);
    value_scales.fill(127, stream);
}

template <class Element>
void require_same(const std::vector<Element>& actual, const std::vector<Element>& expected,
                  const char* message) {
    if (actual.size() != expected.size() ||
        std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(Element)) != 0) {
        throw std::runtime_error(message);
    }
}

template void require_same(const std::vector<BFloat>&, const std::vector<BFloat>&, const char*);
template void require_same(const std::vector<Byte>&, const std::vector<Byte>&, const char*);
template void require_same(const std::vector<float>&, const std::vector<float>&, const char*);
template void require_same(const std::vector<std::int32_t>&, const std::vector<std::int32_t>&,
                           const char*);

template <class Element>
bool poisoned(const std::vector<Element>& data, std::size_t first, std::size_t end,
              std::uint8_t sentinel) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(data.data());
    return std::all_of(bytes + (first * sizeof(Element)), bytes + (end * sizeof(Element)),
                       [sentinel](std::uint8_t byte) { return byte == sentinel; });
}

template bool poisoned(const std::vector<BFloat>&, std::size_t, std::size_t, std::uint8_t);
template bool poisoned(const std::vector<Byte>&, std::size_t, std::size_t, std::uint8_t);
template bool poisoned(const std::vector<float>&, std::size_t, std::size_t, std::uint8_t);

void MultirowPrefill::reset() const {
    output.fill(attention_sentinel, stream);
}

cudaError_t MultirowPrefill::launch(sglang::Mxfp8KvCache cache, sglang::Mxfp8PageTable pages,
                                    int first) const {
    return sglang::decoder::tensor_core_multirow_prefill_gqa(
        cache, pages, first, rows, queries.get(), output.get() + guard, stream);
}

std::vector<BFloat> MultirowPrefill::result() const {
    return download_prefill(output, stream, guard);
}

void check_bound_gdn(cudaStream_t stream) {
    using namespace sglang;
    constexpr auto convolution_size = std::size_t{text_gdn_qkv_width} * (text_gdn_history_taps + 1);
    const DeviceBuffer<BFloat> convolution(convolution_size);
    const DeviceBuffer<BFloat> head_weights(text_gdn_value_heads);
    const DeviceBuffer<BFloat> norm(text_gdn_head_dim);
    const DeviceBuffer<BFloat> qkv(text_gdn_qkv_width);
    const DeviceBuffer<BFloat> z(text_gdn_value_width);
    const DeviceBuffer<BFloat> gate(text_gdn_value_heads);
    const DeviceBuffer<BFloat> convolved(text_gdn_qkv_width);
    const DeviceBuffer<BFloat> observable(text_gdn_value_width);
    const DeviceBuffer<BFloat> output(text_gdn_value_width);
    const DeviceBuffer<BFloat> eager_output(text_gdn_value_width);
    const DeviceBuffer<replay::State> binding(1);
    const std::vector<BFloat> convolution_values(convolution_size, __float2bfloat16_rn(0.25F));
    const std::vector<BFloat> norm_values(text_gdn_head_dim, __float2bfloat16_rn(1.0F));
    const std::vector<BFloat> z_values(text_gdn_value_width, __float2bfloat16_rn(0.5F));
    convolution.upload(convolution_values.data(), stream);
    head_weights.fill(0, stream);
    gate.fill(0, stream);
    norm.upload(norm_values.data(), stream);
    z.upload(z_values.data(), stream);
    const TextGdnWeights weights{
        convolution.get(),
        head_weights.get(),
        head_weights.get(),
        norm.get(),
    };
    GdnBuffers actual[2];
    GdnBuffers eager[2];
    for (int lane = 0; lane < 2; ++lane) {
        actual[lane].initialize(stream);
        eager[lane].initialize(stream);
    }
    const replay::Lane bound{
        {},           {qkv.get(), convolved.get(), gate.get(), gate.get()},
        z.get(),      observable.get(),
        output.get(), 1,
        true,
    };
    Graph graph(stream);
    graph.finish(stream, replay::launch(false, bound, weights, stream, binding.get()));
    for (int trial = 0; trial < 6; ++trial) {
        const int lane = trial % 2;
        std::vector<BFloat> input(text_gdn_qkv_width);
        for (int index = 0; index < text_gdn_qkv_width; ++index) {
            const int sample = (((index * 7) + (trial * 13)) % 31) - 15;
            input[index] = __float2bfloat16_rn(static_cast<float>(sample) / 16.0F);
        }
        const auto state = actual[lane].state();
        qkv.upload(input.data(), stream);
        binding.upload(&state, stream);
        graph.replay(stream);
        auto job = bound;
        job.state = eager[lane].state();
        job.output = eager_output.get();
        check_cuda(replay::launch(false, job, weights, stream), "Launch eager ReplaySSM");
        const auto emitted = output.download(stream);
        require_same(emitted, eager_output.download(stream),
                     "Rebound GDN output differs from eager");
        for (int bank = 0; bank < 2; ++bank) {
            const int committed = (trial + 2 - bank) / 2;
            const auto cursor = actual[bank].cursor.download(stream).front();
            if (cursor.first != 0 || cursor.committed != committed || cursor.pending != 0) {
                throw std::runtime_error("Wrong rebound GDN cursor");
            }
            actual[bank].materialize(stream);
            eager[bank].materialize(stream);
            const auto history = eager[bank].materialized_history.download(stream);
            const auto recurrent = eager[bank].materialized_recurrent.download(stream);
            require_same(actual[bank].materialized_history.download(stream), history,
                         "Wrong GDN history bank");
            require_same(actual[bank].materialized_recurrent.download(stream), recurrent,
                         "Wrong GDN recurrent bank");
        }
        if (std::none_of(emitted.begin(), emitted.end(),
                         [](BFloat value) { return __bfloat162float(value) != 0.0F; })) {
            throw std::runtime_error("Degenerate GDN output");
        }
    }
    std::puts("Rebound ReplaySSM cursors and materialized banks on six device graph replays");
}

void verify_ordered_prefill(const char* phase, sglang::Mxfp8KvCache cache,
                            sglang::Mxfp8PageTable pages, int first, int rows,
                            const BFloat* queries, const std::vector<BFloat>& actual,
                            cudaStream_t stream) {
    const DeviceBuffer<BFloat> ordered(static_cast<std::size_t>(rows * query_elements));
    check_cuda(sglang::decoder::tensor_core_prefill_gqa(cache, pages, {first, rows}, queries,
                                                        ordered.get(), stream),
               phase);
    const auto expected = ordered.download(stream);
    const auto different = std::mismatch(
        actual.begin(), actual.end(), expected.begin(),
        [](BFloat left, BFloat right) { return std::memcmp(&left, &right, sizeof(BFloat)) == 0; });
    if (different.first != actual.end()) {
        const auto index = different.first - actual.begin();
        std::cerr << phase << " row=" << index / query_elements
                  << " head=" << index / head_width % query_heads
                  << " channel=" << index % head_width << std::setprecision(9) << " got "
                  << __bfloat162float(*different.first) << " ordered "
                  << __bfloat162float(*different.second) << '\n';
        throw std::runtime_error("Multirow prefill differs bitwise from ordered attention");
    }
}

void check_raw_attention(cudaStream_t stream) {
    check_ordered_prefill_geometry(stream);
    check_ordered_prefill_extent(stream);
    check_ordered_prefill_precision(stream);
    check_ordered_prefill_score_overflow(stream);
    check_paged_replay(stream);
    check_paged_finite_range(stream);
}

}
