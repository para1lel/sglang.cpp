#include "sglang/ops_sm100_attention/testing/mxfp8_gqa_checks.h"

#include "sglang/decoder_cuda.cuh"
#include "sglang/text/prefill_attn_sm100.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace gqa_test;
using namespace sglang;
using Bf16 = __nv_bfloat16;

constexpr int page_count = 65;
constexpr int capacity = page_count * mxfp8_page_size;
constexpr int position = 8192;
constexpr int channels = mxfp8_query_heads * mxfp8_head_dim;
constexpr auto payload_bytes = page_count * mxfp8_payload_bytes_per_page;
constexpr auto scale_bytes = page_count * mxfp8_scale_bytes_per_page;

using cuda_fixture::check;

struct DecodeOutput {
    static constexpr std::uint8_t sentinel = 0xa5;
    cudaStream_t stream;
    DeviceBuffer<Bf16> values{channels + 2};

    Bf16* reset() const {
        values.fill(sentinel, stream);
        return values.get() + 1;
    }

    std::vector<Bf16> read(const char* error) const {
        auto host = values.download(stream);
        if (!poisoned(host, 0, 1, sentinel) ||
            !poisoned(host, channels + 1, host.size(), sentinel) ||
            std::any_of(host.begin() + 1, host.end() - 1,
                        [](Bf16 value) { return __bfloat16_as_ushort(value) == 0xa5a5; })) {
            throw std::runtime_error(error);
        }
        return host;
    }
};

void check_draft_replay(Mxfp8KvCache cache, Mxfp8PageTable pages, const Bf16* query,
                        const DecodeOutput& output, float* scores, cudaStream_t stream) {
    constexpr int short_capacity = 5173;
    constexpr int chunk_capacity = 4368;
    constexpr std::array<std::uint8_t, 4> codes{0x34, 0xb0, 0x39, 0x42};
    std::vector<std::uint8_t> varied_values(payload_bytes);
    for (std::size_t index = 0; index < varied_values.size(); ++index) {
        varied_values[index] = codes[index % codes.size()];
    }
    check(cudaMemcpyAsync(cache.value_payload, varied_values.data(), payload_bytes,
                          cudaMemcpyHostToDevice, stream));
    constexpr auto incomplete = "Draft replay output or canaries were incomplete";
    DeviceBuffer<std::uint8_t> offset_values(payload_bytes + 3);
    for (const int visible : {5174, 5173, 257, 256, 8, 7, 8192}) {
        check(mxfp8_gqa_attention(cache, pages, visible, visible - 1, 1, query, output.reset(),
                                  stream));
        const auto expected = output.read(incomplete);
        for (const int offset : {0, 1, 2, 3}) {
            auto variant = cache;
            if (offset != 0) {
                variant.value_payload = offset_values.get() + offset;
                check(cudaMemcpyAsync(variant.value_payload, cache.value_payload, payload_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
            }
            for (const int capacity : {short_capacity, chunk_capacity, chunk_capacity - 1}) {
                const decoder::ExactGqaWorkspace workspace{scores, capacity};
                std::cout << "Draft V alignment visible=" << visible << " capacity=" << capacity
                          << " offset=" << offset << '\n';
                check(decoder::mtp_gqa_attention(variant, pages, visible - 1, query, output.reset(),
                                                 workspace, stream));
                require_same(output.read(incomplete), expected,
                             "Draft replay differs bitwise from direct attention");
            }
            if (visible == 257) {
                check(decoder::vector_decode_gqa_attention(
                    variant, pages, visible - 1, query, output.reset(), {scores, visible}, stream));
                require_same(output.read(incomplete), expected,
                             "Vector decode differs bitwise from direct attention");
            }
        }
    }
}

void check_mixed_staged_heads(cudaStream_t stream) {
    constexpr int rows = 1024;
    constexpr int pages = (position + rows) / mxfp8_page_size;
    constexpr auto page_heads = std::size_t{2} * pages * mxfp8_kv_heads;
    constexpr auto key_bytes = page_heads * mxfp8_page_size * mxfp8_head_dim * sizeof(Bf16);
    constexpr auto value_bytes = key_bytes + (page_heads * sizeof(int));
    constexpr auto elements = std::ptrdiff_t{rows} * channels;
    const DeviceBuffer<std::uint8_t> payload(pages * mxfp8_payload_bytes_per_page);
    const DeviceBuffer<std::uint8_t> scales(pages * mxfp8_scale_bytes_per_page);
    const Pages mapping{identity_page_mapping(pages), stream};
    const DeviceBuffer<Bf16> queries(elements);
    payload.fill(0, stream);
    scales.fill(127, stream);
    queries.fill(0, stream);
    const DeviceBuffer<Bf16> output(2 * elements);
    const DeviceBuffer<std::byte> keys(key_bytes);
    const DeviceBuffer<std::byte> values(value_bytes);
    const decoder::PairedPrefillScratch scratch{keys.get(), key_bytes, values.get(), value_bytes};
    const Mxfp8KvCache cache{payload.get(), payload.get(), scales.get(), scales.get(), pages};
    auto rank_cache = cache;
    rank_cache.kv_heads = gqa_rank_geometry.kv_heads;
    const decoder::PagedPrefillSequence full{
        cache, mapping.view(), position, rows, queries.get(), output.get(),
    };
    const decoder::PagedPrefillSequence rank{
        rank_cache, mapping.view(), position, rows, queries.get(), output.get() + elements,
    };
    std::array lanes{full, rank};
    for (int order = 0; order < 2; ++order) {
        auto control = lanes;
        control[1].cache.kv_heads = control[0].cache.kv_heads;
        const auto pending = cudaLaunchKernel(nullptr, dim3(1), dim3(1), nullptr, 0, stream);
        if (pending == cudaSuccess || cudaPeekAtLastError() != pending) {
            throw std::runtime_error("Missing pending error to prevent staged test submission");
        }
        const auto matched =
            decoder::try_long_staged_paged_prefill(control.data(), control.size(), stream, scratch);
        const auto mixed =
            decoder::try_long_staged_paged_prefill(lanes.data(), lanes.size(), stream, scratch);
        if (cudaGetLastError() != pending || matched != pending || mixed.has_value()) {
            throw std::runtime_error("Long staged prefill admitted mixed KV head counts");
        }
        std::swap(lanes[0], lanes[1]);
    }
    std::puts("MXFP8 long staged prefill rejects mixed KV heads in both lane orders");
}
}

namespace gqa_test {

void check_tiled_prefill_scales(cudaStream_t stream) {
    constexpr int rows = 2;
    constexpr int first = mxfp8_page_size - 1;
    constexpr int physical_pages = 18;
    constexpr auto page_payload = mxfp8_payload_bytes_per_page;
    constexpr auto page_scales = mxfp8_scale_bytes_per_page;
    constexpr auto elements = std::size_t{rows} * channels;
    const Pages pages{{1, 0}, stream};
    const RawCache raw{physical_pages};
    const auto cache = raw.view();
    const DeviceBuffer<Bf16> queries(elements);
    const DeviceBuffer<Bf16> direct(elements);
    const DeviceBuffer<Bf16> tiled(elements);
    const auto host_queries = make_queries({first, rows});
    queries.upload(host_queries, stream);
    check(cudaMemsetAsync(cache.key_payload, 0, 2 * page_payload, stream));
    check(cudaMemsetAsync(cache.key_scales, 127, 2 * page_scales, stream));
    for (const auto [exponent, payload] : {std::pair{0, 0x38U}, std::pair{255, 0x01U}}) {
        check(cudaMemsetAsync(cache.value_payload, static_cast<int>(payload | 0x80U), page_payload,
                              stream));
        check(cudaMemsetAsync(cache.value_payload + page_payload, static_cast<int>(payload),
                              page_payload, stream));
        check(cudaMemsetAsync(cache.value_scales, exponent, 2 * page_scales, stream));
        check(mxfp8_gqa_attention(cache, pages.view(), first + rows, first, rows, queries.get(),
                                  direct.get(), stream));
        check(decoder::tensor_core_prefill_gqa(cache, pages.view(), {first, rows}, queries.get(),
                                               tiled.get(), stream));
        const auto expected = direct.download(stream);
        const auto actual = tiled.download(stream);
        const float first_value = __bfloat162float(expected.front());
        if (!std::isfinite(first_value) || first_value <= 0.0F ||
            std::memcmp(actual.data(), expected.data(), elements * sizeof(Bf16)) != 0) {
            throw std::runtime_error("Tiled prefill scale mismatch at exponent " +
                                     std::to_string(exponent));
        }
    }
    std::puts("Tiled prefill scales match across a remapped page boundary");
}

void check_short_prefill_replay(cudaStream_t stream) {
    const RawCache raw{page_count};
    DeviceBuffer<std::uint8_t> offset(payload_bytes + 1);
    const Pages pages{reverse_page_mapping({page_count, page_count}), stream};
    DeviceBuffer<std::uint8_t> scale_offset(scale_bytes + 1);
    const DeviceBuffer<Bf16> query(channels);
    const DecodeOutput output{stream};
    DeviceBuffer<float> scores(static_cast<std::size_t>(capacity * mxfp8_query_heads));
    raw.fill(0x30, 0x34, stream);
    const auto cache = raw.view();
    query.fill(0x3f, stream);
    constexpr auto token_bytes = mxfp8_payload_bytes_per_page / mxfp8_page_size;
    check(cudaMemsetAsync(cache.key_payload, 0x40, token_bytes, stream));
    check(cudaMemsetAsync(cache.value_payload, 0x42, token_bytes, stream));
    check(cudaMemsetAsync(cache.value_payload + token_bytes, 0x7e,
                          mxfp8_payload_bytes_per_page - token_bytes, stream));
    check(cudaMemsetAsync(cache.value_scales, 128, mxfp8_groups, stream));
    check(cudaMemcpyAsync(offset.get() + 1, cache.value_payload, payload_bytes,
                          cudaMemcpyDeviceToDevice, stream));
    check(cudaMemcpyAsync(scale_offset.get() + 1, cache.value_scales, scale_bytes,
                          cudaMemcpyDeviceToDevice, stream));
    auto unaligned_values = cache;
    unaligned_values.value_payload = offset.get() + 1;
    auto unaligned_scales = cache;
    unaligned_scales.value_scales = scale_offset.get() + 1;
    const decoder::ExactGqaWorkspace workspace{scores.get(), capacity};
    const auto replay = [&](Mxfp8KvCache variant, int last, bool prefill) {
        check(decoder::exact_decode_gqa_attention(variant, pages.view(), last, query.get(),
                                                  output.reset(), workspace, stream, 0, prefill));
        return output.read("Short prefill output or canaries were incomplete");
    };
    for (const int last : {position - 2, position - 1, position}) {
        const auto expected = replay(cache, last, false);
        for (auto variant : {cache, unaligned_values, unaligned_scales}) {
            require_same(replay(variant, last, true), expected,
                         "Short prefill differs bitwise from exact replay");
        }
    }
    check_draft_replay(unaligned_scales, pages.view(), query.get(), output, scores.get(), stream);
}

void check_mixed_grouped_prefill(cudaStream_t stream) {
    check_mixed_staged_heads(stream);
    constexpr int lanes = decoder::staged_prefill_batch_size;
    constexpr int rows = 256;
    constexpr int pages = (position + rows) / mxfp8_page_size;
    constexpr auto elements = std::ptrdiff_t{rows} * channels;
    DeviceBuffer<std::uint8_t> keys(pages * mxfp8_payload_bytes_per_page);
    DeviceBuffer<std::uint8_t> values(pages * mxfp8_payload_bytes_per_page);
    DeviceBuffer<std::uint8_t> scales(pages * mxfp8_scale_bytes_per_page);
    const Pages mapping{identity_page_mapping(pages), stream};
    DeviceBuffer<Bf16> query(elements);
    DeviceBuffer<Bf16> output(lanes * elements);
    keys.fill(0, stream);
    values.fill(0x38, stream);
    scales.fill(127, stream);
    query.fill(0, stream);
    for (const int start : {0, position}) {
        std::array<decoder::PagedPrefillSequence, lanes> batch{};
        for (int lane = 0; lane < lanes; ++lane) {
            batch[lane] = {
                {keys.get(), values.get(), scales.get(), scales.get(), pages},
                mapping.view(),
                start,
                rows,
                query.get(),
                output.get() + (lane * elements),
            };
        }
        const auto launch = [start, stream](const auto& requests) {
            return start == 0 ? decoder::try_batched_paged_prefill(requests.data(), 2, stream)
                              : decoder::try_batched_partial_paged_prefill(requests.data(),
                                                                           requests.size(), stream);
        };
        const auto capture = [&](const auto& requests, bool admitted) {
            Graph graph(stream);
            const auto status = launch(requests);
            check(graph.end_capture(stream));
            const auto nodes = graph.node_count("Count grouped prefill nodes");
            if (status.has_value() != admitted || (status && *status != cudaSuccess) ||
                nodes != static_cast<std::size_t>(admitted)) {
                throw std::runtime_error("Grouped prefill admission disagrees with KV heads");
            }
        };
        capture(batch, true);
        auto rank_batch = batch;
        for (auto& request : rank_batch)
            request.cache.kv_heads = gqa_rank_geometry.kv_heads;
        capture(rank_batch, true);
        batch[1].cache.kv_heads = gqa_rank_geometry.kv_heads;
        capture(batch, false);
        std::swap(batch[0], batch[1]);
        capture(batch, false);
        output.fill(attention_sentinel, stream);
        for (const auto& request : batch) {
            check(decoder::tensor_core_multirow_prefill_gqa(
                request.cache, request.pages, request.position, request.rows, request.queries,
                request.output, stream, decoder::PairedPrefillScratch{}));
        }
        const auto actual = output.download(stream);
        for (const auto& request : batch) {
            const auto begin = actual.begin() + (request.output - output.get());
            const auto active = elements * request.cache.kv_heads / mxfp8_kv_heads;
            if (!std::all_of(begin, begin + active,
                             [](Bf16 value) { return __bfloat162float(value) == 1.0F; }) ||
                !std::all_of(begin + active, begin + elements,
                             [](Bf16 value) { return __bfloat16_as_ushort(value) == 0xffff; })) {
                throw std::runtime_error("Per-request prefill fallback differs from known output");
            }
        }
    }
    std::puts("MXFP8 raw grouped prefill rejects mixed heads and per-request fallback matches");
}
}
