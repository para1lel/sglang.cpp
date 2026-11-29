#pragma once

#include "sglang/ops_sm100/testing/cuda_fixture.h"
#include "sglang/mxfp8_gqa.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>

namespace gqa_test {

void check_cuda(cudaError_t status, const char* operation);

template <class Element> class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t count);
    Element* get() const;
    void upload(const Element* source, cudaStream_t stream) const;
    void upload(const std::vector<Element>& source, cudaStream_t stream,
                std::size_t offset = 0) const;
    void fill(std::uint8_t sentinel, cudaStream_t stream) const;
    std::vector<Element> download(cudaStream_t stream) const;

  private:
    cuda_fixture::DeviceBuffer<std::byte> storage_;
};

class Graph {
  public:
    Graph();
    explicit Graph(cudaStream_t stream, const char* operation = "Begin attention capture");
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&&) = delete;
    Graph& operator=(Graph&&) = delete;
    ~Graph();

    void finish(cudaStream_t stream, cudaError_t launch_status);
    cudaError_t end_capture(cudaStream_t stream);
    std::size_t node_count(const char* operation) const;
    cudaGraphNode_t first_node(const char* operation) const;
    void instantiate();
    void replay(cudaStream_t stream) const;

  private:
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t executable_ = nullptr;
};

struct Pages {
    Pages(std::vector<std::int32_t> indices, cudaStream_t stream);

    const std::vector<std::int32_t> mapping;
    DeviceBuffer<std::int32_t> device{mapping.size()};

    sglang::Mxfp8PageTable view() const;
};

struct CacheOffsets {
    int key = 0;
    int value = 0;
    int key_scale = 0;
    int value_scale = 0;
};

struct RawCache {
    int page_count;
    std::size_t payload = page_count * sglang::mxfp8_payload_bytes_per_page;
    std::size_t scales = page_count * sglang::mxfp8_scale_bytes_per_page;
    DeviceBuffer<std::uint8_t> keys;
    DeviceBuffer<std::uint8_t> values;
    DeviceBuffer<std::uint8_t> key_scales;
    DeviceBuffer<std::uint8_t> value_scales;

    explicit RawCache(int pages, CacheOffsets padding = CacheOffsets{});
    sglang::Mxfp8KvCache view(CacheOffsets offset = CacheOffsets{}) const;
    void fill(std::uint8_t key, std::uint8_t value, cudaStream_t stream) const;
};

constexpr std::uint8_t attention_sentinel = 0xff;
constexpr int prefill_guard = 8;

template <class Element>
void require_same(const std::vector<Element>& actual, const std::vector<Element>& expected,
                  const char* message);

template <class Element>
bool poisoned(const std::vector<Element>& data, std::size_t first, std::size_t end,
              std::uint8_t sentinel = attention_sentinel);
std::vector<std::int32_t> identity_page_mapping(int count);

std::vector<__nv_bfloat16>
download_prefill(const DeviceBuffer<__nv_bfloat16>& output, cudaStream_t stream,
                 int guard = prefill_guard,
                 const char* message = "Multirow prefill overwrote an output guard");

struct MultirowPrefill {
    using BFloat = __nv_bfloat16;

    int rows;
    cudaStream_t stream;
    int guard = prefill_guard;
    std::size_t elements = std::size_t{sglang::mxfp8_query_heads} * sglang::mxfp8_head_dim * rows;
    DeviceBuffer<BFloat> queries{elements};
    DeviceBuffer<BFloat> output{elements + (std::size_t{2} * guard)};

    void reset() const;
    cudaError_t launch(sglang::Mxfp8KvCache cache, sglang::Mxfp8PageTable pages, int first) const;
    std::vector<BFloat> result() const;
};

struct QueryRows {
    int start;
    int count;
};

struct EncodedLane {
    std::uint8_t code;
    std::uint8_t scale;
};

std::vector<__nv_bfloat16> make_queries(QueryRows rows);
double decode_value(EncodedLane lane);
void check_bound_gdn(cudaStream_t stream);
void check_raw_attention(cudaStream_t stream);
void verify_ordered_prefill(const char* phase, sglang::Mxfp8KvCache cache,
                            sglang::Mxfp8PageTable pages, int first, int rows,
                            const __nv_bfloat16* queries, const std::vector<__nv_bfloat16>& actual,
                            cudaStream_t stream);

std::size_t row_index(int token, int head, int heads);
struct ScaleSlot {
    int token;
    int group;
};

struct PageExtent {
    int capacity;
    int used;
};

std::size_t scale_index(std::size_t page_head, ScaleSlot slot);
std::vector<std::int32_t> reverse_page_mapping(PageExtent extent);

enum class Normalize { weights, output };

template <class Kv> struct ReferenceKv {
    const Kv* keys;
    const Kv* values;
};

template <class Kv>
std::vector<double> reference_attention(const std::vector<__nv_bfloat16>& queries,
                                        ReferenceKv<Kv> cache, int first, int count,
                                        Normalize normalize);
double output_tolerance(double expected);

void check_flash_prefill(cudaStream_t stream, bool repair_only = false);
void check_mixed_grouped_prefill(cudaStream_t stream);
void check_short_prefill_replay(cudaStream_t stream);
void check_tiled_prefill_scales(cudaStream_t stream);
}
