#include "sglang/ops/deepseek_v41.h"

#include <algorithm>
#include <array>
#include <cuda_bf16.h>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace {

using namespace sglang::deepseek_v41;

constexpr int32_t rows = 8;
constexpr int32_t heads = 64;
constexpr int32_t index_heads = 32;
constexpr int32_t bound = 1048576;
constexpr int32_t page_rows = 128;
constexpr int32_t top = max_index_topk;
constexpr int32_t blocks = max_candidate_blocks;
constexpr int32_t output_width = heads * head_width;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class T> class DeviceBuffer {
  public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        check(cudaMalloc(&data_, count_ * sizeof(T)));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;
    ~DeviceBuffer() {
        static_cast<void>(cudaFree(data_));
    }

    T* data() const {
        return data_;
    }
    size_t size() const {
        return count_;
    }

    void upload(const std::vector<T>& value) const {
        require(value.size() == count_, "Device upload size");
        check(cudaMemcpy(data_, value.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> download() const {
        std::vector<T> value(count_);
        check(cudaMemcpy(value.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return value;
    }

  private:
    size_t count_;
    T* data_ = nullptr;
};

class Replay {
  public:
    Replay() {
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    Replay(const Replay&) = delete;
    Replay& operator=(const Replay&) = delete;
    Replay(Replay&&) = delete;
    Replay& operator=(Replay&&) = delete;
    ~Replay() {
        if (exec_ != nullptr) {
            static_cast<void>(cudaGraphExecDestroy(exec_));
        }
        if (graph_ != nullptr) {
            static_cast<void>(cudaGraphDestroy(graph_));
        }
        static_cast<void>(cudaStreamDestroy(stream_));
    }

    cudaStream_t stream() const {
        return stream_;
    }

    void begin() const {
        check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    }

    void end() {
        check(cudaStreamEndCapture(stream_, &graph_));
        check(cudaGraphInstantiate(&exec_, graph_, 0));
    }

    void run() const {
        check(cudaGraphLaunch(exec_, stream_));
        check(cudaStreamSynchronize(stream_));
    }

  private:
    cudaStream_t stream_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

struct IndexFixture {
    DeviceBuffer<QuerySpan> spans{rows};
    DeviceBuffer<int32_t> pages{bound / page_rows};
    DeviceBuffer<uint8_t> keys{size_t{page_rows} * index_row_bytes};
    DeviceBuffer<uint8_t> queries{size_t{rows} * index_heads * index_row_bytes};
    DeviceBuffer<__nv_bfloat16> weights{size_t{rows} * index_heads};
    DeviceBuffer<int32_t> candidates{size_t{rows} * blocks};
    DeviceBuffer<int32_t> selected{size_t{rows} * top};
    DeviceBuffer<int32_t> reranked{size_t{rows} * top};
    DeviceBuffer<uint8_t> scratch{
        std::max(index_workspace(rows, bound, false), index_workspace(rows, bound, true))};
};

void prepare_index(const IndexFixture& fixture) {
    std::vector<int32_t> pages(fixture.pages.size(), 0);
    pages[0] = -1;
    pages[2] = 1;
    fixture.pages.upload(pages);
    std::vector<uint8_t> key(fixture.keys.size(), 0x22);
    constexpr int32_t subpage_bytes = index_subpage_rows * index_row_bytes;
    constexpr int32_t subpage_values = index_subpage_rows * index_width / 2;
    for (size_t i = 0; i < key.size(); i += subpage_bytes) {
        std::fill_n(key.data() + i + subpage_values, subpage_bytes - subpage_values, uint8_t{127});
    }
    fixture.keys.upload(key);
    std::vector<uint8_t> query(fixture.queries.size(), 0x22);
    for (size_t i = index_width / 2; i < query.size(); i += index_row_bytes) {
        std::fill_n(query.data() + i, index_row_bytes - (index_width / 2), uint8_t{127});
    }
    fixture.queries.upload(query);
    fixture.weights.upload(std::vector(fixture.weights.size(), __float2bfloat16(1.0F)));
}

void capture_index(const IndexFixture& fixture, Replay& graph) {
    IndexPlan plan{
        .keys = fixture.keys.data(),
        .pages = fixture.pages.data(),
        .spans = fixture.spans.data(),
        .candidates = nullptr,
        .candidate_output = fixture.candidates.data(),
        .selected = fixture.selected.data(),
        .scores = nullptr,
        .page_rows = page_rows,
        .rows = rows,
        .heads = index_heads,
        .top_k = top,
        .candidate_count = blocks,
        .score_stride = 0,
        .selection_scratch = nullptr,
        .paged64_keys = 1,
        .physical_page_count = 1,
        .physical_map_offset = -1,
        .max_visible = bound,
    };
    graph.begin();
    check(index_select_bounded(fixture.queries.data(), fixture.weights.data(), plan, 1.0F,
                               fixture.scratch.data(), graph.stream()));
    plan.selected = fixture.reranked.data();
    plan.candidates = fixture.candidates.data();
    plan.candidate_output = nullptr;
    check(index_select_bounded(fixture.queries.data(), fixture.weights.data(), plan, 1.0F,
                               fixture.scratch.data(), graph.stream()));
    graph.end();
}

bool valid_index(int32_t id) {
    const int32_t page = id / page_rows;
    return page != 0 && page != 2;
}

void check_index_row(const IndexFixture& fixture, int32_t visible) {
    std::vector<int32_t> ids;
    std::vector<int32_t> candidates;
    for (int32_t i = 0; i < visible && ids.size() < top; ++i) {
        if (valid_index(i)) {
            ids.push_back(i);
        }
    }
    for (int32_t i = 0; i < visible && candidates.size() < blocks; i += candidate_block_width) {
        if (valid_index(i)) {
            candidates.push_back(i / candidate_block_width);
        }
    }
    if (candidates.size() == blocks && valid_index(visible - 1)) {
        candidates.back() = (visible - 1) / candidate_block_width;
    }
    ids.resize(size_t{rows} * top, -1);
    candidates.resize(size_t{rows} * blocks, -1);
    require(fixture.selected.download() == ids, "Dense source or padding differs");
    require(fixture.reranked.download() == ids, "Restricted token order differs");
    require(fixture.candidates.download() == candidates, "Candidate block order differs");
}

void index_replay() {
    const IndexFixture fixture;
    prepare_index(fixture);
    Replay graph;
    capture_index(fixture, graph);
    std::vector<QuerySpan> spans(rows);
    for (const int32_t visible : {143, bound - 3, 0}) {
        spans.front().global_visible = visible;
        fixture.spans.upload(spans);
        graph.run();
        check_index_row(fixture, visible);
    }
}

struct AttentionFixture {
    DeviceBuffer<QuerySpan> spans{rows};
    DeviceBuffer<__nv_bfloat16> query{size_t{rows} * output_width};
    DeviceBuffer<float> sink{heads};
    DeviceBuffer<float> rotary{size_t{rows} * 64};
    DeviceBuffer<float> frequencies{32};
    DeviceBuffer<int32_t> positions{rows};
    DeviceBuffer<int32_t> pages{1};
    DeviceBuffer<int32_t> selected{size_t{rows} * top};
    DeviceBuffer<uint8_t> swa{size_t{page_rows} * swa_row_bytes};
    DeviceBuffer<uint8_t> global{size_t{page_rows} * global_row_bytes};
    DeviceBuffer<uint8_t> values{size_t{rows} * output_width};
    DeviceBuffer<uint8_t> scales{size_t{rows} * output_width / 32};
    DeviceBuffer<uint8_t> scratch{sparse_attention_workspace(rows, top)};
};

void prepare_attention(const AttentionFixture& fixture) {
    std::vector<uint8_t> swa(fixture.swa.size(), 0x38);
    std::vector<uint8_t> global(fixture.global.size(), 0x22);
    std::vector<int32_t> selected(fixture.selected.size(), -1);
    for (size_t i = 0; i < page_rows; ++i) {
        std::fill_n(swa.data() + (i * swa_row_bytes) + head_width, 16, uint8_t{127});
        std::fill_n(global.data() + (i * global_row_bytes) + (head_width / 2), 32, uint8_t{0x38});
        selected[i] = static_cast<int32_t>(i);
    }
    selected[1] = -1;
    std::copy_n(selected.begin(), top, selected.begin() + top);
    fixture.swa.upload(swa);
    fixture.global.upload(global);
    fixture.selected.upload(selected);
    fixture.query.upload(std::vector(fixture.query.size(), __float2bfloat16(0.0F)));
    fixture.sink.upload(std::vector<float>(heads, 0.0F));
    fixture.frequencies.upload(std::vector<float>(32, 1.0F));
    fixture.positions.upload(std::vector<int32_t>(rows, 0));
    fixture.pages.upload({0});
}

void capture_attention(const AttentionFixture& fixture, Replay& graph) {
    const CacheView cache{
        fixture.swa.data(),   fixture.swa.data(), fixture.global.data(),
        fixture.pages.data(), page_rows,
    };
    graph.begin();
    check(attention_rotary_rows(fixture.positions.data(), fixture.frequencies.data(),
                                fixture.rotary.data(), rows, graph.stream()));
    check(sparse_attention_mxfp8(fixture.query.data(), fixture.sink.data(), fixture.spans.data(),
                                 fixture.selected.data(), fixture.rotary.data(),
                                 {fixture.values.data(), fixture.scales.data()},
                                 {cache, rows, top, 1.0F}, fixture.scratch.data(), graph.stream()));
    graph.end();
}

void attention_replay() {
    const AttentionFixture fixture;
    prepare_attention(fixture);
    Replay graph;
    capture_attention(fixture, graph);
    std::vector<QuerySpan> spans(rows);
    for (const int32_t window : {1, page_rows, 0}) {
        spans.front() = QuerySpan{
            .swa_ring_base = 0,
            .swa_chunk_base = 70,
            .swa_ring_rows = page_rows,
            .swa_first = 0,
            .swa_end = window,
            .swa_chunk_first = 70,
            .page_offset = 0,
            .global_visible = window == page_rows ? page_rows : 0,
            .attention_phase = SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL,
        };
        spans[1] = spans.front();
        spans[window == page_rows ? 0 : 1].attention_phase = SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
        fixture.spans.upload(spans);
        graph.run();
        std::vector<uint8_t> values(fixture.values.size(), 0);
        std::vector<uint8_t> scales(fixture.scales.size(), 105);
        if (window > 0) {
            std::fill_n(values.begin(), 2 * output_width, uint8_t{0x78});
            std::fill_n(scales.begin(), 2 * output_width / 32,
                        window == 1 ? uint8_t{118} : uint8_t{119});
        }
        require(fixture.values.download() == values, "Sparse attention FP8 or padding differs");
        require(fixture.scales.download() == scales, "Sparse attention scale or sink differs");
    }
}

}

int main() try {
    index_replay();
    attention_replay();
} catch (const std::exception& error) {
    static_cast<void>(std::fputs(error.what(), stderr));
    static_cast<void>(std::fputc('\n', stderr));
    return 1;
}
