#include "sglang/model_deepseek_v41/ffn/forward.h"

#include "sglang/model_deepseek_v41/ffn/megamoe.h"
#include "sglang/model_deepseek_v41/ffn/routing.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

class FfnTransfer {
  public:
    FfnTransfer() = default;
    ~FfnTransfer();
    FfnTransfer(const FfnTransfer&) = delete;
    FfnTransfer& operator=(const FfnTransfer&) = delete;
    FfnTransfer(FfnTransfer&&) = delete;
    FfnTransfer& operator=(FfnTransfer&&) = delete;

    void* reserve(size_t bytes);
    void copy(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind,
              cudaStream_t stream);
    void wait();
    const void* data() const noexcept;

  private:
    void* data_ = nullptr;
    size_t bytes_ = 0;
    cudaEvent_t ready_ = nullptr;
    bool pending_ = false;
};

FfnTransfer::~FfnTransfer() {
    if (pending_)
        cudaEventSynchronize(ready_);
    if (ready_ != nullptr)
        cudaEventDestroy(ready_);
    if (data_ != nullptr)
        cudaFreeHost(data_);
}

void* FfnTransfer::reserve(size_t bytes) {
    wait();
    if (bytes > bytes_) {
        void* next = nullptr;
        check_cuda(cudaHostAlloc(&next, bytes, cudaHostAllocDefault),
                   "Allocate pinned DeepSeek routing storage");
        if (data_ != nullptr)
            cudaFreeHost(data_);
        data_ = next;
        bytes_ = bytes;
    }
    return data_;
}

void FfnTransfer::copy(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind,
                       cudaStream_t stream) {
    if (ready_ == nullptr)
        check_cuda(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming),
                   "Create DeepSeek routing transfer event");
    check_cuda(cudaMemcpyAsync(destination, source, bytes, kind, stream),
               "Transfer DeepSeek routing metadata");
    const auto status = cudaEventRecord(ready_, stream);
    if (status != cudaSuccess) {
        cudaStreamSynchronize(stream);
        check_cuda(status, "Record DeepSeek routing transfer");
    }
    pending_ = true;
}

void FfnTransfer::wait() {
    if (pending_) {
        auto status = cudaEventQuery(ready_);
        if (status == cudaErrorNotReady)
            status = cudaEventSynchronize(ready_);
        check_cuda(status, "Complete DeepSeek routing transfer");
        pending_ = false;
    }
}

const void* FfnTransfer::data() const noexcept {
    return data_;
}

}

class FfnStaging {
  public:
    FfnTransfer ids;
    FfnTransfer plan;
};

FfnWorkspace::FfnWorkspace() = default;
FfnWorkspace::~FfnWorkspace() = default;
FfnWorkspace::FfnWorkspace(FfnWorkspace&&) noexcept = default;
FfnWorkspace& FfnWorkspace::operator=(FfnWorkspace&&) noexcept = default;

size_t FfnWorkspace::device_bytes() const noexcept {
    return logits.size() + routing.size() + indices.size() + outgoing.size() + incoming.size() +
           expert_input.size() + expert_weights.size() + gate.size() + up.size() +
           (mega == nullptr ? 0 : mega->bytes());
}

namespace {

constexpr int threads = 256;
constexpr float route_scale = 1.5F;
constexpr float gate_temperature = 1.0F;
constexpr float swiglu_limit = 10.0F;
constexpr size_t row_bytes = hidden_width * sizeof(__nv_bfloat16);

struct DispatchRow {
    __nv_bfloat16 values[hidden_width];
    float weight;
};

static_assert(sizeof(DispatchRow) == row_bytes + sizeof(float));

struct ReturnPeers {
    int ends[dep_ranks];
};

__global__ void pack_routes(const __nv_bfloat16* input, const float* weights, const int32_t* slots,
                            int top_k, DispatchRow* outgoing) {
    const unsigned int packed = blockIdx.x;
    const int slot = slots[packed];
    const auto* input_row = input + (static_cast<size_t>(slot / top_k) * hidden_width);
    for (unsigned int i = threadIdx.x; i < hidden_width; i += threads)
        outgoing[packed].values[i] = input_row[i];
    if (threadIdx.x == 0)
        outgoing[packed].weight = weights[slot];
}

__global__ void gather_expert(const DispatchRow* incoming, const int32_t* slots,
                              __nv_bfloat16* input, float* weights) {
    const unsigned int row = blockIdx.x;
    const DispatchRow& packet = incoming[slots[row]];
    auto* input_row = input + (static_cast<size_t>(row) * hidden_width);
    for (unsigned int i = threadIdx.x; i < hidden_width; i += threads)
        input_row[i] = packet.values[i];
    if (threadIdx.x == 0)
        weights[row] = packet.weight;
}

__global__ void scatter_expert(const __nv_bfloat16* output, const int32_t* slots,
                               __nv_bfloat16* returns) {
    const unsigned int row = blockIdx.x;
    const auto* source = output + (static_cast<size_t>(row) * hidden_width);
    auto* destination = returns + (static_cast<size_t>(slots[row]) * hidden_width);
    for (unsigned int i = threadIdx.x; i < hidden_width; i += threads)
        destination[i] = source[i];
}

__global__ void combine_experts(const __nv_bfloat16* returns, const int32_t* slots,
                                __nv_bfloat16* output, int top_k, ReturnPeers peers) {
    const unsigned int row = blockIdx.x;
    const auto* row_slots = slots + (static_cast<size_t>(row) * top_k);
    auto* out = output + (static_cast<size_t>(row) * hidden_width);
    for (unsigned int i = threadIdx.x; i < hidden_width; i += threads) {
        float sum = 0.0F;
        int slot = 0;
        for (const int end : peers.ends) {
            float local = 0.0F;
            while (slot < top_k && row_slots[slot] < end) {
                const auto offset = static_cast<size_t>(row_slots[slot]) * hidden_width;
                local += __bfloat162float(returns[offset + i]);
                ++slot;
            }
            sum += local;
        }
        out[i] = __float2bfloat16(sum + __bfloat162float(out[i]));
    }
}

FfnStaging& staging(FfnWorkspace& workspace) {
    if (!workspace.staging)
        workspace.staging = std::make_unique<FfnStaging>();
    return *workspace.staging;
}

ExpertTile* expert_jobs(void* table, const RankRoutePlan& plan) {
    static_assert(alignof(int32_t) == alignof(ExpertTile));
    return reinterpret_cast<ExpertTile*>(static_cast<int32_t*>(table) + plan.slots.size());
}

void write_expert_jobs(ExpertTile* jobs, const RankRoutePlan& plan) {
    auto* vector_jobs = jobs;
    auto* tensor_jobs = jobs + plan.vector_jobs;
    for (int expert = 0; expert < static_cast<int>(plan.experts.size()); ++expert) {
        const auto [first, rows] = plan.experts[expert];
        const bool tensor = rows >= expert_tensor_min_rows;
        auto*& job = tensor ? tensor_jobs : vector_jobs;
        const int tile = tensor ? expert_tile_rows : 1;
        for (int row = 0; row < rows; row += tile)
            *job++ = {expert, first + row, first + rows};
    }
}

float* routing_weights(FfnWorkspace& workspace, size_t slots) {
    return reinterpret_cast<float*>(static_cast<int32_t*>(workspace.routing.data()) + slots);
}

void select_routes(const FfnRank& rank) {
    if (rank.rows == 0)
        return;
    DeviceGuard guard(rank.device);
    auto& ws = *rank.workspace;
    const auto& weights = *rank.weights;
    const auto rows = static_cast<size_t>(rank.rows);
    const size_t slots = rows * weights.top_k;
    ws.logits.reserve(rank.device, rows * weights.router.rows * sizeof(float));
    ws.routing.reserve(rank.device, slots * (sizeof(int32_t) + sizeof(float)));
    check_cuda(linear(rank.input, weights.router, ws.logits.data(), rank.rows, Scalar::bf16,
                      Scalar::fp32, rank.stream),
               "Project DeepSeek router logits");
    check_cuda(route(static_cast<const float*>(ws.logits.data()), weights.bias,
                     static_cast<int32_t*>(ws.routing.data()), routing_weights(ws, slots),
                     rank.rows, weights.router.rows, weights.top_k, gate_temperature, route_scale,
                     rank.stream),
               "Select DeepSeek routed experts");
    auto& ids = staging(ws).ids;
    const size_t bytes = slots * sizeof(int32_t);
    ids.copy(ids.reserve(bytes), ws.routing.data(), bytes, cudaMemcpyDeviceToHost, rank.stream);
}

std::span<const int32_t> read_routes(const FfnRank& rank) {
    if (rank.rows == 0)
        return {};
    DeviceGuard guard(rank.device);
    auto& ids = rank.workspace->staging->ids;
    ids.wait();
    return {static_cast<const int32_t*>(ids.data()),
            static_cast<size_t>(rank.rows) * rank.weights->top_k};
}

void prepare_packets(const FfnRank& rank, const RankRoutePlan& plan) {
    DeviceGuard guard(rank.device);
    auto& ws = *rank.workspace;
    const auto outgoing = static_cast<size_t>(plan.outgoing_rows);
    const auto incoming = static_cast<size_t>(plan.incoming_rows);
    const auto max_rows = static_cast<size_t>(std::max(rank.rows, plan.incoming_rows));
    const size_t intermediate = max_rows * rank.weights->shared.gate.rows * sizeof(__nv_bfloat16);
    const size_t index_bytes = plan.slots.size() * sizeof(int32_t);
    const auto jobs = static_cast<size_t>(plan.vector_jobs) + plan.tensor_jobs;
    const size_t metadata_bytes = index_bytes + (jobs * sizeof(ExpertTile));
    ws.indices.reserve(rank.device, metadata_bytes);
    ws.outgoing.reserve(rank.device, outgoing * sizeof(DispatchRow));
    ws.incoming.reserve(rank.device, incoming * sizeof(DispatchRow));
    ws.expert_input.reserve(rank.device, incoming * row_bytes);
    ws.expert_weights.reserve(rank.device, incoming * sizeof(float));
    ws.gate.reserve(rank.device, intermediate);
    ws.up.reserve(rank.device, intermediate);
    if (metadata_bytes != 0) {
        auto& host = staging(ws).plan;
        auto* table = host.reserve(metadata_bytes);
        std::memcpy(table, plan.slots.data(), index_bytes);
        write_expert_jobs(expert_jobs(table, plan), plan);
        host.copy(ws.indices.data(), table, metadata_bytes, cudaMemcpyHostToDevice, rank.stream);
    }
    if (outgoing != 0) {
        pack_routes<<<outgoing, threads, 0, rank.stream>>>(
            static_cast<const __nv_bfloat16*>(rank.input), routing_weights(ws, outgoing),
            static_cast<const int32_t*>(ws.indices.data()), rank.weights->top_k,
            static_cast<DispatchRow*>(ws.outgoing.data()));
        check_cuda(cudaGetLastError(), "Pack DeepSeek dispatched rows");
    }
}

void* address(DeviceBuffer& buffer, RouteRange range, size_t stride) {
    return range.rows == 0 ? nullptr
                           : static_cast<uint8_t*>(buffer.data()) + (range.first * stride);
}

void exchange_rows(const SglangDepV1& dep, SglangDepGroupV1* group,
                   const std::array<FfnRank, dep_ranks>& ranks, const RoutePlan& plan,
                   bool returning) {
    std::array<SglangDepRankExchangeV1, dep_ranks> transfers{};
    const size_t stride = returning ? row_bytes : sizeof(DispatchRow);
    for (int r = 0; r < dep_ranks; ++r) {
        auto& ws = *ranks[r].workspace;
        auto& send = returning ? ws.incoming : ws.outgoing;
        auto& receive = returning ? ws.outgoing : ws.incoming;
        transfers[r].stream = ranks[r].stream;
        for (int peer = 0; peer < dep_ranks; ++peer) {
            const RouteRange out = returning ? plan[r].receive[peer] : plan[r].send[peer];
            const RouteRange in = returning ? plan[r].send[peer] : plan[r].receive[peer];
            transfers[r].peers[peer] = {
                address(send, out, stride),
                out.rows * stride,
                address(receive, in, stride),
                in.rows * stride,
            };
        }
    }
    SglangErrorV1 error{};
    if (dep.exchange(group, transfers.data(), &error) != 0)
        throw std::runtime_error(
            std::string(returning ? "DeepSeek expert return: " : "DeepSeek expert dispatch: ") +
            error.message);
}

void run_expert(const FfnRank& rank, const ExpertWeights& expert, const void* input,
                const float* weights, void* output, int rows) {
    auto& ws = *rank.workspace;
    void* gate = ws.gate.data();
    void* up = ws.up.data();
    check_cuda(linear(input, expert.gate, gate, rows, Scalar::bf16, Scalar::bf16, rank.stream),
               "Project DeepSeek expert gate");
    check_cuda(linear(input, expert.up, up, rows, Scalar::bf16, Scalar::bf16, rank.stream),
               "Project DeepSeek expert up");
    check_cuda(swiglu(gate, up, weights, gate, rows, expert.up.rows, swiglu_limit, rank.stream),
               "Apply DeepSeek expert SwiGLU");
    check_cuda(linear(gate, expert.down, output, rows, Scalar::bf16, Scalar::bf16, rank.stream),
               "Project DeepSeek expert down");
}

void project_experts(const FfnRank& rank, const RankRoutePlan& plan, const void* input,
                     const Matrix* weights, void* output, int columns) {
    const auto* jobs = expert_jobs(rank.workspace->indices.data(), plan);
    if (plan.vector_jobs != 0)
        check_cuda(linear_experts(input, weights, output, jobs, plan.vector_jobs, columns, false,
                                  rank.stream),
                   "Project DeepSeek expert rows");
    if (plan.tensor_jobs != 0)
        check_cuda(linear_experts(input, weights, output, jobs + plan.vector_jobs, plan.tensor_jobs,
                                  columns, true, rank.stream),
                   "Project DeepSeek expert tiles");
}

void compute_experts(const FfnRank& rank, const RankRoutePlan& plan) {
    DeviceGuard guard(rank.device);
    if (rank.rows > 0)
        run_expert(rank, rank.weights->shared, rank.input, nullptr, rank.output, rank.rows);
    if (plan.incoming_rows == 0)
        return;
    auto& ws = *rank.workspace;
    const auto gather_offset = 2 * static_cast<size_t>(plan.outgoing_rows);
    const auto* slots = static_cast<const int32_t*>(ws.indices.data()) + gather_offset;
    auto* input = static_cast<__nv_bfloat16*>(ws.expert_input.data());
    auto* weights = static_cast<float*>(ws.expert_weights.data());
    const int rows = plan.incoming_rows;
    gather_expert<<<rows, threads, 0, rank.stream>>>(
        static_cast<const DispatchRow*>(ws.incoming.data()), slots, input, weights);
    check_cuda(cudaGetLastError(), "Gather DeepSeek expert inputs");
    const auto* matrices = static_cast<const Matrix*>(rank.weights->routed.data());
    const auto local = static_cast<size_t>(rank.weights->local_experts);
    const int width = rank.weights->shared.gate.rows;
    void* gate = ws.gate.data();
    void* up = ws.up.data();
    project_experts(rank, plan, input, matrices, gate, width);
    project_experts(rank, plan, input, matrices + local, up, width);
    check_cuda(swiglu(gate, up, weights, gate, rows, width, swiglu_limit, rank.stream),
               "Apply DeepSeek routed SwiGLU");
    project_experts(rank, plan, gate, matrices + (2 * local), input, hidden_width);
    scatter_expert<<<rows, threads, 0, rank.stream>>>(
        input, slots, static_cast<__nv_bfloat16*>(ws.incoming.data()));
    check_cuda(cudaGetLastError(), "Scatter DeepSeek expert outputs");
}

void sum_outputs(const FfnRank& rank, const RankRoutePlan& plan) {
    if (rank.rows == 0)
        return;
    DeviceGuard guard(rank.device);
    auto& ws = *rank.workspace;
    const auto* slots = static_cast<const int32_t*>(ws.indices.data()) + plan.outgoing_rows;
    ReturnPeers peers{};
    for (int peer = 0; peer < dep_ranks; ++peer)
        peers.ends[peer] = plan.send[peer].first + plan.send[peer].rows;
    combine_experts<<<rank.rows, threads, 0, rank.stream>>>(
        static_cast<const __nv_bfloat16*>(ws.outgoing.data()), slots,
        static_cast<__nv_bfloat16*>(rank.output), rank.weights->top_k, peers);
    check_cuda(cudaGetLastError(), "Combine DeepSeek expert outputs");
}

}

void forward_ffn(const SglangDepV1& dep, SglangDepGroupV1* group,
                 const std::array<FfnRank, dep_ranks>& ranks) {
    static_assert(dep_ranks == SGLANG_DEP_RANKS);
    const int top_k = ranks.front().weights->top_k;
    const int local_experts = ranks.front().weights->local_experts;
    for (const auto& rank : ranks) {
        if (rank.rows < 0 || rank.rows > std::numeric_limits<int>::max() / dep_ranks / top_k ||
            rank.weights->top_k != top_k || rank.weights->local_experts != local_experts)
            throw std::invalid_argument("Incompatible DeepSeek FFN rank geometry");
    }
    if (ranks.front().weights->mega != nullptr) {
        forward_megamoe(ranks);
        return;
    }
    for (const auto& rank : ranks)
        select_routes(rank);
    RankExpertIds ids;
    for (int r = 0; r < dep_ranks; ++r)
        ids[r] = read_routes(ranks[r]);
    const RoutePlan plan = plan_routes(ids, {local_experts, top_k});
    for (int r = 0; r < dep_ranks; ++r)
        prepare_packets(ranks[r], plan[r]);
    exchange_rows(dep, group, ranks, plan, false);
    for (int r = 0; r < dep_ranks; ++r)
        compute_experts(ranks[r], plan[r]);
    exchange_rows(dep, group, ranks, plan, true);
    for (int r = 0; r < dep_ranks; ++r)
        sum_outputs(ranks[r], plan[r]);
}

}
