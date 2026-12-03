#include "sglang/model_deepseek_v41/ffn/forward.h"

#include "sglang/model_deepseek_v41/detail/compact_ffn.h"
#include "sglang/model_deepseek_v41/detail/mega_gate.h"
#include "sglang/model_deepseek_v41/detail/operators.h"
#include "sglang/model_deepseek_v41/detail/small_target_gate.h"
#include "sglang/model_deepseek_v41/ffn/routing.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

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
           expert_weights.size() + gate.size() + up.size() + activation.size() +
           intermediate.size() + expert_output.size();
}

namespace {

constexpr int threads = 256;
constexpr int warp_size = 32;
constexpr int chunk_rows = 1920;
constexpr float route_scale = 1.5F;
constexpr float swiglu_limit = 10.0F;
constexpr size_t row_bytes = hidden_width * sizeof(__nv_bfloat16);
constexpr int scale_width = hidden_width / warp_size;

struct alignas(16) DispatchRow {
    uint4 values[hidden_width / sizeof(uint4)];
    uint4 scales[scale_width / sizeof(uint4)];
    float weight;
    unsigned padding[3];
};

using PackedRows = PackedFfnRows;

struct Activation {
    const __nv_bfloat16* gate;
    const __nv_bfloat16* up;
    const float* weights;
};

struct RowIndex {
    int row;
    int element;
};

__device__ float swiglu_value(Activation activation, RowIndex index) {
    const float gate = fminf(__bfloat162float(activation.gate[index.element]), swiglu_limit);
    const float up =
        fminf(fmaxf(__bfloat162float(activation.up[index.element]), -swiglu_limit), swiglu_limit);
    const float denominator = 1.0F + __expf(-gate);
    float inverse{};
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(denominator));
    const float weight = activation.weights == nullptr ? 1.0F : activation.weights[index.row];
    return __fmul_rn(__fmul_rn(__fmul_rn(gate, inverse), up), weight);
}

template <bool SwiGlu, bool Bounded>
__global__ void quantize_rows(Activation activation, PackedRows packed, int width,
                              const int32_t* active_rows) {
    const auto row = static_cast<int>(blockIdx.x);
    if constexpr (Bounded) {
        if (row >= *active_rows)
            return;
    }
    const auto col = static_cast<int>((blockIdx.y * blockDim.x) + threadIdx.x);
    const int index = (row * width) + col;
    const float value =
        SwiGlu ? swiglu_value(activation, {row, index}) : __bfloat162float(activation.gate[index]);
    float maximum = fabsf(value);
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, offset));
    }
    unsigned exponent{};
    if constexpr (SwiGlu) {
        exponent = max(113U, (__float_as_uint(maximum) + 0x1fffffU) >> 23) - 8U;
    } else {
        const unsigned bits = __float_as_uint(__fdiv_rn(fmaxf(maximum, 1.0e-4F), 448.F));
        const unsigned rounded = (bits >> 23) + static_cast<unsigned>((bits & 0x7fffffU) != 0);
        exponent = min(254U, max(1U, rounded));
    }
    const float inverse = __uint_as_float((254U - exponent) << 23);
    packed.values[index] = __nv_cvt_float_to_fp8(value * inverse, __NV_SATFINITE, __NV_E4M3);
    if (threadIdx.x % warp_size == 0) {
        packed.scales[index / warp_size] = static_cast<uint8_t>(exponent);
    }
}

__global__ void pack_routes(ExpertFp8Input input, const float* weights, const int32_t* slots,
                            int top_k, DispatchRow* outgoing) {
    const unsigned packed = blockIdx.x;
    const int slot = slots[packed];
    const int row = slot / top_k;
    auto& packet = outgoing[packed];
    const auto* values =
        reinterpret_cast<const uint4*>(input.values + (static_cast<size_t>(row) * hidden_width));
    for (unsigned i = threadIdx.x; i < hidden_width / sizeof(uint4); i += blockDim.x) {
        packet.values[i] = values[i];
    }
    if (threadIdx.x < scale_width / sizeof(uint4)) {
        const auto* scales =
            reinterpret_cast<const uint4*>(input.scales + (static_cast<size_t>(row) * scale_width));
        packet.scales[threadIdx.x] = scales[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        packet.weight = weights[slot];
        packet.padding[0] = packet.padding[1] = packet.padding[2] = 0U;
    }
}

__global__ void gather_expert(const DispatchRow* incoming, const int32_t* slots, PackedRows input,
                              float* weights) {
    const auto row = static_cast<int>(blockIdx.x);
    const auto& packet = incoming[slots[row]];
    auto* values =
        reinterpret_cast<uint4*>(input.values + (static_cast<size_t>(row) * hidden_width));
    for (unsigned i = threadIdx.x; i < hidden_width / sizeof(uint4); i += blockDim.x) {
        values[i] = packet.values[i];
    }
    if (threadIdx.x < scale_width / sizeof(uint4)) {
        auto* scales =
            reinterpret_cast<uint4*>(input.scales + (static_cast<size_t>(row) * scale_width));
        scales[threadIdx.x] = packet.scales[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        weights[row] = packet.weight;
    }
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
                                __nv_bfloat16* output, int top_k) {
    const unsigned int row = blockIdx.x;
    const auto* row_slots = slots + (static_cast<size_t>(row) * top_k);
    auto* out = output + (static_cast<size_t>(row) * hidden_width);
    for (unsigned int i = threadIdx.x; i < hidden_width; i += threads) {
        float sum = __bfloat162float(out[i]);
        for (int slot = 0; slot < top_k; ++slot) {
            const auto offset = static_cast<size_t>(row_slots[slot]) * hidden_width;
            sum += __bfloat162float(returns[offset + i]);
        }
        out[i] = __float2bfloat16(sum);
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
    for (int expert = 0; expert < static_cast<int>(plan.experts.size()); ++expert) {
        const auto [first, rows] = plan.experts[expert];
        for (int row = 0; row < rows; row += expert_tile_rows) {
            *jobs++ = {expert, first + row, first + rows};
        }
    }
}

float* routing_weights(FfnWorkspace& workspace, size_t slots) {
    return reinterpret_cast<float*>(static_cast<int32_t*>(workspace.routing.data()) + slots);
}

size_t packed_bytes(size_t rows, size_t width) {
    return rows * (width + (width / warp_size));
}

PackedRows packed_rows(DeviceBuffer& buffer, size_t rows, int width) {
    auto* base = static_cast<uint8_t*>(buffer.data());
    return {base, base + (rows * width)};
}

ExpertFp8Input projection_input(PackedRows rows, int width) {
    return {rows.values, rows.scales, width};
}

template <bool SwiGlu = false>
void quantize(const FfnRank& rank, Activation activation, PackedRows packed, int width, int rows,
              const int32_t* active_rows = nullptr) {
    constexpr int block = 128;
    const dim3 grid(rows, width / block);
    if (active_rows == nullptr) {
        quantize_rows<SwiGlu, false>
            <<<grid, block, 0, rank.stream>>>(activation, packed, width, nullptr);
    } else {
        quantize_rows<SwiGlu, true>
            <<<grid, block, 0, rank.stream>>>(activation, packed, width, active_rows);
    }
    check_cuda(cudaGetLastError(), "Quantize DeepSeek expert activations");
}

void select_routes(const FfnRank& rank) {
    if (rank.rows == 0)
        return;
    DeviceGuard guard(rank.device);
    auto& ws = *rank.workspace;
    const auto& weights = *rank.weights;
    const auto rows = static_cast<size_t>(rank.rows);
    const size_t slots = rows * weights.top_k;
    ws.routing.reserve(rank.device, slots * (sizeof(int32_t) + sizeof(float)));
    launch_ffn_gate(rank, {static_cast<int32_t*>(ws.routing.data()), routing_weights(ws, slots)});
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

void prepare_packets(const FfnRank& rank, const RankRoutePlan& plan, const float* weights) {
    DeviceGuard guard(rank.device);
    auto& ws = *rank.workspace;
    const auto outgoing = static_cast<size_t>(plan.outgoing_rows);
    const auto incoming = static_cast<size_t>(plan.incoming_rows);
    constexpr size_t capacity_granularity = 512;
    const size_t incoming_capacity =
        incoming > chunk_rows
            ? ((incoming + capacity_granularity - 1) / capacity_granularity) * capacity_granularity
            : incoming;
    const size_t max_rows = std::max(static_cast<size_t>(rank.rows), incoming_capacity);
    const int width = rank.weights->shared.gate.rows;
    const size_t intermediate = max_rows * width * sizeof(__nv_bfloat16);
    const size_t index_bytes = plan.slots.size() * sizeof(int32_t);
    const size_t metadata_bytes = index_bytes + (plan.tensor_jobs * sizeof(ExpertTile));
    ws.indices.reserve(rank.device, metadata_bytes);
    ws.outgoing.reserve(rank.device, outgoing * row_bytes);
    ws.incoming.reserve(rank.device, incoming_capacity * row_bytes);
    ws.activation.reserve(rank.device, packed_bytes(max_rows, hidden_width));
    ws.intermediate.reserve(rank.device, packed_bytes(max_rows, width));
    ws.expert_output.reserve(rank.device, incoming_capacity * row_bytes);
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
        const auto packed = packed_rows(ws.activation, rank.rows, hidden_width);
        quantize(rank, {static_cast<const __nv_bfloat16*>(rank.input), nullptr, nullptr}, packed,
                 hidden_width, rank.rows);
        pack_routes<<<outgoing, threads, 0, rank.stream>>>(
            projection_input(packed, hidden_width), weights,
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

struct Projection {
    Matrix matrix;
    const Matrix* matrices;
    ExpertFp8Jobs jobs;
};

void project(const FfnRank& rank, ExpertFp8Input input, const Projection& projection,
             void* output) {
    check_cuda(rank.ops->linear_expert_mxfp8(input, projection.matrix, projection.matrices, output,
                                             projection.jobs, rank.stream),
               "Project DeepSeek expert activations");
}

void run_expert(const FfnRank& rank, const ExpertWeights& expert, ExpertFp8Input tokens) {
    auto& ws = *rank.workspace;
    const int width = expert.gate.rows;
    const int rows = rank.rows;
    const auto packed = packed_rows(ws.intermediate, rows, width);
    project(rank, tokens, {expert.gate, nullptr, {nullptr, rows, width}}, ws.gate.data());
    project(rank, tokens, {expert.up, nullptr, {nullptr, rows, width}}, ws.up.data());
    const Activation activation{
        static_cast<const __nv_bfloat16*>(ws.gate.data()),
        static_cast<const __nv_bfloat16*>(ws.up.data()),
        nullptr,
    };
    quantize<true>(rank, activation, packed, width, rows);
    project(rank, projection_input(packed, width),
            {expert.down, nullptr, {nullptr, rows, hidden_width}}, rank.output);
}

void compute_experts(const FfnRank& rank, const RankRoutePlan& plan) {
    DeviceGuard guard(rank.device);
    auto& ws = *rank.workspace;
    if (rank.rows > 0) {
        run_shared_ffn(rank, projection_input(packed_rows(ws.activation, rank.rows, hidden_width),
                                              hidden_width));
    }
    if (plan.incoming_rows == 0) {
        return;
    }
    const auto gather_offset = 2 * static_cast<size_t>(plan.outgoing_rows);
    const auto* slots = static_cast<const int32_t*>(ws.indices.data()) + gather_offset;
    const int rows = plan.incoming_rows;
    const auto input = packed_rows(ws.activation, rows, hidden_width);
    auto* weights = static_cast<float*>(ws.expert_weights.data());
    gather_expert<<<rows, threads, 0, rank.stream>>>(
        static_cast<const DispatchRow*>(ws.incoming.data()), slots, input, weights);
    check_cuda(cudaGetLastError(), "Gather DeepSeek expert inputs");
    auto* output = static_cast<__nv_bfloat16*>(ws.expert_output.data());
    run_routed_ffn(rank, {
                             projection_input(input, hidden_width),
                             weights,
                             output,
                             expert_jobs(ws.indices.data(), plan),
                             rows,
                             plan.tensor_jobs,
                             nullptr,
                             nullptr,
                         });
    scatter_expert<<<rows, threads, 0, rank.stream>>>(
        output, slots, static_cast<__nv_bfloat16*>(ws.incoming.data()));
    check_cuda(cudaGetLastError(), "Scatter DeepSeek expert outputs");
}

void sum_outputs(const FfnRank& rank, const RankRoutePlan& plan) {
    if (rank.rows == 0)
        return;
    DeviceGuard guard(rank.device);
    auto& ws = *rank.workspace;
    const auto* slots = static_cast<const int32_t*>(ws.indices.data()) + plan.outgoing_rows;
    combine_experts<<<rank.rows, threads, 0, rank.stream>>>(
        static_cast<const __nv_bfloat16*>(ws.outgoing.data()), slots,
        static_cast<__nv_bfloat16*>(rank.output), rank.weights->top_k);
    check_cuda(cudaGetLastError(), "Combine DeepSeek expert outputs");
}

void forward_chunk(const SglangDepV1& dep, SglangDepGroupV1* group,
                   const std::array<FfnRank, dep_ranks>& ranks, const RankExpertIds& ids,
                   const std::array<const float*, dep_ranks>& weights) {
    const auto& geometry = *ranks.front().weights;
    const RoutePlan plan = plan_routes(ids, {geometry.local_experts, geometry.top_k});
    for (int r = 0; r < dep_ranks; ++r) {
        prepare_packets(ranks[r], plan[r], weights[r]);
    }
    exchange_rows(dep, group, ranks, plan, false);
    for (int r = 0; r < dep_ranks; ++r) {
        compute_experts(ranks[r], plan[r]);
    }
    exchange_rows(dep, group, ranks, plan, true);
    for (int r = 0; r < dep_ranks; ++r) {
        sum_outputs(ranks[r], plan[r]);
    }
}
}

size_t ffn_workspace_upper_bound(const FfnWeights& weights, int32_t rows) {
    const auto count = static_cast<size_t>(rows);
    const auto outbound = std::min(count, static_cast<size_t>(chunk_rows)) * weights.top_k;
    const auto incoming = outbound * dep_ranks;
    constexpr size_t granularity = 512;
    const auto storage_rows = ((incoming + granularity - 1) / granularity) * granularity;
    const auto width = static_cast<size_t>(weights.shared.gate.rows);
    const auto jobs = (incoming / expert_tile_rows) + weights.local_experts;
    constexpr size_t max_router_splits = 8;
    const size_t router = count * weights.router.rows * max_router_splits * sizeof(float);
    const size_t route = count * weights.top_k * (sizeof(int32_t) + sizeof(float));
    const size_t indices =
        (((2 * outbound) + incoming) * sizeof(int32_t)) + (jobs * sizeof(ExpertTile));
    const size_t packets = (outbound + (2 * storage_rows)) * row_bytes;
    const size_t row_intermediates = sizeof(float) + (2 * width * sizeof(__nv_bfloat16));
    const size_t intermediates = storage_rows * row_intermediates;
    return std::max(router, small_target_gate::scratch_bytes(16)) + route + indices + packets +
           intermediates + packed_bytes(storage_rows, hidden_width) +
           packed_bytes(storage_rows, width);
}

void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes) {
    auto& ws = *rank.workspace;
    const auto& weights = *rank.weights;
    if (weights.router.rows == 384 && rank.rows <= 16) {
        ws.logits.reserve(rank.device, small_target_gate::scratch_bytes(rank.rows));
        check_cuda(small_target_gate::launch({rank.input, weights.router.data}, weights.bias,
                                             weights.image_bias, rank.image_mask,
                                             static_cast<float*>(ws.logits.data()), routes.ids,
                                             routes.weights, rank.rows, route_scale, rank.stream),
                   "Select small-wave DeepSeek target experts");
    } else if (rank.rows == 1) {
        ws.logits.reserve(rank.device, static_cast<size_t>(weights.router.rows) * sizeof(float));
        auto* logits = static_cast<float*>(ws.logits.data());
        check_cuda(rank.ops->linear_bf16(rank.input, weights.router, logits, rank.rows,
                                         Scalar::fp32, rank.stream),
                   "Project single-row DSpark routing scores");
        check_cuda(rank.ops->route(logits, weights.bias, routes.ids, routes.weights, rank.rows,
                                   weights.router.rows, weights.top_k, 1.0F, route_scale,
                                   rank.stream),
                   "Select single-row DSpark experts");
    } else {
        const MegaGateInput input{
            rank.input, weights.router.data, weights.bias, weights.image_bias, rank.image_mask,
            rank.rows,  weights.router.rows, rank.device,  rank.stream,
        };
        launch_mega_gate(input, {routes.ids, routes.weights}, ws.logits);
    }
}

void pack_ffn_input(const FfnRank& rank, PackedRows packed) {
    const Activation activation{static_cast<const __nv_bfloat16*>(rank.input), nullptr, nullptr};
    quantize(rank, activation, packed, hidden_width, rank.rows);
}

void run_shared_ffn(const FfnRank& rank, ExpertFp8Input input) {
    run_expert(rank, rank.weights->shared, input);
}

void run_routed_ffn(const FfnRank& rank, const RoutedFfnBatch& batch) {
    auto& ws = *rank.workspace;
    const int width = rank.weights->shared.gate.rows;
    const auto local = static_cast<size_t>(rank.weights->local_experts);
    const auto* matrices = static_cast<const Matrix*>(rank.weights->routed.data());
    const auto* maps = static_cast<const RoutedTensorMap*>(rank.weights->routed_maps.data());
    constexpr int minimum_tma_jobs = 13;
    constexpr int minimum_bounded_tma_rows = 48;
    constexpr int maximum_small_target_slots = 144;
    const bool small_target = local == 96 && batch.rows <= maximum_small_target_slots;
    const bool bounded_tma = rank.rows >= minimum_bounded_tma_rows || small_target;
    const bool use_tma =
        maps != nullptr &&
        (batch.active_jobs == nullptr ? batch.max_jobs >= minimum_tma_jobs : bounded_tma);
    const auto packed = packed_rows(ws.intermediate, batch.rows, width);
    const auto project_batch = [&](ExpertFp8Input input, size_t offset, void* output, int columns) {
        const ExpertFp8Jobs jobs{batch.jobs, batch.max_jobs, columns};
        const auto* bank = matrices + offset;
        if (use_tma) {
            check_cuda(rank.ops->linear_expert_mxfp8_tma(input, {bank, maps + offset}, output, jobs,
                                                         batch.active_jobs, rank.stream),
                       "Project DeepSeek routed expert activations with TMA");
        } else if (batch.active_jobs == nullptr) {
            project(rank, input, {{}, bank, jobs}, output);
        } else {
            check_cuda(rank.ops->linear_expert_mxfp8_bounded(input, bank, output, jobs,
                                                             batch.active_jobs, rank.stream),
                       "Project compact DeepSeek expert activations");
        }
    };
    project_batch(batch.input, 0, ws.gate.data(), width);
    project_batch(batch.input, local, ws.up.data(), width);
    const Activation activation{
        static_cast<const __nv_bfloat16*>(ws.gate.data()),
        static_cast<const __nv_bfloat16*>(ws.up.data()),
        batch.weights,
    };
    quantize<true>(rank, activation, packed, width, batch.rows, batch.active_rows);
    project_batch(projection_input(packed, width), 2 * local, batch.output, hidden_width);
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
    if (try_compact_ffn(ranks.front().workspace->compact, ranks))
        return;
    int max_rows = 0;
    for (const auto& rank : ranks) {
        max_rows = std::max(max_rows, rank.rows);
        select_routes(rank);
    }
    RankExpertIds ids;
    for (int r = 0; r < dep_ranks; ++r) {
        ids[r] = read_routes(ranks[r]);
    }
    for (int begin = 0; begin < max_rows; begin += chunk_rows) {
        auto chunk = ranks;
        RankExpertIds slice;
        std::array<const float*, dep_ranks> weights{};
        for (int r = 0; r < dep_ranks; ++r) {
            const int rows = std::clamp(ranks[r].rows - begin, 0, chunk_rows);
            chunk[r].rows = rows;
            if (rows != 0) {
                const auto offset = static_cast<size_t>(begin) * hidden_width;
                const auto slot = static_cast<size_t>(begin) * top_k;
                chunk[r].input = static_cast<const __nv_bfloat16*>(ranks[r].input) + offset;
                chunk[r].output = static_cast<__nv_bfloat16*>(ranks[r].output) + offset;
                slice[r] = ids[r].subspan(slot, static_cast<size_t>(rows) * top_k);
                weights[r] = routing_weights(*ranks[r].workspace, ids[r].size()) + slot;
            }
        }
        forward_chunk(dep, group, chunk, slice, weights);
    }
}
}
