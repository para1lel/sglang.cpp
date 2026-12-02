#include "sglang/model_deepseek_v41/detail/compact_ffn.h"
#include "sglang/model_deepseek_v41/detail/operators.h"

#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace sglang::deepseek_v41 {
namespace {

constexpr int max_rows = 24;
constexpr int max_top_k = 6;
constexpr int max_slots = dep_ranks * max_rows * max_top_k;
constexpr int max_experts = 96;
constexpr int max_jobs = max_experts + ((max_slots - max_experts) / expert_tile_rows);
constexpr int scale_width = hidden_width / 32;
constexpr int threads = 128;
constexpr int pull_threads = 256;
constexpr int return_values = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr int return_columns = hidden_width / return_values / threads;
static_assert(hidden_width % (return_values * threads) == 0);

struct Geometry {
    int starts[dep_ranks + 1];
    int experts;
    int top_k;
};

struct Plan {
    int rows;
    int tiles;
    int sources[max_slots];
    int inverse[max_slots];
    ExpertTile jobs[max_jobs];
};

struct PeerBuffer {
    int32_t ids[max_rows * max_top_k];
    float weights[max_rows * max_top_k];
    alignas(16) uint8_t values[max_rows * hidden_width];
    alignas(16) uint8_t scales[max_rows * scale_width];
    Plan plan;
    alignas(16) __nv_bfloat16 output[max_slots * hidden_width];
};

struct PeerBuffers {
    PeerBuffer* ranks[dep_ranks];
};

struct Events {
    cudaEvent_t ready{};
    cudaEvent_t computed{};
    cudaEvent_t complete{};
};

struct Mapping {
    CUdeviceptr address{};
    size_t bytes{};
    CUmemGenericAllocationHandle allocation{};
    bool allocated{};
    bool mapped{};

    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    Mapping(Mapping&&) = delete;
    Mapping& operator=(Mapping&&) = delete;

    ~Mapping() {
        if (mapped) {
            cuMemUnmap(address, bytes);
        }
        if (address != 0) {
            cuMemAddressFree(address, bytes);
        }
        if (allocated) {
            cuMemRelease(allocation);
        }
    }

    bool initialize(int device, const std::array<CUmemAccessDesc, dep_ranks>& access) {
        CUmemAllocationProp properties{};
        properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        properties.location.id = device;
        size_t granularity{};
        if (cuMemGetAllocationGranularity(&granularity, &properties,
                                          CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
            return false;
        }
        bytes = ((sizeof(PeerBuffer) + granularity - 1) / granularity) * granularity;
        if (cuMemCreate(&allocation, bytes, &properties, 0) != CUDA_SUCCESS) {
            return false;
        }
        allocated = true;
        if (cuMemAddressReserve(&address, bytes, 0, 0, 0) != CUDA_SUCCESS ||
            cuMemMap(address, bytes, 0, allocation, 0) != CUDA_SUCCESS) {
            return false;
        }
        mapped = true;
        return cuMemSetAccess(address, bytes, access.data(), access.size()) == CUDA_SUCCESS;
    }
};

bool supports_peers(const std::array<int, dep_ranks>& devices) {
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const int device = devices[rank];
        int vmm{};
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, device) != cudaSuccess || properties.major != 10 ||
            properties.minor != 0 ||
            cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                 device) != CUDA_SUCCESS ||
            vmm == 0) {
            return false;
        }
        for (int owner = 0; owner < dep_ranks; ++owner) {
            if (rank == owner) {
                continue;
            }
            const int peer = devices[owner];
            int access{};
            int native_atomics{};
            if (device == peer || cudaDeviceCanAccessPeer(&access, device, peer) != cudaSuccess ||
                access == 0 ||
                cudaDeviceGetP2PAttribute(&native_atomics, cudaDevP2PAttrNativeAtomicSupported,
                                          device, peer) != cudaSuccess ||
                native_atomics == 0) {
                return false;
            }
        }
    }
    return true;
}

__device__ int slot_source(const Geometry& geometry, int slot) {
    int rank = 0;
    while (slot >= geometry.starts[rank + 1]) {
        ++rank;
    }
    return rank;
}

__global__ void plan_routes(PeerBuffers buffers, Geometry geometry, int owner) {
    __shared__ int ids[max_slots];
    __shared__ int expert_start[max_experts];
    __shared__ int tile_start[max_experts];
    const auto lane = static_cast<int>(threadIdx.x);
    const int total = geometry.starts[dep_ranks];
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const int first = geometry.starts[rank];
        for (int slot = first + lane; slot < geometry.starts[rank + 1]; slot += threads) {
            ids[slot] = buffers.ranks[rank]->ids[slot - first];
        }
    }
    __syncthreads();
    const int expert = (owner * geometry.experts) + lane;
    int count = 0;
    if (lane < geometry.experts) {
        for (int slot = 0; slot < total; ++slot) {
            count += static_cast<int>(ids[slot] == expert);
        }
        expert_start[lane] = count;
    }
    __syncthreads();
    auto& plan = buffers.ranks[owner]->plan;
    if (lane == 0) {
        int rows = 0;
        int jobs = 0;
        for (int e = 0; e < geometry.experts; ++e) {
            const int length = expert_start[e];
            expert_start[e] = rows;
            tile_start[e] = jobs;
            rows += length;
            jobs += (length + expert_tile_rows - 1) / expert_tile_rows;
        }
        plan.rows = rows;
        plan.tiles = jobs;
    }
    __syncthreads();
    if (count == 0) {
        return;
    }
    const int first = expert_start[lane];
    const int end = first + count;
    auto* job = plan.jobs + tile_start[lane];
    for (int row = first; row < end; row += expert_tile_rows) {
        *job++ = {lane, row, end};
    }
    int row = first;
    for (int slot = 0; slot < total; ++slot) {
        if (ids[slot] == expert) {
            plan.sources[row] = slot;
            plan.inverse[slot] = row++;
        }
    }
}

struct GatherRows {
    PackedFfnRows packed;
    float* weights;
};

__global__ void pull_rows(PeerBuffers buffers, Geometry geometry, const Plan* plan,
                          GatherRows gather) {
    const auto row = static_cast<int>(blockIdx.x);
    if (row >= plan->rows) {
        return;
    }
    const int slot = plan->sources[row];
    const int source = slot_source(geometry, slot);
    const auto& peer = *buffers.ranks[source];
    const int index = slot - geometry.starts[source];
    const auto token = static_cast<size_t>(index / geometry.top_k);
    const auto destination = static_cast<size_t>(row);
    const auto* from = reinterpret_cast<const uint4*>(peer.values + (token * hidden_width));
    auto* to = reinterpret_cast<uint4*>(gather.packed.values + (destination * hidden_width));
    for (unsigned i = threadIdx.x; i < hidden_width / sizeof(uint4); i += blockDim.x) {
        to[i] = from[i];
    }
    if (threadIdx.x < scale_width / sizeof(uint4)) {
        const auto* scales = reinterpret_cast<const uint4*>(peer.scales + (token * scale_width));
        auto* packed = reinterpret_cast<uint4*>(gather.packed.scales + (destination * scale_width));
        packed[threadIdx.x] = scales[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        gather.weights[row] = peer.weights[index];
    }
}

union ReturnVector {
    uint4 bits;
    __nv_bfloat16 values[return_values];
};

__global__ void combine_returns(PeerBuffers buffers, Geometry geometry, int source,
                                __nv_bfloat16* output) {
    const auto row = static_cast<int>(blockIdx.y);
    const auto column = (blockIdx.x * threads) + threadIdx.x;
    auto* vector = reinterpret_cast<uint4*>(output + (static_cast<size_t>(row) * hidden_width));
    ReturnVector result{};
    result.bits = vector[column];
    float sum[return_values];
#pragma unroll
    for (int i = 0; i < return_values; ++i) {
        sum[i] = __bfloat162float(result.values[i]);
    }
    const int first = row * geometry.top_k;
    const int global = geometry.starts[source] + first;
    for (int i = 0; i < geometry.top_k; ++i) {
        const int owner = buffers.ranks[source]->ids[first + i] / geometry.experts;
        const auto& peer = *buffers.ranks[owner];
        const auto returned = static_cast<size_t>(peer.plan.inverse[global + i]);
        const auto* remote =
            reinterpret_cast<const uint4*>(peer.output + (returned * hidden_width));
        ReturnVector value{};
        value.bits = remote[column];
#pragma unroll
        for (int j = 0; j < return_values; ++j) {
            sum[j] += __bfloat162float(value.values[j]);
        }
    }
#pragma unroll
    for (int i = 0; i < return_values; ++i) {
        result.values[i] = __float2bfloat16(sum[i]);
    }
    vector[column] = result.bits;
}

void reserve_scratch(const FfnRank& rank, size_t slots) {
    auto& workspace = *rank.workspace;
    const int width = rank.weights->shared.gate.rows;
    workspace.activation.reserve(rank.device, slots * (hidden_width + scale_width));
    workspace.intermediate.reserve(rank.device, slots * (width + (width / 32)));
    const auto intermediate = slots * width * sizeof(__nv_bfloat16);
    workspace.gate.reserve(rank.device, intermediate);
    workspace.up.reserve(rank.device, intermediate);
    workspace.expert_weights.reserve(rank.device, slots * sizeof(float));
}

void launch_experts(const FfnRank& rank, PeerBuffers buffers, Geometry geometry, int owner) {
    const int rows = geometry.starts[dep_ranks];
    const int one_tile = std::min(rows, geometry.experts);
    const int job_limit = one_tile + ((rows - one_tile) / expert_tile_rows);
    auto& ws = *rank.workspace;
    auto& buffer = *buffers.ranks[owner];
    auto* values = static_cast<uint8_t*>(ws.activation.data());
    GatherRows gather{
        {values, values + (static_cast<size_t>(rows) * hidden_width)},
        static_cast<float*>(ws.expert_weights.data()),
    };
    plan_routes<<<1, threads, 0, rank.stream>>>(buffers, geometry, owner);
    check_cuda(cudaGetLastError(), "Plan compact DeepSeek expert routes");
    pull_rows<<<rows, pull_threads, 0, rank.stream>>>(buffers, geometry, &buffer.plan, gather);
    check_cuda(cudaGetLastError(), "Pull compact DeepSeek expert inputs");
    const RoutedFfnBatch batch{
        {gather.packed.values, gather.packed.scales, hidden_width},
        gather.weights,
        buffer.output,
        buffer.plan.jobs,
        rows,
        job_limit,
        &buffer.plan.rows,
        &buffer.plan.tiles,
    };
    run_routed_ffn(rank, batch);
}

void record(cudaEvent_t event, cudaStream_t stream) {
    check_cuda(cudaEventRecord(event, stream), "Record compact DeepSeek FFN dependency");
}

void wait(cudaStream_t stream, cudaEvent_t event) {
    check_cuda(cudaStreamWaitEvent(stream, event, 0), "Wait for compact DeepSeek FFN dependency");
}

}

class CompactFfn {
  public:
    CompactFfn(std::array<int, dep_ranks> devices, std::array<cudaStream_t, dep_ranks> streams)
        : devices_(devices), streams_(streams) {
    }

    CompactFfn(const CompactFfn&) = delete;
    CompactFfn& operator=(const CompactFfn&) = delete;
    CompactFfn(CompactFfn&&) = delete;
    CompactFfn& operator=(CompactFfn&&) = delete;

    ~CompactFfn() {
        int original{};
        const bool restore = cudaGetDevice(&original) == cudaSuccess;
        for (int rank = 0; rank < dep_ranks; ++rank) {
            if (cudaSetDevice(devices_[rank]) == cudaSuccess && submitted_) {
                cudaStreamSynchronize(streams_[rank]);
            }
        }
        for (int rank = 0; rank < dep_ranks; ++rank) {
            if (cudaSetDevice(devices_[rank]) == cudaSuccess) {
                const auto& events = events_[rank];
                for (auto* const event : {events.ready, events.computed, events.complete}) {
                    if (event != nullptr) {
                        cudaEventDestroy(event);
                    }
                }
            }
        }
        if (restore) {
            cudaSetDevice(original);
        }
    }

    bool initialize() {
        std::array<CUmemAccessDesc, dep_ranks> access{};
        for (int rank = 0; rank < dep_ranks; ++rank) {
            access[rank].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access[rank].location.id = devices_[rank];
            access[rank].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        for (int rank = 0; rank < dep_ranks; ++rank) {
            const DeviceGuard device(devices_[rank]);
            auto& mapping = mappings_[rank];
            auto& events = events_[rank];
            if (!mapping.initialize(devices_[rank], access) ||
                cudaEventCreateWithFlags(&events.ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&events.computed, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&events.complete, cudaEventDisableTiming) != cudaSuccess) {
                return false;
            }
            buffers_.ranks[rank] = reinterpret_cast<PeerBuffer*>(mapping.address);
        }
        return true;
    }

    size_t bytes() const noexcept {
        size_t bytes = 0;
        for (const auto& mapping : mappings_) {
            bytes += mapping.bytes;
        }
        return bytes;
    }

    bool forward(const std::array<FfnRank, dep_ranks>& ranks) {
        Geometry geometry{};
        geometry.experts = ranks.front().weights->local_experts;
        geometry.top_k = ranks.front().weights->top_k;
        if ((geometry.experts != 96 || geometry.top_k != 6) &&
            (geometry.experts != 32 || geometry.top_k != 3)) {
            return false;
        }
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& rank = ranks[i];
            if (rank.rows > max_rows || rank.device != devices_[i] || rank.stream != streams_[i]) {
                return false;
            }
            geometry.starts[i + 1] = geometry.starts[i] + (rank.rows * geometry.top_k);
        }
        const int slots = geometry.starts[dep_ranks];
        if (slots == 0) {
            return true;
        }
        const bool previous = submitted_;
        submitted_ = true;
        for (int i = 0; i < dep_ranks; ++i) {
            submit_input(i, ranks[i], static_cast<size_t>(slots), previous);
        }
        for (int i = 0; i < dep_ranks; ++i) {
            submit_experts(ranks, geometry, i);
        }
        for (int i = 0; i < dep_ranks; ++i) {
            submit_returns(ranks[i], geometry, i);
        }
        return true;
    }

  private:
    void submit_input(int owner, const FfnRank& rank, size_t slots, bool previous) {
        const DeviceGuard device(rank.device);
        reserve_scratch(rank, slots);
        if (previous) {
            for (int peer = 0; peer < dep_ranks; ++peer) {
                if (owner != peer) {
                    wait(rank.stream, events_[peer].complete);
                }
            }
        }
        auto& buffer = *buffers_.ranks[owner];
        if (rank.rows > 0) {
            launch_ffn_gate(rank, {buffer.ids, buffer.weights});
            pack_ffn_input(rank, {buffer.values, buffer.scales});
        }
        record(events_[owner].ready, rank.stream);
    }

    void submit_experts(const std::array<FfnRank, dep_ranks>& ranks, Geometry geometry, int owner) {
        const auto& rank = ranks[owner];
        const DeviceGuard device(rank.device);
        const auto& buffer = *buffers_.ranks[owner];
        if (rank.rows > 0) {
            run_shared_ffn(rank, {buffer.values, buffer.scales, hidden_width});
        }
        for (int peer = 0; peer < dep_ranks; ++peer) {
            if (owner != peer && ranks[peer].rows > 0) {
                wait(rank.stream, events_[peer].ready);
            }
        }
        launch_experts(rank, buffers_, geometry, owner);
        record(events_[owner].computed, rank.stream);
    }

    void submit_returns(const FfnRank& rank, Geometry geometry, int owner) {
        const DeviceGuard device(rank.device);
        if (rank.rows > 0) {
            for (int peer = 0; peer < dep_ranks; ++peer) {
                if (owner != peer) {
                    wait(rank.stream, events_[peer].computed);
                }
            }
            combine_returns<<<dim3(return_columns, rank.rows), threads, 0, rank.stream>>>(
                buffers_, geometry, owner, static_cast<__nv_bfloat16*>(rank.output));
            check_cuda(cudaGetLastError(), "Combine compact DeepSeek expert returns");
        }
        record(events_[owner].complete, rank.stream);
    }

    std::array<int, dep_ranks> devices_;
    std::array<cudaStream_t, dep_ranks> streams_;
    std::array<Mapping, dep_ranks> mappings_{};
    std::array<Events, dep_ranks> events_{};
    PeerBuffers buffers_{};
    bool submitted_{};
};

void CompactFfnDeleter::operator()(CompactFfn* state) const noexcept {
    delete state;
}

CompactFfnOwner create_compact_ffn(const std::array<int, dep_ranks>& devices,
                                   const std::array<cudaStream_t, dep_ranks>& streams) {
    if (!supports_peers(devices)) {
        return {};
    }
    CompactFfnOwner state(new CompactFfn(devices, streams));
    if (!state->initialize()) {
        return {};
    }
    return state;
}

size_t compact_ffn_bytes(const CompactFfn* state) noexcept {
    return state == nullptr ? 0 : state->bytes();
}

bool try_compact_ffn(CompactFfn* state, const std::array<FfnRank, dep_ranks>& ranks) {
    return state != nullptr && state->forward(ranks);
}

}
