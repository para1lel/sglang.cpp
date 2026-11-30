#include "sglang/parallel/detail/mnnvl_workspace.h"

#include "sglang/parallel/detail/cuda_error.h"
#include "sglang/text/quantization/rms_quantize.cuh"

#include <cuda.h>
#include <cuda/atomic>

#include <array>
#include <cstdint>
#include <type_traits>

namespace sglang::decoder::parallel {
namespace {

using Bf16 = __nv_bfloat16;

constexpr int kTwoshotThreads = 128;
constexpr std::uint32_t kLamportSentinel = 0x80000000U;
constexpr int kBf16PerPack = sizeof(uint4) / kElementSize;
constexpr unsigned kRowBytes = kTokenDim * kElementSize;
constexpr int packs_per_row = kTokenDim / kBf16PerPack;
constexpr int kTwoshotBlocksPerRow = packs_per_row / kTwoshotThreads;
constexpr int kTwoshotGrid = kTwoshotRows * kTwoshotBlocksPerRow;
static_assert(kTwoshotRows % kRanks == 0 && packs_per_row % kTwoshotThreads == 0);

template <int Stages> struct LamportBuffer {
    LamportState* state;
    uint4 layout;
    uint2 dirty_bytes;

    __device__ explicit LamportBuffer(LamportState* flags)
        : state(flags), layout(flags->layout), dirty_bytes(flags->dirty_bytes) {
    }

    __device__ uint4* current(void* base, int stage = 0) const {
        const std::size_t capacity = layout.z / sizeof(uint4);
        return static_cast<uint4*>(base) + (layout.x * capacity) + (stage * (capacity / Stages));
    }

    __device__ void clear(void* base, unsigned stage) const {
        if (stage >= layout.w)
            return;
        constexpr uint4 sentinel{
            kLamportSentinel,
            kLamportSentinel,
            kLamportSentinel,
            kLamportSentinel,
        };
        const std::size_t capacity = layout.z / sizeof(uint4);
        auto* dirty = static_cast<uint4*>(base) + (layout.y * capacity) + (stage * (capacity / 2));
        const unsigned packs = (stage == 0 ? dirty_bytes.x : dirty_bytes.y) / sizeof(uint4);
        const unsigned first = (((blockIdx.x * gridDim.y) + blockIdx.y) * blockDim.x) + threadIdx.x;
        const unsigned stride = gridDim.x * gridDim.y * blockDim.x;
        for (unsigned index = first; index < packs; index += stride)
            dirty[index] = sentinel;
    }

    __device__ void arrive() const {
        const unsigned threads = (blockDim.x + 31) & ~31U;
        if (threadIdx.x < 32) {
            asm volatile("barrier.cta.sync 1, %0;" ::"r"(threads) : "memory");
            if (threadIdx.x == 0)
                count_arrival();
        } else {
            asm volatile("barrier.cta.arrive 1, %0;" ::"r"(threads) : "memory");
        }
    }

    __device__ void arrive_cluster() const {
        __cluster_barrier_arrive();
        __cluster_barrier_wait();
        if (blockIdx.y == 0 && threadIdx.x == 0)
            count_arrival();
    }

    __device__ void rotate(unsigned groups, uint2 next_dirty_bytes) const {
        if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0)
            return;
        while (load_arrivals() < groups) {
        }
        state->layout = {(layout.x + 1) % kNumLamportBuffers, layout.x, layout.z, Stages};
        state->dirty_bytes = next_dirty_bytes;
        state->arrivals = 0;
    }

  private:
    __device__ unsigned load_arrivals() const {
        unsigned arrivals = 0;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(arrivals)
                     : "l"(&state->arrivals)
                     : "memory");
        return arrivals;
    }

    __device__ void count_arrival() const {
        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" ::"l"(&state->arrivals),
                     "r"(1)
                     : "memory");
    }
};

union PackedBf16 {
    uint4 packed;
    Bf16 elements[kBf16PerPack];
};

__device__ void sanitize_payload(PackedBf16& value) {
#pragma unroll
    for (auto& element : value.elements) {
        if (__bfloat16_as_ushort(element) == 0x8000U) {
            element = __float2bfloat16_rn(0.F);
        }
    }
}

__device__ void store_multicast_pack(uint4* address, uint4 pack) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(address),
                 "f"(__uint_as_float(pack.x)), "f"(__uint_as_float(pack.y)),
                 "f"(__uint_as_float(pack.z)), "f"(__uint_as_float(pack.w))
                 : "memory");
}

__device__ bool poll_pack(const uint4* address, PackedBf16& value) {
    auto& pack = value.packed;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(pack.x), "=r"(pack.y), "=r"(pack.z), "=r"(pack.w)
                 : "l"(address)
                 : "memory");
    return pack.x != kLamportSentinel && pack.y != kLamportSentinel && pack.z != kLamportSentinel &&
           pack.w != kLamportSentinel;
}

__device__ PackedBf16 reduce_packs(const PackedBf16& rank0, const PackedBf16& rank1) {
    PackedBf16 reduced{};
#pragma unroll
    for (int index = 0; index < kBf16PerPack; ++index) {
        const float first = 0.F + __bfloat162float(rank0.elements[index]);
        const float sum = first + __bfloat162float(rank1.elements[index]);
        reduced.elements[index] = __float2bfloat16_rn(sum);
    }
    return reduced;
}

template <int Rank>
__device__ PackedBf16 reduce_local_remote(const PackedBf16& local, const PackedBf16& remote) {
    if constexpr (Rank == 0)
        return reduce_packs(local, remote);
    return reduce_packs(remote, local);
}

struct AllReduceArgs {
    uint4* values;
    void* local;
    void* peer;
    void* multicast;
    LamportState* flags;
};

template <int Rank> __global__ __launch_bounds__(1024) void oneshot_allreduce(AllReduceArgs args) {
    const unsigned row = blockIdx.x;
    const unsigned offset = (blockIdx.y * blockDim.x) + threadIdx.x;
    const unsigned packed = (row * packs_per_row) + offset;
    LamportBuffer<1> flags(args.flags);
    PackedBf16 value{args.values[packed]};
    sanitize_payload(value);
    auto* multicast = flags.current(args.multicast);
    auto* local = flags.current(args.local);
    const auto local_pack = ((std::size_t{row} * kRanks) + Rank) * packs_per_row;
    store_multicast_pack(multicast + local_pack + offset, value.packed);
    flags.arrive_cluster();
    flags.clear(args.local, 0);
    flags.clear(args.local, 1);
    PackedBf16 remote{};
    const auto peer_pack = ((std::size_t{row} * kRanks) + 1 - Rank) * packs_per_row;
    while (!poll_pack(local + peer_pack + offset, remote)) {
    }
    args.values[packed] = reduce_local_remote<Rank>(value, remote).packed;
    flags.rotate(gridDim.x, {gridDim.x * kRanks * kRowBytes, 0});
}

__global__ __launch_bounds__(kTwoshotThreads) void twoshot_allreduce(AllReduceArgs args, int rank) {
    const auto row = static_cast<int>(blockIdx.x);
    const auto offset = static_cast<int>((blockIdx.y * kTwoshotThreads) + threadIdx.x);
    const int packed = (row * packs_per_row) + offset;
    const bool owner = row % kRanks == rank;
    const int scatter_offset = (row / kRanks * kRanks * packs_per_row) + offset;
    LamportBuffer<2> flags(args.flags);
    auto* scatter_local = flags.current(args.local);
    auto* scatter_dest = owner ? scatter_local : flags.current(args.peer);
    PackedBf16 value{args.values[packed]};
    sanitize_payload(value);
    scatter_dest[scatter_offset + (rank * packs_per_row)] = value.packed;
    flags.clear(args.local, 0);
    if (owner) {
        PackedBf16 rank0{};
        PackedBf16 rank1{};
        while (true) {
            const bool rank0_ready = poll_pack(scatter_local + scatter_offset, rank0);
            const bool rank1_ready =
                poll_pack(scatter_local + scatter_offset + packs_per_row, rank1);
            if (rank0_ready && rank1_ready)
                break;
        }
        auto reduced = reduce_packs(rank0, rank1);
        sanitize_payload(reduced);
        store_multicast_pack(flags.current(args.multicast, 1) + packed, reduced.packed);
    }
    flags.clear(args.local, 1);
    flags.arrive();
    PackedBf16 result{};
    while (!poll_pack(flags.current(args.local, 1) + packed, result)) {
    }
    args.values[packed] = result.packed;
    const auto rows = gridDim.x;
    const unsigned scatter_rows = rows + (rows % kRanks);
    flags.rotate(rows * gridDim.y, {scatter_rows * kRowBytes, rows * kRowBytes});
}

bool twoshot_grid_fits(int multiprocessors) {
    int active_blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, twoshot_allreduce,
                                                      kTwoshotThreads, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return active_blocks * multiprocessors >= kTwoshotGrid;
}

struct RankGrid {
    int rank;
    int multiprocessors;
};

cudaError_t launch_oneshot(AllReduceArgs args, RankGrid grid, int rows, cudaStream_t stream) {
    int cluster = 8;
    while (rows * cluster > grid.multiprocessors && cluster > 1)
        cluster /= 2;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {1, static_cast<unsigned>(cluster), 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(rows, cluster);
    config.blockDim = dim3(packs_per_row / cluster);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return grid.rank == 0 ? cudaLaunchKernelEx(&config, oneshot_allreduce<0>, args)
                          : cudaLaunchKernelEx(&config, oneshot_allreduce<1>, args);
}

cudaError_t launch_twoshot(AllReduceArgs args, int rank, cudaStream_t stream, int rows) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(rows, kTwoshotBlocksPerRow);
    config.blockDim = dim3(kTwoshotThreads);
    config.stream = stream;
    return cudaLaunchKernelEx(&config, twoshot_allreduce, args, rank);
}

__global__ void init_lamport_kernel(std::uint32_t* target, std::size_t count, LamportState* flags,
                                    std::uint32_t buffer_size) {
    const std::size_t index = (std::size_t{blockIdx.x} * blockDim.x) + threadIdx.x;
    if (index == 0)
        *flags = LamportState{{0, 2, buffer_size, 0}, {0, 0}, 0};
    const std::size_t stride = std::size_t{gridDim.x} * blockDim.x;
    for (std::size_t i = index; i < count; i += stride)
        target[i] = kLamportSentinel;
}

using namespace text_kernel;

static_assert(kTokenDim == rms_hidden_width);
constexpr int packs_per_thread = (packs_per_row + block_threads - 1) / block_threads;

bool aligned(const void* pointer, std::size_t bytes) {
    return reinterpret_cast<std::uintptr_t>(pointer) % bytes == 0;
}

bool valid_rms_row(const SglangParallelRmsRowV1& row) {
    return row.residual != nullptr && row.normalized != nullptr &&
           row.activation.values != nullptr && row.activation.scales != nullptr &&
           aligned(row.residual, sizeof(float4)) && aligned(row.normalized, alignof(Bf16)) &&
           aligned(row.activation.values, alignof(uint2)) &&
           aligned(row.activation.scales, alignof(float));
}

template <typename Rows>
bool valid_rms_inputs(Bf16* const buffers[], const cudaStream_t streams[], const Rows rows[],
                      const Bf16* const gains[], int width) {
    for (int rank = 0; rank < kRanks; ++rank) {
        if (buffers[rank] == nullptr || streams[rank] == nullptr || gains[rank] == nullptr ||
            !aligned(buffers[rank], sizeof(float4)) || !aligned(gains[rank], sizeof(float4)))
            return false;
        for (int index = 0; index < width; ++index) {
            if (!valid_rms_row(rows[rank].entries[index]))
                return false;
        }
    }
    return true;
}

template <typename Rows> struct ReduceNormArgs {
    Bf16* branch;
    const Bf16* gain;
    void* local;
    void* multicast;
    LamportState* flags;
    Rows rows;
};

template <typename Rows> struct ReduceNorm {
    ReduceNormArgs<Rows> args;
};

using PairAtomic = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>;

template <int Width> struct ReduceNorm<MnnvlWideRmsQuantizeRows<Width>> {
    ReduceNormArgs<MnnvlWideRmsQuantizeRows<Width>> args;
    std::uint64_t* rejected;
    std::uint64_t epoch;
};

__device__ bool poll_wide_rank0(const uint4* address, PackedBf16& remote,
                                const std::uint64_t* rejected, std::uint64_t epoch) {
    unsigned misses = 0;
    while (!poll_pack(address, remote)) {
        if (rejected == nullptr || (++misses & 255) != 0)
            continue;
        std::uint64_t attempt = 0;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(attempt)
                     : "l"(rejected)
                     : "memory");
        if (attempt == epoch) {
            return false;
        }
    }
    return true;
}

template <int Rank, typename Rows>
__global__ __launch_bounds__(block_threads) void reduce_norm_rows(
    const __grid_constant__ ReduceNorm<Rows> params) {
    constexpr bool can_cancel = Rank == 0 && !std::is_same_v<Rows, MnnvlRmsQuantizeRows>;
    const auto& args = params.args;
    const auto row = static_cast<std::size_t>(blockIdx.x);
    const auto& output = args.rows.entries[row];
    auto* branch = args.branch + row * kTokenDim;
    __shared__ uint4 branch_values[packs_per_row];
    __shared__ alignas(16) Bf16 residual_values[kTokenDim];
    __shared__ alignas(16) Bf16 gains[kTokenDim];

    LamportBuffer<1> flags(args.flags);
    auto* const multicast = flags.current(args.multicast);
    const auto* const peer =
        flags.current(args.local) + ((row * kRanks) + 1 - Rank) * packs_per_row;
    PackedBf16 values[packs_per_thread];
    const unsigned thread = threadIdx.x;
#pragma unroll
    for (unsigned index = 0; index < packs_per_thread; ++index) {
        const unsigned packed = thread + (index * block_threads);
        if (packed < packs_per_row) {
            auto& value = values[index];
            value.packed = reinterpret_cast<const uint4*>(branch)[packed];
            sanitize_payload(value);
            store_multicast_pack(multicast + ((row * kRanks) + Rank) * packs_per_row + packed,
                                 value.packed);
            const auto* residual = static_cast<const Bf16*>(output.residual);
            const auto lane = std::size_t{packed} * kBf16PerPack;
            stage_rms_vector_async(residual + lane, residual_values + lane);
            stage_rms_vector_async(args.gain + lane, gains + lane);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    flags.arrive();
    flags.clear(args.local, 0);
    flags.clear(args.local, 1);
    bool cancelled = false;
#pragma unroll
    for (unsigned index = 0; index < packs_per_thread; ++index) {
        const unsigned packed = thread + (index * block_threads);
        if (packed < packs_per_row) {
            PackedBf16 remote{};
            if constexpr (can_cancel) {
                if (cancelled ||
                    !poll_wide_rank0(peer + packed, remote, params.rejected, params.epoch)) {
                    cancelled = true;
                    continue;
                }
            } else {
                while (!poll_pack(peer + packed, remote)) {
                }
            }
            const auto reduced = reduce_local_remote<Rank>(values[index], remote);
            reinterpret_cast<uint4*>(branch)[packed] = reduced.packed;
            branch_values[packed] = reduced.packed;
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (can_cancel) {
        if (__syncthreads_or(cancelled))
            return;
    } else {
        __syncthreads();
    }
    rms_quantize_staged<true, true>(
        {
            reinterpret_cast<Bf16*>(branch_values),
            residual_values,
            gains,
            static_cast<Bf16*>(output.residual),
            static_cast<Bf16*>(output.normalized),
        },
        {output.activation.values, output.activation.scales});
    flags.rotate(gridDim.x, {gridDim.x * kRanks * kRowBytes, 0});
}

template <typename Rows>
constexpr auto reduce_kernels = std::array{reduce_norm_rows<0, Rows>, reduce_norm_rows<1, Rows>};

template <typename Kernel> bool reduce_norm_ready(int device, Kernel kernel, int rows) {
    cudaFuncAttributes attributes{};
    int resident = 0;
    int multiprocessors = 0;
    if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess ||
        attributes.maxThreadsPerBlock < block_threads ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, block_threads, 0) !=
            cudaSuccess ||
        cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) !=
            cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return resident * multiprocessors >= rows;
}

}

MnnvlArError::MnnvlArError(const std::string& what, bool peer_enqueued_arg)
    : std::runtime_error(what), peer_enqueued(peer_enqueued_arg) {
}

std::size_t MnnvlAllReduce::max_count() const noexcept {
    return state_->max_elements;
}

bool MnnvlAllReduce::supports_twoshot(std::size_t count) const noexcept {
    return state_->twoshot_supported && count > max_count() && count <= kTwoshotCount &&
           count % kTokenDim == 0;
}

bool MnnvlAllReduce::healthy() const noexcept {
    return !state_->failed;
}

void MnnvlAllReduce::ensure_healthy() const {
    if (state_->failed) {
        throw std::runtime_error("An MNNVL allreduce failed earlier.");
    }
}

void MnnvlAllReduce::init_lamport(State& state) {
    const std::uint64_t usable = state.allocation_size - kSignalPad;
    const std::uint64_t per_buffer =
        usable / kNumLamportBuffers / kBufferAlignment * kBufferAlignment;
    if (per_buffer > 0xFFFFFFFFULL) {
        throw std::runtime_error("The multicast workspace exceeds the Lamport flag width.");
    }
    state.buffer_size_bytes = static_cast<std::uint32_t>(per_buffer);
    state.twoshot_supported = per_buffer >= kTwoshotBufferBytes;

    const std::uint64_t flags_offset = round_up(usable, kBufferAlignment);
    const CallerDevice device_scope;
    state.initialization_pending = true;
    for (int r = 0; r < kRanks; ++r) {
        select_device(state.devices[r], "Select a rank device");
        const CUdeviceptr local = state.uc_ptrs[r];
        state.flags[r] = reinterpret_cast<LamportState*>(local + flags_offset);
        init_lamport_kernel<<<256, 256, 0, nullptr>>>(reinterpret_cast<std::uint32_t*>(local),
                                                      usable / sizeof(std::uint32_t),
                                                      state.flags[r], state.buffer_size_bytes);
        cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("Initialize the Lamport workspace: ") +
                                     cudaGetErrorString(status));
        }
    }
    for (int r = 0; r < kRanks; ++r) {
        select_device(state.devices[r], "Select a rank device");
        cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("Finish the Lamport initialization: ") +
                                     cudaGetErrorString(status));
        }
        status = cudaDeviceGetAttribute(&state.multiprocessors[r], cudaDevAttrMultiProcessorCount,
                                        state.devices[r]);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("Query the MNNVL device size: ") +
                                     cudaGetErrorString(status));
        }
        state.twoshot_supported &= twoshot_grid_fits(state.multiprocessors[r]);
        state.reduce_norm_supported &= reduce_norm_ready(
            state.devices[r], reduce_kernels<MnnvlRmsQuantizeRows>[r], MnnvlRmsQuantizeRows::size);
        state.reduce_norm_m40_supported &=
            reduce_norm_ready(state.devices[r], reduce_kernels<MnnvlWideRmsQuantizeRows<40>>[r],
                              MnnvlWideRmsQuantizeRows<40>::size);
        state.reduce_norm_m80_supported &=
            reduce_norm_ready(state.devices[r], reduce_kernels<MnnvlWideRmsQuantizeRows<80>>[r],
                              MnnvlWideRmsQuantizeRows<80>::size);
    }
    state.initialization_pending = false;
    if ((state.reduce_norm_m40_supported || state.reduce_norm_m80_supported) &&
        !state.map_wide_submission()) {
        state.reduce_norm_m40_supported = false;
        state.reduce_norm_m80_supported = false;
    }
}

cudaStreamCaptureStatus MnnvlAllReduce::preflight(State& state, __nv_bfloat16* const buffers[],
                                                  const cudaStream_t streams[]) {
    cudaStreamCaptureStatus capture_status[kRanks];
    unsigned long long capture_id[kRanks]{};
    for (int r = 0; r < kRanks; ++r) {
        int stream_device = -1;
        if (cudaStreamGetDevice(streams[r], &stream_device) != cudaSuccess ||
            stream_device != state.devices[r]) {
            throw std::invalid_argument(
                "MnnvlAllReduce::allreduce_bf16 requires each stream to belong to its "
                "rank's device.");
        }
        const auto capture_error =
            cudaStreamGetCaptureInfo(streams[r], &capture_status[r], &capture_id[r]);
        if (capture_error != cudaSuccess) {
            state.failed = true;
            throw MnnvlArError(std::string("Query the allreduce stream capture state: ") +
                                   cudaGetErrorString(capture_error),
                               false);
        }
        if (capture_status[r] == cudaStreamCaptureStatusNone) {
            const cudaError_t pending = cudaStreamQuery(streams[r]);
            if (pending != cudaSuccess && pending != cudaErrorNotReady) {
                state.failed = true;
                throw MnnvlArError(std::string("The allreduce stream already carries an error: ") +
                                       cudaGetErrorString(pending),
                                   false);
            }
        } else if (capture_status[r] != cudaStreamCaptureStatusActive) {
            throw std::invalid_argument(
                "MnnvlAllReduce::allreduce_bf16 requires a stream whose capture is "
                "active, not invalidated.");
        }
        if (reinterpret_cast<std::uintptr_t>(buffers[r]) % sizeof(float4) != 0) {
            throw std::invalid_argument(
                "MnnvlAllReduce::allreduce_bf16 requires 16-byte aligned buffers.");
        }
    }
    const bool captured = capture_status[0] == cudaStreamCaptureStatusActive;
    if (capture_status[0] != capture_status[1] ||
        (captured && (capture_id[0] == 0 || capture_id[0] != capture_id[1]))) {
        throw std::invalid_argument("MNNVL allreduce requires one capture across both ranks.");
    }
    return capture_status[0];
}

void MnnvlAllReduce::allreduce_bf16(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                                    std::size_t count, bool two_shot) {
    if (count == 0) {
        throw std::invalid_argument(
            "MnnvlAllReduce::allreduce_bf16 requires a positive element count.");
    }
    for (int r = 0; r < kRanks; ++r) {
        if (buffers[r] == nullptr || streams[r] == nullptr) {
            throw std::invalid_argument(
                "MnnvlAllReduce::allreduce_bf16 requires a buffer and a stream for every "
                "rank.");
        }
    }
    if (count % kTokenDim != 0) {
        throw std::invalid_argument(
            "MnnvlAllReduce::allreduce_bf16 requires a whole number of hidden-width rows.");
    }
    if (!two_shot && count > state_->max_elements) {
        throw std::invalid_argument(
            "MnnvlAllReduce::allreduce_bf16 requires a count within the one-shot envelope.");
    }
    if (two_shot && !supports_twoshot(count)) {
        throw std::invalid_argument("Unsupported two-shot MNNVL allreduce count or device.");
    }
    ensure_healthy();
    const bool captured = preflight(*state_, buffers, streams) != cudaStreamCaptureStatusNone;

    const int tokens = static_cast<int>(count / kTokenDim);
    const CallerDevice device_scope;
    for (int r = 0; r < kRanks; ++r) {
        auto status = cudaSetDevice(state_->devices[r]);
        if (status == cudaSuccess) {
            const AllReduceArgs args{
                reinterpret_cast<uint4*>(buffers[r]),
                reinterpret_cast<void*>(state_->uc_ptrs[r]),
                reinterpret_cast<void*>(state_->uc_ptrs[1 - r]),
                reinterpret_cast<void*>(state_->mc_va),
                state_->flags[r],
            };
            status = two_shot ? launch_twoshot(args, r, streams[r], tokens)
                              : launch_oneshot(args, {r, state_->multiprocessors[r]}, tokens,
                                               streams[r]);
        }
        if (status != cudaSuccess) {
            if (captured)
                throw CudaError(status, "Record the MNNVL BF16 allreduce");
            state_->failed = true;
            throw MnnvlArError(std::string("Enqueue the MNNVL BF16 allreduce: ") +
                                   cudaGetErrorString(status),
                               r > 0);
        }
    }
}

bool MnnvlAllReduce::try_allreduce_rms_quantize(Bf16* const buffers[], const cudaStream_t streams[],
                                                const MnnvlRmsQuantizeRows rows[],
                                                const Bf16* const gains[]) {
    const int width = rows[0].count;
    if (!MnnvlRmsQuantizeRows::supports(width) || rows[1].count != width)
        return false;
    return try_reduce_norm(buffers, streams, rows, gains, width);
}

template <int Width>
bool MnnvlAllReduce::try_allreduce_rms_quantize_wide(Bf16* const buffers[],
                                                     const cudaStream_t streams[],
                                                     const MnnvlWideRmsQuantizeRows<Width> rows[],
                                                     const Bf16* const gains[]) {
    return try_reduce_norm(buffers, streams, rows, gains, Width);
}

template bool MnnvlAllReduce::try_allreduce_rms_quantize_wide<40>(
    Bf16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<40>[], const Bf16* const[]);
template bool MnnvlAllReduce::try_allreduce_rms_quantize_wide<80>(
    Bf16* const[], const cudaStream_t[], const MnnvlWideRmsQuantizeRows<80>[], const Bf16* const[]);

void MnnvlAllReduce::reject_reduce_norm(cudaError_t status, bool captured,
                                        const cudaStream_t streams[], int rank,
                                        std::uint64_t epoch) {
    if (captured)
        throw CudaError(status, "Record MNNVL reduction and RMS quantization");
    state_->failed = true;
    if (epoch != 0 && rank > 0) {
        PairAtomic(*state_->wide_rejected).store(epoch, cuda::memory_order_release);
        for (int peer = 0; peer < kRanks; ++peer)
            (void)cudaStreamSynchronize(streams[peer]);
    }
    throw MnnvlArError(std::string("Enqueue the MNNVL BF16 reduction and RMS quantization: ") +
                           cudaGetErrorString(status),
                       rank > 0);
}

bool MnnvlAllReduce::rms_capacity(bool narrow, int width) const noexcept {
    if (width == kTwoshotRows)
        return state_->reduce_norm_m80_supported &&
               state_->buffer_size_bytes >= kTwoshotBufferBytes;
    const bool supported =
        narrow ? state_->reduce_norm_supported : state_->reduce_norm_m40_supported;
    return supported && static_cast<std::size_t>(width) * kTokenDim <= state_->max_elements;
}

template <typename Rows>
bool MnnvlAllReduce::try_reduce_norm(Bf16* const buffers[], const cudaStream_t streams[],
                                     const Rows rows[], const Bf16* const gains[], int width) {
    constexpr bool narrow = std::is_same_v<Rows, MnnvlRmsQuantizeRows>;
    if (!rms_capacity(narrow, width) || !valid_rms_inputs(buffers, streams, rows, gains, width))
        return false;
    ensure_healthy();
    const bool captured = preflight(*state_, buffers, streams) != cudaStreamCaptureStatusNone;
    std::uint64_t epoch = 0;
    if constexpr (!narrow) {
        if (!captured) {
            if (state_->wide_epoch == UINT64_MAX)
                return false;
            epoch = ++state_->wide_epoch;
        }
    }

    const CallerDevice device_scope;
    for (int rank = 0; rank < kRanks; ++rank) {
        ReduceNorm<Rows> launch{};
        launch.args = {
            buffers[rank],
            gains[rank],
            reinterpret_cast<void*>(state_->uc_ptrs[rank]),
            reinterpret_cast<void*>(state_->mc_va),
            state_->flags[rank],
            rows[rank],
        };
        if constexpr (!narrow) {
            launch.rejected = captured ? nullptr : state_->wide_device_word;
            launch.epoch = epoch;
        }
        cudaError_t status = cudaSetDevice(state_->devices[rank]);
        if (status == cudaSuccess) {
            void* args[]{&launch};
            status = cudaLaunchKernel(reduce_kernels<Rows>[rank], width, block_threads, args, 0,
                                      streams[rank]);
        }
        if (status != cudaSuccess)
            reject_reduce_norm(status, captured, streams, rank, epoch);
    }
    return true;
}

}
