#include "sglang/parallel/detail/runtime.h"
#include "sglang/text/quantization/rms_quantize.cuh"

#include <cuda/atomic>

#include <array>
#include <cstdint>
#include <cstring>

namespace sglang::decoder::parallel {
namespace {
using Bf16 = __nv_bfloat16;
using PairAtomic = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>;
using namespace text_kernel;
constexpr int kTsThreads = 128, kNarrow = 10, kPack = sizeof(uint4) / kElementSize;
constexpr std::uint32_t kSentinel = 0x80000000U;
constexpr unsigned kRowBytes = kTokenDim * kElementSize;
constexpr int kRowPacks = kTokenDim / kPack, kTsBlocks = kRowPacks / kTsThreads;
constexpr int kTsGrid = kTwoshotRows * kTsBlocks;
constexpr int kPerThread = (kRowPacks + block_threads - 1) / block_threads;
static_assert(kTwoshotRows % kRanks == 0 && kRowPacks % kTsThreads == 0 &&
              kTokenDim == rms_hidden_width);

template <int Stages> struct Lamport {
    LamportState* state;
    uint4 lay;
    uint2 dirty;
    __device__ explicit Lamport(LamportState* f) : state(f), lay(f->layout), dirty(f->dirty_bytes) {
    }
    __device__ uint4* cur(void* base, int st = 0) const {
        const std::size_t cap = lay.z / sizeof(uint4);
        return static_cast<uint4*>(base) + (lay.x * cap) + (st * (cap / Stages));
    }
    __device__ void clear(void* base, unsigned st) const {
        if (st >= lay.w)
            return;
        constexpr uint4 s{kSentinel, kSentinel, kSentinel, kSentinel};
        auto* d = static_cast<uint4*>(base) + (lay.y * (lay.z / sizeof(uint4))) +
                  (st * (lay.z / sizeof(uint4) / 2));
        const unsigned n = (st == 0 ? dirty.x : dirty.y) / sizeof(uint4);
        const unsigned i0 = (((blockIdx.x * gridDim.y) + blockIdx.y) * blockDim.x) + threadIdx.x;
        for (unsigned i = i0; i < n; i += gridDim.x * gridDim.y * blockDim.x)
            d[i] = s;
    }
    __device__ void inc() const {
        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" ::"l"(&state->arrivals),
                     "r"(1)
                     : "memory");
    }
    __device__ void arrive() const {
        const unsigned t = (blockDim.x + 31) & ~31U;
        if (threadIdx.x < 32) {
            asm volatile("barrier.cta.sync 1, %0;" ::"r"(t) : "memory");
            if (threadIdx.x == 0)
                inc();
        } else {
            asm volatile("barrier.cta.arrive 1, %0;" ::"r"(t) : "memory");
        }
    }
    __device__ void rotate(unsigned groups, uint2 next_dirty) const {
        if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0)
            return;
        while (true) {
            unsigned a = 0;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(a)
                         : "l"(&state->arrivals)
                         : "memory");
            if (a >= groups)
                break;
        }
        const auto nx = static_cast<unsigned>((lay.x + 1) % kNumLamportBuffers);
        state->layout = {nx, lay.x, lay.z, Stages}, state->dirty_bytes = next_dirty;
        state->arrivals = 0;
    }
};
union Pack {
    uint4 u;
    Bf16 e[kPack];
};
__device__ void sanitize(Pack& v) {
#pragma unroll
    for (auto& x : v.e)
        if (__bfloat16_as_ushort(x) == 0x8000U)
            x = __float2bfloat16_rn(0.F);
}
__device__ void store_mc(uint4* a, uint4 p) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a),
                 "f"(__uint_as_float(p.x)), "f"(__uint_as_float(p.y)), "f"(__uint_as_float(p.z)),
                 "f"(__uint_as_float(p.w))
                 : "memory");
}
__device__ bool poll_pack(const uint4* a, Pack& v) {
    auto& p = v.u;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w)
                 : "l"(a)
                 : "memory");
    return p.x != kSentinel && p.y != kSentinel && p.z != kSentinel && p.w != kSentinel;
}
__device__ Pack add_packs(const Pack& a, const Pack& b) {
    Pack o{};
#pragma unroll
    for (int i = 0; i < kPack; ++i)
        o.e[i] = __float2bfloat16_rn((0.F + __bfloat162float(a.e[i])) + __bfloat162float(b.e[i]));
    return o;
}
struct ArArgs {
    uint4* vals;
    void *loc, *peer, *mc;
    LamportState* flags;
};
template <int R> __global__ __launch_bounds__(1024) void oneshot_ar(ArArgs a) {
    const unsigned row = blockIdx.x;
    const unsigned off = (blockIdx.y * blockDim.x) + threadIdx.x;
    const unsigned idx = (row * kRowPacks) + off;
    Lamport<1> f(a.flags);
    Pack v{a.vals[idx]};
    Pack rem{};
    sanitize(v);
    store_mc(f.cur(a.mc) + ((((std::size_t{row} * kRanks) + R) * kRowPacks) + off), v.u);
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (blockIdx.y == 0 && threadIdx.x == 0)
        f.inc();
    f.clear(a.loc, 0), f.clear(a.loc, 1);
    const auto poff = ((((std::size_t{row} * kRanks) + (1 - R)) * kRowPacks) + off);
    while (!poll_pack(f.cur(a.loc) + poff, rem)) {
    }
    a.vals[idx] = (R == 0 ? add_packs(v, rem) : add_packs(rem, v)).u;
    f.rotate(gridDim.x, {gridDim.x * kRanks * kRowBytes, 0});
}
__global__ __launch_bounds__(kTsThreads) void twoshot_ar(ArArgs a, int r) {
    const unsigned row = blockIdx.x;
    const unsigned off = (blockIdx.y * kTsThreads) + threadIdx.x;
    const unsigned idx = (row * kRowPacks) + off;
    const unsigned soff = ((row / kRanks) * kRanks * kRowPacks) + off;
    const bool own = (row % kRanks) == static_cast<unsigned>(r);
    Lamport<2> f(a.flags);
    auto* sloc = f.cur(a.loc);
    Pack v{a.vals[idx]};
    Pack res{};
    sanitize(v);
    (own ? sloc : f.cur(a.peer))[soff + (static_cast<unsigned>(r) * kRowPacks)] = v.u;
    f.clear(a.loc, 0);
    if (own) {
        Pack r0{};
        Pack r1{};
        while (!poll_pack(sloc + soff, r0) || !poll_pack(sloc + soff + kRowPacks, r1)) {
        }
        auto red = add_packs(r0, r1);
        sanitize(red), store_mc(f.cur(a.mc, 1) + idx, red.u);
    }
    f.clear(a.loc, 1), f.arrive();
    while (!poll_pack(f.cur(a.loc, 1) + idx, res)) {
    }
    a.vals[idx] = res.u;
    f.rotate(gridDim.x * gridDim.y,
             {(gridDim.x + (gridDim.x % kRanks)) * kRowBytes, gridDim.x * kRowBytes});
}
__global__ void init_lamport_k(std::uint32_t* t, std::size_t n, LamportState* f, std::uint32_t bs) {
    const std::size_t i0 = (std::size_t{blockIdx.x} * blockDim.x) + threadIdx.x;
    if (i0 == 0)
        *f = LamportState{{0, 2, bs, 0}, {0, 0}, 0};
    for (std::size_t i = i0; i < n; i += std::size_t{gridDim.x} * blockDim.x)
        t[i] = kSentinel;
}
template <int MaxRows> struct RnArgs {
    Bf16* branch;
    const Bf16* gain;
    void *loc, *mc;
    LamportState* flags;
    SglangParallelRmsRowV1 entries[MaxRows];
    std::uint64_t *rej, epoch;
};
__device__ bool poll_wide(const uint4* a, Pack& rem, const std::uint64_t* rej, std::uint64_t ep) {
    for (unsigned m = 0; !poll_pack(a, rem);) {
        if (rej == nullptr || ((++m) & 255U) != 0)
            continue;
        std::uint64_t cur = 0;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(cur) : "l"(rej) : "memory");
        if (cur == ep)
            return false;
    }
    return true;
}
template <int R, bool Cancel>
__device__ bool finish_rn_poll(const uint4* peer, Pack vals[kPerThread], uint4* bval, Bf16* branch,
                               const std::uint64_t* rej, std::uint64_t epoch) {
    bool drop = false;
#pragma unroll
    for (unsigned i = 0; i < kPerThread; ++i) {
        const unsigned pk = threadIdx.x + (i * block_threads);
        if (pk >= kRowPacks)
            continue;
        Pack rem{};
        if constexpr (Cancel) {
            if (drop || !poll_wide(peer + pk, rem, rej, epoch)) {
                drop = true;
                continue;
            }
        } else {
            while (!poll_pack(peer + pk, rem)) {
            }
        }
        reinterpret_cast<uint4*>(branch)[pk] = bval[pk] =
            (R == 0 ? add_packs(vals[i], rem) : add_packs(rem, vals[i])).u;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (Cancel)
        return __syncthreads_or(drop) == 0;
    return __syncthreads(), true;
}
template <int R, int MaxRows>
__global__
__launch_bounds__(block_threads) void rn_kernel(const __grid_constant__ RnArgs<MaxRows> p) {
    constexpr bool cancel = R == 0 && MaxRows > kNarrow;
    const auto row = static_cast<std::size_t>(blockIdx.x);
    const auto& out = p.entries[row];
    auto* branch = p.branch + (row * kTokenDim);
    __shared__ uint4 bval[kRowPacks];
    __shared__ alignas(16) Bf16 rval[kTokenDim];
    __shared__ alignas(16) Bf16 gval[kTokenDim];
    Lamport<1> f(p.flags);
    Pack vals[kPerThread]{};
#pragma unroll
    for (unsigned i = 0; i < kPerThread; ++i) {
        const unsigned pk = threadIdx.x + (i * block_threads);
        if (pk < kRowPacks) {
            vals[i].u = reinterpret_cast<const uint4*>(branch)[pk];
            sanitize(vals[i]);
            store_mc(f.cur(p.mc) + ((((row * kRanks) + R) * kRowPacks) + pk), vals[i].u);
            const auto lane = std::size_t{pk} * kPack;
            stage_rms_vector_async(static_cast<const Bf16*>(out.residual) + lane, rval + lane);
            stage_rms_vector_async(p.gain + lane, gval + lane);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    f.arrive(), f.clear(p.loc, 0), f.clear(p.loc, 1);
    const auto* const peer = f.cur(p.loc) + (((row * kRanks) + (1 - R)) * kRowPacks);
    if (!finish_rn_poll<R, cancel>(peer, vals, bval, branch, p.rej, p.epoch))
        return;
    auto* const res = static_cast<Bf16*>(out.residual);
    auto* const nrm = static_cast<Bf16*>(out.normalized);
    rms_quantize_staged<true, true>(
        {reinterpret_cast<Bf16*>(bval), rval, gval, res, nrm},
        {static_cast<std::uint8_t*>(out.activation.values), out.activation.scales});
    f.rotate(gridDim.x, {gridDim.x * kRanks * kRowBytes, 0});
}
bool aln(const void* p, std::size_t a) {
    return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % a == 0;
}
template <typename K> bool rn_ready(int mps, K k, int rows) {
    cudaFuncAttributes a{};
    int res = 0;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess || a.maxThreadsPerBlock < block_threads ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&res, k, block_threads, 0) != cudaSuccess)
        return (void)cudaGetLastError(), false;
    return res * mps >= rows;
}
[[noreturn]] void fail_ar(MnnvlAllReduce& m, cudaError_t e) {
    m.failed = true;
    throw std::runtime_error(cudaGetErrorString(e));
}
bool preflight(MnnvlAllReduce& m, void* const bufs[], const cudaStream_t st[]) {
    if (m.failed)
        throw std::runtime_error("MNNVL failed earlier.");
    cudaStreamCaptureStatus cap[kRanks];
    unsigned long long cid[kRanks]{};
    for (int r = 0; r < kRanks; ++r) {
        int dev = -1;
        if (cudaStreamGetDevice(st[r], &dev) != cudaSuccess || dev != m.devices[r] ||
            !aln(bufs[r], 16))
            throw std::invalid_argument("Invalid MNNVL stream or alignment.");
        if (const auto e = cudaStreamGetCaptureInfo(st[r], &cap[r], &cid[r]); e != cudaSuccess)
            fail_ar(m, e);
        if (cap[r] == cudaStreamCaptureStatusNone) {
            if (const auto p = cudaStreamQuery(st[r]); p != cudaSuccess && p != cudaErrorNotReady)
                fail_ar(m, p);
        } else if (cap[r] != cudaStreamCaptureStatusActive) {
            throw std::invalid_argument("Invalidated MNNVL capture.");
        }
    }
    const bool active = cap[0] == cudaStreamCaptureStatusActive;
    if (cap[0] != cap[1] || (active && (cid[0] == 0 || cid[0] != cid[1])))
        throw std::invalid_argument("MNNVL requires one capture across both ranks.");
    return active;
}
bool valid_rn(void* const bufs[], const cudaStream_t st[],
              const SglangParallelRmsRowV1* const rows[], const void* const gains[], int w) {
    for (int r = 0; r < kRanks; ++r) {
        if (st[r] == nullptr || rows[r] == nullptr || !aln(bufs[r], 16) || !aln(gains[r], 16))
            return false;
        for (int i = 0; i < w; ++i) {
            const auto& x = rows[r][i];
            if (!aln(x.residual, 16) || !aln(x.normalized, alignof(Bf16)) ||
                !aln(x.activation.values, alignof(uint2)) ||
                !aln(x.activation.scales, alignof(float)))
                return false;
        }
    }
    return true;
}
[[noreturn]] void fail_rn(MnnvlAllReduce& m, const cudaStream_t st[], cudaError_t err, bool cap,
                          std::uint64_t ep, int r) {
    if (cap)
        throw CudaError(err, "Record MNNVL RMS-quantize");
    m.failed = true;
    if (ep != 0 && r > 0) {
        PairAtomic(*m.wide_rejected).store(ep, cuda::memory_order_release);
        for (int p = 0; p < kRanks; ++p)
            (void)cudaStreamSynchronize(st[p]);
    }
    throw std::runtime_error(cudaGetErrorString(err));
}
template <int MaxRows>
bool launch_rn(MnnvlAllReduce& m, void* const bufs[], const cudaStream_t st[],
               const SglangParallelRmsRowV1* const rows[], const void* const gains[], int w) {
    constexpr int slot = MaxRows == kNarrow ? 0 : 1 + static_cast<int>(MaxRows == 80);
    const bool ok =
        slot == 2 ? (m.rn_ok[2] && m.buffer_size_bytes >= kTwoshotBufferBytes)
                  : (m.rn_ok[slot] && static_cast<std::size_t>(w) * kTokenDim <= m.max_elements);
    if (!ok || !valid_rn(bufs, st, rows, gains, w))
        return false;
    const bool cap = preflight(m, bufs, st);
    std::uint64_t ep = 0;
    if constexpr (MaxRows > kNarrow) {
        if (!cap && m.wide_epoch == UINT64_MAX)
            return false;
        if (!cap)
            ep = ++m.wide_epoch;
    }
    constexpr auto ks = std::array{rn_kernel<0, MaxRows>, rn_kernel<1, MaxRows>};
    const CallerDevice scope;
    for (int r = 0; r < kRanks; ++r) {
        RnArgs<MaxRows> a{};
        a.branch = static_cast<Bf16*>(bufs[r]), a.gain = static_cast<const Bf16*>(gains[r]);
        a.loc = reinterpret_cast<void*>(m.uc_ptrs[r]), a.mc = reinterpret_cast<void*>(m.mc_va);
        a.flags = m.flags[r], a.rej = ep != 0 ? m.wide_device_word : nullptr, a.epoch = ep;
        std::memcpy(a.entries, rows[r], static_cast<std::size_t>(w) * sizeof(rows[r][0]));
        auto err = cudaSetDevice(m.devices[r]);
        if (err == cudaSuccess) {
            void* args[]{&a};
            err = cudaLaunchKernel(ks[r], w, block_threads, args, 0, st[r]);
        }
        if (err != cudaSuccess)
            fail_rn(m, st, err, cap, ep, r);
    }
    return true;
}
}

bool MnnvlAllReduce::supports_twoshot(std::size_t elements) const noexcept {
    return !failed && twoshot_supported && elements > max_elements && elements <= kTwoshotCount &&
           elements % kTokenDim == 0;
}
void MnnvlAllReduce::init_lamport() {
    const std::uint64_t usable = allocation_size - kSignalPad;
    const std::uint64_t per = usable / kNumLamportBuffers / kBufferAlignment * kBufferAlignment;
    if (per > 0xFFFFFFFFULL)
        throw std::runtime_error("Workspace exceeds Lamport width.");
    buffer_size_bytes = static_cast<std::uint32_t>(per),
    twoshot_supported = per >= kTwoshotBufferBytes;
    const auto foff = round_up(usable, kBufferAlignment);
    const CallerDevice scope;
    for (int r = 0; r < kRanks; ++r) {
        select_device(devices[r], "Select rank device");
        flags[r] = reinterpret_cast<LamportState*>(uc_ptrs[r] + foff);
        init_lamport_k<<<256, 256>>>(reinterpret_cast<std::uint32_t*>(uc_ptrs[r]),
                                     usable / sizeof(std::uint32_t), flags[r], buffer_size_bytes);
        check(cudaGetLastError(), "Init Lamport");
    }
    for (int r = 0; r < kRanks; ++r) {
        select_device(devices[r], "Select rank device"), check(cudaDeviceSynchronize(), "Sync");
        int act = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&act, twoshot_ar, kTsThreads, 0) !=
            cudaSuccess)
            (void)cudaGetLastError(), twoshot_supported = false;
        else
            twoshot_supported &= act * multiprocessors[r] >= kTsGrid;
        rn_ok[0] &= rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 10> : rn_kernel<1, 10>, 10);
        rn_ok[1] &= rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 40> : rn_kernel<1, 40>, 40);
        rn_ok[2] &= rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 80> : rn_kernel<1, 80>, 80);
    }
}
void MnnvlAllReduce::allreduce_bf16(void* const bufs[], const cudaStream_t ss[], std::size_t n,
                                    bool two_shot) {
    if (n == 0 || n % kTokenDim != 0 || (!two_shot && n > max_elements) ||
        (two_shot && !supports_twoshot(n)) || bufs[0] == nullptr || bufs[1] == nullptr ||
        ss[0] == nullptr || ss[1] == nullptr)
        throw std::invalid_argument("Invalid MNNVL allreduce arguments.");
    const bool cap = preflight(*this, bufs, ss);
    const int toks = static_cast<int>(n / kTokenDim);
    const CallerDevice scope;
    for (int r = 0; r < kRanks; ++r) {
        auto err = cudaSetDevice(devices[r]);
        if (err == cudaSuccess) {
            ArArgs a{};
            a.vals = reinterpret_cast<uint4*>(bufs[r]), a.loc = reinterpret_cast<void*>(uc_ptrs[r]);
            a.peer = reinterpret_cast<void*>(uc_ptrs[1 - r]);
            a.mc = reinterpret_cast<void*>(mc_va), a.flags = flags[r];
            cudaLaunchConfig_t cfg{};
            cfg.stream = ss[r];
            if (two_shot) {
                cfg.gridDim = dim3(toks, kTsBlocks), cfg.blockDim = dim3(kTsThreads);
                err = cudaLaunchKernelEx(&cfg, twoshot_ar, a, r);
            } else {
                int cl = 8;
                while (toks * cl > multiprocessors[r] && cl > 1)
                    cl /= 2;
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeClusterDimension;
                attr.val.clusterDim = {1, static_cast<unsigned>(cl), 1};
                cfg.gridDim = dim3(toks, cl), cfg.blockDim = dim3(kRowPacks / cl);
                cfg.attrs = &attr, cfg.numAttrs = 1;
                err = r == 0 ? cudaLaunchKernelEx(&cfg, oneshot_ar<0>, a)
                             : cudaLaunchKernelEx(&cfg, oneshot_ar<1>, a);
            }
        }
        if (err != cudaSuccess) {
            if (cap)
                throw CudaError(err, "Record MNNVL allreduce");
            fail_ar(*this, err);
        }
    }
}
bool MnnvlAllReduce::try_rms_quantize(void* const bufs[], const cudaStream_t ss[],
                                      const SglangParallelRmsRowV1* const rows[],
                                      const void* const gains[], int rc) {
    if (rc <= 0 || rc > 80)
        return false;
    if (rc <= kNarrow)
        return launch_rn<kNarrow>(*this, bufs, ss, rows, gains, rc);
    if (rc <= 40)
        return launch_rn<40>(*this, bufs, ss, rows, gains, rc);
    return launch_rn<80>(*this, bufs, ss, rows, gains, rc);
}
}
