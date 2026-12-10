#include "sglang/runtime_cuda/detail/runtime.h"

#include <cuda/atomic>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace sglang::runtime_cuda {
namespace {

using Bf16 = __nv_bfloat16;
using PairAtomic = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>;

constexpr int kWarpWidth = 32;
constexpr int kBlockThreads = 256;
constexpr int kBlockWarps = kBlockThreads / kWarpWidth;
constexpr unsigned int kWarpMask = 0xffffffffU;
constexpr int kFp8GroupSize = 128;
constexpr float kFp8Max = 448.0F;
constexpr float kQuantEpsilon = 1.0e-10F;
constexpr float kRmsEpsilon = 1.0e-6F;

constexpr int kTsThreads = 128;
constexpr int kTp4TsThreads = 320;
constexpr int kNarrow = 10;
constexpr int kPack = sizeof(uint4) / kElementSize;
constexpr std::uint32_t kSentinel = 0x80000000U;
constexpr unsigned kRowBytes = kTokenDim * kElementSize;
constexpr int kRowPacks = kTokenDim / kPack;
constexpr int kTsBlocks = kRowPacks / kTsThreads;
constexpr int kTsGrid = kTwoshotRows * kTsBlocks;
constexpr int kPerThread = (kRowPacks + kBlockThreads - 1) / kBlockThreads;
static_assert(kTwoshotRows % kTp2Ranks == 0 && kRowPacks % kTsThreads == 0 &&
              kRowPacks % kTp4TsThreads == 0 && kTp4TwoshotRows % kMaxTpRanks == 0 &&
              kTokenDim % kBlockThreads == 0 && kTokenDim % kFp8GroupSize == 0);

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = kWarpWidth / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(kWarpMask, value, offset);
    return value;
}

__device__ __forceinline__ void stage_rms_vector_async(const Bf16* input, Bf16* shared) {
    const auto address = static_cast<unsigned int>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(address), "l"(input) : "memory");
}

__device__ __forceinline__ float rms_inverse(float squares, int width) {
    __shared__ float warp_squares[kBlockWarps];
    __shared__ float inverse_rms;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % kWarpWidth;
    const int warp = thread / kWarpWidth;
    squares = warp_sum(squares);
    if (lane == 0)
        warp_squares[warp] = squares;
    __syncthreads();
    if (warp == 0) {
        squares = warp_sum(lane < kBlockWarps ? warp_squares[lane] : 0.0F);
        if (lane == 0)
            inverse_rms = rsqrtf((squares / static_cast<float>(width)) + kRmsEpsilon);
    }
    __syncthreads();
    return inverse_rms;
}

__device__ __forceinline__ float4 rms_quant_values(uint2 bits) {
    return {
        __uint_as_float(bits.x << 16),
        __uint_as_float(bits.x & 0xffff0000U),
        __uint_as_float(bits.y << 16),
        __uint_as_float(bits.y & 0xffff0000U),
    };
}

__device__ __forceinline__ float rms_quant_maximum(float4 values) {
    return fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)), fmaxf(fabsf(values.z), fabsf(values.w)));
}

__device__ __forceinline__ __nv_fp8x4_storage_t rms_quant_pack(float4 values, float reciprocal) {
    return __nv_fp8x4_e4m3(float4{
                               values.x * reciprocal,
                               values.y * reciprocal,
                               values.z * reciprocal,
                               values.w * reciprocal,
                           })
        .__x;
}

__device__ __forceinline__ void rms_quantize_subwarps(const Bf16* normalized,
                                                      std::uint8_t* fp8_values, float* fp8_scales) {
    constexpr int lanes = 8;
    constexpr int half_group = kFp8GroupSize / 2;
    constexpr int groups = static_cast<int>(kTokenDim) / kFp8GroupSize;
    constexpr int values_per_lane = half_group / lanes;
    constexpr int groups_per_block = kBlockThreads / lanes;
    static_assert(values_per_lane == 8 && kWarpWidth % lanes == 0 &&
                  groups % (kWarpWidth / lanes) == 0);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % lanes;
    for (int group = thread / lanes; group < groups; group += groups_per_block) {
        const int col = (group * kFp8GroupSize) + (lane * values_per_lane);
        const auto lower = *reinterpret_cast<const uint4*>(normalized + col);
        const auto upper = *reinterpret_cast<const uint4*>(normalized + col + half_group);
        const float4 first = rms_quant_values({lower.x, lower.y});
        const float4 second = rms_quant_values({lower.z, lower.w});
        const float4 third = rms_quant_values({upper.x, upper.y});
        const float4 fourth = rms_quant_values({upper.z, upper.w});
        float maximum = fmaxf(fmaxf(rms_quant_maximum(first), rms_quant_maximum(second)),
                              fmaxf(rms_quant_maximum(third), rms_quant_maximum(fourth)));
        for (int delta = lanes / 2; delta > 0; delta /= 2)
            maximum = fmaxf(maximum, __shfl_down_sync(kWarpMask, maximum, delta, lanes));
        float reciprocal = 0.0F;
        if (lane == 0) {
            const float scale = __fdiv_rn(fmaxf(kQuantEpsilon, maximum), kFp8Max);
            fp8_scales[group] = scale;
            reciprocal = __fdiv_rn(1.0F, scale);
        }
        reciprocal = __shfl_sync(kWarpMask, reciprocal, 0, lanes);
        auto* packed = reinterpret_cast<uint2*>(fp8_values + col);
        *packed = {rms_quant_pack(first, reciprocal), rms_quant_pack(second, reciprocal)};
        packed[half_group / sizeof(uint2)] = {
            rms_quant_pack(third, reciprocal),
            rms_quant_pack(fourth, reciprocal),
        };
    }
}

struct RmsStageIn {
    Bf16* branch;
    const Bf16* residual;
    const Bf16* gains;
};

__device__ __forceinline__ void rms_quantize_staged_packed(RmsStageIn in,
                                                           const SglangGpuRmsRowV2& out) {
    constexpr int values_per_thread = static_cast<int>(kTokenDim) / kBlockThreads;
    const int thread = static_cast<int>(threadIdx.x);
    auto* const residual = static_cast<Bf16*>(out.residual);
    auto* const normalized = static_cast<Bf16*>(out.normalized);
    float values[values_per_thread];
    float squares = 0.0F;
#pragma unroll
    for (int index = 0; index < values_per_thread; ++index) {
        const int col = thread + (index * kBlockThreads);
        const float value = __bfloat162float(in.branch[col]) + __bfloat162float(in.residual[col]);
        values[index] = value;
        squares = fmaf(value, value, squares);
    }
    const float inverse_rms = rms_inverse(squares, static_cast<int>(kTokenDim));
#pragma unroll
    for (int index = 0; index < values_per_thread; ++index) {
        const int col = thread + (index * kBlockThreads);
        const float value = values[index];
        const auto element =
            __float2bfloat16_rn((value * inverse_rms) * (1.0F + __bfloat162float(in.gains[col])));
        normalized[col] = element;
        in.branch[col] = element;
        residual[col] = __float2bfloat16_rn(value);
    }
    __syncthreads();
    rms_quantize_subwarps(in.branch, out.fp8_values, out.fp8_scales);
}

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

__device__ Pack add_packs4(const Pack& p0, const Pack& p1, const Pack& p2, const Pack& p3) {
    Pack o{};
#pragma unroll
    for (int i = 0; i < kPack; ++i) {
        const float s01 = __bfloat162float(p0.e[i]) + __bfloat162float(p1.e[i]);
        const float s012 = s01 + __bfloat162float(p2.e[i]);
        o.e[i] = __float2bfloat16_rn(s012 + __bfloat162float(p3.e[i]));
    }
    return o;
}

struct ArArgs {
    uint4* vals;
    void* loc;
    void* peers[kMaxTpRanks];
    void* mc;
    LamportState* flags;
    unsigned num_rows;
};

template <int R> __global__ __launch_bounds__(1024) void oneshot_ar(ArArgs a) {
    const unsigned row = blockIdx.x;
    const unsigned off = (blockIdx.y * blockDim.x) + threadIdx.x;
    const unsigned idx = (row * kRowPacks) + off;
    Lamport<1> f(a.flags);
    Pack v{a.vals[idx]};
    Pack rem{};
    sanitize(v);
    store_mc(f.cur(a.mc) + ((((std::size_t{row} * kTp2Ranks) + R) * kRowPacks) + off), v.u);
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (blockIdx.y == 0 && threadIdx.x == 0)
        f.inc();
    f.clear(a.loc, 0), f.clear(a.loc, 1);
    const auto poff = ((((std::size_t{row} * kTp2Ranks) + (1 - R)) * kRowPacks) + off);
    while (!poll_pack(f.cur(a.loc) + poff, rem)) {
    }
    a.vals[idx] = (R == 0 ? add_packs(v, rem) : add_packs(rem, v)).u;
    f.rotate(gridDim.x, {gridDim.x * kTp2Ranks * kRowBytes, 0});
}

__global__ __launch_bounds__(kTsThreads) void twoshot_ar(ArArgs a, int r) {
    const unsigned row = blockIdx.x;
    const unsigned off = (blockIdx.y * kTsThreads) + threadIdx.x;
    const unsigned idx = (row * kRowPacks) + off;
    const unsigned soff = ((row / kTp2Ranks) * kTp2Ranks * kRowPacks) + off;
    const bool own = (row % kTp2Ranks) == static_cast<unsigned>(r);
    Lamport<2> f(a.flags);
    auto* sloc = f.cur(a.loc);
    Pack v{a.vals[idx]};
    Pack res{};
    sanitize(v);
    (own ? sloc : f.cur(a.peers[1 - r]))[soff + (static_cast<unsigned>(r) * kRowPacks)] = v.u;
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
             {(gridDim.x + (gridDim.x % kTp2Ranks)) * kRowBytes, gridDim.x * kRowBytes});
}

template <int R> __global__ __launch_bounds__(kRowPacks) void oneshot_ar_tp4(ArArgs a) {
    const unsigned num_rows = a.num_rows;
    const unsigned off = (blockIdx.y * blockDim.x) + threadIdx.x;
    Lamport<1> f(a.flags);
    auto* mc_cur = f.cur(a.mc);
    auto* loc_cur = f.cur(a.loc);
    Pack v0{};
    for (unsigned row = blockIdx.x; row < num_rows; row += gridDim.x) {
        const unsigned idx = (row * kRowPacks) + off;
        Pack v{a.vals[idx]};
        sanitize(v);
        if (row == blockIdx.x)
            v0 = v;
        store_mc(mc_cur + ((((std::size_t{row} * kMaxTpRanks) + R) * kRowPacks) + off), v.u);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
    if (blockIdx.y == 0 && threadIdx.x == 0)
        f.inc();
    f.clear(a.loc, 0), f.clear(a.loc, 1);
    for (unsigned row = blockIdx.x; row < num_rows; row += gridDim.x) {
        const unsigned idx = (row * kRowPacks) + off;
        Pack p[kMaxTpRanks]{};
        if (row == blockIdx.x) {
            p[R] = v0;
        } else {
            p[R].u = a.vals[idx];
            sanitize(p[R]);
        }
#pragma unroll
        for (int k = 0; k < kMaxTpRanks; ++k) {
            if (k != R) {
                const auto poff = ((((std::size_t{row} * kMaxTpRanks) + k) * kRowPacks) + off);
                while (!poll_pack(loc_cur + poff, p[k])) {
                }
            }
        }
        a.vals[idx] = add_packs4(p[0], p[1], p[2], p[3]).u;
    }
    f.rotate(gridDim.x, {num_rows * kMaxTpRanks * kRowBytes, 0});
}

__global__ __launch_bounds__(kTp4TsThreads) void twoshot_ar_tp4(ArArgs a, int r) {
    constexpr unsigned kPacksPerThread = kRowPacks / kTp4TsThreads;
    const unsigned num_rows = a.num_rows;
    Lamport<2> f(a.flags);
    auto* sloc = f.cur(a.loc);
    auto* mc_s1 = f.cur(a.mc, 1);
    auto* loc_s1 = f.cur(a.loc, 1);
    const std::size_t r_off = static_cast<std::size_t>(r) * kRowPacks;
    for (unsigned row = blockIdx.x; row < num_rows; row += gridDim.x) {
        const unsigned owner = row % kMaxTpRanks;
        const std::size_t soff = std::size_t{row / kMaxTpRanks} * kMaxTpRanks * kRowPacks;
        auto* dst = f.cur(a.peers[owner]) + soff + r_off;
#pragma unroll
        for (unsigned p = 0; p < kPacksPerThread; ++p) {
            const unsigned off = threadIdx.x + (p * kTp4TsThreads);
            Pack v{a.vals[(std::size_t{row} * kRowPacks) + off]};
            sanitize(v);
            dst[off] = v.u;
        }
    }
    f.clear(a.loc, 0);
    for (unsigned row = blockIdx.x; row < num_rows; row += gridDim.x) {
        if ((row % kMaxTpRanks) != static_cast<unsigned>(r))
            continue;
        const std::size_t soff = std::size_t{row / kMaxTpRanks} * kMaxTpRanks * kRowPacks;
#pragma unroll
        for (unsigned p = 0; p < kPacksPerThread; ++p) {
            const unsigned off = threadIdx.x + (p * kTp4TsThreads);
            Pack vals[kMaxTpRanks]{};
#pragma unroll
            for (int k = 0; k < kMaxTpRanks; ++k) {
                const std::size_t koff = static_cast<std::size_t>(k) * kRowPacks;
                while (!poll_pack(sloc + soff + koff + off, vals[k])) {
                }
            }
            auto red = add_packs4(vals[0], vals[1], vals[2], vals[3]);
            sanitize(red);
            store_mc(mc_s1 + (std::size_t{row} * kRowPacks) + off, red.u);
        }
    }
    f.clear(a.loc, 1), f.arrive();
    for (unsigned row = blockIdx.x; row < num_rows; row += gridDim.x) {
#pragma unroll
        for (unsigned p = 0; p < kPacksPerThread; ++p) {
            const unsigned off = threadIdx.x + (p * kTp4TsThreads);
            const std::size_t idx = (std::size_t{row} * kRowPacks) + off;
            Pack res{};
            while (!poll_pack(loc_s1 + idx, res)) {
            }
            a.vals[idx] = res.u;
        }
    }
    const unsigned s0_rows = ((num_rows + kMaxTpRanks - 1U) / kMaxTpRanks) * kMaxTpRanks;
    f.rotate(gridDim.x, {s0_rows * kRowBytes, num_rows * kRowBytes});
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
    void* loc;
    void* mc;
    LamportState* flags;
    SglangGpuRmsRowV2 entries[MaxRows];
    std::uint64_t* rej;
    std::uint64_t epoch;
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
        const unsigned pk = threadIdx.x + (i * kBlockThreads);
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
__launch_bounds__(kBlockThreads) void rn_kernel(const __grid_constant__ RnArgs<MaxRows> p) {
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
        const unsigned pk = threadIdx.x + (i * kBlockThreads);
        if (pk < kRowPacks) {
            vals[i].u = reinterpret_cast<const uint4*>(branch)[pk];
            sanitize(vals[i]);
            store_mc(f.cur(p.mc) + ((((row * kTp2Ranks) + R) * kRowPacks) + pk), vals[i].u);
            const auto lane = std::size_t{pk} * kPack;
            stage_rms_vector_async(static_cast<const Bf16*>(out.residual) + lane, rval + lane);
            stage_rms_vector_async(p.gain + lane, gval + lane);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    f.arrive(), f.clear(p.loc, 0), f.clear(p.loc, 1);
    const auto* const peer = f.cur(p.loc) + (((row * kTp2Ranks) + (1 - R)) * kRowPacks);
    if (!finish_rn_poll<R, cancel>(peer, vals, bval, branch, p.rej, p.epoch))
        return;
    rms_quantize_staged_packed({reinterpret_cast<Bf16*>(bval), rval, gval}, out);
    f.rotate(gridDim.x, {gridDim.x * kTp2Ranks * kRowBytes, 0});
}

bool aln(const void* p, std::size_t a) {
    return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % a == 0;
}

template <typename K> bool rn_ready(int mps, K k, int rows) {
    cudaFuncAttributes a{};
    int res = 0;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess || a.maxThreadsPerBlock < kBlockThreads ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&res, k, kBlockThreads, 0) != cudaSuccess)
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
    cudaStreamCaptureStatus cap[kMaxTpRanks];
    unsigned long long cid[kMaxTpRanks]{};
    for (int r = 0; r < m.num_ranks; ++r) {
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
    for (int r = 1; r < m.num_ranks; ++r)
        if (cap[0] != cap[r] || (active && (cid[0] == 0 || cid[0] != cid[r])))
            throw std::invalid_argument("MNNVL requires one capture across all ranks.");
    return active;
}

bool valid_rn(void* const bufs[], const cudaStream_t st[], const SglangGpuRmsRowV2* const rows[],
              const void* const gains[], int w) {
    for (int r = 0; r < kTp2Ranks; ++r) {
        if (st[r] == nullptr || rows[r] == nullptr || !aln(bufs[r], 16) || !aln(gains[r], 16))
            return false;
        for (int i = 0; i < w; ++i) {
            const auto& x = rows[r][i];
            if (!aln(x.residual, 16) || !aln(x.normalized, alignof(Bf16)) ||
                !aln(x.fp8_values, alignof(uint2)) || !aln(x.fp8_scales, alignof(float)))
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
        for (int p = 0; p < kTp2Ranks; ++p)
            (void)cudaStreamSynchronize(st[p]);
    }
    throw std::runtime_error(cudaGetErrorString(err));
}

template <int MaxRows>
bool launch_rn(MnnvlAllReduce& m, void* const bufs[], const cudaStream_t st[],
               const SglangGpuRmsRowV2* const rows[], const void* const gains[], int w) {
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
    for (int r = 0; r < kTp2Ranks; ++r) {
        RnArgs<MaxRows> a{};
        a.branch = static_cast<Bf16*>(bufs[r]), a.gain = static_cast<const Bf16*>(gains[r]);
        a.loc = reinterpret_cast<void*>(m.uc_ptrs[r]), a.mc = reinterpret_cast<void*>(m.mc_va);
        a.flags = m.flags[r], a.rej = ep != 0 ? m.wide_device_word : nullptr, a.epoch = ep;
        std::memcpy(a.entries, rows[r], static_cast<std::size_t>(w) * sizeof(rows[r][0]));
        auto err = cudaSetDevice(m.devices[r]);
        if (err == cudaSuccess) {
            void* args[]{&a};
            err = cudaLaunchKernel(ks[r], w, kBlockThreads, args, 0, st[r]);
        }
        if (err != cudaSuccess)
            fail_rn(m, st, err, cap, ep, r);
    }
    return true;
}

cudaError_t launch_tp4_oneshot(const cudaLaunchConfig_t& cfg, const ArArgs& a, int r) {
    switch (r) {
    case 0:
        return cudaLaunchKernelEx(&cfg, oneshot_ar_tp4<0>, a);
    case 1:
        return cudaLaunchKernelEx(&cfg, oneshot_ar_tp4<1>, a);
    case 2:
        return cudaLaunchKernelEx(&cfg, oneshot_ar_tp4<2>, a);
    default:
        return cudaLaunchKernelEx(&cfg, oneshot_ar_tp4<3>, a);
    }
}
}

bool MnnvlAllReduce::supports_twoshot(std::size_t elements) const noexcept {
    return !failed && twoshot_supported && elements > max_elements &&
           elements <= twoshot_max_elements && elements % kTokenDim == 0;
}

void MnnvlAllReduce::init_lamport() {
    const std::uint64_t usable = allocation_size - kSignalPad;
    const std::uint64_t per = usable / kNumLamportBuffers / kBufferAlignment * kBufferAlignment;
    if (per > 0xFFFFFFFFULL)
        throw std::runtime_error("Workspace exceeds Lamport width.");
    buffer_size_bytes = static_cast<std::uint32_t>(per);
    const std::size_t ts_req =
        num_ranks == kTp2Ranks ? kTwoshotBufferBytes : kTp4TwoshotBufferBytes;
    twoshot_supported = per >= ts_req;
    const auto foff = round_up(usable, kBufferAlignment);
    const CallerDevice scope;
    for (int r = 0; r < num_ranks; ++r) {
        select_device(devices[r], "Select rank device");
        flags[r] = reinterpret_cast<LamportState*>(uc_ptrs[r] + foff);
        init_lamport_k<<<256, 256>>>(reinterpret_cast<std::uint32_t*>(uc_ptrs[r]),
                                     usable / sizeof(std::uint32_t), flags[r], buffer_size_bytes);
        check_cuda(cudaGetLastError(), "Init Lamport");
    }
    max_oneshot_blocks = 0;
    max_twoshot_blocks = 0;
    for (int r = 0; r < num_ranks; ++r) {
        select_device(devices[r], "Select rank device");
        check_cuda(cudaDeviceSynchronize(), "Sync");
        if (num_ranks == kTp2Ranks) {
            int act = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&act, twoshot_ar, kTsThreads, 0) !=
                cudaSuccess)
                (void)cudaGetLastError(), twoshot_supported = false;
            else
                twoshot_supported &= act * multiprocessors[r] >= kTsGrid;
            rn_ok[0] &=
                rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 10> : rn_kernel<1, 10>, 10);
            rn_ok[1] &=
                rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 40> : rn_kernel<1, 40>, 40);
            rn_ok[2] &=
                rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 80> : rn_kernel<1, 80>, 80);
        } else {
            int os_act = 0;
            int ts_act = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&os_act, oneshot_ar_tp4<0>, kRowPacks,
                                                              0) != cudaSuccess ||
                os_act <= 0)
                throw std::runtime_error("TP4 oneshot occupancy unavailable.");
            const int os_blk = os_act * multiprocessors[r];
            max_oneshot_blocks = r == 0 ? os_blk : std::min(max_oneshot_blocks, os_blk);
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ts_act, twoshot_ar_tp4,
                                                              kTp4TsThreads, 0) != cudaSuccess ||
                ts_act <= 0) {
                (void)cudaGetLastError(), twoshot_supported = false;
            } else {
                const int ts_blk = ts_act * multiprocessors[r];
                max_twoshot_blocks = r == 0 ? ts_blk : std::min(max_twoshot_blocks, ts_blk);
            }
        }
    }
    if (num_ranks == kMaxTpRanks) {
        if (per < kTp4OneshotBufferBytes)
            throw std::runtime_error("TP4 Lamport workspace too small for oneshot.");
        twoshot_supported &= max_twoshot_blocks > 0;
    }
}

void MnnvlAllReduce::allreduce_bf16(void* const bufs[], const cudaStream_t ss[], std::size_t n,
                                    bool two_shot) {
    if (n == 0 || n % kTokenDim != 0 || (!two_shot && n > max_elements) ||
        (two_shot && !supports_twoshot(n)) || bufs == nullptr || ss == nullptr)
        throw std::invalid_argument("Invalid MNNVL allreduce arguments.");
    for (int r = 0; r < num_ranks; ++r)
        if (bufs[r] == nullptr || ss[r] == nullptr)
            throw std::invalid_argument("Invalid MNNVL allreduce arguments.");
    const bool cap = preflight(*this, bufs, ss);
    const int toks = static_cast<int>(n / kTokenDim);
    const CallerDevice scope;
    for (int r = 0; r < num_ranks; ++r) {
        auto err = cudaSetDevice(devices[r]);
        if (err == cudaSuccess) {
            ArArgs a{};
            a.vals = reinterpret_cast<uint4*>(bufs[r]), a.loc = reinterpret_cast<void*>(uc_ptrs[r]);
            for (int k = 0; k < num_ranks; ++k)
                a.peers[k] = reinterpret_cast<void*>(uc_ptrs[k]);
            a.mc = reinterpret_cast<void*>(mc_va), a.flags = flags[r];
            a.num_rows = static_cast<unsigned>(toks);
            cudaLaunchConfig_t cfg{};
            cfg.stream = ss[r];
            if (num_ranks == kTp2Ranks) {
                if (two_shot) {
                    cfg.gridDim = dim3(toks, kTsBlocks), cfg.blockDim = dim3(kTsThreads);
                    err = cudaLaunchKernelEx(&cfg, twoshot_ar, a, r);
                } else {
                    int cl = 8;
                    while (toks * cl > min_mps && cl > 1)
                        cl /= 2;
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeClusterDimension;
                    attr.val.clusterDim = {1, static_cast<unsigned>(cl), 1};
                    cfg.gridDim = dim3(toks, cl), cfg.blockDim = dim3(kRowPacks / cl);
                    cfg.attrs = &attr, cfg.numAttrs = 1;
                    err = r == 0 ? cudaLaunchKernelEx(&cfg, oneshot_ar<0>, a)
                                 : cudaLaunchKernelEx(&cfg, oneshot_ar<1>, a);
                }
            } else if (two_shot) {
                const int gx = std::min(toks, max_twoshot_blocks);
                cfg.gridDim = dim3(gx, 1), cfg.blockDim = dim3(kTp4TsThreads);
                err = cudaLaunchKernelEx(&cfg, twoshot_ar_tp4, a, r);
            } else {
                int cl = 1;
                int gx = std::min(toks, max_oneshot_blocks);
                if (toks <= min_mps) {
                    cl = 8;
                    while (toks * cl > min_mps && cl > 1)
                        cl /= 2;
                    gx = toks;
                }
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeClusterDimension;
                attr.val.clusterDim = {1, static_cast<unsigned>(cl), 1};
                cfg.gridDim = dim3(gx, cl), cfg.blockDim = dim3(kRowPacks / cl);
                cfg.attrs = &attr, cfg.numAttrs = 1;
                err = launch_tp4_oneshot(cfg, a, r);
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
                                      const SglangGpuRmsRowV2* const rows[],
                                      const void* const gains[], int rc) {
    if (num_ranks != kTp2Ranks || rc <= 0 || rc > 80)
        return false;
    if (rc <= kNarrow)
        return launch_rn<kNarrow>(*this, bufs, ss, rows, gains, rc);
    if (rc <= 40)
        return launch_rn<40>(*this, bufs, ss, rows, gains, rc);
    return launch_rn<80>(*this, bufs, ss, rows, gains, rc);
}

}
