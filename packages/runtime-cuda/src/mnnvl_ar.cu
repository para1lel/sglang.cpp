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

constexpr int kTp4OsMaxBlock = 512;
constexpr int kTp4TsMaxBlock = 256;
constexpr int kNarrow = 10;
constexpr int kPack = sizeof(uint4) / kElementSize;
constexpr std::uint32_t kSentinel = 0x80000000U;
constexpr unsigned kRowBytes = kTokenDim * kElementSize;
constexpr int kRowPacks = kTokenDim / kPack;
constexpr int kPerThread = (kRowPacks + kBlockThreads - 1) / kBlockThreads;
static_assert(kRnMaxRows % kTp2Ranks == 0 && kRowPacks % kTp2Ranks == 0 &&
              kRowPacks % kMaxTpRanks == 0 && kTp2TwoshotRows % kTp2Ranks == 0 &&
              kTp4TwoshotRows % kMaxTpRanks == 0 && kTokenDim % kBlockThreads == 0 &&
              kTokenDim % kFp8GroupSize == 0);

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
        state->layout = {
            static_cast<unsigned>((lay.x + 1U) % kNumLamportBuffers),
            lay.x,
            lay.z,
            Stages,
        };
        state->dirty_bytes = next_dirty;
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
    void* loc;
    void* peers[kMaxTpRanks];
    void* mc;
    LamportState* flags;
    unsigned num_rows;
};

__device__ __forceinline__ std::uint32_t sanitize_pair(std::uint32_t w) {
    const std::uint32_t nz = w & 0x7FFF7FFFU;
    const std::uint32_t keep = (nz + 0x7FFF7FFFU) & 0x80008000U;
    return nz | (w & keep);
}

__device__ __forceinline__ uint4 sanitize_u4(uint4 v) {
    return {sanitize_pair(v.x), sanitize_pair(v.y), sanitize_pair(v.z), sanitize_pair(v.w)};
}

__device__ __forceinline__ std::uint32_t add_pair2(std::uint32_t a, std::uint32_t b) {
    const float lo = __uint_as_float(a << 16) + __uint_as_float(b << 16);
    const float hi = __uint_as_float(a & 0xFFFF0000U) + __uint_as_float(b & 0xFFFF0000U);
    std::uint32_t out = 0;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint4 add_u4_2(uint4 p0, uint4 p1) {
    return {
        add_pair2(p0.x, p1.x),
        add_pair2(p0.y, p1.y),
        add_pair2(p0.z, p1.z),
        add_pair2(p0.w, p1.w),
    };
}

__device__ __forceinline__ std::uint32_t add_pair4(std::uint32_t a, std::uint32_t b,
                                                   std::uint32_t c, std::uint32_t d) {
    const float lo =
        (((__uint_as_float(a << 16) + __uint_as_float(b << 16)) + __uint_as_float(c << 16)) +
         __uint_as_float(d << 16));
    const float hi = (((__uint_as_float(a & 0xFFFF0000U) + __uint_as_float(b & 0xFFFF0000U)) +
                       __uint_as_float(c & 0xFFFF0000U)) +
                      __uint_as_float(d & 0xFFFF0000U));
    std::uint32_t out = 0;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint4 add_u4_4(uint4 p0, uint4 p1, uint4 p2, uint4 p3) {
    return {
        add_pair4(p0.x, p1.x, p2.x, p3.x),
        add_pair4(p0.y, p1.y, p2.y, p3.y),
        add_pair4(p0.z, p1.z, p2.z, p3.z),
        add_pair4(p0.w, p1.w, p2.w, p3.w),
    };
}

__device__ __forceinline__ uint4 ld_vol_u4(const uint4* a) {
    uint4 p{};
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w)
                 : "l"(a)
                 : "memory");
    return p;
}

__device__ __forceinline__ bool ready_u4(uint4 p) {
    return p.x != kSentinel && p.y != kSentinel && p.z != kSentinel && p.w != kSentinel;
}

__device__ __forceinline__ void poll3_parallel(const uint4* a1, const uint4* a2, const uint4* a3,
                                               uint4& p1, uint4& p2, uint4& p3) {
    p1 = ld_vol_u4(a1);
    p2 = ld_vol_u4(a2);
    p3 = ld_vol_u4(a3);
    while (!ready_u4(p1))
        p1 = ld_vol_u4(a1);
    while (!ready_u4(p2))
        p2 = ld_vol_u4(a2);
    while (!ready_u4(p3))
        p3 = ld_vol_u4(a3);
}

template <int Stages>
__device__ __forceinline__ void tp4_clear_stage(const Lamport<Stages>& f, void* base, unsigned st) {
    if (st >= f.lay.w)
        return;
    const std::size_t cap = f.lay.z / sizeof(uint4);
    auto* d = static_cast<uint4*>(base) + (f.lay.y * cap) + (st * (cap / 2));
    const unsigned n = (st == 0 ? f.dirty.x : f.dirty.y) / sizeof(uint4);
    const unsigned tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    if ((reinterpret_cast<std::uintptr_t>(d) & 31U) == 0U && (n & 1U) == 0U) {
        const unsigned n2 = n >> 1;
        const std::uint32_t s = kSentinel;
        for (unsigned i = tid; i < n2; i += stride)
            asm volatile(
                "st.global.v8.u32 [%0], {%1, %1, %1, %1, %1, %1, %1, %1};" ::"l"(d + (i << 1)),
                "r"(s)
                : "memory");
    } else {
        constexpr uint4 s{kSentinel, kSentinel, kSentinel, kSentinel};
        for (unsigned i = tid; i < n; i += stride)
            d[i] = s;
    }
}

__device__ __forceinline__ void tp4_arrive(LamportState* state) {
    const unsigned t = (blockDim.x + 31U) & ~31U;
    if (t <= 32U) {
        __syncwarp();
        if (threadIdx.x == 0)
            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" ::"l"(&state->arrivals),
                         "r"(1)
                         : "memory");
        return;
    }
    if (threadIdx.x < 32U) {
        asm volatile("barrier.cta.sync 1, %0;" ::"r"(t) : "memory");
        if (threadIdx.x == 0)
            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" ::"l"(&state->arrivals),
                         "r"(1)
                         : "memory");
    } else {
        asm volatile("barrier.cta.arrive 1, %0;" ::"r"(t) : "memory");
    }
}

template <int R> __global__ __launch_bounds__(kTp4OsMaxBlock) void oneshot_ar_tp2(ArArgs a) {
    asm volatile("griddepcontrol.wait;");
    const unsigned total = a.num_rows * kRowPacks;
    const unsigned tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    Lamport<1> f(a.flags);
    auto* loc_cur = f.cur(a.loc);

    constexpr int p1 = 1 - R;
    uint4 v0{};
    auto* dst1 = f.cur(a.peers[p1]);
    for (unsigned idx = tid; idx < total; idx += stride) {
        const uint4 v = sanitize_u4(a.vals[idx]);
        if (idx == tid)
            v0 = v;
        dst1[idx] = v;
    }
    tp4_arrive(a.flags);
    tp4_clear_stage(f, a.loc, 0);
    tp4_clear_stage(f, a.loc, 1);

    for (unsigned idx = tid; idx < total; idx += stride) {
        uint4 p[kTp2Ranks];
        p[R] = idx == tid ? v0 : sanitize_u4(a.vals[idx]);
        p[p1] = ld_vol_u4(loc_cur + idx);
        while (!ready_u4(p[p1]))
            p[p1] = ld_vol_u4(loc_cur + idx);
        a.vals[idx] = add_u4_2(p[0], p[1]);
    }
    f.rotate(gridDim.x, {a.num_rows * kRowBytes, 0U});
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
}

template <int R> __global__ __launch_bounds__(kTp4TsMaxBlock) void twoshot_ar_tp2(ArArgs a) {
    asm volatile("griddepcontrol.wait;");
    const unsigned total = a.num_rows * kRowPacks;
    const unsigned slice = total >> 1;
    const unsigned tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    Lamport<2> f(a.flags);
    auto* sloc = f.cur(a.loc, 0);
    auto* loc_s1 = f.cur(a.loc, 1);

    constexpr int p1 = 1 - R;
    auto* dst1 = f.cur(a.peers[p1], 0);
    const unsigned base1 = p1 * slice;
    for (unsigned i = tid; i < slice; i += stride)
        dst1[i] = sanitize_u4(a.vals[base1 + i]);
    tp4_arrive(a.flags);
    tp4_clear_stage(f, a.loc, 0);

    const unsigned my_base = R * slice;
    auto* b1 = f.cur(a.peers[p1], 1);
    for (unsigned i = tid; i < slice; i += stride) {
        uint4 p[kTp2Ranks];
        p[R] = sanitize_u4(a.vals[my_base + i]);
        p[p1] = ld_vol_u4(sloc + i);
        while (!ready_u4(p[p1]))
            p[p1] = ld_vol_u4(sloc + i);
        const uint4 red = sanitize_u4(add_u4_2(p[0], p[1]));
        a.vals[my_base + i] = red;
        b1[i] = red;
    }
    tp4_clear_stage(f, a.loc, 1);

    for (unsigned i = tid; i < slice; i += stride) {
        uint4 r1 = ld_vol_u4(loc_s1 + i);
        while (!ready_u4(r1))
            r1 = ld_vol_u4(loc_s1 + i);
        a.vals[base1 + i] = r1;
    }
    const unsigned bytes = slice * static_cast<unsigned>(sizeof(uint4));
    f.rotate(gridDim.x, {bytes, bytes});
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
}

template <int R> __global__ __launch_bounds__(kTp4OsMaxBlock) void oneshot_ar_tp4(ArArgs a) {
    asm volatile("griddepcontrol.wait;");
    const unsigned total = a.num_rows * kRowPacks;
    const unsigned tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    Lamport<1> f(a.flags);
    auto* loc_cur = f.cur(a.loc);

    constexpr int p1 = (R + 1) % kMaxTpRanks;
    constexpr int p2 = (R + 2) % kMaxTpRanks;
    constexpr int p3 = (R + 3) % kMaxTpRanks;
    constexpr unsigned s1 = R < p1 ? R : R - 1;
    constexpr unsigned s2 = R < p2 ? R : R - 1;
    constexpr unsigned s3 = R < p3 ? R : R - 1;
    constexpr unsigned rs1 = p1 < R ? p1 : p1 - 1;
    constexpr unsigned rs2 = p2 < R ? p2 : p2 - 1;
    constexpr unsigned rs3 = p3 < R ? p3 : p3 - 1;

    uint4 v0{};
    auto* dst1 = f.cur(a.peers[p1]) + (std::size_t{s1} * total);
    auto* dst2 = f.cur(a.peers[p2]) + (std::size_t{s2} * total);
    auto* dst3 = f.cur(a.peers[p3]) + (std::size_t{s3} * total);
    for (unsigned idx = tid; idx < total; idx += stride) {
        const uint4 v = sanitize_u4(a.vals[idx]);
        if (idx == tid)
            v0 = v;
        dst1[idx] = v;
        dst2[idx] = v;
        dst3[idx] = v;
    }
    tp4_arrive(a.flags);
    tp4_clear_stage(f, a.loc, 0);
    tp4_clear_stage(f, a.loc, 1);

    const auto* src1 = loc_cur + (std::size_t{rs1} * total);
    const auto* src2 = loc_cur + (std::size_t{rs2} * total);
    const auto* src3 = loc_cur + (std::size_t{rs3} * total);
    for (unsigned idx = tid; idx < total; idx += stride) {
        uint4 p[kMaxTpRanks];
        p[R] = idx == tid ? v0 : sanitize_u4(a.vals[idx]);
        poll3_parallel(src1 + idx, src2 + idx, src3 + idx, p[p1], p[p2], p[p3]);
        a.vals[idx] = add_u4_4(p[0], p[1], p[2], p[3]);
    }
    f.rotate(gridDim.x, {a.num_rows * 3U * kRowBytes, 0U});
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
}

template <int R> __global__ __launch_bounds__(kTp4TsMaxBlock) void twoshot_ar_tp4(ArArgs a) {
    asm volatile("griddepcontrol.wait;");
    const unsigned total = a.num_rows * kRowPacks;
    const unsigned slice = total >> 2;
    const unsigned tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    Lamport<2> f(a.flags);
    auto* sloc = f.cur(a.loc, 0);
    auto* loc_s1 = f.cur(a.loc, 1);

    constexpr int p1 = (R + 1) % kMaxTpRanks;
    constexpr int p2 = (R + 2) % kMaxTpRanks;
    constexpr int p3 = (R + 3) % kMaxTpRanks;
    constexpr unsigned s1 = R < p1 ? R : R - 1;
    constexpr unsigned s2 = R < p2 ? R : R - 1;
    constexpr unsigned s3 = R < p3 ? R : R - 1;
    constexpr unsigned rs1 = p1 < R ? p1 : p1 - 1;
    constexpr unsigned rs2 = p2 < R ? p2 : p2 - 1;
    constexpr unsigned rs3 = p3 < R ? p3 : p3 - 1;

    auto* dst1 = f.cur(a.peers[p1], 0) + (std::size_t{s1} * slice);
    auto* dst2 = f.cur(a.peers[p2], 0) + (std::size_t{s2} * slice);
    auto* dst3 = f.cur(a.peers[p3], 0) + (std::size_t{s3} * slice);
    const unsigned base1 = p1 * slice;
    const unsigned base2 = p2 * slice;
    const unsigned base3 = p3 * slice;
    for (unsigned i = tid; i < slice; i += stride) {
        dst1[i] = sanitize_u4(a.vals[base1 + i]);
        dst2[i] = sanitize_u4(a.vals[base2 + i]);
        dst3[i] = sanitize_u4(a.vals[base3 + i]);
    }
    tp4_arrive(a.flags);
    tp4_clear_stage(f, a.loc, 0);

    const unsigned my_base = R * slice;
    auto* b1 = f.cur(a.peers[p1], 1) + (std::size_t{s1} * slice);
    auto* b2 = f.cur(a.peers[p2], 1) + (std::size_t{s2} * slice);
    auto* b3 = f.cur(a.peers[p3], 1) + (std::size_t{s3} * slice);
    const auto* s0_1 = sloc + (std::size_t{rs1} * slice);
    const auto* s0_2 = sloc + (std::size_t{rs2} * slice);
    const auto* s0_3 = sloc + (std::size_t{rs3} * slice);
    for (unsigned i = tid; i < slice; i += stride) {
        uint4 p[kMaxTpRanks];
        p[R] = sanitize_u4(a.vals[my_base + i]);
        poll3_parallel(s0_1 + i, s0_2 + i, s0_3 + i, p[p1], p[p2], p[p3]);
        const uint4 red = sanitize_u4(add_u4_4(p[0], p[1], p[2], p[3]));
        a.vals[my_base + i] = red;
        b1[i] = red;
        b2[i] = red;
        b3[i] = red;
    }
    tp4_clear_stage(f, a.loc, 1);

    const auto* s1_1 = loc_s1 + (std::size_t{rs1} * slice);
    const auto* s1_2 = loc_s1 + (std::size_t{rs2} * slice);
    const auto* s1_3 = loc_s1 + (std::size_t{rs3} * slice);
    for (unsigned i = tid; i < slice; i += stride) {
        uint4 r1{};
        uint4 r2{};
        uint4 r3{};
        poll3_parallel(s1_1 + i, s1_2 + i, s1_3 + i, r1, r2, r3);
        a.vals[base1 + i] = r1;
        a.vals[base2 + i] = r2;
        a.vals[base3 + i] = r3;
    }
    const unsigned bytes = 3U * slice * static_cast<unsigned>(sizeof(uint4));
    f.rotate(gridDim.x, {bytes, bytes});
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;");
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
        slot == 2 ? (m.rn_ok[2] && m.buffer_size_bytes >= kRnMaxBufferBytes)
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

int tp4_os_block_dim(int toks) {
    if (toks <= 6)
        return 64;
    if (toks <= 12)
        return 128;
    if (toks <= 24)
        return 256;
    return kTp4OsMaxBlock;
}

cudaError_t launch_tp2_oneshot(const cudaLaunchConfig_t& cfg, const ArArgs& a, int r) {
    return r == 0 ? cudaLaunchKernelEx(&cfg, oneshot_ar_tp2<0>, a)
                  : cudaLaunchKernelEx(&cfg, oneshot_ar_tp2<1>, a);
}

cudaError_t launch_tp2_twoshot(const cudaLaunchConfig_t& cfg, const ArArgs& a, int r) {
    return r == 0 ? cudaLaunchKernelEx(&cfg, twoshot_ar_tp2<0>, a)
                  : cudaLaunchKernelEx(&cfg, twoshot_ar_tp2<1>, a);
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

cudaError_t launch_tp4_twoshot(const cudaLaunchConfig_t& cfg, const ArArgs& a, int r) {
    switch (r) {
    case 0:
        return cudaLaunchKernelEx(&cfg, twoshot_ar_tp4<0>, a);
    case 1:
        return cudaLaunchKernelEx(&cfg, twoshot_ar_tp4<1>, a);
    case 2:
        return cudaLaunchKernelEx(&cfg, twoshot_ar_tp4<2>, a);
    default:
        return cudaLaunchKernelEx(&cfg, twoshot_ar_tp4<3>, a);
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
        num_ranks == kTp2Ranks ? kTp2TwoshotBufferBytes : kTp4TwoshotBufferBytes;
    twoshot_supported = per >= ts_req;
    if (num_ranks == kTp2Ranks && twoshot_supported) {
        const std::size_t cap_rows = (per / kRowBytes) & ~std::size_t{1};
        twoshot_max_elements = std::min(kTp2TwoshotMaxRows, cap_rows) * kTokenDim;
    }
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
        int os_act = 0;
        int ts_act = 0;
        const auto os_err = num_ranks == kTp2Ranks
                                ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                      &os_act, oneshot_ar_tp2<0>, kTp4OsMaxBlock, 0)
                                : cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                      &os_act, oneshot_ar_tp4<0>, kTp4OsMaxBlock, 0);
        if (os_err != cudaSuccess || os_act <= 0)
            throw std::runtime_error("MNNVL oneshot occupancy unavailable.");
        const int os_blk = os_act * multiprocessors[r];
        max_oneshot_blocks = r == 0 ? os_blk : std::min(max_oneshot_blocks, os_blk);
        const auto ts_err = num_ranks == kTp2Ranks
                                ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                      &ts_act, twoshot_ar_tp2<0>, kTp4TsMaxBlock, 0)
                                : cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                      &ts_act, twoshot_ar_tp4<0>, kTp4TsMaxBlock, 0);
        if (ts_err != cudaSuccess || ts_act <= 0) {
            (void)cudaGetLastError(), twoshot_supported = false;
        } else {
            const int ts_blk = ts_act * multiprocessors[r];
            max_twoshot_blocks = r == 0 ? ts_blk : std::min(max_twoshot_blocks, ts_blk);
        }
        if (num_ranks == kTp2Ranks) {
            rn_ok[0] &=
                rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 10> : rn_kernel<1, 10>, 10);
            rn_ok[1] &=
                rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 40> : rn_kernel<1, 40>, 40);
            rn_ok[2] &=
                rn_ready(multiprocessors[r], r == 0 ? rn_kernel<0, 80> : rn_kernel<1, 80>, 80);
        }
    }
    const std::size_t os_req =
        num_ranks == kTp2Ranks ? kTp2OneshotBufferBytes : kTp4OneshotBufferBytes;
    if (per < os_req)
        throw std::runtime_error("MNNVL Lamport workspace too small for oneshot.");
    twoshot_supported &= max_twoshot_blocks > 0;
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
            if (two_shot) {
                const int slice = (toks * kRowPacks) / num_ranks;
                const int bdim = toks <= 192 ? 128 : kTp4TsMaxBlock;
                int mult = 4;
                if (toks <= 288)
                    mult = 1;
                else if (toks <= 512)
                    mult = 2;
                const int gcap = std::min(max_twoshot_blocks, mult * min_mps);
                const int gx = std::min(gcap, std::max(1, (slice + bdim - 1) / bdim));
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cfg.gridDim = dim3(gx, 1), cfg.blockDim = dim3(bdim);
                cfg.attrs = &attr, cfg.numAttrs = 1;
                err = num_ranks == kTp2Ranks ? launch_tp2_twoshot(cfg, a, r)
                                             : launch_tp4_twoshot(cfg, a, r);
            } else {
                const int total = toks * kRowPacks;
                const int bdim = tp4_os_block_dim(toks);
                const int gcap = std::min(min_mps, max_oneshot_blocks);
                const int gx = std::min(gcap, std::max(1, (total + bdim - 1) / bdim));
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cfg.gridDim = dim3(gx, 1), cfg.blockDim = dim3(bdim);
                cfg.attrs = &attr, cfg.numAttrs = 1;
                err = num_ranks == kTp2Ranks ? launch_tp2_oneshot(cfg, a, r)
                                             : launch_tp4_oneshot(cfg, a, r);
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
