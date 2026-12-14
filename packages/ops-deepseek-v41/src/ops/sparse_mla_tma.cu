#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <cuda.h>
#include <cuda/std/bit>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
namespace sglang::deepseek_v41::detail {
namespace {
using cuda::std::bit_cast;
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using sz = size_t;
constexpr u32 kH = 64, kD = 512, kTS = 32, kRope = 64, kGH = 8, kSplitMax = 592, kMaxSp = 10,
              kFM = 0xFFFFFFFFU;
constexpr int32_t kDec = SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
constexpr float kL2E = 1.4426950408889634074F;
constexpr sz kSplitO = sz{kSplitMax} * kH * kD, kSplitL = sz{kSplitMax} * kH;
template <class T, class U> __host__ __device__ __forceinline__ T as(U x) {
    return static_cast<T>(x);
}
template <class T, class U> __host__ __device__ __forceinline__ T rc(U p) {
    return reinterpret_cast<T>(p);
}
template <int Op> __device__ float2 f2_op(float2 a, float2 b, float2 c = float2{0.0F, 0.0F}) {
    const u64 x = bit_cast<u64>(a);
    const u64 y = bit_cast<u64>(b);
    u64 r = 0;
    if constexpr (Op == 1)
        asm volatile("mul.f32x2 %0,%1,%2;" : "=l"(r) : "l"(x), "l"(y));
    else
        asm volatile("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(r) : "l"(x), "l"(y), "l"(bit_cast<u64>(c)));
    return bit_cast<float2>(r);
}
__device__ __forceinline__ float2 rot_f2(float2 x, float c, float s) {
    return f2_op<2>({x.x, x.x}, {c, s}, {-x.y * s, x.y * c});
}
template <u32 H> __device__ __forceinline__ sz out_off(u32 row, u32 hd, u32 dim) {
    return (sz{row} * H * kD) + (sz{hd / kGH} * kGH * kD) + (sz{hd % kGH} * kTS) + (sz{dim} * kGH);
}
template <u32 H>
__device__ void comb_w(const MlaCombineArgs& p, uint2 rh, float (&w)[kGH][kMaxSp], u32 (&ok)[kGH]) {
    const u32 tx = threadIdx.x;
    float m = -CUDART_INF_F;
    for (u32 s = 0; s < p.num_splits; ++s) {
        w[tx][s] = __ldg(p.part_lse + (((sz{rh.x} * p.num_splits) + s) * H) + rh.y + tx);
        m = fmaxf(m, w[tx][s]);
    }
    ok[tx] = as<u32>(m > -CUDART_INF_F);
    if (m <= -CUDART_INF_F)
        return;
    const float sk = p.sink != nullptr ? __ldg(p.sink + rh.y + tx) * kL2E : -CUDART_INF_F;
    const float ma = fmaxf(m, sk);
    float den = sk > -CUDART_INF_F ? exp2f(sk - ma) : 0.0F;
    for (u32 s = 0; s < p.num_splits; ++s) {
        w[tx][s] = w[tx][s] > -CUDART_INF_F ? exp2f(w[tx][s] - ma) : 0.0F;
        den += w[tx][s];
    }
    const float inv = den > 0.0F ? __fdividef(1.0F, den) : 0.0F;
    for (u32 s = 0; s < p.num_splits; ++s)
        w[tx][s] *= inv;
}
template <u32 H>
__global__ void __launch_bounds__(256) combine_kern(__grid_constant__ const MlaCombineArgs p) {
    __shared__ float sw[kGH][kMaxSp];
    __shared__ u32 shas[kGH];
    asm volatile("griddepcontrol.wait;" : : : "memory");
    if (threadIdx.x < kGH)
        comb_w<H>(p, {blockIdx.x, blockIdx.y * kGH}, sw, shas);
    __syncthreads();
    const u32 w = threadIdx.x / 32;
    const u32 l = threadIdx.x % 32;
    const u32 hd = (blockIdx.y * kGH) + w;
    const u32 dt = l / 2;
    const u32 hf = l & 1U;
    float2 a[8] = {};
    if (shas[w] != 0U) {
        const sz o0 =
            (((sz{blockIdx.x} * p.num_splits * H) + hd) * kD) + (sz{dt} * kTS) + (sz{hf} * 16);
        for (u32 s = 0; s < p.num_splits; ++s)
            if (const float ws = sw[w][s]; ws != 0.0F) {
                const auto* src = rc<const float4*>(p.part_o + o0 + (sz{s} * H * kD));
#pragma unroll
                for (sz i = 0; i < 4; ++i) {
                    const float4 v = __ldg(src + i);
                    a[i * 2] = f2_op<2>({v.x, v.y}, {ws, ws}, a[i * 2]);
                    a[(i * 2) + 1] = f2_op<2>({v.z, v.w}, {ws, ws}, a[(i * 2) + 1]);
                }
            }
        if (dt >= 14) {
            const float* t =
                p.rotary + (((dt - 14) * 16) + (hf * 8)) +
                (sz{p.spans[blockIdx.x].attention_phase == kDec ? blockIdx.x : 0U} * kRope);
#pragma unroll
            for (u32 i = 0; i < 8; ++i)
                a[i] = rot_f2(a[i], __ldg(t + i), -__ldg(t + 32 + i));
        }
    }
    float am = 0.0F;
#pragma unroll
    for (const auto& v : a)
        am = fmaxf(am, fmaxf(fabsf(v.x), fabsf(v.y)));
    am = fmaxf(am, __shfl_xor_sync(kFM, am, 1));
    const int exp = as<int>((__float_as_uint(fmaxf(1e-4F, am) / 448.0F) - 1U) >> 23) - 126;
    const float mul = __uint_as_float(as<u32>(127 - exp) << 23);
    alignas(16) __nv_fp8x2_storage_t pk[8];
#pragma unroll
    for (u32 i = 0; i < 8; ++i)
        pk[i] = __nv_cvt_float2_to_fp8x2(f2_op<1>(a[i], {mul, mul}), __NV_SATFINITE, __NV_E4M3);
    *rc<uint4*>(p.output + out_off<H>(blockIdx.x, hd, dt * kTS) + (sz{hf} * 16)) =
        *rc<const uint4*>(pk);
    if (hf == 0U)
        rc<u8*>(p.scales + (sz{blockIdx.x} * H * 4) +
                (sz{hd / kGH} * 32))[(hd % kGH) + (dt * kGH)] = as<u8>(exp + 127);
}
struct MlaTmaKey {
    u64 ptr, rows, meta;
    bool operator==(const MlaTmaKey&) const = default;
    sz operator()(const MlaTmaKey& k) const noexcept {
        return k.ptr ^ (k.rows + 0x9e3779b97f4a7c15ULL + (k.ptr << 6) + (k.ptr >> 2)) ^ k.meta;
    }
};
}
cudaError_t mla_split_buf(int dev, float*& po, float*& pl) {
    static std::mutex mu;
    static std::array<std::unique_ptr<float, decltype([](float* p) { cudaFree(p); })>, 64> pool;
    if (dev < 0 || dev >= 64)
        return cudaErrorInvalidDevice;
    const std::scoped_lock lock(mu);
    if (auto& slot = pool[as<sz>(dev)]; !slot) {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const auto ex = cudaThreadExchangeStreamCaptureMode(&mode);
        float* buf = nullptr;
        const auto st = cudaMalloc(&buf, (kSplitO + kSplitL) * sizeof(float));
        if (ex == cudaSuccess)
            as<void>(cudaThreadExchangeStreamCaptureMode(&mode));
        if (st != cudaSuccess)
            return st;
        slot.reset(buf);
    }
    po = pool[as<sz>(dev)].get();
    pl = po + kSplitO;
    return cudaSuccess;
}
cudaError_t mla_encode_tma(void* dst, MlaTmaSpec spec) {
    static std::mutex mu;
    static std::unordered_map<MlaTmaKey, CUtensorMap, MlaTmaKey> cache;
    const MlaTmaKey key{
        as<u64>(rc<uintptr_t>(spec.ptr)),
        spec.rows,
        (u64{spec.width} << 16) | (u64{spec.tile} << 1) | u64{spec.bf16},
    };
    const std::scoped_lock lock(mu);
    if (const auto it = cache.find(key); it != cache.end()) {
        *static_cast<CUtensorMap*>(dst) = it->second;
        return cudaSuccess;
    }
    const u64 ss[] = {spec.width, spec.rows, spec.width * (spec.bf16 ? 2ULL : 4ULL)};
    const u32 te[2][2] = {{spec.tile, 1}, {1, 1}};
    CUtensorMap m{};
    if (cuTensorMapEncodeTiled(
            &m, spec.bf16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
            rc<void*>(rc<CUdeviceptr>(spec.ptr)), ss, ss + 2, te[0], te[1],
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            spec.bf16 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (cache.size() >= 2048)
        cache.clear();
    cache.emplace(key, m);
    *static_cast<CUtensorMap*>(dst) = m;
    return cudaSuccess;
}
cudaError_t launch_mla_combine(const MlaCombineArgs& args, int32_t rows, uint32_t heads,
                               cudaStream_t s) {
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t cfg{dim3(as<u32>(rows), heads / kGH), 256, 0, s, &pdl, 1};
    if (heads == 16)
        return cudaLaunchKernelEx(&cfg, combine_kern<16>, args);
    if (heads == 32)
        return cudaLaunchKernelEx(&cfg, combine_kern<32>, args);
    return heads == kH ? cudaLaunchKernelEx(&cfg, combine_kern<kH>, args) : cudaErrorInvalidValue;
}
}
