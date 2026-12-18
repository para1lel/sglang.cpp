#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
namespace sglang::deepseek_v41::detail {
namespace {
using bf16 = __nv_bfloat16;
constexpr int kM = 16;
constexpr int kN = 32;
constexpr int kK = 64;
constexpr int kKw = 2;
struct SkinnyPtrs {
    const bf16* in;
    const bf16* w;
};
struct SkinnySlice {
    int r0, c0, n, cols, k;
    unsigned kw, ltid;
};
__device__ __forceinline__ void store_val(void* out, int64_t idx, Scalar out_t, float v) {
    if (out_t == Scalar::bf16)
        static_cast<bf16*>(out)[idx] = __float2bfloat16(v);
    else
        static_cast<float*>(out)[idx] = v;
}
__device__ __forceinline__ void issue_skinny_stage(uint16_t (&s_a)[kM][kK + 8],
                                                   uint16_t (&s_b)[kN][kK + 8], SkinnyPtrs ptrs,
                                                   SkinnySlice sl, int kt) {
    const int64_t k0 = static_cast<int64_t>(kt) * kK;
    const unsigned r = sl.ltid >> 3U;
    const unsigned c8 = sl.ltid & 7U;
    const int gr = sl.r0 + static_cast<int>(r);
    const auto dst_a =
        static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[r][static_cast<size_t>(c8) * 8U]));
    if (gr < sl.n) {
        const void* src =
            ptrs.in + (static_cast<int64_t>(gr) * sl.k) + k0 + (static_cast<int64_t>(c8) * 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst_a), "l"(src) : "memory");
    } else {
        *reinterpret_cast<uint4*>(&s_a[r][static_cast<size_t>(c8) * 8U]) = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (unsigned p = 0U; p < 2U; ++p) {
        const unsigned idx = sl.ltid + (p * 128U);
        const unsigned br = idx >> 3U;
        const unsigned bc8 = idx & 7U;
        const int gc = sl.c0 + static_cast<int>(br);
        const auto dst_b = static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_b[br][static_cast<size_t>(bc8) * 8U]));
        if (gc < sl.cols) {
            const void* src =
                ptrs.w + (static_cast<int64_t>(gc) * sl.k) + k0 + (static_cast<int64_t>(bc8) * 8);
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;" ::"r"(dst_b), "l"(src)
                         : "memory");
        } else {
            *reinterpret_cast<uint4*>(&s_b[br][static_cast<size_t>(bc8) * 8U]) =
                make_uint4(0, 0, 0, 0);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void mma_skinny_stage(const uint16_t (&s_a)[kM][kK + 8],
                                                 const uint16_t (&s_b)[kN][kK + 8], unsigned nw,
                                                 unsigned lane, float (&acc)[4]) {
#pragma unroll
    for (unsigned kk = 0U; kk < static_cast<unsigned>(kK); kk += 16U) {
        uint32_t a0 = 0U;
        uint32_t a1 = 0U;
        uint32_t a2 = 0U;
        uint32_t a3 = 0U;
        uint32_t b0 = 0U;
        uint32_t b1 = 0U;
        const auto pa = static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_a[lane & 15U][kk + ((lane >> 4U) * 8U)]));
        const auto pb = static_cast<uint32_t>(__cvta_generic_to_shared(
            &s_b[(nw * 8U) + (lane & 7U)][kk + (((lane >> 3U) & 1U) * 8U)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(pa));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "r"(pb));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}
template <int SplitK>
__global__ void __launch_bounds__(kKw * 128)
    bf16_skinny_mma_kernel(const bf16* __restrict__ in, const bf16* __restrict__ w,
                           void* __restrict__ out, int32_t n, int32_t cols, int32_t k,
                           Scalar out_t) {
    __shared__ uint16_t s_a[kKw][2][kM][kK + 8];
    __shared__ uint16_t s_b[kKw][2][kN][kK + 8];
    __shared__ float s_part[kKw][kM][kN];
    const int bx = static_cast<int>(blockIdx.x);
    const int sp = bx % SplitK;
    const unsigned utid = threadIdx.x;
    const int tid = static_cast<int>(utid);
    const unsigned kw = utid >> 7U;
    const unsigned ltid = utid & 127U;
    const SkinnyPtrs ptrs{in, w};
    const SkinnySlice sl{
        (bx / SplitK) * kM, static_cast<int>(blockIdx.y) * kN, n, cols, k, kw, ltid,
    };
    const int total_kt = k / kK;
    const int slices = SplitK * kKw;
    const int my_sl = (sp * kKw) + static_cast<int>(kw);
    const int kt0 = (total_kt * my_sl) / slices;
    const int kt1 = (total_kt * (my_sl + 1)) / slices;
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    if (kt0 < kt1) {
        issue_skinny_stage(s_a[kw][0], s_b[kw][0], ptrs, sl, kt0);
        for (int kt = kt0; kt < kt1; ++kt) {
            const unsigned cur = static_cast<unsigned>(kt - kt0) & 1U;
            if (kt + 1 < kt1) {
                issue_skinny_stage(s_a[kw][cur ^ 1U], s_b[kw][cur ^ 1U], ptrs, sl, kt + 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            asm volatile("bar.sync %0, 128;" ::"r"(kw + 1U) : "memory");
            mma_skinny_stage(s_a[kw][cur], s_b[kw][cur], ltid >> 5U, ltid & 31U, acc);
            asm volatile("bar.sync %0, 128;" ::"r"(kw + 1U) : "memory");
        }
    }
    const unsigned lr0 = (ltid & 31U) >> 2U;
    const unsigned lc0 = ((ltid >> 5U) * 8U) + ((ltid & 3U) * 2U);
    s_part[kw][lr0][lc0] = acc[0];
    s_part[kw][lr0][lc0 + 1U] = acc[1];
    s_part[kw][lr0 + 8U][lc0] = acc[2];
    s_part[kw][lr0 + 8U][lc0 + 1U] = acc[3];
    __syncthreads();
    for (int idx = tid; idx < kM * kN; idx += kKw * 128)
        s_part[0][idx / kN][idx % kN] += s_part[1][idx / kN][idx % kN];
    __syncthreads();
    cooperative_groups::cluster_group::sync();
    if (sp == 0) {
        for (int idx = tid; idx < kM * kN; idx += kKw * 128) {
            const int gr = sl.r0 + (idx / kN);
            const int gc = sl.c0 + (idx % kN);
            if (gr < n && gc < cols) {
                float sum = s_part[0][idx / kN][idx % kN];
#pragma unroll
                for (int p = 1; p < SplitK; ++p) {
                    const float* pp =
                        cooperative_groups::cluster_group::map_shared_rank(&s_part[0][0][0], p);
                    sum += pp[idx];
                }
                store_val(out, (static_cast<int64_t>(gr) * cols) + gc, out_t, sum);
            }
        }
    }
    cooperative_groups::cluster_group::sync();
}
template <int SplitK>
cudaError_t launch_split(const void* in, Matrix w, void* out, int32_t n, Scalar out_t,
                         cudaStream_t s) {
    static std::atomic<uint64_t> ready{0};
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << static_cast<unsigned>(dev)) : 0ULL;
    if (bit == 0ULL || (ready.load(std::memory_order_acquire) & bit) == 0ULL) {
        if (const auto e = cudaFuncSetAttribute(bf16_skinny_mma_kernel<SplitK>,
                                                cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            e != cudaSuccess)
            return e;
        if (bit != 0ULL)
            ready.fetch_or(bit, std::memory_order_release);
    }
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {static_cast<unsigned>(SplitK), 1U, 1U};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(((n + kM - 1) / kM) * SplitK),
                       static_cast<unsigned>((w.rows + kN - 1) / kN));
    cfg.blockDim = dim3(kKw * 128);
    cfg.stream = s;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, bf16_skinny_mma_kernel<SplitK>, static_cast<const bf16*>(in),
                              static_cast<const bf16*>(w.data), out, n, w.rows, w.cols, out_t);
}
}
cudaError_t launch_bf16_skinny_mma(const void* in, Matrix w, void* out, int32_t n, Scalar out_t,
                                   cudaStream_t s) {
    if (n <= 224)
        return launch_split<8>(in, w, out, n, out_t, s);
    return launch_split<4>(in, w, out, n, out_t, s);
}
}
