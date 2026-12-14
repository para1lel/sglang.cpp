#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda/ptx>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <atomic>
#include <functional>
#include <mutex>
#include <unordered_map>
namespace sglang::ops_deepseek_v41 {
namespace {
struct FfnRoutes {
    int32_t* ids;
    float* weights;
};
constexpr int kHid = 5120, kCols = 128, kRowT = 16, kDep = 32, kStg = 4, kWarp = 32, kThr = 128,
              kTgtE = 384, kDrfE = 128;
constexpr unsigned kFull = 0xffffffffU;
struct Maps {
    CUtensorMap input, weight;
};
struct alignas(512) Stage {
    __nv_bfloat16 weight[kCols][kDep], input[kRowT][kDep];
};
struct Barriers {
    unsigned long long load, mma;
};
struct SelIn {
    const float *scores, *bias, *image_bias;
    const uint16_t* image_mask;
    int splits;
};
struct Ranked {
    unsigned key;
    int expert;
    float weight;
};
constexpr int cdiv(int v, int d) {
    return (v + d - 1) / d;
}
int split_count(int rows, bool tgt) {
    static_cast<void>(tgt);
    return rows <= 1024 ? 8 : 4;
}
__device__ unsigned smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ void wait_for(const unsigned long long* b, int ph) {
    asm volatile("{ .reg .pred d;\n"
                 "W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 d, [%0], %1;\n"
                 "@!d bra.uni W; }" ::"r"(smem(b)),
                 "r"(ph)
                 : "memory");
}
template <int Dep = kDep> __device__ uint64_t desc_of(const void* p) {
    constexpr uint64_t kSw = Dep == 64 ? 2ULL : 4ULL;
    constexpr uint64_t kB = (kSw << 61) | (uint64_t{1} << 46) |
                            ((uint64_t{8} * Dep * sizeof(__nv_bfloat16) / 16) << 32) |
                            (uint64_t{1} << 16);
    return kB | (smem(p) / 16);
}
__device__ __forceinline__ void gate_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void gate_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
template <typename Kernel, typename... Args>
cudaError_t launch_gate_pdl(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream,
                            Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}
__global__ __launch_bounds__(kThr) void gate_scores(const __grid_constant__ Maps maps, float* out,
                                                    int2 layout) {
    const int r0 = static_cast<int>(blockIdx.y) * kRowT;
    const int e0 = static_cast<int>(blockIdx.x) * kCols;
    const int sp = static_cast<int>(blockIdx.z);
    __shared__ Stage bufs[kStg];
    __shared__ Barriers bars[kStg];
    __shared__ unsigned tmem;
    if (threadIdx.x == 0) {
        for (const auto& b : bars)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(smem(&b.load)),
                         "r"(smem(&b.mma))
                         : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, 32),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    __syncthreads();
    const int cnt = kHid / (layout.y * kDep);
    const int start = sp * cnt * kDep;
    if (threadIdx.x == 0) {
        constexpr auto bytes = static_cast<unsigned>(sizeof(Stage));
        for (int i = 0; i < cnt; ++i) {
            const int s = i % kStg;
            const int k = start + (i * kDep);
            if (i >= kStg)
                wait_for(&bars[s].mma, ((i / kStg) - 1) % 2);
            asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                         "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                         "[%2], [%3, {%4, %5}], [%0];\n"
                         "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                         "[%6], [%7, {%4, %8}], [%0];" ::"r"(smem(&bars[s].load)),
                         "r"(bytes), "r"(smem(bufs[s].weight)), "l"(&maps.weight), "r"(k), "r"(e0),
                         "r"(smem(bufs[s].input)), "l"(&maps.input), "r"(r0)
                         : "memory");
        }
    } else if (threadIdx.x == kWarp) {
        constexpr unsigned d =
            ((kCols / 16U) << 24) | ((kRowT / 8U) << 17) | (1U << 4) | (1U << 7) | (1U << 10);
        for (int i = 0; i < cnt; ++i) {
            const int s = i % kStg;
            wait_for(&bars[s].load, (i / kStg) % 2);
#pragma unroll
            for (int k = 0; k < kDep; k += 16)
                asm volatile(
                    "{ .reg .pred add; setp.ne.u32 add, %4, 0;\n"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, add; }" ::"r"(tmem),
                    "l"(desc_of(bufs[s].weight[0] + k)), "l"(desc_of(bufs[s].input[0] + k)), "r"(d),
                    "r"(static_cast<unsigned>(i != 0 || k != 0))
                    : "memory");
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(
                             smem(&bars[s].mma))
                         : "memory");
        }
        for (const auto& b : bars)
            wait_for(&b.mma, ((cnt / kStg) - 1) % 2);
    }
    cuda::ptx::tcgen05_fence_before_thread_sync(), __syncthreads(),
        cuda::ptx::tcgen05_fence_after_thread_sync();
    unsigned vals[kRowT];
    cuda::ptx::tcgen05_ld_32x32b(vals, tmem + ((threadIdx.x / kWarp) << 21));
    cuda::ptx::tcgen05_wait_ld();
    const auto rcnt = min(kRowT, layout.x - r0);
    const size_t ecnt = static_cast<size_t>(gridDim.x) * kCols;
    const size_t ex = e0 + threadIdx.x;
#pragma unroll
    for (int i = 0; i < kRowT; ++i)
        if (i < rcnt)
            out[(((static_cast<size_t>(r0 + i) * layout.y) + sp) * ecnt) + ex] =
                __uint_as_float(vals[i]);
    __syncthreads();
    gate_pdl_trigger();
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, 32);
}
__device__ unsigned score_key(float s) {
    const unsigned b = __float_as_uint(s == 0.F ? 0.F : s);
    return b ^ ((b & 0x80000000U) != 0 ? kFull : 0x80000000U);
}
template <int E> __device__ int best_ex(Ranked loc) {
    const unsigned mx = __reduce_max_sync(kFull, loc.key);
    return __reduce_min_sync(kFull, loc.key == mx ? loc.expert : E);
}
template <int E, int K, int PT>
__device__ void collect_fin(Ranked (&cands)[PT], Ranked* dst, int lane) {
    constexpr Ranked kOff{0, E, 0.F};
#pragma unroll
    for (int sl = 0; sl < K; ++sl) {
        Ranked loc = kOff;
#pragma unroll
        for (const Ranked c : cands)
            if (c.key > loc.key)
                loc = c;
        const int e = best_ex<E>(loc);
        if (loc.expert == e && (e != E || lane == 0)) {
            dst[sl] = loc;
#pragma unroll
            for (auto& c : cands)
                if (c.expert == e)
                    c = kOff;
        }
    }
}
template <int E, int K, int N>
__device__ void finish_select_warp(Ranked (&wfin)[N], int row, int lane, FfnRoutes out) {
    constexpr Ranked kOff{0, E, 0.F};
    float sel = 0.F;
#pragma unroll
    for (int sl = 0; sl < K; ++sl) {
        Ranked loc = kOff;
#pragma unroll
        for (const Ranked c : wfin)
            if (c.key > loc.key)
                loc = c;
        const int e = best_ex<E>(loc);
        const int own = __reduce_min_sync(kFull, loc.expert == e ? lane : kWarp);
        const float wt = __shfl_sync(kFull, loc.weight, own);
        if (lane == sl)
            out.ids[(row * K) + sl] = min(e, E - 1), sel = wt;
        if (lane == own) {
#pragma unroll
            for (auto& c : wfin)
                if (c.expert == e)
                    c = kOff;
        }
    }
    float sum = sel;
    for (int d = 4; d != 0; d /= 2)
        sum += __shfl_xor_sync(kFull, sum, d);
    if (lane < K)
        out.weights[(row * K) + lane] = (sel / (sum + 1.e-20F)) * 1.5F;
}
template <int E, int K> __global__ __launch_bounds__(E) void gate_select(SelIn in, FfnRoutes out) {
    constexpr int kFin = (E / kWarp) * K;
    constexpr int kFinPt = (kFin + kWarp - 1) / kWarp;
    constexpr Ranked kOff{0, E, 0.F};
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 0 || tid >= E)
        __builtin_unreachable();
    const int lane = tid % kWarp;
    const int grp = tid / kWarp;
    const int row = static_cast<int>(blockIdx.x);
    const auto* src = in.scores + (static_cast<size_t>(row) * E * in.splits);
    const auto* bias =
        in.image_mask != nullptr && in.image_mask[row] != 0 ? in.image_bias : in.bias;
    gate_pdl_wait();
    float v = src[tid];
    for (int s = 1; s < in.splits; ++s)
        v += src[(s * E) + tid];
    const float w = sqrtf(v > 20.F ? v : log1pf(expf(v)));
    const float sc = w + bias[tid];
    Ranked cands[1] = {{isnan(sc) ? 0U : score_key(sc), tid, w}};
    __shared__ Ranked fin[kFin];
    collect_fin<E, K>(cands, fin + (grp * K), lane);
    __syncthreads();
    if (grp != 0)
        return;
    Ranked wfin[kFinPt];
#pragma unroll
    for (int i = 0; i < kFinPt; ++i) {
        const int idx = (i * kWarp) + lane;
        wfin[i] = idx < kFin ? fin[idx] : kOff;
    }
    finish_select_warp<E, K>(wfin, row, lane, out);
}
struct GateBias {
    const float *bias, *image_bias;
    const uint16_t* image_mask;
    int rows;
};
struct GateSlice {
    int r0, sp;
};
struct GateCell {
    int rl, et, tid;
};
template <int E> struct alignas(512) FusedStage {
    __nv_bfloat16 weight[E / kCols][kCols][kDep];
    __nv_bfloat16 input[kRowT][kDep];
};
template <int E> struct FusedShared {
    union {
        FusedStage<E> bufs[kStg];
        struct {
            float partial[kRowT][E];
            Ranked fin[(kThr / kWarp) * 6];
        } sel;
    };
    Barriers bars[kStg];
    unsigned tmem;
};
template <int E, int Splits>
__device__ __forceinline__ void fused_gate_tma_loop(FusedShared<E>& sh, const Maps& maps,
                                                    GateSlice sl) {
    constexpr int kNT = E / kCols;
    constexpr int cnt = kHid / (Splits * kDep);
    const int start = sl.sp * cnt * kDep;
    constexpr auto bytes = static_cast<unsigned>(sizeof(FusedStage<E>));
    for (int i = 0; i < cnt; ++i) {
        const int s = i % kStg;
        const int k = start + (i * kDep);
        if (i >= kStg)
            wait_for(&sh.bars[s].mma, ((i / kStg) - 1) % 2);
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                     "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%2], [%3, {%4, %5}], [%0];" ::"r"(smem(&sh.bars[s].load)),
                     "r"(bytes), "r"(smem(sh.bufs[s].input)), "l"(&maps.input), "r"(k), "r"(sl.r0)
                     : "memory");
#pragma unroll
        for (int et = 0; et < kNT; ++et)
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {%2, %3}], [%4];" ::"r"(smem(sh.bufs[s].weight[et])),
                         "l"(&maps.weight), "r"(k), "r"(et * kCols), "r"(smem(&sh.bars[s].load))
                         : "memory");
    }
}
template <int E, int Splits>
__device__ __forceinline__ void fused_gate_mma_loop(FusedShared<E>& sh) {
    constexpr int kNT = E / kCols;
    constexpr int cnt = kHid / (Splits * kDep);
    constexpr unsigned d =
        ((kCols / 16U) << 24) | ((kRowT / 8U) << 17) | (1U << 4) | (1U << 7) | (1U << 10);
    const unsigned tmem = sh.tmem;
    for (int i = 0; i < cnt; ++i) {
        const int s = i % kStg;
        wait_for(&sh.bars[s].load, (i / kStg) % 2);
#pragma unroll
        for (int et = 0; et < kNT; ++et) {
#pragma unroll
            for (int k = 0; k < kDep; k += 16)
                asm volatile("{ .reg .pred add; setp.ne.u32 add, %4, 0;\n"
                             "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, add; }" ::"r"(
                                 tmem + static_cast<unsigned>(et * kRowT)),
                             "l"(desc_of(sh.bufs[s].weight[et][0] + k)),
                             "l"(desc_of(sh.bufs[s].input[0] + k)), "r"(d),
                             "r"(static_cast<unsigned>(i != 0 || k != 0))
                             : "memory");
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(
                         smem(&sh.bars[s].mma))
                     : "memory");
    }
    for (const auto& b : sh.bars)
        wait_for(&b.mma, ((cnt / kStg) - 1) % 2);
}
template <int E, int Splits>
__device__ __forceinline__ float fused_gate_val(const float (&acc)[E / kCols][kRowT],
                                                const float* partial, GateCell c) {
    if constexpr (Splits == 1)
        return acc[c.et][c.rl];
    const int ex = (c.et * kCols) + c.tid;
    float v = 0.F;
#pragma unroll
    for (int peer = 0; peer < Splits; ++peer) {
        const auto* pp = cooperative_groups::cluster_group::map_shared_rank(partial, peer);
        v += pp[(c.rl * E) + ex];
    }
    return v;
}
template <int E, int K>
__device__ __forceinline__ void fused_gate_finish_row(const Ranked* fin, int row, int lane,
                                                      FfnRoutes out) {
    constexpr int kFin = (kThr / kWarp) * K;
    constexpr int kFinPt = (kFin + kWarp - 1) / kWarp;
    constexpr Ranked kOff{0, E, 0.F};
    Ranked wfin[kFinPt];
#pragma unroll
    for (int i = 0; i < kFinPt; ++i) {
        const int idx = (i * kWarp) + lane;
        wfin[i] = idx < kFin ? fin[idx] : kOff;
    }
    finish_select_warp<E, K>(wfin, row, lane, out);
}
template <int E, int K, int Splits>
__device__ __forceinline__ void fused_gate_select_rows(const float (&acc)[E / kCols][kRowT],
                                                       const float* partial, Ranked* fin,
                                                       GateSlice sl, GateBias gb, FfnRoutes out) {
    constexpr int kNT = E / kCols;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 0 || tid >= kThr)
        __builtin_unreachable();
    const int lane = tid % kWarp;
    const int grp = tid / kWarp;
    for (int rl = sl.sp; rl < kRowT; rl += Splits) {
        const int row = sl.r0 + rl;
        if (row >= gb.rows)
            continue;
        const auto* bias =
            gb.image_mask != nullptr && gb.image_mask[row] != 0 ? gb.image_bias : gb.bias;
        Ranked cands[kNT];
#pragma unroll
        for (int et = 0; et < kNT; ++et) {
            const int ex = (et * kCols) + tid;
            const float v = fused_gate_val<E, Splits>(acc, partial, {rl, et, tid});
            const float w = sqrtf(v > 20.F ? v : log1pf(expf(v)));
            const float sc = w + bias[ex];
            cands[et] = {isnan(sc) ? 0U : score_key(sc), ex, w};
        }
        collect_fin<E, K>(cands, fin + static_cast<ptrdiff_t>(grp * K), lane);
        __syncthreads();
        if (grp == 0)
            fused_gate_finish_row<E, K>(fin, row, lane, out);
        __syncthreads();
    }
}
template <int E, int K, int Splits>
__global__ __launch_bounds__(kThr) void gate_fused(const __grid_constant__ Maps maps, GateBias gb,
                                                   FfnRoutes out) {
    extern __shared__ char raw_smem[];
    auto& sh = *reinterpret_cast<FusedShared<E>*>(raw_smem);
    constexpr int kNT = E / kCols;
    constexpr int kTCols = kNT == 1 ? 32 : 64;
    const int tid = static_cast<int>(threadIdx.x);
    const GateSlice sl{
        (Splits == 1 ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.x / Splits)) *
            kRowT,
        Splits == 1 ? 0 : static_cast<int>(blockIdx.x % Splits),
    };
    if (tid == 0) {
        for (const auto& b : sh.bars)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(smem(&b.load)),
                         "r"(smem(&b.mma))
                         : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (tid < kWarp)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &sh.tmem, kTCols),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    gate_pdl_wait();
    __syncthreads();
    if (tid == 0)
        fused_gate_tma_loop<E, Splits>(sh, maps, sl);
    else if (tid == kWarp)
        fused_gate_mma_loop<E, Splits>(sh);
    cuda::ptx::tcgen05_fence_before_thread_sync(), __syncthreads(),
        cuda::ptx::tcgen05_fence_after_thread_sync();
    const unsigned tbase = sh.tmem + ((static_cast<unsigned>(tid) / kWarp) << 21);
    const unsigned tmem = sh.tmem;
    float acc[kNT][kRowT];
#pragma unroll
    for (int et = 0; et < kNT; ++et) {
        unsigned vals[kRowT];
        cuda::ptx::tcgen05_ld_32x32b(vals, tbase + static_cast<unsigned>(et * kRowT));
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < kRowT; ++i)
            acc[et][i] = __uint_as_float(vals[i]);
    }
    __syncthreads();
    if (tid < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, kTCols);
    if constexpr (Splits > 1) {
#pragma unroll
        for (int et = 0; et < kNT; ++et) {
#pragma unroll
            for (int i = 0; i < kRowT; ++i)
                sh.sel.partial[i][(et * kCols) + tid] = acc[et][i];
        }
        __syncthreads();
        cooperative_groups::cluster_group::sync();
    }
    fused_gate_select_rows<E, K, Splits>(acc, &sh.sel.partial[0][0], sh.sel.fin, sl, gb, out);
    if constexpr (Splits > 1)
        cooperative_groups::cluster_group::sync();
    gate_pdl_trigger();
}
template <int E, int K, int Splits>
cudaError_t launch_gate_fused(const Maps& maps, const GateBias& gb, const FfnRoutes& routes,
                              cudaStream_t stream) {
    constexpr size_t smem = sizeof(FusedShared<E>);
    static std::atomic<uint64_t> ready{0};
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << static_cast<unsigned>(dev)) : 0ULL;
    if (bit == 0ULL || (ready.load(std::memory_order_acquire) & bit) == 0ULL) {
        if (const auto e = cudaFuncSetAttribute(gate_fused<E, K, Splits>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem));
            e != cudaSuccess)
            return e;
        if constexpr (Splits > 1)
            if (const auto e = cudaFuncSetAttribute(
                    gate_fused<E, K, Splits>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
                e != cudaSuccess)
                return e;
        if (bit != 0ULL)
            ready.fetch_or(bit, std::memory_order_release);
    }
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    unsigned nattrs = 1;
    if constexpr (Splits > 1) {
        attrs[1].id = cudaLaunchAttributeClusterDimension;
        attrs[1].val.clusterDim = {static_cast<unsigned>(Splits), 1, 1};
        nattrs = 2;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(cdiv(gb.rows, kRowT) * Splits), 1U);
    cfg.blockDim = dim3(kThr);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = nattrs;
    return cudaLaunchKernelEx(&cfg, gate_fused<E, K, Splits>, maps, gb, routes);
}
template <int RowT, int Dep> struct alignas(512) FastScoreStage {
    __nv_bfloat16 weight[kCols][Dep];
    __nv_bfloat16 input[RowT][Dep];
};
template <int RowT, int Dep, int Stg> struct FastScoreShared {
    FastScoreStage<RowT, Dep> bufs[Stg];
    Barriers bars[Stg];
    unsigned tmem;
};
struct FastTmaCoord {
    int e0;
    int r0;
    int sp;
};
template <int RowT, int Dep, int Stg, int Splits>
__device__ __forceinline__ void fast_scores_tma(FastScoreShared<RowT, Dep, Stg>& sh,
                                                const Maps& maps, FastTmaCoord c) {
    constexpr int cnt = kHid / (Splits * Dep);
    constexpr auto bytes = static_cast<unsigned>(sizeof(FastScoreStage<RowT, Dep>));
    const int start = c.sp * cnt * Dep;
    for (int i = 0; i < cnt; ++i) {
        const int s = i % Stg;
        const int k = start + (i * Dep);
        if (i >= Stg)
            wait_for(&sh.bars[s].mma, ((i / Stg) - 1) % 2);
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                     "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%2], [%3, {%4, %5}], [%0];\n"
                     "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%6], [%7, {%4, %8}], [%0];" ::"r"(smem(&sh.bars[s].load)),
                     "r"(bytes), "r"(smem(sh.bufs[s].weight)), "l"(&maps.weight), "r"(k), "r"(c.e0),
                     "r"(smem(sh.bufs[s].input)), "l"(&maps.input), "r"(c.r0)
                     : "memory");
    }
}
template <int RowT, int Dep, int Stg, int Splits>
__device__ __forceinline__ void fast_scores_mma(FastScoreShared<RowT, Dep, Stg>& sh) {
    constexpr int cnt = kHid / (Splits * Dep);
    constexpr unsigned d =
        ((kCols / 16U) << 24) | ((RowT / 8U) << 17) | (1U << 4) | (1U << 7) | (1U << 10);
    const unsigned tmem = sh.tmem;
    for (int i = 0; i < cnt; ++i) {
        const int s = i % Stg;
        wait_for(&sh.bars[s].load, (i / Stg) % 2);
#pragma unroll
        for (int k = 0; k < Dep; k += 16)
            asm volatile("{ .reg .pred add; setp.ne.u32 add, %4, 0;\n"
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, add; }" ::"r"(tmem),
                         "l"(desc_of<Dep>(sh.bufs[s].weight[0] + k)),
                         "l"(desc_of<Dep>(sh.bufs[s].input[0] + k)), "r"(d),
                         "r"(static_cast<unsigned>(i != 0 || k != 0))
                         : "memory");
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(
                         smem(&sh.bars[s].mma))
                     : "memory");
    }
    for (int s = 0; s < Stg; ++s) {
        const int last_i = cnt - 1 - ((cnt - 1 - s + Stg) % Stg);
        if (last_i >= 0)
            wait_for(&sh.bars[s].mma, (last_i / Stg) % 2);
    }
}
template <int RowT, int Dep, int Stg, int Splits>
__global__ __launch_bounds__(kThr) void gate_scores_fast(const __grid_constant__ Maps maps,
                                                         float* out, int2 layout) {
    extern __shared__ char fast_smem[];
    auto& sh = *reinterpret_cast<FastScoreShared<RowT, Dep, Stg>*>(fast_smem);
    constexpr int kTCols = RowT <= 32 ? 32 : 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int e0 = static_cast<int>(blockIdx.x) * kCols;
    const int r0 = static_cast<int>(blockIdx.y) * RowT;
    const int sp = static_cast<int>(blockIdx.z);
    if (tid == 0) {
        for (const auto& b : sh.bars)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(smem(&b.load)),
                         "r"(smem(&b.mma))
                         : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (tid < kWarp)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &sh.tmem, kTCols),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    gate_pdl_wait();
    __syncthreads();
    if (tid == 0)
        fast_scores_tma<RowT, Dep, Stg, Splits>(sh, maps, {e0, r0, sp});
    else if (tid == kWarp)
        fast_scores_mma<RowT, Dep, Stg, Splits>(sh);
    cuda::ptx::tcgen05_fence_before_thread_sync(), __syncthreads(),
        cuda::ptx::tcgen05_fence_after_thread_sync();
    const unsigned tbase = sh.tmem + ((static_cast<unsigned>(tid) / kWarp) << 21);
    const unsigned tmem = sh.tmem;
    const int rcnt = min(RowT, layout.x - r0);
    const auto ecnt = static_cast<size_t>(layout.y);
    const size_t ex = static_cast<size_t>(e0) + static_cast<size_t>(tid);
    constexpr int kChunk = RowT >= 32 ? 32 : 16;
#pragma unroll
    for (int blk = 0; blk < RowT; blk += kChunk) {
        if (blk < rcnt) {
            unsigned vals[kChunk];
            cuda::ptx::tcgen05_ld_32x32b(vals, tbase + static_cast<unsigned>(blk));
            cuda::ptx::tcgen05_wait_ld();
            const int lim = min(kChunk, rcnt - blk);
            for (int i = 0; i < lim; ++i)
                out[(((static_cast<size_t>(r0 + blk + i) * Splits) + sp) * ecnt) + ex] =
                    __uint_as_float(vals[i]);
        }
    }
    __syncthreads();
    gate_pdl_trigger();
    if (tid < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, kTCols);
}
template <int E, int K, int Splits>
__global__ __launch_bounds__(kThr) void gate_select_fast(SelIn in, FfnRoutes out) {
    constexpr int kNT = E / kCols;
    constexpr int kFin = (kThr / kWarp) * K;
    constexpr int kFinPt = (kFin + kWarp - 1) / kWarp;
    constexpr Ranked kOff{0, E, 0.F};
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 0 || tid >= kThr)
        __builtin_unreachable();
    const int lane = tid % kWarp;
    const int grp = tid / kWarp;
    const int row = static_cast<int>(blockIdx.x);
    const auto* src = in.scores + (static_cast<size_t>(row) * E * Splits);
    const auto* bias =
        in.image_mask != nullptr && in.image_mask[row] != 0 ? in.image_bias : in.bias;
    gate_pdl_wait();
    Ranked cands[kNT];
#pragma unroll
    for (int et = 0; et < kNT; ++et) {
        const int ex = (et * kCols) + tid;
        float v = src[ex];
#pragma unroll
        for (int s = 1; s < Splits; ++s)
            v += src[(s * E) + ex];
        const float w = sqrtf(v > 20.F ? v : log1pf(expf(v)));
        const float sc = w + bias[ex];
        cands[et] = {isnan(sc) ? 0U : score_key(sc), ex, w};
    }
    __shared__ Ranked fin[kFin];
    collect_fin<E, K>(cands, fin + (grp * K), lane);
    __syncthreads();
    if (grp != 0)
        return;
    Ranked wfin[kFinPt];
#pragma unroll
    for (int i = 0; i < kFinPt; ++i) {
        const int idx = (i * kWarp) + lane;
        wfin[i] = idx < kFin ? fin[idx] : kOff;
    }
    finish_select_warp<E, K>(wfin, row, lane, out);
}
struct MapKey {
    const void* data;
    int h;
    int w;
    int dep;
    bool operator==(const MapKey&) const = default;
};
struct MapKeyHash {
    size_t operator()(const MapKey& k) const noexcept {
        size_t h = std::hash<const void*>{}(k.data);
        h ^= static_cast<size_t>(k.h) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.w) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.dep) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};
template <int Dep = kDep> cudaError_t encode_map(const void* data, int2 sh, CUtensorMap& out) {
    static std::mutex mu;
    static std::unordered_map<MapKey, CUtensorMap, MapKeyHash> cache;
    const MapKey key{data, sh.x, sh.y, Dep};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            out = it->second;
            return cudaSuccess;
        }
    }
    void* raw = nullptr;
    if (const auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &raw, 12000,
                                                        cudaEnableDefault, nullptr);
        e != cudaSuccess || raw == nullptr)
        return e != cudaSuccess ? e : cudaErrorInvalidValue;
    const auto enc = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(raw);
    out = {};
    const cuuint64_t dims[]{kHid, static_cast<cuuint64_t>(sh.x)};
    const cuuint64_t strides[]{kHid * sizeof(__nv_bfloat16)};
    const cuuint32_t tile[]{static_cast<cuuint32_t>(Dep), static_cast<cuuint32_t>(sh.y)};
    const cuuint32_t units[]{1, 1};
    const auto sw = Dep == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    if (enc(&out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
            reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(data)), dims, strides, tile,
            units, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const std::scoped_lock lock(mu);
    if (cache.size() >= 1024)
        cache.clear();
    cache.emplace(key, out);
    return cudaSuccess;
}
template <int E, int K, int RowT, int Splits>
cudaError_t launch_gate_fast(const SglangOpsDeepSeekGateLaunchV1& req, cudaStream_t stream) {
    constexpr int kFastDep = 64;
    constexpr int kFastStg = 3;
    constexpr size_t smem = sizeof(FastScoreShared<RowT, kFastDep, kFastStg>);
    static std::atomic<uint64_t> ready{0};
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << static_cast<unsigned>(dev)) : 0ULL;
    if (bit == 0ULL || (ready.load(std::memory_order_acquire) & bit) == 0ULL) {
        if (const auto e = cudaFuncSetAttribute(gate_scores_fast<RowT, kFastDep, kFastStg, Splits>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(smem));
            e != cudaSuccess)
            return e;
        if (bit != 0ULL)
            ready.fetch_or(bit, std::memory_order_release);
    }
    Maps maps{};
    if (const auto e = encode_map<kFastDep>(req.input, {req.rows, RowT}, maps.input);
        e != cudaSuccess)
        return e;
    if (const auto e = encode_map<kFastDep>(req.router_data, {E, kCols}, maps.weight);
        e != cudaSuccess)
        return e;
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(E / kCols),
                       static_cast<unsigned>(cdiv(req.rows, RowT)), static_cast<unsigned>(Splits));
    cfg.blockDim = dim3(kThr);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &pdl;
    cfg.numAttrs = 1;
    if (const auto e = cudaLaunchKernelEx(&cfg, gate_scores_fast<RowT, kFastDep, kFastStg, Splits>,
                                          maps, req.scores, int2{req.rows, E});
        e != cudaSuccess)
        return e;
    const SelIn sel{req.scores, req.bias, req.image_bias, req.image_mask, Splits};
    const FfnRoutes routes{req.ids, req.weights};
    return launch_gate_pdl(gate_select_fast<E, K, Splits>, dim3(static_cast<unsigned>(req.rows)),
                           dim3(kThr), stream, sel, routes);
}
bool try_launch_gate_fast(const SglangOpsDeepSeekGateLaunchV1& req, cudaStream_t stream,
                          cudaError_t& status) {
    if (req.scores == nullptr)
        return false;
    if (req.experts == kTgtE) {
        if (req.rows <= 192 && req.splits >= 8) {
            status = launch_gate_fast<kTgtE, 6, 32, 8>(req, stream);
            return true;
        }
        if (req.rows <= 1024 && req.splits >= 8) {
            status = launch_gate_fast<kTgtE, 6, 64, 8>(req, stream);
            return true;
        }
        if (req.rows > 1024 && req.splits >= 4) {
            status = launch_gate_fast<kTgtE, 6, 64, 4>(req, stream);
            return true;
        }
        return false;
    }
    if (req.experts != kDrfE)
        return false;
    if (req.rows <= 1024 && req.splits >= 8) {
        status = launch_gate_fast<kDrfE, 3, 32, 8>(req, stream);
        return true;
    }
    if (req.rows > 1024 && req.splits >= 4) {
        status = launch_gate_fast<kDrfE, 3, 64, 4>(req, stream);
        return true;
    }
    return false;
}
}
int32_t gate_split_count(int32_t rows, int32_t is_target) noexcept {
    return split_count(rows, is_target != 0);
}
cudaError_t gate_launch(const SglangOpsDeepSeekGateLaunchV1* req, cudaStream_t stream) {
    if (req == nullptr)
        return cudaErrorInvalidValue;
    cudaError_t fast_st = cudaSuccess;
    if (try_launch_gate_fast(*req, stream, fast_st))
        return fast_st;
    Maps maps{};
    if (const auto e = encode_map(req->input, {req->rows, kRowT}, maps.input); e != cudaSuccess)
        return e;
    if (const auto e = encode_map(req->router_data, {req->experts, kCols}, maps.weight);
        e != cudaSuccess)
        return e;
    const GateBias gb{req->bias, req->image_bias, req->image_mask, req->rows};
    const FfnRoutes routes{req->ids, req->weights};
    if (req->experts == kTgtE) {
        if (req->rows >= 1024)
            return launch_gate_fused<kTgtE, 6, 1>(maps, gb, routes, stream);
        return launch_gate_fused<kTgtE, 6, 8>(maps, gb, routes, stream);
    }
    if (req->experts == kDrfE) {
        if (req->rows >= 1024)
            return launch_gate_fused<kDrfE, 3, 1>(maps, gb, routes, stream);
        return launch_gate_fused<kDrfE, 3, 8>(maps, gb, routes, stream);
    }
    gate_scores<<<dim3(req->experts / kCols, cdiv(req->rows, kRowT), req->splits), kThr, 0,
                  stream>>>(maps, req->scores, {req->rows, req->splits});
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    const SelIn sel{req->scores, req->bias, req->image_bias, req->image_mask, req->splits};
    return launch_gate_pdl(gate_select<kDrfE, 3>, dim3(static_cast<unsigned>(req->rows)),
                           dim3(kDrfE), stream, sel, routes);
}
}
