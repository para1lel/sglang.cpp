#include "sglang/model_deepseek_v41/core.h"
#include <cuda.h>
#include <cuda/ptx>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
namespace sglang::deepseek_v41 {
namespace {
constexpr int kHid = 5120, kCols = 128, kRowT = 16, kDep = 32, kStg = 4, kWarp = 32, kThr = 128,
              kSms = 148, kTgtE = 384, kDrfE = 128;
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
int ref_tile(int rows, int w) {
    constexpr int kMaxT = 256;
    const int waves = cdiv(cdiv(rows, kMaxT), w);
    return std::min(kMaxT, cdiv(rows, waves * w * kRowT) * kRowT);
}
int split_count(int rows, bool tgt) {
    if (tgt && rows >= 48 && rows <= 144)
        return 8;
    const int ex = tgt ? kTgtE : kDrfE;
    std::tuple<int, int, int, int, int> best{};
    for (const int cl : {1, 2}) {
        for (const int sp : {1, 2, 4, 8}) {
            if (cl == 2 && sp == 8)
                continue;
            const int ctas = (ex / kCols) * cl * sp;
            const int w = kSms / ctas;
            const int tile = ref_tile(rows, w);
            const int tiles = cdiv(rows, tile);
            const int waves = cdiv(tiles, w);
            bool ok = ctas * 2 >= 64;
            if (!ok) {
                const int w2 = kSms / (ctas * 2);
                const int t2 = ref_tile(rows, w2);
                ok = cl == 1 && sp != 8 ? cdiv(rows, t2 * w2) > waves + 2
                                        : cl != 2 || sp != 1 || waves != 1 || t2 != tile;
            }
            if (ok)
                best = std::max(best, std::tuple{std::min(tile / cl, 56), std::min(w, tiles) * ctas,
                                                 cl, -sp, -waves});
        }
    }
    return -std::get<3>(best);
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
__device__ uint64_t desc_of(const void* p) {
    constexpr uint64_t kB = (uint64_t{4} << 61) | (uint64_t{1} << 46) |
                            ((uint64_t{8} * kDep * sizeof(__nv_bfloat16) / 16) << 32) |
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
void launch_gate_pdl(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    check_cuda(cudaLaunchKernelEx(&cfg, kernel, args...));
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
struct MapKey {
    const void* data;
    int h;
    int w;
    bool operator==(const MapKey&) const = default;
};
struct MapKeyHash {
    size_t operator()(const MapKey& k) const noexcept {
        size_t h = std::hash<const void*>{}(k.data);
        h ^= static_cast<size_t>(k.h) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.w) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};
CUtensorMap encode_map(const void* data, int2 sh) {
    static std::mutex mu;
    static std::unordered_map<MapKey, CUtensorMap, MapKeyHash> cache;
    const MapKey key{data, sh.x, sh.y};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end())
            return it->second;
    }
    static const auto enc = [] {
        void* e = nullptr;
        check_cuda(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &e, 12000,
                                                    cudaEnableDefault, nullptr));
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(e);
    }();
    CUtensorMap out{};
    const cuuint64_t dims[]{kHid, static_cast<cuuint64_t>(sh.x)};
    const cuuint64_t strides[]{kHid * sizeof(__nv_bfloat16)};
    const cuuint32_t tile[]{kDep, static_cast<cuuint32_t>(sh.y)};
    const cuuint32_t units[]{1, 1};
    if (enc(&out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
            reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(data)), dims, strides, tile,
            units, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        check_cuda(cudaErrorInvalidValue);
    const std::scoped_lock lock(mu);
    if (cache.size() >= 1024)
        cache.clear();
    cache.emplace(key, out);
    return out;
}
}
size_t FfnWorkspace::device_bytes() const noexcept {
    return logits.size() + routing.size();
}
void reserve_ffn_gate(const FfnRank& rank) {
    const int ex = rank.weights->router.rows;
    int slots = rank.rows * 8;
    if (ex == kTgtE) {
        slots = 0;
        for (int r = 1; r <= rank.rows; ++r)
            slots = std::max(slots, r * split_count(r, true));
    }
    rank.workspace->logits.reserve(rank.device, static_cast<size_t>(slots) * ex * 4U);
}
void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes) {
    const auto& w = *rank.weights;
    const int ex = w.router.rows;
    const int sp = split_count(rank.rows, ex == kTgtE);
    auto& scores = rank.workspace->logits;
    scores.reserve(rank.device, static_cast<size_t>(rank.rows) * ex * sp * sizeof(float));
    const Maps maps{
        encode_map(rank.input, {rank.rows, kRowT}),
        encode_map(w.router.data, {ex, kCols}),
    };
    auto* vals = static_cast<float*>(scores.data());
    gate_scores<<<dim3(ex / kCols, cdiv(rank.rows, kRowT), sp), kThr, 0, rank.stream>>>(
        maps, vals, {rank.rows, sp});
    check_cuda(cudaGetLastError());
    const SelIn sel{vals, w.bias, w.image_bias, rank.image_mask, sp};
    if (ex == kTgtE)
        launch_gate_pdl(gate_select<kTgtE, 6>, dim3(static_cast<unsigned>(rank.rows)), dim3(kTgtE),
                        rank.stream, sel, routes);
    else
        launch_gate_pdl(gate_select<kDrfE, 3>, dim3(static_cast<unsigned>(rank.rows)), dim3(kDrfE),
                        rank.stream, sel, routes);
}
FfnWeights load_ffn(const RankWeights& w, std::string_view pfx, int rank) {
    if (rank < 0 || rank >= dep_ranks)
        throw std::invalid_argument("Invalid DeepSeek expert rank");
    const std::string p = std::string(pfx) + ".ffn";
    const Matrix r = w.at(p + ".gate.weight");
    const Matrix b = w.at(p + ".gate.bias");
    const Matrix ib = w.at(p + ".gate.bias_vl");
    if ((r.rows != kTgtE && r.rows != kDrfE) || r.cols != hidden_width ||
        r.format != WeightFormat::bf16 || b.rows != r.rows || b.cols != 1 ||
        b.format != WeightFormat::fp32 || ib.rows != r.rows || ib.cols != 1 ||
        ib.format != WeightFormat::fp32)
        throw std::invalid_argument("Invalid DeepSeek routing tensors at " + p);
    const auto* packed = w.packed_ffn(pfx);
    if (packed == nullptr)
        throw std::runtime_error("Missing packed MegaMoE weights at " + p);
    return {
        r,
        static_cast<const float*>(b.data),
        static_cast<const float*>(ib.data),
        r.rows / dep_ranks,
        r.rows == kTgtE ? 6 : 3,
        packed,
    };
}
}
