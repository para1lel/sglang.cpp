#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
namespace sglang::ops_deepseek_v41 {
namespace {
using Input = cutlass::float_e4m3_t;
using Scale = cutlass::float_ue8m0_t;
using Output = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
constexpr int kScW = 32, kScR = 128, kScTc = 4, kTileN = 128, kTileK = 128;
constexpr unsigned kThr = 256;
constexpr size_t kWideGemmCacheCap = 32768;
int32_t set_err(SglangErrorV1* err, const char* msg) noexcept {
    if (err != nullptr && msg != nullptr) {
        const size_t n = std::min(std::strlen(msg), sizeof(err->message) - 1);
        std::memcpy(err->message, msg, n);
        err->message[n] = '\0';
    }
    return -1;
}
struct WideGemmKey {
    const void *in, *sc, *wd, *ws, *out;
    int rows, wrows, wcols, groups, sms, device;
    bool operator==(const WideGemmKey&) const = default;
};
struct WideGemmKeyHash {
    size_t operator()(const WideGemmKey& k) const noexcept {
        size_t h = 0;
        const auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(std::hash<const void*>{}(k.in)), mix(std::hash<const void*>{}(k.sc)),
            mix(std::hash<const void*>{}(k.wd)), mix(std::hash<const void*>{}(k.ws)),
            mix(std::hash<const void*>{}(k.out)), mix(static_cast<size_t>(k.rows)),
            mix(static_cast<size_t>(k.wrows)), mix(static_cast<size_t>(k.wcols)),
            mix(static_cast<size_t>(k.groups)), mix(static_cast<size_t>(k.sms)),
            mix(static_cast<size_t>(k.device));
        return h;
    }
};
template <typename Cols = cute::_256, bool Use1Sm = false>
int32_t launch(const SglangOpsDeepSeekWideProjV1& op, cudaStream_t s, SglangErrorV1* err) {
    using Rows = cute::conditional_t<Use1Sm, cute::_128, cute::_256>;
    using Tile = cute::Shape<Rows, Cols, cute::_128>;
    using Cl = cute::Shape<cute::conditional_t<Use1Sm, cute::_1, cute::_2>, cute::_1, cute::_1>;
    using EpiSched = cute::conditional_t<Use1Sm, cutlass::epilogue::TmaWarpSpecialized1Sm,
                                         cutlass::epilogue::TmaWarpSpecialized2Sm>;
    using MainSched =
        cute::conditional_t<Use1Sm, cutlass::gemm::KernelTmaWarpSpecialized1SmMxf8f6f4Sm100,
                            cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100>;
    using Epi = cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cl,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, Output, Row, 8,
        EpiSched>::CollectiveOp;
    using Main = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, cute::tuple<Input, Scale>,
        Row, 16, cute::tuple<Input, Scale>, Column, 16, float, Tile, Cl,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
        MainSched>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi,
                                                        cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using Sfg = Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    const WideGemmKey key{
        op.in,     op.sc,     op.w.data, op.w.scales, op.out,    op.rows,
        op.w.rows, op.w.cols, op.groups, op.sms,      op.device,
    };
    static std::mutex mu;
    static std::unordered_map<WideGemmKey, std::shared_ptr<Gemm>, WideGemmKeyHash> cache;
    std::shared_ptr<Gemm> gemm;
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end())
            gemm = it->second;
    }
    if (!gemm) {
        const int n = op.w.rows / op.groups;
        const int k = op.w.cols;
        typename Gemm::Arguments args{};
        args.mode = cutlass::gemm::GemmUniversalMode::kGemm,
        args.problem_shape = cute::make_shape(op.rows, n, k, op.groups),
        args.mainloop.ptr_A = reinterpret_cast<const Input*>(op.in),
        args.mainloop.ptr_B = static_cast<const Input*>(op.w.data),
        args.mainloop.ptr_SFA = reinterpret_cast<const Scale*>(op.sc),
        args.mainloop.ptr_SFB = reinterpret_cast<const Scale*>(op.w.scales),
        args.mainloop.dA = cute::make_int_tuple_from<typename Kernel::StrideA>(k * op.groups, k),
        args.mainloop.dB = cute::make_int_tuple_from<typename Kernel::StrideB>(k, n * k),
        args.mainloop.layout_SFA = Sfg::tile_atom_to_shape_SFA(args.problem_shape),
        args.mainloop.layout_SFB = Sfg::tile_atom_to_shape_SFB(args.problem_shape),
        args.epilogue.ptr_D = static_cast<Output*>(op.out),
        args.epilogue.dC = args.epilogue.dD =
            cute::make_int_tuple_from<typename Kernel::StrideC>(n * op.groups, n),
        args.epilogue.thread.alpha = 1.0F, args.epilogue.thread.beta = 0.0F,
        args.hw_info.device_id = op.device, args.hw_info.sm_count = op.sms,
        args.hw_info.cluster_shape = args.hw_info.cluster_shape_fallback =
            dim3(Use1Sm ? 1 : 2, 1, 1),
        args.scheduler.max_swizzle_size = 1;
        auto built = std::make_shared<Gemm>();
        if (const auto st = built->initialize(args, nullptr, nullptr);
            st != cutlass::Status::kSuccess)
            return set_err(err, cutlassGetStatusString(st));
        const std::scoped_lock lock(mu);
        if (cache.size() >= kWideGemmCacheCap)
            cache.clear();
        gemm = cache.emplace(key, std::move(built)).first->second;
    }
    if (const auto st = gemm->run(s, nullptr, true); st != cutlass::Status::kSuccess)
        return set_err(err, cutlassGetStatusString(st));
    return 0;
}
__host__ __device__ int pad_rows(int r) {
    return (r + kScR - 1) / kScR * kScR;
}
struct SplitKParams {
    const uint32_t *a_sc, *w_sc;
    __nv_bfloat16* out;
    int rows, n_per_g, k, groups, n_tiles, k_tiles_per_slice;
};
template <int Rows> struct SplitStage {
    alignas(128) uint8_t w[kTileN][kTileK];
    alignas(128) uint8_t a[Rows][kTileK];
    alignas(128) uint32_t w_sc[32][4];
    alignas(128) uint32_t a_sc[32][4];
};
template <int Rows> constexpr int kSplitStages = Rows <= 40 ? 5 : 4;
template <int Rows> struct SplitShared {
    union {
        SplitStage<Rows> st[kSplitStages<Rows>];
        float partial[Rows][kTileN];
    };
    alignas(8) uint64_t tma_bar[kSplitStages<Rows>], mma_bar[kSplitStages<Rows>];
    alignas(4) uint32_t tmem;
};
__device__ __forceinline__ unsigned sm_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t mma_sdesc(const void* p) {
    return (uint64_t{2} << 61) | (uint64_t{1} << 46) | (uint64_t{8 * kTileK / 16} << 32) |
           (uint64_t{1} << 16) | (sm_u32(p) >> 4);
}
__device__ __forceinline__ void bar_wait(uint64_t* bar, unsigned phase) {
    asm volatile("{ .reg .pred r;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r, "
                 "[%0], %1;\n@!r bra.uni W; }" ::"r"(sm_u32(bar)),
                 "r"(phase)
                 : "memory");
}
__device__ __forceinline__ void bar_expect_tx(uint64_t* bar, unsigned bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(sm_u32(bar)),
        "r"(bytes)
        : "memory");
}
struct TmaCoords {
    int g, nt, kt, wrow;
};
template <int Rows>
__device__ __forceinline__ void issue_tma(SplitStage<Rows>& st, const CUtensorMap* am,
                                          const CUtensorMap* wm, const SplitKParams& p,
                                          uint64_t* bar, TmaCoords c) {
    constexpr auto tx = static_cast<unsigned>(((kTileN + Rows) * kTileK) + 1024);
    const int k = c.kt * kTileK;
    const int k_tiles = p.k / kTileK;
    const size_t w_grp = static_cast<size_t>(pad_rows(p.n_per_g)) * (p.k / kScW);
    const size_t a_grp = static_cast<size_t>(pad_rows(p.rows)) * (p.k / kScW);
    const auto* wsc = reinterpret_cast<const uint8_t*>(p.w_sc) +
                      (static_cast<size_t>(c.g) * w_grp) +
                      (static_cast<size_t>((c.nt * k_tiles) + c.kt) * 512);
    const auto* asc = reinterpret_cast<const uint8_t*>(p.a_sc) +
                      (static_cast<size_t>(c.g) * a_grp) + (static_cast<size_t>(c.kt) * 512);
    const unsigned b = sm_u32(bar);
    bar_expect_tx(bar, tx);
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%6], [%7, {%2, %8}], [%5];\n"
                 "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%9], [%10], 512, [%5];\n"
                 "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%11], [%12], 512, [%5];" ::"r"(sm_u32(st.a)),
                 "l"(am), "r"(k), "r"(c.g), "r"(0), "r"(b), "r"(sm_u32(st.w)), "l"(wm), "r"(c.wrow),
                 "r"(sm_u32(st.w_sc)), "l"(wsc), "r"(sm_u32(st.a_sc)), "l"(asc)
                 : "memory");
}
template <int Rows>
__device__ __forceinline__ void fire_mma(SplitStage<Rows>& st, unsigned tmem, int slot, bool acc,
                                         unsigned mma_bar) {
    constexpr unsigned ins = (kTileN / 16U << 24) | (Rows / 8U << 17) | (1U << 23);
    const unsigned sa = tmem + Rows + (static_cast<unsigned>(slot) * 8U);
    const unsigned sb = sa + 4U;
    const uint64_t da = (uint64_t{1} << 46) | (uint64_t{8} << 32) | (sm_u32(st.w_sc) >> 4);
    const uint64_t db = (uint64_t{1} << 46) | (uint64_t{8} << 32) | (sm_u32(st.a_sc) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n"
                 "tcgen05.cp.cta_group::1.32x128b.warpx4 [%2], %3;" ::"r"(sa),
                 "l"(da), "r"(sb), "l"(db)
                 : "memory");
#pragma unroll
    for (unsigned c = 0; c < 4; ++c)
        asm volatile("{ .reg .pred p;\nsetp.ne.u32 p, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                     "[%0], %1, %2, %3, [%5], [%6], p; }" ::"r"(tmem),
                     "l"(mma_sdesc(st.w[0] + (c * kScW))), "l"(mma_sdesc(st.a[0] + (c * kScW))),
                     "r"(ins | (c << 29) | (c << 4)), "r"(static_cast<unsigned>(acc || c != 0)),
                     "r"(sa), "r"(sb)
                     : "memory");
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(mma_bar)
                 : "memory");
}
template <int Rows, int Slices>
__global__ void __launch_bounds__(128, 2)
    wide_splitk_kernel(__grid_constant__ const CUtensorMap am,
                       __grid_constant__ const CUtensorMap wm,
                       __grid_constant__ const SplitKParams p) {
    extern __shared__ char smem_raw[];
    auto& sh = *reinterpret_cast<SplitShared<Rows>*>(smem_raw);
    constexpr int S = kSplitStages<Rows>;
    constexpr int tcols = static_cast<int>(std::bit_ceil(static_cast<unsigned>(Rows + (8 * S))));
    const int tid = static_cast<int>(threadIdx.x);
    const int slice = static_cast<int>(blockIdx.x % Slices);
    const int tile_idx = static_cast<int>(blockIdx.x / Slices);
    const int g = tile_idx / p.n_tiles;
    const int nt = tile_idx % p.n_tiles;
    const int wrow = (g * p.n_per_g) + (nt * kTileN);
    const int kt0 = slice * p.k_tiles_per_slice;
    const int k_iters = p.k_tiles_per_slice;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < S; ++s)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(sm_u32(&sh.tma_bar[s])),
                         "r"(sm_u32(&sh.mma_bar[s]))
                         : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (tid < 32)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &sh.tmem, tcols),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    __syncthreads();
    const unsigned tmem = sh.tmem;
    if (tid == 0) {
        for (int i = 0; i < k_iters; ++i) {
            const int s = i % S;
            if (i >= S)
                bar_wait(&sh.mma_bar[s], static_cast<unsigned>((i / S) - 1) & 1U);
            issue_tma(sh.st[s], &am, &wm, p, &sh.tma_bar[s], {g, nt, kt0 + i, wrow});
        }
    } else if (tid == 32) {
        for (int i = 0; i < k_iters; ++i) {
            const int s = i % S;
            const unsigned ph = static_cast<unsigned>(i / S) & 1U;
            bar_wait(&sh.tma_bar[s], ph);
            fire_mma(sh.st[s], tmem, s, i > 0, sm_u32(&sh.mma_bar[s]));
        }
    }
    const int last = k_iters - 1;
    bar_wait(&sh.mma_bar[last % S], static_cast<unsigned>(last / S) & 1U);
    cuda::ptx::tcgen05_fence_after_thread_sync();
    __syncthreads();
    const unsigned addr = tmem + ((static_cast<unsigned>(tid) / 32U) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += 8) {
        unsigned vals[8];
        cuda::ptx::tcgen05_ld_32x32b(vals, addr + base), cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sh.partial[base + j][tid] = __uint_as_float(vals[j]);
    }
    __syncthreads();
    if (tid < 32)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, tcols);
    using Cl = cooperative_groups::cluster_group;
    Cl::sync();
    const int col = (g * p.n_per_g) + (nt * kTileN) + tid;
    const int out_stride = p.n_per_g * p.groups;
    for (int r = slice; r < Rows; r += Slices) {
        if (r < p.rows) {
            float acc = 0.0F;
#pragma unroll
            for (int peer = 0; peer < Slices; ++peer) {
                const auto* pp = Cl::map_shared_rank(&sh.partial[0][0], peer);
                acc += pp[(r * kTileN) + tid];
            }
            p.out[(static_cast<int64_t>(r) * out_stride) + col] = __float2bfloat16(acc);
        }
    }
    Cl::sync();
}
struct TmaKey {
    const void* ptr;
    int d0, d1, d2, box;
    bool operator==(const TmaKey&) const = default;
};
struct TmaKeyHash {
    size_t operator()(const TmaKey& k) const noexcept {
        size_t h = std::hash<const void*>{}(k.ptr);
        const auto mix = [&](int v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.d0), mix(k.d1), mix(k.d2), mix(k.box);
        return h;
    }
};
bool get_w_tma(CUtensorMap& out, const void* ptr, int rows, int cols) {
    static std::mutex mu;
    static std::unordered_map<TmaKey, CUtensorMap, TmaKeyHash> cache;
    const TmaKey key{ptr, cols, rows, 0, kTileN};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            out = it->second;
            return true;
        }
    }
    const uint64_t sz[2] = {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};
    const uint64_t st[1] = {static_cast<uint64_t>(cols)};
    const uint32_t box[2] = {kTileK, kTileN};
    const uint32_t es[2] = {1, 1};
    if (cuTensorMapEncodeTiled(&out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                               reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(ptr)), sz, st,
                               box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    const std::scoped_lock lock(mu);
    if (cache.size() >= kWideGemmCacheCap)
        cache.clear();
    cache.emplace(key, out);
    return true;
}
bool get_a_tma(CUtensorMap& out, const void* ptr, int rows, int groups, int cols, int box_r) {
    static std::mutex mu;
    static std::unordered_map<TmaKey, CUtensorMap, TmaKeyHash> cache;
    const TmaKey key{ptr, cols, groups, rows, box_r};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            out = it->second;
            return true;
        }
    }
    const uint64_t sz[3] = {
        static_cast<uint64_t>(cols),
        static_cast<uint64_t>(groups),
        static_cast<uint64_t>(rows),
    };
    const uint64_t st[2] = {
        static_cast<uint64_t>(cols),
        static_cast<uint64_t>(cols) * static_cast<uint64_t>(groups),
    };
    const uint32_t box[3] = {kTileK, 1, static_cast<uint32_t>(box_r)};
    const uint32_t es[3] = {1, 1, 1};
    if (cuTensorMapEncodeTiled(&out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3,
                               reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(ptr)), sz, st,
                               box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    const std::scoped_lock lock(mu);
    if (cache.size() >= kWideGemmCacheCap)
        cache.clear();
    cache.emplace(key, out);
    return true;
}
template <int Rows, int Slices>
int32_t launch_splitk(const SglangOpsDeepSeekWideProjV1& op, cudaStream_t s, SglangErrorV1* err) {
    CUtensorMap am{};
    CUtensorMap wm{};
    if (!get_w_tma(wm, op.w.data, op.w.rows, op.w.cols) ||
        !get_a_tma(am, op.in, op.rows, op.groups, op.w.cols, Rows))
        return set_err(err, "Encode TMA for split-K wide projection failed");
    constexpr size_t smem = sizeof(SplitShared<Rows>);
    static std::atomic<uint64_t> ready{0};
    const uint64_t bit =
        op.device >= 0 && op.device < 64 ? (uint64_t{1} << static_cast<unsigned>(op.device)) : 0;
    if (bit == 0 || (ready.load(std::memory_order_acquire) & bit) == 0) {
        if (cudaFuncSetAttribute(wide_splitk_kernel<Rows, Slices>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 smem) != cudaSuccess ||
            cudaFuncSetAttribute(wide_splitk_kernel<Rows, Slices>,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess)
            return set_err(err, "Configure split-K wide projection kernel failed");
        if (bit != 0)
            ready.fetch_or(bit, std::memory_order_release);
    }
    const int n_per_g = op.w.rows / op.groups;
    const int n_tiles = n_per_g / kTileN;
    const SplitKParams p{
        reinterpret_cast<const uint32_t*>(op.sc),
        reinterpret_cast<const uint32_t*>(op.w.scales),
        static_cast<__nv_bfloat16*>(op.out),
        op.rows,
        n_per_g,
        op.w.cols,
        op.groups,
        n_tiles,
        (op.w.cols / kTileK) / Slices,
    };
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension, attr.val.clusterDim = {Slices, 1, 1};
    cudaLaunchConfig_t cfg{
        dim3(static_cast<unsigned>(n_tiles * op.groups * Slices), 1U), dim3(128), smem, s, &attr, 1,
    };
    if (const auto st = cudaLaunchKernelEx(&cfg, wide_splitk_kernel<Rows, Slices>, am, wm, p);
        st != cudaSuccess)
        return set_err(err, cudaGetErrorString(st));
    return 0;
}
template <int Slices>
int32_t dispatch_splitk_rows(const SglangOpsDeepSeekWideProjV1& op, cudaStream_t s,
                             SglangErrorV1* err) {
    if (op.rows <= 8)
        return launch_splitk<8, Slices>(op, s, err);
    if (op.rows <= 16)
        return launch_splitk<16, Slices>(op, s, err);
    if (op.rows <= 32)
        return launch_splitk<32, Slices>(op, s, err);
    if (op.rows <= 40)
        return launch_splitk<40, Slices>(op, s, err);
    return launch_splitk<48, Slices>(op, s, err);
}
__device__ int sc_off(int r, int c, int cols) {
    return ((((r / kScR) * (cols / kScTc)) + (c / kScTc)) * 512) + (r % 32 * 16) +
           (r % kScR / 32 * 4) + (c % 4);
}
struct ScalePack {
    const uint8_t* in;
    uint8_t* out;
    int rows, cols, groups;
    bool weight;
};
__global__ void pack_scales(ScalePack p) {
    const auto idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int gs = pad_rows(p.rows) * p.cols;
    if (idx >= gs * p.groups)
        return;
    const int g = idx / gs;
    const int r = idx % gs / p.cols;
    const int c = idx % p.cols;
    const int src = p.weight ? (((g * p.rows) + r) / kScW) : ((r * p.groups) + g);
    p.out[(g * gs) + sc_off(r, c, p.cols)] = r < p.rows ? p.in[(src * p.cols) + c] : 0;
}
__global__ void pack_scales_u32(ScalePack p) {
    const auto idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int cols4 = p.cols / 4;
    const int gs4 = pad_rows(p.rows) * cols4;
    if (idx >= gs4 * p.groups)
        return;
    const int g = idx / gs4;
    const int rem = idx - (g * gs4);
    const int r = rem / cols4;
    const int c4 = rem - (r * cols4);
    const int c = c4 * 4;
    const int gs = gs4 * 4;
    uint32_t v = 0;
    if (r < p.rows) {
        const ptrdiff_t src = (static_cast<ptrdiff_t>(r) * p.groups) + g;
        v = *reinterpret_cast<const uint32_t*>(p.in + (src * p.cols) + c);
    }
    *reinterpret_cast<uint32_t*>(p.out + (static_cast<ptrdiff_t>(g) * gs) + sc_off(r, c, p.cols)) =
        v;
}
cudaError_t swizzle(const ScalePack& p, cudaStream_t s) {
    if (!p.weight && (p.cols % 4) == 0) {
        const auto n4 = static_cast<unsigned>(pad_rows(p.rows) * (p.cols / 4) * p.groups);
        pack_scales_u32<<<(n4 + kThr - 1) / kThr, kThr, 0, s>>>(p);
        return cudaGetLastError();
    }
    const auto n = static_cast<unsigned>(pad_rows(p.rows) * p.cols * p.groups);
    pack_scales<<<(n + kThr - 1) / kThr, kThr, 0, s>>>(p);
    return cudaGetLastError();
}
__global__ void quantize(const uint2* in, uint32_t* out, uint8_t* sc, int2 sh) {
    const auto idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int blk = idx / 8;
    const int row = blk / sh.y;
    if (row >= pad_rows(sh.x))
        return;
    const int off = sc_off(row, blk % sh.y, sh.y);
    if (row >= sh.x) {
        if (idx % 8 == 0)
            sc[off] = 0;
        return;
    }
    const uint2 v = in[idx];
    const float a = __uint_as_float(v.x << 16U);
    const float b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16U);
    const float d = __uint_as_float(v.y & 0xffff0000U);
    auto m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int dl = 4; dl > 0; dl /= 2)
        m = fmaxf(m, __shfl_xor_sync(mask, m, dl));
    const auto exp =
        ((__float_as_uint(fmaxf(m, 1.e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >> 23U;
    const float inv = exp == 255 ? 0.0F : __uint_as_float((254U - exp) << 23U);
    out[idx] = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3) |
               (static_cast<unsigned>(
                    __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3))
                << 16U);
    if (idx % 8 == 0)
        sc[off] = static_cast<uint8_t>(exp);
}
}
cudaError_t wide_swizzle_scales(const uint8_t* in, uint8_t* out, int32_t rows, int32_t cols,
                                int32_t groups, int32_t weight, cudaStream_t s) {
    return swizzle({in, out, rows, cols, groups, weight != 0}, s);
}
cudaError_t wide_pack_bf16(const void* in, uint8_t* out, uint8_t* sc, int32_t rows, int32_t cols,
                           cudaStream_t s) {
    const auto n = static_cast<unsigned>(pad_rows(rows) * cols / 4);
    quantize<<<(n + kThr - 1) / kThr, kThr, 0, s>>>(
        static_cast<const uint2*>(in), reinterpret_cast<uint32_t*>(out), sc, {rows, cols / kScW});
    return cudaGetLastError();
}
int32_t wide_gemm(const SglangOpsDeepSeekWideProjV1* op, int32_t use_1sm, cudaStream_t s,
                  SglangErrorV1* err) {
    if (op == nullptr)
        return set_err(err, "Missing wide projection request");
    try {
        if (use_1sm == 0)
            return launch(*op, s, err);
        const int n_per_g = op->w.rows / op->groups;
        const int k_tiles = op->w.cols / kTileK;
        if (op->rows > 0 && op->rows <= 48 && (n_per_g % kTileN) == 0 &&
            (op->w.cols % kTileK) == 0 && k_tiles >= 16) {
            const int tiles = (n_per_g / kTileN) * op->groups;
            if (tiles <= 24 && (k_tiles % 8) == 0)
                return dispatch_splitk_rows<8>(*op, s, err);
            if (tiles <= 48 && (k_tiles % 4) == 0 && (op->rows <= 32 || op->w.cols >= 4096))
                return dispatch_splitk_rows<4>(*op, s, err);
        }
        if (op->rows > 128 && op->w.cols >= 2048 && (op->groups > 2 || op->w.rows >= 4096))
            return launch<cute::_128, false>(*op, s, err);
        return launch<cute::_64, true>(*op, s, err);
    } catch (...) {
        return set_err(err, "Wide projection GEMM failed");
    }
}
}
