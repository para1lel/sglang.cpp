#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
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
constexpr int kScW = 32, kScR = 128, kScTc = 4;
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
__global__ void quantize_u4(const uint4* in, uint2* out, uint8_t* sc, int2 sh) {
    const unsigned uidx = (blockIdx.x * blockDim.x) + threadIdx.x;
    const auto idx = static_cast<int>(uidx);
    const auto blk = static_cast<int>(uidx >> 2U);
    const int row = blk / sh.y;
    if (row >= pad_rows(sh.x))
        return;
    const int off = sc_off(row, blk % sh.y, sh.y);
    if (row >= sh.x) {
        if ((uidx & 3U) == 0U)
            sc[off] = 0;
        return;
    }
    const uint4 v = in[idx];
    const float a0 = __uint_as_float(v.x << 16U);
    const float a1 = __uint_as_float(v.x & 0xffff0000U);
    const float a2 = __uint_as_float(v.y << 16U);
    const float a3 = __uint_as_float(v.y & 0xffff0000U);
    const float a4 = __uint_as_float(v.z << 16U);
    const float a5 = __uint_as_float(v.z & 0xffff0000U);
    const float a6 = __uint_as_float(v.w << 16U);
    const float a7 = __uint_as_float(v.w & 0xffff0000U);
    float m = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                    fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
    const unsigned mask = 0xfU << (threadIdx.x & 28U);
    m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
    m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
    const auto exp =
        ((__float_as_uint(fmaxf(m, 1.e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >> 23U;
    const float inv = exp == 255 ? 0.0F : __uint_as_float((254U - exp) << 23U);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2({a0 * inv, a1 * inv}, __NV_SATFINITE, __NV_E4M3) |
                        (static_cast<unsigned>(__nv_cvt_float2_to_fp8x2({a2 * inv, a3 * inv},
                                                                        __NV_SATFINITE, __NV_E4M3))
                         << 16U);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2({a4 * inv, a5 * inv}, __NV_SATFINITE, __NV_E4M3) |
                        (static_cast<unsigned>(__nv_cvt_float2_to_fp8x2({a6 * inv, a7 * inv},
                                                                        __NV_SATFINITE, __NV_E4M3))
                         << 16U);
    out[idx] = make_uint2(lo, hi);
    if ((uidx & 3U) == 0U)
        sc[off] = static_cast<uint8_t>(exp);
}
struct WideTileChoice {
    int tile_n;
    bool is_1sm;
};
struct WideShape {
    int m;
    int n;
    int g;
    int32_t use_1sm;
};
WideTileChoice pick_wide_single(WideShape s) noexcept {
    if (s.n <= 2048)
        return {s.m <= 512 ? 64 : 128, s.m <= 24};
    if (s.n >= 16384) {
        if (s.m <= 128 || (s.m > 256 && s.m <= 384))
            return {s.n >= 24576 ? 256 : 128, true};
        return {s.n < 24576 && s.m <= 256 ? 128 : 256, false};
    }
    if (s.n <= 4096)
        return {s.m <= 256 ? 64 : 128, false};
    if (s.m <= 128)
        return {64, true};
    if (s.m > 256 && s.m <= 384)
        return {128, true};
    return {s.m <= 1024 || s.use_1sm != 0 ? 128 : 256, false};
}
WideTileChoice pick_wide_tile(WideShape s) noexcept {
    if (s.g == 1)
        return pick_wide_single(s);
    if (s.m <= 128)
        return {64, s.g > 4};
    if (s.g <= 4 && s.m <= 256)
        return {64, false};
    return {s.m <= 512 || (s.g <= 4 && s.m <= 1024) ? 128 : 256, false};
}
}
cudaError_t wide_swizzle_scales(const uint8_t* in, uint8_t* out, int32_t rows, int32_t cols,
                                int32_t groups, int32_t weight, cudaStream_t s) {
    return swizzle({in, out, rows, cols, groups, weight != 0}, s);
}
cudaError_t wide_pack_bf16(const void* in, uint8_t* out, uint8_t* sc, int32_t rows, int32_t cols,
                           cudaStream_t s) {
    if ((reinterpret_cast<uintptr_t>(in) & 15U) == 0U &&
        (reinterpret_cast<uintptr_t>(out) & 7U) == 0U && (cols % kScW) == 0) {
        const auto n4 = static_cast<unsigned>(pad_rows(rows) * cols / 8);
        quantize_u4<<<(n4 + kThr - 1) / kThr, kThr, 0, s>>>(
            static_cast<const uint4*>(in), reinterpret_cast<uint2*>(out), sc, {rows, cols / kScW});
        return cudaGetLastError();
    }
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
        const auto ch = pick_wide_tile({op->rows, op->w.rows, op->groups, use_1sm});
        if (ch.tile_n == 64)
            return ch.is_1sm ? launch<cute::_64, true>(*op, s, err)
                             : launch<cute::_64, false>(*op, s, err);
        if (ch.tile_n == 128)
            return ch.is_1sm ? launch<cute::_128, true>(*op, s, err)
                             : launch<cute::_128, false>(*op, s, err);
        return ch.is_1sm ? launch<cute::_256, true>(*op, s, err)
                         : launch<cute::_256, false>(*op, s, err);
    } catch (...) {
        return set_err(err, "Wide projection GEMM failed");
    }
}
}
