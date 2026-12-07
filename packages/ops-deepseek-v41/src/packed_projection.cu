#include "sglang/ops/deepseek_v41.h"
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <bit>
#include <cstdint>
namespace sglang::deepseek_v41 {
namespace {
using bf16 = __nv_bfloat16;
using u8 = uint8_t;
template <class T> __host__ __device__ constexpr int i32(T v) {
    return static_cast<int>(v);
}
template <class T> __host__ __device__ constexpr int64_t i64(T v) {
    return static_cast<int64_t>(v);
}
__host__ __device__ inline uintptr_t uptr(const void* p) {
    return reinterpret_cast<uintptr_t>(p);
}
constexpr int kWarp = 32, kCols = 128, kDepth = 128, kGrp = 32, kSCols = kCols / kGrp;
constexpr int kThreads = 128, kPreRows = 128, kBf16Stages = 8;
template <int Rows> constexpr int kStdStages = Rows == kPreRows ? 3 : 4;
template <int Rows, bool Compact = false> constexpr int kStages = Compact ? 8 : kStdStages<Rows>;
struct Operands {
    const u8 *values, *scales;
    u8 *output, *output_scales;
    bf16* bf16_out;
};
struct Tile {
    int row, end_row, col, end_col, group, groups;
};
template <int Rows> struct alignas(1024) Stage {
    u8 act[Rows][kDepth], w[kCols][kDepth];
    unsigned act_sc[kWarp][kSCols], w_sc[kWarp][kSCols];
};
struct Pipeline {
    unsigned long long barrier, ready;
    unsigned tmem;
};
struct TensorMaps {
    CUtensorMap act, w;
};
struct JoinedWeights {
    CUtensorMap w2;
    Bf16Projection first, second;
};
struct PrefillIn {
    const bf16* in;
    u8 *packed, *scales;
};
struct MapSpec {
    const void* data;
    int cols, d1, d2;
};
__device__ unsigned sm_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ uint64_t op_desc(const void* p) {
    return (uint64_t{2} << 61) | (uint64_t{1} << 46) | (uint64_t{8 * kDepth / 16} << 32) |
           (uint64_t{1} << 16) | (sm_addr(p) >> 4);
}
__device__ void copy_scales(unsigned dst, const void* src) {
    const uint64_t d = (uint64_t{1} << 46) | (uint64_t{8} << 32) | (sm_addr(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(d) : "memory");
}
__device__ void wait_stage(unsigned bar, bool phase) {
    asm volatile("{ .reg .pred r;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r, "
                 "[%0], %1;\n@!r bra.uni W; }" ::"r"(bar),
                 "r"(static_cast<unsigned>(phase))
                 : "memory");
}
template <int Rows>
__device__ void stage_ops(Stage<Rows>& st, const CUtensorMap* am, const CUtensorMap* wm,
                          unsigned bar, Tile t, int k) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(sm_addr(st.act)),
                 "l"(am), "r"(k), "r"(t.group), "r"(t.row), "r"(bar)
                 : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(sm_addr(st.w)),
                 "l"(wm), "r"(k), "r"(t.col), "r"(bar)
                 : "memory");
}
template <int Rows, bool Coal>
__device__ void stage_scales(Stage<Rows>& st, Operands op, Matrix w, Tile t, int k) {
    const int lane = i32(threadIdx.x);
    const int row = Coal ? (lane / kSCols) + ((lane % kSCols) * kWarp) : lane;
    const int wr = t.col + row;
    const int stride = w.cols / kGrp;
    const int64_t woff = (i64(wr / kGrp) * stride) + (k / kGrp);
    st.w_sc[row % kWarp][row / kWarp] =
        wr < t.end_col ? *reinterpret_cast<const unsigned*>(w.scales + woff) : 0x7f7f7f7fU;
    if (row < Rows) {
        const int64_t aoff = (((i64(t.row + row) * t.groups) + t.group) * stride) + (k / kGrp);
        st.act_sc[row % kWarp][row / kWarp] =
            t.row + row < t.end_row ? *reinterpret_cast<const unsigned*>(op.scales + aoff)
                                    : 0x7f7f7f7fU;
    }
}
template <int Rows> __device__ void multiply(Stage<Rows>& st, unsigned tmem, int slot, bool acc) {
    constexpr unsigned ins = (kCols / 16U << 24) | (Rows / 8U << 17) | (1U << 23);
    const unsigned sa = tmem + Rows + (static_cast<unsigned>(slot) * (2 * kSCols));
    const unsigned sb = sa + kSCols;
    copy_scales(sa, st.w_sc), copy_scales(sb, st.act_sc);
#pragma unroll
    for (unsigned c = 0; c < kDepth / kGrp; ++c)
        asm volatile("{ .reg .pred p;\nsetp.ne.u32 p, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                     "[%0], %1, %2, %3, [%5], [%6], p; }" ::"r"(tmem),
                     "l"(op_desc(st.w[0] + (c * kGrp))), "l"(op_desc(st.act[0] + (c * kGrp))),
                     "r"(ins | (c << 29) | (c << 4)), "r"(static_cast<unsigned>(acc || c != 0)),
                     "r"(sa), "r"(sb)
                     : "memory");
}
__device__ unsigned scale_exp(float mx) {
    const auto b = __float_as_uint(fmaxf(mx, 1.e-4F) * (1.0F / 448.0F));
    return ((b + 0x007fffffU) & 0x7f800000U) >> 23;
}
__device__ float inv_scale(unsigned e) {
    return e == 255 ? 0.0F : __uint_as_float((254U - e) << 23);
}
template <int Rows, bool Quant>
__device__ void store(Operands op, Matrix w, Tile t, unsigned tmem) {
    const unsigned addr = tmem + ((threadIdx.x / kWarp) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += 8) {
        unsigned vals[8];
        cuda::ptx::tcgen05_ld_32x32b(vals, addr + base), cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = t.row + base + i;
            const int c = t.col + i32(threadIdx.x);
            const int64_t off = (i64(r) * w.rows) + c;
            const bool ok = r < t.end_row && c < t.end_col;
            const auto rnd = __float2bfloat16(__uint_as_float(vals[i]));
            if constexpr (Quant) {
                const float v = __bfloat162float(rnd);
                float mx = fabsf(v);
#pragma unroll
                for (int d = kWarp / 2; d > 0; d /= 2)
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
                if (ok) {
                    const auto e = scale_exp(mx);
                    op.output[off] = __nv_fp8_e4m3(v * inv_scale(e)).__x;
                    if (threadIdx.x % kWarp == 0)
                        op.output_scales[off / kGrp] = static_cast<u8>(e);
                }
            } else if (ok) {
                op.bf16_out[off] = rnd;
            }
        }
    }
}
template <int Rows>
__device__ void store_split(unsigned tmem, Operands op, Matrix w, Tile t, int slice) {
    __shared__ float partial[Rows * kCols];
    const int lane = i32(threadIdx.x);
    const unsigned addr = tmem + ((threadIdx.x / kWarp) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += 8) {
        unsigned vals[8];
        cuda::ptx::tcgen05_ld_32x32b(vals, addr + base), cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i)
            partial[((base + i) * kCols) + lane] = __uint_as_float(vals[i]);
    }
    using Cl = cooperative_groups::cluster_group;
    Cl::sync();
    if (slice == 0) {
        const float* peer = Cl::map_shared_rank(partial, 1);
        const int c = t.col + lane;
#pragma unroll
        for (int i = 0; i < Rows; ++i)
            if (t.row + i < t.end_row && c < t.end_col)
                op.bf16_out[(i64(t.row + i) * w.rows) + c] = __float2bfloat16(
                    __fadd_rn(partial[(i * kCols) + lane], peer[(i * kCols) + lane]));
    }
    Cl::sync();
}
template <int Rows, bool Quant, bool Compact = false, int Slices = 1,
          int Stages = kStages<Rows, Compact>>
__device__ void project_tile(const CUtensorMap* am, const CUtensorMap* wm, Operands op, Matrix w,
                             Tile t, Stage<Rows> (&buf)[Stages], Pipeline& pl, int slice = 0) {
    constexpr int tcols = i32(std::bit_ceil(static_cast<unsigned>(Rows + (2 * kSCols * Stages))));
    constexpr bool coal = !Compact && Stages != kStdStages<Rows>;
    const unsigned bar = sm_addr(&pl.barrier);
    const unsigned rdy = sm_addr(&pl.ready);
    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;" ::"r"(bar),
                     "r"(rdy)
                     : "memory");
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &pl.tmem, tcols),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    bool phase = false;
    const int sw = w.cols / Slices;
    const int beg = slice * sw;
    for (int k = beg; k < beg + sw; k += Stages * kDepth) {
        const int act = Compact ? Stages : min(Stages, (beg + sw - k) / kDepth);
        if (threadIdx.x == 0) {
            asm volatile(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(rdy),
                "r"(static_cast<unsigned>(act * kDepth * (Rows + kCols)))
                : "memory");
#pragma unroll
            for (int i = 0; i < act; ++i)
                stage_ops(buf[i], am, wm, rdy, t, k + (i * kDepth));
        }
#pragma unroll
        for (int i = 0; i < act; ++i)
            stage_scales<Rows, coal>(buf[i], op, w, t, k + (i * kDepth));
        wait_stage(rdy, phase);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cuda::ptx::tcgen05_fence_before_thread_sync(), __syncthreads(),
            cuda::ptx::tcgen05_fence_after_thread_sync();
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < act; ++i)
                multiply(buf[i], pl.tmem, i, k != beg || i != 0);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bar)
                         : "memory");
        }
        wait_stage(bar, phase), phase = !phase, cuda::ptx::tcgen05_fence_after_thread_sync();
    }
    if constexpr (Slices == 2)
        store_split<Rows>(pl.tmem, op, w, t, slice);
    else
        store<Rows, Quant>(op, w, t, pl.tmem);
    __syncthreads();
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, pl.tmem, tcols);
}
template <int Rows, bool Quant, bool Compact = false, int Slices = 1,
          int Stages = kStages<Rows, Compact>>
__global__ __launch_bounds__(kThreads) void project(const __grid_constant__ TensorMaps maps,
                                                    Operands op, Matrix w, int rows) {
    __shared__ Stage<Rows> buf[Stages];
    __shared__ Pipeline pl;
    const int gs = i32(gridDim.z);
    const int g = i32(blockIdx.z);
    const int gc = w.rows / gs;
    const int c = (g * gc) + ((i32(blockIdx.x) / Slices) * kCols);
    project_tile<Rows, Quant, Compact, Slices>(
        &maps.act, &maps.w, op, w, {i32(blockIdx.y) * Rows, rows, c, (g + 1) * gc, g, gs}, buf, pl,
        i32(blockIdx.x) % Slices);
}
template <int Rows, int Slices = 1, int Stages = kStages<Rows>, bool RowTiles = false>
__global__ __launch_bounds__(kThreads) void project_pair(const __grid_constant__ TensorMaps maps,
                                                         const __grid_constant__ JoinedWeights pair,
                                                         Operands op, int rows) {
    __shared__ Stage<Rows> buf[Stages];
    __shared__ Pipeline pl;
    const int c = (i32(blockIdx.x) / Slices) * kCols;
    const bool first = c < pair.first.weight.rows;
    const auto p = first ? pair.first : pair.second;
    op.bf16_out = static_cast<bf16*>(p.output);
    const int r0 = RowTiles ? i32(blockIdx.y) * Rows : 0;
    const int c0 = first ? c : c - pair.first.weight.rows;
    const Tile tile{r0, rows, c0, p.weight.rows, 0, 1};
    project_tile<Rows, false, false, Slices, Stages>(&maps.act, first ? &maps.w : &pair.w2, op,
                                                     p.weight, tile, buf, pl,
                                                     i32(blockIdx.x) % Slices);
}
__global__ void quantize_prefill(PrefillIn p, int64_t groups) {
    const int64_t i = (i64(blockIdx.x) * blockDim.x) + threadIdx.x;
    const int64_t g = i / 8;
    if (g >= groups)
        return;
    const uint2 v = reinterpret_cast<const uint2*>(p.in)[i];
    const float a = __uint_as_float(v.x << 16);
    const float b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16);
    const float d = __uint_as_float(v.y & 0xffff0000U);
    float mx = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int dlt = 4; dlt > 0; dlt /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(mask, mx, dlt));
    const auto e = scale_exp(mx);
    const float inv = inv_scale(e);
    const unsigned lo = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3);
    const unsigned hi = __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<unsigned*>(p.packed)[i] = lo | (hi << 16);
    if (i % 8 == 0)
        p.scales[g] = static_cast<uint8_t>(e);
}
template <int Rows> cudaError_t encode_tmap(CUtensorMap& map, MapSpec m) {
    const auto w = static_cast<cuuint64_t>(m.cols);
    const bool is3d = m.d2 > 0;
    const cuuint64_t shape[]{w, static_cast<cuuint64_t>(m.d1), static_cast<cuuint64_t>(m.d2)};
    const cuuint64_t stride[]{w, w * static_cast<cuuint64_t>(m.d1)};
    const cuuint32_t t1 = is3d ? 1U : kCols;
    const cuuint32_t tile[]{kDepth, t1, static_cast<cuuint32_t>(Rows)};
    const cuuint32_t strides[]{1, 1, 1};
    return cuTensorMapEncodeTiled(
               &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, is3d ? 3 : 2,
               reinterpret_cast<void*>(uptr(m.data)), shape, stride, tile, strides,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               is3d ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS
               ? cudaSuccess
               : cudaErrorInvalidValue;
}
cudaError_t pack_act(PrefillIn p, int64_t vals, cudaStream_t s) {
    quantize_prefill<<<((vals - 1) / (256 * 4LL)) + 1, 256, 0, s>>>(p, vals / kGrp);
    return cudaGetLastError();
}
template <int Slices, typename Kernel, typename... Args>
cudaError_t dispatch(dim3 grid, cudaStream_t s, Kernel k, Args... args) {
    if constexpr (Slices == 2) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension, attr.val.clusterDim = {Slices, 1, 1};
        const cudaLaunchConfig_t cfg{grid, dim3(kThreads), 0, s, &attr, 1};
        return cudaLaunchKernelEx(&cfg, k, args...);
    }
    k<<<grid, kThreads, 0, s>>>(args...);
    return cudaGetLastError();
}
template <int Rows, bool Compact = false, int Slices = 1, int Stages = kStages<Rows, Compact>>
cudaError_t launch_tile(Operands op, Matrix w, int rows, int groups, cudaStream_t s,
                        PrefillIn pre = PrefillIn{}) {
    TensorMaps maps{};
    auto st = encode_tmap<Rows>(maps.act, {op.values, w.cols, groups, rows});
    st = st == cudaSuccess ? encode_tmap<kCols>(maps.w, {w.data, w.cols, w.rows, 0}) : st;
    st =
        st == cudaSuccess && pre.in != nullptr ? pack_act(pre, i64(rows) * groups * w.cols, s) : st;
    if (st != cudaSuccess)
        return st;
    const dim3 grid(((((w.rows / groups) - 1) / kCols) + 1) * Slices, ((rows - 1) / Rows) + 1,
                    groups);
    return op.bf16_out == nullptr
               ? dispatch<1>(grid, s, project<Rows, true, Compact>, maps, op, w, rows)
               : dispatch<Slices>(grid, s, project<Rows, false, Compact, Slices, Stages>, maps, op,
                                  w, rows);
}
template <int Rows, int Slices = 1, int Stages = kStages<Rows>, bool RowTiles = false>
cudaError_t launch_pair(PrefillIn src, Bf16Projection f, Bf16Projection g, int rows,
                        cudaStream_t s) {
    TensorMaps maps{};
    JoinedWeights pair{{}, f, g};
    auto st = encode_tmap<Rows>(maps.act, {src.packed, f.weight.cols, 1, rows});
    st = st == cudaSuccess
             ? encode_tmap<kCols>(maps.w, {f.weight.data, f.weight.cols, f.weight.rows, 0})
             : st;
    st = st == cudaSuccess
             ? encode_tmap<kCols>(pair.w2, {g.weight.data, g.weight.cols, g.weight.rows, 0})
             : st;
    st = st == cudaSuccess ? pack_act(src, i64(rows) * f.weight.cols, s) : st;
    if (st != cudaSuccess)
        return st;
    const dim3 grid(((f.weight.rows / kCols) + (g.weight.rows / kCols)) * Slices,
                    RowTiles ? ((rows - 1) / Rows) + 1 : 1);
    return dispatch<Slices>(grid, s, project_pair<Rows, Slices, Stages, RowTiles>, maps, pair,
                            Operands{src.packed, src.scales, nullptr, nullptr, nullptr}, rows);
}
cudaError_t prefill_proj(const void* in, Matrix w, void* out, int32_t rows, int32_t groups,
                         u8* packed, u8* scales, cudaStream_t s, int32_t max_rows) {
    if (rows > 0 && rows <= max_rows && groups > 0 && w.rows > 0 && w.rows % groups == 0 &&
        w.cols >= 128 && w.cols % 128 == 0 && w.format == WeightFormat::mxfp8 && in != nullptr &&
        out != nullptr && packed != nullptr && scales != nullptr && w.data != nullptr &&
        w.scales != nullptr && uptr(in) % sizeof(uint2) == 0 &&
        uptr(scales) % sizeof(unsigned) == 0 && uptr(w.scales) % sizeof(unsigned) == 0) {
        const Operands op{packed, scales, nullptr, nullptr, static_cast<bf16*>(out)};
        const PrefillIn src{static_cast<const bf16*>(in), packed, scales};
        if (rows <= 8)
            return launch_tile<8>(op, w, rows, groups, s, src);
        if (rows <= 16)
            return launch_tile<16>(op, w, rows, groups, s, src);
        return groups > 1 ? launch_tile<32>(op, w, rows, groups, s, src)
                          : launch_tile<kPreRows>(op, w, rows, groups, s, src);
    }
    return groups > 1 ? grouped_linear_compact(in, w, out, rows, groups, s)
                      : linear(in, w, out, rows, Scalar::bf16, Scalar::bf16, s);
}
cudaError_t launch_mxfp8_impl(const uint8_t* in, const uint8_t* in_sc, Matrix w, uint8_t* out,
                              uint8_t* out_sc, void* bf16_out, int32_t rows, int32_t groups,
                              cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || groups <= 0 || groups > 65535 || in == nullptr || in_sc == nullptr ||
        w.data == nullptr || w.scales == nullptr || w.format != WeightFormat::mxfp8 ||
        w.rows <= 0 || w.cols < 128 || w.cols % 128 != 0 || w.rows % groups != 0 ||
        (bf16_out == nullptr && (out == nullptr || out_sc == nullptr)))
        return cudaErrorInvalidValue;
    const Operands op{in, in_sc, out, out_sc, static_cast<bf16*>(bf16_out)};
    if (rows <= 32 && groups == 1 && op.bf16_out != nullptr && w.rows == 5120 && w.cols == 8192) {
        if (rows == 6)
            return launch_tile<8, false, 2, 8>(op, w, rows, groups, s);
        if (rows == 12)
            return launch_tile<16, false, 2, 8>(op, w, rows, groups, s);
        if (rows <= 8)
            return launch_tile<8, false, 2>(op, w, rows, groups, s);
        return rows <= 16 ? launch_tile<16, false, 2>(op, w, rows, groups, s)
                          : launch_tile<32, false, 2>(op, w, rows, groups, s);
    }
    const int ct = ((w.rows - 1) / kCols) + 1;
    const int rt = ((rows - 1) / 32) + 1;
    if (rows > 32 && rt <= 3 && groups == 1 && op.bf16_out != nullptr &&
        w.cols >= 4 * kBf16Stages * kDepth && w.cols % (kBf16Stages * kDepth) == 0 &&
        ct <= 128 / rt)
        return launch_tile<32, false, 1, kBf16Stages>(op, w, rows, groups, s);
    if (rows >= 512 && rows <= 1024)
        return launch_tile<kPreRows>(op, w, rows, groups, s);
    if (rows <= 16 && groups == 8 && w.rows == 8192 && w.cols == 4096 && op.bf16_out == nullptr)
        return rows <= 8 ? launch_tile<8, true>(op, w, rows, groups, s)
                         : launch_tile<16, true>(op, w, rows, groups, s);
    if (rows <= 8)
        return launch_tile<8>(op, w, rows, groups, s);
    return rows <= 16 ? launch_tile<16>(op, w, rows, groups, s)
                      : launch_tile<32>(op, w, rows, groups, s);
}
}
cudaError_t quantize_prefill_mxfp8(const void* input, uint8_t* packed, uint8_t* scales,
                                   int64_t values, cudaStream_t stream) {
    return values == 0
               ? cudaSuccess
               : pack_act({static_cast<const bf16*>(input), packed, scales}, values, stream);
}
cudaError_t linear_prefill_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                 uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    return prefill_proj(input, weight, output, rows, 1, packed, scales, stream, 256);
}
cudaError_t linear_prefill_mxfp8_grouped(const void* input, Matrix weight, void* output,
                                         int32_t rows, int32_t groups, uint8_t* packed,
                                         uint8_t* scales, cudaStream_t stream) {
    return prefill_proj(input, weight, output, rows, groups, packed, scales, stream, 256);
}
cudaError_t linear_prefill_mxfp8_wide(const void* input, Matrix weight, void* output, int32_t rows,
                                      uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    return prefill_proj(input, weight, output, rows, 1, packed, scales, stream, 1024);
}
cudaError_t linear_pair_mxfp8(const void* input, Bf16Projection first, Bf16Projection second,
                              int32_t rows, uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    const auto ok = [](Bf16Projection p) {
        const auto& w = p.weight;
        return w.rows > 0 && w.rows % 128 == 0 && w.cols >= 128 && w.cols % 128 == 0 &&
               w.format == WeightFormat::mxfp8 && p.output != nullptr && w.data != nullptr &&
               w.scales != nullptr && uptr(w.scales) % sizeof(unsigned) == 0;
    };
    const bool qkv = first.weight.rows == qkv_projection_query_rank &&
                     second.weight.rows == head_width &&
                     first.weight.cols == qkv_projection_input_width &&
                     second.weight.cols == qkv_projection_input_width;
    const bool wide = qkv && rows >= retained_projection_pair_min_rows &&
                      rows <= retained_projection_pair_max_rows;
    if (rows > 0 && (rows <= compact_projection_pair_rows || wide) &&
        first.weight.cols == second.weight.cols && input != nullptr && packed != nullptr &&
        scales != nullptr && uptr(input) % sizeof(uint2) == 0 &&
        uptr(scales) % sizeof(unsigned) == 0 && ok(first) && ok(second)) {
        const PrefillIn src{static_cast<const bf16*>(input), packed, scales};
        if (wide)
            return launch_pair<16, 1, kBf16Stages, true>(src, first, second, rows, stream);
        if (rows <= 8)
            return launch_pair<8>(src, first, second, rows, stream);
        if (rows <= 16)
            return launch_pair<16>(src, first, second, rows, stream);
        return rows <= 32 && qkv ? launch_pair<32, 2>(src, first, second, rows, stream)
                                 : launch_pair<32>(src, first, second, rows, stream);
    }
    if (const auto st =
            linear_prefill_mxfp8(input, first.weight, first.output, rows, packed, scales, stream);
        st != cudaSuccess)
        return st;
    return linear_prefill_mxfp8(input, second.weight, second.output, rows, packed, scales, stream);
}
cudaError_t grouped_linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                                 uint8_t* output, uint8_t* output_scales, int32_t rows,
                                 int32_t groups, cudaStream_t stream) {
    return launch_mxfp8_impl(input, input_scales, weight, output, output_scales, nullptr, rows,
                             groups, stream);
}
cudaError_t linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                         void* output, int32_t rows, cudaStream_t stream) {
    return launch_mxfp8_impl(input, input_scales, weight, nullptr, nullptr, output, rows, 1,
                             stream);
}
}
