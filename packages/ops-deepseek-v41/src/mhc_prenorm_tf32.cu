#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cuda_bf16.h>
#include <algorithm>
namespace sglang::ops_deepseek_v41 {
namespace {
using namespace sglang::deepseek_v41;
constexpr int kTileRows = 64;
constexpr int kTileK = 64;
constexpr int kStages = 2;
constexpr int kMmaRows = 16;
constexpr int kMmaCols = 8;
constexpr int kMmaK = 8;
constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kDirectParts = hc_coefficients + 1;
constexpr int kResWidth = hc_streams * hidden_width;
constexpr int kSinkhorn = 20;
constexpr float kMixEps = 1e-6F;
int tf32_splits(int rows) noexcept {
    return rows > 512 ? 8 : 16;
}
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst_smem, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(dst_smem), "l"(src)
                 : "memory");
}
__device__ __forceinline__ uint32_t tf32_rne(uint32_t bits) {
    return (bits + 0xfffU + ((bits >> 13U) & 1U)) & 0xffffe000U;
}
__device__ __forceinline__ void project_tile(const uint32_t (&a)[4], const uint32_t (&b)[2],
                                             float (&v)[4]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
struct alignas(128) ProjSmem {
    uint16_t input[kStages][kTileRows][kTileK + 8];
    uint32_t weight[kStages][hc_coefficients][kTileK + 4];
    float red[4][kMmaRows][hc_coefficients];
};
struct LoadSpan {
    int block_row;
    int rows;
    int start;
};
__device__ void stage_load(ProjSmem& sh, int stage, const __nv_bfloat16* residual,
                           const float* weights, LoadSpan sp) {
    const auto t = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = t + (i * kThreads);
        const int r = idx / 8;
        const int c = (idx % 8) * 8;
        if (sp.block_row + r < sp.rows)
            cp_async16(smem_addr(&sh.input[stage][r][c]),
                       residual + (static_cast<size_t>(sp.block_row + r) * kResWidth) + sp.start +
                           c);
        else
            *reinterpret_cast<uint4*>(&sh.input[stage][r][c]) = uint4{};
    }
    for (int idx = t; idx < hc_coefficients * (kTileK / 4); idx += kThreads) {
        const int r = idx / (kTileK / 4);
        const int c = (idx % (kTileK / 4)) * 4;
        cp_async16(smem_addr(&sh.weight[stage][r][c]),
                   weights + (static_cast<size_t>(r) * kResWidth) + sp.start + c);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ void stage_compute(const ProjSmem& sh, int stage, float (&accum)[3][4], float& sq_even,
                              float& sq_odd) {
    const auto t = static_cast<int>(threadIdx.x);
    const int in_r = t / 4;
    const int in_c = (t % 4) * 16;
    const auto* iv = reinterpret_cast<const uint4*>(&sh.input[stage][in_r][in_c]);
    const uint4 v0 = iv[0];
    const uint4 v1 = iv[1];
    const uint32_t words[8]{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (const uint32_t w : words) {
        const float f0 = __uint_as_float(w << 16U);
        const float f1 = __uint_as_float(w & 0xffff0000U);
        sq_even = __fmaf_rn(f0, f0, sq_even);
        sq_odd = __fmaf_rn(f1, f1, sq_odd);
    }
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    const int a_row = ((warp / 2) * kMmaRows) + (lane / 4);
    const int k_base = (warp % 2) * (kTileK / 2);
    const int item = lane % 4;
    const int grp = lane / 4;
#pragma unroll
    for (int ks = 0; ks < kTileK / 2; ks += kMmaK) {
        const int k = k_base + ks + item;
        const uint32_t a[]{
            static_cast<uint32_t>(sh.input[stage][a_row][k]) << 16U,
            static_cast<uint32_t>(sh.input[stage][a_row + 8][k]) << 16U,
            static_cast<uint32_t>(sh.input[stage][a_row][k + 4]) << 16U,
            static_cast<uint32_t>(sh.input[stage][a_row + 8][k + 4]) << 16U,
        };
#pragma unroll
        for (int col = 0; col < 3; ++col) {
            const int b_row = (col * kMmaCols) + grp;
            const uint32_t b[]{
                tf32_rne(sh.weight[stage][b_row][k]),
                tf32_rne(sh.weight[stage][b_row][k + 4]),
            };
            project_tile(a, b, accum[col]);
        }
    }
}
__global__ void prenorm_project(const __nv_bfloat16* residual, const float* weights, float* dots,
                                int rows) {
    __shared__ ProjSmem sh;
    const auto block_row = static_cast<int>(blockIdx.x) * kTileRows;
    const auto split = static_cast<int>(blockIdx.y);
    const auto splits = static_cast<int>(gridDim.y);
    constexpr int tiles = kResWidth / kTileK;
    const int count = tiles / splits;
    const int rem = tiles % splits;
    const int first = (count * split) + min(split, rem);
    const int last = first + count + (split < rem ? 1 : 0);
    float accum[3][4]{};
    float sq_even = 0.0F;
    float sq_odd = 0.0F;
    if (first < last)
        stage_load(sh, 0, residual, weights, {block_row, rows, first * kTileK});
    for (int kt = first; kt < last; ++kt) {
        const int cur = (kt - first) % kStages;
        if (kt + 1 < last)
            stage_load(sh, (cur + 1) % kStages, residual, weights,
                       {block_row, rows, (kt + 1) * kTileK});
        if (kt + 1 < last)
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        stage_compute(sh, cur, accum, sq_even, sq_odd);
        __syncthreads();
    }
    const auto t = static_cast<int>(threadIdx.x);
    auto* partial = dots + (static_cast<size_t>(split) * rows * kDirectParts);
    const int in_r = t / 4;
    float sq = sq_even + sq_odd;
    sq += __shfl_xor_sync(0xffffffffU, sq, 2);
    sq += __shfl_xor_sync(0xffffffffU, sq, 1);
    if (t % 4 == 0 && block_row + in_r < rows)
        partial[(static_cast<size_t>(block_row + in_r) * kDirectParts) + hc_coefficients] = sq;
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    const int rg = warp / 2;
    const int grp = lane / 4;
    const int item = lane % 4;
    if (warp % 2 == 1) {
#pragma unroll
        for (int col = 0; col < 3; ++col) {
            const int c = (col * kMmaCols) + (2 * item);
            sh.red[rg][grp][c] = accum[col][0];
            sh.red[rg][grp][c + 1] = accum[col][1];
            sh.red[rg][grp + 8][c] = accum[col][2];
            sh.red[rg][grp + 8][c + 1] = accum[col][3];
        }
    }
    __syncthreads();
    if (warp % 2 != 0)
        return;
    const int r0 = block_row + (rg * kMmaRows) + grp;
    const int r1 = r0 + 8;
#pragma unroll
    for (int col = 0; col < 3; ++col) {
        const int c = (col * kMmaCols) + (2 * item);
        if (r0 < rows) {
            partial[(static_cast<size_t>(r0) * kDirectParts) + c] =
                accum[col][0] + sh.red[rg][grp][c];
            partial[(static_cast<size_t>(r0) * kDirectParts) + c + 1] =
                accum[col][1] + sh.red[rg][grp][c + 1];
        }
        if (r1 < rows) {
            partial[(static_cast<size_t>(r1) * kDirectParts) + c] =
                accum[col][2] + sh.red[rg][grp + 8][c];
            partial[(static_cast<size_t>(r1) * kDirectParts) + c + 1] =
                accum[col][3] + sh.red[rg][grp + 8][c + 1];
        }
    }
}
template <int Stride> __device__ float sinkhorn_sum(float v) {
    v += __shfl_xor_sync(0xffffffffU, v, 2 * Stride);
    return v + __shfl_xor_sync(0xffffffffU, v, Stride);
}
__global__ void prenorm_coefficients(const float* dots, int rows, const float* scale,
                                     const float* base, int splits, float* coefficients) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    float dot = 0.0F;
    float sumsq = 0.0F;
    const int coeff = lane % hc_coefficients;
    for (int s = 0; s < splits; ++s) {
        const size_t entry = ((static_cast<size_t>(s) * rows) + row) * kDirectParts;
        dot += dots[entry + coeff];
        sumsq += dots[entry + hc_coefficients];
    }
    const float norm = dot * rsqrtf((sumsq / kResWidth) + rms_epsilon);
    auto* out = coefficients + (static_cast<size_t>(row) * hc_coefficients);
    if (lane < 8) {
        const int group = lane / hc_streams;
        const float logit = fmaf(norm, scale[group], base[lane]);
        const float sig = 1.0F / (1.0F + expf(-logit));
        out[lane] = group == 0 ? sig + kMixEps : sig * 2.0F;
    }
    const int idx = (lane % (hc_streams * hc_streams)) + (2 * hc_streams);
    const float val = __shfl_sync(0xffffffffU, norm, idx);
    float logit = fmaf(val, scale[2], base[idx]);
    float mx = fmaxf(logit, __shfl_xor_sync(0xffffffffU, logit, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1));
    logit = expf(logit - mx);
    logit = (logit / sinkhorn_sum<1>(logit)) + kMixEps;
    logit /= sinkhorn_sum<4>(logit) + kMixEps;
    for (int it = 1; it < kSinkhorn; ++it) {
        logit /= sinkhorn_sum<1>(logit) + kMixEps;
        logit /= sinkhorn_sum<4>(logit) + kMixEps;
    }
    if (lane < 16)
        out[idx] = logit;
}
}
size_t mhc_tf32_scratch_bytes(int32_t rows) noexcept {
    if (rows <= 0)
        return 0;
    const auto n = static_cast<size_t>(rows);
    const auto s = static_cast<size_t>(tf32_splits(rows));
    return std::max(s * n, size_t{16} * std::min(n, size_t{512})) * kDirectParts * sizeof(float);
}
cudaError_t mhc_mix_tf32(const float* proj, const float* scale, const float* base, const void* res,
                         float* cur, float* dots, int32_t rows, cudaStream_t s) {
    if (rows <= 0)
        return cudaSuccess;
    if (dots == nullptr || rows <= 256)
        return deepseek_v41::mhc_mix(res, proj, scale, base, cur, rows, hidden_width, rms_epsilon,
                                     kMixEps, kSinkhorn, s, MhcPrecision::tf32);
    const int splits = tf32_splits(rows);
    const dim3 grid(static_cast<unsigned>((rows + kTileRows - 1) / kTileRows),
                    static_cast<unsigned>(splits));
    prenorm_project<<<grid, kThreads, 0, s>>>(static_cast<const __nv_bfloat16*>(res), proj, dots,
                                              rows);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    prenorm_coefficients<<<static_cast<unsigned>(rows), kWarp, 0, s>>>(dots, rows, scale, base,
                                                                       splits, cur);
    return cudaGetLastError();
}
}