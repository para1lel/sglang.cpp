#include "sglang/model_deepseek_v41/core.h"
#include "sglang/ops/deepseek_v41.h"
#include <cuda_bf16.h>
#include <algorithm>
namespace sglang::deepseek_v41 {
namespace {
constexpr int kTileRows = 32;
constexpr int kTileK = 64;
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
    return rows > 512 ? 4 : 16;
}
__device__ void project_tile(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&v)[4]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
struct ProjTile {
    int row;
    int col;
    int group;
    int item;
};
__device__ ProjTile proj_tile() {
    const auto t = static_cast<int>(threadIdx.x);
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    return {(warp / 3) * kMmaRows, (warp % 3) * kMmaCols, lane / 4, lane % 4};
}
__global__ void prenorm_project(const __nv_bfloat16* residual, const float* weights, float* dots,
                                int rows) {
    __shared__ uint32_t input[kTileRows][kTileK + 4];
    __shared__ uint32_t weight[hc_coefficients][kTileK + 4];
    const auto block_row = static_cast<int>(blockIdx.x) * kTileRows;
    const auto split = static_cast<int>(blockIdx.y);
    const auto splits = static_cast<int>(gridDim.y);
    constexpr int tiles = kResWidth / kTileK;
    const int count = tiles / splits;
    const int rem = tiles % splits;
    const int first = (count * split) + min(split, rem);
    const int last = first + count + (split < rem ? 1 : 0);
    const auto thread = static_cast<int>(threadIdx.x);
    const auto tile = proj_tile();
    float accum[4]{};
    float sq_even = 0.0F;
    float sq_odd = 0.0F;
    const int in_r = thread / 8;
    const int in_c = (thread % 8) * 8;
    for (int kt = first; kt < last; ++kt) {
        const int start = kt * kTileK;
        const uint4 v = block_row + in_r < rows
                            ? reinterpret_cast<const uint4*>(
                                  residual + (static_cast<size_t>(block_row + in_r) * kResWidth) +
                                  start + in_c)[0]
                            : uint4{};
        const uint32_t words[4]{v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b0 = words[i] << 16U;
            const uint32_t b1 = words[i] & 0xffff0000U;
            input[in_r][in_c + (i * 2)] = b0;
            input[in_r][in_c + (i * 2) + 1] = b1;
            const float f0 = __uint_as_float(b0);
            const float f1 = __uint_as_float(b1);
            sq_even = __fmaf_rn(f0, f0, sq_even);
            sq_odd = __fmaf_rn(f1, f1, sq_odd);
        }
        for (int item = thread; item < hc_coefficients * (kTileK / 4); item += kThreads) {
            const int r = item / (kTileK / 4);
            const int c = (item % (kTileK / 4)) * 4;
            const float4 fv = reinterpret_cast<const float4*>(
                weights + (static_cast<size_t>(r) * kResWidth) + start + c)[0];
            const float vals[4]{fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto bits = __float_as_uint(vals[i]);
                weight[r][c + i] = (bits + 0xfffU + ((bits >> 13U) & 1U)) & 0xffffe000U;
            }
        }
        __syncthreads();
        if (tile.row < kTileRows) {
            const int a_row = tile.row + tile.group;
            const int b_row = tile.col + tile.group;
            for (int k = tile.item; k < kTileK; k += kMmaK) {
                const uint32_t a[]{
                    input[a_row][k],
                    input[a_row + 8][k],
                    input[a_row][k + 4],
                    input[a_row + 8][k + 4],
                };
                const uint32_t b[]{weight[b_row][k], weight[b_row][k + 4]};
                project_tile(a, b, accum);
            }
        }
        __syncthreads();
    }
    auto* partial = dots + (static_cast<size_t>(split) * rows * kDirectParts);
    float sq = sq_even + sq_odd;
    sq += __shfl_xor_sync(0xffffffffU, sq, 4);
    sq += __shfl_xor_sync(0xffffffffU, sq, 2);
    sq += __shfl_xor_sync(0xffffffffU, sq, 1);
    if (in_c == 0 && block_row + in_r < rows)
        partial[(static_cast<size_t>(block_row + in_r) * kDirectParts) + hc_coefficients] = sq;
    if (tile.row >= kTileRows)
        return;
    const int row = block_row + tile.row + tile.group;
    const int col = tile.col + (2 * tile.item);
    if (row < rows) {
        partial[(static_cast<size_t>(row) * kDirectParts) + col] = accum[0];
        partial[(static_cast<size_t>(row) * kDirectParts) + col + 1] = accum[1];
    }
    if (row + 8 < rows) {
        partial[(static_cast<size_t>(row + 8) * kDirectParts) + col] = accum[2];
        partial[(static_cast<size_t>(row + 8) * kDirectParts) + col + 1] = accum[3];
    }
}
template <int Stride> __device__ float sinkhorn_sum(float v) {
    v += __shfl_xor_sync(0xffffffffU, v, 2 * Stride);
    return v + __shfl_xor_sync(0xffffffffU, v, Stride);
}
__global__ void prenorm_coefficients(const float* dots, int rows, MhcWeights weights, int splits,
                                     float* coefficients) {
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
        const float logit = fmaf(norm, weights.scale[group], weights.base[lane]);
        const float sig = 1.0F / (1.0F + expf(-logit));
        out[lane] = group == 0 ? sig + kMixEps : sig * 2.0F;
    }
    const int idx = (lane % (hc_streams * hc_streams)) + (2 * hc_streams);
    const float val = __shfl_sync(0xffffffffU, norm, idx);
    float logit = fmaf(val, weights.scale[2], weights.base[idx]);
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
size_t mhc_tf32_scratch_bytes(int rows) noexcept {
    if (rows <= 0)
        return 0;
    const auto n = static_cast<size_t>(rows);
    const auto s = static_cast<size_t>(tf32_splits(rows));
    return std::max(s * n, size_t{16} * std::min(n, size_t{512})) * kDirectParts * sizeof(float);
}
void mhc_mix_tf32(const MhcWeights& w, const void* res, float* cur, float* dots, int rows,
                  cudaStream_t s) {
    if (rows <= 0)
        return;
    if (dots == nullptr || rows <= 256) {
        check_cuda(mhc_mix(res, w.projection, w.scale, w.base, cur, rows, hidden_width, rms_epsilon,
                           kMixEps, kSinkhorn, s, MhcPrecision::tf32));
        return;
    }
    const int splits = tf32_splits(rows);
    const dim3 grid(static_cast<unsigned>((rows + kTileRows - 1) / kTileRows),
                    static_cast<unsigned>(splits));
    prenorm_project<<<grid, kThreads, 0, s>>>(static_cast<const __nv_bfloat16*>(res), w.projection,
                                              dots, rows);
    check_cuda(cudaGetLastError());
    prenorm_coefficients<<<static_cast<unsigned>(rows), kWarp, 0, s>>>(dots, rows, w, splits, cur);
    check_cuda(cudaGetLastError());
}
}
