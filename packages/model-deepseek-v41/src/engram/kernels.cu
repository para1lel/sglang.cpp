#include "sglang/model_deepseek_v41/core.h"
#include <cuda_fp8.h>
#include <cuda_runtime.h>
namespace sglang::deepseek_v41 {
namespace {
constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int warps_per_block = block_threads / warp_size;
constexpr unsigned full_warp = 0xffffffff;
constexpr uint32_t local_row_bit = 1U << 31;
constexpr int fragment_width = 8;
constexpr int fragment_pairs = fragment_width / 2;
constexpr int fragment_rows = 4;
constexpr int row_width = block_threads * fragment_width;
constexpr int projection_width = (hc_streams + 1) * hidden_width;
constexpr float gate_clamp = 1e-6F;
constexpr float inverse_sqrt_width = 0x1.c9f25cp-7F;
constexpr float log2_e = 0x1.715476p+0F;
static_assert(sizeof(EngramPackedRow) == engram_row_width + engram_scale_width);
static_assert(hidden_width == 5120);
__device__ uint32_t bucket(uint64_t hash, EngramHashColumn col) {
    const uint64_t rem = hash - (__umul64hi(hash, col.reciprocal) * col.prime);
    return static_cast<uint32_t>(rem >= col.prime ? rem - col.prime : rem) + col.offset;
}
__global__ void pack_requests(const int32_t* history, const uint32_t* token_map, unsigned rows,
                              __grid_constant__ const EngramHashLayout layout, int rank,
                              EngramRoutes routes) {
    const unsigned row = (blockIdx.x * warps_per_block) + (threadIdx.x / warp_size);
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows)
        return;
    unsigned long long prod =
        lane < engram_lookbacks
            ? token_map[history[(row * engram_lookbacks) + lane]] * layout.multipliers[lane]
            : 0;
    const auto h2 = __shfl_sync(full_warp, prod, 0) ^ __shfl_sync(full_warp, prod, 1);
    const auto h3 = h2 ^ __shfl_sync(full_warp, prod, 2);
    const auto h4 = h3 ^ __shfl_sync(full_warp, prod, 3);
    int owner = rank;
    uint32_t local_row = 0;
    if (lane < engram_columns) {
        auto hash = h4;
        if (lane < engram_heads)
            hash = h2;
        else if (lane < 2 * engram_heads)
            hash = h3;
        const auto id = bucket(hash, layout.columns[lane]);
        owner = static_cast<int>(id >= layout.shard_end[0]) +
                static_cast<int>(id >= layout.shard_end[1]) +
                static_cast<int>(id >= layout.shard_end[2]);
        local_row = id - (owner == 0 ? 0 : layout.shard_end[owner - 1]);
    }
    const unsigned remote = __ballot_sync(full_warp, static_cast<int>(owner != rank));
    if (lane >= engram_columns)
        return;
    const unsigned out = (row * engram_columns) + lane;
    if (owner == rank) {
        routes.rows[out] = local_row_bit | local_row;
        return;
    }
    const unsigned same = __match_any_sync(remote, owner);
    const int leader = __ffs(static_cast<int>(same)) - 1;
    unsigned first =
        static_cast<unsigned>(leader) == lane ? atomicAdd(&routes.counts[owner], __popc(same)) : 0;
    first = __shfl_sync(same, first, leader);
    const auto route = (static_cast<unsigned>(owner) * rows * engram_columns) + first +
                       static_cast<unsigned>(__popc(same & ((1U << lane) - 1U)));
    routes.requests[route] = local_row;
    routes.rows[out] = route;
}
__global__ void pack_responses(const uint32_t* requests, Matrix shard, EngramPackedRow* results,
                               unsigned count) {
    const unsigned idx = (blockIdx.x * warps_per_block) + (threadIdx.x / warp_size);
    const unsigned lane = threadIdx.x % warp_size;
    if (idx >= count)
        return;
    const auto row = requests[idx];
    results[idx].values[lane] =
        static_cast<const uint64_t*>(shard.data)[(static_cast<size_t>(row) * warp_size) + lane];
    if (lane == 0)
        results[idx].scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
}
__global__ void unpack(const uint32_t* routes, unsigned stride, EngramOffsets offsets, Matrix shard,
                       const EngramPackedRow* result, uint4* output, unsigned count) {
    const unsigned idx = (blockIdx.x * warps_per_block) + (threadIdx.x / warp_size);
    const unsigned lane = threadIdx.x % warp_size;
    if (idx >= count)
        return;
    const auto route = routes[idx];
    unsigned long long scales = 0;
    uint64_t values = 0;
    if ((route & local_row_bit) != 0) {
        const auto row = route & ~local_row_bit;
        values =
            static_cast<const uint64_t*>(shard.data)[(static_cast<size_t>(row) * warp_size) + lane];
        if (lane == 0)
            scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
    } else {
        const unsigned owner = route / stride;
        const auto& row = result[offsets.start[owner] + route - (owner * stride)];
        values = row.values[lane];
        if (lane == 0)
            scales = row.scales;
    }
    scales = __shfl_sync(full_warp, scales, 0);
    const unsigned byte = static_cast<unsigned>(scales >> ((lane / 4) * 8)) & 255U;
    unsigned scale_bits = byte << 23;
    if (byte == 0)
        scale_bits = 0x00400000U;
    else if (byte == 255)
        scale_bits = 0x7fc00000U;
    const float scale = __uint_as_float(scale_bits);
    unsigned conv[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        auto pair = __half22float2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(values >> (16U * i)), __NV_E4M3));
        const auto bf16 = __float22bfloat162_rn({pair.x * scale, pair.y * scale});
        conv[i] = static_cast<unsigned>(__bfloat16_as_ushort(__low2bfloat16(bf16))) |
                  (static_cast<unsigned>(__bfloat16_as_ushort(__high2bfloat16(bf16))) << 16);
    }
    output[(idx * warp_size) + lane] = make_uint4(conv[0], conv[1], conv[2], conv[3]);
}
struct Pair {
    unsigned long long bits;
    __device__ Pair operator+(Pair r) const {
        Pair out{};
        asm("add.f32x2 %0, %1, %2;" : "=l"(out.bits) : "l"(bits), "l"(r.bits));
        return out;
    }
    __device__ Pair operator*(Pair r) const {
        Pair out{};
        asm("mul.f32x2 %0, %1, %2;" : "=l"(out.bits) : "l"(bits), "l"(r.bits));
        return out;
    }
};
struct GateSums {
    float hidden_sq, key_sq, dot;
};
__device__ Pair to_fp32x2(uint32_t bits) {
    return {((static_cast<unsigned long long>(bits) & 0xffff0000ULL) << 32) | (bits << 16)};
}
__device__ Pair fma_pair(Pair a, Pair b, Pair c) {
    Pair out{};
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(out.bits) : "l"(a.bits), "l"(b.bits), "l"(c.bits));
    return out;
}
__device__ uint32_t to_bf16x2(Pair p) {
    uint32_t out{};
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
        : "=r"(out)
        : "f"(__uint_as_float(static_cast<uint32_t>(p.bits >> 32))),
          "f"(__uint_as_float(static_cast<uint32_t>(p.bits))));
    return out;
}
__device__ void to_float_frag(Pair (&out)[fragment_pairs], uint4 f) {
    out[0] = to_fp32x2(f.x);
    out[1] = to_fp32x2(f.y);
    out[2] = to_fp32x2(f.z);
    out[3] = to_fp32x2(f.w);
}
__device__ float reg_sum(const Pair (&a)[fragment_rows][fragment_pairs],
                         const Pair (&b)[fragment_rows][fragment_pairs]) {
    Pair s[fragment_rows];
#pragma unroll
    for (int r = 0; r < fragment_rows; ++r)
        s[r] = fma_pair(a[r][0], b[r][0], a[r][1] * b[r][1]) +
               fma_pair(a[r][2], b[r][2], a[r][3] * b[r][3]);
    const Pair tot = (s[0] + s[1]) + (s[2] + s[3]);
    return __uint_as_float(static_cast<uint32_t>(tot.bits)) +
           __uint_as_float(static_cast<uint32_t>(tot.bits >> 32));
}
__device__ GateSums warp_sum(GateSums s, int step) {
#pragma unroll
    for (; step > 0; step /= 2) {
        s.hidden_sq += __shfl_xor_sync(full_warp, s.hidden_sq, step);
        s.key_sq += __shfl_xor_sync(full_warp, s.key_sq, step);
        s.dot += __shfl_xor_sync(full_warp, s.dot, step);
    }
    return s;
}
struct Ratio {
    float num;
    float den;
};
__device__ float div_f32(Ratio ratio) {
    float r{};
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(ratio.num), "f"(ratio.den));
    return r;
}
__device__ float similarity_gate(GateSums s) {
    float rh{};
    float rk{};
    asm("rsqrt.approx.ftz.f32 %0, %1;"
        : "=f"(rh)
        : "f"(div_f32({s.hidden_sq, hidden_width}) + rms_epsilon));
    asm("rsqrt.approx.ftz.f32 %0, %1;"
        : "=f"(rk)
        : "f"(div_f32({s.key_sq, hidden_width}) + rms_epsilon));
    const float score = (rh * rk) * inverse_sqrt_width * s.dot;
    float root{};
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(fmaxf(fabsf(score), gate_clamp)));
    float ex{};
    asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"((score < 0.0F ? root : -root) * log2_e));
    return div_f32({1.0F, 1.0F + ex});
}
struct GateInputs {
    const uint4* projection;
    const uint4* q_weights;
    const uint4* k_weights;
};
__global__ void gate(uint4* residual, GateInputs in, const uint16_t* image_mask) {
    const uint4* projection = in.projection;
    const uint4* q_weights = in.q_weights;
    const uint4* k_weights = in.k_weights;
    const auto row = static_cast<size_t>(blockIdx.x / hc_streams);
    if (image_mask != nullptr && image_mask[row] != 0)
        return;
    const auto stream = static_cast<size_t>(blockIdx.x % hc_streams);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const auto woff = stream * (hidden_width / fragment_width);
    auto* hidden = residual + (row * hc_streams * hidden_width / fragment_width) + woff;
    const auto* proj = projection + (row * projection_width / fragment_width);
    const auto* key = proj + woff;
    const auto* val = proj + (hc_streams * hidden_width / fragment_width);
    Pair x[fragment_rows][fragment_pairs];
    Pair k[fragment_rows][fragment_pairs];
    Pair q[fragment_rows][fragment_pairs];
#pragma unroll
    for (int i = 0; i < fragment_rows; ++i) {
        const int f = tid + (i * block_threads);
        const bool ok = (i * row_width) + (tid * fragment_width) < hidden_width;
        const uint4 z{};
        to_float_frag(x[i], ok ? hidden[f] : z);
        to_float_frag(k[i], ok ? key[f] : z);
        to_float_frag(q[i], ok ? q_weights[woff + f] : z);
        Pair g[fragment_pairs];
        to_float_frag(g, ok ? k_weights[woff + f] : z);
#pragma unroll
        for (int p = 0; p < fragment_pairs; ++p)
            q[i][p] = (x[i][p] * q[i][p]) * g[p];
    }
    GateSums sums = warp_sum({reg_sum(x, x), reg_sum(k, k), reg_sum(q, k)}, warp_size / 2);
    __shared__ GateSums wsums[warps_per_block];
    __shared__ float gval;
    if (lane == 0)
        wsums[warp] = sums;
    __syncthreads();
    if (warp == 0) {
        sums = warp_sum(wsums[lane % warps_per_block], warps_per_block / 2);
        if (lane == 0)
            gval = similarity_gate(sums);
    }
    __syncthreads();
    const auto bits = static_cast<unsigned long long>(__float_as_uint(gval));
    const Pair gpair{(bits << 32) | bits};
#pragma unroll
    for (int i = 0; i < fragment_rows - 1; ++i) {
        const int f = tid + (i * block_threads);
        if ((i * row_width) + (tid * fragment_width) < hidden_width) {
            Pair v[fragment_pairs];
            to_float_frag(v, val[f]);
            uint32_t out[fragment_pairs];
#pragma unroll
            for (int p = 0; p < fragment_pairs; ++p)
                out[p] = to_bf16x2(fma_pair(gpair, v[p], x[i][p]));
            hidden[f] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}
}
cudaError_t engram_pack_requests(const int32_t* history, const uint32_t* token_map,
                                 EngramHashLayout layout, int rows, int rank, EngramRoutes routes,
                                 cudaStream_t stream) {
    pack_requests<<<(rows + warps_per_block - 1) / warps_per_block, block_threads, 0, stream>>>(
        history, token_map, static_cast<unsigned>(rows), layout, rank, routes);
    return cudaGetLastError();
}
cudaError_t engram_pack_responses(const uint32_t* requests, Matrix shard, EngramPackedRow* results,
                                  int count, cudaStream_t stream) {
    pack_responses<<<(count + warps_per_block - 1) / warps_per_block, block_threads, 0, stream>>>(
        requests, shard, results, static_cast<unsigned>(count));
    return cudaGetLastError();
}
cudaError_t engram_unpack(const uint32_t* routes, int stride, EngramOffsets offsets, Matrix shard,
                          const EngramPackedRow* result, void* output, int rows,
                          cudaStream_t stream) {
    const int count = rows * engram_columns;
    unpack<<<(count + warps_per_block - 1) / warps_per_block, block_threads, 0, stream>>>(
        routes, static_cast<unsigned>(stride), offsets, shard, result, static_cast<uint4*>(output),
        static_cast<unsigned>(count));
    return cudaGetLastError();
}
cudaError_t engram_gate(void* residual, const Matrix& q_weight, const void* projection,
                        const Matrix& k_weight, const uint16_t* image_mask, int rows,
                        cudaStream_t stream) {
    const GateInputs inputs{
        static_cast<const uint4*>(projection),
        static_cast<const uint4*>(q_weight.data),
        static_cast<const uint4*>(k_weight.data),
    };
    gate<<<rows * hc_streams, block_threads, 0, stream>>>(static_cast<uint4*>(residual), inputs,
                                                          image_mask);
    return cudaGetLastError();
}
}
