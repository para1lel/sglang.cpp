#include "sglang/model_deepseek_v41/attention.h"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
constexpr int32_t threads = 256, warp_w = 32, m_rank = 256, m_rows = 16, m_cols = 8, m_copy = 8;
constexpr int32_t m_tile_cols = (threads / warp_w) * m_cols, tok_per_tile = 4096;
constexpr int32_t tiles = (vocabulary + tok_per_tile - 1) / tok_per_tile;
constexpr int32_t stripes = vocabulary / threads, stripes_per_tile = 16;
constexpr int32_t prefixes = (stripes + warp_w - 1) / warp_w;
static_assert(vocabulary % threads == 0 && tiles == warp_w && vocabulary % m_tile_cols == 0 &&
              (sizeof(double) * threads * prefixes) + (sizeof(float) * tiles) +
                      (sizeof(int32_t) * threads) <=
                  sizeof(uint16_t) * draft_block_size * hidden_width);
using MaxRed = cub::BlockReduce<float, threads>;
using TokRed = cub::BlockReduce<int32_t, threads>;
using MassScan = cub::BlockScan<double, threads>;
struct MarkovIn {
    const __nv_bfloat16 *embed, *head;
    const int32_t* prev;
};
struct SampleWs {
    double* cum;
    float* maxv;
    int32_t* greedy;
};
struct SampleShape {
    const int32_t* active = nullptr;
    int32_t bucket = 0, step = 0;
};
__device__ int32_t active_rows(SampleShape s) {
    return (s.active != nullptr) ? *s.active : s.bucket;
}
__device__ int64_t first_row(SampleShape s) {
    return static_cast<int64_t>(s.step) * active_rows(s);
}
__device__ int32_t m_smem_off(int32_t row, int32_t off) {
    return (row * m_rank) + static_cast<int32_t>(static_cast<unsigned>(off) ^
                                                 static_cast<unsigned>((row % m_copy) * m_copy));
}
template <int32_t Groups>
__global__ __launch_bounds__(threads) void markov_mma(float* logits, MarkovIn in, SampleShape sh) {
    constexpr int32_t act_rows = Groups * m_rows;
    constexpr int32_t vecs_row = m_rank / m_copy;
    const int32_t total = active_rows(sh);
    const int32_t r0 = static_cast<int32_t>(blockIdx.y) * act_rows;
    if (r0 >= total)
        return;
    const int32_t rows = min(total - r0, act_rows);
    if (sh.step > 0)
        in.prev += (static_cast<int64_t>(sh.step) - 1) * total;
    in.prev += r0, logits += (first_row(sh) + r0) * vocabulary;
    const auto tid = static_cast<int32_t>(threadIdx.x);
    const auto lane = tid % warp_w;
    const auto warp = tid / warp_w;
    const auto c0 = static_cast<int32_t>(blockIdx.x) * m_tile_cols;
    alignas(16) __shared__ __nv_bfloat16 tile[(act_rows + m_tile_cols) * m_rank];
    for (int32_t v = tid; v < (act_rows + m_tile_cols) * vecs_row; v += threads) {
        const int32_t r = v / vecs_row;
        const int32_t off = (v % vecs_row) * m_copy;
        const bool act = r < act_rows;
        const int32_t p = act && r < rows ? in.prev[r] : -1;
        const bool ok = p >= 0 && p < vocabulary;
        const auto* src = act ? in.embed + (static_cast<int64_t>(ok ? p : 0) * m_rank) + off
                              : in.head + (static_cast<int64_t>(c0 + r - act_rows) * m_rank) + off;
        const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(tile + m_smem_off(r, off)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
                     "r"(!act || ok ? 16 : 0)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const auto a_row = lane % m_rows;
    const auto a_k = (lane / m_rows) * m_copy;
    const auto b_row = act_rows + (warp * m_cols) + (lane % m_cols);
    const auto b_k = ((lane / m_cols) % 2) * m_copy;
    float sums[Groups][4]{};
#pragma unroll
    for (int32_t k = 0; k < m_rank; k += 16) {
        uint2 w{};
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(w.x), "=r"(w.y)
                     : "r"(static_cast<unsigned>(
                         __cvta_generic_to_shared(tile + m_smem_off(b_row, k + b_k)))));
#pragma unroll
        for (int32_t g = 0; g < Groups; ++g) {
            uint4 a{};
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                         : "r"(static_cast<unsigned>(__cvta_generic_to_shared(
                             tile + m_smem_off(a_row + (g * m_rows), k + a_k)))));
            auto& s = sums[g];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(w.x), "r"(w.y));
        }
    }
    const auto col = c0 + (warp * m_cols) + ((lane % 4) * 2);
#pragma unroll
    for (int32_t g = 0; g < Groups; ++g) {
#pragma unroll
        for (int32_t h = 0; h < 2; ++h) {
            const auto r = (g * m_rows) + (lane / 4) + (h * 8);
            if (r >= rows || in.prev[r] < 0 || in.prev[r] >= vocabulary)
                continue;
            auto& out =
                reinterpret_cast<float2*>(logits + (static_cast<int64_t>(r) * vocabulary) + col)[0];
            out.x += sums[g][h * 2], out.y += sums[g][(h * 2) + 1];
        }
    }
}
__global__ void tile_maximum(const float* logits, float* maxv, SampleShape sh) {
    const auto row = static_cast<int32_t>(blockIdx.y);
    if (row >= active_rows(sh))
        return;
    const auto t = static_cast<int32_t>(blockIdx.x);
    const auto b = t * tok_per_tile;
    const auto e = min(b + tok_per_tile, vocabulary);
    const auto tid = static_cast<int32_t>(threadIdx.x);
    const auto* vals = logits + ((first_row(sh) + row) * vocabulary);
    __shared__ MaxRed::TempStorage sc;
    float mx = -CUDART_INF_F;
    for (int32_t tok = b + tid; tok < e; tok += threads)
        mx = fmaxf(mx, vals[tok]);
    mx = MaxRed(sc).Reduce(mx, cuda::maximum<>{});
    if (tid == 0)
        maxv[(row * tiles) + t] = mx;
}
__device__ float row_maximum(const float* maxv, int32_t tid) {
    float mx = maxv[tid % warp_w];
    for (int32_t d = warp_w / 2; d > 0; d /= 2)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffU, mx, d));
    return __shfl_sync(0xffffffffU, mx, 0);
}
__global__ __launch_bounds__(threads) void weight_prefixes(float* logits, const DraftDraws* draws,
                                                           SampleWs ws, SampleShape sh) {
    const auto row = static_cast<int64_t>(blockIdx.y);
    if (row >= active_rows(sh))
        return;
    const auto tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 0 || tid >= threads)
        __builtin_unreachable();
    const auto first = static_cast<int32_t>(blockIdx.x) * stripes_per_tile;
    auto* w = logits + ((first_row(sh) + row) * vocabulary);
    const double temp = draws[row].temperature;
    const float mx = row_maximum(&ws.maxv[row * tiles], tid);
    if (!isfinite(mx))
        return;
    if (temp == 0.0) {
        if (tid < stripes_per_tile) {
            int32_t tok = vocabulary;
            for (int32_t i = first + tid; i < vocabulary && tok == vocabulary; i += threads)
                if (w[i] == mx)
                    tok = i;
            ws.greedy[(row * threads) + first + tid] = tok;
        }
        return;
    }
    __shared__ float tile[stripes * stripes_per_tile];
    for (int32_t i = tid; i < stripes * stripes_per_tile; i += threads) {
        const int32_t tok = ((i / stripes_per_tile) * threads) + first + (i % stripes_per_tile);
        const float wt = expf(static_cast<float>((static_cast<double>(w[tok]) - mx) / temp));
        w[tok] = tile[i] = wt;
    }
    __syncthreads();
    if (tid < stripes_per_tile) {
        auto* pref = &ws.cum[((row * threads) + first + tid) * prefixes];
        double tot = 0.0;
        for (int32_t i = 0; i < stripes; ++i) {
            tot += tile[(i * stripes_per_tile) + tid];
            if ((i + 1) % warp_w == 0 || i + 1 == stripes)
                pref[i / warp_w] = tot;
        }
    }
}
__global__ __launch_bounds__(threads) void select_token(const float* logits,
                                                        const DraftDraws* draws, SampleWs ws,
                                                        int32_t* tokens, SampleShape sh) {
    const auto row = static_cast<int64_t>(blockIdx.x);
    if (row >= active_rows(sh))
        return;
    tokens += first_row(sh);
    const auto tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 0 || tid >= threads)
        __builtin_unreachable();
    const auto* w = logits + ((first_row(sh) + row) * vocabulary);
    __shared__ TokRed::TempStorage tok_sc;
    __shared__ MassScan::TempStorage mass_sc;
    __shared__ double ends[threads];
    __shared__ int32_t win_stripe;
    if (tid == 0)
        tokens[row] = -1;
    if (!isfinite(row_maximum(&ws.maxv[row * tiles], tid)))
        return;
    if (draws[row].temperature == 0.0) {
        const auto tok = TokRed(tok_sc).Reduce(ws.greedy[(row * threads) + tid], cuda::minimum<>{});
        if (tid == 0)
            tokens[row] = tok;
        return;
    }
    const auto* pref = &ws.cum[((row * threads) + tid) * prefixes];
    const double sub = pref[prefixes - 1];
    MassScan(mass_sc).InclusiveSum(sub, ends[tid]);
    __syncthreads();
    const double mass = ends[threads - 1];
    const double thresh = fmin(draws[row].uniform[sh.step] * mass, nextafter(mass, 0.0));
    const int32_t win =
        TokRed(tok_sc).Reduce(sub > 0.0 && thresh < ends[tid] ? tid : threads, cuda::minimum<>{});
    if (tid == 0)
        win_stripe = win;
    __syncthreads();
    if (tid != win_stripe)
        return;
    const double loc = fmin(thresh - (tid == 0 ? 0.0 : ends[tid - 1]), nextafter(sub, 0.0));
    int32_t blk = 0;
    while (blk < prefixes - 1 && pref[blk] <= loc)
        ++blk;
    double acc = blk == 0 ? 0.0 : pref[blk - 1];
    for (int32_t s = blk * warp_w, end = min((blk + 1) * warp_w, stripes); s < end; ++s) {
        const auto tok = tid + (s * threads);
        acc += w[tok];
        if (w[tok] > 0.0F && acc > loc) {
            tokens[row] = tok;
            return;
        }
    }
}
__global__ void select_branch(const int32_t* active, int32_t target,
                              cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, static_cast<unsigned int>(*active == target));
}
struct TapSources {
    const __nv_bfloat16 *tap0, *tap1, *tap2;
};
__global__ void gather_context_kernel(TapSources src, __nv_bfloat16* ctx, int32_t* pos,
                                      int64_t* slots, int32_t lane, int32_t first, int32_t rows) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows)
        return;
    constexpr auto vw = static_cast<size_t>(hidden_width / 8);
    const auto in = static_cast<size_t>(row) * vw;
    const auto out = in * 3;
    auto* dst = reinterpret_cast<uint4*>(ctx);
    const auto* t0 = reinterpret_cast<const uint4*>(src.tap0) + in;
    const auto* t1 = reinterpret_cast<const uint4*>(src.tap1) + in;
    const auto* t2 = reinterpret_cast<const uint4*>(src.tap2) + in;
    for (auto c = static_cast<int32_t>(threadIdx.x); c < static_cast<int32_t>(vw);
         c += static_cast<int32_t>(blockDim.x)) {
        dst[out + c] = t0[c];
        dst[out + vw + c] = t1[c];
        dst[out + (vw * 2) + c] = t2[c];
    }
    if (threadIdx.x == 0) {
        const int32_t p = first + row;
        pos[row] = p, slots[row] = (static_cast<int64_t>(lane) * draft_window) + (p % draft_window);
    }
}
__global__ void gather_context_batch_kernel(DraftContextBatch b, uint4* ctx, int32_t* pos,
                                            int64_t* slots) {
    const auto global_row = static_cast<int32_t>(blockIdx.x);
    if (global_row >= b.total_rows)
        return;
    int32_t idx = 0;
    while (idx + 1 < b.lanes && global_row >= b.items[idx + 1].offset)
        ++idx;
    const auto& it = b.items[idx];
    const int32_t local = global_row - it.offset;
    if (local < 0 || local >= it.count)
        return;
    constexpr auto vw = static_cast<size_t>(hidden_width / 8);
    const auto in = static_cast<size_t>(local) * vw;
    const auto out = static_cast<size_t>(global_row) * vw * 3;
    const auto* t0 = reinterpret_cast<const uint4*>(it.taps[0]) + in;
    const auto* t1 = reinterpret_cast<const uint4*>(it.taps[1]) + in;
    const auto* t2 = reinterpret_cast<const uint4*>(it.taps[2]) + in;
    for (auto c = static_cast<int32_t>(threadIdx.x); c < static_cast<int32_t>(vw);
         c += static_cast<int32_t>(blockDim.x)) {
        ctx[out + c] = t0[c];
        ctx[out + vw + c] = t1[c];
        ctx[out + (vw * 2) + c] = t2[c];
    }
    if (threadIdx.x == 0) {
        const int32_t p = it.first + local;
        pos[global_row] = p;
        slots[global_row] = (static_cast<int64_t>(it.lane) * draft_window) + (p % draft_window);
    }
}
void add_branch(cudaGraph_t graph, cudaStream_t stream, const int32_t* active, int32_t target,
                const std::function<void(int32_t)>& enqueue) {
    cudaGraphConditionalHandle handle{};
    check_cuda(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault));
    cudaGraphNodeParams br{};
    br.type = cudaGraphNodeTypeConditional, br.conditional.handle = handle,
    br.conditional.type = cudaGraphCondTypeIf, br.conditional.size = 1;
    cudaGraphNode_t cond = nullptr;
    cudaGraphNode_t sel = nullptr;
    check_cuda(cudaGraphAddNode(&cond, graph, nullptr, nullptr, 0, &br));
    auto active_ptr = reinterpret_cast<uintptr_t>(active);
    void* args[] = {&active_ptr, &target, &handle};
    cudaKernelNodeParams kern{};
    kern.func = reinterpret_cast<void*>(select_branch), kern.gridDim = kern.blockDim = dim3(1),
    kern.kernelParams = args;
    check_cuda(cudaGraphAddKernelNode(&sel, graph, nullptr, 0, &kern));
    check_cuda(cudaGraphAddDependencies(graph, &sel, &cond, nullptr, 1));
    check_cuda(cudaStreamBeginCaptureToGraph(stream, br.conditional.phGraph_out[0], nullptr,
                                             nullptr, 0, cudaStreamCaptureModeRelaxed));
    try {
        enqueue(target);
    } catch (...) {
        cudaGraph_t disc = nullptr;
        static_cast<void>(cudaStreamEndCapture(stream, &disc));
        throw;
    }
    cudaGraph_t cap = nullptr;
    check_cuda(cudaStreamEndCapture(stream, &cap));
}
}
bool DecodeGraph::capture_switch(const int32_t* active, int32_t first, int32_t last,
                                 const std::function<void(int32_t)>& enqueue) {
    if (exec_)
        return false;
    const DeviceGuard guard(device_);
    cudaGraph_t graph = nullptr;
    check_cuda(cudaGraphCreate(&graph, 0));
    cudaGraphExec_t raw = nullptr;
    try {
        for (int32_t t = first; t <= last; ++t)
            add_branch(graph, stream_, active, t, enqueue);
        check_cuda(cudaGraphInstantiate(&raw, graph, 0));
    } catch (...) {
        static_cast<void>(cudaGraphDestroy(graph));
        throw;
    }
    static_cast<void>(cudaGraphDestroy(graph));
    const int dev = device_;
    exec_ = {raw, [dev](cudaGraphExec_t e) {
                 int prev = -1;
                 if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess) {
                     static_cast<void>(cudaGraphExecDestroy(e));
                     static_cast<void>(cudaSetDevice(prev));
                 }
             }};
    return true;
}
cudaError_t draft_sample_bucket(const DraftSamplingBatch& batch, int32_t bucket,
                                cudaStream_t stream) {
    if (bucket <= 0)
        return bucket == 0 ? cudaSuccess : cudaErrorInvalidValue;
    const auto n = static_cast<int64_t>(bucket);
    auto* cum = static_cast<double*>(batch.scratch);
    auto* maxv = reinterpret_cast<float*>(cum + (n * threads * prefixes));
    const SampleWs ws{cum, maxv, reinterpret_cast<int32_t*>(maxv + (n * tiles))};
    constexpr auto mma_blks = vocabulary / m_tile_cols;
    for (int32_t step = 0; step < draft_block_size; ++step) {
        const SampleShape sh{batch.active, bucket, step};
        const MarkovIn in{
            static_cast<const __nv_bfloat16*>(batch.weights.embed),
            static_cast<const __nv_bfloat16*>(batch.weights.head),
            step == 0 ? batch.anchors : batch.tokens,
        };
        if (bucket <= m_rows)
            markov_mma<1><<<dim3(mma_blks, 1), threads, 0, stream>>>(batch.logits, in, sh);
        else
            markov_mma<2><<<dim3(mma_blks, (bucket + (2 * m_rows) - 1) / (2 * m_rows)), threads, 0,
                            stream>>>(batch.logits, in, sh);
        tile_maximum<<<dim3(tiles, bucket), threads, 0, stream>>>(batch.logits, ws.maxv, sh);
        weight_prefixes<<<dim3(threads / stripes_per_tile, bucket), threads, 0, stream>>>(
            batch.logits, batch.draws, ws, sh);
        select_token<<<bucket, threads, 0, stream>>>(batch.logits, batch.draws, ws, batch.tokens,
                                                     sh);
        if (const auto e = cudaGetLastError(); e != cudaSuccess)
            return e;
    }
    return cudaSuccess;
}
cudaError_t draft_context_inputs(const DraftContext& ctx, void* context, int32_t* positions,
                                 int64_t* slots, cudaStream_t stream) {
    if (ctx.count == 0)
        return cudaSuccess;
    if (ctx.count < 0 || ctx.taps[0] == nullptr || ctx.taps[1] == nullptr ||
        ctx.taps[2] == nullptr || context == nullptr || positions == nullptr || slots == nullptr)
        return cudaErrorInvalidValue;
    gather_context_kernel<<<static_cast<uint32_t>(ctx.count), 256, 0, stream>>>(
        {
            static_cast<const __nv_bfloat16*>(ctx.taps[0]),
            static_cast<const __nv_bfloat16*>(ctx.taps[1]),
            static_cast<const __nv_bfloat16*>(ctx.taps[2]),
        },
        static_cast<__nv_bfloat16*>(context), positions, slots, ctx.lane, ctx.first, ctx.count);
    return cudaGetLastError();
}
cudaError_t draft_context_inputs_batch(const DraftContextBatch& b, void* context,
                                       int32_t* positions, int64_t* slots, cudaStream_t stream) {
    if (b.total_rows == 0 || b.lanes == 0)
        return cudaSuccess;
    if (b.total_rows < 0 || b.lanes < 0 || b.lanes > 24 || context == nullptr ||
        positions == nullptr || slots == nullptr)
        return cudaErrorInvalidValue;
    gather_context_batch_kernel<<<static_cast<uint32_t>(b.total_rows), 256, 0, stream>>>(
        b, static_cast<uint4*>(context), positions, slots);
    return cudaGetLastError();
}
}
