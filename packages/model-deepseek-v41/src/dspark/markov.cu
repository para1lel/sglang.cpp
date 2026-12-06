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
constexpr int32_t threads = 256;
constexpr int32_t warp_w = 32;
constexpr int32_t m_rank = 256;
constexpr int32_t m_rows = 16;
constexpr int32_t m_cols = 8;
constexpr int32_t m_copy = 8;
constexpr int32_t m_tile_cols = (threads / warp_w) * m_cols;
constexpr int32_t tok_per_tile = 4096;
constexpr int32_t tiles = (vocabulary + tok_per_tile - 1) / tok_per_tile;
constexpr int32_t stripes = vocabulary / threads;
constexpr int32_t stripes_per_tile = 16;
constexpr int32_t prefixes = (stripes + warp_w - 1) / warp_w;
static_assert(vocabulary % threads == 0 && tiles == warp_w);
static_assert((sizeof(double) * threads * prefixes) + (sizeof(float) * tiles) +
                  (sizeof(int32_t) * threads) <=
              sizeof(uint16_t) * draft_block_size * hidden_width);
using MaxRed = cub::BlockReduce<float, threads>;
using TokRed = cub::BlockReduce<int32_t, threads>;
using MassScan = cub::BlockScan<double, threads>;
struct MarkovIn {
    const __nv_bfloat16* embed;
    const __nv_bfloat16* head;
    const int32_t* prev;
};
struct SampleWs {
    double* cum;
    float* maxv;
    int32_t* greedy;
};
struct SampleShape {
    const int32_t* active = nullptr;
    int32_t step = 0;
};
__device__ int32_t active_rows(SampleShape s, int32_t fb) {
    return (s.active != nullptr) ? *s.active : fb;
}
__device__ int64_t first_row(SampleShape s) {
    return static_cast<int64_t>(s.step) * active_rows(s, 0);
}
template <int32_t Rows>
__global__ __launch_bounds__(threads) void markov_tile(float* logits, MarkovIn in, int32_t bucket,
                                                       SampleShape sh) {
    constexpr int32_t tok_blk = threads / warp_w;
    const auto tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 0 || tid >= threads)
        __builtin_unreachable();
    const auto tok = (static_cast<int32_t>(blockIdx.x) * tok_blk) + (tid / warp_w);
    const auto lane = tid % warp_w;
    const auto first = static_cast<int32_t>(blockIdx.y) * Rows;
    const int32_t rows = active_rows(sh, bucket);
    if (first >= rows)
        return;
    logits += first_row(sh) * vocabulary;
    if (sh.step > 0)
        in.prev += (static_cast<int64_t>(sh.step) - 1) * rows;
    __shared__ __nv_bfloat16 emb[Rows][m_rank];
    bool valid[Rows]{};
#pragma unroll
    for (int32_t r = 0; r < Rows; ++r) {
        const int32_t p = first + r < rows ? in.prev[first + r] : -1;
        valid[r] = p >= 0 && p < vocabulary;
        emb[r][tid] =
            valid[r] ? in.embed[(static_cast<int64_t>(p) * m_rank) + tid] : __float2bfloat16(0.0F);
    }
    __syncthreads();
    const auto* hd = in.head + (static_cast<int64_t>(tok) * m_rank);
    float dot[Rows]{};
#pragma unroll
    for (int32_t c = lane; c < m_rank; c += warp_w) {
        const float to = __bfloat162float(hd[c]);
#pragma unroll
        for (int32_t r = 0; r < Rows; ++r)
            dot[r] = fmaf(__bfloat162float(emb[r][c]), to, dot[r]);
    }
#pragma unroll
    for (int32_t r = 0; r < Rows; ++r) {
#pragma unroll
        for (int32_t d = warp_w / 2; d > 0; d /= 2)
            dot[r] += __shfl_down_sync(0xffffffffU, dot[r], d);
        if (lane == 0 && first + r < rows)
            logits[(static_cast<int64_t>(first + r) * vocabulary) + tok] +=
                valid[r] ? dot[r] : 0.0F;
    }
}
__device__ int32_t m_smem_off(int32_t row, int32_t off) {
    return (row * m_rank) + static_cast<int32_t>(static_cast<unsigned>(off) ^
                                                 static_cast<unsigned>((row % m_copy) * m_copy));
}
struct TileBounds {
    int32_t rows;
    int32_t c0;
    int32_t act_rows;
};
__device__ void load_markov_tile(__nv_bfloat16* tile, MarkovIn in, TileBounds b, int32_t tid) {
    constexpr int32_t vecs_row = m_rank / m_copy;
    const int32_t vecs = (b.act_rows + m_tile_cols) * vecs_row;
    for (int32_t v = tid; v < vecs; v += threads) {
        const int32_t r = v / vecs_row;
        const int32_t off = (v % vecs_row) * m_copy;
        const bool act = r < b.act_rows;
        const int32_t p = act && r < b.rows ? in.prev[r] : -1;
        const bool ok = p >= 0 && p < vocabulary;
        const auto* src =
            act ? in.embed + (static_cast<int64_t>(ok ? p : 0) * m_rank) + off
                : in.head + (static_cast<int64_t>(b.c0 + r - b.act_rows) * m_rank) + off;
        const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(tile + m_smem_off(r, off)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
                     "r"(!act || ok ? 16 : 0)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}
struct StoreSpan {
    int32_t rows;
    int32_t col;
    int32_t lane;
};
template <int32_t Groups>
__device__ void store_markov_tile(float* logits, const int32_t* prev,
                                  const float (&sums)[Groups][4], StoreSpan sp) {
#pragma unroll
    for (int32_t g = 0; g < Groups; ++g) {
#pragma unroll
        for (int32_t h = 0; h < 2; ++h) {
            const auto r = (g * m_rows) + (sp.lane / 4) + (h * 8);
            if (r >= sp.rows)
                continue;
            const auto p = prev[r];
            const bool ok = p >= 0 && p < vocabulary;
            auto& out = reinterpret_cast<float2*>(logits + (static_cast<int64_t>(r) * vocabulary) +
                                                  sp.col)[0];
            out.x += ok ? sums[g][h * 2] : 0.0F;
            out.y += ok ? sums[g][(h * 2) + 1] : 0.0F;
        }
    }
}
template <int32_t Groups>
__global__ __launch_bounds__(threads) void markov_mma(float* logits, MarkovIn in, int32_t bucket,
                                                      SampleShape sh) {
    constexpr int32_t act_rows = Groups * m_rows;
    const int32_t rows = active_rows(sh, bucket);
    if (rows <= 0)
        return;
    if (sh.step > 0)
        in.prev += (static_cast<int64_t>(sh.step) - 1) * rows;
    logits += static_cast<int64_t>(sh.step) * rows * vocabulary;
    const auto tid = static_cast<int32_t>(threadIdx.x);
    const auto lane = tid % warp_w;
    const auto warp = tid / warp_w;
    const auto c0 = static_cast<int32_t>(blockIdx.x) * m_tile_cols;
    alignas(16) __shared__ __nv_bfloat16 tile[(act_rows + m_tile_cols) * m_rank];
    load_markov_tile(tile, in, {rows, c0, act_rows}, tid);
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
    store_markov_tile(logits, in.prev, sums, {rows, c0 + (warp * m_cols) + ((lane % 4) * 2), lane});
}
cudaError_t launch_markov(float* logits, const int32_t* prev, DraftMarkovWeights w, int32_t bucket,
                          SampleShape sh, cudaStream_t stream) {
    constexpr int32_t tok_blk = threads / warp_w;
    static_assert(vocabulary % tok_blk == 0 && vocabulary % m_tile_cols == 0);
    const MarkovIn in{
        static_cast<const __nv_bfloat16*>(w.embed),
        static_cast<const __nv_bfloat16*>(w.head),
        prev,
    };
    constexpr auto mma_blks = vocabulary / m_tile_cols;
    if (bucket <= 2)
        markov_tile<1>
            <<<dim3(vocabulary / tok_blk, bucket), threads, 0, stream>>>(logits, in, bucket, sh);
    else if (bucket <= m_rows)
        markov_mma<1><<<mma_blks, threads, 0, stream>>>(logits, in, bucket, sh);
    else
        markov_mma<2><<<mma_blks, threads, 0, stream>>>(logits, in, bucket, sh);
    return cudaGetLastError();
}
__global__ void tile_maximum(const float* logits, float* maxv, SampleShape sh) {
    const auto row = static_cast<int32_t>(blockIdx.y);
    if ((sh.active != nullptr) && row >= *sh.active)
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
    if ((sh.active != nullptr) && row >= *sh.active)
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
            for (int32_t i = first + tid; i < vocabulary; i += threads)
                if (w[i] == mx) {
                    tok = i;
                    break;
                }
            ws.greedy[(row * threads) + first + tid] = tok;
        }
        return;
    }
    __shared__ float tile[stripes * stripes_per_tile];
    for (int32_t i = tid; i < stripes * stripes_per_tile; i += threads) {
        const int32_t tok = ((i / stripes_per_tile) * threads) + first + (i % stripes_per_tile);
        const float wt = expf(static_cast<float>((static_cast<double>(w[tok]) - mx) / temp));
        w[tok] = wt;
        tile[i] = wt;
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
                                                        int32_t* tokens, int32_t step,
                                                        SampleShape sh) {
    const auto row = static_cast<int64_t>(blockIdx.x);
    if ((sh.active != nullptr) && row >= *sh.active)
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
    const double thresh = fmin(draws[row].uniform[step] * mass, nextafter(mass, 0.0));
    const int32_t cand = sub > 0.0 && thresh < ends[tid] ? tid : threads;
    const int32_t win = TokRed(tok_sc).Reduce(cand, cuda::minimum<>{});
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
    const auto end = min((blk + 1) * warp_w, stripes);
    for (int32_t s = blk * warp_w; s < end; ++s) {
        const auto tok = tid + (s * threads);
        acc += w[tok];
        if (w[tok] > 0.0F && acc > loc) {
            tokens[row] = tok;
            return;
        }
    }
}
SampleWs sampling_workspace(void* scratch, int32_t rows) {
    const auto n = static_cast<int64_t>(rows);
    auto* cum = static_cast<double*>(scratch);
    auto* maxv = reinterpret_cast<float*>(cum + (n * threads * prefixes));
    return {cum, maxv, reinterpret_cast<int32_t*>(maxv + (n * tiles))};
}
cudaError_t sample_step(float* logits, const DraftDraws* draws, int32_t* tokens, SampleWs ws,
                        int32_t bucket, int32_t step, SampleShape sh, cudaStream_t stream) {
    tile_maximum<<<dim3(tiles, bucket), threads, 0, stream>>>(logits, ws.maxv, sh);
    weight_prefixes<<<dim3(threads / stripes_per_tile, bucket), threads, 0, stream>>>(logits, draws,
                                                                                      ws, sh);
    select_token<<<bucket, threads, 0, stream>>>(logits, draws, ws, tokens, step, sh);
    return cudaGetLastError();
}
__global__ void select_branch(const int32_t* active, int32_t target,
                              cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, static_cast<unsigned int>(*active == target));
}
struct TapSources {
    const __nv_bfloat16* tap0;
    const __nv_bfloat16* tap1;
    const __nv_bfloat16* tap2;
};
__global__ void gather_context_kernel(TapSources src, __nv_bfloat16* ctx, int32_t* pos,
                                      int64_t* slots, int32_t lane, int32_t first, int32_t rows) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows)
        return;
    const auto w = static_cast<size_t>(hidden_width);
    const auto in = static_cast<size_t>(row) * w;
    const auto out = in * 3;
    for (auto c = static_cast<int32_t>(threadIdx.x); c < hidden_width;
         c += static_cast<int32_t>(blockDim.x)) {
        ctx[out + c] = src.tap0[in + c];
        ctx[out + w + c] = src.tap1[in + c];
        ctx[out + (w * 2) + c] = src.tap2[in + c];
    }
    if (threadIdx.x == 0) {
        const int32_t p = first + row;
        pos[row] = p;
        slots[row] = (static_cast<int64_t>(lane) * draft_window) + (p % draft_window);
    }
}
void add_branch(cudaGraph_t graph, cudaStream_t stream, const int32_t* active, int32_t target,
                const std::function<void(int32_t)>& enqueue) {
    cudaGraphConditionalHandle handle{};
    check_cuda(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault));
    cudaGraphNodeParams br{};
    br.type = cudaGraphNodeTypeConditional;
    br.conditional.handle = handle;
    br.conditional.type = cudaGraphCondTypeIf;
    br.conditional.size = 1;
    cudaGraphNode_t cond = nullptr;
    check_cuda(cudaGraphAddNode(&cond, graph, nullptr, nullptr, 0, &br));
    cudaGraphNode_t sel = nullptr;
    auto active_ptr = reinterpret_cast<uintptr_t>(active);
    void* args[] = {&active_ptr, &target, &handle};
    cudaKernelNodeParams kern{};
    kern.func = reinterpret_cast<void*>(select_branch);
    kern.gridDim = dim3(1);
    kern.blockDim = dim3(1);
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
cudaError_t draft_markov(float* logits, const int32_t* previous, DraftMarkovWeights weights,
                         int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || (logits == nullptr) || (previous == nullptr) || (weights.embed == nullptr) ||
        (weights.head == nullptr))
        return cudaErrorInvalidValue;
    const SampleShape shape{};
    return launch_markov(logits, previous, weights, rows, shape, stream);
}
cudaError_t draft_sample(float* logits, int32_t rows, const DraftDraws* draws, int32_t* tokens,
                         void* scratch, int32_t step, cudaStream_t stream) {
    const SampleShape shape{};
    return sample_step(logits, draws, tokens, sampling_workspace(scratch, rows), rows, step, shape,
                       stream);
}
cudaError_t draft_sample_bucket(const DraftSamplingBatch& batch, int32_t bucket,
                                cudaStream_t stream) {
    const auto ws = sampling_workspace(batch.scratch, bucket);
    for (int32_t step = 0; step < draft_block_size; ++step) {
        const auto* prev = step == 0 ? batch.anchors : batch.tokens;
        const SampleShape sh{batch.active, step};
        if (const auto e = launch_markov(batch.logits, prev, batch.weights, bucket, sh, stream);
            e != cudaSuccess)
            return e;
        if (const auto e =
                sample_step(batch.logits, batch.draws, batch.tokens, ws, bucket, step, sh, stream);
            e != cudaSuccess)
            return e;
    }
    return cudaSuccess;
}
DraftGraphSwitch::DraftGraphSwitch(int device, cudaStream_t stream)
    : device_(device), stream_(stream) {
}
DraftGraphSwitch::~DraftGraphSwitch() {
    if (exec_ == nullptr)
        return;
    const DeviceGuard guard(device_);
    static_cast<void>(cudaGraphExecDestroy(exec_));
}
bool DraftGraphSwitch::capture(const int32_t* active, int32_t first, int32_t last,
                               const std::function<void(int32_t)>& enqueue) {
    if (exec_ != nullptr)
        return false;
    const DeviceGuard guard(device_);
    cudaGraph_t graph = nullptr;
    check_cuda(cudaGraphCreate(&graph, 0));
    try {
        for (int32_t t = first; t <= last; ++t)
            add_branch(graph, stream_, active, t, enqueue);
        check_cuda(cudaGraphInstantiate(&exec_, graph, 0));
    } catch (...) {
        static_cast<void>(cudaGraphDestroy(graph));
        throw;
    }
    static_cast<void>(cudaGraphDestroy(graph));
    return true;
}
void DraftGraphSwitch::launch() const {
    if (exec_ == nullptr)
        throw std::logic_error("DSpark CUDA graph switch has not been captured");
    const DeviceGuard guard(device_);
    check_cuda(cudaGraphLaunch(exec_, stream_));
}
cudaError_t draft_context_inputs(const void* tap0, const void* tap1, const void* tap2,
                                 void* context, int32_t* positions, int64_t* slots, int32_t lane,
                                 int32_t first, int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || (tap0 == nullptr) || (tap1 == nullptr) || (tap2 == nullptr) ||
        (context == nullptr) || (positions == nullptr) || (slots == nullptr))
        return cudaErrorInvalidValue;
    gather_context_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
        {
            static_cast<const __nv_bfloat16*>(tap0),
            static_cast<const __nv_bfloat16*>(tap1),
            static_cast<const __nv_bfloat16*>(tap2),
        },
        static_cast<__nv_bfloat16*>(context), positions, slots, lane, first, rows);
    return cudaGetLastError();
}
}
