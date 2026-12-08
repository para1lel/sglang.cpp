#include "sglang/text/mtp/draft_depth.h"
#include "sglang/ops/cuda_status.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace sglang::decoder {
namespace {
using namespace sglang::decode_proj;
using u64 = unsigned long long;
using sz = std::size_t;
constexpr int K = sm100_hidden_width;
constexpr int V = sm100_vocabulary_rows;
constexpr unsigned mask = 0xffffffff;
constexpr int winner_tiles = V / tile_rows;
constexpr unsigned invalid_winner = 0xffffffffU;
static_assert(K * 127 * 127 < 2147483647 && K % 128 == 0 && V % tile_rows == 0 &&
              draft_depth_winner_tile_rows == tile_rows && tile_rows == 128 && V <= (1 << 18));
struct DraftDepthWinners {
    const unsigned* tiles;
    TextLogitCandidate* rows[draft_depth_winner_rows];
    int tile_count;
    int vocab_rows;
};
struct HeadMaxima {
    const float* weight;
    const float* input;
};
__device__ unsigned winner_key(__nv_bfloat16 score) {
    const unsigned bits = __bfloat16_as_ushort(score);
    const unsigned mag = bits & 0x7fffU;
    if (mag >= 0x7f80U)
        return invalid_winner;
    unsigned ord = (bits & 0x8000U) != 0U ? 0xffffU - bits : 0x8000U + bits;
    if (mag == 0U)
        ord = 0x8000U;
    return (ord << 8) | ((127U - threadIdx.x) << 1) | (bits >> 15);
}
__device__ u64 warp_winner(u64 key) {
    const auto hi = __reduce_max_sync(mask, static_cast<unsigned>(key >> 32));
    const auto lo = __reduce_max_sync(mask, (key >> 32) == hi ? static_cast<unsigned>(key) : 0U);
    return (static_cast<u64>(hi) << 32) | lo;
}
__global__ void finish_winners(DraftDepthWinners out) {
    __shared__ u64 wkeys[8];
    const unsigned lane = threadIdx.x % 32;
    const auto* tiles = out.tiles + (static_cast<sz>(blockIdx.x) * out.tile_count);
    const auto vrows = static_cast<unsigned>(out.vocab_rows);
    u64 key = 0;
    for (unsigned t = threadIdx.x; t < static_cast<unsigned>(out.tile_count); t += blockDim.x) {
        const unsigned tk = tiles[t];
        const u64 cand =
            tk == invalid_winner
                ? ~0ULL
                : (static_cast<u64>(tk >> 8) << 19) |
                      (static_cast<u64>(vrows - 1U - ((t * tile_rows) + 127U - ((tk >> 1) & 127U)))
                       << 1) |
                      (tk & 1U);
        key = max(key, cand);
    }
    key = warp_winner(key);
    if (lane == 0)
        wkeys[threadIdx.x / 32] = key;
    __syncthreads();
    if (threadIdx.x >= 32)
        return;
    key = warp_winner(lane < 8 ? wkeys[lane] : 0ULL);
    if (lane != 0)
        return;
    if (key == ~0ULL) {
        *out.rows[blockIdx.x] = {-CUDART_INF_F, -2};
        return;
    }
    const auto ord = static_cast<unsigned>(key >> 19);
    unsigned raw = ord > 0x8000U ? ord - 0x8000U : 0xffffU - ord;
    if (ord == 0x8000U)
        raw = static_cast<unsigned>(key & 1U) << 15;
    const auto bits = static_cast<unsigned short>(raw);
    *out.rows[blockIdx.x] = {
        __bfloat162float(__ushort_as_bfloat16(bits)),
        out.vocab_rows - 1 - static_cast<int>((key >> 1) & 0x3ffffU),
    };
}
template <int Threads> __device__ __forceinline__ void quantize_reduce(float& mx, bool& inv) {
    if constexpr (Threads == 32) {
        inv = __any_sync(mask, inv);
        for (unsigned s = 16; s != 0; s >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(mask, mx, s));
        mx = __shfl_sync(mask, mx, 0);
        return;
    }
    __shared__ unsigned wmax[Threads / 32];
    const auto key = __reduce_max_sync(mask, inv ? invalid_winner : __float_as_uint(mx));
    if (threadIdx.x % 32 == 0)
        wmax[threadIdx.x / 32] = key;
    __syncthreads();
    unsigned bits = 0;
    for (const unsigned v : wmax)
        bits = max(bits, v);
    inv = bits == invalid_winner;
    mx = inv ? 0.F : __uint_as_float(bits);
}
template <int Threads>
__global__ void quantize(const __grid_constant__ DraftDepthRows rows, int count,
                         std::int8_t* packed, float* maxima) {
    const auto r = static_cast<sz>(blockIdx.x);
    if (r >= static_cast<unsigned>(count))
        return;
    const auto* src = rows.row[r].input;
    auto* dst = packed + (r * K);
    float mx = 0;
    bool inv = false;
    for (unsigned k = threadIdx.x; k < K; k += Threads) {
        const float x = __bfloat162float(src[k]);
        inv |= !isfinite(x);
        mx = fmaxf(mx, fabsf(x));
    }
    quantize_reduce<Threads>(mx, inv);
    const bool safe = mx >= 0x1p-120F && mx <= 0x1p120F;
    const float recip = safe ? 127.F / mx : 0;
    for (unsigned k = threadIdx.x; k < K; k += Threads) {
        int q = 0;
        if (!inv && mx != 0) {
            const float x = __bfloat162float(src[k]);
            q = __float2int_rn(safe ? x * recip : 127.F * (x / mx));
        }
        dst[k] = static_cast<std::int8_t>(q);
    }
    if (threadIdx.x == 0) {
        maxima[r] = inv ? CUDART_NAN_F : mx;
        *rows.row[r].maximum = maxima[r];
    }
}
template <int Cols, int Stages>
__device__ void multiply_int(DecodePipeline<Stages>& pipe, unsigned shared) {
    constexpr unsigned inst = (static_cast<unsigned>(tile_rows / 16) << 24) |
                              (static_cast<unsigned>(Cols / 8) << 17) | (1U << 10) | (1U << 7) |
                              (2U << 4);
    for (unsigned k = 0; k < K / 128; ++k) {
        const unsigned st = k % Stages;
        wait_barrier(&pipe.copy_ready[st], (k / Stages) & 1U);
        fence_after_sync();
        const unsigned start = shared + st * stage_bytes<Cols>;
#pragma unroll
        for (unsigned ch = 0; ch < 128; ch += 32) {
            const auto w = matrix_desc(start + ch);
            const auto a = matrix_desc(start + weight_bytes + ch);
            asm volatile(
                "{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p; }" ::"r"(pipe.tmem),
                "l"(w), "l"(a), "r"(inst), "r"(k | ch)
                : "memory");
        }
        commit_mma(&pipe.copy_empty[st]);
    }
    commit_mma(&pipe.accum_ready[0]);
}
template <int Cols, bool Fused>
__device__ __forceinline__ void
consume_head(unsigned tmem, HeadMaxima maxima, const DraftDepthRows& rows, int count,
             unsigned (&tiles)[Fused ? consumer_warps : 1][Fused ? Cols : 1]) {
    const auto warp = threadIdx.x / 32;
    const auto acc = tmem + ((warp * 32U) << 16);
    const auto tok = static_cast<int>((blockIdx.x * tile_rows) + threadIdx.x);
    const float wmax = maxima.weight[tok];
#pragma unroll
    for (int i = 0; i < Cols; i += 8) {
        unsigned v[8];
        load_tmem8(acc + i, v);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (const int r = i + j; r < count) {
                const auto sc = __double2bfloat16(static_cast<double>(static_cast<int>(v[j])) *
                                                  wmax * maxima.input[r] / (127 * 127));
                if constexpr (Fused) {
                    const auto key = __reduce_max_sync(mask, winner_key(sc));
                    if (threadIdx.x % 32 == 0)
                        tiles[warp][r] = key;
                } else {
                    rows.row[r].output[tok] = sc;
                }
            }
    }
    fence_before_sync();
}
template <int Cols, int Stages, bool Fused = false>
__global__ __launch_bounds__(threads, 2) void head_tc(
    const __grid_constant__ CUtensorMap weight, const __grid_constant__ CUtensorMap activation,
    HeadMaxima maxima, const __grid_constant__ DraftDepthRows rows, int count,
    unsigned* partial = nullptr, int tile_stride = winner_tiles) {
    alignas(1024) extern __shared__ unsigned char storage[];
    __shared__ DecodePipeline<Stages> pipe;
    __shared__ unsigned tiles[Fused ? consumer_warps : 1][Fused ? Cols : 1];
    const auto warp = threadIdx.x / 32;
    const auto base = static_cast<int>(blockIdx.x * tile_rows);
    if (threadIdx.x == 0)
        init_pipeline(pipe);
    if (warp == mma_warp)
        allocate_tmem<Cols, 1>(pipe);
    __syncthreads();
    const unsigned shared = shared_address(storage);
    if (warp < consumer_warps) {
        wait_barrier(&pipe.accum_ready[0], 0);
        fence_after_sync();
        consume_head<Cols, Fused>(pipe.tmem, maxima, rows, count, tiles);
    } else if (warp == mma_warp && threadIdx.x % 32 == 0) {
        multiply_int<Cols>(pipe, shared);
    } else if (warp == copy_warp && threadIdx.x % 32 == 0) {
        produce<128, Cols>(pipe, shared, {&weight, &activation}, {base, 0, 0, K / 128});
    }
    __syncthreads();
    if constexpr (Fused)
        if (threadIdx.x < static_cast<unsigned>(count)) {
            auto key = tiles[0][threadIdx.x];
#pragma unroll
            for (int w = 1; w < consumer_warps; ++w)
                key = max(key, tiles[w][threadIdx.x]);
            partial[(threadIdx.x * tile_stride) + blockIdx.x] = key;
        }
    if (warp == mma_warp)
        free_tmem<Cols, 1>(pipe);
}
OptErr setup_status(OptErr direct) {
    const auto rec = cudaGetLastError();
    const auto exp = direct.value_or(cudaErrorNotSupported);
    return (rec != cudaSuccess && rec != exp && !ops_qwen::terminal_cuda_error(exp)) ? rec : direct;
}
OptErr tensor_map_status(CUresult status) {
    if (status == CUDA_ERROR_NOT_SUPPORTED)
        return std::nullopt;
    const auto m = ops_qwen::cuda_driver_status(status);
    return m == cudaErrorUnknown ? cudaErrorInvalidValue : m;
}
template <int Cols, int Stages = 2, bool Fused = false> OptErr configure() {
    const auto st = cudaFuncSetAttribute(head_tc<Cols, Stages, Fused>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         Stages * stage_bytes<Cols>);
    if (const auto res = setup_status(st); res != st)
        return res;
    if (st == cudaErrorInvalidValue || st == cudaErrorNotSupported ||
        st == cudaErrorInvalidDeviceFunction || st == cudaErrorNoKernelImageForDevice)
        return std::nullopt;
    return st;
}
}
OptErr prepare_draft_depth(DraftDepthScratch& sc, const std::uint8_t* w, bool tp, CuSt st,
                           int vrows) {
    (void)tp;
    sc.ready = sc.fused_winner = false;
    if (vrows <= 0 || vrows > V || vrows % tile_rows != 0)
        return std::nullopt;
    if (const auto p = cudaGetLastError(); p != cudaSuccess)
        return p;
    LaunchTarget tgt{};
    if (const auto r = setup_status(prepare_launch(st, tgt)); r != cudaSuccess)
        return r;
    auto map = [&](CUtensorMap& m, const void* p, int r, int box) {
        return setup_status(
            tensor_map_status(encode_map(tgt, m, p, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, r, K, box)));
    };
    constexpr int rows = sm100_draft_batch_lanes;
    OptErr r;
    auto ok = [&](OptErr v) {
        r = v;
        return v == cudaSuccess;
    };
    if (!ok(map(sc.weights, w, vrows, tile_rows)) ||
        !ok(map(sc.activation16, sc.activation, rows, 16)) ||
        !ok(map(sc.activation32, sc.activation, rows, 32)) || !ok(configure<16>()) ||
        !ok(configure<32>()))
        return r;
    const auto f = configure<draft_depth_winner_rows, 4, true>();
    if (f && *f != cudaSuccess)
        return f;
    sc.fused_winner = f.has_value();
    sc.ready = true;
    return cudaSuccess;
}
CuErr project_draft_depth(const DraftDepthScratch& sc, const float* mx, const DraftDepthRows& rows,
                          int cnt, CuSt st, int vrows) {
    if (cnt < 1 || cnt > sm100_draft_batch_lanes || vrows <= 0 || vrows % tile_rows != 0)
        return cudaErrorInvalidValue;
    quantize<32>
        <<<cnt, 32, 0, st>>>(rows, cnt, reinterpret_cast<std::int8_t*>(sc.activation), sc.maxima);
    if (const auto r = cudaGetLastError(); r != cudaSuccess)
        return r;
    const int grid = vrows / tile_rows;
    if (cnt <= 16)
        head_tc<16, 2><<<grid, threads, 2 * sz{stage_bytes<16>}, st>>>(sc.weights, sc.activation16,
                                                                       {mx, sc.maxima}, rows, cnt);
    else
        head_tc<32, 2><<<grid, threads, 2 * sz{stage_bytes<32>}, st>>>(sc.weights, sc.activation32,
                                                                       {mx, sc.maxima}, rows, cnt);
    return cudaGetLastError();
}
CuErr score_draft_depth_fused(const DraftDepthScratch& sc, const float* mx,
                              const DraftDepthRows& rows, int cnt,
                              TextLogitCandidate* const* winners, CuSt st, int vrows) {
    if (cnt < 1 || cnt > draft_depth_winner_rows || vrows <= 0 || vrows > V ||
        vrows % tile_rows != 0)
        return cudaErrorInvalidValue;
    const int tiles = vrows / tile_rows;
    auto* partial = reinterpret_cast<unsigned*>(sc.maxima + sm100_draft_batch_lanes);
    quantize<128>
        <<<cnt, 128, 0, st>>>(rows, cnt, reinterpret_cast<std::int8_t*>(sc.activation), sc.maxima);
    if (const auto r = cudaGetLastError(); r != cudaSuccess)
        return r;
    head_tc<draft_depth_winner_rows, 4, true>
        <<<tiles, threads, 4 * sz{stage_bytes<draft_depth_winner_rows>}, st>>>(
            sc.weights, sc.activation16, {mx, sc.maxima}, rows, cnt, partial, tiles);
    if (const auto r = cudaGetLastError(); r != cudaSuccess)
        return r;
    DraftDepthWinners out{partial, {}, tiles, vrows};
    std::copy_n(winners, cnt, out.rows);
    finish_winners<<<cnt, 256, 0, st>>>(out);
    return cudaGetLastError();
}
CuErr score_draft_depth16(const DraftDepthScratch& sc, const float* mx, const DraftDepthRows& rows,
                          TextLogitCandidate* const* winners, CuSt st) {
    return score_draft_depth_fused(sc, mx, rows, draft_depth_winner_rows, winners, st, V);
}
}
