#include "sglang/text/mtp/tc_vocab_launch.h"
#include <math_constants.h>
namespace sglang::decoder::tc_vocab {
namespace {
namespace proj = sglang::decode_proj;
using sz = std::size_t;
constexpr int threads = 256;
constexpr int score_stages = 4;
constexpr int score_chunk = 128;
template <int C> constexpr int score_shared_bytes = score_stages * proj::stage_bytes<C>;
constexpr int short_bf16_shared = proj::stages * proj::stage_bytes<short_columns>;
static_assert(tiles <= refine_tiles && tiles <= threads && vocabulary % proj::tile_rows == 0 &&
              width % proj::bf16_chunk_elements == 0 && width % score_chunk == 0);
static_assert(tc_vocab_rows <= score_columns && tc_vocab_rows > 16 &&
              tc_vocab_wide_rows <= wide_columns && tc_vocab_wide_rows > 32 &&
              tc_vocab_narrow_rows <= 8);
struct Interval {
    float lower;
    float upper;
};
template <typename Index> struct CandidateLists {
    Index* count;
    Index* ids;
};
struct Bf16Dot {
    const Bf16* weight;
    const Bf16* input;
};
struct ScreenStats {
    const Stats* weight;
    const Stats* input;
};
__device__ int as_int(unsigned v) {
    return static_cast<int>(v);
}
__device__ float norm_up(double sum, double* totals) {
    for (int off = 16; off != 0; off /= 2)
        sum = __dadd_ru(sum, __shfl_down_sync(0xffffffff, sum, off));
    if (threadIdx.x % 32 == 0)
        totals[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < threads / 32; ++i)
            sum = __dadd_ru(sum, totals[i]);
        totals[0] = __dsqrt_ru(sum);
    }
    __syncthreads();
    const float norm = __double2float_ru(totals[0]);
    __syncthreads();
    return norm;
}
__global__ void pack_inputs(Inputs inputs, Bf16* output) {
    auto* dst = output + (static_cast<sz>(blockIdx.x) * width);
    for (int c = as_int(threadIdx.x); c < width; c += threads)
        dst[c] = inputs.rows[blockIdx.x][c];
}
__global__ void shared_stats(const Bf16* original, const std::uint8_t* quantized,
                             const float* maxima, Stats* output) {
    const auto row = blockIdx.x;
    const auto off = static_cast<sz>(row) * width;
    const auto* bytes = reinterpret_cast<const std::int8_t*>(quantized) + off;
    const float mx = maxima[row];
    const float sc = mx == 0 ? 1.0F : mx / 127.0F;
    if (!(sc > 0) || !(mx <= 0x1p32F)) {
        if (threadIdx.x == 0)
            output[row] = {};
        return;
    }
    __shared__ double lim[threads / 32];
    double an = 0;
    double en = 0;
    double vn = 0;
    for (int c = as_int(threadIdx.x); c < width; c += threads) {
        const double v = __bfloat162float(original[off + c]);
        const double s = bytes[c] * static_cast<double>(sc);
        const double e = fmax(__dsub_ru(v, s), __dsub_ru(s, v));
        an = __dadd_ru(an, __dmul_ru(s, s));
        en = __dadd_ru(en, __dmul_ru(e, e));
        vn = __dadd_ru(vn, __dmul_ru(v, v));
    }
    const float approx = norm_up(an, lim);
    const float err = norm_up(en, lim);
    const float val = norm_up(vn, lim);
    if (threadIdx.x == 0)
        output[row] = {sc, approx, err, val};
}
__device__ Interval interval(int raw, const Stats& w, const Stats& in, float rerr = 0x1p-16F) {
    if (!(w.scale > 0) || !(in.scale > 0))
        return {-CUDART_INF_F, CUDART_INF_F};
    const double prod = static_cast<double>(w.scale) * in.scale;
    const float err = __fadd_ru(
        __fadd_ru(__fmul_ru(w.error_norm, in.value_norm), __fmul_ru(w.approx_norm, in.error_norm)),
        __fmaf_ru(__fmul_ru(w.value_norm, in.value_norm), rerr, 0x1p-100F));
    return {
        __bfloat162float(
            __float2bfloat16_rn(__double2float_rd(__dsub_rd(__dmul_rd(raw, prod), err)))),
        __bfloat162float(
            __float2bfloat16_rn(__double2float_ru(__dadd_ru(__dmul_ru(raw, prod), err)))),
    };
}
__global__ void candidates(const int* bounds, const float* threshold, CandidateLists<int> output) {
    const auto row = blockIdx.y;
    const int tok = as_int((blockIdx.x * blockDim.x) + threadIdx.x);
    const bool sel =
        tok < vocabulary &&
        __int_as_float(bounds[(static_cast<sz>(row) * vocabulary) + tok]) >= threshold[row];
    const unsigned mask = __ballot_sync(0xffffffff, static_cast<int>(sel));
    if (sel) {
        const int leader = __ffs(as_int(mask)) - 1;
        const auto lane = threadIdx.x % 32;
        const int first = as_int(lane) == leader ? atomicAdd(output.count + row, __popc(mask)) : 0;
        if (const int slot = __shfl_sync(mask, first, leader) + __popc(mask & ((1U << lane) - 1U));
            slot < slots)
            output.ids[(row * slots) + slot] = tok;
    }
}
__device__ Winner best(Winner a, Winner b) {
    return (b.token >= 0 &&
            (a.token < 0 || b.score > a.score || (b.score == a.score && b.token < a.token)))
               ? b
               : a;
}
__device__ inline Winner warp_best(Winner w) {
    for (int off = 16; off > 0; off /= 2)
        w = best(w, {
                        __shfl_down_sync(0xffffffff, w.score, off),
                        __shfl_down_sync(0xffffffff, w.token, off),
                    });
    return w;
}
__device__ Winner block_best(Winner w) {
    __shared__ Winner partial[threads / 32];
    if (threadIdx.x % 32 == 0)
        partial[threadIdx.x / 32] = w;
    __syncthreads();
    if (threadIdx.x == 0)
        for (int i = 1; i < threads / 32; ++i)
            w = best(w, partial[i]);
    return w;
}
__device__ float dot_pair(unsigned l, unsigned r, float s) {
    s = fmaf(__uint_as_float(l << 16), __uint_as_float(r << 16), s);
    return fmaf(__uint_as_float(l & 0xffff0000U), __uint_as_float(r & 0xffff0000U), s);
}
__device__ float score_exact(Bf16Dot ops) {
    float s0 = 0.0F;
    float s1 = 0.0F;
    for (int c = as_int(threadIdx.x % 32) * 8; c < width; c += 256) {
        const auto l = *reinterpret_cast<const uint4*>(ops.weight + c);
        const auto r = *reinterpret_cast<const uint4*>(ops.input + c);
        s0 = dot_pair(l.x, r.x, s0);
        s1 = dot_pair(l.y, r.y, s1);
        s0 = dot_pair(l.z, r.z, s0);
        s1 = dot_pair(l.w, r.w, s1);
    }
    float s = s0 + s1;
    for (int off = 16; off != 0; off /= 2)
        s += __shfl_down_sync(0xffffffff, s, off);
    return __bfloat162float(__float2bfloat16_rn(s));
}
__device__ inline float warp_max(float v) {
    for (int off = 16; off > 0; off /= 2)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}
__global__ void lower_bounds(int* scores, const Stats* weight, const Stats* inputs, Winner* seeds) {
    const int row = as_int(blockIdx.y);
    const auto off = static_cast<sz>(row) * vocabulary;
    Winner w{-CUDART_INF_F, -1};
    for (int i = as_int(threadIdx.x); i < tile; i += threads)
        if (const int tok = (as_int(blockIdx.x) * tile) + i; tok < vocabulary) {
            const auto iv = interval(scores[off + tok], weight[tok], inputs[row]);
            if (isfinite(iv.lower))
                w = best(w, {iv.lower, tok});
            scores[off + tok] = __float_as_int(iv.upper);
        }
    w = block_best(warp_best(w));
    if (threadIdx.x == 0)
        seeds[(row * refine_tiles) + blockIdx.x] = w;
}
__global__ void thresholds(const Winner* seeds, const Bf16* weight, Inputs inputs,
                           float* threshold) {
    const int row = as_int(blockIdx.x);
    const int item = as_int(threadIdx.x);
    const auto w = block_best(
        warp_best(item < tiles ? seeds[(row * refine_tiles) + item] : Winner{-CUDART_INF_F, -1}));
    __shared__ Winner sel;
    if (item == 0)
        sel = w;
    __syncthreads();
    if (item >= 32)
        return;
    float v = sel.score;
    if (sel.token >= 0)
        v = fmaxf(v,
                  score_exact({weight + (static_cast<sz>(sel.token) * width), inputs.rows[row]}));
    if (item == 0)
        threshold[row] = v;
}
__global__ void refine(const Bf16* weight, Inputs inputs, CandidateLists<const int> cands,
                       Winner* results) {
    const auto row = blockIdx.y;
    const int count = cands.count[row];
    const bool fb = count <= 0 || count > slots;
    const int start = as_int(blockIdx.x) * (fb ? tile : refine_items);
    const int end = fb ? min(vocabulary - start, tile) : min(count - start, refine_items);
    Winner w{-CUDART_INF_F, -1};
    for (int i = as_int(threadIdx.x / 32); i < end; i += threads / 32) {
        const int tok = fb ? start + i : cands.ids[(row * slots) + start + i];
        if (const float s =
                score_exact({weight + (static_cast<sz>(tok) * width), inputs.rows[row]});
            !isnan(s))
            w = best(w, {s, tok});
    }
    w = block_best(w);
    if (threadIdx.x == 0)
        results[(row * refine_tiles) + blockIdx.x] = w;
}
__global__ void finish(const Winner* tiles_results, Outputs winners) {
    const auto w = block_best(warp_best(tiles_results[(blockIdx.x * refine_tiles) + threadIdx.x]));
    if (threadIdx.x == 0)
        *winners.rows[blockIdx.x] = {w.score, w.token};
}
template <int Columns>
__device__ void multiply_scores(proj::DecodePipeline<score_stages>& pipe, unsigned shared) {
    using namespace decode_proj;
    constexpr unsigned inst = (static_cast<unsigned>(tile_rows / 16) << 24) |
                              (static_cast<unsigned>(Columns / 8) << 17) | (1U << 10) | (1U << 7) |
                              (2U << 4);
    for (int idx = 0; idx < width / score_chunk; ++idx) {
        const int st = idx % score_stages;
        wait_barrier(&pipe.copy_ready[st], static_cast<unsigned>(idx / score_stages) & 1U);
        fence_after_sync();
        const unsigned base = shared + st * stage_bytes<Columns>;
#pragma unroll
        for (int ch = 0; ch < score_chunk; ch += 32) {
            const auto w = matrix_desc(base + ch);
            const auto in = matrix_desc(base + weight_bytes + ch);
            const unsigned acc = static_cast<unsigned>(idx) | static_cast<unsigned>(ch);
            asm volatile(
                "{ .reg .pred a; setp.ne.u32 a, %4, 0; "
                "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, a; }" ::"r"(pipe.tmem),
                "l"(w), "l"(in), "r"(inst), "r"(acc)
                : "memory");
        }
        commit_mma(&pipe.copy_empty[st]);
    }
    commit_mma(&pipe.accum_ready[0]);
}
__global__ __launch_bounds__(proj::threads,
                             2) void screen_short_scores(const __grid_constant__ CUtensorMap weight,
                                                         const __grid_constant__ CUtensorMap input,
                                                         ScreenStats stats, int* upper,
                                                         float* lower) {
    alignas(1024) extern __shared__ unsigned char screen_tiles[];
    __shared__ proj::DecodePipeline<score_stages> pipe;
    __shared__ Stats act_stats[short_rows];
    __shared__ float warp_lower[short_rows][proj::consumer_warps];
    const auto lane = threadIdx.x % proj::warp_size;
    const int warp = as_int(threadIdx.x / proj::warp_size);
    const int first = as_int(blockIdx.x) * proj::tile_rows;
    if (threadIdx.x == 0)
        proj::init_pipeline(pipe);
    if (threadIdx.x < short_rows)
        act_stats[threadIdx.x] = stats.input[threadIdx.x];
    if (warp == proj::mma_warp)
        proj::allocate_tmem<short_columns, 1>(pipe);
    __syncthreads();
    const unsigned shared = proj::shared_address(screen_tiles);
    if (warp < proj::consumer_warps) {
        const int tok = first + as_int(threadIdx.x);
        proj::wait_barrier(&pipe.accum_ready[0], 0);
        proj::fence_after_sync();
        unsigned raw[short_columns];
        proj::load_tmem16(pipe.tmem + (static_cast<unsigned>(warp * proj::warp_size) << 16), raw);
        proj::fence_before_sync();
        const Stats ts = stats.weight[tok];
#pragma unroll
        for (int r = 0; r < short_rows; ++r) {
            const auto& as = act_stats[r];
            const auto b = (!isfinite(ts.value_norm) || !isfinite(as.value_norm))
                               ? Interval{-CUDART_INF_F, CUDART_INF_F}
                               : interval(as_int(raw[r]), ts, as, 0x1p-9F);
            upper[(r * vocabulary) + tok] = __float_as_int(b.upper);
            const float mx = warp_max(b.lower);
            if (lane == 0)
                warp_lower[r][warp] = mx;
        }
    } else if (warp == proj::mma_warp && lane == 0) {
        multiply_scores<short_columns>(pipe, shared);
    } else if (warp == proj::copy_warp && lane == 0) {
        proj::produce<score_chunk, short_columns>(
            pipe, shared, {.weight = &weight, .activation = &input},
            {.weight_row = first, .activation_row = 0, .first = 0, .count = width / score_chunk});
    }
    __syncthreads();
    if (warp == proj::mma_warp)
        proj::free_tmem<short_columns, 1>(pipe);
    if (threadIdx.x < short_rows) {
        float mx = -CUDART_INF_F;
        for (float v : warp_lower[threadIdx.x])
            mx = fmaxf(mx, v);
        lower[(threadIdx.x * short_tiles) + blockIdx.x] = mx;
    }
}
__global__ void select_short_seeds(const float* lower, float* threshold, int* seeds) {
    const auto* row = lower + (static_cast<sz>(blockIdx.x) * short_tiles);
    Winner seed{-CUDART_INF_F, -1};
    for (int t = as_int(threadIdx.x); t < short_tiles; t += threads)
        seed = best(seed, {row[t], t});
    seed = block_best(warp_best(seed));
    if (threadIdx.x == 0) {
        threshold[blockIdx.x] = seed.score;
        seeds[blockIdx.x] = seed.token;
    }
}
__global__ __launch_bounds__(proj::threads, 1) void improve_short_thresholds(
    const __grid_constant__ CUtensorMap weight, const __grid_constant__ CUtensorMap input,
    const int* seeds, float* threshold) {
    const auto row = blockIdx.x;
    if (threshold[row] == -CUDART_INF_F)
        return;
    alignas(1024) extern __shared__ unsigned char seed_tiles[];
    __shared__ proj::Pipeline pipe;
    __shared__ float maxima[proj::consumer_warps];
    float res[short_columns];
    proj::bf16_tile(pipe, seed_tiles, &weight, &input, seeds[row] * proj::tile_rows, 0, 0,
                    width / proj::bf16_chunk_elements, short_rows, res);
    const auto warp = threadIdx.x / proj::warp_size;
    if (warp < proj::consumer_warps) {
        const float s = __bfloat162float(__float2bfloat16_rn(res[row]));
        const float mx = warp_max(isnan(s) ? -CUDART_INF_F : s);
        if (threadIdx.x % proj::warp_size == 0)
            maxima[warp] = mx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = threshold[row];
        for (float mx : maxima)
            b = fmaxf(b, mx);
        threshold[row] = b;
    }
}
__global__ void collect_short_tiles(const int* upper, const float* threshold,
                                    ShortCandidates* cands) {
    const auto tok = (blockIdx.x * proj::tile_rows) + threadIdx.x;
    const auto lane = threadIdx.x % proj::warp_size;
    bool any = false;
#pragma unroll
    for (int r = 0; r < short_rows; ++r) {
        const bool sel = __int_as_float(upper[(r * vocabulary) + tok]) >= threshold[r];
        const unsigned mask = __ballot_sync(0xffffffff, static_cast<int>(sel));
        if (lane == 0 && mask != 0U)
            atomicAdd(cands->row_count + r, __popc(mask));
        any |= sel;
    }
    if ((__syncthreads_or(static_cast<int>(any)) != 0) && threadIdx.x == 0)
        cands->tiles[atomicAdd(&cands->tile_count, 1)] = as_int(blockIdx.x);
}
__device__ inline bool replay_full_head(const ShortCandidates& cands) {
    bool full = false;
#pragma unroll
    for (const int c : cands.row_count)
        full |= c <= 0 || c > slots;
    return full;
}
__global__ __launch_bounds__(proj::threads, 1) void replay_short_tiles(
    const __grid_constant__ CUtensorMap weight, const __grid_constant__ CUtensorMap input,
    const int* upper, const float* threshold, const ShortCandidates* cands, Winner* output) {
    const bool full = replay_full_head(*cands);
    if (!full && blockIdx.x >= static_cast<unsigned>(cands->tile_count))
        return;
    const int first = (full ? as_int(blockIdx.x) : cands->tiles[blockIdx.x]) * proj::tile_rows;
    alignas(1024) extern __shared__ unsigned char replay_tiles[];
    __shared__ proj::Pipeline pipe;
    __shared__ Winner partial[short_rows][proj::consumer_warps];
    float res[short_columns];
    proj::bf16_tile(pipe, replay_tiles, &weight, &input, first, 0, 0,
                    width / proj::bf16_chunk_elements, short_rows, res);
    const auto warp = threadIdx.x / proj::warp_size;
    if (warp < proj::consumer_warps) {
        const int tok = first + as_int(threadIdx.x);
#pragma unroll
        for (int r = 0; r < short_rows; ++r) {
            const bool sel = full || __int_as_float(upper[(r * vocabulary) + tok]) >= threshold[r];
            const float s = __bfloat162float(__float2bfloat16_rn(res[r]));
            const auto w = warp_best(sel && !isnan(s) ? Winner{s, tok} : Winner{-CUDART_INF_F, -1});
            if (threadIdx.x % proj::warp_size == 0)
                partial[r][warp] = w;
        }
    }
    __syncthreads();
    if (threadIdx.x < short_rows) {
        Winner w{-CUDART_INF_F, -1};
        for (const auto o : partial[threadIdx.x])
            w = best(w, o);
        output[(threadIdx.x * short_tiles) + blockIdx.x] = w;
    }
}
__global__ void finish_short_rows(const ShortCandidates* cands, const Winner* partial,
                                  Outputs winners) {
    const int count = replay_full_head(*cands) ? short_tiles : cands->tile_count;
    const auto* row = partial + (static_cast<sz>(blockIdx.x) * short_tiles);
    Winner w{-CUDART_INF_F, -1};
    for (int t = as_int(threadIdx.x); t < count; t += threads)
        w = best(w, row[t]);
    w = block_best(warp_best(w));
    if (threadIdx.x == 0)
        *winners.rows[blockIdx.x] = {w.score, w.token};
}
template <int Columns>
__device__ void store_scores(const proj::DecodePipeline<score_stages>& pipe, int first_tok,
                             int* scores, int count) {
    using namespace decode_proj;
    wait_barrier(&pipe.accum_ready[0], 0);
    fence_after_sync();
    const int tok = first_tok + as_int(threadIdx.x);
    const unsigned src = pipe.tmem + ((threadIdx.x / warp_size * warp_size) << 16);
    if constexpr (Columns == paired_columns) {
#pragma unroll
        for (int f = 0; f < Columns; f += 16) {
            unsigned vals[16];
            load_tmem16(src + f, vals);
#pragma unroll
            for (int r = 0; r < 16; ++r)
                scores[((f + r) * vocabulary) + tok] = as_int(vals[r]);
        }
    } else {
        unsigned vals[Columns];
#pragma unroll
        for (int o = 0; o + 16 <= Columns; o += 16)
            load_tmem16(src + o, vals + o);
        if constexpr (Columns % 16 == 8)
            load_tmem8(src + (Columns - 8), vals + (Columns - 8));
        if constexpr (Columns == narrow_columns) {
            for (int r = 0; r < count; ++r)
                scores[(r * vocabulary) + tok] = as_int(vals[r]);
        } else {
            constexpr int lim = Columns == score_columns ? tc_vocab_rows : tc_vocab_wide_rows;
#pragma unroll
            for (int r = 0; r < lim; ++r)
                scores[(r * vocabulary) + tok] = as_int(vals[r]);
        }
    }
    fence_before_sync();
}
template <int Columns>
__global__ __launch_bounds__(proj::threads,
                             2) void vocabulary_scores(const __grid_constant__ CUtensorMap weight,
                                                       const __grid_constant__ CUtensorMap input,
                                                       int* scores, int count) {
    using namespace decode_proj;
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ DecodePipeline<score_stages> pipe;
    const auto warp = threadIdx.x / warp_size;
    const int first_tok = as_int(blockIdx.x) * tile_rows;
    if (threadIdx.x == 0)
        init_pipeline(pipe);
    if (warp == mma_warp)
        allocate_tmem<Columns, 1>(pipe);
    __syncthreads();
    const auto shared = shared_address(tiles);
    if (warp < consumer_warps)
        store_scores<Columns>(pipe, first_tok, scores, count);
    else if (warp == mma_warp && threadIdx.x % warp_size == 0)
        multiply_scores<Columns>(pipe, shared);
    else if (warp == copy_warp && threadIdx.x % warp_size == 0)
        produce<score_chunk, Columns>(pipe, shared, {.weight = &weight, .activation = &input},
                                      {
                                          .weight_row = first_tok,
                                          .activation_row = 0,
                                          .first = 0,
                                          .count = width / score_chunk,
                                      });
    __syncthreads();
    if (warp == mma_warp)
        free_tmem<Columns, 1>(pipe);
}
cudaError_t set_smem(const void* fn, int bytes) {
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}
template <int C> cudaError_t cfg_scores() {
    return set_smem(reinterpret_cast<const void*>(vocabulary_scores<C>), score_shared_bytes<C>);
}
template <int C>
cudaError_t run_scores(const CUtensorMap& w, const CUtensorMap& in, int* s, int n,
                       cudaStream_t st) {
    vocabulary_scores<C>
        <<<vocabulary / proj::tile_rows, proj::threads, score_shared_bytes<C>, st>>>(w, in, s, n);
    return cudaGetLastError();
}
}
cudaError_t configure_paired_scores() {
    return cfg_scores<paired_columns>();
}
cudaError_t launch_paired_scores(const CUtensorMap& w, const CUtensorMap& in, int* s,
                                 cudaStream_t st) {
    return run_scores<paired_columns>(w, in, s, paired_columns, st);
}
cudaError_t configure_packet_scores(int count) {
    if (count <= tc_vocab_narrow_rows)
        return cfg_scores<narrow_columns>();
    return count == tc_vocab_wide_rows ? cfg_scores<wide_columns>() : cfg_scores<score_columns>();
}
cudaError_t configure_short_screen() {
    return set_smem(reinterpret_cast<const void*>(screen_short_scores),
                    score_shared_bytes<short_columns>);
}
cudaError_t configure_short_seeds() {
    return set_smem(reinterpret_cast<const void*>(improve_short_thresholds), short_bf16_shared);
}
cudaError_t configure_short_replay() {
    return set_smem(reinterpret_cast<const void*>(replay_short_tiles), short_bf16_shared);
}
cudaError_t launch_pack_inputs(int count, const Inputs& inputs, Bf16* output, cudaStream_t stream) {
    pack_inputs<<<count, threads, 0, stream>>>(inputs, output);
    return cudaGetLastError();
}
cudaError_t launch_shared_stats(int count, const Bf16* orig, const std::uint8_t* q, const float* mx,
                                Stats* out, cudaStream_t st) {
    shared_stats<<<count, threads, 0, st>>>(orig, q, mx, out);
    return cudaGetLastError();
}
cudaError_t launch_vocabulary_scores(const CUtensorMap& w, const CUtensorMap& in, int* s, int count,
                                     cudaStream_t st) {
    if (count <= tc_vocab_narrow_rows)
        return run_scores<narrow_columns>(w, in, s, count, st);
    return count == tc_vocab_wide_rows ? run_scores<wide_columns>(w, in, s, count, st)
                                       : run_scores<score_columns>(w, in, s, count, st);
}
cudaError_t launch_lower_bounds(int count, int* s, const Stats* w, const Stats* in, Winner* seeds,
                                cudaStream_t st) {
    lower_bounds<<<dim3(tiles, count), threads, 0, st>>>(s, w, in, seeds);
    return cudaGetLastError();
}
cudaError_t launch_thresholds(int count, const Winner* seeds, const Bf16* w, const Inputs& in,
                              float* thr, cudaStream_t st) {
    thresholds<<<count, threads, 0, st>>>(seeds, w, in, thr);
    return cudaGetLastError();
}
cudaError_t launch_candidates(int count, const int* b, const float* thr, int* cnt, int* ids,
                              cudaStream_t st) {
    candidates<<<dim3((vocabulary + threads - 1) / threads, count), threads, 0, st>>>(b, thr,
                                                                                      {cnt, ids});
    return cudaGetLastError();
}
cudaError_t launch_refine(int count, const Bf16* w, const Inputs& in, const int* cnt,
                          const int* ids, Winner* partial, cudaStream_t st) {
    refine<<<dim3(refine_tiles, count), threads, 0, st>>>(w, in, {cnt, ids}, partial);
    return cudaGetLastError();
}
cudaError_t launch_finish(int count, const Winner* partial, const Outputs& out, cudaStream_t st) {
    finish<<<count, threads, 0, st>>>(partial, out);
    return cudaGetLastError();
}
cudaError_t launch_screen_short(const CUtensorMap& w, const CUtensorMap& in, const Stats* ws,
                                const Stats* is, int* upper, float* lower, cudaStream_t st) {
    screen_short_scores<<<short_tiles, proj::threads, score_shared_bytes<short_columns>, st>>>(
        w, in, {ws, is}, upper, lower);
    return cudaGetLastError();
}
cudaError_t launch_select_short(const float* lower, float* thr, int* seeds, cudaStream_t st) {
    select_short_seeds<<<short_rows, threads, 0, st>>>(lower, thr, seeds);
    return cudaGetLastError();
}
cudaError_t launch_improve_short(const CUtensorMap& w, const CUtensorMap& in, const int* seeds,
                                 float* thr, cudaStream_t st) {
    improve_short_thresholds<<<short_rows, proj::threads, short_bf16_shared, st>>>(w, in, seeds,
                                                                                   thr);
    return cudaGetLastError();
}
cudaError_t launch_collect_short(const int* upper, const float* thr, ShortCandidates* cands,
                                 cudaStream_t st) {
    collect_short_tiles<<<short_tiles, proj::tile_rows, 0, st>>>(upper, thr, cands);
    return cudaGetLastError();
}
cudaError_t launch_replay_short(const CUtensorMap& w, const CUtensorMap& in, const int* upper,
                                const float* thr, const ShortCandidates* cands, Winner* partial,
                                cudaStream_t st) {
    replay_short_tiles<<<short_tiles, proj::threads, short_bf16_shared, st>>>(w, in, upper, thr,
                                                                              cands, partial);
    return cudaGetLastError();
}
cudaError_t launch_finish_short(const ShortCandidates* cands, const Winner* partial,
                                const Outputs& out, cudaStream_t st) {
    finish_short_rows<<<short_rows, threads, 0, st>>>(cands, partial, out);
    return cudaGetLastError();
}
}
