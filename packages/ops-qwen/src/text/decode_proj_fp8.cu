#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include "sglang/text/quantization/quantize_warp.cuh"
#include "sglang/text/target_fp8.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <type_traits>
namespace sglang {
namespace {
using namespace decode_proj;
using bf16 = __nv_bfloat16;
using u16 = unsigned short;
using sz = std::size_t;
using pd = std::ptrdiff_t;
constexpr int G = text_fp8_group_size, MT = text_decode_max_targets, mlp_slots = 4;
constexpr int H = 5120, OW = 6144, IW = 17408, LIW = IW / 2, ST = text_target_fp8_single_tile_rows;
constexpr int M10 = text_target_fp8_m10_rows, M40 = text_target_fp8_m40_rows, m40_cols = 48;
constexpr int m10_cols = 16, gate_cl = 2, three_sp = 3, M80 = text_target_fp8_m80_rows;
constexpr int M160 = text_target_fp8_m160_rows, MAXR = text_target_fp8_max_rows;
constexpr int sc_warps = 2 * consumer_warps, sc_threads = (sc_warps + 2) * warp_size;
template <int C> constexpr int scale_bytes = (C + 1) * static_cast<int>(sizeof(float));
template <typename F> const void* fptr(F* f) {
    return reinterpret_cast<const void*>(f);
}
struct Fp8Job {
    CUtensorMap weight[MT], activation;
    const float* act_scales;
    const bf16* weight_scales[MT];
    bf16* output[MT];
    int out_width[MT], first_block[MT], targets, groups, rows;
};
template <int Cap> struct Fp8RowPointers {
    bf16* output[Cap];
    __device__ __forceinline__ bf16* operator()(int c) const {
        return output[c];
    }
};
template <int Cap> struct Fp8RowJob : Fp8Job {
    Fp8RowPointers<Cap> lanes[MT];
    const float* scales[Cap];
};
template <int Cap> struct Fp8SplitConsumerJob : Fp8RowJob<Cap> {};
template <typename Job> constexpr bool split_consumers = false;
template <int Cap> constexpr bool split_consumers<Fp8SplitConsumerJob<Cap>> = true;
template <int Cap> struct Fp8GateUpJob : Fp8Job {
    const float* scales[Cap];
    TextFp8Activation quantized[Cap];
};
template <typename Job> constexpr bool is_gate_up = false;
template <int Cap> constexpr bool is_gate_up<Fp8GateUpJob<Cap>> = true;
template <> constexpr bool split_consumers<Fp8GateUpJob<M80>> = true;
struct ScaleRows {
    int activation_row, first, groups, active;
};
template <int C, int W = tile_rows, typename Job>
__device__ void load_scales(const Job& job, float* scales, ScaleRows rows) {
    const auto [arow, first, count, active] = rows;
    constexpr int frag = C == 8 ? 8 : 16;
    constexpr bool compact = C == m40_cols || C == M80 || C == M160;
    int pad = active == 1 ? 1 : ((active + frag - 1) / frag) * frag;
    if constexpr (compact)
        pad = C;
    for (int i = static_cast<int>(threadIdx.x); i < count * pad; i += W) {
        const int col = i / count;
        const int g = i % count;
        float v = 0.0F;
        if (col < active) {
            if constexpr (!std::is_same_v<Job, Fp8Job>)
                v = job.scales[col][first + g];
            else
                v = job.act_scales[(static_cast<sz>(arow) + col) * job.groups + first + g];
        }
        scales[(g * C) + col] = v;
    }
    if constexpr (W == tile_rows)
        consumer_sync();
    else
        asm volatile("bar.sync 1, %0;" ::"n"(W) : "memory");
}
template <bool Packed, int F>
__device__ __forceinline__ void promote(const unsigned (&p)[F], const float* sc, float s,
                                        float* r) {
    if constexpr (Packed) {
#pragma unroll
        for (int c = 0; c < F; c += 2) {
            asm("{ .reg .b64 values, factors, sum;\nmov.b64 values, {%2,%3};\n"
                "mov.b64 factors, {%4,%5};\nmul.rn.f32x2 values, values, factors;\n"
                "mov.b64 factors, {%6,%6};\nmov.b64 sum, {%0,%1};\n"
                "fma.rn.f32x2 sum, values, factors, sum;\nmov.b64 {%0,%1}, sum; }"
                : "+f"(r[c]), "+f"(r[c + 1])
                : "r"(p[c]), "r"(p[c + 1]), "f"(sc[c]), "f"(sc[c + 1]), "f"(s));
        }
    } else {
#pragma unroll
        for (int c = 0; c < F; ++c)
            r[c] = __fmaf_rn(__fmul_rn(__uint_as_float(p[c]), sc[c]), s, r[c]);
    }
}
template <int F> __device__ __forceinline__ void load_fragment(unsigned src, unsigned (&o)[F]) {
    if constexpr (F == M10) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]), "=r"(o[4]), "=r"(o[5]),
                       "=r"(o[6]), "=r"(o[7])
                     : "r"(src)
                     : "memory");
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0,%1}, [%2];\n"
                     "tcgen05.wait::ld.sync.aligned;"
                     : "=r"(o[8]), "=r"(o[9])
                     : "r"(src + 8)
                     : "memory");
    } else if constexpr (F == 8) {
        load_tmem8(src, o);
    } else {
        load_tmem16(src, o);
    }
}
template <int C, int Slots>
__device__ __forceinline__ void consume_single(DecodePipeline<Slots>& pipe, int count,
                                               const float* scales, unsigned lbase,
                                               const float* wscales, float& out) {
    for (int i = 0; i < count; ++i) {
        const int s = i % Slots;
        wait_barrier(&pipe.accum_ready[s], static_cast<unsigned>(i / Slots) & 1U);
        fence_after_sync();
        out = __fmaf_rn(__fmul_rn(load_tmem1(lbase + (s * C)), scales[static_cast<pd>(i) * C]),
                        wscales[i], out);
        release_slot(&pipe.accum_empty[s]);
    }
}
template <int C, bool Halves, int RR, int Slots>
__device__ __forceinline__ void consume(DecodePipeline<Slots>& pipe, int count, const float* scales,
                                        const float* wscales, int active, float (&res)[RR]) {
    constexpr bool pm40 = C == m40_cols && RR == M40;
    constexpr bool compact = pm40 || C == 80 || C == 160;
    constexpr bool pm10 = RR == M10;
    const int warp = static_cast<int>(threadIdx.x) / warp_size;
    const int half = Halves ? (warp / consumer_warps) * RR : 0;
    const unsigned lbase =
        pipe.tmem +
        (static_cast<unsigned>((Halves ? warp % consumer_warps : warp) * warp_size) << 16) + half;
    if constexpr (!compact && !pm10) {
        if (active == 1) {
            consume_single<C>(pipe, count, scales, lbase, wscales, res[0]);
            return;
        }
    }
    constexpr int base_frag = C == 8 ? 8 : 16;
    constexpr int frag = pm10 ? M10 : base_frag;
    constexpr bool tail = pm40 || (Halves && RR % 16 == 8);
    constexpr int lfull = tail ? RR - 8 : RR;
    for (int i = 0; i < count; ++i) {
        const int s = i % Slots;
        const float ws = wscales[i];
        const auto* rsc = scales + (static_cast<pd>(i) * C) + half;
        wait_barrier(&pipe.accum_ready[s], static_cast<unsigned>(i / Slots) & 1U);
        fence_after_sync();
#pragma unroll
        for (int b = 0; b < lfull; b += frag) {
            if (compact || pm10 || b < active) {
                unsigned p[frag];
                load_fragment(lbase + (s * C) + b, p);
                promote<compact || pm10>(p, rsc + b, ws, res + b);
            }
        }
        if constexpr (tail) {
            unsigned p[8];
            load_tmem8(lbase + (s * C) + lfull, p);
            promote<true>(p, rsc + lfull, ws, res + lfull);
        }
        release_slot(&pipe.accum_empty[s]);
    }
}
template <typename Vec, typename Ptr>
__device__ __forceinline__ Vec load_cluster(const Ptr* local, unsigned rank) {
    if (rank == blockIdx.x)
        return *reinterpret_cast<const Vec*>(local);
    unsigned rem = 0;
    Vec v{};
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(rem)
                 : "r"(shared_address(local)), "r"(rank));
    if constexpr (std::is_same_v<Vec, float4>)
        asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "r"(rem)
                     : "memory");
    else
        asm volatile("ld.shared::cluster.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "r"(rem)
                     : "memory");
    return v;
}
template <int C, typename Out, int W = threads, bool Fix = false>
__device__ __noinline__ void reduce_compact(const float* partials, int splits, int row_base,
                                            int active, int ow, const Out* output) {
    if constexpr (Fix)
        splits = three_sp;
    if (ow % 4 != 0) {
        reduce_store(partials, splits, active, row_base, ow, output->output);
        return;
    }
    const int vecs = (Fix ? active : C) * tile_rows / 4;
    const int first = blockIdx.x * vecs / splits;
    const int last = (blockIdx.x + 1) * vecs / splits;
    for (int vec = first + threadIdx.x; vec < last; vec += W) {
        const int idx = vec * 4;
        const int row = row_base + (idx % tile_rows);
        if (row >= ow || idx / tile_rows >= active)
            continue;
        const auto* vals = partials + idx;
        auto sum = load_cluster<float4>(vals, 0);
        const auto add_rank = [&](int src) {
            const auto o = load_cluster<float4>(vals, src);
            sum.x += o.x;
            sum.y += o.y;
            sum.z += o.z;
            sum.w += o.w;
        };
        if constexpr (Fix) {
            add_rank(1);
            add_rank(2);
        } else {
            for (int src = 1; src < splits; ++src)
                add_rank(src);
        }
        auto* out = (*output)(idx / tile_rows) + row;
        uint2 pk;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pk.x) : "f"(sum.x), "f"(sum.y));
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pk.y) : "f"(sum.z), "f"(sum.w));
        if (reinterpret_cast<std::uintptr_t>(out) % 8 == 0) {
            *reinterpret_cast<uint2*>(out) = pk;
        } else {
            out[0] = __nv_bfloat16_raw{static_cast<u16>(pk.x)};
            out[1] = __nv_bfloat16_raw{static_cast<u16>(pk.x >> 16)};
            out[2] = __nv_bfloat16_raw{static_cast<u16>(pk.y)};
            out[3] = __nv_bfloat16_raw{static_cast<u16>(pk.y >> 16)};
        }
    }
}
template <int C, int Half>
__device__ void store_halves(const float (&res)[Half], float* partials, int splits, int row_base,
                             int active, int ow, const Fp8RowPointers<C>& output) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row = tid % tile_rows;
    const int half = (tid / tile_rows) * Half;
    if (tid < sc_warps * warp_size) {
        if (splits == 1) {
            if (row_base + row < ow) {
#pragma unroll
                for (int c = 0; c < Half; ++c)
                    if (half + c < active)
                        output(half + c)[row_base + row] = __float2bfloat16_rn(res[c]);
            }
        } else {
#pragma unroll
            for (int c = 0; c < Half; ++c)
                partials[((half + c) * tile_rows) + row] = res[c];
        }
    }
    if (splits > 1) {
        cluster_sync();
        reduce_compact<C, Fp8RowPointers<C>, sc_threads>(partials, splits, row_base, active, ow,
                                                         &output);
        cluster_sync();
    }
}
template <bool Fix = false, int C, typename Out>
__device__ __forceinline__ void store_compact(const float (&res)[C], float* partials, int splits,
                                              int row_base, int active, int ow, const Out& output) {
    if (splits == 1) {
        store_result(res, partials, 1, active, row_base, ow, output.output);
        return;
    }
    if (threadIdx.x < tile_rows) {
#pragma unroll
        for (int c = 0; c < C; ++c)
            partials[(c * tile_rows) + threadIdx.x] = res[c];
    }
    cluster_sync();
    reduce_compact<C, Out, threads, Fix>(partials, splits, row_base, active, ow, &output);
    cluster_sync();
}
__device__ __forceinline__ __nv_bfloat162 swiglu_pair(uint2 b) {
    return {text_kernel::swiglu({__nv_bfloat16_raw{static_cast<u16>(b.x)},
                                 __nv_bfloat16_raw{static_cast<u16>(b.y)}}),
            text_kernel::swiglu({__nv_bfloat16_raw{static_cast<u16>(b.x >> 16)},
                                 __nv_bfloat16_raw{static_cast<u16>(b.y >> 16)}})};
}
struct ProjectionTile {
    int target, row_block;
};
template <int C, bool Halves, int Cap, int RR>
__device__ void store_gate_up(const float (&res)[RR], bf16* tile, ProjectionTile proj, int active,
                              const Fp8GateUpJob<Cap>& job, int warp) {
    constexpr int active_warps = Halves ? sc_warps : consumer_warps;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < active_warps * warp_size) {
        const int col = tid % tile_rows;
        const int half = Halves ? (tid / tile_rows) * RR : 0;
#pragma unroll
        for (int r = 0; r < RR; ++r)
            if (half + r < active)
                tile[((half + r) * tile_rows) + col] = __float2bfloat16_rn(res[r]);
    }
    cluster_sync();
    if (warp < active_warps) {
        const int row_base = proj.row_block * tile_rows;
        const int lane = tid % 32;
        for (int row = (warp * gate_cl) + proj.target; row < active;
             row += active_warps * gate_cl) {
            const auto* vals =
                tile + (static_cast<pd>(row) * tile_rows) + (static_cast<pd>(lane) * 4);
            const auto gate = load_cluster<uint2>(vals, 0);
            const auto up = load_cluster<uint2>(vals, 1);
            text_kernel::quantize_warp_pairs(
                {swiglu_pair({gate.x, up.x}), swiglu_pair({gate.y, up.y})},
                {proj.row_block, row_base + (lane * 4), lane}, job.quantized[row]);
        }
    }
    cluster_sync();
}
template <typename Job> __device__ ProjectionTile projection_tile(const Job& job) {
    const int rb = static_cast<int>(blockIdx.y);
    if constexpr (is_gate_up<Job>) {
        return {static_cast<int>(blockIdx.x), rb};
    } else {
        int t = 0;
        for (int i = 1; i < job.targets; ++i)
            if (rb >= job.first_block[i])
                t = i;
        return {t, rb - job.first_block[t]};
    }
}
template <bool Halves, bool Pm10, bool Pm40, int C>
__host__ __device__ constexpr int result_rows() {
    if constexpr (Halves)
        return C / 2;
    if constexpr (Pm10)
        return M10;
    if constexpr (Pm40)
        return M40;
    return C;
}
template <bool Halves, int Slots>
__device__ __forceinline__ void init_decode_pipe(DecodePipeline<Slots>& pipe) {
    if constexpr (Halves) {
        for (int s = 0; s < Slots; ++s) {
            init_barrier(&pipe.copy_ready[s], 1);
            init_barrier(&pipe.accum_ready[s], 1);
            init_barrier(&pipe.accum_empty[s], sc_warps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    } else {
        init_pipeline<true>(pipe);
    }
}
struct DecodeStoreState {
    int splits;
    int rbase;
    int arow;
    int active;
    int warp;
};
template <int C, bool Fix, typename Job, int RR>
__device__ __forceinline__ void finish_decode_store(const float (&res)[RR], unsigned char* tiles,
                                                    DecodeStoreState st, ProjectionTile proj,
                                                    const Job& job) {
    constexpr bool gup = is_gate_up<Job>;
    constexpr bool pm10 = std::is_same_v<Job, Fp8RowJob<M10>>;
    constexpr bool pm40 = C == m40_cols && (std::is_same_v<Job, Fp8RowJob<M40>> ||
                                            std::is_same_v<Job, Fp8GateUpJob<M40>>);
    constexpr bool compact = C == 80 || C == 160;
    constexpr bool halves = split_consumers<Job>;
    const int tgt = proj.target;
    if constexpr (gup)
        store_gate_up<C, halves>(res, reinterpret_cast<bf16*>(tiles), proj, st.active, job,
                                 st.warp);
    else if constexpr (halves)
        store_halves(res, reinterpret_cast<float*>(tiles), st.splits, st.rbase, st.active,
                     job.out_width[tgt], job.lanes[tgt]);
    else if constexpr (compact || pm10 || pm40 || Fix)
        store_compact<Fix>(res, reinterpret_cast<float*>(tiles), st.splits, st.rbase, st.active,
                           job.out_width[tgt], job.lanes[tgt]);
    else if constexpr (!std::is_same_v<Job, Fp8Job>)
        store_result(res, reinterpret_cast<float*>(tiles), st.splits, st.active, st.rbase,
                     job.out_width[tgt], job.lanes[tgt].output);
    else
        store_result(res, reinterpret_cast<float*>(tiles), st.splits, st.active, st.rbase,
                     job.out_width[tgt], st.arow, job.output[tgt]);
}
template <int C, int Slots, bool Fix, typename Job>
__device__ __forceinline__ void decode_rows(const Job& job, unsigned char* tiles,
                                            DecodePipeline<Slots>& pipe) {
    constexpr bool gup = is_gate_up<Job>;
    constexpr bool pm10 = std::is_same_v<Job, Fp8RowJob<M10>>;
    constexpr bool pm40 = C == m40_cols && (std::is_same_v<Job, Fp8RowJob<M40>> ||
                                            std::is_same_v<Job, Fp8GateUpJob<M40>>);
    constexpr bool halves = split_consumers<Job>;
    constexpr int mma = halves ? sc_warps : mma_warp;
    constexpr int sw = mma * warp_size;
    const int splits = gup ? 1 : static_cast<int>(gridDim.x);
    const int split = gup ? 0 : static_cast<int>(blockIdx.x);
    const int first = split * job.groups / splits;
    const int count = (split + 1) * job.groups / splits - first;
    const int arow = static_cast<int>(blockIdx.z) * C;
    const int active = gup ? job.rows : min(C, job.rows - arow);
    const int warp = static_cast<int>(threadIdx.x) / warp_size;
    const auto proj = projection_tile(job);
    const auto [tgt, rb] = proj;
    const int rbase = rb * tile_rows;
    auto* scales = reinterpret_cast<float*>(tiles + Slots * stage_bytes<C>);
    auto* wscales = scales + (static_cast<pd>(count) * C);
    if (threadIdx.x == 0)
        init_decode_pipe<halves>(pipe);
    if (warp == mma)
        allocate_tmem(&pipe.tmem, tmem_columns<C, Slots>);
    __syncthreads();
    const unsigned sh = shared_address(tiles);
    constexpr int rr = result_rows<halves, pm10, pm40, C>();
    float res[rr] = {};
    if (warp < mma) {
        const auto* src = job.weight_scales[tgt] + (static_cast<sz>(rb) * job.groups);
        for (int i = static_cast<int>(threadIdx.x); i < count; i += sw)
            wscales[i] = __bfloat162float(src[first + i]);
        wait_dependencies();
        load_scales<C, sw>(job, scales, {arow, first, count, active});
        consume<C, halves>(pipe, count, scales, wscales, active, res);
    } else if (warp == mma && threadIdx.x % warp_size == 0) {
        multiply<fp8_instruction<C>, true, C>(sh, pipe, count);
    } else if (warp == mma + 1 && threadIdx.x % warp_size == 0) {
        produce<G, C, true>(pipe, sh, {&job.weight[tgt], &job.activation},
                            {rbase, arow, first, count});
    }
    wait_dependencies();
    __syncthreads();
    if (warp == mma)
        free_tmem(&pipe.tmem, tmem_columns<C, Slots>);
    finish_decode_store<C, Fix>(res, tiles, {splits, rbase, arow, active, warp}, proj, job);
}
template <int C, int Slots = stages, typename Job = Fp8Job>
__global__ __launch_bounds__((split_consumers<Job> ? sc_threads : threads),
                             1) void fp8_decode(const __grid_constant__ Job job) {
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ DecodePipeline<Slots> pipe;
    decode_rows<C, Slots, false>(job, tiles, pipe);
}
template <int C, typename Job>
__global__ __launch_bounds__(threads,
                             1) void fp8_decode_three_splits(const __grid_constant__ Job job) {
    alignas(1024) extern __shared__ unsigned char split_tiles[];
    __shared__ DecodePipeline<stages> pipe;
    decode_rows<C, stages, true>(job, split_tiles, pipe);
}
OptErr encode_job(const LaunchTarget& tgt, const TextFp8DecodeTarget* tgts, int nt,
                  TextFp8ActivationView in, int iw, int rows, int cols, Fp8Job& job, int& blocks) {
    job.targets = nt;
    job.groups = iw / G;
    job.rows = rows;
    job.act_scales = in.scales;
    auto enc = encode_map(tgt, job.activation, in.values, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, rows,
                          iw, cols);
    for (int i = 0; i < nt && enc == CUDA_SUCCESS; ++i) {
        const auto& p = tgts[i];
        job.first_block[i] = blocks;
        enc = encode_map(tgt, job.weight[i], p.weight, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1,
                         p.out_width, iw, tile_rows);
        job.weight_scales[i] = p.weight_scales;
        job.output[i] = p.output;
        job.out_width[i] = p.out_width;
        blocks += text_fp8_group_count(p.out_width);
    }
    if (enc == CUDA_SUCCESS)
        return cudaSuccess;
    return enc == CUDA_ERROR_NOT_SUPPORTED ? OptErr{} : OptErr{cudaErrorInvalidValue};
}
bool supported_targets(const TextFp8DecodeTarget* tgts, int n, int iw, TextFp8ActivationView in) {
    return n >= 1 && n <= MT && iw % G == 0 && aligned16(in.values) &&
           std::all_of(tgts, tgts + n, [](const auto& t) { return aligned16(t.weight); });
}
bool gate_up_shape(const TextFp8DecodeTarget* tgts, int n, int iw, int w) {
    return n == 2 && iw == H && tgts[0].out_width == w && tgts[1].out_width == w;
}
CuErr plan_fp8_splits(const LaunchTarget& tgt, int blocks, int groups, SplitPlan& plan,
                      const void* k = fptr(fp8_decode<tile_cols>),
                      int fx = stages * stage_bytes<tile_cols>, int pb = scale_bytes<tile_cols>,
                      int cta_threads = threads) {
    return plan_splits(k, tgt, blocks, groups, fx, pb, plan, cta_threads);
}
struct RowLaunchContext {
    const LaunchTarget* tgt;
    const TextFp8DecodeTarget* projs;
    const TextFp8Projection* rows;
    TextFp8ActivationView in;
    CuSt st;
    int nt, iw, count;
};
template <int C, int Slots, int Cap, typename Job = Fp8RowJob<Cap>>
OptErr launch_rows(const RowLaunchContext& c) {
    static_assert(Cap <= C);
    if (c.count > Cap || c.nt > MT)
        return std::nullopt;
    Job job{};
    int blocks = 0;
    if (auto e = encode_job(*c.tgt, c.projs, c.nt, c.in, c.iw, c.count, C, job, blocks);
        !e || *e != cudaSuccess)
        return e;
    for (int r = 0; r < c.count; ++r) {
        job.scales[r] = c.rows[r].input.scales;
        for (int i = 0; i < c.nt; ++i)
            job.lanes[i].output[r] = c.rows[(i * c.count) + r].output;
    }
    const auto* k = fptr(fp8_decode<C, Slots, Job>);
    constexpr int cta_threads = split_consumers<Job> ? sc_threads : threads;
    SplitPlan plan{};
    if (const auto s = plan_fp8_splits(*c.tgt, blocks, job.groups, plan, k, Slots * stage_bytes<C>,
                                       scale_bytes<C>, cta_threads);
        s != cudaSuccess)
        return s;
    if (plan.splits == 0)
        return std::nullopt;
    if constexpr (Slots == stages && C == m10_cols && (Cap == M10 || Cap == 16) &&
                  std::is_same_v<Job, Fp8RowJob<Cap>>)
        if (c.count == (Cap == M10 ? M10 : 15) && plan.splits == three_sp && c.nt == 1 &&
            c.projs[0].out_width == H && (c.iw == OW || c.iw == IW))
            k = fptr(fp8_decode_three_splits<C, Job>);
    int limit = 0;
    if (const auto s = configure(k, c.tgt->device, limit); s != cudaSuccess)
        return s;
    const int sc = Slots * stage_bytes<C> + ((job.groups - 1) / plan.splits + 1) * scale_bytes<C>;
    const int sh =
        std::max(sc, plan.splits > 1 ? C * tile_rows * static_cast<int>(sizeof(float)) : 0);
    if (sh > limit)
        return std::nullopt;
    void* args[] = {&job};
    return launch_split(k, dim3(plan.splits, blocks, 1), sh, args, c.st, plan.splits, cta_threads);
}
OptErr compact_status(OptErr st) {
    const auto rec = cudaGetLastError();
    return ((!st || *st == cudaSuccess) && rec != cudaSuccess) ? rec : st;
}
OptErr launch_wide_rows(const RowLaunchContext& c) {
    if (c.count > M80)
        return compact_status(launch_rows<M160, 3, M160, Fp8SplitConsumerJob<M160>>(c));
    if (c.count > M40)
        return compact_status(launch_rows<M80, 4, M80, Fp8SplitConsumerJob<M80>>(c));
    if (gate_up_shape(c.projs, c.nt, c.iw, IW))
        return launch_rows<64, mlp_slots, M40>(c);
    if (!gate_up_shape(c.projs, c.nt, c.iw, LIW)) {
        if (const auto p = cudaGetLastError(); p != cudaSuccess)
            return p;
        if (auto pk = compact_status(launch_rows<m40_cols, 4, M40>(c)))
            return pk;
    }
    return launch_rows<64, stages, M40>(c);
}
OptErr launch_narrow_rows(const RowLaunchContext& c) {
    if (gate_up_shape(c.projs, c.nt, c.iw, IW)) {
        OptErr p;
        if (c.count == text_fp8_max_batch)
            p = launch_rows<ST, mlp_slots, text_fp8_max_batch>(c);
        else if (c.count == M10)
            p = launch_rows<m10_cols, mlp_slots, M10>(c);
        else if (c.count == 15)
            p = launch_rows<16, mlp_slots, 16>(c);
        if (p)
            return p;
    }
    const bool short_k = c.nt == 1 && c.projs[0].out_width == H && c.iw <= 4096;
    if (c.count <= text_fp8_max_batch)
        return short_k ? launch_rows<ST, mlp_slots, text_fp8_max_batch>(c)
                       : launch_rows<ST, stages, text_fp8_max_batch>(c);
    if (c.count <= ST)
        return short_k ? launch_rows<ST, mlp_slots, ST>(c) : launch_rows<ST, stages, ST>(c);
    if (c.count == M10 && !gate_up_shape(c.projs, c.nt, c.iw, LIW) &&
        std::all_of(c.projs, c.projs + c.nt,
                    [](const auto& p) { return p.out_width > 0 && p.out_width % G == 0; })) {
        if (auto p = short_k ? launch_rows<m10_cols, mlp_slots, M10>(c)
                             : launch_rows<m10_cols, stages, M10>(c))
            return p;
    }
    if (c.count <= 16)
        return short_k ? launch_rows<16, mlp_slots, 16>(c) : launch_rows<16, stages, 16>(c);
    const bool mlp = c.count <= 32 && (short_k || gate_up_shape(c.projs, c.nt, c.iw, LIW) ||
                                       gate_up_shape(c.projs, c.nt, c.iw, IW));
    return mlp ? launch_rows<32, mlp_slots, MAXR>(c) : launch_rows<32, stages, MAXR>(c);
}
const void* select_decode_kernel(int cols, bool sp) {
    if (sp)
        return cols == 16 ? fptr(fp8_decode<16, mlp_slots>) : fptr(fp8_decode<32, mlp_slots>);
    if (cols == ST)
        return fptr(fp8_decode<ST>);
    if (cols == 16)
        return fptr(fp8_decode<16>);
    return cols == 32 ? fptr(fp8_decode<32>) : fptr(fp8_decode<tile_cols>);
}
template <int C, int Slots, int Cap>
OptErr launch_gate_up(const LaunchTarget& tgt, const TextFp8DecodeTarget (&tgts)[2], int iw,
                      TargetFp8GateActivations act, int count, CuSt st) {
    const auto& [ins, q] = act;
    const TextFp8ActivationView in{ins[0].values, nullptr};
    Fp8GateUpJob<Cap> job{};
    for (int r = 0; r < count; ++r) {
        const auto& a = ins[r];
        if (a.values != in.values + (static_cast<pd>(r) * iw) || (a.scales == nullptr) ||
            (q[r].values == nullptr) || (q[r].scales == nullptr) || !aligned16(q[r].values))
            return std::nullopt;
        job.scales[r] = a.scales;
        job.quantized[r] = q[r];
    }
    const int tiles = tgts[0].out_width / tile_rows;
    constexpr int groups = H / G;
    constexpr int cta_threads = split_consumers<Fp8GateUpJob<Cap>> ? sc_threads : threads;
    const auto* k = fptr(fp8_decode<C, Slots, Fp8GateUpJob<Cap>>);
    constexpr int shared = (Slots * stage_bytes<C>)+(groups * scale_bytes<C>);
    if (const auto sup = prepare_gate_cluster(k, tgt, {tiles, shared}, cta_threads);
        !sup || *sup != cudaSuccess)
        return sup;
    int blocks = 0;
    if (auto e = encode_job(tgt, tgts, 2, in, iw, count, C, job, blocks); !e || *e != cudaSuccess)
        return e;
    void* args[] = {&job};
    return launch_split(k, dim3(gate_cl, tiles, 1), shared, args, st, gate_cl, cta_threads);
}
}
OptErr try_text_fp8_decode_sm100_rows(const TextFp8DecodeTarget* projs, int nt,
                                      const std::uint8_t* pv, int iw, const TextFp8Projection* rows,
                                      int count, CuSt st) {
    const bool compact = count > M40;
    if (compact)
        if (const auto p = cudaGetLastError(); p != cudaSuccess)
            return p;
    const TextFp8ActivationView in{pv, nullptr};
    if (count < 2 || (count > MAXR && !target_fp8_wide_rows(count)) ||
        !supported_targets(projs, nt, iw, in))
        return std::nullopt;
    LaunchTarget tgt{};
    if (auto prep = prepare_launch(st, tgt); !prep || *prep != cudaSuccess) {
        if (!compact)
            return prep;
        const auto s = compact_status(prep);
        return !prep && s == cudaErrorNotSupported ? std::nullopt : s;
    }
    const RowLaunchContext ctx{&tgt, projs, rows, in, st, nt, iw, count};
    return count > MAXR ? launch_wide_rows(ctx) : launch_narrow_rows(ctx);
}
OptErr try_target_fp8_gate_up(const TextFp8DecodeTarget (&tgts)[2], int iw,
                              TargetFp8GateActivations act, int count, CuSt st) {
    const auto& [ins, q] = act;
    if (count < 1 || count > M80 || ins == nullptr || q == nullptr)
        return std::nullopt;
    const TextFp8ActivationView in{ins[0].values, nullptr};
    if ((!gate_up_shape(tgts, 2, iw, LIW) && !gate_up_shape(tgts, 2, iw, IW)) ||
        (in.values == nullptr) || !supported_targets(tgts, 2, iw, in) ||
        (tgts[0].weight == nullptr) || (tgts[0].weight_scales == nullptr) ||
        (tgts[1].weight == nullptr) || (tgts[1].weight_scales == nullptr))
        return std::nullopt;
    LaunchTarget tgt{};
    if (auto ready = prepare_launch(st, tgt); !ready || *ready != cudaSuccess)
        return ready;
    if (count <= m10_cols)
        return launch_gate_up<m10_cols, stages, m10_cols>(tgt, tgts, iw, act, count, st);
    if (count <= M40)
        return launch_gate_up<m40_cols, mlp_slots, M40>(tgt, tgts, iw, act, count, st);
    return launch_gate_up<M80, mlp_slots, M80>(tgt, tgts, iw, act, count, st);
}
OptErr try_text_fp8_decode_sm100(const TextFp8DecodeTarget* tgts, int cnt, TextFp8ActivationView in,
                                 int iw, int rows, CuSt st) {
    if (!supported_targets(tgts, cnt, iw, in))
        return std::nullopt;
    LaunchTarget tgt{};
    if (auto prep = prepare_launch(st, tgt); !prep || *prep != cudaSuccess)
        return prep;
    int cols = tile_cols;
    if (rows <= ST)
        cols = ST;
    else if (rows <= 16)
        cols = 16;
    else if (rows <= 32)
        cols = 32;
    Fp8Job job{};
    int blocks = 0;
    if (auto e = encode_job(tgt, tgts, cnt, in, iw, rows, cols, job, blocks);
        !e || *e != cudaSuccess)
        return e;
    SplitPlan plan{};
    if (const auto s = plan_fp8_splits(tgt, blocks, job.groups, plan); s != cudaSuccess)
        return s;
    if (plan.splits == 0)
        return std::nullopt;
    const bool sp = rows >= 16 && rows <= 32 &&
                    (gate_up_shape(tgts, cnt, iw, LIW) || gate_up_shape(tgts, cnt, iw, IW));
    const void* k = select_decode_kernel(cols, sp);
    if (int limit = 0; k != fptr(fp8_decode<tile_cols>))
        if (const auto s = configure(k, tgt.device, limit); s != cudaSuccess)
            return s;
    const int slots = sp ? mlp_slots : stages;
    const int sh =
        (slots * (weight_bytes + (cols * 128))) +
        ((((job.groups - 1) / plan.splits) + 1) * (cols + 1) * static_cast<int>(sizeof(float)));
    void* args[] = {&job};
    return launch_split(k, dim3(plan.splits, blocks, ((rows - 1) / cols) + 1), sh, args, st,
                        plan.splits);
}
}
