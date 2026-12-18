#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
namespace sglang::deepseek_v41::detail {
namespace {
using Cluster = cooperative_groups::cluster_group;
constexpr int32_t width = 16384;
constexpr int32_t heads = 32;
constexpr int32_t candidates = 2048;
constexpr int32_t threads = 256;
constexpr int32_t subpage_rows = 64;
constexpr int32_t val_bytes = 64;
constexpr int32_t subpage_bytes = subpage_rows * 68;
constexpr int32_t packed_words = index_width / 8;
constexpr size_t alignment = 256;
constexpr int32_t sel_blocks = 4;
constexpr int32_t sel_warps = threads / 32;
constexpr int32_t sel_items = (width / sel_blocks) / (sel_warps * 32);
constexpr int32_t sel_shards = 4;
constexpr int32_t sel_top = 512;
constexpr uint32_t full_warp = 0xffffffffU;
constexpr int32_t res_threads = 288;
constexpr int32_t res_k_tile = 128;
constexpr int32_t res_k_blocks = res_k_tile / candidate_block_width;
constexpr int32_t res_k_stages = 5;
constexpr int32_t res_t_stages = 3;
constexpr int32_t res_tmem_cols = 128;
struct DeviceInfo {
    bool sm100;
    int32_t sms;
    int32_t max_shared;
    bool cluster;
};
DeviceInfo query_device() {
    CUcontext ctx = nullptr;
    CUdevice dev = 0;
    int32_t major = 0;
    int32_t minor = 0;
    int32_t sms = 0;
    int32_t shared = 0;
    int32_t cluster = 0;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr ||
        cuCtxGetDevice(&dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) !=
            CUDA_SUCCESS ||
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) !=
            CUDA_SUCCESS ||
        cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev) !=
            CUDA_SUCCESS ||
        cuDeviceGetAttribute(&cluster, CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH, dev) != CUDA_SUCCESS) {
        return {};
    }
    return {major == 10 && minor == 0 && sms > 0, sms, shared, cluster != 0};
}
DeviceInfo cached_device() {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return {};
    thread_local CUcontext cached = nullptr;
    thread_local DeviceInfo info{};
    if (ctx != cached) {
        info = query_device();
        cached = ctx;
    }
    return info;
}
template <auto Kernel> cudaError_t ensure_smem(int32_t bytes) {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return cudaErrorInvalidDevice;
    thread_local CUcontext configured = nullptr;
    if (ctx != configured) {
        if (const auto st =
                cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            st != cudaSuccess)
            return st;
        configured = ctx;
    }
    return cudaSuccess;
}
struct Stage {
    int32_t id;
    uint32_t ph;
};
template <int32_t N> __device__ __forceinline__ Stage stage_of(int32_t step) {
    return {step % N, static_cast<uint32_t>(step / N) & 1U};
}
__device__ __forceinline__ uint32_t smem_ptr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ bool elect_one() {
    uint32_t pred = 0;
    asm volatile("{.reg .pred p; elect.sync _|p, 0xffffffff; @p mov.b32 %0, 1;}" : "+r"(pred));
    return pred != 0;
}
__device__ __forceinline__ void bar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_ptr(bar)), "r"(count)
                 : "memory");
}
template <int32_t N> __device__ __forceinline__ void init_bars(uint64_t (&b)[N], uint32_t count) {
    for (int32_t s = 0; s < N; ++s)
        bar_init(&b[s], count);
}
__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_ptr(bar))
                 : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile("{.reg .pred r; W: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r, [%0], "
                 "%1; @!r bra.uni W;}" ::"r"(smem_ptr(bar)),
                 "r"(phase)
                 : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_ptr(bar))
                 : "memory");
}
__device__ __forceinline__ uint32_t swizzled_word(uint32_t row, uint32_t word) {
    return word ^ (((row >> 1U) & 3U) * 4U);
}
__device__ __forceinline__ uint32_t swizzled_chunk(uint32_t row, uint32_t chunk) {
    return chunk ^ ((row >> 1U) & 3U);
}
__device__ __forceinline__ uint64_t matrix_desc(const void* addr) {
    constexpr uint64_t base = (4ULL << 61) | (1ULL << 46) | (32ULL << 32) | (1ULL << 16);
    return base | (__cvta_generic_to_shared(addr) >> 4);
}
__device__ __forceinline__ void copy_scales(uint32_t dst, const void* src) {
    const uint64_t desc = (1ULL << 46) | (8ULL << 32) | (__cvta_generic_to_shared(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(desc)
                 : "memory");
}
__device__ __forceinline__ void issue_mxf4_mma(uint32_t tmem_dst, const void* a_smem,
                                               const void* b_smem, uint32_t sa, uint32_t sb) {
    constexpr uint32_t desc =
        (1U << 27) | (1U << 23) | (1U << 10) | (1U << 7) | ((heads / 8U) << 17);
    const auto* a = static_cast<const uint8_t*>(a_smem);
    const auto* b = static_cast<const uint8_t*>(b_smem);
#pragma unroll
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t instr = desc | (part << 30) | (part << 5);
        const auto off = static_cast<size_t>(part) * 32U;
        asm volatile("{ .reg .pred acc;\n"
                     "setp.ne.u32 acc, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X "
                     "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(tmem_dst),
                     "l"(matrix_desc(a + off)), "l"(matrix_desc(b + off)), "r"(instr), "r"(sa),
                     "r"(sb), "r"(part)
                     : "memory");
    }
}
__device__ __forceinline__ void commit_bar(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(smem_ptr(bar))
                 : "memory");
}
__device__ __forceinline__ void transpose_sf_kv(uint32_t* sf, int32_t lane) {
    uint32_t vals[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
        vals[i] = sf[(i * 32) + lane];
    __syncwarp();
    reinterpret_cast<uint4*>(sf)[lane] = make_uint4(vals[0], vals[1], vals[2], vals[3]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
}
struct Work {
    uint32_t* lengths;
    __nv_bfloat16* scores;
};
size_t align_up(size_t n) {
    return (n + alignment - 1) & ~(alignment - 1);
}
Work work_at(const float* scores, int32_t rows) {
    const uintptr_t aligned = align_up(reinterpret_cast<uintptr_t>(scores));
    const size_t len_bytes = align_up(static_cast<size_t>(rows) * sizeof(uint32_t));
    return {
        reinterpret_cast<uint32_t*>(aligned),
        reinterpret_cast<__nv_bfloat16*>(aligned + len_bytes),
    };
}
struct RowSlice {
    int32_t row;
    int32_t k0;
    int32_t k_end;
    int32_t valid_blocks;
};
struct BlockAddrs {
    uintptr_t val;
    uintptr_t sc;
};
struct alignas(1024) RestrictedSmem {
    uint4 kv[res_k_stages][res_k_tile][4];
    uint32_t q[heads][packed_words];
    uint32_t sf_kv[res_k_stages][res_k_tile];
    uint32_t sf_q[32][4];
    __nv_bfloat162 weights[heads / 2];
    uint64_t kv_full[res_k_stages];
    uint64_t kv_empty[res_k_stages];
    uint64_t tmem_full[res_t_stages];
    uint64_t tmem_empty[res_t_stages];
    uint8_t kv_valid[res_k_stages][4];
    uint32_t tmem_valid[res_t_stages];
    uint32_t tmem_base;
    int32_t valid_blocks;
    cub::BlockReduce<int32_t, res_threads>::TempStorage reduce;
};
__device__ void load_restricted_row(RestrictedSmem& smem, const uint32_t* queries,
                                    const __nv_bfloat16* weights, IndexPlan plan, Work work,
                                    int32_t row, bool write_length) {
    const auto tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t idx = tid; idx < heads * packed_words; idx += res_threads) {
        const auto h = static_cast<uint32_t>(idx / packed_words);
        const auto w = static_cast<uint32_t>(idx % packed_words);
        const int64_t rec = (static_cast<int64_t>(row) * heads) + h;
        smem.q[h][swizzled_word(h, w)] = queries[(rec * (packed_words + 1)) + w];
    }
    if (tid < 128) {
        const int32_t r = tid % 32;
        const int32_t c = tid / 32;
        const int64_t rec = (static_cast<int64_t>(row) * heads) + r;
        smem.sf_q[r][c] = c == 0 ? queries[(rec * (packed_words + 1)) + packed_words] : 0U;
    }
    if (tid < heads / 2) {
        const auto* wp =
            reinterpret_cast<const __nv_bfloat162*>(weights + (static_cast<int64_t>(row) * heads));
        smem.weights[tid] = __hmul2(wp[tid], __float2bfloat162_rn(1.0F / 64.0F));
    }
    const QuerySpan span = plan.spans[row];
    const auto* roster = plan.candidates + (static_cast<int64_t>(row) * candidates);
    const int32_t vis = max(0, span.global_visible);
    int32_t count = min(candidates, (vis + candidate_block_width - 1) / candidate_block_width);
    for (int32_t i = tid; i < count; i += res_threads) {
        if (roster[i] < 0 || static_cast<int64_t>(roster[i]) * candidate_block_width >= vis)
            count = i;
    }
    count = cub::BlockReduce<int32_t, res_threads>(smem.reduce).Reduce(count, cuda::minimum<>());
    if (tid == 0) {
        smem.valid_blocks = count;
        if (write_length)
            work.lengths[row] = static_cast<uint32_t>(count * candidate_block_width);
        init_bars(smem.kv_full, 132);
        init_bars(smem.kv_empty, 1);
        init_bars(smem.tmem_full, 2);
        init_bars(smem.tmem_empty, 128);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        cuda::ptx::tcgen05_fence_after_thread_sync();
        copy_scales(smem.tmem_base + (res_t_stages * heads), smem.sf_q);
        cuda::ptx::tcgen05_fence_before_thread_sync();
    }
    __syncthreads();
}
__device__ __forceinline__ BlockAddrs resolve_block(IndexPlan plan, const int32_t* roster,
                                                    RowSlice rs, int32_t b_idx) {
    if (b_idx >= rs.valid_blocks)
        return {0, 0};
    const int32_t blk_per_page = plan.page_rows / candidate_block_width;
    const int32_t sp_per_page = plan.page_rows / subpage_rows;
    const int32_t blk = roster[b_idx];
    const int32_t page = plan.pages[plan.spans[rs.row].page_offset + (blk / blk_per_page)];
    if (page < 0 || page >= plan.physical_page_count)
        return {0, 0};
    const int32_t blk_in_page = blk % blk_per_page;
    const int64_t sp = (static_cast<int64_t>(page) * sp_per_page) + (blk_in_page / 8);
    const ptrdiff_t row_in_sp = static_cast<ptrdiff_t>(blk_in_page % 8) * candidate_block_width;
    const uint8_t* sp_base = plan.keys + (sp * subpage_bytes);
    return {
        reinterpret_cast<uintptr_t>(sp_base + (row_in_sp * val_bytes)),
        reinterpret_cast<uintptr_t>(sp_base + (ptrdiff_t{subpage_rows} * val_bytes) +
                                    (row_in_sp * static_cast<ptrdiff_t>(sizeof(uint32_t)))),
    };
}
__device__ __forceinline__ void cp_async_16(void* dst, uintptr_t base, uintptr_t offset,
                                            const uint8_t* fallback) {
    const int32_t bytes = base != 0 ? 16 : 0;
    const void* src = base != 0 ? reinterpret_cast<const void*>(base + offset) : fallback;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_ptr(dst)), "l"(src),
                 "r"(bytes)
                 : "memory");
}
__device__ void restricted_copy_loop(RestrictedSmem& smem, IndexPlan plan, RowSlice rs) {
    const auto cw = static_cast<int32_t>(threadIdx.x / 32) - 4;
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const int32_t tok_in_blk = lane / 4;
    const auto chunk = static_cast<uint32_t>(lane % 4);
    const auto* roster = plan.candidates + (static_cast<int64_t>(rs.row) * candidates);
    int32_t step = 0;
    for (int32_t kt = rs.k0; kt < rs.k_end; ++kt, ++step) {
        const auto [st, ph] = stage_of<res_k_stages>(step);
        bar_wait(&smem.kv_empty[st], ph ^ 1U);
        BlockAddrs addr{0, 0};
        if (lane < 4) {
            const int32_t b_idx = (kt * res_k_blocks) + (cw * 4) + lane;
            addr = resolve_block(plan, roster, rs, b_idx);
        }
        const uint32_t mask = __ballot_sync(full_warp, static_cast<int>(addr.val != 0));
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const uintptr_t vp = __shfl_sync(full_warp, addr.val, i);
            const int32_t dst_row = (((cw * 4) + i) * candidate_block_width) + tok_in_blk;
            uint4* dst =
                &smem.kv[st][dst_row][swizzled_chunk(static_cast<uint32_t>(dst_row), chunk)];
            cp_async_16(dst, vp, static_cast<uintptr_t>(lane) * 16U, plan.keys);
        }
        const uintptr_t sp_ptr = __shfl_sync(full_warp, addr.sc, lane / 2);
        if (lane < 8) {
            cp_async_16(&smem.sf_kv[st][(cw * 32) + (lane * 4)], sp_ptr,
                        static_cast<uintptr_t>(lane % 2) * 16U, plan.keys);
        }
        if (lane == 0) {
            smem.kv_valid[st][cw] = static_cast<uint8_t>(mask);
            bar_arrive(&smem.kv_full[st]);
        }
        cp_async_arrive(&smem.kv_full[st]);
    }
}
__device__ void restricted_umma_loop(RestrictedSmem& smem, RowSlice rs) {
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const uint32_t tmem_base = smem.tmem_base;
    const uint32_t sf_q_col = tmem_base + (res_t_stages * heads);
    const uint32_t sf_kv_base = sf_q_col + 4U;
    int32_t step = 0;
    for (int32_t kt = rs.k0; kt < rs.k_end; ++kt, ++step) {
        const auto [ks, kp] = stage_of<res_k_stages>(step);
        const auto [ts, tp] = stage_of<res_t_stages>(step);
        bar_wait(&smem.kv_full[ks], kp);
        transpose_sf_kv(smem.sf_kv[ks], lane);
        if (elect_one()) {
            bar_wait(&smem.tmem_empty[ts], tp ^ 1U);
            cuda::ptx::tcgen05_fence_after_thread_sync();
            smem.tmem_valid[ts] = static_cast<uint32_t>(smem.kv_valid[ks][0]) |
                                  (static_cast<uint32_t>(smem.kv_valid[ks][1]) << 4U) |
                                  (static_cast<uint32_t>(smem.kv_valid[ks][2]) << 8U) |
                                  (static_cast<uint32_t>(smem.kv_valid[ks][3]) << 12U);
            bar_arrive(&smem.tmem_full[ts]);
            const uint32_t sf_kv_col = sf_kv_base + (static_cast<uint32_t>(ks) * 4U);
            copy_scales(sf_kv_col, smem.sf_kv[ks]);
            issue_mxf4_mma(tmem_base + (static_cast<uint32_t>(ts) * heads), smem.kv[ks], smem.q,
                           sf_kv_col, sf_q_col);
            commit_bar(&smem.tmem_full[ts]);
            commit_bar(&smem.kv_empty[ks]);
        }
    }
}
__device__ void restricted_math_loop(RestrictedSmem& smem, Work work, RowSlice rs) {
    const auto tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t lane_base = smem.tmem_base + (static_cast<uint32_t>(tid / 32) << 21);
    const int32_t valid_tokens = rs.valid_blocks * candidate_block_width;
    __nv_bfloat162 wp[heads / 2];
#pragma unroll
    for (int32_t i = 0; i < heads / 2; ++i)
        wp[i] = smem.weights[i];
    auto* out_row = work.scores + (static_cast<int64_t>(rs.row) * width);
    const uint32_t blk_bit = 1U << static_cast<uint32_t>(tid / candidate_block_width);
    int32_t step = 0;
    for (int32_t kt = rs.k0; kt < rs.k_end; ++kt, ++step) {
        const auto [ts, tp] = stage_of<res_t_stages>(step);
        bar_wait(&smem.tmem_full[ts], tp);
        cuda::ptx::tcgen05_fence_after_thread_sync();
        const uint32_t valid_mask = smem.tmem_valid[ts];
        unsigned dots[heads];
        cuda::ptx::tcgen05_ld_32x32b(dots, lane_base + (static_cast<uint32_t>(ts) * heads));
        cuda::ptx::tcgen05_wait_ld();
        cuda::ptx::tcgen05_fence_before_thread_sync();
        bar_arrive(&smem.tmem_empty[ts]);
        const int32_t pos = (kt * res_k_tile) + tid;
        if (pos >= valid_tokens)
            continue;
        __nv_bfloat16 score = __ushort_as_bfloat16(0xff80U);
        if ((valid_mask & blk_bit) != 0) {
            __nv_bfloat162 ev = __floats2bfloat162_rn(0.0F, 0.0F);
            __nv_bfloat162 od = __floats2bfloat162_rn(0.0F, 0.0F);
#pragma unroll
            for (int32_t h = 0; h < heads; h += 4) {
                ev = __hfma2(__floats2bfloat162_rn(fmaxf(__uint_as_float(dots[h]), 0.0F),
                                                   fmaxf(__uint_as_float(dots[h + 1]), 0.0F)),
                             wp[h / 2], ev);
                od = __hfma2(__floats2bfloat162_rn(fmaxf(__uint_as_float(dots[h + 2]), 0.0F),
                                                   fmaxf(__uint_as_float(dots[h + 3]), 0.0F)),
                             wp[(h / 2) + 1], od);
            }
            const auto sum = __hadd2_rn(ev, od);
            score = __hadd_rn(sum.x, sum.y);
        }
        out_row[pos] = score;
    }
}
__global__ __launch_bounds__(res_threads,
                             3) void sm100_restricted_mqa_kernel(const uint32_t* queries,
                                                                 const __nv_bfloat16* weights,
                                                                 IndexPlan plan, Work work) {
    extern __shared__ uint4 storage[];
    auto& smem = *reinterpret_cast<RestrictedSmem*>(storage);
    constexpr int32_t tiles_per_row = width / res_k_tile;
    const int32_t total_tiles = plan.rows * tiles_per_row;
    const auto cta = static_cast<int64_t>(blockIdx.x);
    const auto grid = static_cast<int64_t>(gridDim.x);
    const auto t_begin = static_cast<int32_t>((total_tiles * cta) / grid);
    const auto t_end = static_cast<int32_t>((total_tiles * (cta + 1)) / grid);
    if (t_begin >= t_end)
        return;
    const auto warp = static_cast<int32_t>(threadIdx.x / 32);
    if (warp == 0) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &smem.tmem_base, res_tmem_cols);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    for (int32_t row = t_begin / tiles_per_row; row <= (t_end - 1) / tiles_per_row; ++row) {
        const int32_t row_base = row * tiles_per_row;
        const int32_t k0 = max(t_begin, row_base) - row_base;
        const int32_t k1 = min(t_end, row_base + tiles_per_row) - row_base;
        load_restricted_row(smem, queries, weights, plan, work, row, k0 == 0);
        const int32_t valid_blocks = smem.valid_blocks;
        const int32_t k_end = min(k1, (valid_blocks + res_k_blocks - 1) / res_k_blocks);
        const RowSlice rs{row, k0, k_end, valid_blocks};
        if (k0 < k_end) {
            if (warp < 4)
                restricted_math_loop(smem, work, rs);
            else if (warp >= 4 && warp < 8)
                restricted_copy_loop(smem, plan, rs);
            else if (warp == 8)
                restricted_umma_loop(smem, rs);
        }
        __syncthreads();
    }
    if (warp == 0)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, smem.tmem_base, res_tmem_cols);
}
struct Cutoff {
    uint32_t key;
    int32_t ties;
};
struct EmitCounts {
    int32_t greater;
    int32_t ties;
};
struct SelectorStorage {
    int32_t shards[sel_shards][256];
    int32_t histogram[256];
    Cutoff cutoff;
    EmitCounts warp_counts[sel_warps];
    EmitCounts total;
};
__device__ uint32_t valid_score_key(__nv_bfloat16 value) {
    uint32_t bits = __bfloat16_as_ushort(value);
    const uint32_t mag = bits & 0x7fffU;
    if (mag > 0x7f80U || bits == 0xff80U)
        return 0;
    if (mag == 0)
        bits = 0;
    return bits ^ ((bits & 0x8000U) != 0 ? 0xffffU : 0x8000U);
}
__device__ void cluster_reduce_cutoff(SelectorStorage& shared, Cutoff cutoff, uint32_t dshift) {
    int32_t sum = 0;
    for (const auto& shard : shared.shards)
        sum += shard[threadIdx.x];
    shared.histogram[threadIdx.x] = sum;
    Cluster::sync();
    if (Cluster::block_rank() == 0) {
        for (int32_t b = 1; b < sel_blocks; ++b)
            sum += *Cluster::map_shared_rank(shared.histogram + threadIdx.x, b);
        shared.histogram[threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            int32_t bin = 255;
            int32_t rem = cutoff.ties;
            while (bin > 0 && shared.histogram[bin] < rem)
                rem -= shared.histogram[bin--];
            shared.cutoff = {cutoff.key | (static_cast<uint32_t>(bin) << dshift), rem};
        }
    }
    Cluster::sync();
}
__device__ Cutoff cluster_cutoff(SelectorStorage& shared, const uint32_t (&keys)[sel_items]) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = t / 32;
    const int32_t lane = t % 32;
    Cutoff cutoff{0, sel_top};
    for (int32_t shift = 8; shift >= 0; shift -= 8) {
        const auto dshift = static_cast<uint32_t>(shift);
        for (auto& shard : shared.shards)
            shard[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t mask = shift == 8 ? 0 : 0xff00U;
        auto* hist = shared.shards[warp % sel_shards];
#pragma unroll
        for (uint32_t key : keys) {
            const uint32_t bin =
                key != 0 && (key & mask) == cutoff.key ? (key >> dshift) & 255U : 256U;
            const uint32_t m = __match_any_sync(full_warp, bin);
            if (bin != 256U && lane == __ffs(static_cast<int32_t>(m)) - 1)
                atomicAdd(hist + bin, __popc(m));
        }
        __syncthreads();
        cluster_reduce_cutoff(shared, cutoff, dshift);
        cutoff = *Cluster::map_shared_rank(&shared.cutoff, 0);
    }
    return cutoff;
}
__global__ void __attribute__((cluster_dims(sel_blocks, 1, 1)))
select_restricted_cluster(IndexPlan plan, Work work) {
    __shared__ SelectorStorage shared;
    const auto block = static_cast<int32_t>(Cluster::block_rank());
    const auto row_id = static_cast<int64_t>(blockIdx.x / sel_blocks);
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = t / 32;
    const int32_t lane = t % 32;
    const auto* scores = work.scores + (row_id * width);
    const auto* cands = plan.candidates + (row_id * candidates);
    const auto count = static_cast<int32_t>(work.lengths[row_id]);
    const int32_t visible = plan.spans[row_id].global_visible;
    auto* out = plan.selected + (row_id * sel_top);
    if (block < sel_top / threads)
        out[(block * threads) + t] = -1;
    if (count <= 0 || visible <= 0)
        return;
    const int32_t vtail = visible % candidate_block_width;
    const int32_t tblock = visible / candidate_block_width;
    const int32_t first = (block * (width / sel_blocks)) + (warp * (sel_items * 32)) + lane;
    uint32_t keys[sel_items];
#pragma unroll
    for (int32_t i = 0; i < sel_items; ++i) {
        const int32_t pos = first + (i * 32);
        const bool ok = pos < count && (vtail == 0 || pos % candidate_block_width < vtail ||
                                        cands[pos / candidate_block_width] < tblock);
        keys[i] = ok ? valid_score_key(scores[pos]) : 0;
    }
    const Cutoff cutoff = cluster_cutoff(shared, keys);
    EmitCounts counts{};
#pragma unroll
    for (uint32_t key : keys) {
        counts.greater += __popc(__ballot_sync(full_warp, static_cast<int>(key > cutoff.key)));
        counts.ties +=
            __popc(__ballot_sync(full_warp, static_cast<int>(key != 0 && key == cutoff.key)));
    }
    if (lane == 0)
        shared.warp_counts[warp] = counts;
    __syncthreads();
    if (t == 0) {
        EmitCounts tot{};
        for (const auto& p : shared.warp_counts) {
            tot.greater += p.greater;
            tot.ties += p.ties;
        }
        shared.total = tot;
    }
    Cluster::sync();
    int32_t written = 0;
    int32_t ties = 0;
    for (int32_t b = 0; b < block; ++b) {
        const auto p = *Cluster::map_shared_rank(&shared.total, b);
        written += p.greater;
        ties += p.ties;
    }
    for (int32_t w = 0; w < warp; ++w) {
        written += shared.warp_counts[w].greater;
        ties += shared.warp_counts[w].ties;
    }
    written += min(ties, cutoff.ties);
    const uint32_t prev = (1U << static_cast<uint32_t>(lane)) - 1U;
    for (int32_t i = 0; i < sel_items && written < sel_top; ++i) {
        const uint32_t key = keys[i];
        const bool eq = key != 0 && key == cutoff.key;
        const uint32_t eq_lanes = __ballot_sync(full_warp, static_cast<int>(eq));
        const bool chosen =
            key > cutoff.key || (eq && ties + __popc(eq_lanes & prev) < cutoff.ties);
        const uint32_t sel = __ballot_sync(full_warp, static_cast<int>(chosen));
        if (chosen) {
            const int32_t pos = first + (i * 32);
            out[written + __popc(sel & prev)] = (cands[pos / 8] * 8) + (pos % 8);
        }
        ties += __popc(eq_lanes);
        written += __popc(sel);
    }
    Cluster::sync();
}
}
size_t restricted_index_workspace(int32_t rows) {
    const auto r = static_cast<size_t>(rows);
    return align_up(r * sizeof(uint32_t)) + align_up(r * width * sizeof(__nv_bfloat16)) +
           alignment - 1;
}
bool restricted_index_supported() {
    const DeviceInfo info = cached_device();
    return info.sm100 && info.cluster &&
           info.max_shared >= static_cast<int32_t>(sizeof(RestrictedSmem));
}
cudaError_t launch_restricted_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                                    cudaStream_t stream) {
    const DeviceInfo info = cached_device();
    if (!info.sm100)
        return cudaErrorInvalidDevice;
    const Work work = work_at(plan.scores, plan.rows);
    constexpr auto smem_bytes = static_cast<int32_t>(sizeof(RestrictedSmem));
    if (const auto st = ensure_smem<sm100_restricted_mqa_kernel>(smem_bytes); st != cudaSuccess)
        return st;
    sm100_restricted_mqa_kernel<<<info.sms * 3, res_threads, smem_bytes, stream>>>(
        reinterpret_cast<const uint32_t*>(queries), static_cast<const __nv_bfloat16*>(weights),
        plan, work);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    select_restricted_cluster<<<static_cast<uint32_t>(plan.rows) * sel_blocks, threads, 0,
                                stream>>>(plan, work);
    return cudaGetLastError();
}
}
