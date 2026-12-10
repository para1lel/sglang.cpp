#include "sglang/ops_deepseek_v41/detail/internal.h"
#include <cuda.h>
#include <cuda/std/bit>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/bfloat16.h>
#include <cutlass/fast_math.h>
#include <cutlass/float8.h>
#include <math_constants.h>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
namespace sglang::deepseek_v41 {
namespace {
using namespace cute;
using Bar = cutlass::arch::ClusterTransactionBarrier;
using Bf16 = cutlass::bfloat16_t;
using bf2 = __nv_bfloat162;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;
using cutlass::arch::fence_barrier_init;
using cutlass::arch::fence_view_async_shared;
using cutlass::arch::fence_view_async_tmem_load;
using cutlass::arch::fence_view_async_tmem_store;
using cutlass::arch::NamedBarrier;
using cutlass::arch::warpgroup_reg_alloc;
using cutlass::arch::warpgroup_reg_dealloc;
struct alignas(16) ClcResp {
    char opaque[16];
};
struct alignas(32) Words256 {
    u64 w[4];
};
template <u32 Lbo, u32 Sbo, u32 Sw> __device__ __forceinline__ u64 smem_desc(u32 a) {
    return (u64{(a & 0x3ffffU) >> 4U}) | (u64{Lbo >> 4U} << 16U) | (u64{Sbo >> 4U} << 32U) |
           (u64{1U} << 46U) | (u64{Sw} << 61U);
}
template <int N, UMMA::Major Mb> __device__ __forceinline__ u32 mma_idesc() {
    auto d = UMMA::make_instr_desc<Bf16, Bf16, float, 64, N, UMMA::Major::K, Mb>();
    return static_cast<u32>(UMMA::make_runtime_instr_desc<>(d) >> 32U);
}
__device__ __forceinline__ void tma_gather4(const void* d, Bar& b, void* dst, int col, int4 r,
                                            int64_t h) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::"
                 "complete_tx::bytes.cta_group::1.L2::cache_hint "
                 "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(cast_smem_ptr_to_uint(dst)),
                 "l"(d), "r"(col), "r"(r.x), "r"(r.y), "r"(r.z), "r"(r.w),
                 "r"(cast_smem_ptr_to_uint(&b)), "l"(h)
                 : "memory");
}
__device__ __forceinline__ int2 clc_query(ClcResp& resp) {
    int2 r{0, 0};
    asm volatile("{\n.reg .pred p;\n.reg .b128 v;\nld.acquire.cta.shared.b128 v, [%2];\n"
                 "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, v;\n"
                 "selp.u32 %0, 1, 0, p;\n"
                 "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, v;\n}"
                 : "=r"(r.x), "=r"(r.y)
                 : "r"(cast_smem_ptr_to_uint(&resp))
                 : "memory");
    return r;
}
__device__ __forceinline__ void umma_arrive(Bar& b) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
            cast_smem_ptr_to_uint(&b)));
}
template <bool Before> __device__ __forceinline__ void tcg_fence() {
    if constexpr (Before)
        asm volatile("tcgen05.fence::before_thread_sync;");
    else
        asm volatile("tcgen05.fence::after_thread_sync;");
}
template <int Op>
__device__ __forceinline__ float2 f2_op(float2 a, float2 b, float2 c = float2{0.0F, 0.0F}) {
    const auto x = cuda::std::bit_cast<u64>(a);
    const auto y = cuda::std::bit_cast<u64>(b);
    u64 r = 0;
    if constexpr (Op == 0)
        asm volatile("add.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
    else if constexpr (Op == 1)
        asm volatile("mul.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
    else
        asm volatile("fma.rn.f32x2 %0, %1, %2, %3;"
                     : "=l"(r)
                     : "l"(x), "l"(y), "l"(cuda::std::bit_cast<u64>(c)));
    return cuda::std::bit_cast<float2>(r);
}
__device__ __forceinline__ Words256 ld_g256(const void* p) {
    Words256 v{};
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.u64 {%0, %1, %2, %3}, [%4];"
        : "=l"(v.w[0]), "=l"(v.w[1]), "=l"(v.w[2]), "=l"(v.w[3])
        : "l"(p));
    return v;
}
__device__ __forceinline__ void st_s128(void* p, __int128_t v) {
    asm volatile("st.shared.b128 [%0], %1;" ::"r"(cast_smem_ptr_to_uint(p)), "q"(v));
}
template <int M, size_t... I>
__device__ __forceinline__ void tmem_rw(u32 col, void* p, [[maybe_unused]] index_sequence<I...> s) {
    if constexpr (M == 0)
        SM100_TMEM_LOAD_32dp32b32x::copy(col, (*static_cast<u32(*)[32]>(p))[I]...);
    else if constexpr (M == 1)
        SM100_TMEM_STORE_32dp32b32x::copy(static_cast<const u32*>(p)[I]..., col);
    else
        SM100_TMEM_STORE_32dp32b64x::copy(static_cast<const u32*>(p)[I]..., col);
}
template <int M> __device__ __forceinline__ void tmem_op(u32 col, void* p) {
    tmem_rw<M>(col, p, make_index_sequence<M == 2 ? 64 : 32>{});
}
constexpr u32 kHeads = 64, kDepth = 512, kBlockKeys = 64, kKvSlots = 3, kIdxSlots = 4;
constexpr u32 kScoreSlots = 2, kTileSize = 32, kRopeSize = 64, kGroupHeads = 8, kWinBlocks = 2;
constexpr u32 kCompKeys = 512, kRawGroupBytes = 2176, kQueryCol = 256;
constexpr u32 kScoreCol = 384, kElems = 32;
constexpr float kLog2E = 1.4426950408889634074F,
                kPrefillScaleLog2 = 0.04419417382415922F * 1.44269504F;
template <bool IsFp4> struct KvFmt {
    static constexpr bool kFp4 = IsFp4;
    static constexpr u32 kBytes = IsFp4 ? 256 : 512, kTile = IsFp4 ? 16 : 32,
                         kChunkElems = IsFp4 ? 32 : 16, kChunksRow = kBytes / 16,
                         kChunksLane = kChunksRow / 4, kRawStride = IsFp4 ? 304 : 528,
                         kTokenBytes = kBytes + (kDepth / kTile);
};
using SwaFmt = KvFmt<false>;
using GlobFmt = KvFmt<true>;
struct MlaParams {
    const Bf16* query;
    const i32 *indices, *extra_indices, *lengths;
    const SglangDeepSeekV41QuerySpanV1* spans;
    const float *sink, *rotary;
    uint8_t* output;
    u32* scales;
    float scale_log2;
    u32 kv_rows, top_k;
    i32 swa_stride_tok, glob_stride_tok;
    cutlass::FastDivmod dm_swa, dm_glob;
};
struct MlaTma {
    CUtensorMap primary, secondary;
};
struct SharedBase {
    alignas(1024) Bf16 kv[kKvSlots][kBlockKeys * kDepth];
    alignas(1024) Bf16 prob[kHeads * kBlockKeys];
    alignas(1024) float scores[4][32 * kElems];
    alignas(1024) u32 valid[kIdxSlots][2];
    alignas(16) float row_max[128], row_off[kHeads], row_sum[128];
    Bar kv_full[kKvSlots], kv_empty[kKvSlots], idx_full[kIdxSlots], idx_empty[kIdxSlots];
    Bar q_empty, q_full, o_empty, o_full, p_full[kScoreSlots], so_full, so_empty;
    Bar clc_full, clc_empty, stat_full, stat_empty;
    ClcResp clc_resp;
    alignas(16) u32 tmem_addr[1];
};
template <bool Retained> struct Shared : SharedBase {};
template <> struct Shared<true> : SharedBase {
    alignas(16) int decode_coords[kIdxSlots][kBlockKeys];
    Bar raw_full[2], past_raw[2];
};
static_assert(sizeof(Shared<false>) <= size_t{227} * 1024 &&
              sizeof(Shared<true>) <= size_t{227} * 1024);
struct Job {
    bool valid;
    u32 row, phase, length, blocks;
};
template <u32 N> __device__ __forceinline__ uint2 slot_of(u32 b) {
    return {b % N, (b / N) & 1U};
}
__device__ __forceinline__ u32 ret_blocks(const MlaParams& p) {
    return kWinBlocks + ((p.top_k + kBlockKeys - 1) / kBlockKeys);
}
template <bool Retained>
__device__ __forceinline__ Job make_job(const MlaParams& p, u32 row, u32 ph) {
    if constexpr (Retained)
        return {true, row, ph, kWinBlocks * kBlockKeys, ret_blocks(p)};
    const u32 len = p.lengths != nullptr ? __ldg(p.lengths + row) : p.top_k;
    return {true, row, ph, len, max((len + kBlockKeys - 1) / kBlockKeys, 1U)};
}
template <bool Retained>
__device__ __forceinline__ Job next_job(const MlaParams& p, SharedBase& sh, const Job& cur) {
    sh.clc_full.wait(cur.phase);
    const int2 r = clc_query(sh.clc_resp);
    sh.clc_empty.arrive();
    return r.x != 0 ? make_job<Retained>(p, static_cast<u32>(r.y), cur.phase ^ 1U) : Job{};
}
template <bool Retained> __device__ __forceinline__ void init_barriers(Shared<Retained>& sh) {
    for (u32 i = 0; i < kIdxSlots; ++i) {
        sh.idx_full[i].init(32), sh.idx_empty[i].init(Retained ? 288 : 128);
        if (i < kKvSlots)
            sh.kv_full[i].init(Retained ? 129 : 1), sh.kv_empty[i].init(1);
        if constexpr (Retained)
            if (i < 2)
                sh.raw_full[i].init(1), sh.past_raw[i].init(4);
    }
    for (Bar* b : {&sh.p_full[0], &sh.p_full[1], &sh.clc_full, &sh.o_full, &sh.so_empty})
        b->init(1);
    for (Bar* b : {&sh.q_full, &sh.o_empty, &sh.so_full, &sh.stat_full, &sh.stat_empty})
        b->init(128);
    sh.q_empty.init(129), sh.clc_empty.init(Retained ? 450 : 294);
    fence_barrier_init();
}
template <bool Retained>
__device__ __forceinline__ void setup_shared(Shared<Retained>& sh, const CUtensorMap& map, u32 w) {
    if constexpr (!Retained)
        if (w == 0 && elect_one_sync() != 0U)
            prefetch_tma_descriptor(reinterpret_cast<const TmaDescriptor*>(&map));
    if (w == 1 && elect_one_sync() != 0U) {
        init_barriers<Retained>(sh);
    } else if (w == 3) {
        TMEM::Allocator1Sm alloc;
        alloc.allocate(512, sh.tmem_addr), alloc.release_allocation_lock();
        if (sh.tmem_addr[0] != 0U)
            asm("trap;");
    }
    __syncthreads();
}
__device__ __forceinline__ void run_scheduler(SharedBase& sh) {
    for (u32 phase = 0;; phase ^= 1U) {
        sh.clc_empty.wait(phase ^ 1U);
        asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::"
                     "bytes.multicast::cluster::all.b128 [%0], [%1];" ::"r"(
                         cast_smem_ptr_to_uint(sh.clc_resp.opaque)),
                     "r"(cast_smem_ptr_to_uint(&sh.clc_full)));
        sh.clc_full.arrive_and_expect_tx(sizeof(sh.clc_resp)), sh.clc_full.wait(phase);
        const int ok = clc_query(sh.clc_resp).x;
        sh.clc_empty.arrive();
        if (ok == 0)
            break;
    }
}
__device__ __forceinline__ float2 rotate_f2(float2 x, float c, float s) {
    return f2_op<2>({x.x, x.x}, {c, s}, {-x.y * s, x.y * c});
}
template <bool Abs = false> __device__ __forceinline__ float reduce_max32(const float* v) {
    float a = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 32; ++i)
        a = max(a, Abs ? fabsf(v[i]) : v[i]);
    return a;
}
template <bool Retained, u32 Heads>
__device__ __forceinline__ float2 load_query(const MlaParams& p, SharedBase& sh, const Job& job,
                                             u32 tid) {
    alignas(32) Bf16 q[kDepth / 2];
    const u32 hd = tid % kHeads;
    const bool live_h = hd < Heads;
    const bool act =
        !Retained || p.spans[job.row].attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
    const float* trig = p.rotary + (i64{act ? job.row : 0U} * kRopeSize);
    const float2 rot{__ldg(trig + (tid % 32)), __ldg(trig + 32 + (tid % 32))};
    const Bf16* tok =
        p.query + (u64{job.row} * Heads * kDepth) + (size_t{live_h ? hd : 0U} * kDepth);
    u32 dep = 0;
#pragma unroll
    for (u32 loc = 3; loc != UINT32_MAX; --loc) {
        const u32 tile = (loc * 2) + (tid / 64);
        Bf16* dst = q + (size_t{loc} * 64);
        u32 w = 0;
#pragma unroll
        for (u32 i = 0; i < 4; ++i) {
            *reinterpret_cast<Words256*>(dst + (size_t{i} * 16)) =
                act && live_h ? ld_g256(tok + (size_t{tile} * 64) + (size_t{i} * 16) + dep)
                              : Words256{};
            w ^= *reinterpret_cast<const u32*>(dst + (size_t{i} * 16) + 14);
        }
        dep = w & (job.length >> 31);
        if (loc == 3 && tile == 7) {
#pragma unroll
            for (u32 j = 0; j < 64; j += 2) {
                auto& pr = *reinterpret_cast<bf2*>(dst + j);
                const int sl = static_cast<int>(j / 2);
                pr = __float22bfloat162_rn(rotate_f2(__bfloat1622float2(pr),
                                                     __shfl_sync(0xFFFFFFFF, rot.x, sl),
                                                     __shfl_sync(0xFFFFFFFF, rot.y, sl)));
            }
        }
    }
    sh.q_empty.wait(job.phase ^ 1U), tcg_fence<false>();
    tmem_op<2>(kQueryCol, q), tmem_op<2>(kQueryCol + 64, q + 128);
    fence_view_async_tmem_store(), tcg_fence<true>(), sh.q_full.arrive();
    return rot;
}
struct TileOut {
    u32 tid, idx;
    float sc;
    float2 rot;
};
template <u32 Heads>
__device__ __forceinline__ void cast_output_tile(const MlaParams& p, const Job& job, TileOut o,
                                                 float (&vals)[kTileSize]) {
    const u32 atom = o.idx / 4;
    const u32 tile = o.idx % 4;
    if (atom == 1 && tile >= 2 && o.tid >= 64) {
#pragma unroll
        for (u32 j = 0; j < kTileSize; j += 2) {
            auto& pr = *reinterpret_cast<float2*>(vals + j);
            const int sl = static_cast<int>((j / 2) + (tile == 3 ? 16U : 0U));
            pr = rotate_f2(pr, __shfl_sync(0xFFFFFFFF, o.rot.x, sl),
                           __shfl_sync(0xFFFFFFFF, o.rot.y, sl));
        }
    }
    const float qsc = max(1e-4F, reduce_max32<true>(vals) * o.sc) / 448.0F;
    const int exp = static_cast<int>((__float_as_uint(qsc) - 1U) >> 23) - 126;
    const float mul = o.sc * __uint_as_float(static_cast<u32>(127 - exp) << 23);
    Words256 pk{};
    auto* prs = reinterpret_cast<__nv_fp8x2_storage_t*>(&pk);
#pragma unroll
    for (u32 j = 0; j < kTileSize / 2; ++j)
        prs[j] = __nv_cvt_float2_to_fp8x2(
            f2_op<1>(*reinterpret_cast<float2*>(vals + (size_t{j} * 2)), {mul, mul}),
            __NV_SATFINITE, __NV_E4M3);
    const u32 hd = o.tid % kHeads;
    if (hd >= Heads)
        return;
    const u32 dim = (atom * 256) + ((o.tid / 64) * 128) + (tile * kTileSize);
    const u32 sb = (hd % kGroupHeads) + ((dim / kTileSize) * kGroupHeads);
    reinterpret_cast<u8*>(p.scales + (size_t{job.row} * (size_t{Heads} * 4)) +
                          (size_t{hd / kGroupHeads} * 32) + (sb / 4))[sb % 4] =
        static_cast<u8>(exp + 127);
    void* dst = p.output + (u64{job.row} * Heads * kDepth) +
                (size_t{hd / kGroupHeads} * kGroupHeads * kDepth) +
                (size_t{hd % kGroupHeads} * kTileSize) + (size_t{dim} * kGroupHeads);
    asm volatile(
        "st.global.L1::no_allocate.L2::evict_first.v4.u64 [%0], {%1, %2, %3, %4};" ::"l"(dst),
        "l"(pk.w[0]), "l"(pk.w[1]), "l"(pk.w[2]), "l"(pk.w[3]));
}
template <bool Retained, u32 Heads>
__device__ __forceinline__ void store_output(const MlaParams& p, SharedBase& sh, const Job& job,
                                             u32 tid, float2 rot, bool last) {
    sh.stat_full.wait(job.phase);
    const u32 hd = tid % kHeads;
    const float off = sh.row_off[hd];
    const float sum = sh.row_sum[tid] + sh.row_sum[tid ^ 64];
    sh.stat_empty.arrive();
    const float sink =
        (p.sink != nullptr && hd < Heads) ? __ldg(p.sink + hd) * CUDART_L2E_F : -CUDART_INF_F;
    const float sc = sum == 0.0F ? 0.0F : __fdividef(1.0F, sum + exp2f(sink - off));
    sh.o_full.wait(job.phase), tcg_fence<false>();
    constexpr u32 kPipe = Retained ? 1 : 6;
    alignas(16) float vals[kPipe][kTileSize];
    if constexpr (kPipe > 1)
        for_each(make_int_sequence<kPipe>{}, [&](auto t) { tmem_op<0>(t * kTileSize, vals[t]); });
    for_each(make_int_sequence<8>{}, [&](auto cur) {
        constexpr u32 t = decltype(cur)::value;
        if constexpr (kPipe == 1)
            tmem_op<0>(t * kTileSize, vals[0]);
        if constexpr (kPipe == 1 || t == 0 || t == kPipe)
            fence_view_async_tmem_load();
        if constexpr (t == (kPipe == 1 ? 7U : kPipe)) {
            tcg_fence<true>();
            if (!last)
                sh.o_empty.arrive();
        }
        cast_output_tile<Heads>(p, job, {tid, t, sc, rot}, vals[t % kPipe]);
        if constexpr (kPipe > 1 && t + kPipe < 8)
            tmem_op<0>((t + kPipe) * kTileSize, vals[t % kPipe]);
    });
}
template <bool Retained, u32 Heads>
__device__ __forceinline__ void run_query_output(const MlaParams& p, SharedBase& sh, u32 tid) {
    warpgroup_reg_alloc<Retained ? 184 : 256>();
    Job job = make_job<Retained>(p, blockIdx.x, 0);
    for (float2 rot = load_query<Retained, Heads>(p, sh, job, tid); job.valid;) {
        const Job nxt = next_job<Retained>(p, sh, job);
        const float2 inv{rot.x, -rot.y};
        if (nxt.valid)
            rot = load_query<Retained, Heads>(p, sh, nxt, tid);
        store_output<Retained, Heads>(p, sh, job, tid, inv, !nxt.valid);
        job = nxt;
    }
    NamedBarrier::arrive_and_wait(128, 0);
    if (tid < 32)
        TMEM::Allocator1Sm().free(0, 512);
}
__device__ __forceinline__ void reduce_scores(SharedBase& sh, uint2 sc, uint2 idx, u32 tid,
                                              float* vals) {
    const u32 warp = tid / 32;
    const u32 lane = tid % 32;
    const u32 col = kScoreCol + (sc.x * 64);
    alignas(16) float peer[kElems];
    tmem_op<0>(col, warp < 2 ? vals : peer), tmem_op<0>(col + kElems, warp < 2 ? peer : vals);
    fence_view_async_tmem_load(), tcg_fence<true>();
    const u32 mask = sh.valid[idx.x][warp / 2];
#pragma unroll
    for (u32 i = 0; i < kElems; ++i)
        if (((mask >> i) & 1U) == 0U)
            vals[i] = -CUDART_INF_F;
#pragma unroll
    for (u32 i = 0; i < kElems / 4; ++i)
        st_s128(sh.scores[warp ^ 2U] + (size_t{i} * 128) + (size_t{lane} * 4),
                __builtin_bit_cast(__int128_t, *reinterpret_cast<float4*>(peer + (size_t{i} * 4))));
    NamedBarrier::arrive_and_wait(64, 2 + (warp & 1U));
#pragma unroll
    for (u32 i = 0; i < kElems / 4; ++i) {
        alignas(16) float2 rem[2];
        *reinterpret_cast<float4*>(rem) = *reinterpret_cast<const float4*>(
            sh.scores[warp] + (size_t{i} * 128) + (size_t{lane} * 4));
        auto* loc = reinterpret_cast<float2*>(vals + (size_t{i} * 4));
        loc[0] = f2_op<0>(loc[0], rem[0]), loc[1] = f2_op<0>(loc[1], rem[1]);
    }
}
__device__ __forceinline__ void rescale_tmem_o(float fac) {
    tcg_fence<false>();
    alignas(16) float2 o[16];
#pragma unroll
    for (u32 col = 0; col < kDepth / 2; col += kTileSize) {
        tmem_op<0>(col, o), fence_view_async_tmem_load();
#pragma unroll
        for (auto& v : o)
            v = f2_op<1>(v, {fac, fac});
        tmem_op<1>(col, o), fence_view_async_tmem_store();
    }
    tcg_fence<true>();
}
struct SoftState {
    float off, sum, rmax;
};
__device__ __forceinline__ void softmax_step(SharedBase& sh, Bf16* pdst, uint2 tb, bool first,
                                             float sm, SoftState& st) {
    const uint2 ix = slot_of<kIdxSlots>(tb.y);
    const uint2 sc = slot_of<kScoreSlots>(tb.y);
    sh.p_full[sc.x].wait(sc.y), sh.idx_full[ix.x].wait(ix.y), tcg_fence<false>();
    alignas(16) float vals[kElems];
    reduce_scores(sh, sc, ix, tb.x, vals);
    float mx = reduce_max32(vals) * sm;
    sh.row_max[tb.x] = mx;
    NamedBarrier::arrive_and_wait(64, 2 + ((tb.x / 32) & 1U));
    sh.idx_empty[ix.x].arrive();
    mx = max(mx, sh.row_max[tb.x ^ kHeads]), st.rmax = max(st.rmax, mx);
    const bool res = __any_sync(0xFFFFFFFF, static_cast<int>(mx - st.off > 6.0F)) != 0;
    const float noff = res ? max(mx, st.off) : st.off;
    const float fac = res ? exp2f(st.off - noff) : 1.0F;
    st.off = noff;
    alignas(16) bf2 pr[kElems / 2];
    float2 bsum{0.0F, 0.0F};
#pragma unroll
    for (u32 i = 0; i < kElems / 2; ++i) {
        float2 d = f2_op<2>({vals[size_t{i} * 2], vals[(size_t{i} * 2) + 1]}, {sm, sm},
                            {-st.off, -st.off});
        d = {exp2f(d.x), exp2f(d.y)}, bsum = f2_op<0>(bsum, d), pr[i] = __float22bfloat162_rn(d);
    }
    st.sum = fmaf(st.sum, fac, bsum.x + bsum.y), sh.so_empty.wait((tb.y & 1U) ^ 1U);
#pragma unroll
    for (u32 i = 0; i < kElems / 8; ++i)
        st_s128(pdst + (size_t{i} * 8 * kHeads),
                *reinterpret_cast<__int128_t*>(pr + (size_t{i} * 4)));
    if (!first && res)
        rescale_tmem_o(fac);
    fence_view_async_shared(), tcg_fence<true>(), sh.so_full.arrive();
}
template <bool Retained>
__device__ __forceinline__ void run_softmax(const MlaParams& p, SharedBase& sh, u32 tid) {
    warpgroup_reg_alloc<128>();
    Bf16* pdst = sh.prob + (size_t{tid / 64} * kHeads * kElems) + (size_t{tid % kHeads} * 8);
    u32 blk = 0;
    for (Job job = make_job<Retained>(p, blockIdx.x, 0); job.valid;
         job = next_job<Retained>(p, sh, job)) {
        SoftState st{-1e30F, 0.0F, -CUDART_INF_F};
        sh.q_empty.arrive();
#pragma unroll 1
        for (u32 k = 0; k < job.blocks; ++k, ++blk)
            softmax_step(sh, pdst, {tid, blk}, k == 0, p.scale_log2, st);
        sh.stat_empty.wait(job.phase ^ 1U);
        if (tid < kHeads)
            sh.row_off[tid] = st.rmax == -CUDART_INF_F ? -CUDART_INF_F : st.off;
        sh.row_sum[tid] = st.rmax == -CUDART_INF_F ? 0.0F : st.sum, sh.stat_full.arrive();
    }
}
__device__ __forceinline__ void fire_qk(SharedBase& sh, uint2 slot, bool last) {
    const u32 tc = kScoreCol + ((slot.x % kScoreSlots) * 64);
    const u32 kv = cast_smem_ptr_to_uint(sh.kv[slot.y]);
    const u32 id = mma_idesc<128, UMMA::Major::K>();
    tcg_fence<false>();
#pragma unroll
    for (u32 k = 0; k < 16; ++k) {
        const u64 db = smem_desc<16U, 1024U, 2U>(kv + ((k / 4) * 16384U) + ((k % 4) * 32U));
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
            "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], [%1], %2, %3, p, 0;\n}\n" ::"r"(tc),
            "r"(kQueryCol + (k * 8)), "l"(db), "r"(id), "r"(static_cast<u32>(k != 0)));
    }
    umma_arrive(sh.p_full[slot.x % kScoreSlots]);
    if (last)
        umma_arrive(sh.q_empty);
}
__device__ __forceinline__ void fire_sv(SharedBase& sh, u32 kv, bool first, bool last) {
    const u32 pa = cast_smem_ptr_to_uint(sh.prob);
    const u32 va = cast_smem_ptr_to_uint(sh.kv[kv]);
    const u32 id = mma_idesc<256, UMMA::Major::MN>();
    tcg_fence<false>();
#pragma unroll
    for (u32 k = 0; k < 4; ++k) {
        const u64 da = smem_desc<1024U, 128U, 0U>(pa + (k * 2048U));
#pragma unroll
        for (u32 n = 0; n < 2; ++n) {
            const u64 db = smem_desc<8192U, 1024U, 2U>(va + (n * 32768U) + (k * 2048U));
            asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                         "tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p, 0;\n}\n" ::"r"(
                             n * 128U),
                         "l"(da), "l"(db), "r"(id), "r"(static_cast<u32>(!first || k != 0)));
        }
    }
    umma_arrive(sh.kv_empty[kv]), umma_arrive(sh.so_empty);
    if (last)
        umma_arrive(sh.o_full);
}
__device__ __forceinline__ void run_mma_prefill(const MlaParams& p, SharedBase& sh) {
    u32 qkb = 0;
    u32 svb = 0;
    auto do_qk = [&](const Job& j, u32 k) {
        if (k == 0)
            sh.q_full.wait(j.phase);
        const uint2 kv = slot_of<kKvSlots>(qkb);
        sh.kv_full[kv.x].arrive_and_expect_tx(size_t{kBlockKeys} * kDepth * sizeof(Bf16)),
            sh.kv_full[kv.x].wait(kv.y), fire_qk(sh, {qkb++, kv.x}, k + 1 == j.blocks);
    };
    auto do_sv = [&](const Job& j, u32 k) {
        if (k == 0)
            sh.o_empty.wait(j.phase ^ 1U);
        sh.so_full.wait(svb & 1U), fire_sv(sh, svb++ % kKvSlots, k == 0, k + 1 == j.blocks);
    };
    Job job = make_job<false>(p, blockIdx.x, 0);
    for (do_qk(job, 0); job.valid;) {
#pragma unroll 1
        for (u32 k = 1; k < job.blocks; ++k)
            do_qk(job, k), do_sv(job, k - 1);
        const Job nxt = next_job<false>(p, sh, job);
        if (nxt.valid)
            do_qk(nxt, 0);
        do_sv(job, job.blocks - 1), job = nxt;
    }
}
__device__ __forceinline__ void run_mma_retained(const MlaParams& p, SharedBase& sh) {
    struct State {
        u32 qks, svs, qkb, svb, qkj, svj, svp;
        bool qkd, kvarr;
    };
    const u32 nb = ret_blocks(p);
    Job job = make_job<true>(p, blockIdx.x, 0);
    State s{0, 0, 0, 0, 0, 0, job.phase, false, false};
    while (!s.qkd || s.svs < s.qks) {
        if (s.svs < s.qks && sh.so_full.test_wait(s.svs & 1U) &&
            (s.svb > 0 || sh.o_empty.test_wait(s.svp ^ 1U))) {
            fire_sv(sh, s.svs++ % kKvSlots, s.svb == 0, s.svb + 1 == nb);
            if (++s.svb == nb)
                s.svb = 0, ++s.svj, s.svp = job.phase;
        } else if (!s.qkd && s.qks <= s.svs + 1 && (s.qkb > 0 || s.svj == s.qkj)) {
            const uint2 kv = slot_of<kKvSlots>(s.qks);
            if (!s.kvarr)
                s.kvarr = true, sh.kv_full[kv.x].arrive();
            if (sh.kv_full[kv.x].test_wait(kv.y) && (s.qkb > 0 || sh.q_full.test_wait(job.phase))) {
                fire_qk(sh, {s.qks++, kv.x}, s.qkb + 1 == nb);
                s.kvarr = false;
                if (++s.qkb == nb) {
                    s.qkb = 0, ++s.qkj;
                    job = next_job<true>(p, sh, job);
                    s.qkd = !job.valid;
                }
            }
        }
    }
}
__device__ __forceinline__ void run_prefill_masks(const MlaParams& p, SharedBase& sh, u32 lane) {
    Job job = make_job<false>(p, blockIdx.x, 0);
    for (u32 blk = 0; job.valid; job = next_job<false>(p, sh, job)) {
        const bool chk = job.length == 0 || (job.length % kBlockKeys) != 0U;
        const i32* row = p.indices + (u64{job.row} * p.top_k);
#pragma unroll 1
        for (u32 b = 0; b < job.blocks; ++b, ++blk) {
            const uint2 ix = slot_of<kIdxSlots>(blk);
            sh.idx_empty[ix.x].wait(ix.y ^ 1U);
#pragma unroll
            for (u32 i = 0; i < 2; ++i) {
                const u32 pos = (b * kBlockKeys) + (i * 32) + lane;
                const i32 id = (!chk || pos < job.length) ? __ldg(row + pos) : -1;
                const u32 m =
                    __ballot_sync(0xFFFFFFFF, static_cast<int>(static_cast<u32>(id) < p.kv_rows));
                if (lane == 0)
                    sh.valid[ix.x][i] = m;
            }
            sh.idx_full[ix.x].arrive();
        }
    }
}
__device__ __forceinline__ void run_prefill_gather(const MlaParams& p, SharedBase& sh,
                                                   const CUtensorMap& map, u32 warp) {
    Job job = make_job<false>(p, blockIdx.x, 0);
    for (u32 blk = 0; job.valid; job = next_job<false>(p, sh, job)) {
        const i32* row = p.indices + (u64{job.row} * p.top_k);
        for (u32 k = 0; k < job.blocks; ++k, ++blk) {
            int4 idx[4];
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                const u32 pos = (k * kBlockKeys) + (i * 16) + (warp * 4);
                idx[i] = pos < job.length ? __ldg(reinterpret_cast<const int4*>(row + pos))
                                          : int4{-1, -1, -1, -1};
            }
            const uint2 kv = slot_of<kKvSlots>(blk);
            sh.kv_empty[kv.x].wait(kv.y ^ 1U);
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
#pragma unroll
                for (u32 t = 0; t < kDepth / 64; ++t) {
                    const size_t off = size_t{(t * kBlockKeys) + (i * 16) + (warp * 4)} * 64;
                    tma_gather4(&map, sh.kv_full[kv.x], sh.kv[kv.x] + off, static_cast<int>(t * 64),
                                idx[i], static_cast<int64_t>(TMA::CacheHintSm90::EVICT_LAST));
                }
            }
        }
    }
}
template <bool Fp4>
__device__ __forceinline__ void dequant_quad(const u32* in_row, u32 j, u32 c, const bf2* fs,
                                             const u32* sc, bf2 (&qd)[4]) {
    if constexpr (Fp4) {
        u32 r[4] = {};
        asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
            "cvt.rn.bf16x2.e2m1x2 %0, b0;\ncvt.rn.bf16x2.e2m1x2 %1, b1;\n"
            "cvt.rn.bf16x2.e2m1x2 %2, b2;\ncvt.rn.bf16x2.e2m1x2 %3, b3;\n}\n"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
            : "r"(in_row[j]));
        const auto s2 = (j * 4) < 8 ? __low2bfloat162(fs[c % 2]) : __high2bfloat162(fs[c % 2]);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            qd[k] = __hmul2(*reinterpret_cast<bf2*>(&r[k]), s2);
    } else {
        const u16 sp = static_cast<u16>(reinterpret_cast<const u8*>(sc)[c / 2]) * 0x0101U;
        u32 s = 0;
        asm("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(s) : "h"(sp));
        const auto sv = *reinterpret_cast<bf2*>(&s);
        const auto* v = reinterpret_cast<const u16*>(in_row);
#pragma unroll
        for (u32 k = 0; k < 4; ++k) {
            u32 o = 0;
            asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(o) : "h"(v[(j * 4) + k]));
            qd[k] = __hmul2(*reinterpret_cast<bf2*>(&o), sv);
        }
    }
}
struct DequantState {
    u32 lw, rw, ir, cr, sts[8];
    __device__ __forceinline__ explicit DequantState(u32 tid)
        : lw(tid / 32), rw(tid % 8), ir((tid % 32) / 8), cr(((tid % 8) / 4) * 4) {
        const u32 r = (lw * 16) + rw;
        const u32 sw = r % 8;
#pragma unroll
        for (u32 p = 0; p < 8; ++p)
            sts[p] = (r * 128U) + ((p ^ sw) * 16U);
    }
    template <class F> __device__ __forceinline__ u32 cbase(u32 h) const {
        return F::kChunksLane <= 4 ? ((ir * F::kChunksLane) + cr) % F::kChunksRow
                                   : (ir * F::kChunksLane) + ((h * 4) ^ cr);
    }
    template <class F>
    __device__ __forceinline__ void dequant_slot(SharedBase& sh, uint2 sl) const {
        constexpr u32 kSt = F::kChunkElems * 2 / 16;
        constexpr u32 kCpa = 128 / (F::kChunkElems * 2);
        auto* base = reinterpret_cast<u8*>(sh.kv[sl.x]);
        alignas(8) u32 sc[2][2];
        alignas(16) u32 in[2][8][4];
        sh.idx_empty[sl.y].arrive();
#pragma unroll
        for (u32 t = 0; t < 2; ++t) {
            const size_t r = (lw * 16) + (t * 8) + rw;
            auto* rb = base + ((r / 4) * kRawGroupBytes) + ((r % 4) * F::kRawStride);
            if constexpr (F::kFp4) {
                *reinterpret_cast<u64*>(sc[t]) =
                    *reinterpret_cast<const u64*>(rb + F::kBytes + (cbase<F>(0) * 2));
            } else {
                const u32 pk = *reinterpret_cast<const u32*>(rb + F::kBytes + (ir * 4));
                sc[t][0] = cr != 0 ? __byte_perm(pk, pk, 0x1032) : pk;
            }
#pragma unroll
            for (u32 c = 0; c < F::kChunksLane; ++c) {
                __int128_t v = 0;
                asm volatile("ld.shared.b128 %0, [%1];"
                             : "=q"(v)
                             : "r"(cast_smem_ptr_to_uint(rb + ((cbase<F>(c / 4) + (c % 4)) * 16))));
                *reinterpret_cast<__int128_t*>(in[t][c]) = v;
            }
        }
        NamedBarrier::arrive_and_wait(128, 7);
#pragma unroll
        for (u32 t = 0; t < 2; ++t) {
            bf2 fs[2];
#pragma unroll
            for (u32 c = 0; c < F::kChunksLane; ++c) {
                if constexpr (F::kFp4)
                    if (c % 2 == 0) {
                        u32 o[2] = {};
                        asm("{\n.reg .b16 h0, h1;\nmov.b32 {h0, h1}, %2;\n"
                            "cvt.rn.bf16x2.e4m3x2 %0, h0;\ncvt.rn.bf16x2.e4m3x2 %1, h1;\n}\n"
                            : "=r"(o[0]), "=r"(o[1])
                            : "r"(sc[t][c / 2]));
                        fs[0] = *reinterpret_cast<bf2*>(&o[0]);
                        fs[1] = *reinterpret_cast<bf2*>(&o[1]);
                    }
#pragma unroll
                for (u32 j = 0; j < kSt; ++j) {
                    alignas(16) bf2 qd[4];
                    dequant_quad<F::kFp4>(in[t][c], j, c, fs, sc[t], qd);
                    const u32 off =
                        sts[((c % kCpa) * kSt) + j] +
                        (((cbase<F>(c / 4) / kCpa) + ((c % 4) / kCpa)) * kBlockKeys * 128);
                    *reinterpret_cast<uint4*>(base + (size_t{t} * 1024) + off) =
                        *reinterpret_cast<const uint4*>(qd);
                }
            }
        }
        fence_view_async_shared(), sh.kv_full[sl.x].arrive();
    }
};
__device__ __forceinline__ void load_ret_ids(const i32* w, const i32* e, u32 blk, u32 lane,
                                             i32 (&dst)[2]) {
#pragma unroll
    for (u32 i = 0; i < 2; ++i) {
        const u32 pos = (blk * kBlockKeys) + (i * 32) + lane;
        const bool ex = pos >= 128;
        const u32 idx = ex ? pos - 128 : pos;
        dst[i] = idx < (ex ? kCompKeys : 128U) ? __ldg((ex ? e : w) + idx) : -1;
    }
}
__device__ __forceinline__ int decode_coord(const MlaParams& p, bool glob, i32 id) {
    if (id < 0)
        return -1;
    int pb = 0;
    int po = 0;
    (glob ? p.dm_glob : p.dm_swa).fast_divmod(pb, po, id);
    return ((glob ? p.glob_stride_tok : p.swa_stride_tok) * pb) + po;
}
__device__ __forceinline__ void run_retained_meta(const MlaParams& p, Shared<true>& sh, u32 lane) {
    const u32 nb = ret_blocks(p);
    Job job = make_job<true>(p, blockIdx.x, 0);
    for (u32 step = 0; job.valid; job = next_job<true>(p, sh, job)) {
        const i32* win = p.indices + (i64{job.row} * 128);
        const i32* ext = p.extra_indices + (i64{job.row} * kCompKeys);
        i32 pref[2];
        load_ret_ids(win, ext, 0, lane, pref);
#pragma unroll 1
        for (u32 b = 0; b < nb; ++b, ++step) {
            const uint2 ix = slot_of<kIdxSlots>(step);
            sh.idx_empty[ix.x].wait(ix.y ^ 1U);
            const i32 cur[2] = {pref[0], pref[1]};
            if (b + 1 < nb)
                load_ret_ids(win, ext, b + 1, lane, pref);
#pragma unroll
            for (u32 i = 0; i < 2; ++i) {
                sh.decode_coords[ix.x][(i * 32) + lane] = decode_coord(p, b >= kWinBlocks, cur[i]);
                const u32 m = __ballot_sync(0xFFFFFFFF, static_cast<int>(cur[i] >= 0));
                if (lane == 0)
                    sh.valid[ix.x][i] = m;
            }
            sh.idx_full[ix.x].arrive();
        }
    }
}
__device__ __forceinline__ void issue_ret_gather(Shared<true>& sh, const MlaTma& tma, u32& step,
                                                 u32 blk) {
    const uint2 kv = slot_of<kKvSlots>(step);
    const uint2 ix = slot_of<kIdxSlots>(step);
    sh.kv_empty[kv.x].wait(kv.y ^ 1U), sh.idx_full[ix.x].wait(ix.y);
    if (elect_one_sync() != 0U) {
        const bool win = blk < kWinBlocks;
        const auto* cs = reinterpret_cast<const int4*>(sh.decode_coords[ix.x]);
        auto* base = reinterpret_cast<u8*>(sh.kv[kv.x]);
        auto& bar = sh.raw_full[step % 2];
#pragma unroll 1
        for (u32 br = 0; br < 2; ++br) {
            int4 c[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i)
                c[i] = cs[(br * 8) + i];
#pragma unroll
            for (u32 i = 0; i < 8; ++i)
                tma_gather4(win ? &tma.primary : &tma.secondary, bar,
                            base + (size_t{(br * 8) + i} * kRawGroupBytes), 0, c[i],
                            static_cast<i64>(TMA::CacheHintSm90::EVICT_FIRST));
        }
        bar.arrive_and_expect_tx(kBlockKeys * (win ? SwaFmt::kRawStride : GlobFmt::kRawStride));
    }
    sh.idx_empty[ix.x].arrive(), ++step;
}
__device__ __forceinline__ void run_retained_gather(const MlaParams& p, Shared<true>& sh,
                                                    const MlaTma& tma) {
    const u32 nb = ret_blocks(p);
    u32 step = 0;
    u32 issued = 0;
    Job job = make_job<true>(p, blockIdx.x, 0);
    for (issue_ret_gather(sh, tma, step, 0); job.valid;) {
        Job nxt{};
#pragma unroll 1
        for (u32 b = 0; b < nb; ++b, ++issued) {
            if (issued != 0U)
                sh.past_raw[(issued - 1) % 2].wait(((issued - 1) / 2) & 1U);
            if (b + 1 == nb)
                nxt = next_job<true>(p, sh, job);
            if (b + 1 < nb || nxt.valid)
                issue_ret_gather(sh, tma, step, b + 1 < nb ? b + 1 : 0);
        }
        job = nxt;
    }
}
__device__ __forceinline__ void run_retained_dequant(const MlaParams& p, Shared<true>& sh,
                                                     u32 tid) {
    warpgroup_reg_alloc<128>();
    const DequantState dq(tid);
    const u32 nb = ret_blocks(p);
    u32 step = 0;
    for (Job job = make_job<true>(p, blockIdx.x, 0); job.valid;) {
        Job nxt{};
#pragma unroll 1
        for (u32 b = 0; b < nb; ++b, ++step) {
            const uint2 rb = slot_of<2>(step);
            sh.raw_full[rb.x].wait(rb.y);
            if (elect_one_sync() != 0U)
                sh.past_raw[rb.x].arrive();
            if (b + 1 == nb)
                nxt = next_job<true>(p, sh, job);
            const uint2 sl{step % kKvSlots, step % kIdxSlots};
            b < kWinBlocks ? dq.dequant_slot<SwaFmt>(sh, sl) : dq.dequant_slot<GlobFmt>(sh, sl);
        }
        job = nxt;
    }
}
template <bool Retained, u32 Heads>
__global__ void __launch_bounds__(512, 1)
    sparse_mla_kernel(__grid_constant__ const MlaParams p, __grid_constant__ const MlaTma tma) {
    extern __shared__ char mem[];
    auto& sh = *reinterpret_cast<Shared<Retained>*>(mem);
    const u32 warp = cutlass::canonical_warp_idx_sync();
    const u32 wg = __shfl_sync(0xFFFFFFFF, threadIdx.x / 128, 0);
    const u32 tid = threadIdx.x % 128;
    setup_shared<Retained>(sh, tma.primary, warp);
    if (wg == 0) {
        run_query_output<Retained, Heads>(p, sh, tid);
    } else if (wg == 3) {
        run_softmax<Retained>(p, sh, tid);
    } else if (wg == 2) {
        warpgroup_reg_dealloc<72>();
        if (warp == 8 && elect_one_sync() != 0U) {
            if constexpr (Retained)
                run_mma_retained(p, sh);
            else
                run_mma_prefill(p, sh);
        } else if (warp == 9 && elect_one_sync() != 0U) {
            run_scheduler(sh);
        } else if (warp == 10) {
            if constexpr (Retained)
                run_retained_meta(p, sh, tid % 32);
            else
                run_prefill_masks(p, sh, tid % 32);
        } else if constexpr (Retained) {
            if (warp == 11)
                run_retained_gather(p, sh, tma);
        }
    } else if constexpr (Retained) {
        run_retained_dequant(p, sh, tid);
    } else {
        warpgroup_reg_dealloc<56>();
        if (elect_one_sync() != 0U)
            run_prefill_gather(p, sh, tma.primary, warp - 4);
    }
}
struct MlaTmaKey {
    const void* ptr;
    u64 rows;
    u32 w, tile;
    bool bf;
    bool operator==(const MlaTmaKey&) const = default;
};
struct MlaTmaHash {
    size_t operator()(const MlaTmaKey& k) const noexcept {
        auto h = static_cast<size_t>(reinterpret_cast<uintptr_t>(k.ptr));
        h ^= k.rows + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (u64{k.w} << 16) ^ (u64{k.tile} << 1) ^ u64 { k.bf };
        return h;
    }
};
template <bool Bf, u32 W, u32 Tile>
cudaError_t encode_tma_2d(CUtensorMap& map, const void* ptr, u64 rows) {
    static std::mutex mu;
    static std::unordered_map<MlaTmaKey, CUtensorMap, MlaTmaHash> cache;
    const MlaTmaKey key{ptr, rows, W, Tile, Bf};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            map = it->second;
            return cudaSuccess;
        }
    }
    const u64 sz[] = {W, rows};
    const u64 st[] = {W * (Bf ? 2ULL : 4ULL)};
    const u32 tl[] = {Tile, 1};
    const u32 es[] = {1, 1};
    if (cuTensorMapEncodeTiled(
            &map, Bf ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
            reinterpret_cast<void*>(reinterpret_cast<CUdeviceptr>(ptr)), sz, st, tl, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            Bf ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const std::scoped_lock lock(mu);
    if (cache.size() >= 2048)
        cache.clear();
    cache.emplace(key, map);
    return cudaSuccess;
}
template <bool Retained, u32 Heads>
cudaError_t launch_sparse_mla(const MlaParams& p, const MlaTma& tma, i32 rows, cudaStream_t s) {
    constexpr size_t smem = sizeof(Shared<Retained>);
    static std::atomic<u64> ready{0};
    int dev = 0;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const u64 bit = dev >= 0 && dev < 64 ? (u64{1} << static_cast<unsigned>(dev)) : 0;
    if (bit == 0 || (ready.load(std::memory_order_acquire) & bit) == 0) {
        if (const auto e = cudaFuncSetAttribute(sparse_mla_kernel<Retained, Heads>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            e != cudaSuccess)
            return e;
        if (bit != 0)
            ready.fetch_or(bit, std::memory_order_release);
    }
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension, attr.val.clusterDim = {1, 1, 1};
    cudaLaunchConfig_t cfg{dim3(rows), dim3(512), smem, s, &attr, 1};
    return cudaLaunchKernelEx(&cfg, sparse_mla_kernel<Retained, Heads>, p, tma);
}
struct MlaLaunchDims {
    i32 rows, heads;
};
template <bool Retained>
cudaError_t dispatch_sparse_mla(const MlaParams& p, const MlaTma& tma, MlaLaunchDims dims,
                                cudaStream_t s) {
    const i32 h = dims.heads == 0 ? static_cast<i32>(kHeads) : dims.heads;
    if (h == 16)
        return launch_sparse_mla<Retained, 16>(p, tma, dims.rows, s);
    return h == static_cast<i32>(kHeads) ? launch_sparse_mla<Retained, kHeads>(p, tma, dims.rows, s)
                                         : cudaErrorInvalidValue;
}
}
cudaError_t launch_mega_prefill(const MegaPrefill& l) noexcept {
    const auto& b = l.b;
    if (b.rows <= 0 || b.kv_rows <= 0 || l.top_k <= 0 || l.top_k % 8 != 0)
        return cudaErrorInvalidValue;
    MlaTma tma{};
    if (const auto s = encode_tma_2d<true, kDepth, 64>(tma.primary, b.kv, b.kv_rows);
        s != cudaSuccess)
        return s;
    MlaParams p{};
    p.query = static_cast<const Bf16*>(b.query), p.indices = l.indices, p.lengths = l.lengths;
    p.sink = b.sink, p.rotary = b.rotary, p.output = b.output.values;
    p.scales = reinterpret_cast<u32*>(b.output.scales), p.scale_log2 = kPrefillScaleLog2;
    p.kv_rows = static_cast<u32>(b.kv_rows), p.top_k = static_cast<u32>(l.top_k);
    return dispatch_sparse_mla<false>(p, tma, {b.rows, b.heads}, l.stream);
}
cudaError_t launch_retained_mla(const RetainedMla& l) noexcept {
    const auto& b = l.b;
    const auto& c = b.plan.cache;
    const bool has_glob = b.plan.top_k != 0;
    MlaTma tma{};
    if (encode_tma_2d<false, SwaFmt::kTokenBytes / 4, SwaFmt::kRawStride / 4>(
            tma.primary, l.win_rec, u64{static_cast<u32>(l.lane_count)} * l.lane_records) !=
            cudaSuccess ||
        (has_glob && encode_tma_2d<false, GlobFmt::kTokenBytes / 4, GlobFmt::kRawStride / 4>(
                         tma.secondary, c.global,
                         u64{static_cast<u32>(b.physical_pages)} * c.page_rows) != cudaSuccess))
        return cudaErrorInvalidValue;
    MlaParams p{};
    p.query = static_cast<const Bf16*>(b.query), p.indices = l.win_ids,
    p.extra_indices = l.glob_ids, p.spans = b.spans;
    p.sink = b.sink, p.rotary = b.rotary, p.output = b.output.values;
    p.scales = reinterpret_cast<u32*>(b.output.scales), p.scale_log2 = b.plan.scale * kLog2E;
    p.top_k = static_cast<u32>(b.plan.top_k);
    p.swa_stride_tok = l.lane_records, p.glob_stride_tok = has_glob ? c.page_rows : 1;
    p.dm_swa = cutlass::FastDivmod(l.lane_records),
    p.dm_glob = cutlass::FastDivmod(p.glob_stride_tok);
    return dispatch_sparse_mla<true>(p, tma, {b.plan.rows, b.plan.heads}, l.stream);
}
}
