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
#include <cutlass/fast_math.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
namespace sglang::deepseek_v41 {
namespace {
using namespace cute;
using namespace cutlass::arch;
using cuda::std::bit_cast;
using Bar = ClusterTransactionBarrier;
using Bf16 = cutlass::bfloat16_t;
using bf2 = __nv_bfloat162;
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using sz = size_t;
template <class T, class U> __host__ __device__ __forceinline__ T as(U x) {
    return static_cast<T>(x);
}
template <class T, class U> __host__ __device__ __forceinline__ T rc(U p) {
    return reinterpret_cast<T>(p);
}
struct alignas(32) Words256 {
    u64 w[4];
};
__device__ __forceinline__ u32 smu(const void* p) {
    return cast_smem_ptr_to_uint(p);
}
template <u32 L, u32 S, u32 W> __device__ __forceinline__ u64 smem_desc(u32 a) {
    return u64{(a & 0x3ffffU) >> 4U} | (u64{L >> 4U} << 16U) | (u64{S >> 4U} << 32U) |
           (u64{1U} << 46U) | (u64{W} << 61U);
}
template <int N, UMMA::Major Mb> __device__ __forceinline__ u32 mma_idesc() {
    auto d = UMMA::make_instr_desc<Bf16, Bf16, float, 64, N, UMMA::Major::K, Mb>();
    return as<u32>(UMMA::make_runtime_instr_desc<>(d) >> 32U);
}
__device__ __forceinline__ void tma_gather4(const void* d, Bar& b, void* p, int c, int4 r,
                                            int64_t h) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4."
                 "mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint "
                 "[%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8;" ::"r"(smu(p)),
                 "l"(d), "r"(c), "r"(r.x), "r"(r.y), "r"(r.z), "r"(r.w), "r"(smu(&b)), "l"(h)
                 : "memory");
}
__device__ __forceinline__ int2 clc_query(void* resp) {
    int2 r{0, 0};
    asm volatile("{\n.reg .pred p;\n.reg .b128 v;\nld.acquire.cta.shared.b128 v,[%2];\n"
                 "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p,v;\n"
                 "selp.u32 %0,1,0,p;\n"
                 "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1,v;\n}"
                 : "=r"(r.x), "=r"(r.y)
                 : "r"(smu(resp))
                 : "memory");
    return r;
}
__device__ __forceinline__ void umma_arrive(Bar& b) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
            smu(&b)));
}
template <bool Before> __device__ __forceinline__ void tcg_fence() {
    if constexpr (Before)
        asm volatile("tcgen05.fence::before_thread_sync;");
    else
        asm volatile("tcgen05.fence::after_thread_sync;");
}
template <int Op> __device__ float2 f2_op(float2 a, float2 b, float2 c = float2{0.0F, 0.0F}) {
    const u64 x = bit_cast<u64>(a);
    const u64 y = bit_cast<u64>(b);
    u64 r = 0;
    if constexpr (Op == 0)
        asm volatile("add.f32x2 %0,%1,%2;" : "=l"(r) : "l"(x), "l"(y));
    else if constexpr (Op == 1)
        asm volatile("mul.f32x2 %0,%1,%2;" : "=l"(r) : "l"(x), "l"(y));
    else
        asm volatile("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(r) : "l"(x), "l"(y), "l"(bit_cast<u64>(c)));
    return bit_cast<float2>(r);
}
template <bool KeepL2 = false> __device__ __forceinline__ Words256 ld_g256(const void* p) {
    Words256 v{};
    if constexpr (KeepL2)
        asm volatile("ld.global.nc.L2::256B.v4.u64 {%0,%1,%2,%3},[%4];"
                     : "=l"(v.w[0]), "=l"(v.w[1]), "=l"(v.w[2]), "=l"(v.w[3])
                     : "l"(p));
    else
        asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.u64 "
                     "{%0,%1,%2,%3},[%4];"
                     : "=l"(v.w[0]), "=l"(v.w[1]), "=l"(v.w[2]), "=l"(v.w[3])
                     : "l"(p));
    return v;
}
template <int M> __device__ __forceinline__ void tmem_op(u32 col, void* p) {
    [&]<size_t... I>(index_sequence<I...>) {
        if constexpr (M == 0)
            SM100_TMEM_LOAD_32dp32b32x::copy(col, (*as<u32(*)[32]>(p))[I]...);
        else if constexpr (M == 1)
            SM100_TMEM_STORE_32dp32b32x::copy(as<const u32*>(p)[I]..., col);
        else
            SM100_TMEM_STORE_32dp32b64x::copy(as<const u32*>(p)[I]..., col);
    }(make_index_sequence<M == 2 ? 64 : 32>{});
}
constexpr u32 kH = 64, kD = 512, kBK = 64, kKvS = 3, kIxS = 4, kScS = 2, kTS = 32, kRope = 64,
              kGH = 8, kWB = 2, kCK = 512, kRGB = 2176, kQCol = 256, kSCol = 384, kEl = 32,
              kSplitMax = 592, kMaxSp = 10, kSms = 148, kFM = 0xFFFFFFFFU;
constexpr i32 kDec = SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
constexpr float kL2E = 1.4426950408889634074F, kPreSc = 0.04419417382415922F * 1.44269504F;
template <bool IsFp4> struct KvFmt {
    static constexpr bool kFp4 = IsFp4;
    static constexpr u32 kB = IsFp4 ? 256 : 512, kT = IsFp4 ? 16 : 32, kCE = IsFp4 ? 32 : 16,
                         kCR = kB / 16, kCL = kCR / 4, kRS = IsFp4 ? 304 : 528,
                         kTW = (kB + (kD / kT)) / 4, kRW = kRS / 4, kSt = kCE / 8, kCp = 64 / kCE;
};
struct MlaParams {
    const Bf16* query;
    const i32 *indices, *extra_indices, *lengths;
    const SglangDeepSeekV41QuerySpanV1* spans;
    const float *sink, *rotary;
    u8* output;
    u32* scales;
    float *part_o, *part_lse, scale_log2;
    u32 kv_rows, top_k, num_splits;
    i32 swa_stride_tok, glob_stride_tok;
    cutlass::FastDivmod dm_swa, dm_glob;
};
using MlaTma = std::array<CUtensorMap, 2>;
struct SharedBase {
    alignas(1024) Bf16 kv[kKvS][kBK * kD];
    alignas(1024) Bf16 prob[kH * kBK];
    alignas(1024) float scores[4][32 * kEl];
    alignas(1024) u32 valid[kIxS][2];
    alignas(16) float row_max[128], row_off[kH], row_sum[128];
    Bar kv_full[kKvS], kv_empty[kKvS], idx_full[kIxS], idx_empty[kIxS], q_empty, q_full, o_empty,
        o_full, p_full[kScS], so_full, so_empty, clc_full, clc_empty, stat_full, stat_empty;
    alignas(16) char clc_resp[16];
    alignas(16) u32 tmem_addr[1];
};
template <bool R> struct Shared : SharedBase {};
template <> struct Shared<true> : SharedBase {
    alignas(16) int decode_coords[kIxS][kBK];
    Bar raw_full[2], past_raw[2];
};
static_assert(sizeof(Shared<false>) <= sz{227} * 1024 && sizeof(Shared<true>) <= sz{227} * 1024);
struct Job {
    bool valid;
    u32 row, phase, wph, length, blocks, blk_begin, split;
};
template <u32 N> __device__ __forceinline__ uint2 slot_of(u32 b) {
    return {b % N, (b / N) & 1U};
}
template <u32 H> __device__ __forceinline__ sz out_off(u32 row, u32 hd, u32 dim) {
    return (sz{row} * H * kD) + (sz{hd / kGH} * kGH * kD) + (sz{hd % kGH} * kTS) + (sz{dim} * kGH);
}
template <bool R, bool S = false>
__device__ Job make_job(const MlaParams& p, u32 id, u32 ph, u32 wph = 0U) {
    if constexpr (S) {
        const u32 nb = kWB + ((p.top_k + kBK - 1) / kBK);
        const u32 sp = id % p.num_splits;
        const u32 b0 = (nb * sp) / p.num_splits;
        const u32 b1 = (nb * (sp + 1)) / p.num_splits;
        return {true, id / p.num_splits, ph, wph, kWB * kBK, b1 - b0, b0, sp};
    }
    if constexpr (R) {
        const u32 nb = p.spans[id].attention_phase == kDec ? kWB + ((p.top_k + kBK - 1) / kBK) : 0U;
        return {true, id, ph, wph, kWB * kBK, nb, 0U, 0U};
    }
    const u32 len = p.lengths != nullptr ? __ldg(p.lengths + id) : p.top_k;
    return {true, id, ph, wph, len, max((len + kBK - 1) / kBK, 1U), 0U, 0U};
}
template <bool R, bool S = false, bool Skip = true>
__device__ Job next_job(const MlaParams& p, SharedBase& s, Job c) {
    if constexpr (S)
        return Job{};
    else
        for (const u32 wph = c.wph ^ as<u32>(c.blocks != 0U);;) {
            s.clc_full.wait(c.phase);
            const int2 r = clc_query(s.clc_resp);
            if (s.clc_empty.arrive(); r.x == 0)
                return Job{};
            if (c = make_job<R>(p, as<u32>(r.y), c.phase ^ 1U, wph); !Skip || !R || c.blocks != 0U)
                return c;
        }
}
template <bool R, bool S = false> __device__ Job first_job(const MlaParams& p, SharedBase& s) {
    const Job j = make_job<R, S>(p, blockIdx.x, 0U, 0U);
    return R && !S && j.blocks == 0U ? next_job<R, S, true>(p, s, j) : j;
}
template <bool R> __device__ void setup_shared(Shared<R>& sh, const CUtensorMap& map, u32 w) {
    constexpr u32 kC[3] = {R ? 288 : 128, R ? 129 : 1, R ? 450 : 294};
    if (!R && w == 0 && elect_one_sync() != 0U)
        prefetch_tma_descriptor(rc<const TmaDescriptor*>(&map));
    if (w == 1 && elect_one_sync() != 0U) {
        for (u32 i = 0; i < kIxS; ++i)
            sh.idx_full[i].init(32), sh.idx_empty[i].init(kC[0]);
        for (u32 i = 0; i < kKvS; ++i)
            sh.kv_full[i].init(kC[1]), sh.kv_empty[i].init(1);
        if constexpr (R)
            sh.raw_full[0].init(1), sh.raw_full[1].init(1), sh.past_raw[0].init(4),
                sh.past_raw[1].init(4);
        for (Bar* b : {&sh.p_full[0], &sh.p_full[1], &sh.clc_full, &sh.o_full, &sh.so_empty})
            b->init(1);
        for (Bar* b : {&sh.q_full, &sh.o_empty, &sh.so_full, &sh.stat_full, &sh.stat_empty})
            b->init(128);
        sh.q_empty.init(129), sh.clc_empty.init(kC[2]), fence_barrier_init();
    } else if (w == 3) {
        TMEM::Allocator1Sm alloc;
        if (alloc.allocate(512, sh.tmem_addr), alloc.release_allocation_lock(); sh.tmem_addr[0])
            asm("trap;");
    }
    __syncthreads();
}
__device__ void run_scheduler(SharedBase& sh) {
    for (u32 ph = 0;; ph ^= 1U) {
        sh.clc_empty.wait(ph ^ 1U);
        asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta."
                     "mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%0],[%1];" ::"r"(
                         smu(sh.clc_resp)),
                     "r"(smu(&sh.clc_full)));
        sh.clc_full.arrive_and_expect_tx(sizeof(sh.clc_resp)), sh.clc_full.wait(ph);
        if (const int ok = clc_query(sh.clc_resp).x; sh.clc_empty.arrive(), ok == 0)
            break;
    }
}
__device__ __forceinline__ float2 rot_f2(float2 x, float c, float s) {
    return f2_op<2>({x.x, x.x}, {c, s}, {-x.y * s, x.y * c});
}
template <bool Abs = false> __device__ __forceinline__ float reduce_max32(const float* v) {
    float a = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 32; ++i)
        a = max(a, Abs ? fabsf(v[i]) : v[i]);
    return a;
}
template <bool R, u32 H, bool S = false>
__device__ float2 load_query(const MlaParams& p, SharedBase& sh, const Job& j, u32 tid) {
    alignas(32) Bf16 q[kD / 2];
    const u32 hd = tid % kH;
    const bool act = !R || p.spans[j.row].attention_phase == kDec;
    const float* trig = p.rotary + (int64_t{act ? j.row : 0U} * kRope);
    const float2 rot{__ldg(trig + (tid % 32)), __ldg(trig + 32 + (tid % 32))};
    const Bf16* tok = p.query + (sz{j.row} * H * kD) + (sz{hd < H ? hd : 0U} * kD);
    u32 dep = 0;
    for (u32 loc = 3; loc != UINT32_MAX; --loc) {
        const u32 tile = (loc * 2) + (tid / 64);
        Bf16* dst = q + (sz{loc} * 64);
        u32 w = 0;
        for (u32 i = 0; i < kEl / 8; ++i)
            *rc<Words256*>(dst + (sz{i} * 16)) =
                act && hd < H ? ld_g256<S>(tok + (sz{tile} * 64) + (sz{i} * 16) + dep) : Words256{},
                                          w ^= *rc<const u32*>(dst + (sz{i} * 16) + 14);
        dep = w & (j.length >> 31);
        if (loc == 3 && tile == 7) {
#pragma unroll
            for (u32 k = 0; k < 64; k += 2) {
                auto& pr = *rc<bf2*>(dst + k);
                pr = __float22bfloat162_rn(rot_f2(__bfloat1622float2(pr),
                                                  __shfl_sync(kFM, rot.x, as<int>(k / 2)),
                                                  __shfl_sync(kFM, rot.y, as<int>(k / 2))));
            }
        }
    }
    sh.q_empty.wait(j.wph ^ 1U), tcg_fence<false>(), tmem_op<2>(kQCol, q),
        tmem_op<2>(kQCol + 64, q + 128);
    fence_view_async_tmem_store(), tcg_fence<true>(), sh.q_full.arrive();
    return rot;
}
template <u32 H>
__device__ void cast_out(const MlaParams& p, u32 row, uint2 ti, float sc, float2 rot,
                         float (&v)[kTS]) {
    const u32 tile = ti.y % 4;
    if ((ti.y / 4) == 1 && tile >= 2 && ti.x >= 64) {
#pragma unroll
        for (u32 j = 0; j < kTS; j += 2)
            *rc<float2*>(v + j) =
                rot_f2(*rc<float2*>(v + j),
                       __shfl_sync(kFM, rot.x, as<int>((j / 2) + (tile == 3 ? 16U : 0U))),
                       __shfl_sync(kFM, rot.y, as<int>((j / 2) + (tile == 3 ? 16U : 0U))));
    }
    const int exp =
        as<int>((__float_as_uint(fmaxf(1e-4F, reduce_max32<true>(v) * sc) / 448.0F) - 1U) >> 23) -
        126;
    const float mul = sc * __uint_as_float(as<u32>(127 - exp) << 23);
    Words256 pk{};
#pragma unroll
    for (u32 j = 0; j < kTS / 2; ++j)
        rc<__nv_fp8x2_storage_t*>(&pk)[j] = __nv_cvt_float2_to_fp8x2(
            f2_op<1>(*rc<float2*>(v + (sz{j} * 2)), {mul, mul}), __NV_SATFINITE, __NV_E4M3);
    const u32 hd = ti.x % kH;
    if (hd >= H)
        return;
    const u32 dim = ((ti.y / 4) * 256) + ((ti.x / 64) * 128) + (tile * kTS);
    rc<u8*>(p.scales + (sz{row} * H * 4) + (sz{hd / kGH} * 32))[(hd % kGH) + ((dim / kTS) * kGH)] =
        as<u8>(exp + 127);
    asm volatile("st.global.L1::no_allocate.L2::evict_first.v4.u64 [%0],{%1,%2,%3,%4};" ::"l"(
                     p.output + out_off<H>(row, hd, dim)),
                 "l"(pk.w[0]), "l"(pk.w[1]), "l"(pk.w[2]), "l"(pk.w[3]));
}
template <u32 H>
__device__ void store_p(const MlaParams& p, SharedBase& sh, const Job& j, u32 tid) {
    sh.stat_full.wait(j.phase);
    const float off = sh.row_off[tid % kH];
    const float sum = sh.row_sum[tid] + sh.row_sum[tid ^ 64];
    sh.stat_empty.arrive();
    const u32 slot = (j.row * p.num_splits) + j.split;
    const u32 hb0 = ((tid / 32) & 1U) * 32;
    const u32 hcnt = hb0 < H ? min(32U, H - hb0) : 0U;
    const bool has = sum > 0.0F && off > -CUDART_INF_F;
    if (tid < H)
        p.part_lse[(sz{slot} * H) + (tid % kH)] = has ? (off + log2f(sum)) : -CUDART_INF_F;
    const float sc = has ? __fdividef(1.0F, sum) : 0.0F;
    sh.o_full.wait(j.phase), tcg_fence<false>();
    if (const u32 hm = __ballot_sync(kFM, as<int>(has)); hcnt != 0U && hm != 0U) {
        auto* buf = rc<float (*)[33]>(sh.kv[0]) + (sz{tid / 32} * 32);
        alignas(16) float vals[kTS];
        for_each(make_int_sequence<8>{}, [&](auto cur) {
            constexpr u32 t = decltype(cur)::value;
            tmem_op<0>(t * kTS, vals), fence_view_async_tmem_load();
            for (u32 k = 0; k < kTS; ++k)
                buf[tid % 32][k] = vals[k] * sc;
            __syncwarp();
            const u32 c = (tid & 7U) * 4;
            for (u32 hb = 0; hb < hcnt; hb += 4)
                if (const u32 r = hb + ((tid % 32) >> 3); r < hcnt && ((hm >> r) & 1U) != 0U)
                    *rc<float4*>(p.part_o + (sz{(slot * H) + hb0 + r} * kD) +
                                 sz{((t / 4) * 256) + ((tid / 64) * 128) + ((t % 4) * kTS) + c}) =
                        make_float4(buf[r][c], buf[r][c + 1], buf[r][c + 2], buf[r][c + 3]);
            __syncwarp();
        });
    }
    tcg_fence<true>();
}
template <bool R, u32 H>
__device__ void store_o(const MlaParams& p, SharedBase& sh, const Job& j, u32 t, float2 rot,
                        bool last) {
    sh.stat_full.wait(j.wph);
    const u32 hd = t % kH;
    const float off = sh.row_off[hd];
    const float sum = sh.row_sum[t] + sh.row_sum[t ^ 64];
    sh.stat_empty.arrive();
    const float sk = (p.sink != nullptr && hd < H) ? __ldg(p.sink + hd) * kL2E : -CUDART_INF_F;
    const float sc = sum == 0.0F ? 0.0F : __fdividef(1.0F, sum + exp2f(sk - off));
    sh.o_full.wait(j.wph), tcg_fence<false>();
    constexpr u32 kPipe = R ? 1 : 6;
    alignas(16) float vals[kPipe][kTS];
    if constexpr (kPipe > 1)
        for_each(make_int_sequence<kPipe>{}, [&](auto i) { tmem_op<0>(i * kTS, vals[i]); });
    for_each(make_int_sequence<8>{}, [&](auto cur) {
        constexpr u32 i = decltype(cur)::value;
        if constexpr (kPipe == 1)
            tmem_op<0>(i * kTS, vals[0]);
        if constexpr (kPipe == 1 || i == 0 || i == kPipe)
            fence_view_async_tmem_load();
        if constexpr (i == (kPipe == 1 ? 7U : kPipe))
            if (tcg_fence<true>(), !last)
                sh.o_empty.arrive();
        cast_out<H>(p, j.row, {t, i}, sc, rot, vals[i % kPipe]);
        if constexpr (kPipe > 1 && i + kPipe < 8)
            tmem_op<0>((i + kPipe) * kTS, vals[i % kPipe]);
    });
}
template <bool R, u32 H, bool S = false>
__device__ void run_qo(const MlaParams& p, SharedBase& s, u32 tid) {
    warpgroup_reg_alloc<R ? 184 : 256>();
    auto skip_z = [&](Job j) {
        for (float z[kTS]{}; j.valid && j.blocks == 0U; j = next_job<R, false, false>(p, s, j))
            for (u32 i = 0; i < 8; ++i)
                cast_out<H>(p, j.row, {tid, i}, 0.0F, {}, z);
        return j;
    };
    Job job = make_job<R, S>(p, blockIdx.x, 0);
    if constexpr (S)
        load_query<R, H, true>(p, s, job, tid), store_p<H>(p, s, job, tid);
    else if (job = skip_z(job); job.valid)
        for (float2 rot = load_query<R, H, false>(p, s, job, tid); job.valid;) {
            const Job nxt = skip_z(next_job<R, false, false>(p, s, job));
            const float2 nr = nxt.valid ? load_query<R, H, false>(p, s, nxt, tid) : float2{};
            store_o<R, H>(p, s, job, tid, {rot.x, -rot.y}, !nxt.valid), rot = nr, job = nxt;
        }
    NamedBarrier::arrive_and_wait(128, 0);
    if (tid < 32)
        TMEM::Allocator1Sm().free(0, 512);
}
__device__ void reduce_scores(SharedBase& sh, uint2 sc, uint2 idx, u32 tid, float* vals) {
    const u32 w = tid / 32;
    alignas(16) float peer[kEl];
    tmem_op<0>(kSCol + (sc.x * 64), w < 2 ? vals : peer);
    tmem_op<0>(kSCol + (sc.x * 64) + kEl, w < 2 ? peer : vals);
    fence_view_async_tmem_load(), tcg_fence<true>();
    const u32 mask = sh.valid[idx.x][w / 2];
#pragma unroll
    for (u32 i = 0; i < kEl; ++i)
        if (((mask >> i) & 1U) == 0U)
            vals[i] = -CUDART_INF_F;
#pragma unroll
    for (u32 i = 0; i < kEl / 4; ++i)
        asm volatile("st.shared.b128 [%0],%1;" ::"r"(
                         smu(sh.scores[w ^ 2U] + (sz{i} * 128) + (sz{tid % 32} * 4))),
                     "q"(bit_cast<__int128_t>(*rc<float4*>(peer + (sz{i} * 4)))));
    NamedBarrier::arrive_and_wait(64, 2 + (w & 1U));
#pragma unroll
    for (u32 i = 0; i < kEl / 4; ++i) {
        const float4 r = *rc<const float4*>(sh.scores[w] + (sz{i} * 128) + (sz{tid % 32} * 4));
        auto* loc = rc<float2*>(vals + (sz{i} * 4));
        loc[0] = f2_op<0>(loc[0], {r.x, r.y}), loc[1] = f2_op<0>(loc[1], {r.z, r.w});
    }
}
__device__ void rescale_tmem_o(float fac) {
    tcg_fence<false>();
    alignas(16) float2 o[16];
#pragma unroll
    for (u32 col = 0; col < kD / 2; col += kTS) {
        tmem_op<0>(col, o), fence_view_async_tmem_load();
#pragma unroll
        for (auto& v : o)
            v = f2_op<1>(v, {fac, fac});
        tmem_op<1>(col, o), fence_view_async_tmem_store();
    }
    tcg_fence<true>();
}
__device__ void softmax_step(SharedBase& sh, Bf16* pd, uint2 tb, bool f, float sm, float3& st) {
    const uint2 ix = slot_of<kIxS>(tb.y);
    const uint2 sc = slot_of<kScS>(tb.y);
    sh.p_full[sc.x].wait(sc.y), sh.idx_full[ix.x].wait(ix.y), tcg_fence<false>();
    alignas(16) float vals[kEl];
    reduce_scores(sh, sc, ix, tb.x, vals);
    float mx = reduce_max32(vals) * sm;
    sh.row_max[tb.x] = mx, NamedBarrier::arrive_and_wait(64, 2 + ((tb.x / 32) & 1U)),
    sh.idx_empty[ix.x].arrive(), mx = max(mx, sh.row_max[tb.x ^ kH]), st.z = max(st.z, mx);
    const bool res = __any_sync(kFM, as<int>(mx - st.x > 6.0F)) != 0;
    const float fac = res ? exp2f(st.x - max(mx, st.x)) : 1.0F;
    st.x = res ? max(mx, st.x) : st.x;
    alignas(16) bf2 pr[kEl / 2];
    float2 bsum{0.0F, 0.0F};
#pragma unroll
    for (u32 i = 0; i < kEl / 2; ++i) {
        float2 d = f2_op<2>({vals[sz{i} * 2], vals[(sz{i} * 2) + 1]}, {sm, sm}, {-st.x, -st.x});
        d = {exp2f(d.x), exp2f(d.y)}, bsum = f2_op<0>(bsum, d), pr[i] = __float22bfloat162_rn(d);
    }
    st.y = fmaf(st.y, fac, bsum.x + bsum.y), sh.so_empty.wait((tb.y & 1U) ^ 1U);
    for (u32 i = 0; i < kEl / 8; ++i)
        asm volatile("st.shared.b128 [%0],%1;" ::"r"(smu(pd + (sz{i} * 8 * kH))),
                     "q"(*rc<__int128_t*>(pr + (sz{i} * 4))));
    if (!f && res)
        rescale_tmem_o(fac);
    fence_view_async_shared(), tcg_fence<true>(), sh.so_full.arrive();
}
template <bool R, bool S = false>
__device__ void run_soft(const MlaParams& p, SharedBase& sh, u32 tid) {
    warpgroup_reg_alloc<128>();
    Bf16* pdst = sh.prob + (sz{tid / 64} * kH * kEl) + (sz{tid % kH} * 8);
    u32 blk = 0;
    for (Job job = first_job<R, S>(p, sh); job.valid; job = next_job<R, S>(p, sh, job)) {
        float3 st{-1e30F, 0.0F, -CUDART_INF_F};
        sh.q_empty.arrive();
#pragma unroll 1
        for (u32 k = 0; k < job.blocks; ++k, ++blk)
            softmax_step(sh, pdst, {tid, blk}, k == 0, p.scale_log2, st);
        sh.stat_empty.wait(job.wph ^ 1U);
        if (tid < kH)
            sh.row_off[tid] = st.z == -CUDART_INF_F ? -CUDART_INF_F : st.x;
        sh.row_sum[tid] = st.z == -CUDART_INF_F ? 0.0F : st.y, sh.stat_full.arrive();
    }
}
__device__ void fire_qk(SharedBase& sh, uint2 slot, bool last) {
    const u32 kv = smu(sh.kv[slot.y]);
    const u32 tc = kSCol + ((slot.x % kScS) * 64);
    tcg_fence<false>();
#pragma unroll
    for (u32 k = 0; k < 16; ++k) {
        const u64 db = smem_desc<16U, 1024U, 2U>(kv + ((k / 4) * 16384U) + ((k % 4) * 32U));
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p,%4,0;\n"
                     "tcgen05.mma.ws.cta_group::1.kind::f16 [%0],[%1],%2,%3,p,0;\n}\n" ::"r"(tc),
                     "r"(kQCol + (k * 8)), "l"(db), "r"(mma_idesc<128, UMMA::Major::K>()),
                     "r"(as<u32>(k != 0)));
    }
    umma_arrive(sh.p_full[slot.x % kScS]);
    if (last)
        umma_arrive(sh.q_empty);
}
__device__ void fire_sv(SharedBase& sh, u32 kv, bool first, bool last) {
    const u32 va = smu(sh.kv[kv]);
    tcg_fence<false>();
    for (u32 k = 0; k < 4; ++k) {
        const u64 da = smem_desc<1024U, 128U, 0U>(smu(sh.prob) + (k * 2048U));
        for (u32 n = 0; n < 2; ++n) {
            const u64 db = smem_desc<8192U, 1024U, 2U>(va + (n * 32768U) + (k * 2048U));
            asm volatile(
                "{\n.reg .pred p;\nsetp.ne.b32 p,%4,0;\n"
                "tcgen05.mma.ws.cta_group::1.kind::f16 [%0],%1,%2,%3,p,0;\n}\n" ::"r"(n * 128U),
                "l"(da), "l"(db), "r"(mma_idesc<256, UMMA::Major::MN>()),
                "r"(as<u32>(!first || k != 0)));
        }
    }
    umma_arrive(sh.kv_empty[kv]), umma_arrive(sh.so_empty);
    if (last)
        umma_arrive(sh.o_full);
}
__device__ void run_mma_prefill(const MlaParams& p, SharedBase& sh) {
    uint2 b{0, 0};
    auto do_qk = [&](const Job& j, u32 k) {
        if (k == 0)
            sh.q_full.wait(j.phase);
        const uint2 kv = slot_of<kKvS>(b.x);
        sh.kv_full[kv.x].arrive_and_expect_tx(kBK * kD * 2U), sh.kv_full[kv.x].wait(kv.y);
        fire_qk(sh, {b.x++, kv.x}, k + 1 == j.blocks);
    };
    auto do_sv = [&](const Job& j, u32 k) {
        if (k == 0)
            sh.o_empty.wait(j.phase ^ 1U);
        sh.so_full.wait(b.y & 1U), fire_sv(sh, b.y++ % kKvS, k == 0, k + 1 == j.blocks);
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
struct MmaSt {
    u32 qks, svs, qkb, svb, qkj, svj;
    bool qkd, kvarr;
};
template <bool S = false> __device__ void run_mma_retained(const MlaParams& p, SharedBase& sh) {
    Job job = first_job<true, S>(p, sh);
    const u32 nb = job.blocks;
    MmaSt m{0, 0, 0, 0, 0, 0, !job.valid, false};
    while (!m.qkd || m.svs < m.qks) {
        if (m.svs < m.qks && sh.so_full.test_wait(m.svs & 1U) &&
            (m.svb > 0 || sh.o_empty.test_wait((m.svj & 1U) ^ 1U))) {
            fire_sv(sh, m.svs++ % kKvS, m.svb == 0, m.svb + 1 == nb);
            if (++m.svb == nb)
                m.svb = 0, ++m.svj;
        } else if (!m.qkd && job.blocks == 0U) {
            if (sh.clc_full.test_wait(job.phase))
                job = next_job<true, S, false>(p, sh, job), m.qkd = !job.valid;
        } else if (!m.qkd && m.qks <= m.svs + 1 && (m.qkb > 0 || m.svj == m.qkj)) {
            const uint2 kv = slot_of<kKvS>(m.qks);
            if (!m.kvarr)
                m.kvarr = true, sh.kv_full[kv.x].arrive();
            if (sh.kv_full[kv.x].test_wait(kv.y) && (m.qkb > 0 || sh.q_full.test_wait(job.wph))) {
                fire_qk(sh, {m.qks++, kv.x}, m.qkb + 1 == nb), m.kvarr = false;
                if (++m.qkb == nb)
                    m.qkb = 0, ++m.qkj, job = next_job<true, S, false>(p, sh, job),
                    m.qkd = !job.valid;
            }
        }
    }
}
__device__ void run_prefill_masks(const MlaParams& p, SharedBase& sh, u32 lane) {
    Job job = make_job<false>(p, blockIdx.x, 0);
    for (u32 blk = 0; job.valid; job = next_job<false>(p, sh, job)) {
        const i32* r = p.indices + (sz{job.row} * p.top_k);
#pragma unroll 1
        for (u32 b = 0; b < job.blocks; ++b, ++blk) {
            const uint2 ix = slot_of<kIxS>(blk);
            sh.idx_empty[ix.x].wait(ix.y ^ 1U);
            for (u32 i = 0; i < 2; ++i) {
                const u32 pos = (b * kBK) + (i * 32) + lane;
                const i32 id = pos < job.length ? __ldg(r + pos) : -1;
                if (const u32 m = __ballot_sync(kFM, as<int>(as<u32>(id) < p.kv_rows)); lane == 0)
                    sh.valid[ix.x][i] = m;
            }
            sh.idx_full[ix.x].arrive();
        }
    }
}
__device__ void run_pre_gather(const MlaParams& p, SharedBase& s, const CUtensorMap& m, u32 w) {
    Job job = make_job<false>(p, blockIdx.x, 0);
    for (u32 blk = 0; job.valid; job = next_job<false>(p, s, job)) {
        const i32* r = p.indices + (sz{job.row} * p.top_k);
        for (u32 k = 0; k < job.blocks; ++k, ++blk) {
            int4 idx[4];
            for (u32 i = 0; i < kEl / 8; ++i)
                idx[i] =
                    (k * kBK) + (i * 16) + (w * 4) < job.length
                        ? __ldg(rc<const int4*>(r + (sz{k} * kBK) + (sz{i} * 16) + (sz{w} * 4)))
                        : int4{-1, -1, -1, -1};
            const uint2 kv = slot_of<kKvS>(blk);
            s.kv_empty[kv.x].wait(kv.y ^ 1U);
            for (u32 i = 0; i < kEl / 8; ++i) {
#pragma unroll
                for (u32 t = 0; t < kD / 64; ++t)
                    tma_gather4(
                        &m, s.kv_full[kv.x], s.kv[kv.x] + (sz{(t * kBK) + (i * 16) + (w * 4)} * 64),
                        as<int>(t * 64), idx[i], as<int64_t>(TMA::CacheHintSm90::EVICT_LAST));
            }
        }
    }
}
template <bool Fp4>
__device__ void dequant_quad(const u32* in, u32 j, u32 c, const bf2* fs, const u32* sc,
                             bf2 (&q)[4]) {
    if constexpr (Fp4) {
        u32 r[4] = {};
        asm("{\n.reg .b8 b0,b1,b2,b3;\nmov.b32 {b0,b1,b2,b3},%4;\ncvt.rn.bf16x2.e2m1x2 %0,b0;\n"
            "cvt.rn.bf16x2.e2m1x2 %1,b1;\ncvt.rn.bf16x2.e2m1x2 %2,b2;\n"
            "cvt.rn.bf16x2.e2m1x2 %3,b3;\n}\n"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
            : "r"(in[j]));
        const auto s2 = (j * 4) < 8 ? __low2bfloat162(fs[c % 2]) : __high2bfloat162(fs[c % 2]);
        for (int k = 0; k < 4; ++k)
            q[k] = __hmul2(*rc<bf2*>(&r[k]), s2);
    } else {
        u32 s = 0;
        asm("cvt.rn.bf16x2.ue8m0x2 %0,%1;"
            : "=r"(s)
            : "h"(as<uint16_t>(as<uint16_t>(rc<const u8*>(sc)[c / 2]) * 0x0101U)));
        for (u32 k = 0; k < 4; ++k) {
            u32 o = 0;
            asm("cvt.rn.bf16x2.e4m3x2 %0,%1;"
                : "=r"(o)
                : "h"(rc<const uint16_t*>(in)[(j * 4) + k]));
            q[k] = __hmul2(*rc<bf2*>(&o), *rc<bf2*>(&s));
        }
    }
}
struct DequantState {
    u32 lw, rw, ir, cr, sts[8];
    __device__ explicit DequantState(u32 tid)
        : lw(tid / 32), rw(tid % 8), ir((tid % 32) / 8), cr(((tid % 8) / 4) * 4) {
        u32 r = (lw * 16) + rw;
#pragma unroll
        for (u32 p = 0; p < 8; ++p)
            sts[p] = (r * 128U) + ((p ^ (r % 8)) * 16U);
    }
    template <class F> __device__ __forceinline__ u32 cb(u32 h) const {
        return F::kCL <= 4 ? ((ir * F::kCL) + cr) % F::kCR : (ir * F::kCL) + ((h * 4) ^ cr);
    }
    template <class F> __device__ void dequant_slot(SharedBase& sh, uint2 sl) const {
        auto* base = rc<u8*>(sh.kv[sl.x]);
        alignas(8) u32 sc[2][2];
        alignas(16) u32 in[2][8][4];
        sh.idx_empty[sl.y].arrive();
        for (u32 t = 0; t < 2; ++t) {
            const sz r = (lw * 16) + (t * 8) + rw;
            auto* rb = base + ((r / 4) * kRGB) + ((r % 4) * F::kRS);
            if constexpr (F::kFp4)
                *rc<u64*>(sc[t]) = *rc<const u64*>(rb + F::kB + (cb<F>(0) * 2));
            else if (const u32 pk = *rc<const u32*>(rb + F::kB + (ir * 4)); true)
                sc[t][0] = cr != 0 ? __byte_perm(pk, pk, 0x1032) : pk;
#pragma unroll
            for (u32 c = 0; c < F::kCL; ++c)
                asm volatile("ld.shared.b128 %0,[%1];"
                             : "=q"(*rc<__int128_t*>(in[t][c]))
                             : "r"(smu(rb + ((cb<F>(c / 4) + (c % 4)) * 16))));
        }
        NamedBarrier::arrive_and_wait(128, 7);
        for (u32 t = 0; t < 2; ++t) {
            bf2 fs[2];
#pragma unroll
            for (u32 c = 0; c < F::kCL; ++c) {
                if constexpr (F::kFp4)
                    if (c % 2 == 0)
                        asm("{\n.reg .b16 h0,h1;\nmov.b32 {h0,h1},%2;\ncvt.rn.bf16x2.e4m3x2 %0,h0;"
                            "\ncvt.rn.bf16x2.e4m3x2 %1,h1;\n}\n"
                            : "=r"(*rc<u32*>(&fs[0])), "=r"(*rc<u32*>(&fs[1]))
                            : "r"(sc[t][c / 2]));
                for (u32 j = 0; j < F::kSt; ++j) {
                    alignas(16) bf2 qd[4];
                    dequant_quad<F::kFp4>(in[t][c], j, c, fs, sc[t], qd);
                    *rc<uint4*>(base + (sz{t} * 1024) + sts[((c % F::kCp) * F::kSt) + j] +
                                (sz{(cb<F>(c / 4) / F::kCp) + ((c % 4) / F::kCp)} * kBK * 128)) =
                        *rc<const uint4*>(qd);
                }
            }
        }
        fence_view_async_shared(), sh.kv_full[sl.x].arrive();
    }
};
template <bool S = false> __device__ void run_ret_meta(const MlaParams& p, Shared<true>& s, u32 l) {
    u32 step = 0;
    for (Job job = first_job<true, S>(p, s); job.valid; job = next_job<true, S>(p, s, job)) {
        const i32* win = p.indices + (int64_t{job.row} * 128);
        const i32* ext = p.extra_indices + (int64_t{job.row} * kCK);
        auto ld = [&](u32 b, i32(&d)[2]) {
            for (u32 i = 0; i < 2; ++i)
                if (const u32 q = (b * kBK) + (i * 32) + l; q < 128U)
                    d[i] = __ldg(win + q);
                else
                    d[i] = q < 128U + kCK ? __ldg(ext + q - 128U) : -1;
        };
        i32 pref[2];
        ld(job.blk_begin, pref);
#pragma unroll 1
        for (u32 k = 0; k < job.blocks; ++k, ++step) {
            const u32 b = job.blk_begin + k;
            const uint2 ix = slot_of<kIxS>(step);
            s.idx_empty[ix.x].wait(ix.y ^ 1U);
            const i32 cur[2] = {pref[0], pref[1]};
            if (k + 1 < job.blocks)
                ld(b + 1, pref);
            for (u32 i = 0; i < 2; ++i) {
                int2 pp{0, 0};
                if (cur[i] >= 0)
                    (b >= kWB ? p.dm_glob : p.dm_swa).fast_divmod(pp.x, pp.y, cur[i]);
                const i32 str = b >= kWB ? p.glob_stride_tok : p.swa_stride_tok;
                s.decode_coords[ix.x % kIxS][(i * 32) + (l % 32)] =
                    cur[i] < 0 ? -1 : ((str * pp.x) + pp.y);
                if (const u32 m = __ballot_sync(kFM, as<int>(cur[i] >= 0)); l == 0)
                    s.valid[ix.x][i] = m;
            }
            s.idx_full[ix.x].arrive();
        }
    }
}
__device__ void issue_ret_gather(Shared<true>& s, const MlaTma& t, u32& st, u32 blk) {
    const uint2 kv = slot_of<kKvS>(st);
    const uint2 ix = slot_of<kIxS>(st);
    s.kv_empty[kv.x].wait(kv.y ^ 1U), s.idx_full[ix.x].wait(ix.y);
    if (elect_one_sync() != 0U) {
        const bool win = blk < kWB;
        auto& bar = s.raw_full[st % 2];
#pragma unroll 1
        for (u32 br = 0; br < 2; ++br) {
            int4 c[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i)
                c[i] = rc<const int4*>(s.decode_coords[ix.x])[(br * 8) + i];
#pragma unroll
            for (u32 i = 0; i < 8; ++i)
                tma_gather4(&t[win ? 0 : 1], bar, rc<u8*>(s.kv[kv.x]) + (sz{(br * 8) + i} * kRGB),
                            0, c[i], as<int64_t>(TMA::CacheHintSm90::EVICT_FIRST));
        }
        bar.arrive_and_expect_tx(kBK * (win ? KvFmt<false>::kRS : KvFmt<true>::kRS));
    }
    s.idx_empty[ix.x].arrive(), ++st;
}
template <bool S = false>
__device__ void run_rg(const MlaParams& p, Shared<true>& s, const MlaTma& t) {
    uint2 st{0, 0};
    Job nxt{};
    for (Job job = first_job<true, S>(p, s); job.valid; job = nxt) {
        if (st.x == 0U)
            issue_ret_gather(s, t, st.x, job.blk_begin);
        nxt = {};
#pragma unroll 1
        for (u32 k = 0; k < job.blocks; ++k, ++st.y) {
            if (st.y != 0U)
                s.past_raw[(st.y - 1) % 2].wait(((st.y - 1) / 2) & 1U);
            if (k + 1 == job.blocks)
                nxt = next_job<true, S>(p, s, job);
            if (k + 1 < job.blocks || nxt.valid)
                issue_ret_gather(s, t, st.x,
                                 k + 1 < job.blocks ? (job.blk_begin + k + 1) : nxt.blk_begin);
        }
    }
}
template <bool S = false>
__device__ void run_ret_dequant(const MlaParams& p, Shared<true>& s, u32 tid) {
    warpgroup_reg_alloc<128>();
    const DequantState dq(tid);
    u32 step = 0;
    for (Job job = first_job<true, S>(p, s); job.valid; job = next_job<true, S>(p, s, job)) {
#pragma unroll 1
        for (u32 k = 0; k < job.blocks; ++k, ++step) {
            const uint2 rb = slot_of<2>(step);
            s.raw_full[rb.x].wait(rb.y);
            if (elect_one_sync() != 0U)
                s.past_raw[rb.x].arrive();
            ((S ? job.blk_begin : 0U) + k) < kWB
                ? dq.dequant_slot<KvFmt<false>>(s, {step % kKvS, step % kIxS})
                : dq.dequant_slot<KvFmt<true>>(s, {step % kKvS, step % kIxS});
        }
    }
}
template <bool R, u32 H, bool S = false>
__global__ void __launch_bounds__(512, 1)
    mla_kern(__grid_constant__ const MlaParams p, __grid_constant__ const MlaTma tma) {
    extern __shared__ char mem[];
    auto& sh = *rc<Shared<R>*>(mem);
    const u32 warp = cutlass::canonical_warp_idx_sync();
    const u32 wg = __shfl_sync(kFM, threadIdx.x / 128, 0);
    setup_shared<R>(sh, tma[0], warp);
    if (wg == 0)
        run_qo<R, H, S>(p, sh, threadIdx.x % 128);
    if (wg == 3)
        run_soft<R, S>(p, sh, threadIdx.x % 128);
    if (wg == 2) {
        warpgroup_reg_dealloc<72>();
        if (warp == 8 && elect_one_sync() != 0U)
            if constexpr (R)
                run_mma_retained<S>(p, sh);
            else
                run_mma_prefill(p, sh);
        else if (warp == 9 && elect_one_sync() != 0U && !S)
            run_scheduler(sh);
        else if (warp == 10)
            if constexpr (R)
                run_ret_meta<S>(p, sh, threadIdx.x % 32);
            else
                run_prefill_masks(p, sh, threadIdx.x % 32);
        else if constexpr (R)
            if (warp == 11)
                run_rg<S>(p, sh, tma);
    }
    if (wg == 1) {
        if constexpr (R)
            run_ret_dequant<S>(p, sh, threadIdx.x % 128);
        else if (warpgroup_reg_dealloc<56>(), elect_one_sync() != 0U)
            run_pre_gather(p, sh, tma[0], warp - 4);
    }
    if constexpr (S) {
        __syncthreads();
        asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    }
}
template <u32 H>
__device__ void comb_w(const MlaParams& p, uint2 rh, float (&w)[2][kMaxSp], u32 (&ok)[2]) {
    const u32 tx = threadIdx.x;
    float m = -CUDART_INF_F;
    for (u32 s = 0; s < p.num_splits; ++s)
        w[tx][s] = __ldg(p.part_lse + (((sz{rh.x} * p.num_splits) + s) * H) + rh.y + tx),
        m = fmaxf(m, w[tx][s]);
    if (ok[tx] = as<u32>(m > -CUDART_INF_F); m <= -CUDART_INF_F)
        return;
    const float sk = p.sink != nullptr ? __ldg(p.sink + rh.y + tx) * kL2E : -CUDART_INF_F;
    const float ma = fmaxf(m, sk);
    float den = sk > -CUDART_INF_F ? exp2f(sk - ma) : 0.0F;
    for (u32 s = 0; s < p.num_splits; ++s)
        w[tx][s] = w[tx][s] > -CUDART_INF_F ? exp2f(w[tx][s] - ma) : 0.0F, den += w[tx][s];
    for (u32 s = 0; s < p.num_splits; ++s)
        w[tx][s] *= den > 0.0F ? __fdividef(1.0F, den) : 0.0F;
}
template <u32 H>
__global__ void __launch_bounds__(256) combine_kern(__grid_constant__ const MlaParams p) {
    __shared__ float sw[2][kMaxSp];
    __shared__ u32 shas[2];
    asm volatile("griddepcontrol.wait;" : : : "memory");
    if (threadIdx.x < 2)
        comb_w<H>(p, {blockIdx.x, blockIdx.y * 2}, sw, shas);
    __syncthreads();
    const u32 hd = (blockIdx.y * 2) + (threadIdx.x / 128);
    const u32 dt = (threadIdx.x % 128) / 8;
    float2 a[2] = {{0.0F, 0.0F}, {0.0F, 0.0F}};
    if (shas[threadIdx.x / 128] != 0U) {
        const sz o0 = (((sz{blockIdx.x} * p.num_splits * H) + hd) * kD) + (sz{dt} * kTS) +
                      (sz{threadIdx.x % 8} * 4);
        for (u32 s = 0; s < p.num_splits; ++s)
            if (const float ws = sw[threadIdx.x / 128][s]; ws != 0.0F) {
                const float4 v = *rc<const float4*>(p.part_o + o0 + (sz{s} * H * kD));
                a[0] = f2_op<2>({v.x, v.y}, {ws, ws}, a[0]),
                a[1] = f2_op<2>({v.z, v.w}, {ws, ws}, a[1]);
            }
        if (dt >= 14) {
            const float* t =
                p.rotary + (((dt - 14) * 16) + ((threadIdx.x % 8) * 2)) +
                (sz{p.spans[blockIdx.x].attention_phase == kDec ? blockIdx.x : 0U} * kRope);
            a[0] = rot_f2(a[0], __ldg(t), -__ldg(t + 32)),
            a[1] = rot_f2(a[1], __ldg(t + 1), -__ldg(t + 33));
        }
    }
    float am = fmaxf(fmaxf(fabsf(a[0].x), fabsf(a[0].y)), fmaxf(fabsf(a[1].x), fabsf(a[1].y)));
    for (u32 off = 4; off > 0; off >>= 1)
        am = fmaxf(am, __shfl_xor_sync(kFM, am, as<int>(off)));
    const int exp = as<int>((__float_as_uint(fmaxf(1e-4F, am) / 448.0F) - 1U) >> 23) - 126;
    const float mul = __uint_as_float(as<u32>(127 - exp) << 23);
    *rc<u32*>(p.output + out_off<H>(blockIdx.x, hd, dt * kTS) + (sz{threadIdx.x % 8} * 4)) =
        __nv_cvt_float2_to_fp8x2(f2_op<1>(a[0], {mul, mul}), __NV_SATFINITE, __NV_E4M3) |
        (u32{__nv_cvt_float2_to_fp8x2(f2_op<1>(a[1], {mul, mul}), __NV_SATFINITE, __NV_E4M3)}
         << 16U);
    if (threadIdx.x % 8 == 0)
        rc<u8*>(p.scales + (sz{blockIdx.x} * H * 4) +
                (sz{hd / kGH} * 32))[(hd % kGH) + (dt * kGH)] = as<u8>(exp + 127);
}
constexpr sz kSplitO = sz{kSplitMax} * kH * kD, kSplitL = sz{kSplitMax} * kH;
cudaError_t split_buf(int dev, float*& po, float*& pl) {
    static std::mutex mu;
    static std::array<std::unique_ptr<float, decltype([](float* p) { cudaFree(p); })>, 64> pool;
    if (dev < 0 || dev >= 64)
        return cudaErrorInvalidDevice;
    const std::scoped_lock lock(mu);
    if (auto& slot = pool[as<sz>(dev)]; !slot) {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const auto ex = cudaThreadExchangeStreamCaptureMode(&mode);
        float* buf = nullptr;
        const auto st = cudaMalloc(&buf, (kSplitO + kSplitL) * sizeof(float));
        if (ex == cudaSuccess)
            as<void>(cudaThreadExchangeStreamCaptureMode(&mode));
        if (st != cudaSuccess)
            return st;
        slot.reset(buf);
    }
    return po = pool[as<sz>(dev)].get(), pl = po + kSplitO, cudaSuccess;
}
struct MlaTmaKey {
    u64 ptr, rows, meta;
    bool operator==(const MlaTmaKey&) const = default;
    sz operator()(const MlaTmaKey& k) const noexcept {
        return k.ptr ^ (k.rows + 0x9e3779b97f4a7c15ULL + (k.ptr << 6) + (k.ptr >> 2)) ^ k.meta;
    }
};
template <bool Bf, u32 W, u32 T> cudaError_t enc_tma(CUtensorMap& m, const void* p, u64 r) {
    static std::mutex mu;
    static std::unordered_map<MlaTmaKey, CUtensorMap, MlaTmaKey> cache;
    const MlaTmaKey key{as<u64>(rc<uintptr_t>(p)), r, (u64{W} << 16) | (u64{T} << 1) | u64{Bf}};
    const std::scoped_lock lock(mu);
    if (const auto it = cache.find(key); it != cache.end())
        return m = it->second, cudaSuccess;
    const u64 ss[] = {W, r, W * (Bf ? 2ULL : 4ULL)};
    const u32 te[2][2] = {{T, 1}, {1, 1}};
    if (cuTensorMapEncodeTiled(
            &m, Bf ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
            rc<void*>(rc<CUdeviceptr>(p)), ss, ss + 2, te[0], te[1], CU_TENSOR_MAP_INTERLEAVE_NONE,
            Bf ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return (cache.size() >= 2048 ? cache.clear() : as<void>(0)), cache.emplace(key, m), cudaSuccess;
}
template <bool R, u32 H, bool S = false>
cudaError_t run_mla(MlaParams p, const MlaTma& tma, i32 r, cudaStream_t s) {
    static std::atomic<u64> ready{0};
    int dev = 0;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    if (const u64 bit = dev >= 0 && dev < 64 ? (u64{1} << as<unsigned>(dev)) : 0;
        bit == 0 || (ready.load(std::memory_order_acquire) & bit) == 0) {
        if (const auto e = cudaFuncSetAttribute(
                mla_kern<R, H, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared<R>));
            e != cudaSuccess)
            return e;
        ready.fetch_or(bit, std::memory_order_release);
    }
    if (const auto e = S ? split_buf(dev, p.part_o, p.part_lse) : cudaSuccess; e != cudaSuccess)
        return e;
    mla_kern<R, H, S><<<as<u32>(r) * (S ? p.num_splits : 1U), 512, sizeof(Shared<R>), s>>>(p, tma);
    if (const auto e = cudaGetLastError(); e != cudaSuccess || !S)
        return e;
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization,
    pdl.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t cfg{dim3(as<u32>(r), H / 2), 256, 0, s, &pdl, 1};
    return cudaLaunchKernelEx(&cfg, combine_kern<H>, p);
}
template <bool R, u32 H, i32 Cap = 74>
cudaError_t dispatch_h(MlaParams p, const MlaTma& t, i32 r, cudaStream_t s) {
    if constexpr (R)
        if (const u32 nb = kWB + ((p.top_k + kBK - 1) / kBK),
            l = r > 0 && r <= Cap ? std::min({nb, kMaxSp, kSms / as<u32>(r)}) : 2U,
            b = (nb + l - 1) / l, sp = (nb + b - 1) / b;
            (r > 0 && r <= Cap && nb >= 4 && sp > 1U) ||
            (r > as<i32>(kSms) && r <= 222 && nb >= 16 && as<u32>(r) * 2U <= kSplitMax))
            return p.num_splits = sp, run_mla<true, H, true>(p, t, r, s);
    return p.num_splits = 1U, run_mla<R, H>(p, t, r, s);
}
template <bool R> cudaError_t run_disp(MlaParams p, const MlaTma& t, int2 d, cudaStream_t s) {
    const i32 h = d.y == 0 ? as<i32>(kH) : d.y;
    if (h == 16)
        return dispatch_h<R, 16, 74>(p, t, d.x, s);
    if (h == 32)
        return dispatch_h<R, 32, 64>(p, t, d.x, s);
    return h == as<i32>(kH) ? dispatch_h<R, kH>(p, t, d.x, s) : cudaErrorInvalidValue;
}
}
cudaError_t launch_mega_prefill(const MegaPrefill& l) noexcept {
    MlaTma tma{};
    MlaParams p{};
    if (l.b.rows <= 0 || l.b.kv_rows <= 0 || l.top_k <= 0 || l.top_k % 8 != 0 ||
        enc_tma<true, kD, 64>(tma[0], l.b.kv, l.b.kv_rows) != cudaSuccess)
        return cudaErrorInvalidValue;
    p.query = as<const Bf16*>(l.b.query), p.indices = l.indices, p.lengths = l.lengths,
    p.sink = l.b.sink, p.rotary = l.b.rotary, p.output = l.b.output.values,
    p.scales = rc<u32*>(l.b.output.scales), p.scale_log2 = kPreSc, p.kv_rows = as<u32>(l.b.kv_rows);
    return p.top_k = as<u32>(l.top_k), run_disp<false>(p, tma, {l.b.rows, l.b.heads}, l.stream);
}
cudaError_t launch_retained_mla(const RetainedMla& l) noexcept {
    const auto& pl = l.b.plan;
    MlaTma tma{};
    if (enc_tma<false, KvFmt<false>::kTW, KvFmt<false>::kRW>(
            tma[0], l.win_rec, as<u64>(l.lane_count) * l.lane_records) != cudaSuccess ||
        (pl.top_k != 0 && enc_tma<false, KvFmt<true>::kTW, KvFmt<true>::kRW>(
                              tma[1], pl.cache.global,
                              as<u64>(l.b.physical_pages) * pl.cache.page_rows) != cudaSuccess))
        return cudaErrorInvalidValue;
    MlaParams p{};
    p.query = as<const Bf16*>(l.b.query), p.indices = l.win_ids, p.extra_indices = l.glob_ids,
    p.spans = l.b.spans, p.sink = l.b.sink, p.rotary = l.b.rotary, p.output = l.b.output.values,
    p.scales = rc<u32*>(l.b.output.scales), p.scale_log2 = pl.scale * kL2E,
    p.top_k = as<u32>(pl.top_k), p.swa_stride_tok = l.lane_records,
    p.glob_stride_tok = pl.top_k != 0 ? pl.cache.page_rows : 1, p.dm_swa = {l.lane_records};
    return p.dm_glob = {p.glob_stride_tok}, run_disp<true>(p, tma, {pl.rows, pl.heads}, l.stream);
}
}
