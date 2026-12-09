#include "sglang/ops/cuda_status.h"
#include "sglang/ops/sm100_host.h"
#include "sglang/ops/verify_launch.h"
#include "sglang/text/gqa/tmem_ops.cuh"
#include "sglang/text/gqa_decode_split.cuh"
#include "sglang/text/prefill_attn_sm100.h"
#include "sglang/text_attention.h"
#include <algorithm>
#include <climits>
#include <cudaTypedefs.h>
#include <limits>
#include <memory>
namespace sglang {
using namespace gqa_prefill;
using namespace gqa_prefill::tmem;
namespace {
using u16 = std::uint16_t;
using u64 = std::uint64_t;
using cu32 = cuuint32_t;
using cu64 = cuuint64_t;
using sz = std::size_t;
using up = std::uintptr_t;
using Seq = decoder::PagedPrefillSequence;
using Scratch = decoder::PairedPrefillScratch;
constexpr int P = mxfp8_page_size, FC = flash_chunk, FR = flash_rows, FK = flash_keys,
              SCGR = 4 * FC, SCEC = 32768, SRPM = 8192 - SCGR,
              SBS = decoder::staged_prefill_batch_size;
constexpr auto DT_U8 = CU_TENSOR_MAP_DATA_TYPE_UINT8, DT_U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16,
               DT_U32 = CU_TENSOR_MAP_DATA_TYPE_UINT32;
constexpr auto SW0 = CU_TENSOR_MAP_SWIZZLE_NONE, SW128 = CU_TENSOR_MAP_SWIZZLE_128B;
constexpr auto csub = consume_prefill_submission;
bool ok(const OptErr& s) {
    return s && *s == cudaSuccess;
}
template <typename F> const void* fptr(F fn) {
    return reinterpret_cast<const void*>(fn);
}
template <typename F>
CuErr load_entry(const char* name, unsigned ver, F& fn,
                 cudaDriverEntryPointQueryResult* q = nullptr) {
    void* addr = nullptr;
    const auto s = cudaGetDriverEntryPointByVersion(name, &addr, ver, cudaEnableDefault, q);
    if (s == cudaSuccess && (!q || *q == cudaDriverEntryPointSuccess))
        fn = reinterpret_cast<F>(addr);
    return s;
}
template <sz R>
CUresult enc_tile(PFN_cuTensorMapEncodeTiled_v12000 enc, CUtensorMap& m, void* src,
                  CUtensorMapDataType ty, const cu64 (&sh)[R], const cu64 (&st)[R - 1],
                  const cu32 (&box)[R], CUtensorMapSwizzle sw = SW0) {
    constexpr cu32 elem[] = {1, 1, 1};
    return enc(&m, ty, static_cast<unsigned>(R), src, sh, st, box, elem,
               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_NONE,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
struct Rng {
    up b;
    sz n, a;
    bool ok() const {
        return b != 0U && n != 0U && b % a == 0 && n <= UINTPTR_MAX - b;
    }
    bool ov(const Rng& o) const {
        return b < o.b + o.n && o.b < b + n;
    }
};
Rng rng(const void* p, sz n, sz a) {
    return {reinterpret_cast<up>(p), n, a};
}
struct StagedPages {
    int full, total;
};
struct StagedLaunch {
    const void* kernel;
    cudaLaunchConfig_t cfg;
    StagedPairMaps maps;
};
template <int N> bool valid_ranges(const Seq* seqs, Rng ks, Rng vs) {
    constexpr auto hb = channels * sizeof(Bf16);
    const auto rb = static_cast<sz>(gqa_query_heads(seqs[0].cache.kv_heads)) * hb;
    static_assert(hb % alignof(uint4) == 0 && mxfp8_payload_bytes_per_page % alignof(uint4) == 0 &&
                  mxfp8_scale_bytes_per_page % alignof(u64) == 0 &&
                  SIZE_MAX / mxfp8_payload_bytes_per_page >= INT_MAX);
    if (rb == 0 || !ks.ok() || !vs.ok() || ks.ov(vs))
        return false;
    for (int l = 0; l < N; ++l) {
        const auto& s = seqs[l];
        const auto out = rng(s.output, s.rows * rb, N > 1 ? alignof(uint4) : alignof(Bf16));
        if (!out.ok() || out.ov(ks) || out.ov(vs))
            return false;
        for (int p = 0; p < N; ++p) {
            const auto& o = seqs[p];
            const auto pgs = static_cast<sz>(o.cache.page_count);
            const auto lpg = (o.position + o.rows + P - 1) / P;
            const auto pb = pgs * gqa_payload_bytes_per_page(o.cache.kv_heads);
            const auto sb = pgs * gqa_scale_bytes_per_page(o.cache.kv_heads);
            const Rng ins[] = {
                rng(o.queries, o.rows * rb, alignof(Bf16)),
                rng(o.pages.device_pages, lpg * sizeof(std::int32_t), alignof(std::int32_t)),
                rng(o.cache.key_payload, pb, alignof(uint4)),
                rng(o.cache.value_payload, pb, alignof(uint4)),
                rng(o.cache.key_scales, sb, alignof(u64)),
                rng(o.cache.value_scales, sb, alignof(u64)),
            };
            for (const auto& in : ins)
                if (!in.ok() || in.ov(out) || in.ov(ks) || in.ov(vs))
                    return false;
            if (p < l && out.ov(rng(o.output, o.rows * rb, out.a)))
                return false;
        }
    }
    return true;
}
template <typename F> OptErr staged_entry(const char* name, unsigned ver, F& fn) {
    cudaDriverEntryPointQueryResult q{};
    if (const auto s = load_entry(name, ver, fn, &q); s != cudaSuccess)
        return flash_setup_error(s, s == cudaErrorNotSupported || s == cudaErrorSymbolNotFound);
    return fn ? OptErr{cudaSuccess} : std::nullopt;
}
OptErr staged_stream_ctx(CuSt st) {
    if ((st == nullptr) || st == cudaStreamLegacy || st == cudaStreamPerThread)
        return std::nullopt;
    PFN_cuCtxGetCurrent_v4000 get_cur = nullptr;
    PFN_cuStreamGetCtx_v9020 get_st = nullptr;
    if (const auto s = staged_entry("cuCtxGetCurrent", 4000, get_cur); !ok(s))
        return s;
    if (const auto s = staged_entry("cuStreamGetCtx", 9020, get_st); !ok(s))
        return s;
    CUcontext cur = nullptr;
    CUcontext ctx = nullptr;
    auto s = get_cur(&cur);
    if (s == CUDA_SUCCESS && (cur != nullptr))
        s = get_st(st, &ctx);
    if (s == CUDA_SUCCESS)
        return (cur != nullptr) && ctx == cur ? OptErr{cudaSuccess} : std::nullopt;
    return s == CUDA_ERROR_NOT_SUPPORTED ? std::nullopt : OptErr{ops_qwen::cuda_driver_status(s)};
}
OptErr staged_sub(CuErr s) {
    if (s == cudaSuccess)
        return s;
    if (paired_kernel_unavailable(s) || s == cudaErrorInvalidConfiguration ||
        s == cudaErrorInvalidClusterSize || s == cudaErrorLaunchOutOfResources)
        return flash_setup_error(s, true);
    return csub(s);
}
OptErr enc_staged_maps(int full_pg, int kvh, u16* ks, u16* vs, StagedPairMaps& m,
                       bool single = false, bool page = false, bool strict = false) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    if (const auto s = sm100_host::tma_encoder(enc); !ok(s))
        return s;
    constexpr cu64 wb = tmem_swizzle * sizeof(u16);
    constexpr cu64 st[] = {wb, wb * P};
    const cu64 sh[] = {tmem_swizzle, P, static_cast<cu64>(full_pg) * kvh * staged_planes};
    cu32 krows = single ? FK : pair_key_rows;
    if (page)
        krows = P;
    const cu32 kbox[] = {tmem_swizzle, krows, staged_planes};
    const cu32 vbox[] = {tmem_swizzle, FK, static_cast<cu32>(staged_planes / (single ? 1 : 2))};
    auto r = enc_tile(enc, m.keys, ks, DT_U16, sh, st, kbox, SW128);
    if (r == CUDA_SUCCESS)
        r = enc_tile(enc, m.values, vs, DT_U16, sh, st, vbox, SW128);
    if (r == CUDA_ERROR_NOT_SUPPORTED || (r == CUDA_ERROR_INVALID_VALUE && !strict))
        return std::nullopt;
    return ops_qwen::cuda_driver_status(r);
}
template <bool Strict = false> OptErr prep_single_k(const void* k, const cudaLaunchConfig_t& cfg) {
    int dev = 0;
    int blks = 0;
    cudaDeviceProp prop{};
    if (auto s = cudaGetDevice(&dev); s != cudaSuccess)
        return s;
    if (auto s = cudaGetDeviceProperties(&prop, dev); s != cudaSuccess)
        return s;
    if (prop.major != 10 || prop.minor != 0)
        return std::nullopt;
    if (const auto p = prepare_flash_kernel(k, cfg.dynamicSmemBytes, prop, !Strict); !ok(p))
        return p;
    if (const auto s = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blks, k, static_cast<int>(cfg.blockDim.x), cfg.dynamicSmemBytes);
        s != cudaSuccess)
        return Strict ? OptErr{s}
                      : flash_setup_error(s, paired_kernel_unavailable(s) ||
                                                 s == cudaErrorInvalidConfiguration ||
                                                 s == cudaErrorInvalidValue);
    return blks > 0 ? OptErr{cudaSuccess} : std::nullopt;
}
template <int N, bool Part, bool LP> bool compact_eligible(const StagedRequests<N>& reqs) {
    if constexpr (LP)
        return std::all_of(reqs.items, reqs.items + N, [](const auto& r) {
            return reinterpret_cast<up>(r.output) % alignof(uint4) == 0;
        });
    return Part || reqs.items[0].position % FC == 0;
}
template <bool CG, bool LP> OptErr check_compact_enc(OptErr enc, int pos) {
    if constexpr (LP) {
        const auto s = csub(enc.value_or(cudaSuccess));
        if (s == cudaSuccess)
            return enc;
        if (CG && pos <= SCEC - SCGR && enc == cudaErrorMemoryAllocation &&
            s == cudaErrorMemoryAllocation)
            return std::nullopt;
        return OptErr{s};
    }
    if (!enc.has_value() || *enc == cudaErrorMemoryAllocation)
        return std::nullopt;
    return enc;
}
template <int N, bool Part, bool CG, bool LP>
OptErr prep_compact(const StagedRequests<N>& reqs, const StagedPlanes& pl, int tot_pg,
                    StagedLaunch& ln) {
    if (!compact_eligible<N, Part, LP>(reqs))
        return std::nullopt;
    const int kvh = reqs.items[0].cache.kv_heads;
    const auto* k =
        (LP || Part) ? fptr(tmem_staged_page_attention<N>) : fptr(tmem_staged_single_attention<N>);
    if constexpr (LP && (CG || Part))
        if (kvh == gqa_rank_geometry.kv_heads)
            k = fptr(tmem_staged_page_attention<N, true>);
    auto cfg = ln.cfg;
    cfg.dynamicSmemBytes = LP ? sizeof(StagedPageTile) : sizeof(StagedSingleTile);
    if constexpr (LP || CG)
        cfg.blockDim.x = staged_compact_threads;
    if constexpr (!LP && Part)
        cfg.gridDim.x = (*std::max_element(reqs.rows, reqs.rows + N) + FR - 1) / FR;
    const auto p = prep_single_k<LP>(k, cfg);
    if constexpr (LP) {
        if (const auto s = csub(p.value_or(cudaSuccess)); s != cudaSuccess)
            return s;
        if (!p.has_value())
            return std::nullopt;
    } else if (!ok(p)) {
        return p;
    }
    const auto enc = check_compact_enc<CG, LP>(
        enc_staged_maps(tot_pg, kvh, pl.keys, pl.values, ln.maps, true, LP || Part, LP),
        reqs.items[0].position);
    if (!ok(enc))
        return enc;
    if (ok(enc))
        ln.kernel = k, ln.cfg = cfg;
    return enc;
}
template <int N, bool Part, bool CG, bool LP>
StagedLaunch make_launch(const StagedRequests<N>& reqs, CuSt st) {
    auto paired = (N == 1 && reqs.items[0].position % P != 0)
                      ? tmem_staged_pair_attention<true, N>
                      : tmem_staged_pair_attention<false, N>;
    auto cfg = paired_config(sizeof(StagedPairTile), gqa_head_pairs(reqs.items[0].cache), st);
    if constexpr (N > 1)
        cfg.gridDim.z = N, cfg.blockDim.x = staged_compact_threads;
    if constexpr (CG)
        cfg.gridDim.x = reqs.rows[0] / FR;
    if constexpr (Part && LP)
        cfg.gridDim.x = (reqs.rows[0] + FR - 1) / FR;
    return {fptr(paired), cfg, {}};
}
template <int N, bool Part, bool CG, bool LP>
OptErr submit_staged(StagedRequests<N>& reqs, StagedPlanes pl, StagedPages pgs, CuSt st) {
    auto ln = make_launch<N, Part, CG, LP>(reqs, st);
    OptErr p;
    if constexpr (LP || N == 4 || CG)
        p = prep_compact<N, Part, CG, LP>(reqs, pl, pgs.total, ln);
    if (p && *p != cudaSuccess)
        return p;
    if (!p) {
        if constexpr (Part || CG)
            return std::nullopt;
        if (const auto s = prepare_paired_kernel(ln.kernel, ln.cfg); !ok(s))
            return s;
        const auto enc = enc_staged_maps(pgs.full * N, reqs.items[0].cache.kv_heads, pl.keys,
                                         pl.values, ln.maps);
        if (!enc || *enc == cudaErrorMemoryAllocation)
            return std::nullopt;
        if (*enc != cudaSuccess)
            return enc;
    }
    pair_predecode<N, Part>
        <<<dim3(pgs.full, reqs.items[0].cache.kv_heads, N), channels, 0, st>>>(reqs, pl);
    const auto dec = cudaGetLastError();
    const bool strict = LP && p.has_value();
    const auto ds = strict ? csub(dec) : dec;
    if (ds != cudaSuccess)
        return strict ? OptErr{ds} : staged_sub(ds);
    void* args[] = {&reqs, &ln.maps, static_cast<void*>(&pl.invalid)};
    const auto sub = cudaLaunchKernel(ln.kernel, ln.cfg.gridDim, ln.cfg.blockDim, args,
                                      ln.cfg.dynamicSmemBytes, st);
    return strict ? OptErr{csub(sub)} : staged_sub(sub);
}
template <bool Part, bool CG, bool LP> bool valid_rows(const Seq& sq, int pos) {
    const int r = sq.rows;
    if constexpr (Part) {
        constexpr int mv = LP ? text_attention_max_tokens : 32768;
        constexpr int mr = CG ? SCGR : FC;
        if (r < 1 || r > mr || sq.position < 0 || sq.position > mv - r)
            return false;
        if constexpr (LP)
            return r >= decoder::staged_resident_min_rows ||
                   (sq.cache.kv_heads == gqa_rank_geometry.kv_heads &&
                    sq.position + r > decoder::staged_serial_min_position);
        return r >= 256;
    }
    if constexpr (CG) {
        constexpr int ctx = LP ? decoder::staged_prefill_batch_long_max_position + FC : SCEC;
        return r == SCGR && pos >= 0 && pos <= ctx - r && pos % FC == 0;
    }
    return r == FC && sq.position == pos;
}
template <int N, bool Part, bool CG, bool LP>
OptErr assemble_reqs(const Seq* seqs, StagedRequests<N>& reqs, StagedPages& pgs) {
    const int pos = seqs[0].position;
    if constexpr (!Part && !CG)
        if (pos < FC || pos > (131072 / N) - FC)
            return std::nullopt;
    for (int l = 0; l < N; ++l) {
        const auto& sq = seqs[l];
        if (sq.cache.kv_heads != seqs[0].cache.kv_heads || !valid_rows<Part, CG, LP>(sq, pos))
            return std::nullopt;
        const int cnt = (sq.position + sq.rows + (Part ? P - 1 : 0)) / P;
        reqs.rows[l] = sq.rows;
        reqs.page_base[l] = pgs.total;
        pgs.total += cnt;
        pgs.full = std::max(pgs.full, cnt);
        reqs.items[l] = {sq.cache, sq.pages.device_pages, sq.position, sq.queries, sq.output};
        if (const auto s = validate_paired_request(reqs.items[l], sq.pages, sq.rows); !ok(s))
            return s;
    }
    return cudaSuccess;
}
template <int N, bool Part = false, bool CG = false, bool LP = false>
OptErr launch_staged(const Seq* seqs, CuSt st, Scratch sc) {
    if (!rng(sc.keys, sc.key_bytes, 1).ok() || !rng(sc.values, sc.value_bytes, 1).ok())
        return std::nullopt;
    StagedRequests<N> reqs{};
    StagedPages pgs{};
    if (const auto s = assemble_reqs<N, Part, CG, LP>(seqs, reqs, pgs); !ok(s))
        return s;
    if (const auto p = cudaPeekAtLastError(); p != cudaSuccess)
        return p;
    const auto ph = static_cast<sz>(pgs.total) * seqs[0].cache.kv_heads;
    const auto el = ph * staged_head_elements;
    const auto db = el * sizeof(u16);
    const auto vb = db + (ph * sizeof(int));
    static_assert(staged_alignment % alignof(int) == 0);
    void* kst = sc.keys;
    void* vst = sc.values;
    auto* ks = static_cast<u16*>(std::align(staged_alignment, db, kst, sc.key_bytes));
    auto* vs = static_cast<u16*>(std::align(staged_alignment, vb, vst, sc.value_bytes));
    cudaStreamCaptureStatus cap{};
    if (!ks || !vs)
        return std::nullopt;
    if (const auto s = cudaStreamIsCapturing(st, &cap); s != cudaSuccess)
        return s;
    if (cap != cudaStreamCaptureStatusNone)
        return std::nullopt;
    if constexpr (N > 1)
        if (const auto s = staged_stream_ctx(st); !ok(s))
            return s;
    if (!valid_ranges<N>(seqs, rng(ks, db, staged_alignment), rng(vs, vb, staged_alignment)))
        return std::nullopt;
    return submit_staged<N, Part, CG, LP>(reqs, {ks, vs, reinterpret_cast<int*>(vs + el)}, pgs, st);
}
}
namespace gqa_prefill::tmem {
CuErr consume_prefill_submission(CuErr s) {
    const auto r = cudaGetLastError();
    return (s == cudaSuccess ||
            (!ops_qwen::terminal_cuda_error(s) && ops_qwen::terminal_cuda_error(r)))
               ? r
               : s;
}
OptErr encode_pair_maps(Mxfp8KvCache c, PairMaps& m) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    if (const auto s = sm100_host::tma_encoder(enc); !ok(s))
        return s;
    const cu64 w = static_cast<cu64>(c.kv_heads) * channels;
    const cu64 st[] = {w, w * FK};
    const cu64 sh[] = {w, FK, static_cast<cu64>(c.page_count) * pair_page_halves};
    const cu64 ssh[] = {pair_scale_bytes / 4, static_cast<cu64>(c.page_count) * c.kv_heads};
    constexpr cu64 sst[] = {pair_scale_bytes};
    constexpr cu32 kbox[] = {channels, pair_key_rows, pair_page_halves};
    constexpr cu32 vbox[] = {pair_value_channels, FK, pair_page_halves};
    constexpr cu32 sbox[] = {pair_scale_bytes / 4, 1};
    auto r = enc_tile(enc, m.keys, c.key_payload, DT_U8, sh, st, kbox);
    if (r == CUDA_SUCCESS)
        r = enc_tile(enc, m.values, c.value_payload, DT_U8, sh, st, vbox, SW128);
    if (r == CUDA_SUCCESS)
        r = enc_tile(enc, m.key_scales, c.key_scales, DT_U32, ssh, sst, sbox);
    if (r == CUDA_SUCCESS)
        r = enc_tile(enc, m.value_scales, c.value_scales, DT_U32, ssh, sst, sbox);
    return sm100_host::driver_status_or_skip(r);
}
OptErr encode_flash_maps(Mxfp8KvCache c, CUtensorMap& km, CUtensorMap& vm, bool aut) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    if (const auto s = load_entry("cuTensorMapEncodeTiled", 12000, enc); s != cudaSuccess)
        return flash_setup_error(s, aut && s == cudaErrorNotSupported);
    if (enc == nullptr)
        return std::nullopt;
    constexpr cu32 tile[] = {channels, FK};
    const cu64 st[] = {static_cast<cu64>(c.kv_heads) * channels};
    const cu64 sh[] = {st[0], static_cast<cu64>(c.page_count) * P};
    auto r = enc_tile(enc, km, c.key_payload, DT_U8, sh, st, tile);
    if (r == CUDA_SUCCESS)
        r = enc_tile(enc, vm, c.value_payload, DT_U8, sh, st, tile);
    return aut ? sm100_host::driver_status_or_skip(r)
               : OptErr{r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue};
}
}
OptErr launch_staged_tmem_prefill(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const Bf16* qs,
                                  Bf16* out, CuSt st, Scratch sc) {
    if (pos > 31744)
        return std::nullopt;
    const Seq sq{c, p, pos, FC, qs, out};
    return launch_staged<1>(&sq, st, sc);
}
OptErr launch_causal_group_staged_tmem_prefill(const Seq& sq, CuSt st, Scratch sc) {
    constexpr int last_s = SCEC - SCGR;
    if (sq.position > last_s ||
        (sq.cache.kv_heads == gqa_rank_geometry.kv_heads && sq.position >= SRPM)) {
        if (const auto s = launch_staged<1, false, true, true>(&sq, st, sc))
            return csub(*s);
        if (sq.position > last_s)
            return std::nullopt;
    }
    const auto s = launch_staged<1, false, true>(&sq, st, sc);
    return s && *s != cudaSuccess ? OptErr{csub(*s)} : s;
}
OptErr decoder::try_batched_staged_paged_prefill(const Seq* seqs, int n, CuSt st, Scratch sc) {
    if ((seqs == nullptr) || n != SBS || seqs[0].position % FC != 0 ||
        seqs[0].position < staged_prefill_batch_min_position ||
        seqs[0].position > staged_prefill_batch_max_position)
        return std::nullopt;
    return launch_staged<SBS>(seqs, st, sc);
}
OptErr decoder::try_long_staged_paged_prefill(const Seq* seqs, int n, CuSt st, Scratch sc) {
    if ((seqs == nullptr) || (n != 1 && n != 2 && n != SBS) || seqs[0].position % FC != 0 ||
        seqs[0].position <= staged_prefill_batch_max_position ||
        seqs[0].position > staged_prefill_batch_long_max_position)
        return std::nullopt;
    if (n == SBS)
        return launch_staged<SBS>(seqs, st, sc);
    return n == 2 ? launch_staged<2, false, false, true>(seqs, st, sc)
                  : launch_staged<1, false, false, true>(seqs, st, sc);
}
OptErr decoder::try_long_serial_staged_paged_prefill(const Seq& sq, CuSt st, Scratch sc) {
    return (sq.cache.kv_heads == gqa_rank_geometry.kv_heads &&
            wants_long_serial_staging(sq.position, sq.rows))
               ? try_resident_staged_paged_prefill(sq, st, sc)
               : std::nullopt;
}
OptErr decoder::try_resident_staged_paged_prefill(const Seq& sq, CuSt st, Scratch sc) {
    return sq.position < staged_resident_min_position
               ? std::nullopt
               : launch_staged<1, true, true, true>(&sq, st, sc);
}
OptErr launch_partial_staged_tmem_prefill(const Seq* seqs, int n, CuSt st, Scratch sc) {
    return ((seqs == nullptr) || n != SBS) ? std::nullopt : launch_staged<SBS, true>(seqs, st, sc);
}
bool gqa_geometry_valid(GqaGeometry g) {
    return g.query_heads == mxfp8_queries_per_kv_head * g.kv_heads &&
           (g.kv_heads == mxfp8_kv_heads || g.kv_heads == mxfp8_kv_heads / 2);
}
bool gqa_geometry_matches(GqaGeometry g, const Mxfp8KvCache& c) {
    return gqa_geometry_valid(g) && g.kv_heads == c.kv_heads;
}
int gqa_head_pairs(const Mxfp8KvCache& c) {
    return gqa_query_heads(c.kv_heads) / 2;
}
namespace gqa_decode {
bool supports_eager_wide_split(int pos) {
    return (pos / split_chunk_tokens) + 1 <= 10 * split_count(pos);
}
bool valid_buffers(const decoder::PagedDecodeBuffers& b) {
    const auto s = reinterpret_cast<up>(b.scratch);
    return (b.queries != nullptr) && (b.output != nullptr) && s != 0U && s % alignof(Partial) == 0;
}
}
namespace decoder {
bool cache_covers(Mxfp8KvCache c, Mxfp8PageTable p, std::int64_t tok) {
    if (tok <= 0 || tok > std::numeric_limits<int>::max())
        return false;
    const auto last = (tok - 1) / P;
    return last < c.page_count && last < p.page_count && (p.device_pages != nullptr) &&
           (c.key_payload != nullptr) && (c.value_payload != nullptr) &&
           (c.key_scales != nullptr) && (c.value_scales != nullptr);
}
bool wants_long_serial_staging(int pos, int rows) {
    return rows >= staged_serial_min_rows && rows <= 1024 && pos >= 0 &&
           pos <= staged_serial_max_tokens - rows && pos + rows > staged_serial_min_position;
}
}
}
