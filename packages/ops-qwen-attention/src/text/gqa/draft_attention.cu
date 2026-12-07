#include "sglang/ops/verify_launch.h"
#include "sglang/text/gqa/decode_kernels.cuh"
#include <algorithm>
#include <array>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace sglang {
using namespace gqa_device;
using decoder::cache_covers;
using decoder::DraftAttentionRow;
using decoder::PagedDecodeLane;
namespace {
using i32 = std::int32_t;
using i64 = std::int64_t;
using u32 = std::uint32_t;
using bf16 = __nv_bfloat16;
using sz = std::size_t;
using pd = std::ptrdiff_t;
constexpr int G = mxfp8_group_size, MG = mxfp8_groups, D = mxfp8_head_dim, P = mxfp8_page_size;
constexpr int Q = queries_per_kv_head, RT = replay_tile, VRC = vector_replay_channels;
constexpr int VRT = vector_replay_threads, RC = replay_channels, MVR = text_gdn_max_verify_rows;
constexpr int DSC = 4096, DRG = D / VRC, DCS = VRC + 2, DCPH = DRG * DCS;
static_assert(DSC % P == 0);
constexpr int WW = VRT / G, WVT = WW / 2, WT = WVT * RT, WTILES = DSC / RT;
struct ReplayValues {
    int first, count, head, group;
};
using ReplayValueTiles = float[WVT][RT][VRC];
struct ReplayFactors {
    float2 factors[DSC];
    float maxima[WTILES + 1];
    bool unordered_tile[WTILES], unit_tile[WTILES];
};
struct ReplayThread {
    int warp, lane;
};
template <bool Full>
__device__ __forceinline__ void load_wide_values(Mxfp8KvCache c, const i32* pages, ReplayValues sp,
                                                 ReplayValueTiles& out) {
    constexpr int vecs = VRC / 4;
    constexpr int sc_st = (P / G) * MG;
    const int th = static_cast<int>(threadIdx.x);
    const int vec = th % vecs;
    const int pg = pages[sp.first / P];
    const int ip = sp.first % P;
    const int pay_st = c.kv_heads * D;
    const auto pay =
        payload_offset(c.kv_heads, pg, ip, sp.head) + static_cast<sz>((sp.group * VRC) + (vec * 4));
    const auto sc = scale_offset(c.kv_heads, {pg, ip, sp.head, sp.group});
    for (int i = th / vecs; i < WT; i += VRT / vecs) {
        if (!Full && i >= sp.count)
            continue;
        const auto raw =
            *reinterpret_cast<const u32*>(c.value_payload + pay + static_cast<pd>(i * pay_st));
        const auto ex = c.value_scales[sc + static_cast<sz>(((i % G) * sc_st) + ((i / G) * MG))];
        *reinterpret_cast<float4*>(&out[i / RT][i % RT][static_cast<pd>(vec) * 4]) =
            make_float4(decode_e8m0(raw, ex), decode_e8m0(raw >> 8, ex), decode_e8m0(raw >> 16, ex),
                        decode_e8m0(raw >> 24, ex));
    }
}
template <bool Unit>
__device__ float replay_wide_channel(const float (&vals)[RT][VRC], const float2* w, int lane,
                                     float sum) {
#pragma unroll
    for (int i = 0; i < RT; ++i)
        sum = fmaf(w[i].y, vals[i][lane], Unit ? sum : w[i].x * sum);
    return sum;
}
__device__ __forceinline__ void summarize_tiles(const float* sc, int n, ReplayThread id,
                                                ReplayFactors& c) {
    const int tiles = (n + RT - 1) / RT;
    for (int t = id.warp; t < tiles; t += WW) {
        const int pos = (t * RT) + id.lane;
        float m = pos < n ? sc[pos] : -CUDART_INF_F;
        const bool unord = __any_sync(warp_mask, int{isnan(m)}) != 0;
#pragma unroll
        for (int d = 16; d > 0; d /= 2)
            m = fmaxf(m, __shfl_xor_sync(warp_mask, m, d));
        if (id.lane == 0) {
            c.maxima[t + 1] = m;
            c.unordered_tile[t] = unord;
        }
    }
}
__device__ __forceinline__ void init_factors(const float* sc, int n, ReplayThread id,
                                             ReplayFactors& c) {
    const int tiles = (n + RT - 1) / RT;
    for (int t = id.warp; t < tiles; t += WW) {
        const int first = t * RT;
        const int avail = min(RT, n - first);
        const float s = id.lane < avail ? sc[first + id.lane] : -CUDART_INF_F;
        float m = c.maxima[t];
        const bool unit = replay_tile_weights(s, c.factors + first, avail, id.lane, m);
        if (id.lane == 0)
            c.unit_tile[t] = unit;
    }
}
__device__ __forceinline__ float apply_factors(const ReplayValueTiles& vals, const ReplayFactors& c,
                                               ReplayChannel ch, int first, float wsum) {
#pragma unroll
    for (int t = 0; t < WVT; ++t) {
        const int off = t * RT;
        const int avail = ch.count - off;
        if (avail <= 0)
            break;
        const auto* w = c.factors + first + off;
        const bool unit = c.unit_tile[(first / RT) + t];
        if (avail >= RT)
            wsum = unit ? replay_wide_channel<true>(vals[t], w, ch.lane, wsum)
                        : replay_wide_channel<false>(vals[t], w, ch.lane, wsum);
        else
            wsum = unit ? replay_vector_channel<true>(vals[t], w, {avail, ch.lane}, wsum)
                        : replay_vector_channel<false>(vals[t], w, {avail, ch.lane}, wsum);
    }
    return wsum;
}
__device__ void prefix_maxima(ReplayFactors& f, int tiles) {
    float m = f.maxima[0];
    for (int t = 1; t <= tiles; ++t) {
        if (!isfinite(m) || f.unordered_tile[t - 1] || f.maxima[t] > m)
            m = fmaxf(m, f.maxima[t]);
        f.maxima[t] = m;
    }
}
__device__ float advance_mass(float mass, const float2* fa, int cnt) {
    if (cnt != WT)
        return replay_tile_mass(mass, fa, cnt);
#pragma unroll
    for (int i = 0; i < WT; ++i) {
        mass = fmaf(fa[i].x, mass, fa[i].y);
    }
    return mass;
}
__global__ void draft_range_replay_wide(Mxfp8KvCache c, const i32* pages, int n, const float* sc,
                                        float* state, bool init, bool last, bf16* out) {
    static_assert(P % WT == 0);
    __shared__ alignas(16) ReplayValueTiles vtiles;
    __shared__ ReplayFactors f;
    __shared__ float denom;
    const int head = static_cast<int>(blockIdx.x);
    const int grp = static_cast<int>(blockIdx.y);
    const int th = static_cast<int>(threadIdx.x);
    const int tiles = (n + RT - 1) / RT;
    const ReplayThread id{th / G, th % G};
    auto* carry = state + static_cast<pd>(((head * DRG) + grp) * DCS);
    sc += static_cast<pd>(head * DSC);
    if (th == 0)
        f.maxima[0] = init ? -CUDART_INF_F : carry[VRC];
    summarize_tiles(sc, n, id, f);
    __syncthreads();
    if (th == 0)
        prefix_maxima(f, tiles);
    __syncthreads();
    init_factors(sc, n, id, f);
    __syncthreads();
    float mass = init ? 0.0F : carry[VRC + 1];
    float wsum = id.warp == 0 && !init ? carry[id.lane] : 0.0F;
    for (int first = 0; first < n; first += WT) {
        const int cnt = min(WT, n - first);
        const ReplayValues sp{first, cnt, head / Q, grp};
        if (cnt == WT)
            load_wide_values<true>(c, pages, sp, vtiles);
        else
            load_wide_values<false>(c, pages, sp, vtiles);
        __syncthreads();
        if (id.warp == 0)
            wsum = apply_factors(vtiles, f, {cnt, id.lane}, first, wsum);
        if (th == VRC)
            mass = advance_mass(mass, f.factors + first, cnt);
        __syncthreads();
    }
    if (th == VRC)
        denom = mass;
    __syncthreads();
    if (id.warp != 0)
        return;
    if (last) {
        out[row_offset(0, gqa_query_heads(c.kv_heads), head) + (static_cast<sz>(grp) * VRC) +
            id.lane] = __float2bfloat16_rn(wsum / denom);
    } else {
        carry[id.lane] = wsum;
        if (id.lane == 0) {
            carry[VRC] = f.maxima[tiles];
            carry[VRC + 1] = denom;
        }
    }
}
__global__ void recompute_replay_kernel(Mxfp8KvCache c, const i32* pages, int pos, const bf16* qs,
                                        bf16* out) {
    ordered_replay(c, pages, pos, qs, out);
}
bool valid_draft_attention(const DraftAttentionRow& r, i64 vis) {
    return (r.queries != nullptr) && (r.output != nullptr) && cache_covers(r.cache, r.pages, vis) &&
           gqa_geometry_valid({gqa_query_heads(r.cache.kv_heads), r.cache.kv_heads});
}
bool draft_split_workspace(const DraftAttentionRow& r, i64 vis) {
    static_assert(sizeof(float) * mxfp8_query_heads * (DSC + DCPH) >=
                  sizeof(gqa_decode::Partial) * gqa_decode::max_splits * mxfp8_query_heads);
    return (r.workspace.scores != nullptr) && vis > decoder::target_split_first_position &&
           vis <= text_attention_max_tokens && r.workspace.capacity >= DSC + DCPH;
}
std::optional<PagedDecodeLane> bind_online_draft(const DraftAttentionRow& r) {
    const PagedDecodeLane l{
        r.cache,
        r.pages,
        r.position,
        {r.queries, r.output, r.workspace.scores},
    };
    return gqa_decode::valid_buffers(l.buffers) && gqa_decode::tensor_aligned(l) ? std::optional{l}
                                                                                 : std::nullopt;
}
std::optional<cudaError_t> try_grouped_draft_attention(const DraftAttentionRow* rows,
                                                       cudaStream_t stream) {
    constexpr int n = decoder::draft_attention_batch_rows;
    static_assert(n <= decoder::target_split_eager_max_rows && n % decoder::draft_wave_rows == 0);
    gqa_decode::EagerTargetBatch b{{}, text_attention_max_tokens};
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[i];
        const i64 vis = static_cast<i64>(r.position) + 1;
        if (r.position < gqa_decode::long_min_position || !valid_draft_attention(r, vis) ||
            !draft_split_workspace(r, vis) ||
            (i != 0 && r.cache.kv_heads != rows[0].cache.kv_heads))
            return std::nullopt;
        const auto l = bind_online_draft(r);
        if (!l)
            return std::nullopt;
        b.lanes[i] = *l;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (const auto s = cudaStreamIsCapturing(stream, &cap); s != cudaSuccess)
        return s;
    if (cap != cudaStreamCaptureStatusNone)
        return std::nullopt;
    const auto sp = gqa_decode::launch_multistage(b, n, stream);
    return sp == cudaSuccess ? combine_target_batch(b, n, stream) : sp;
}
}
std::optional<cudaError_t> decoder::try_chunked_ordered_gqa(Mxfp8KvCache c, Mxfp8PageTable p,
                                                            int pos, const bf16* qs, bf16* out,
                                                            ExactGqaWorkspace ws,
                                                            cudaStream_t stream) {
    const i64 vis = static_cast<i64>(pos) + 1;
    if (vis <= ws.capacity || vis > text_attention_max_tokens || (ws.scores == nullptr) ||
        ws.capacity < DSC + DCPH)
        return std::nullopt;
    if ((qs == nullptr) || (out == nullptr) || !cache_covers(c, p, vis))
        return cudaErrorInvalidValue;
    const int heads = gqa_query_heads(c.kv_heads);
    auto* carry = ws.scores + (static_cast<pd>(heads) * DSC);
    ws.capacity = DSC;
    for (int first = 0; first < static_cast<int>(vis); first += DSC) {
        const auto* rpages = p.device_pages + (first / P);
        const int cnt = std::min(DSC, static_cast<int>(vis) - first);
        if (const auto s = launch_draft_range_scores(c, rpages, cnt, qs, ws, stream);
            s != cudaSuccess)
            return s;
        draft_range_replay_wide<<<dim3(heads, DRG), VRT, 0, stream>>>(
            c, rpages, cnt, ws.scores, carry, first == 0, cnt == static_cast<int>(vis) - first,
            out);
        if (const auto s = cudaGetLastError(); s != cudaSuccess)
            return s;
    }
    return cudaSuccess;
}
namespace {
cudaError_t mtp_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const bf16* qs, bf16* out,
                              decoder::ExactGqaWorkspace ws, cudaStream_t stream, GqaGeometry geo) {
    constexpr int max_tiled = 2 * P;
    const i64 vis = static_cast<i64>(pos) + 1;
    if ((qs == nullptr) || (out == nullptr) || !cache_covers(c, p, vis) ||
        !gqa_geometry_matches(geo, c))
        return cudaErrorInvalidValue;
    if (vis > max_tiled && (ws.scores != nullptr) && vis <= ws.capacity) {
        ws.capacity = static_cast<int>(vis);
        return launch_draft_vector_attention(c, p.device_pages, pos, qs, out, ws, stream);
    }
    if (const auto s = decoder::try_chunked_ordered_gqa(c, p, pos, qs, out, ws, stream))
        return *s;
    if (vis < 8 || vis > max_tiled)
        return mxfp8_gqa_attention(c, p, static_cast<int>(vis), pos, 1, qs, out, stream, geo);
    recompute_replay_kernel<<<dim3(gqa_query_heads(c.kv_heads), D / RC), replay_threads, 0,
                              stream>>>(c, p.device_pages, pos, qs, out);
    return cudaGetLastError();
}
cudaError_t launch_draft_wave(const DraftAttentionRow* rows, int n, cudaStream_t stream) {
    using namespace decoder;
    if ((rows == nullptr) || n <= 0 || n > draft_wave_rows)
        return cudaErrorInvalidValue;
    PagedDecodeLane online[draft_wave_rows];
    int on = 0;
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[i];
        const i64 vis = static_cast<i64>(r.position) + 1;
        if (!valid_draft_attention(r, vis) || r.cache.kv_heads != rows[0].cache.kv_heads)
            return cudaErrorInvalidValue;
        if (draft_split_workspace(r, vis))
            if (const auto l = bind_online_draft(r)) {
                online[on++] = *l;
                continue;
            }
        if (const auto s =
                mtp_gqa_attention(r.cache, r.pages, r.position, r.queries, r.output, r.workspace,
                                  stream, {gqa_query_heads(r.cache.kv_heads), r.cache.kv_heads});
            s != cudaSuccess)
            return s;
    }
    return on > 0 ? target_split_gqa(online, on, text_attention_max_tokens, stream) : cudaSuccess;
}
}
cudaError_t decoder::mtp_gqa_attention_batch(const DraftAttentionRow* rows, int n,
                                             cudaStream_t stream) {
    if ((rows == nullptr) || n != draft_attention_batch_rows)
        return launch_draft_wave(rows, n, stream);
    if (const auto s = try_grouped_draft_attention(rows, stream))
        return *s;
    for (int first = 0; first < n; first += draft_wave_rows)
        if (const auto s = launch_draft_wave(rows + first, draft_wave_rows, stream);
            s != cudaSuccess)
            return s;
    return cudaSuccess;
}
namespace {
struct LiveVerifyBatch {
    static constexpr int end = text_attention_max_tokens;
    static constexpr int position_bound = decoder::target_split_first_position;
    const PagedDecodeLane* reads;
    int indices[2 * decoder::sm100_wide_draft_lanes * MVR];
};
__device__ const PagedDecodeLane& verify_lane(const gqa_decode::EagerTargetBatch& b) {
    return b.lanes[blockIdx.z];
}
__device__ const PagedDecodeLane& verify_lane(const LiveVerifyBatch& b) {
    return b.reads[b.indices[blockIdx.z]];
}
template <typename Batch>
__device__ bool verify_head(const Batch& in, const PagedDecodeLane& l, int head, int heads) {
    return !decoder::target_split_position(l.position, in.end) && gqa_decode::readable(l) &&
           head < gqa_query_heads(l.cache.kv_heads) && gqa_query_heads(l.cache.kv_heads) <= heads &&
           l.position < in.position_bound;
}
template <typename Batch, int H>
__global__ void verify_scores_kernel(const __grid_constant__ Batch in) {
    const auto& l = verify_lane(in);
    if (verify_head(in, l, blockIdx.y * H, gridDim.y * H))
        exact_scores<H>(l.cache, l.pages.device_pages, l.position, l.buffers.queries,
                        {static_cast<float*>(l.buffers.scratch), in.position_bound});
}
template <typename Batch, int H>
__global__ void verify_replay_kernel(const __grid_constant__ Batch in) {
    const auto& l = verify_lane(in);
    if (verify_head(in, l, blockIdx.x * H, gridDim.x * H))
        vector_replay_body<H>(l.cache, l.pages.device_pages, l.position,
                              {static_cast<float*>(l.buffers.scratch), in.position_bound},
                              l.buffers.output, blockIdx.x * H, blockIdx.y);
}
template <int H, typename Batch>
cudaError_t launch_verify_width(Batch& b, int n, cudaStream_t stream, int heads) {
    const int blks = std::min(32, (b.position_bound + score_warps) / score_warps);
    const int grps = heads / H;
    verify_scores_kernel<Batch, H><<<dim3(blks, grps, n), score_warps * G, 0, stream>>>(b);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    verify_replay_kernel<Batch, H><<<dim3(grps, DRG, n), VRT, 0, stream>>>(b);
    return cudaGetLastError();
}
template <typename Batch>
cudaError_t launch_verify(Batch& b, int n, int heads, cudaStream_t stream) {
    return heads == gqa_rank_geometry.query_heads ? launch_verify_width<2>(b, n, stream, heads)
                                                  : launch_verify_width<1>(b, n, stream, heads);
}
using VerifyRequestIds = std::array<const void*, decoder::target_split_eager_max_rows>;
struct VerifyRows {
    int rows[MVR]{}, count = 0;
};
struct VerifyGroups {
    VerifyRows groups[decoder::target_split_eager_max_rows]{};
    int count = 0;
    void add(int row, const void* req, VerifyRequestIds& ids) {
        int g = 0;
        while (g < count && (ids[g] != req || groups[g].count == MVR))
            ++g;
        if (g == count)
            ids[count++] = req;
        groups[g].rows[groups[g].count++] = row;
    }
};
template <typename In> struct SharedVerifyBatch {
    In input;
    VerifyGroups selection;
};
struct BoundVerifyBatch {
    static constexpr int end = text_attention_max_tokens;
    static constexpr int position_bound = decoder::target_split_first_position;
    const PagedDecodeLane* reads;
};
__device__ const PagedDecodeLane& verify_row(const gqa_decode::EagerTargetBatch& in, int i) {
    return in.lanes[i];
}
__device__ const PagedDecodeLane& verify_row(const BoundVerifyBatch& in, int i) {
    return in.reads[i];
}
template <typename In>
__global__ void shared_verify_scores(const __grid_constant__ SharedVerifyBatch<In> b) {
    const auto& grp = b.selection.groups[blockIdx.z];
    const auto& in = b.input;
    const int th = static_cast<int>(threadIdx.x);
    const int lane = th % G;
    const int head = static_cast<int>(blockIdx.y);
    const int kvh = head / Q;
    const int first = (static_cast<int>(blockIdx.x) * score_warps) + (th / G);
    const int stride = static_cast<int>(gridDim.x) * score_warps;
    const auto newest = verify_row(in, grp.rows[grp.count - 1]);
    if (!verify_head(in, newest, head, gridDim.y) || first > newest.position)
        return;
    float qs[MVR][MG];
    float* scs[MVR];
    int pos[MVR];
    for (int r = 0; r < grp.count; ++r) {
        const auto v = verify_row(in, grp.rows[r]);
        load_query(gqa_query_heads(v.cache.kv_heads), v.buffers.queries, {head, lane}, qs[r]);
        scs[r] = static_cast<float*>(v.buffers.scratch) + (head * in.position_bound);
        pos[r] = v.position;
    }
    for (int i = first; i <= newest.position; i += stride) {
        const int pg = newest.pages.device_pages[i / P];
        const int tok = i % P;
        const auto pay = payload_offset(newest.cache.kv_heads, pg, tok, kvh) + lane;
        const auto sc = scale_offset(newest.cache.kv_heads, {pg, tok, kvh});
        float k[MG];
#pragma unroll
        for (int c = 0; c < MG; ++c)
            k[c] = decode_e8m0(newest.cache.key_payload[pay + (c * G)],
                               newest.cache.key_scales[sc + c]);
        for (int r = 0; r < grp.count; ++r) {
            if (i > pos[r])
                continue;
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < MG; ++c) {
                const float prod = warp_sum(qs[r][c] * k[c]);
                if (lane == 0)
                    dot += prod;
            }
            if (lane == 0)
                scs[r][i] = dot * softmax_scale;
        }
    }
}
template <typename In>
__global__ void shared_verify_values(const __grid_constant__ SharedVerifyBatch<In> b) {
    __shared__ alignas(16) float vals[RT][VRC];
    __shared__ float2 w[MVR][RT];
    __shared__ float denoms[MVR];
    const auto& grp = b.selection.groups[blockIdx.z];
    const auto& in = b.input;
    const int th = static_cast<int>(threadIdx.x);
    const int lane = th % G;
    const int row = th / G;
    const int head = static_cast<int>(blockIdx.x);
    const int ch = static_cast<int>(blockIdx.y);
    const auto newest = verify_row(in, grp.rows[grp.count - 1]);
    if (!verify_head(in, newest, head, gridDim.x))
        return;
    const auto v = row < grp.count ? verify_row(in, grp.rows[row]) : newest;
    const auto* sc = static_cast<float*>(v.buffers.scratch) + (head * in.position_bound);
    float wsum = 0.0F;
    float mx = -CUDART_INF_F;
    float mass = 0.0F;
    for (int first = 0; first <= newest.position; first += RT) {
        const int last_n = min(RT, newest.position - first + 1);
        const int cnt = min(RT, v.position - first + 1);
        if (th < VRT)
            load_replay_values(newest.cache, newest.pages.device_pages[first / P], first % P,
                               head / Q, {ch, last_n}, vals);
        const bool act = row < grp.count && cnt > 0;
        const float s = act && lane < cnt ? sc[first + lane] : -CUDART_INF_F;
        const bool unit = act && replay_tile_weights(s, w[row], cnt, lane, mx);
        __syncthreads();
        if (act)
            wsum = unit ? replay_vector_channel<true>(vals, w[row], {cnt, lane}, wsum)
                        : replay_vector_channel<false>(vals, w[row], {cnt, lane}, wsum);
        if (row == MVR && lane < grp.count) {
            const auto dv = verify_row(in, grp.rows[lane]);
            mass = replay_tile_mass(mass, w[lane], min(RT, dv.position - first + 1));
            denoms[lane] = mass;
        }
        __syncthreads();
    }
    if (row < grp.count)
        v.buffers.output[row_offset(0, gqa_query_heads(newest.cache.kv_heads), head) + (ch * VRC) +
                         lane] = __float2bfloat16_rn(wsum / denoms[row]);
}
template <typename In>
cudaError_t launch_shared_verify(SharedVerifyBatch<In>& b, int heads, cudaStream_t stream) {
    const int blks = std::min(32, (b.input.position_bound + score_warps) / score_warps);
    const int grps = b.selection.count;
    shared_verify_scores<In><<<dim3(blks, heads, grps), score_warps * G, 0, stream>>>(b);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    shared_verify_values<In><<<dim3(heads, D / VRC, grps), (MVR + 1) * G, 0, stream>>>(b);
    return cudaGetLastError();
}
}
bool decoder::short_verify_supported(const PagedDecodeLane* lanes, int n) {
    if ((lanes == nullptr) || n < 1 || n > target_split_eager_max_rows)
        return false;
    int bound = 0;
    int kvh = 0;
    for (int i = 0; i < n; ++i) {
        const auto& l = lanes[i];
        if (l.position >= target_split_first_position || !gqa_decode::readable(l) ||
            !gqa_decode::valid_buffers(l.buffers))
            return false;
        bound = std::max<int>(bound, l.position + 1);
        kvh = std::max<int>(kvh, l.cache.kv_heads);
    }
    return static_cast<sz>(bound) * gqa_query_heads(kvh) * sizeof(float) <=
           paged_decode_scratch_bytes;
}
cudaError_t decoder::short_verify_gqa(const PagedDecodeLane* lanes, int n, cudaStream_t stream) {
    if (!short_verify_supported(lanes, n))
        return cudaErrorInvalidValue;
    gqa_decode::EagerTargetBatch b{};
    int kvh = 0;
    for (int i = 0; i < n; ++i) {
        b.lanes[i] = lanes[i];
        b.position_bound = std::max<int>(b.position_bound, lanes[i].position + 1);
        kvh = std::max<int>(kvh, lanes[i].cache.kv_heads);
    }
    b.end = text_attention_max_tokens;
    return launch_verify(b, n, gqa_query_heads(kvh), stream);
}
cudaError_t decoder::short_verify_gqa_shared(const PagedDecodeLane* lanes, const void* const* reqs,
                                             int n, cudaStream_t stream) {
    if (!short_verify_supported(lanes, n))
        return cudaErrorInvalidValue;
    SharedVerifyBatch<gqa_decode::EagerTargetBatch> b{};
    b.input.end = text_attention_max_tokens;
    VerifyRequestIds ids{};
    for (int i = 0; i < n; ++i) {
        b.input.lanes[i] = lanes[i];
        b.input.position_bound = std::max(b.input.position_bound, lanes[i].position + 1);
        b.selection.add(i, reqs[i], ids);
    }
    return launch_shared_verify(b, gqa_query_heads(lanes[0].cache.kv_heads), stream);
}
cudaError_t decoder::short_verify_gqa_shared(const PagedDecodeLane* dl, const int* idxs,
                                             const void* const* reqs, int n, GqaGeometry geo,
                                             cudaStream_t stream) {
    SharedVerifyBatch<BoundVerifyBatch> b{{dl}, {}};
    VerifyRequestIds ids{};
    for (int i = 0; i < n; ++i)
        b.selection.add(idxs[i], reqs[i], ids);
    return launch_shared_verify(b, geo.query_heads, stream);
}
cudaError_t decoder::read_short_gqa_graph(const PagedDecodeLane* reads, const int* idxs, int rows,
                                          int qh, cudaStream_t stream) {
    static_assert(static_cast<sz>(target_split_first_position) * gqa_rank_geometry.query_heads *
                      sizeof(float) <=
                  paged_decode_scratch_bytes);
    LiveVerifyBatch b{reads, {}};
    std::copy_n(idxs, rows, b.indices);
    return launch_verify(b, rows, qh, stream);
}
}
