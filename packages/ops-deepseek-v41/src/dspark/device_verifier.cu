#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <math_constants.h>
namespace sglang::ops_deepseek_v41 {
namespace {
using namespace sglang::deepseek_v41;
using DeviceVerification = SglangOpsDeepSeekDeviceVerificationV1;
using OrdinarySampling = SglangOpsDeepSeekOrdinarySamplingV1;
constexpr int32_t threads = 256, kVerThreads = 1024, kTileT = 4 * threads,
                  kTiles = (vocabulary + kTileT - 1) / kTileT, ordinary_sample_host = -2,
                  kWarp = 32, kWpb = threads / kWarp, kFragW = 8, kFragP = kFragW / 2, kFragR = 3,
                  kRowW = threads * kFragW, kProjW = (hc_streams + 1) * hidden_width;
constexpr unsigned kFull = 0xffffffffU;
constexpr float kMixEps = 1e-6F, kInvSqrt = 0x1.c9f25cp-7F, kLog2E = 0x1.715476p+0F;
constexpr double kCumErr = 0x1p-20;
template <class T, class U> __host__ __device__ constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
struct GreedyMax {
    float val;
    int32_t tok;
};
struct ReadGreedy {
    __device__ GreedyMax operator()(GreedyMax l, GreedyMax r) const {
        if (r.val > l.val || (r.val == l.val && r.tok < l.tok))
            return r;
        return l;
    }
};
using FloatRed = cub::BlockReduce<float, kVerThreads>;
using MassRed = cub::BlockReduce<double, kVerThreads>;
using GreedyRed = cub::BlockReduce<GreedyMax, kVerThreads>;
using MassScan = cub::BlockScan<double, threads>;
using TokRed = cub::BlockReduce<int32_t, threads>;
struct Maximum {
    float val;
    int tok;
    unsigned nan;
};
struct ReadMax {
    __device__ Maximum operator()(Maximum l, Maximum r) const {
        const unsigned nan = l.nan | r.nan;
        if (r.val > l.val || (r.val == l.val && r.tok < l.tok))
            l = r;
        return {l.val, l.tok, nan};
    }
};
struct Tile {
    Maximum mx;
    double wsum, mass, norm;
};
using MaxRed = cub::BlockReduce<Maximum, threads>;
__device__ float score(const uint16_t* row, int t) {
    return __uint_as_float(as<uint32_t>(row[t]) << 16U);
}
__device__ Tile* row_tiles(const OrdinarySampling& b, int lane) {
    return as<Tile*>(b.tiles) + (as<size_t>(lane) * kTiles);
}
__device__ const uint16_t* ord_logits(const OrdinarySampling& b, int lane) {
    return b.logits + (as<size_t>(b.inputs[lane].score_offset) * vocabulary);
}
__device__ Maximum tile_max(const Tile* tiles, int tid) {
    return tid < kTiles ? tiles[tid].mx : Maximum{-CUDART_INF_F, vocabulary, 0};
}
__device__ int32_t prop_count(const DeviceVerification& w) {
    return (w.geometry != nullptr) ? w.geometry->proposal_count : w.proposal_count;
}
__device__ bool active_lane(const DeviceVerification& w, int32_t lane) {
    return (w.geometry == nullptr) || lane < w.geometry->active;
}
__device__ const float* prop_w(const DeviceVerification& w, int32_t row, int32_t step) {
    return w.proposal_weights + (((static_cast<int64_t>(step) * prop_count(w)) + row) * vocabulary);
}
__device__ float* tgt_w(const DeviceVerification& w, int32_t off, int32_t step) {
    auto* l = (w.geometry != nullptr) ? w.geometry->target_logits : w.target_logits;
    return l + ((static_cast<int64_t>(off) + step) * vocabulary);
}
__device__ double sanitize_positive(double v) {
    return isfinite(v) && v > 0.0 ? v : 0.0;
}
__device__ void normalize_greedy_row(const float4* t4, GreedyRed::TempStorage& gsc,
                                     SglangOpsDeepSeekVerificationRowV1& row) {
    constexpr int32_t v4 = vocabulary / 4;
    GreedyMax loc{-CUDART_INF_F, vocabulary};
    for (auto i = static_cast<int32_t>(threadIdx.x); i < v4; i += kVerThreads) {
        const float4 tv = t4[i];
        const int32_t base = i * 4;
        loc = ReadGreedy{}(loc, {isnan(tv.x) ? -CUDART_INF_F : tv.x, base});
        loc = ReadGreedy{}(loc, {isnan(tv.y) ? -CUDART_INF_F : tv.y, base + 1});
        loc = ReadGreedy{}(loc, {isnan(tv.z) ? -CUDART_INF_F : tv.z, base + 2});
        loc = ReadGreedy{}(loc, {isnan(tv.w) ? -CUDART_INF_F : tv.w, base + 3});
    }
    const GreedyMax best = GreedyRed(gsc).Reduce(loc, ReadGreedy{});
    if (threadIdx.x == 0) {
        row.target_mass = isfinite(best.val) && best.tok < vocabulary ? 1.0 : 0.0;
        row.proposal_inverse_mass = 1.0;
        row.prefix = 1.0;
        row.accepted = 0;
        row.greedy_token = best.tok < vocabulary ? best.tok : 0;
    }
}
__global__ __launch_bounds__(kVerThreads) void normalize_rows(const DeviceVerification w) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    const auto step = static_cast<int32_t>(blockIdx.y);
    if (!active_lane(w, lane))
        return;
    const auto& it = w.items[lane].item;
    auto& row = w.rows[(lane * (draft_block_size + 1)) + step];
    auto* t = tgt_w(w, it.score_offset, step);
    const float* p = step < draft_block_size ? prop_w(w, it.proposal_row, step) : nullptr;
    __shared__ union {
        FloatRed::TempStorage f;
        MassRed::TempStorage d;
        GreedyRed::TempStorage g;
    } sc;
    __shared__ float smx;
    constexpr int32_t v4 = vocabulary / 4;
    auto* t4 = reinterpret_cast<float4*>(t);
    if (w.items[lane].greedy != 0) {
        normalize_greedy_row(t4, sc.g, row);
        return;
    }
    const auto* p4 = p != nullptr ? reinterpret_cast<const float4*>(p) : nullptr;
    float mx = -CUDART_INF_F;
    for (auto i = static_cast<int32_t>(threadIdx.x); i < v4; i += kVerThreads) {
        const float4 tv = t4[i];
        mx = fmaxf(mx, fmaxf(fmaxf(tv.x, tv.y), fmaxf(tv.z, tv.w)));
    }
    const float rmx = FloatRed(sc.f).Reduce(mx, cuda::maximum<>{});
    if (threadIdx.x == 0)
        smx = rmx;
    __syncthreads();
    const float m = smx;
    double sum = 0.0;
    double dsum = 0.0;
    for (auto i = static_cast<int32_t>(threadIdx.x); i < v4; i += kVerThreads) {
        const float4 tv = t4[i];
        const float4 wv{expf(tv.x - m), expf(tv.y - m), expf(tv.z - m), expf(tv.w - m)};
        t4[i] = wv;
        sum += static_cast<double>(wv.x) + static_cast<double>(wv.y) + static_cast<double>(wv.z) +
               static_cast<double>(wv.w);
        if (p4 != nullptr) {
            const float4 pv = p4[i];
            dsum += static_cast<double>(pv.x) + static_cast<double>(pv.y) +
                    static_cast<double>(pv.z) + static_cast<double>(pv.w);
        }
    }
    const double mass = MassRed(sc.d).Sum(sum);
    __syncthreads();
    const double dmass = (p != nullptr) ? MassRed(sc.d).Sum(dsum) : 0.0;
    if (threadIdx.x == 0) {
        const double norm = sanitize_positive(mass);
        row.target_mass = norm;
        const double clean = norm > 0.0 ? sanitize_positive(dmass) : 0.0;
        row.proposal_inverse_mass = clean > 0.0 ? 1.0 / clean : 0.0;
    }
}
struct ResidualDist {
    const float *target, *proposal;
    double t_inv, p_inv, prefix;
};
__device__ double residual(const ResidualDist& d, int32_t tok) {
    return fmax(__dsub_rn(__dmul_rn(d.prefix, d.target[tok] * d.t_inv), d.proposal[tok] * d.p_inv),
                0.0);
}
__global__ __launch_bounds__(kVerThreads) void evaluate_prefix(const DeviceVerification w) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!active_lane(w, lane) || w.items[lane].greedy != 0)
        return;
    const auto len = static_cast<int32_t>(blockIdx.y) + 1;
    if (len < 1 || len > draft_block_size)
        __builtin_unreachable();
    const auto tid = static_cast<int32_t>(threadIdx.x);
    const auto& in = w.items[lane];
    auto* rows = w.rows + (static_cast<int64_t>(lane) * (draft_block_size + 1));
    const auto prow = in.item.proposal_row;
    const auto soff = in.item.score_offset;
    __shared__ MassRed::TempStorage sc;
    __shared__ double prefix;
    if (tid == 0) {
        double cap = 1.0;
        for (int32_t s = 0; s < len; ++s) {
            const int32_t tok = w.tokens[(s * prop_count(w)) + prow];
            const double q = prop_w(w, prow, s)[tok] * rows[s].proposal_inverse_mass;
            const double p = tgt_w(w, soff, s)[tok] * (1.0 / rows[s].target_mass);
            cap = fmin(cap * (p / q), 1.0);
        }
        prefix = rows[len].prefix = cap;
    }
    __syncthreads();
    const double u = in.uniform[len - 1];
    if (len == draft_block_size) {
        if (tid == 0)
            rows[len].accepted = static_cast<uint8_t>(u <= prefix);
        return;
    }
    const ResidualDist d{
        tgt_w(w, soff, len),
        prop_w(w, prow, len),
        1.0 / rows[len].target_mass,
        rows[len].proposal_inverse_mass,
        prefix,
    };
    constexpr int32_t v4 = vocabulary / 4;
    const auto* t4 = reinterpret_cast<const float4*>(d.target);
    const auto* p4 = reinterpret_cast<const float4*>(d.proposal);
    double sub = 0.0;
    for (int32_t i = tid; i < v4; i += kVerThreads) {
        const float4 tv = t4[i];
        const float4 pv = p4[i];
        sub += fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.x) * d.t_inv),
                              static_cast<double>(pv.x) * d.p_inv),
                    0.0) +
               fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.y) * d.t_inv),
                              static_cast<double>(pv.y) * d.p_inv),
                    0.0) +
               fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.z) * d.t_inv),
                              static_cast<double>(pv.z) * d.p_inv),
                    0.0) +
               fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.w) * d.t_inv),
                              static_cast<double>(pv.w) * d.p_inv),
                    0.0);
    }
    const double mass = MassRed(sc).Sum(sub);
    if (tid == 0) {
        const double denom = mass + (1.0 - prefix);
        rows[len].accepted = static_cast<uint8_t>(denom == 0.0 || u <= mass / denom);
    }
}
template <typename Row> __device__ int32_t accepted_steps(const Row* rows) {
    int32_t acc = 0;
    for (int32_t s = 0; s <= draft_block_size; ++s) {
        if (rows[s].target_mass <= 0.0 ||
            (s < draft_block_size && rows[s].proposal_inverse_mass <= 0.0))
            return -1;
        if (s > 0 && rows[s].accepted != 0)
            acc = s;
    }
    return acc;
}
__device__ double token_weight(const ResidualDist& d, int32_t tok) {
    return d.proposal != nullptr ? residual(d, tok) : d.target[tok];
}
template <int Warps>
__device__ void pick_winning_warp(const double (&wsum)[Warps], double u, int32_t& win_warp,
                                  double& win_rem) {
    double mass = 0.0;
    for (const double ws : wsum)
        mass += ws;
    const double thresh = fmin(u * mass, nextafter(mass, 0.0));
    double cum = 0.0;
    int32_t best = -1;
    double rem = 0.0;
    for (int i = 0; i < Warps; ++i) {
        const double prev = cum;
        cum += wsum[i];
        if (wsum[i] > 0.0) {
            best = i, rem = fmin(thresh - prev, nextafter(wsum[i], 0.0));
            if (thresh < cum)
                break;
        }
    }
    win_warp = best, win_rem = fmax(rem, 0.0);
}
struct WarpScanSpec {
    int32_t first, end, wlane;
    double loc;
};
__device__ int32_t scan_winning_warp(const ResidualDist& d, WarpScanSpec s) {
    double cum = 0.0;
    int32_t last_pos = -1;
    for (int32_t base = s.first; base < s.end; base += 32) {
        const double wt = token_weight(d, base + s.wlane);
        double inc = wt;
        for (int off = 1; off < 32; off *= 2) {
            const double v = __shfl_up_sync(0xffffffffU, inc, off);
            if (s.wlane >= off)
                inc += v;
        }
        const unsigned hit =
            __ballot_sync(0xffffffffU, static_cast<int>(wt > 0.0 && (cum + inc) > s.loc));
        if (hit != 0U)
            return base + (__ffs(static_cast<int>(hit)) - 1);
        const unsigned pos = __ballot_sync(0xffffffffU, static_cast<int>(wt > 0.0));
        if (pos != 0U)
            last_pos = base + (31 - __clz(static_cast<int>(pos)));
        cum += __shfl_sync(0xffffffffU, inc, 31);
    }
    return last_pos;
}
__device__ void select_greedy_token(const DeviceVerification& w, int32_t lane_id,
                                    const SglangOpsDeepSeekVerificationRowV1* rows) {
    const auto& in = w.items[lane_id];
    for (int32_t s = 0; s <= draft_block_size; ++s) {
        if (rows[s].target_mass <= 0.0)
            return;
        const int32_t tok = rows[s].greedy_token;
        if (s == draft_block_size || tok != w.tokens[(s * prop_count(w)) + in.item.proposal_row]) {
            w.results[lane_id] = {{s, tok}, in.random};
            return;
        }
    }
}
__device__ double warp_residual_sum(const ResidualDist& d, int32_t first, int32_t end,
                                    int32_t wlane) {
    const auto* t4 = reinterpret_cast<const float4*>(d.target);
    const auto* p4 = d.proposal != nullptr ? reinterpret_cast<const float4*>(d.proposal) : nullptr;
    double sub = 0.0;
    for (int32_t i = (first / 4) + wlane; i < end / 4; i += 32) {
        const float4 tv = t4[i];
        if (p4 != nullptr) {
            const float4 pv = p4[i];
            sub += fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.x) * d.t_inv),
                                  static_cast<double>(pv.x) * d.p_inv),
                        0.0) +
                   fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.y) * d.t_inv),
                                  static_cast<double>(pv.y) * d.p_inv),
                        0.0) +
                   fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.z) * d.t_inv),
                                  static_cast<double>(pv.z) * d.p_inv),
                        0.0) +
                   fmax(__dsub_rn(__dmul_rn(d.prefix, static_cast<double>(tv.w) * d.t_inv),
                                  static_cast<double>(pv.w) * d.p_inv),
                        0.0);
        } else {
            sub += static_cast<double>(tv.x) + static_cast<double>(tv.y) +
                   static_cast<double>(tv.z) + static_cast<double>(tv.w);
        }
    }
    for (int off = 16; off > 0; off /= 2)
        sub += __shfl_xor_sync(0xffffffffU, sub, off);
    return sub;
}
__global__ __launch_bounds__(kVerThreads) void select_token(const DeviceVerification w) {
    constexpr int32_t kWarps = kVerThreads / 32;
    constexpr int32_t kWarpSpan = vocabulary / kWarps;
    static_assert(vocabulary % (kWarps * 4) == 0);
    const auto lane_id = static_cast<int32_t>(blockIdx.x);
    const auto tid = static_cast<int32_t>(threadIdx.x);
    if (!active_lane(w, lane_id))
        return;
    const auto& in = w.items[lane_id];
    const auto* rows = w.rows + (static_cast<int64_t>(lane_id) * (draft_block_size + 1));
    if (tid == 0)
        w.results[lane_id] = {{0, -1}, in.random};
    if (in.greedy != 0) {
        if (tid == 0)
            select_greedy_token(w, lane_id, rows);
        return;
    }
    const int32_t acc = accepted_steps(rows);
    if (acc < 0)
        return;
    __syncthreads();
    const auto& ch = rows[acc];
    const ResidualDist d(tgt_w(w, in.item.score_offset, acc),
                         acc < draft_block_size ? prop_w(w, in.item.proposal_row, acc) : nullptr,
                         1.0 / ch.target_mass, ch.proposal_inverse_mass,
                         acc == 0 ? 1.0 : ch.prefix);
    const int32_t warp = tid / 32;
    const int32_t wlane = tid % 32;
    const int32_t first = warp * kWarpSpan;
    const int32_t end = first + kWarpSpan;
    const double sub = warp_residual_sum(d, first, end, wlane);
    __shared__ double wsum[kWarps];
    __shared__ double win_rem;
    __shared__ int32_t win_warp;
    if (wlane == 0)
        wsum[warp] = sub;
    __syncthreads();
    if (tid == 0)
        pick_winning_warp(wsum, in.uniform[draft_block_size], win_warp, win_rem);
    __syncthreads();
    if (warp != win_warp)
        return;
    const int32_t tok = scan_winning_warp(d, {first, end, wlane, win_rem});
    if (wlane == 0 && tok >= 0)
        w.results[lane_id] = {{acc, tok}, in.random};
}
__global__ void gather_context_batch_dev_kernel(const SglangOpsDeepSeekDraftContextBatchV1* bp,
                                                int32_t bucket, uint4* ctx, int32_t* pos,
                                                int64_t* slots) {
    const auto global_row = static_cast<int32_t>(blockIdx.x);
    if (global_row >= bucket)
        return;
    const auto& b = *bp;
    constexpr auto vw = static_cast<size_t>(hidden_width / 8);
    const auto out = static_cast<size_t>(global_row) * vw * 3;
    if (global_row >= b.total_rows || b.lanes <= 0) {
        const uint4 z{0U, 0U, 0U, 0U};
        for (auto c = static_cast<int32_t>(threadIdx.x); c < static_cast<int32_t>(vw);
             c += static_cast<int32_t>(blockDim.x))
            ctx[out + c] = z, ctx[out + vw + c] = z, ctx[out + (vw * 2) + c] = z;
        if (threadIdx.x == 0)
            pos[global_row] = 0, slots[global_row] = -1;
        return;
    }
    int32_t idx = 0;
    while (idx + 1 < b.lanes && global_row >= b.items[idx + 1].offset)
        ++idx;
    const auto& it = b.items[idx];
    const int32_t local = global_row - it.offset;
    if (local < 0 || local >= it.count) {
        if (threadIdx.x == 0)
            pos[global_row] = 0, slots[global_row] = -1;
        return;
    }
    const auto in = static_cast<size_t>(local) * vw;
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
__device__ int32_t safe_tok(int32_t t) {
    return (t >= 0 && t < vocabulary) ? t : 0;
}
__global__ void handoff_tokens_kernel(SglangOpsDeepSeekDraftHandoffV1 h) {
    const auto row = static_cast<int32_t>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (row >= h.padded_rows)
        return;
    constexpr int32_t kVer = draft_block_size + 1;
    int32_t cur = 0;
    int4 hist{0, 0, 0, 0};
    if (row < h.lanes * kVer) {
        const int32_t lane = row / kVer;
        const int32_t s = row % kVer;
        const auto* a = h.anchors4 + (static_cast<ptrdiff_t>(lane) * 4);
        int32_t seq[9];
        seq[0] = a[3], seq[1] = a[2], seq[2] = a[1], seq[3] = a[0];
        for (int32_t k = 0; k < draft_block_size; ++k)
            seq[4 + k] = safe_tok(h.draft_tokens[(k * h.lanes) + lane]);
        cur = seq[3 + s];
        hist = make_int4(seq[3 + s], seq[2 + s], seq[1 + s], seq[s]);
    }
    for (int32_t r = 0; r < h.num_dsts; ++r) {
        auto* base = static_cast<uint8_t*>(h.dst_tok_hist[r]);
        reinterpret_cast<int32_t*>(base)[row] = cur;
        reinterpret_cast<int4*>(base + h.hist_off)[row] = hist;
    }
}
__global__ void widen(const ushort2* in, float2* out, int pairs) {
    if (const auto i = as<int>((blockIdx.x * blockDim.x) + threadIdx.x); i < pairs) {
        const auto b = in[i];
        out[i] = make_float2(__uint_as_float(as<uint32_t>(b.x) << 16U),
                             __uint_as_float(as<uint32_t>(b.y) << 16U));
    }
}
__global__ void find_maximum(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.y);
    const int tile = as<int>(blockIdx.x);
    const int first = tile * kTileT;
    const auto* row = ord_logits(b, lane);
    Maximum loc{-CUDART_INF_F, vocabulary, 0};
    for (int t = first + as<int>(threadIdx.x); t < min(first + kTileT, vocabulary); t += threads) {
        const float v = score(row, t);
        const bool nan = isnan(v);
        loc = ReadMax{}(loc, {nan ? -CUDART_INF_F : v, t, nan ? 1U : 0U});
    }
    __shared__ MaxRed::TempStorage s;
    const Maximum mx = MaxRed(s).Reduce(loc, ReadMax{});
    if (threadIdx.x == 0)
        row_tiles(b, lane)[tile].mx = mx;
}
__global__ void calc_weights(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.y);
    const int tile = as<int>(blockIdx.x);
    const int tid = as<int>(threadIdx.x);
    if (b.inputs[lane].greedy != 0)
        return;
    auto* tiles = row_tiles(b, lane);
    __shared__ union {
        MaxRed::TempStorage m;
        MassRed::TempStorage s;
    } tmp;
    __shared__ Maximum mx;
    const auto sel = MaxRed(tmp.m).Reduce(tile_max(tiles, tid), ReadMax{});
    if (tid == 0)
        mx = sel;
    __syncthreads();
    if (mx.nan != 0 || !isfinite(mx.val)) {
        if (tid == 0)
            tiles[tile].wsum = 0;
        return;
    }
    const auto* row = ord_logits(b, lane);
    auto* wts = b.weights + (as<size_t>(lane) * vocabulary);
    const int first = tile * kTileT;
    double loc = 0;
    for (int t = first + tid; t < min(first + kTileT, vocabulary); t += threads) {
        const auto w = as<float>(exp(as<double>(score(row, t)) - mx.val));
        wts[t] = w, loc += w;
    }
    const double sum = MassRed(tmp.s).Sum(loc);
    if (tid == 0)
        tiles[tile].wsum = sum;
}
__global__ void calc_masses(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.y);
    const int tile = as<int>(blockIdx.x);
    const int tid = as<int>(threadIdx.x);
    if (b.inputs[lane].greedy != 0)
        return;
    auto* tiles = row_tiles(b, lane);
    __shared__ MassRed::TempStorage s;
    __shared__ double norm;
    const double tot = MassRed(s).Sum(tid < kTiles ? tiles[tid].wsum : 0);
    if (tid == 0) {
        norm = tot;
        if (tile == 0)
            tiles[0].norm = tot;
    }
    __syncthreads();
    if (norm == 0)
        return;
    const auto* wts = b.weights + (as<size_t>(lane) * vocabulary);
    const int first = tile * kTileT;
    double loc = 0;
    for (int t = first + tid; t < min(first + kTileT, vocabulary); t += threads)
        loc += as<float>(as<double>(wts[t]) / norm);
    const double mass = MassRed(s).Sum(loc);
    if (tid == 0)
        tiles[tile].mass = mass;
}
struct StripeQ {
    const float* weights;
    double norm, pfx, u;
    int stripe;
};
__device__ int32_t scan_stripe(StripeQ q, int tid, MassScan::TempStorage& sc,
                               TokRed::TempStorage& r) {
    int32_t cand = vocabulary;
    for (int f = q.stripe * kTileT; f < (q.stripe + 1) * kTileT; f += threads) {
        const int t = f + tid;
        const double m = t < vocabulary ? as<float>(as<double>(q.weights[t]) / q.norm) : 0;
        double b0 = 0;
        double tot = 0;
        MassScan(sc).ExclusiveSum(m, b0, tot);
        if (q.u > (q.pfx + b0) + kCumErr && q.u < (q.pfx + b0 + m) - kCumErr)
            cand = t;
        q.pfx += tot, __syncthreads();
    }
    return TokRed(r).Reduce(cand, cuda::minimum<>{});
}
__global__ void select_ordinary_token(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.x);
    const int tid = as<int>(threadIdx.x);
    const auto* tiles = row_tiles(b, lane);
    __shared__ union {
        MaxRed::TempStorage m;
        MassScan::TempStorage sc;
        TokRed::TempStorage r;
    } tmp;
    if (b.inputs[lane].greedy != 0) {
        const auto mx = MaxRed(tmp.m).Reduce(tile_max(tiles, tid), ReadMax{});
        if (tid == 0)
            b.tokens[lane] =
                isfinite(mx.val) && !isnan(score(ord_logits(b, lane), 0)) ? mx.tok : -1;
        return;
    }
    if (tiles[0].norm == 0) {
        if (tid == 0)
            b.tokens[lane] = -1;
        return;
    }
    __shared__ int stripe;
    __shared__ double pfx_tbl[kTiles];
    const double u = b.inputs[lane].uniform;
    const double mass = tid < kTiles ? tiles[tid].mass : 0;
    double before = 0;
    MassScan(tmp.sc).ExclusiveSum(mass, before);
    __syncthreads();
    const int win =
        TokRed(tmp.r).Reduce(mass > 0 && u <= before + mass ? tid : kTiles, cuda::minimum<>{});
    if (tid == 0)
        stripe = win;
    if (tid < kTiles)
        pfx_tbl[tid] = before;
    __syncthreads();
    const int32_t tok = stripe == kTiles
                            ? vocabulary
                            : scan_stripe(StripeQ(b.weights + (as<size_t>(lane) * vocabulary),
                                                  tiles[0].norm, pfx_tbl[stripe], u, stripe),
                                          tid, tmp.sc, tmp.r);
    if (tid == 0)
        b.tokens[lane] = tok == vocabulary ? ordinary_sample_host : tok;
}
struct Pair {
    unsigned long long bits;
    __device__ Pair operator+(Pair r) const {
        Pair o{};
        asm("add.f32x2 %0, %1, %2;" : "=l"(o.bits) : "l"(bits), "l"(r.bits));
        return o;
    }
    __device__ Pair operator*(Pair r) const {
        Pair o{};
        asm("mul.f32x2 %0, %1, %2;" : "=l"(o.bits) : "l"(bits), "l"(r.bits));
        return o;
    }
};
__device__ Pair fma_pair(Pair a, Pair b, Pair c) {
    Pair o{};
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(o.bits) : "l"(a.bits), "l"(b.bits), "l"(c.bits));
    return o;
}
__device__ void to_frag(Pair (&out)[kFragP], uint4 f) {
    const uint32_t v[4]{f.x, f.y, f.z, f.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out[i] = {((as<unsigned long long>(v[i]) & 0xffff0000ULL) << 32) | (v[i] << 16)};
}
__device__ float reg_sum(const Pair (&a)[kFragR][kFragP], const Pair (&b)[kFragR][kFragP]) {
    Pair s[kFragR];
#pragma unroll
    for (int r = 0; r < kFragR; ++r)
        s[r] = fma_pair(a[r][0], b[r][0], a[r][1] * b[r][1]) +
               fma_pair(a[r][2], b[r][2], a[r][3] * b[r][3]);
    const Pair tot = (s[0] + s[1]) + s[2];
    return __uint_as_float(as<uint32_t>(tot.bits)) + __uint_as_float(as<uint32_t>(tot.bits >> 32));
}
struct GateSums {
    float hsq, ksq, dot;
};
__device__ GateSums warp_sum(GateSums s, int st) {
#pragma unroll
    for (; st > 0; st /= 2)
        s.hsq += __shfl_xor_sync(kFull, s.hsq, st), s.ksq += __shfl_xor_sync(kFull, s.ksq, st),
            s.dot += __shfl_xor_sync(kFull, s.dot, st);
    return s;
}
__device__ float div_f32(float2 p) {
    float r{};
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(p.x), "f"(p.y));
    return r;
}
struct GateIn {
    const uint4 *proj, *qw, *kw;
};
__device__ __forceinline__ float gate_coeff(GateSums sums) {
    float rh{};
    float rk{};
    float root{};
    float ex{};
    asm("rsqrt.approx.ftz.f32 %0, %1;"
        : "=f"(rh)
        : "f"(div_f32({sums.hsq, hidden_width}) + rms_epsilon));
    asm("rsqrt.approx.ftz.f32 %0, %1;"
        : "=f"(rk)
        : "f"(div_f32({sums.ksq, hidden_width}) + rms_epsilon));
    const float sc = (rh * rk) * kInvSqrt * sums.dot;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(fmaxf(fabsf(sc), kMixEps)));
    asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"((sc < 0.0F ? root : -root) * kLog2E));
    return div_f32({1.0F, 1.0F + ex});
}
__global__ void gate(uint4* res, GateIn in, const uint16_t* imask) {
    const auto row = as<size_t>(blockIdx.x / hc_streams);
    if (imask != nullptr && imask[row] != 0)
        return;
    const auto st = as<size_t>(blockIdx.x % hc_streams);
    const auto woff = st * (hidden_width / kFragW);
    const int tid = as<int>(threadIdx.x);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    auto* hid = res + (row * hc_streams * hidden_width / kFragW) + woff;
    const auto* proj = in.proj + (row * kProjW / kFragW);
    const auto* key = proj + woff;
    const auto* val = proj + (hc_streams * hidden_width / kFragW);
    Pair x[kFragR][kFragP];
    Pair k[kFragR][kFragP];
    Pair q[kFragR][kFragP];
#pragma unroll
    for (int i = 0; i < kFragR; ++i) {
        const int f = tid + (i * threads);
        const bool ok = (i * kRowW) + (tid * kFragW) < hidden_width;
        const uint4 z{};
        Pair g[kFragP];
        to_frag(x[i], ok ? hid[f] : z), to_frag(k[i], ok ? key[f] : z),
            to_frag(q[i], ok ? in.qw[woff + f] : z), to_frag(g, ok ? in.kw[woff + f] : z);
#pragma unroll
        for (int p = 0; p < kFragP; ++p)
            q[i][p] = (x[i][p] * q[i][p]) * g[p];
    }
    GateSums sums = warp_sum({reg_sum(x, x), reg_sum(k, k), reg_sum(q, k)}, kWarp / 2);
    __shared__ GateSums wsums[kWpb];
    __shared__ float gval;
    if (lane == 0)
        wsums[warp] = sums;
    __syncthreads();
    if (warp == 0) {
        sums = warp_sum(wsums[lane % kWpb], kWpb / 2);
        if (lane == 0)
            gval = gate_coeff(sums);
    }
    __syncthreads();
    const auto bits = as<unsigned long long>(__float_as_uint(gval));
    const Pair gp{(bits << 32) | bits};
#pragma unroll
    for (int i = 0; i < kFragR; ++i) {
        const int f = tid + (i * threads);
        if ((i * kRowW) + (tid * kFragW) < hidden_width) {
            Pair v[kFragP];
            to_frag(v, val[f]);
            uint32_t out[kFragP];
#pragma unroll
            for (int p = 0; p < kFragP; ++p) {
                const Pair r = fma_pair(gp, v[p], x[i][p]);
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
                    : "=r"(out[p])
                    : "f"(__uint_as_float(as<uint32_t>(r.bits >> 32))),
                      "f"(__uint_as_float(as<uint32_t>(r.bits))));
            }
            hid[f] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}
}
cudaError_t draft_context_inputs_batch_dev(const SglangOpsDeepSeekDraftContextBatchV1* b_dev,
                                           int32_t bucket, void* context, int32_t* positions,
                                           int64_t* slots, cudaStream_t stream) {
    if (bucket <= 0)
        return bucket == 0 ? cudaSuccess : cudaErrorInvalidValue;
    if (b_dev == nullptr || context == nullptr || positions == nullptr || slots == nullptr)
        return cudaErrorInvalidValue;
    gather_context_batch_dev_kernel<<<static_cast<uint32_t>(bucket), threads, 0, stream>>>(
        b_dev, bucket, static_cast<uint4*>(context), positions, slots);
    return cudaGetLastError();
}
cudaError_t draft_handoff_tokens(const SglangOpsDeepSeekDraftHandoffV1* h, cudaStream_t stream) {
    if (h == nullptr || h->padded_rows < 0 || h->lanes < 0 || h->num_dsts <= 0 ||
        h->num_dsts > SGLANG_OPS_DEEPSEEK_DEP_RANKS)
        return cudaErrorInvalidValue;
    if (h->padded_rows == 0)
        return cudaSuccess;
    if (h->lanes > 0 && (h->anchors4 == nullptr || h->draft_tokens == nullptr))
        return cudaErrorInvalidValue;
    for (int32_t r = 0; r < h->num_dsts; ++r)
        if (h->dst_tok_hist[r] == nullptr)
            return cudaErrorInvalidValue;
    const auto blks = static_cast<uint32_t>((h->padded_rows + threads - 1) / threads);
    handoff_tokens_kernel<<<blks, threads, 0, stream>>>(*h);
    return cudaGetLastError();
}
cudaError_t widen_target_scores(const void* in, float* out, int32_t rows, cudaStream_t s) {
    const int pairs = rows * (vocabulary / 2);
    widen<<<(pairs + threads - 1) / threads, threads, 0, s>>>(
        as<const ushort2*>(in), reinterpret_cast<float2*>(out), pairs);
    return cudaGetLastError();
}
size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept {
    return as<size_t>(rows) * kTiles * sizeof(Tile);
}
cudaError_t sample_ordinary(const OrdinarySampling* b, int32_t rows, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (b == nullptr)
        return cudaErrorInvalidValue;
    const dim3 g(kTiles, as<unsigned>(rows));
    find_maximum<<<g, threads, 0, s>>>(*b);
    if (b->weights != nullptr)
        calc_weights<<<g, threads, 0, s>>>(*b), calc_masses<<<g, threads, 0, s>>>(*b);
    select_ordinary_token<<<rows, threads, 0, s>>>(*b);
    return cudaGetLastError();
}
cudaError_t engram_gate(void* res, const void* qw, const void* proj, const void* kw,
                        const uint16_t* imask, int32_t rows, cudaStream_t s) {
    gate<<<rows * hc_streams, threads, 0, s>>>(
        as<uint4*>(res), {as<const uint4*>(proj), as<const uint4*>(qw), as<const uint4*>(kw)},
        imask);
    return cudaGetLastError();
}
cudaError_t draft_verify_device(const DeviceVerification* w, int32_t count, cudaStream_t stream) {
    if (w == nullptr)
        return cudaErrorInvalidValue;
    const auto blks = static_cast<uint32_t>(count);
    normalize_rows<<<dim3(blks, draft_block_size + 1), kVerThreads, 0, stream>>>(*w);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    evaluate_prefix<<<dim3(blks, draft_block_size), kVerThreads, 0, stream>>>(*w);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    select_token<<<blks, kVerThreads, 0, stream>>>(*w);
    return cudaGetLastError();
}
}
