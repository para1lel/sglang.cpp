#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <math_constants.h>
namespace sglang::ops_deepseek_v41 {
namespace {
using namespace sglang::deepseek_v41;
using DeviceVerification = SglangOpsDeepSeekDeviceVerificationV1;
constexpr int32_t threads = 256;
using FloatRed = cub::BlockReduce<float, threads>;
using MassRed = cub::BlockReduce<double, threads>;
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
__global__ void normalize_rows(const DeviceVerification w) {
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
    } sc;
    __shared__ float smx;
    constexpr int32_t v4 = vocabulary / 4;
    auto* t4 = reinterpret_cast<float4*>(t);
    const auto* p4 = p != nullptr ? reinterpret_cast<const float4*>(p) : nullptr;
    float mx = -CUDART_INF_F;
    for (auto i = static_cast<int32_t>(threadIdx.x); i < v4; i += threads) {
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
    for (auto i = static_cast<int32_t>(threadIdx.x); i < v4; i += threads) {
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
__global__ void evaluate_prefix(const DeviceVerification w) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!active_lane(w, lane))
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
    for (int32_t i = tid; i < v4; i += threads) {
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
__global__ __launch_bounds__(threads) void select_token(const DeviceVerification w) {
    constexpr int32_t kWarps = threads / 32;
    constexpr int32_t kWarpSpan = vocabulary / kWarps;
    const auto lane_id = static_cast<int32_t>(blockIdx.x);
    const auto tid = static_cast<int32_t>(threadIdx.x);
    if (!active_lane(w, lane_id))
        return;
    const auto& in = w.items[lane_id];
    const auto* rows = w.rows + (static_cast<int64_t>(lane_id) * (draft_block_size + 1));
    if (tid == 0)
        w.results[lane_id] = {{0, -1}, in.random};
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
    double sub = 0.0;
    for (int32_t base = first; base < end; base += 32)
        sub += token_weight(d, base + wlane);
    for (int off = 16; off > 0; off /= 2)
        sub += __shfl_xor_sync(0xffffffffU, sub, off);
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
}
cudaError_t draft_verify_device(const DeviceVerification* w, int32_t count, cudaStream_t stream) {
    if (w == nullptr)
        return cudaErrorInvalidValue;
    const auto blks = static_cast<uint32_t>(count);
    normalize_rows<<<dim3(blks, draft_block_size + 1), threads, 0, stream>>>(*w);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    evaluate_prefix<<<dim3(blks, draft_block_size), threads, 0, stream>>>(*w);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    select_token<<<blks, threads, 0, stream>>>(*w);
    return cudaGetLastError();
}
}
