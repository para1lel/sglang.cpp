#include "sglang/text/gdn/replay_ssm.h"
#include "sglang/text/gdn_local.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>
namespace sglang::gdn_replay_ssm {
namespace {
using bf16 = __nv_bfloat16;
using up = std::uintptr_t;
constexpr int W = 32, D = text_gdn_head_dim, T = text_gdn_history_taps;
constexpr int DR = text_gdn_max_verify_rows, MC = window + DR - 1, KP = D / W;
constexpr int VW = 8, VPW = 4, TV = VW * VPW, TI = D / TV, FW = 4;
constexpr float EPS = 1.0e-6F, QS = 0.08838834764831845F;
static_assert(D == 128 && DR == 5 && MC + DR == capacity);
static_assert(VPW % 2 == 0 && DR * TV <= VW * W);
static_assert(sizeof(Cursor) == 12 && alignof(Cursor) == 4);
static_assert(sizeof(State) == 56 && alignof(State) == 8 && offsetof(State, cursor) == 48);
static_assert(sizeof(Lane) == 120 && alignof(Lane) == 8);
static_assert(offsetof(Lane, inputs) == 56 && offsetof(Lane, rows) == 112 &&
              offsetof(Lane, commit_all) == 116 && sizeof(bool) == 1);
static_assert(sizeof(Lanes) == 1920 && alignof(Lanes) == 8);
static_assert(std::is_trivially_copyable_v<Cursor> && std::is_trivially_copyable_v<State> &&
              std::is_trivially_copyable_v<Lane> && std::is_trivially_copyable_v<Lanes>);
struct SingleLane {
    Lane job;
    const State* dev_state;
};
struct alignas(16) HistTile {
    float keys[MC][D], updates[MC][TV], decay[MC];
};
template <int R> struct DraftTile {
    float2 gates[R];
    float qk[R][2][D], updates[R][TV];
    bf16 targets[R][TV], observables[R][TV];
};
template <int R> struct NormTile {
    float partial[2][R][KP];
};
struct HistCols {
    int head, feat;
};
struct DraftRes {
    float upd[VPW], obs[VPW];
};
struct FixedAcc {
    int rows;
};
template <int N> __device__ void warp_sum_vals(float (&v)[N]) {
    for (int off = W / 2; off != 0; off /= 2) {
#pragma unroll
        for (auto& x : v)
            x += __shfl_xor_sync(0xffffffffU, x, off);
    }
}
__device__ float warp_sum(float v) {
    float a[] = {v};
    warp_sum_vals(a);
    return a[0];
}
__device__ float sig(float v) {
    return 1.0F / (1.0F + expf(-v));
}
__device__ Lane get_lane(const SingleLane& j) {
    auto job = j.job;
    if (j.dev_state != nullptr)
        job.state = *j.dev_state;
    return job;
}
__device__ const Lane& get_lane(const Lanes& j) {
    return j.lanes[blockIdx.z];
}
__device__ const Lane& get_lane(const Lane* j) {
    return j[blockIdx.z];
}
__host__ __device__ bool valid_state(State s) {
    return (s.checkpoint.history != nullptr) && (s.checkpoint.recurrent != nullptr) &&
           (s.keys != nullptr) && (s.updates != nullptr) && (s.decay != nullptr) &&
           (s.raw != nullptr) && (s.cursor != nullptr);
}
__host__ __device__ bool valid_lane(const Lane& j, int mr) {
    return j.rows > 0 && j.rows <= mr && (j.inputs.qkv != nullptr) &&
           (j.inputs.convolved != nullptr) &&
           reinterpret_cast<up>(j.inputs.convolved) % alignof(float) == 0 &&
           (j.inputs.a != nullptr) && (j.inputs.b != nullptr) && (j.z != nullptr) &&
           (j.observable != nullptr) && (j.output != nullptr);
}
__device__ int slot(Cursor c, int off) {
    const int i = c.first + off;
    return i < capacity ? i : i - capacity;
}
__device__ bool idle(Cursor c) {
    return c.first >= 0 && c.first < capacity && c.committed >= 0 && c.committed <= MC &&
           c.pending == 0;
}
template <typename S> __device__ bf16 raw_s(State s, Cursor c, int off, int ch) {
    return off < 0 ? s.checkpoint.history[(ch * T) + off + T]
                   : s.raw[slot(c, off) * S::qkv_width + ch];
}
template <typename S> __device__ float* q_row(const Lane& j, int r) {
    return reinterpret_cast<float*>(j.inputs.convolved + r * S::qkv_width);
}
template <typename S> __device__ bf16* v_row(const Lane& j, int r) {
    return j.inputs.convolved + r * S::qkv_width + 2 * S::qk_width;
}
template <typename S, int R>
__device__ void mix_ch(const Lane& j, Cursor c, const bf16* wts, int ch, bf16 (&mx)[R]) {
    float w[T + 1];
    float s[T];
#pragma unroll
    for (int t = 0; t <= T; ++t)
        w[t] = __bfloat162float(wts[(ch * (T + 1)) + t]);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const auto raw = raw_s<S>(j.state, c, c.committed - T + t, ch);
        s[t] = __bfloat162float(raw);
        if (c.committed >= window)
            j.state.checkpoint.history[(ch * T) + t] =
                c.committed == window ? raw : raw_s<S>(j.state, c, window - T + t, ch);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= j.rows)
            break;
        const auto raw = j.inputs.qkv[r * S::qkv_width + ch];
        j.state.raw[slot(c, c.committed + r) * S::qkv_width + ch] = raw;
        float sum = 0.0F;
#pragma unroll
        for (int t = 0; t < T; ++t)
            sum = fmaf(s[t], w[t], sum);
        const float cur = __bfloat162float(raw);
        sum = fmaf(cur, w[T], sum);
        mx[r] = __float2bfloat16(sum * sig(sum));
#pragma unroll
        for (int t = 0; t < T - 1; ++t)
            s[t] = s[t + 1];
        s[T - 1] = cur;
    }
}
template <typename S, int R>
__device__ void norm_draft(const Lane& j, Cursor c, const bf16* wts, int qk, NormTile<R>& t) {
    const int comp = static_cast<int>(threadIdx.x % D);
    const int key = static_cast<int>(threadIdx.x / D);
    bf16 mx[R];
    mix_ch<S, R>(j, c, wts, key * S::qk_width + qk + comp, mx);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= j.rows)
            break;
        const float v = __bfloat162float(mx[r]);
        const float sq = warp_sum(v * v);
        if (comp % W == 0)
            t.partial[key][r][comp / W] = sq;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= j.rows)
            break;
        float sq = 0.0F;
#pragma unroll
        for (int p = 0; p < KP; ++p)
            sq += t.partial[key][r][p];
        const float nm = __bfloat162float(mx[r]) * rsqrtf(sq + EPS);
        if (key)
            j.state.keys[slot(c, c.committed + r) * S::qk_width + qk + comp] = nm;
        else
            q_row<S>(j, r)[qk + comp] = nm * QS;
    }
}
template <typename S, int R, typename Jobs>
__global__ void convolve(const __grid_constant__ Jobs jobs, int mr, const bf16* wts) {
    const auto& j = get_lane(jobs);
    if (!valid_lane(j, mr) || !valid_state(j.state))
        return;
    const auto c = *j.state.cursor;
    if (!idle(c))
        return;
    const int grp = static_cast<int>(blockIdx.x);
    if (grp < S::qk_width / D) {
        __shared__ NormTile<R> t;
        norm_draft<S, R>(j, c, wts, grp * D, t);
        return;
    }
    if (threadIdx.x >= D)
        return;
    const int ch = S::qk_width + grp * D + static_cast<int>(threadIdx.x);
    bf16 mx[R];
    mix_ch<S, R>(j, c, wts, ch, mx);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= j.rows)
            break;
        v_row<S>(j, r)[ch - 2 * S::qk_width] = mx[r];
    }
}
template <int Width, bool Async>
__device__ void copy_plane(Cursor c, int cnt, const float* in, int stride, float (*out)[Width]) {
    constexpr int v = Async ? 4 : 1;
    constexpr int cols = Width / v;
    static_assert(Width % v == 0);
    for (auto i = threadIdx.x; i < static_cast<unsigned>(cnt * cols); i += blockDim.x) {
        const int r = static_cast<int>(i / cols);
        const int col = static_cast<int>(i % cols) * v;
        const float* src = in + (static_cast<std::ptrdiff_t>(slot(c, r)) * stride) + col;
        if constexpr (Async)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :
                         : "r"(static_cast<unsigned>(__cvta_generic_to_shared(out[r] + col))),
                           "l"(src)
                         : "memory");
        else
            out[r][col] = *src;
    }
}
template <typename S, bool Async = false>
__device__ void load_hist(State s, Cursor c, HistCols cols, int cnt, HistTile& h, bool ac = false) {
    const int kg = cols.head / S::heads_per_qk * D;
    if constexpr (Async)
        if (ac) {
            copy_plane<D, true>(c, cnt, s.keys + kg, S::qk_width, h.keys);
            copy_plane<TV, true>(c, cnt, s.updates + cols.feat, S::value_width, h.updates);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    if (threadIdx.x < static_cast<unsigned>(cnt))
        h.decay[threadIdx.x] =
            s.decay[slot(c, static_cast<int>(threadIdx.x)) * S::value_heads + cols.head];
    if (!ac) {
        copy_plane<D, false>(c, cnt, s.keys + kg, S::qk_width, h.keys);
        copy_plane<TV, false>(c, cnt, s.updates + cols.feat, S::value_width, h.updates);
    }
}
__device__ void read_held(float (&held)[VPW][KP], const float* anc, int lane) {
#pragma unroll
    for (int p = 0; p < VPW; ++p) {
#pragma unroll
        for (int k = 0; k < KP; ++k)
            held[p][k] = anc[(p * VW * D) + (k * W) + lane];
    }
}
__device__ void write_held(const float (&held)[VPW][KP], float* out, int lane) {
#pragma unroll
    for (int p = 0; p < VPW; ++p) {
#pragma unroll
        for (int k = 0; k < KP; ++k)
            out[(p * VW * D) + (k * W) + lane] = held[p][k];
    }
}
__device__ float2 mul2(float2 v, float f) {
    asm("{ .reg .b64 p, fs; mov.b64 p, {%0,%1}; mov.b64 fs, {%2,%2}; "
        "mul.rn.f32x2 p, p, fs; mov.b64 {%0,%1}, p; }"
        : "+f"(v.x), "+f"(v.y)
        : "f"(f));
    return v;
}
__device__ float2 fma2(float2 v, float f, float2 s) {
    asm("{ .reg .b64 p, fs, sm; mov.b64 sm, {%0,%1}; mov.b64 p, {%2,%3}; "
        "mov.b64 fs, {%4,%4}; fma.rn.f32x2 sm, p, fs, sm; mov.b64 {%0,%1}, sm; }"
        : "+f"(s.x), "+f"(s.y)
        : "f"(v.x), "f"(v.y), "f"(f));
    return s;
}
__device__ void replay_com(float (&held)[VPW][KP], int val, const HistTile& h, int first, int cnt) {
    const int lane = static_cast<int>(threadIdx.x % W);
    for (int r = first; r < cnt; ++r) {
        const float d = h.decay[r];
#pragma unroll
        for (int k = 0; k < KP; ++k) {
            const float key = h.keys[r][(k * W) + lane];
#pragma unroll
            for (int p = 0; p < VPW; p += 2) {
                const float2 u =
                    fma2({h.updates[r][val + (p * VW)], h.updates[r][val + ((p + 1) * VW)]}, key,
                         mul2({held[p][k], held[p + 1][k]}, d));
                held[p][k] = u.x;
                held[p + 1][k] = u.y;
            }
        }
    }
}
template <typename S, int R>
__device__ void load_draft(const Lane& j, Cursor c, TextGdnWeights w, DraftTile<R>& d,
                           HistCols cols, bool store_dec) {
    if (const int r0 = static_cast<int>(threadIdx.x); r0 < j.rows) {
        const int idx = r0 * S::value_heads + cols.head;
        const float in = __bfloat162float(j.inputs.a[idx]) + __bfloat162float(w.dt_bias[cols.head]);
        const float dt = fmaxf(in, 0.0F) + log1pf(expf(-fabsf(in)));
        const float dec = expf(-expf(__bfloat162float(w.a_log[cols.head])) * dt);
        d.gates[r0] = {dec, sig(__bfloat162float(j.inputs.b[idx]))};
        if (store_dec)
            j.state.decay[slot(c, c.committed + r0) * S::value_heads + cols.head] = dec;
    }
    const int ch = static_cast<int>(threadIdx.x % D);
    const int key = static_cast<int>(threadIdx.x / D);
    const int qk = cols.head / S::heads_per_qk * D;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= j.rows)
            break;
        const float* src =
            key ? j.state.keys + slot(c, c.committed + r) * S::qk_width + qk : q_row<S>(j, r) + qk;
        d.qk[r][key][ch] = src[ch];
    }
    if (const int vr = static_cast<int>(threadIdx.x / TV); vr < j.rows)
        d.targets[vr][threadIdx.x % TV] =
            v_row<S>(j, vr)[cols.feat + static_cast<int>(threadIdx.x % TV)];
}
__device__ DraftRes solve_row(float (&held)[VPW][KP], const float (&qk)[2][D], int lane, float2 g,
                              const float (&tgt)[VPW]) {
    DraftRes res{};
    float pred[VPW]{};
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const float key = qk[1][(k * W) + lane];
#pragma unroll
        for (int p = 0; p < VPW; p += 2) {
            const float2 d = mul2({held[p][k], held[p + 1][k]}, g.x);
            held[p][k] = d.x;
            held[p + 1][k] = d.y;
            const float2 s = fma2(d, key, {pred[p], pred[p + 1]});
            pred[p] = s.x;
            pred[p + 1] = s.y;
        }
    }
    warp_sum_vals(pred);
#pragma unroll
    for (int p = 0; p < VPW; ++p)
        res.upd[p] = g.y * (tgt[p] - pred[p]);
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int ch = (k * W) + lane;
        const float key = qk[1][ch];
        const float q = qk[0][ch];
#pragma unroll
        for (int p = 0; p < VPW; p += 2) {
            const float2 u = fma2({res.upd[p], res.upd[p + 1]}, key, {held[p][k], held[p + 1][k]});
            held[p][k] = u.x;
            held[p + 1][k] = u.y;
            const float2 s = fma2(u, q, {res.obs[p], res.obs[p + 1]});
            res.obs[p] = s.x;
            res.obs[p + 1] = s.y;
        }
    }
    warp_sum_vals(res.obs);
    return res;
}
template <int R>
__device__ void solve_drafts(int rows, DraftTile<R>& d, int val, float (&held)[VPW][KP]) {
    const int lane = static_cast<int>(threadIdx.x % W);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= rows)
            break;
        float tgt[VPW];
#pragma unroll
        for (int p = 0; p < VPW; ++p)
            tgt[p] = __bfloat162float(d.targets[r][val + (p * VW)]);
        const auto res = solve_row(held, d.qk[r], lane, d.gates[r], tgt);
        if (lane == 0) {
#pragma unroll
            for (int p = 0; p < VPW; ++p) {
                const int col = val + (p * VW);
                d.updates[r][col] = res.upd[p];
                d.observables[r][col] = __float2bfloat16(res.obs[p]);
            }
        }
    }
}
template <typename S, int R, bool Async = false, typename Jobs>
__global__ void recurrent(const __grid_constant__ Jobs jobs, int mr, TextGdnWeights w) {
    const auto& j = get_lane(jobs);
    const auto st = j.state;
    if (!valid_lane(j, mr) || !valid_state(st))
        return;
    const auto c = *st.cursor;
    if (!idle(c))
        return;
    const int hd = static_cast<int>(blockIdx.x / TI);
    const int tile = static_cast<int>(blockIdx.x % TI);
    const int lane = static_cast<int>(threadIdx.x % W);
    const int val = static_cast<int>(threadIdx.x / W);
    const int feat = (hd * D) + (tile * TV);
    auto* anc = st.checkpoint.recurrent + (feat + val) * D;
    __shared__ HistTile hist;
    __shared__ DraftTile<R> draft;
    float held[VPW][KP];
    const bool ac =
        Async && ((reinterpret_cast<up>(st.keys) | reinterpret_cast<up>(st.updates)) & 15U) == 0;
    load_hist<S, Async>(st, c, {hd, feat}, c.committed, hist, ac);
    load_draft<S>(j, c, w, draft, {hd, feat}, tile == 0);
    read_held(held, anc, lane);
    if constexpr (Async)
        if (ac)
            asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    int first = 0;
    if (c.committed >= window) {
        replay_com(held, val, hist, 0, window);
        write_held(held, anc, lane);
        first = window;
    }
    replay_com(held, val, hist, first, c.committed);
    solve_drafts(j.rows, draft, val, held);
    __syncthreads();
    if (const int r = static_cast<int>(threadIdx.x / TV); r < j.rows) {
        const int col = static_cast<int>(threadIdx.x % TV);
        j.state.updates[slot(c, c.committed + r) * S::value_width + feat + col] =
            draft.updates[r][col];
        j.observable[r * S::value_width + feat + col] = draft.observables[r][col];
    }
}
template <typename S, typename Jobs>
__global__ void finish(const __grid_constant__ Jobs jobs, int mr, const bf16* norm) {
    const auto& j = get_lane(jobs);
    if (!valid_lane(j, mr) || !valid_state(j.state))
        return;
    const int lane = static_cast<int>(threadIdx.x % W);
    const int grp = static_cast<int>((blockIdx.x * FW) + (threadIdx.x / W));
    if (grp >= j.rows * S::value_heads)
        return;
    const int base = grp * D;
    float el[KP];
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        el[k] = __bfloat162float(j.observable[base + (k * W) + lane]);
        sq += warp_sum(el[k] * el[k]);
    }
    const float inv = rsqrtf((sq / D) + EPS);
#pragma unroll
    for (int k = 0; k < KP; ++k) {
        const int f = (k * W) + lane;
        const float g = __bfloat162float(j.z[base + f]);
        j.output[base + f] =
            __float2bfloat16(el[k] * inv * __bfloat162float(norm[f]) * (g * sig(g)));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        auto c = *j.state.cursor;
        if (!idle(c))
            return;
        if (c.committed >= window) {
            c.first = slot(c, window);
            c.committed -= window;
        }
        if (j.commit_all)
            c.committed += j.rows;
        else
            c.pending = j.rows;
        *j.state.cursor = c;
    }
}
__device__ int acc_cnt(FixedAcc a, [[maybe_unused]] int i) {
    return a.rows;
}
__device__ int acc_cnt(const int* a, int i) {
    return a[i];
}
__device__ Cursor* get_cur(Cursor* c, int i) {
    return c + i;
}
__device__ Cursor* get_cur(const Lane* j, int i) {
    return j[i].state.cursor;
}
template <typename Jobs, typename Cnt> __global__ void accept(Jobs jobs, Cnt acc, int cnt) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i >= cnt)
        return;
    auto* c = get_cur(jobs, i);
    if (!c)
        return;
    const int rows = acc_cnt(acc, i);
    if (const auto cur = *c; rows >= 0 && rows <= cur.pending) {
        c->committed = cur.committed + rows;
        c->pending = 0;
    }
}
__device__ int mat_cnt(Cursor c, int bnd, bool inp) {
    const int n = bnd < 0 ? c.committed : bnd;
    return (n > c.committed || n > MC || (inp && (c.pending != 0 || n != c.committed))) ? -1 : n;
}
template <typename S>
__global__ void materialize_recurrent(State s, TextGdnState dst, int bnd, bool inp) {
    const auto c = *s.cursor;
    const int n = mat_cnt(c, bnd, inp);
    if (n < 0 || (n == 0 && inp))
        return;
    const int hd = static_cast<int>(blockIdx.x / TI);
    const int lane = static_cast<int>(threadIdx.x % W);
    const int val = static_cast<int>(threadIdx.x / W);
    const int feat = (hd * D) + (static_cast<int>(blockIdx.x % TI) * TV);
    const int off = (feat + val) * D;
    __shared__ HistTile h;
    float held[VPW][KP];
    load_hist<S>(s, c, {hd, feat}, n, h);
    read_held(held, s.checkpoint.recurrent + off, lane);
    __syncthreads();
    replay_com(held, val, h, 0, n);
    write_held(held, dst.recurrent + off, lane);
}
template <typename S>
__global__ void materialize_conv(State s, TextGdnState dst, int bnd, bool inp) {
    const auto c = *s.cursor;
    const int n = mat_cnt(c, bnd, inp);
    if (n < 0 || (n == 0 && inp))
        return;
    const int ch = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    bf16 samples[T];
#pragma unroll
    for (int t = 0; t < T; ++t)
        samples[t] = raw_s<S>(s, c, n - T + t, ch);
#pragma unroll
    for (int t = 0; t < T; ++t)
        dst.history[(ch * T) + t] = samples[t];
}
__global__ void reset_materialized(Cursor* c, int bnd) {
    if (mat_cnt(*c, bnd, true) >= 0)
        *c = {};
}
template <typename S, int R, typename Jobs>
cudaError_t launch_k(Jobs jobs, int cnt, int mr, TextGdnWeights w, cudaStream_t st) {
    convolve<S, R><<<dim3((S::qk_width + S::value_width) / D, 1, cnt), 2 * D, 0, st>>>(
        jobs, mr, w.convolution);
    if (const auto s = cudaPeekAtLastError(); s != cudaSuccess)
        return s;
    const dim3 rg(S::value_heads * TI, 1, cnt);
    if constexpr (std::is_same_v<S, GdnFull> && R == DR && std::is_same_v<Jobs, const Lane*>)
        if (cnt <= 3 && mr == DR)
            recurrent<S, R, true><<<rg, VW * W, 0, st>>>(jobs, mr, w);
        else
            recurrent<S, R><<<rg, VW * W, 0, st>>>(jobs, mr, w);
    else
        recurrent<S, R><<<rg, VW * W, 0, st>>>(jobs, mr, w);
    if (const auto s = cudaPeekAtLastError(); s != cudaSuccess)
        return s;
    finish<S><<<dim3(mr * S::value_heads / FW, 1, cnt), FW * W, 0, st>>>(jobs, mr, w.norm);
    return cudaPeekAtLastError();
}
template <typename Jobs>
cudaError_t launch_sh(bool loc, Jobs jobs, int cnt, int mr, TextGdnWeights w, cudaStream_t st) {
    if (!w.convolution || !w.a_log || !w.dt_bias || !w.norm)
        return cudaErrorInvalidValue;
    if (mr == 1)
        return loc ? launch_k<GdnLocal, 1>(jobs, cnt, mr, w, st)
                   : launch_k<GdnFull, 1>(jobs, cnt, mr, w, st);
    return loc ? launch_k<GdnLocal, DR>(jobs, cnt, mr, w, st)
               : launch_k<GdnFull, DR>(jobs, cnt, mr, w, st);
}
template <typename S>
cudaError_t enq_mat(State s, TextGdnState dst, int bnd, bool inp, cudaStream_t st) {
    materialize_recurrent<S><<<S::value_heads * TI, VW * W, 0, st>>>(s, dst, bnd, inp);
    if (const auto r = cudaPeekAtLastError(); r != cudaSuccess)
        return r;
    materialize_conv<S><<<S::qkv_width / D, D, 0, st>>>(s, dst, bnd, inp);
    if (const auto r = cudaPeekAtLastError(); r != cudaSuccess || !inp)
        return r;
    reset_materialized<<<1, 1, 0, st>>>(s.cursor, bnd);
    return cudaPeekAtLastError();
}
}
cudaError_t launch(bool loc, Lane lane, TextGdnWeights w, cudaStream_t st, const State* dev) {
    if (!valid_lane(lane, DR) || ((dev == nullptr) && !valid_state(lane.state)))
        return cudaErrorInvalidValue;
    return launch_sh(loc, SingleLane{lane, dev}, 1, lane.rows, w, st);
}
cudaError_t launch(bool loc, const Lanes& lanes, int cnt, int mr, TextGdnWeights w,
                   cudaStream_t st) {
    if (cnt <= 0 || cnt > max_packed_lanes || mr <= 0 || mr > DR)
        return cudaErrorInvalidValue;
    for (int i = 0; i < cnt; ++i)
        if (!valid_lane(lanes.lanes[i], mr) || !valid_state(lanes.lanes[i].state))
            return cudaErrorInvalidValue;
    return launch_sh(loc, lanes, cnt, mr, w, st);
}
cudaError_t launch(bool loc, const Lane* lanes, int cnt, int mr, TextGdnWeights w,
                   cudaStream_t st) {
    if ((lanes == nullptr) || cnt <= 0 || cnt > max_device_lanes || mr <= 0 || mr > DR)
        return cudaErrorInvalidValue;
    return launch_sh(loc, lanes, cnt, mr, w, st);
}
cudaError_t commit(Cursor* cursors, int layers, int acc, cudaStream_t st) {
    if ((cursors == nullptr) || layers <= 0 || acc < 0 || acc > DR)
        return cudaErrorInvalidValue;
    accept<<<1 + ((layers - 1) / 128), 128, 0, st>>>(cursors, FixedAcc{acc}, layers);
    return cudaPeekAtLastError();
}
cudaError_t commit(const Lane* lanes, const int* acc, int cnt, cudaStream_t st) {
    if ((lanes == nullptr) || (acc == nullptr) || cnt <= 0 || cnt > max_device_lanes)
        return cudaErrorInvalidValue;
    accept<<<1 + ((cnt - 1) / 128), 128, 0, st>>>(lanes, acc, cnt);
    return cudaPeekAtLastError();
}
cudaError_t materialize(bool loc, State s, TextGdnState dst, cudaStream_t st, int bnd) {
    if (!valid_state(s) || (dst.history == nullptr) || (dst.recurrent == nullptr) || bnd < -1 ||
        bnd > MC)
        return cudaErrorInvalidValue;
    const bool inp = s.checkpoint.recurrent == dst.recurrent;
    if (inp != (s.checkpoint.history == dst.history))
        return cudaErrorInvalidValue;
    return loc ? enq_mat<GdnLocal>(s, dst, bnd, inp, st) : enq_mat<GdnFull>(s, dst, bnd, inp, st);
}
}
