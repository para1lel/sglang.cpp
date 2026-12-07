#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/model_deepseek_v41/megamoe_gemm.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
constexpr int intermediate = 2304;
constexpr int capacity = 1920;
constexpr int sm_count = target_mega_sms;
constexpr int target_experts = 384;
constexpr int target_top_k = 6;
constexpr int draft_experts = 128;
constexpr int draft_top_k = 3;
constexpr int max_local_experts = target_experts / dep_ranks;
constexpr int max_slots = capacity * dep_ranks * target_top_k;
constexpr int scale_width = 32;
constexpr int scale_rows = 128;
constexpr int scale_tile_cols = 4;
constexpr int max_sf_blocks = ((max_slots + scale_rows - 1) / scale_rows) + max_local_experts;
constexpr float swiglu_limit = 10.0F;
constexpr size_t up_elements = size_t{2} * intermediate * hidden_width;
constexpr size_t down_elements = size_t{intermediate} * hidden_width;
constexpr size_t all_scales = (up_elements + down_elements) / scale_width;
constexpr size_t output_row_bytes = size_t{hidden_width} * sizeof(__nv_bfloat16);
constexpr unsigned persistent_blocks = 512;
struct MegaExpertSlice {
    int source;
    int first;
    int rows;
    int output;
};
struct MegaExpertTail {
    int owner;
    int first;
    int length;
    std::array<int, dep_ranks> scratch;
};
struct PackedWeights {
    uint8_t* up;
    uint8_t* up_scales;
    uint8_t* down;
    uint8_t* down_scales;
};
struct LayerBinding {
    PackedWeights routed;
    PackedWeights shared;
};
struct alignas(16) SlotMeta {
    uint16_t src_rank;
    uint16_t src_row;
    uint16_t src_k;
    uint16_t expert;
    uint32_t local_row;
    uint32_t sf_blk_off;
};
struct RankArena {
    uint8_t* peer_x_fp8;
    uint8_t* peer_x_sf;
    int32_t* peer_topk_idx;
    float* peer_topk_w;
    __nv_bfloat16* peer_combine_buf;
    uint64_t* barrier_flags;
    uint8_t* shared_x_sf;
    __nv_bfloat16* shared_l1_out;
    uint8_t* shared_act_fp8;
    uint8_t* shared_act_sf;
    __nv_bfloat16* shared_l2_out;
    uint8_t* grouped_x_fp8;
    __nv_bfloat16* grouped_l1_out;
    __nv_bfloat16* grouped_l2_out;
    uint8_t* grouped_x_sf;
    uint8_t* grouped_act_fp8;
    uint8_t* grouped_act_sf;
    int32_t* tokens_per_expert;
    uint32_t* expert_sf_off;
    uint32_t* total_assigned;
    SlotMeta* slot_meta;
    const uint8_t** ptr_b_l1;
    const uint8_t** ptr_sfb_l1;
    __nv_bfloat16** ptr_d_l1;
    const uint8_t** ptr_b_l2;
    const uint8_t** ptr_sfb_l2;
    __nv_bfloat16** ptr_d_l2;
    void* cutlass_ws;
    size_t cutlass_ws_bytes;
    size_t total_bytes;
};
struct PeerTable {
    std::array<const uint8_t*, dep_ranks> x_fp8;
    std::array<const uint8_t*, dep_ranks> x_sf;
    std::array<const int32_t*, dep_ranks> topk_idx;
    std::array<__nv_bfloat16*, dep_ranks> combine_buf;
    std::array<uint64_t*, dep_ranks> barrier_flags;
    std::array<int, dep_ranks> rows;
};
constexpr size_t align256(size_t n) noexcept {
    return (n + 255U) & ~size_t{255};
}
__host__ __device__ constexpr size_t padded_rows(size_t rows) noexcept {
    return ((rows + scale_rows - 1) / scale_rows) * scale_rows;
}
__device__ size_t scale_offset(size_t r, size_t c, size_t cols) {
    const size_t tile = ((r / scale_rows) * (cols / scale_tile_cols)) + (c / scale_tile_cols);
    return (tile * 512) + ((r % 32) * 16) + (((r % scale_rows) / 32) * 4) + (c % 4);
}
__device__ unsigned compute_ue8m0_exp(float amax) {
    const unsigned raw =
        ((__float_as_uint(fmaxf(amax, 1.0e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >>
        23U;
    return min(254U, max(1U, raw));
}
struct StageSlice {
    int rows;
    int start;
    int top_k;
};
struct DispatchConfig {
    int self;
    int local_experts;
    int top_k;
};
struct RequantDest {
    uint8_t* fp8;
    uint8_t* sf;
    size_t row;
};
struct CombineConfig {
    int out_offset;
    int top_k;
    int total_experts;
};
__device__ uint64_t load_acquire_sys(const uint64_t* ptr) {
    uint64_t val = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}
RankArena layout_arena(void* base_ptr, size_t cutlass_ws_bytes) {
    auto* base = static_cast<uint8_t*>(base_ptr);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> uint8_t* {
        off = align256(off);
        auto* p = base + off;
        off += bytes;
        return p;
    };
    RankArena a{};
    a.peer_x_fp8 = alloc(size_t{capacity} * hidden_width);
    a.peer_x_sf = alloc(size_t{capacity} * (hidden_width / scale_width));
    a.peer_topk_idx = reinterpret_cast<int32_t*>(alloc(size_t{capacity} * target_top_k * 4));
    a.peer_topk_w = reinterpret_cast<float*>(alloc(size_t{capacity} * target_top_k * 4));
    a.peer_combine_buf = reinterpret_cast<__nv_bfloat16*>(
        alloc(size_t{capacity} * target_top_k * hidden_width * sizeof(__nv_bfloat16)));
    a.barrier_flags = reinterpret_cast<uint64_t*>(alloc(dep_ranks * sizeof(uint64_t)));
    a.shared_x_sf = alloc(padded_rows(capacity) * (hidden_width / scale_width));
    a.shared_l1_out = reinterpret_cast<__nv_bfloat16*>(
        alloc(size_t{capacity} * 2 * intermediate * sizeof(__nv_bfloat16)));
    a.shared_act_fp8 = alloc(size_t{capacity} * intermediate);
    a.shared_act_sf = alloc(padded_rows(capacity) * (intermediate / scale_width));
    a.shared_l2_out = reinterpret_cast<__nv_bfloat16*>(
        alloc(size_t{capacity} * hidden_width * sizeof(__nv_bfloat16)));
    off = align256(off);
    const size_t stage_off = off;
    a.grouped_x_fp8 = alloc(size_t{max_slots} * hidden_width);
    a.grouped_l1_out = reinterpret_cast<__nv_bfloat16*>(
        alloc(size_t{max_slots} * 2 * intermediate * sizeof(__nv_bfloat16)));
    const size_t l2_out_bytes = size_t{max_slots} * hidden_width * sizeof(__nv_bfloat16);
    if (off - stage_off < l2_out_bytes)
        off = stage_off + l2_out_bytes;
    a.grouped_l2_out = reinterpret_cast<__nv_bfloat16*>(base + stage_off);
    a.grouped_x_sf = alloc(size_t{max_sf_blocks} * scale_rows * (hidden_width / scale_width));
    a.grouped_act_fp8 = alloc(size_t{max_slots} * intermediate);
    a.grouped_act_sf = alloc(size_t{max_sf_blocks} * scale_rows * (intermediate / scale_width));
    a.tokens_per_expert = reinterpret_cast<int32_t*>(alloc(max_local_experts * sizeof(int32_t)));
    a.expert_sf_off =
        reinterpret_cast<uint32_t*>(alloc((max_local_experts + 1) * sizeof(uint32_t)));
    a.total_assigned = reinterpret_cast<uint32_t*>(alloc(sizeof(uint32_t)));
    a.slot_meta = reinterpret_cast<SlotMeta*>(alloc(size_t{max_slots} * sizeof(SlotMeta)));
    const size_t ptr_arr = max_local_experts * sizeof(void*);
    a.ptr_b_l1 = reinterpret_cast<const uint8_t**>(alloc(ptr_arr));
    a.ptr_sfb_l1 = reinterpret_cast<const uint8_t**>(alloc(ptr_arr));
    a.ptr_d_l1 = reinterpret_cast<__nv_bfloat16**>(alloc(ptr_arr));
    a.ptr_b_l2 = reinterpret_cast<const uint8_t**>(alloc(ptr_arr));
    a.ptr_sfb_l2 = reinterpret_cast<const uint8_t**>(alloc(ptr_arr));
    a.ptr_d_l2 = reinterpret_cast<__nv_bfloat16**>(alloc(ptr_arr));
    a.cutlass_ws = alloc(cutlass_ws_bytes);
    a.cutlass_ws_bytes = cutlass_ws_bytes;
    a.total_bytes = align256(off);
    return a;
}
PackedWeights packed_weights(const DeviceBuffer& storage, int count, int bits) {
    auto* base = static_cast<uint8_t*>(storage.data());
    const size_t up_sz = static_cast<size_t>(count) * up_elements * bits / 8;
    const size_t down_sz = static_cast<size_t>(count) * down_elements * bits / 8;
    return {
        base,
        base + up_sz + down_sz,
        base + up_sz,
        base + up_sz + down_sz + (static_cast<size_t>(count) * up_elements / scale_width),
    };
}
MegaExpertTail mega_expert_tail(const std::array<int, dep_ranks>& rows,
                                const std::array<int, dep_ranks>& output_capacity) {
    const auto owner = static_cast<int>(std::max_element(rows.begin(), rows.end()) - rows.begin());
    MegaExpertTail tail{owner, rows[owner], 0, {}};
    if (rows[owner] <= capacity)
        return tail;
    int second = 0;
    int donor = 0;
    for (int rank = 0; rank < dep_ranks; ++rank) {
        if (rank == owner)
            continue;
        second = std::max(second, rows[rank]);
        tail.scratch[rank] = std::clamp(output_capacity[rank] - rows[rank], 0, capacity);
        donor += tail.scratch[rank];
    }
    const int first = ((second + capacity - 1) / capacity) * capacity;
    const int length = rows[owner] - first;
    if (length > capacity && donor != 0 &&
        (length + capacity + donor - 1) / (capacity + donor) < (length + capacity - 1) / capacity) {
        tail.first = first;
        tail.length = length;
    }
    return tail;
}
__global__ void pack_projection(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                                uint8_t* out_s, ExpertProjection proj, bool shared) {
    const int src_row = static_cast<int>(blockIdx.x);
    const bool down = proj == ExpertProjection::down;
    const int cols = down ? intermediate : hidden_width;
    const int row = down ? src_row : (src_row + (proj == ExpertProjection::up ? intermediate : 0));
    const int bytes = shared ? cols : cols / 2;
    for (int c = static_cast<int>(threadIdx.x); c < bytes; c += static_cast<int>(blockDim.x))
        out_v[(static_cast<size_t>(row) * bytes) + c] =
            in_v[(static_cast<size_t>(src_row) * bytes) + c];
    const int s_cols = cols / scale_width;
    const int s_row = shared ? src_row / scale_width : src_row;
    for (int c = static_cast<int>(threadIdx.x); c < s_cols; c += static_cast<int>(blockDim.x))
        out_s[scale_offset(row, c, s_cols)] = in_s[(static_cast<size_t>(s_row) * s_cols) + c];
}
__global__ void stage_quantize_tokens(const uint2* input, const int32_t* ids, const float* weights,
                                      RankArena arena, StageSlice slice) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const size_t s_cols = hidden_width / scale_width;
    const size_t blk = idx / 8;
    const size_t row = blk / s_cols;
    if (row >= padded_rows(slice.rows))
        return;
    const size_t col_blk = blk % s_cols;
    if (row >= static_cast<size_t>(slice.rows)) {
        if (idx % 8 == 0)
            arena.shared_x_sf[scale_offset(row, col_blk, s_cols)] = 0;
        return;
    }
    const size_t src_idx = (static_cast<size_t>(slice.start) * (hidden_width / 4)) + idx;
    const uint2 v = input[src_idx];
    const float a = __uint_as_float(v.x << 16U);
    const float b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16U);
    const float d = __uint_as_float(v.y & 0xffff0000U);
    float m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int delta = 4; delta > 0; delta /= 2)
        m = fmaxf(m, __shfl_xor_sync(mask, m, delta));
    const unsigned exp = compute_ue8m0_exp(m);
    const float inv = __uint_as_float((254U - exp) << 23U);
    auto* out32 = reinterpret_cast<uint32_t*>(arena.peer_x_fp8);
    out32[idx] = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3) |
                 (static_cast<unsigned>(
                      __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3))
                  << 16U);
    if (idx % 8 == 0) {
        const auto s = static_cast<uint8_t>(exp);
        arena.peer_x_sf[(row * s_cols) + col_blk] = s;
        arena.shared_x_sf[scale_offset(row, col_blk, s_cols)] = s;
    }
    const size_t total_routes = static_cast<size_t>(slice.rows) * slice.top_k;
    if (idx < total_routes) {
        const size_t src_slot = (static_cast<size_t>(slice.start) * slice.top_k) + idx;
        arena.peer_topk_idx[idx] = ids[src_slot];
        arena.peer_topk_w[idx] = weights[src_slot];
    }
}
__global__ void p2p_barrier_kernel(PeerTable peers, int self, uint64_t epoch) {
    const int peer = static_cast<int>(threadIdx.x);
    if (peer >= dep_ranks)
        return;
    if (peer == 0)
        __threadfence_system();
    __syncthreads();
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :
                 : "l"(peers.barrier_flags[peer] + self), "l"(epoch)
                 : "memory");
    while (load_acquire_sys(peers.barrier_flags[self] + peer) < epoch) {
    }
}
__global__ void plan_routed_dispatch(PeerTable peers, RankArena arena, DispatchConfig cfg) {
    __shared__ uint32_t counts[max_local_experts];
    __shared__ uint32_t offsets[max_local_experts + 1];
    __shared__ uint32_t sf_offs[max_local_experts + 1];
    __shared__ uint32_t cursors[max_local_experts];
    const int tid = static_cast<int>(threadIdx.x);
    const int base_expert = cfg.self * cfg.local_experts;
    if (tid < cfg.local_experts)
        counts[tid] = 0;
    __syncthreads();
    for (int r = 0; r < dep_ranks; ++r) {
        const int n = peers.rows[r] * cfg.top_k;
        const int32_t* ids = peers.topk_idx[r];
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
            const int ex = ids[i];
            if (ex >= base_expert && ex < base_expert + cfg.local_experts)
                atomicAdd(&counts[ex - base_expert], 1U);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t tok_sum = 0;
        uint32_t sf_sum = 0;
        for (int e = 0; e < cfg.local_experts; ++e) {
            offsets[e] = tok_sum;
            sf_offs[e] = sf_sum;
            cursors[e] = tok_sum;
            tok_sum += counts[e];
            sf_sum += (counts[e] + scale_rows - 1) / scale_rows;
        }
        offsets[cfg.local_experts] = tok_sum;
        sf_offs[cfg.local_experts] = sf_sum;
        arena.expert_sf_off[cfg.local_experts] = sf_sum;
        *arena.total_assigned = tok_sum;
    }
    __syncthreads();
    if (tid < cfg.local_experts) {
        const size_t tok = offsets[tid];
        const size_t sf = sf_offs[tid];
        arena.tokens_per_expert[tid] = static_cast<int32_t>(counts[tid]);
        arena.expert_sf_off[tid] = sf_offs[tid];
        arena.ptr_b_l1[tid] = arena.grouped_x_fp8 + (tok * hidden_width);
        arena.ptr_sfb_l1[tid] =
            arena.grouped_x_sf + (sf * scale_rows * (hidden_width / scale_width));
        arena.ptr_d_l1[tid] = arena.grouped_l1_out + (tok * 2 * intermediate);
        arena.ptr_b_l2[tid] = arena.grouped_act_fp8 + (tok * intermediate);
        arena.ptr_sfb_l2[tid] =
            arena.grouped_act_sf + (sf * scale_rows * (intermediate / scale_width));
        arena.ptr_d_l2[tid] = arena.grouped_l2_out + (tok * hidden_width);
    }
    __syncthreads();
    for (int r = 0; r < dep_ranks; ++r) {
        const int n = peers.rows[r] * cfg.top_k;
        const int32_t* ids = peers.topk_idx[r];
        for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
            const int ex = ids[i];
            if (ex >= base_expert && ex < base_expert + cfg.local_experts) {
                const auto e = static_cast<uint32_t>(ex - base_expert);
                const uint32_t slot = atomicAdd(&cursors[e], 1U);
                arena.slot_meta[slot] = {
                    static_cast<uint16_t>(r),
                    static_cast<uint16_t>(i / cfg.top_k),
                    static_cast<uint16_t>(i % cfg.top_k),
                    static_cast<uint16_t>(e),
                    slot - offsets[e],
                    sf_offs[e],
                };
            }
        }
    }
}
__global__ void gather_dispatched_tokens(PeerTable peers, RankArena arena, int local_experts) {
    const uint32_t total = *arena.total_assigned;
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int vec_cols = hidden_width / 16;
    constexpr int s_cols_l1 = hidden_width / scale_width;
    constexpr int s_cols_l2 = intermediate / scale_width;
    for (uint32_t slot = blockIdx.x; slot < total; slot += gridDim.x) {
        const SlotMeta m = arena.slot_meta[slot];
        const auto* src_v = reinterpret_cast<const uint4*>(peers.x_fp8[m.src_rank]) +
                            (static_cast<size_t>(m.src_row) * vec_cols);
        auto* dst_v =
            reinterpret_cast<uint4*>(arena.grouped_x_fp8) + (static_cast<size_t>(slot) * vec_cols);
        for (int c = tid; c < vec_cols; c += static_cast<int>(blockDim.x))
            dst_v[c] = src_v[c];
        const uint8_t* src_s =
            peers.x_sf[m.src_rank] + (static_cast<size_t>(m.src_row) * s_cols_l1);
        uint8_t* dst_s =
            arena.grouped_x_sf + (static_cast<size_t>(m.sf_blk_off) * scale_rows * s_cols_l1);
        for (int c = tid; c < s_cols_l1; c += static_cast<int>(blockDim.x))
            dst_s[scale_offset(m.local_row, c, s_cols_l1)] = src_s[c];
    }
    for (int e = static_cast<int>(blockIdx.x); e < local_experts;
         e += static_cast<int>(gridDim.x)) {
        const auto cnt = static_cast<size_t>(arena.tokens_per_expert[e]);
        const size_t pad = padded_rows(cnt);
        const size_t sf_off = arena.expert_sf_off[e];
        uint8_t* s1 = arena.grouped_x_sf + (sf_off * scale_rows * s_cols_l1);
        uint8_t* s2 = arena.grouped_act_sf + (sf_off * scale_rows * s_cols_l2);
        for (size_t r = cnt; r < pad; ++r) {
            for (int c = tid; c < s_cols_l1; c += static_cast<int>(blockDim.x))
                s1[scale_offset(r, c, s_cols_l1)] = 0;
            for (int c = tid; c < s_cols_l2; c += static_cast<int>(blockDim.x))
                s2[scale_offset(r, c, s_cols_l2)] = 0;
        }
    }
}
__device__ void swiglu_requant_row(const __nv_bfloat16* l1_row, RequantDest dst) {
    constexpr int s_cols = intermediate / scale_width;
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int lane = static_cast<int>(threadIdx.x % 32);
    for (int blk = warp; blk < s_cols; blk += 8) {
        const int col = (blk * scale_width) + lane;
        const float gate = __bfloat162float(l1_row[col]);
        const float up = __bfloat162float(l1_row[intermediate + col]);
        const float g = fminf(gate, swiglu_limit);
        const float u = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
        const float act = (g / (1.0F + expf(-g))) * u;
        float mx = fabsf(act);
        for (int o = 16; o > 0; o /= 2)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, o));
        const unsigned exp = compute_ue8m0_exp(mx);
        const float inv = __uint_as_float((254U - exp) << 23U);
        dst.fp8[col] = __nv_cvt_float_to_fp8(act * inv, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0)
            dst.sf[scale_offset(dst.row, blk, s_cols)] = static_cast<uint8_t>(exp);
    }
}
__global__ void swiglu_requant_routed(RankArena arena) {
    const uint32_t total = *arena.total_assigned;
    constexpr size_t s_cols = intermediate / scale_width;
    for (uint32_t slot = blockIdx.x; slot < total; slot += gridDim.x) {
        const SlotMeta m = arena.slot_meta[slot];
        const __nv_bfloat16* l1 =
            arena.grouped_l1_out + (static_cast<size_t>(slot) * 2 * intermediate);
        uint8_t* fp8 = arena.grouped_act_fp8 + (static_cast<size_t>(slot) * intermediate);
        uint8_t* sf =
            arena.grouped_act_sf + (static_cast<size_t>(m.sf_blk_off) * scale_rows * s_cols);
        swiglu_requant_row(l1, {fp8, sf, m.local_row});
    }
}
__global__ void swiglu_requant_shared(RankArena arena, int rows) {
    const size_t row = blockIdx.x;
    constexpr int s_cols = intermediate / scale_width;
    if (row >= static_cast<size_t>(rows)) {
        if (threadIdx.x < static_cast<unsigned>(s_cols))
            arena.shared_act_sf[scale_offset(row, threadIdx.x, s_cols)] = 0;
        return;
    }
    const __nv_bfloat16* l1 = arena.shared_l1_out + (row * 2 * intermediate);
    uint8_t* fp8 = arena.shared_act_fp8 + (row * intermediate);
    swiglu_requant_row(l1, {fp8, arena.shared_act_sf, row});
}
__global__ void scatter_routed_p2p(PeerTable peers, RankArena arena, int top_k) {
    const uint32_t total = *arena.total_assigned;
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int vec_cols = (hidden_width * sizeof(__nv_bfloat16)) / 16;
    for (uint32_t slot = blockIdx.x; slot < total; slot += gridDim.x) {
        const SlotMeta m = arena.slot_meta[slot];
        const auto* src = reinterpret_cast<const uint4*>(arena.grouped_l2_out) +
                          (static_cast<size_t>(slot) * vec_cols);
        const size_t dst_row = (static_cast<size_t>(m.src_row) * top_k) + m.src_k;
        auto* dst = reinterpret_cast<uint4*>(peers.combine_buf[m.src_rank]) + (dst_row * vec_cols);
        for (int c = tid; c < vec_cols; c += static_cast<int>(blockDim.x))
            dst[c] = src[c];
    }
}
__global__ void combine_reduce(RankArena arena, __nv_bfloat16* out, CombineConfig cfg) {
    const size_t row = blockIdx.x;
    const size_t col = (static_cast<size_t>(blockIdx.y) * blockDim.x) + threadIdx.x;
    if (col >= hidden_width)
        return;
    float acc = __bfloat162float(arena.shared_l2_out[(row * hidden_width) + col]);
    const size_t route_base = row * cfg.top_k;
    for (int k = 0; k < cfg.top_k; ++k) {
        const int ex = arena.peer_topk_idx[route_base + k];
        if (ex >= 0 && ex < cfg.total_experts) {
            const float w = arena.peer_topk_w[route_base + k];
            const size_t slot = ((route_base + k) * hidden_width) + col;
            acc += w * __bfloat162float(arena.peer_combine_buf[slot]);
        }
    }
    out[((static_cast<size_t>(cfg.out_offset) + row) * hidden_width) + col] =
        __float2bfloat16_rn(acc);
}
struct RankBuffer {
    RankBuffer() = default;
    RankBuffer(const RankBuffer&) = delete;
    RankBuffer& operator=(const RankBuffer&) = delete;
    RankBuffer(RankBuffer&&) = delete;
    RankBuffer& operator=(RankBuffer&&) = delete;
    ~RankBuffer() {
        if (transfer != nullptr)
            cudaEventDestroy(transfer);
    }
    DeviceBuffer data;
    RankArena arena{};
    cudaEvent_t transfer = nullptr;
};
}
MegaMoeWeights::MegaMoeWeights(int device, int local_experts)
    : device_(device), experts_(local_experts),
      routed_(device, static_cast<size_t>(local_experts) *
                          (((up_elements + down_elements) / 2) + all_scales)),
      shared_(device, up_elements + down_elements + all_scales) {
}
size_t MegaMoeWeights::bytes() const noexcept {
    return routed_.size() + shared_.size();
}
int MegaMoeWeights::experts() const noexcept {
    return experts_;
}
const DeviceBuffer& MegaMoeWeights::data(bool shared) const noexcept {
    return shared ? shared_ : routed_;
}
bool MegaMoeWeights::complete() const noexcept {
    const size_t slots = 3 * (static_cast<size_t>(experts_) + 1);
    for (size_t s = 0; s < slots; ++s)
        if (!uploaded_[s])
            return false;
    return true;
}
void MegaMoeWeights::upload(DeviceBuffer& staging, int expert, ExpertProjection proj,
                            std::string_view values, std::string_view scales) {
    const bool shared = expert < 0;
    const auto slot =
        static_cast<size_t>(3 * (shared ? experts_ : expert)) + static_cast<size_t>(proj);
    if (uploaded_.test(slot))
        throw std::invalid_argument("Duplicate MegaMoE projection");
    const bool down = proj == ExpertProjection::down;
    const size_t elems = down ? down_elements : up_elements;
    const int bits = shared ? 8 : 4;
    const auto p = packed_weights(data(shared), shared ? 1 : experts_, bits);
    const size_t idx = shared ? 0 : static_cast<size_t>(expert);
    auto* out_v = (down ? p.down : p.up) + (idx * elems * bits / 8);
    auto* out_s = (down ? p.down_scales : p.up_scales) + (idx * elems / scale_width);
    const DeviceGuard guard(device_);
    staging.reserve(device_, values.size() + scales.size());
    auto* in_v = static_cast<uint8_t*>(staging.data());
    auto* in_s = in_v + values.size();
    check_cuda(cudaMemcpy(in_v, values.data(), values.size(), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(in_s, scales.data(), scales.size(), cudaMemcpyHostToDevice));
    pack_projection<<<down ? hidden_width : intermediate, 128>>>(in_v, in_s, out_v, out_s, proj,
                                                                 shared);
    check_cuda(cudaGetLastError());
    uploaded_.set(slot);
}
class MegaMoeWorkspace::State {
  public:
    using LayerDesc = std::array<LayerBinding, dep_ranks>;
    std::array<RankBuffer, dep_ranks> buffers;
    std::array<LayerDesc, target_layers> target_desc{};
    std::array<LayerDesc, detail::draft_layers> draft_desc{};
    std::array<cudaStream_t, dep_ranks> streams{};
    mutable uint64_t barrier_epoch = 0;
    template <int Experts>
    void bind(LayerDesc& desc, const std::array<const MegaMoeWeights*, dep_ranks>& weights) const {
        for (int i = 0; i < dep_ranks; ++i) {
            if (weights[i] == nullptr || weights[i]->experts() != Experts / dep_ranks ||
                !weights[i]->complete())
                throw std::runtime_error("Incomplete MegaMoE weights");
            desc[i] = {
                packed_weights(weights[i]->data(false), weights[i]->experts(), 4),
                packed_weights(weights[i]->data(true), 1, 8),
            };
        }
    }
    PeerTable make_peers(const std::array<MegaExpertSlice, dep_ranks>& slices) const {
        PeerTable pt{};
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& a = buffers[i].arena;
            pt.x_fp8[i] = a.peer_x_fp8;
            pt.x_sf[i] = a.peer_x_sf;
            pt.topk_idx[i] = a.peer_topk_idx;
            pt.combine_buf[i] = a.peer_combine_buf;
            pt.barrier_flags[i] = a.barrier_flags;
            pt.rows[i] = slices[i].rows;
        }
        return pt;
    }
    void sync_peers(const std::array<FfnRank, dep_ranks>& ranks, const PeerTable& peers) const {
        const uint64_t ep = ++barrier_epoch;
        for (int i = 0; i < dep_ranks; ++i) {
            const DeviceGuard guard(ranks[i].device);
            p2p_barrier_kernel<<<1, dep_ranks, 0, ranks[i].stream>>>(peers, i, ep);
            check_cuda(cudaGetLastError());
        }
    }
    template <int Experts, int TopK>
    void launch_routed_rank(int rank, const LayerBinding& w, const FfnRank& r,
                            const PeerTable& peers, int max_n, bool use_2sm) const {
        constexpr int local_experts = Experts / dep_ranks;
        const auto& a = buffers[rank].arena;
        plan_routed_dispatch<<<1, 256, 0, r.stream>>>(peers, a, {rank, local_experts, TopK});
        check_cuda(cudaGetLastError());
        gather_dispatched_tokens<<<persistent_blocks, 128, 0, r.stream>>>(peers, a, local_experts);
        check_cuda(cudaGetLastError());
        const megamoe_detail::RoutedGemmOp l1{
            2 * intermediate, max_n,        hidden_width,        local_experts, r.device,
            sm_count,         use_2sm,      a.tokens_per_expert, w.routed.up,   w.routed.up_scales,
            a.ptr_b_l1,       a.ptr_sfb_l1, a.ptr_d_l1,          a.cutlass_ws,  a.cutlass_ws_bytes,
        };
        megamoe_detail::launch_routed_grouped_gemm(l1, r.stream);
        swiglu_requant_routed<<<persistent_blocks, 256, 0, r.stream>>>(a);
        check_cuda(cudaGetLastError());
        const megamoe_detail::RoutedGemmOp l2{
            hidden_width, max_n,        intermediate,        local_experts, r.device,
            sm_count,     use_2sm,      a.tokens_per_expert, w.routed.down, w.routed.down_scales,
            a.ptr_b_l2,   a.ptr_sfb_l2, a.ptr_d_l2,          a.cutlass_ws,  a.cutlass_ws_bytes,
        };
        megamoe_detail::launch_routed_grouped_gemm(l2, r.stream);
        scatter_routed_p2p<<<persistent_blocks, 256, 0, r.stream>>>(peers, a, TopK);
        check_cuda(cudaGetLastError());
    }
    void launch_shared_rank(int rank, const LayerBinding& w, const FfnRank& r, int rows) const {
        if (rows == 0)
            return;
        const auto& a = buffers[rank].arena;
        const megamoe_detail::SharedGemmOp l1{
            rows,         2 * intermediate, hidden_width, r.device,           sm_count,
            a.peer_x_fp8, a.shared_x_sf,    w.shared.up,  w.shared.up_scales, a.shared_l1_out,
        };
        megamoe_detail::launch_shared_dense_gemm(l1, r.stream);
        swiglu_requant_shared<<<static_cast<unsigned>(padded_rows(rows)), 256, 0, r.stream>>>(a,
                                                                                              rows);
        check_cuda(cudaGetLastError());
        const megamoe_detail::SharedGemmOp l2{
            rows,
            hidden_width,
            intermediate,
            r.device,
            sm_count,
            a.shared_act_fp8,
            a.shared_act_sf,
            w.shared.down,
            w.shared.down_scales,
            a.shared_l2_out,
        };
        megamoe_detail::launch_shared_dense_gemm(l2, r.stream);
    }
    template <int Experts, int TopK>
    void forward_round(const LayerDesc& desc, const std::array<FfnRank, dep_ranks>& ranks,
                       const std::array<FfnRoutes, dep_ranks>& routes,
                       const std::array<MegaExpertSlice, dep_ranks>& slices) const {
        int total = 0;
        for (const auto& sl : slices)
            total += sl.rows;
        if (total == 0)
            return;
        const int max_n = std::max(total, scale_rows);
        const bool use_2sm = (total * TopK) >= (32 * Experts);
        const PeerTable peers = make_peers(slices);
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& sl = slices[i];
            if (sl.rows == 0)
                continue;
            const auto& r = ranks[i];
            const auto& src = ranks[sl.source];
            const DeviceGuard guard(r.device);
            const size_t n = padded_rows(sl.rows) * (hidden_width / 4);
            stage_quantize_tokens<<<static_cast<unsigned>((n + 255) / 256), 256, 0, r.stream>>>(
                static_cast<const uint2*>(src.input), routes[sl.source].ids,
                routes[sl.source].weights, buffers[i].arena, {sl.rows, sl.first, TopK});
            check_cuda(cudaGetLastError());
        }
        sync_peers(ranks, peers);
        for (int i = 0; i < dep_ranks; ++i) {
            const DeviceGuard guard(ranks[i].device);
            launch_routed_rank<Experts, TopK>(i, desc[i], ranks[i], peers, max_n, use_2sm);
            launch_shared_rank(i, desc[i], ranks[i], slices[i].rows);
        }
        sync_peers(ranks, peers);
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& sl = slices[i];
            if (sl.rows == 0)
                continue;
            const auto& r = ranks[i];
            const DeviceGuard guard(r.device);
            combine_reduce<<<dim3(sl.rows, hidden_width / 256), 256, 0, r.stream>>>(
                buffers[i].arena, static_cast<__nv_bfloat16*>(r.output),
                {sl.output, TopK, Experts});
            check_cuda(cudaGetLastError());
        }
    }
    template <int Experts, int TopK>
    void forward_tail(const LayerDesc& desc, const std::array<FfnRank, dep_ranks>& ranks,
                      const std::array<FfnRoutes, dep_ranks>& routes,
                      const std::array<int, dep_ranks>& rows, const MegaExpertTail& tail) const {
        const auto& owner = ranks[tail.owner];
        auto* const ready = buffers[tail.owner].transfer;
        {
            const DeviceGuard guard(owner.device);
            check_cuda(cudaEventRecord(ready, owner.stream));
        }
        for (int w = 0; w < dep_ranks; ++w) {
            if (tail.scratch[w] == 0)
                continue;
            const DeviceGuard guard(ranks[w].device);
            check_cuda(cudaStreamWaitEvent(ranks[w].stream, ready, 0));
        }
        std::array<bool, dep_ranks> borrowed{};
        for (int first = tail.first; first < owner.rows;) {
            std::array<MegaExpertSlice, dep_ranks> slices{};
            const int last = tail.first + tail.length;
            const int loc = std::min(last - first, capacity);
            slices[tail.owner] = {tail.owner, first, loc, first};
            first += loc;
            for (int r = 0; r < dep_ranks; ++r) {
                if (r == tail.owner)
                    continue;
                const int cnt = std::min(last - first, tail.scratch[r]);
                slices[r] = {tail.owner, first, cnt, rows[r]};
                first += cnt;
            }
            forward_round<Experts, TopK>(desc, ranks, routes, slices);
            for (int w = 0; w < dep_ranks; ++w) {
                const auto& sl = slices[w];
                if (w == tail.owner || sl.rows == 0)
                    continue;
                const DeviceGuard guard(ranks[w].device);
                check_cuda(cudaMemcpyPeerAsync(
                    static_cast<uint8_t*>(owner.output) +
                        (static_cast<size_t>(sl.first) * output_row_bytes),
                    owner.device,
                    static_cast<const uint8_t*>(ranks[w].output) +
                        (static_cast<size_t>(sl.output) * output_row_bytes),
                    ranks[w].device, static_cast<size_t>(sl.rows) * output_row_bytes,
                    ranks[w].stream));
                borrowed[w] = true;
            }
        }
        for (int w = 0; w < dep_ranks; ++w) {
            if (!borrowed[w])
                continue;
            const DeviceGuard guard(ranks[w].device);
            check_cuda(cudaEventRecord(buffers[w].transfer, ranks[w].stream));
        }
        const DeviceGuard guard(owner.device);
        for (int w = 0; w < dep_ranks; ++w)
            if (borrowed[w])
                check_cuda(cudaStreamWaitEvent(owner.stream, buffers[w].transfer, 0));
    }
    template <int Experts, int TopK>
    void forward(const LayerDesc& desc, const std::array<FfnRank, dep_ranks>& ranks) const {
        std::array<FfnRoutes, dep_ranks> routes{};
        std::array<int, dep_ranks> rows{};
        std::array<int, dep_ranks> cap{};
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& r = ranks[i];
            if (r.stream != streams[i])
                throw std::logic_error("MegaMoE requires single stream per rank");
            rows[i] = r.rows;
            cap[i] = r.output_capacity;
            if (r.rows != 0) {
                const DeviceGuard guard(r.device);
                auto* ids = static_cast<int32_t*>(r.workspace->routing.data());
                routes[i] = {
                    ids,
                    reinterpret_cast<float*>(ids + (static_cast<size_t>(r.rows) * TopK)),
                };
                launch_ffn_gate(r, routes[i]);
            }
        }
        const auto tail = mega_expert_tail(rows, cap);
        for (int s = 0; s < tail.first; s += capacity) {
            std::array<MegaExpertSlice, dep_ranks> slices{};
            for (int r = 0; r < dep_ranks; ++r)
                slices[r] = {r, s, std::clamp(rows[r] - s, 0, capacity), s};
            forward_round<Experts, TopK>(desc, ranks, routes, slices);
        }
        if (tail.length != 0)
            forward_tail<Experts, TopK>(desc, ranks, routes, rows, tail);
    }
};
MegaMoeWorkspace::MegaMoeWorkspace(const std::array<int, dep_ranks>& devices,
                                   const std::array<cudaStream_t, dep_ranks>& streams,
                                   [[maybe_unused]] bool use_draft)
    : state_(std::make_unique<State>()) {
    const size_t cutlass_ws =
        megamoe_detail::routed_gemm_workspace_bytes({max_local_experts, devices[0], sm_count});
    const size_t bytes = layout_arena(nullptr, cutlass_ws).total_bytes;
    state_->streams = streams;
    for (int i = 0; i < dep_ranks; ++i) {
        const DeviceGuard guard(devices[i]);
        auto& buf = state_->buffers[i];
        buf.data.reserve(devices[i], bytes);
        buf.arena = layout_arena(buf.data.data(), cutlass_ws);
        check_cuda(cudaMemset(buf.arena.barrier_flags, 0, dep_ranks * sizeof(uint64_t)));
        check_cuda(cudaEventCreateWithFlags(&buf.transfer, cudaEventDisableTiming));
    }
}
MegaMoeWorkspace::~MegaMoeWorkspace() = default;
void MegaMoeWorkspace::bind(int layer, const std::array<const MegaMoeWeights*, dep_ranks>& weights,
                            [[maybe_unused]] const std::array<int, dep_ranks>& devices,
                            MegaMoePass pass) {
    if (pass == MegaMoePass::draft)
        state_->bind<draft_experts>(state_->draft_desc.at(layer), weights);
    else
        state_->bind<target_experts>(state_->target_desc.at(layer), weights);
}
void MegaMoeWorkspace::reserve_routes(const FfnRank& rank) {
    const DeviceGuard guard(rank.device);
    const auto slots = static_cast<size_t>(rank.rows) * rank.weights->top_k;
    rank.workspace->routing.reserve(rank.device, slots * (sizeof(int32_t) + sizeof(float)));
    reserve_ffn_gate(rank);
}
size_t MegaMoeWorkspace::bytes() const noexcept {
    size_t total = 0;
    for (const auto& b : state_->buffers)
        total += b.data.size();
    return total;
}
void MegaMoeWorkspace::forward(int layer, const std::array<FfnRank, dep_ranks>& ranks,
                               MegaMoePass pass) const {
    if (pass == MegaMoePass::draft)
        state_->forward<draft_experts, draft_top_k>(state_->draft_desc.at(layer), ranks);
    else
        state_->forward<target_experts, target_top_k>(state_->target_desc.at(layer), ranks);
}
void enable_mega_moe_peers(const std::array<int, dep_ranks>& devices) {
    for (const int dev : devices) {
        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, dev));
        if (prop.major != 10 || prop.minor != 0 || prop.multiProcessorCount != target_mega_sms)
            throw std::runtime_error("DeepSeek-V4.1 requires 4x B200 (SM100, 148 SMs)");
        const DeviceGuard guard(dev);
        for (const int peer : devices) {
            if (dev == peer)
                continue;
            int access = 0;
            int atomic = 0;
            check_cuda(cudaDeviceCanAccessPeer(&access, dev, peer));
            check_cuda(
                cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported, dev, peer));
            if (access == 0 || atomic == 0)
                throw std::runtime_error("DeepSeek-V4.1 requires NVLink P2P with native atomics");
            const auto st = cudaDeviceEnablePeerAccess(peer, 0);
            if (st == cudaErrorPeerAccessAlreadyEnabled)
                static_cast<void>(cudaGetLastError());
            else
                check_cuda(st);
        }
    }
}
}
