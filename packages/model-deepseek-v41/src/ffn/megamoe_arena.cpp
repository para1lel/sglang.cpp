#include "sglang/model_deepseek_v41/detail/megamoe_arena.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include <algorithm>
#include <stdexcept>
#include <string>
namespace sglang::deepseek_v41 {
namespace {
constexpr size_t up_elems(int inter) noexcept {
    return size_t{2} * static_cast<size_t>(inter) * hidden_width;
}
constexpr size_t down_elems(int inter) noexcept {
    return static_cast<size_t>(inter) * hidden_width;
}
constexpr size_t scale_elems(int inter) noexcept {
    return (up_elems(inter) + down_elems(inter)) / megamoe_detail::scale_width;
}
constexpr int round_cap_for(ParallelConfig par) noexcept {
    return par.dp >= 4 ? 16384 : megamoe_detail::default_capacity;
}
constexpr int tp_max_inter(int32_t tp) noexcept {
    return tp == 2 ? 1152 : 640;
}
constexpr size_t align256(size_t n) noexcept {
    return (n + 255U) & ~size_t{255};
}
}
namespace megamoe_detail {
size_t padded_scale_rows(size_t rows) noexcept {
    return ((rows + scale_rows - 1) / scale_rows) * scale_rows;
}
ArenaGeom arena_geom(ParallelConfig par) noexcept {
    const int loc_e = target_experts / par.ep;
    const int rcap = round_cap_for(par);
    const int slots = rcap * par.dp * target_top_k;
    const int r_inter = (par.tp > 1 && par.ep == 1) ? tp_max_inter(par.tp) : 2304;
    const int s_inter = par.tp > 1 ? tp_max_inter(par.tp) : 2304;
    const bool dedup = par.tp == 1 && par.ep > 1;
    const int combine_slots = dedup ? std::max(par.ep, target_top_k) : target_top_k;
    const size_t unique_cap = dedup ? static_cast<size_t>(rcap) * par.dp : 0;
    return {loc_e, slots, r_inter, s_inter, rcap, combine_slots, unique_cap};
}
RankArena layout_arena(void* base_ptr, ArenaGeom g, size_t cutlass_ws_bytes) {
    auto* base = static_cast<uint8_t*>(base_ptr);
    size_t off = 0;
    const auto alloc = [&](size_t bytes) -> uint8_t* {
        off = align256(off);
        auto* p = base != nullptr ? base + off : nullptr;
        off += bytes;
        return p;
    };
    const auto rcap = static_cast<size_t>(g.round_cap);
    const auto max_slots = static_cast<size_t>(g.max_slots);
    const auto max_loc = static_cast<size_t>(g.max_local_experts);
    const size_t max_sf = ((max_slots + scale_rows - 1) / scale_rows) + max_loc;
    const auto r_int = static_cast<size_t>(g.max_routed_inter);
    const auto s_int = static_cast<size_t>(g.max_shared_inter);
    const auto c_slots = static_cast<size_t>(g.combine_slots);
    RankArena a{};
    a.peer_x_fp8 = alloc(rcap * hidden_width);
    a.peer_x_sf = alloc(rcap * (hidden_width / scale_width));
    a.peer_topk_idx = reinterpret_cast<int32_t*>(alloc(rcap * target_top_k * 4));
    a.peer_topk_w = reinterpret_cast<float*>(alloc(rcap * target_top_k * 4));
    a.peer_combine_buf = reinterpret_cast<__nv_bfloat16*>(
        alloc(rcap * c_slots * hidden_width * sizeof(__nv_bfloat16)));
    a.barrier_flags = reinterpret_cast<uint64_t*>(alloc(max_ranks * sizeof(uint64_t)));
    a.local_epoch = reinterpret_cast<uint64_t*>(alloc(sizeof(uint64_t)));
    a.req_rows = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
    a.staged_rows = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
    a.shared_x_sf = alloc(padded_scale_rows(rcap) * (hidden_width / scale_width));
    a.shared_l1_out =
        reinterpret_cast<__nv_bfloat16*>(alloc(rcap * 2 * s_int * sizeof(__nv_bfloat16)));
    a.shared_act_fp8 = alloc(rcap * s_int);
    a.shared_act_sf = alloc(padded_scale_rows(rcap) * (s_int / scale_width));
    a.shared_l2_out =
        reinterpret_cast<__nv_bfloat16*>(alloc(rcap * hidden_width * sizeof(__nv_bfloat16)));
    off = align256(off);
    const size_t stage_off = off;
    a.grouped_x_fp8 = alloc(max_slots * hidden_width);
    a.grouped_l1_out =
        reinterpret_cast<__nv_bfloat16*>(alloc(max_slots * 2 * r_int * sizeof(__nv_bfloat16)));
    const size_t l2_out_bytes = max_slots * hidden_width * sizeof(__nv_bfloat16);
    if (off - stage_off < l2_out_bytes)
        off = stage_off + l2_out_bytes;
    a.grouped_l2_out =
        reinterpret_cast<__nv_bfloat16*>(base != nullptr ? base + stage_off : nullptr);
    a.grouped_x_sf_bytes = max_sf * scale_rows * (hidden_width / scale_width);
    a.grouped_x_sf = alloc(a.grouped_x_sf_bytes);
    a.grouped_act_fp8 = alloc(max_slots * r_int);
    a.grouped_act_sf_bytes = max_sf * scale_rows * (r_int / scale_width);
    a.grouped_act_sf = alloc(a.grouped_act_sf_bytes);
    a.tokens_per_expert = reinterpret_cast<int32_t*>(alloc(max_loc * sizeof(int32_t)));
    a.expert_sf_off = reinterpret_cast<uint32_t*>(alloc((max_loc + 1) * sizeof(uint32_t)));
    a.total_assigned = reinterpret_cast<uint32_t*>(alloc(sizeof(uint32_t)));
    a.slot_meta = reinterpret_cast<SlotMeta*>(alloc(max_slots * sizeof(SlotMeta)));
    if (g.unique_tok_cap > 0) {
        a.unique_toks = alloc(g.unique_tok_cap * SGLANG_OPS_DEEPSEEK_UNIQUE_TOK_BYTES);
        a.total_unique = reinterpret_cast<uint32_t*>(alloc(sizeof(uint32_t)));
    }
    const size_t ptr_arr = max_loc * sizeof(void*);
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
PackedWeights packed_weights(const DeviceBuffer& storage, int count, int bits, int inter) {
    auto* base = static_cast<uint8_t*>(storage.data());
    const size_t up_sz = static_cast<size_t>(count) * up_elems(inter) * bits / 8;
    const size_t down_sz = static_cast<size_t>(count) * down_elems(inter) * bits / 8;
    return {
        base,
        base + up_sz + down_sz,
        base + up_sz,
        base + up_sz + down_sz + (static_cast<size_t>(count) * up_elems(inter) / scale_width),
    };
}
}
MegaMoeWeights::MegaMoeWeights(int device, int local_experts, int routed_inter, int shared_inter)
    : device_(device), experts_(local_experts), routed_inter_(routed_inter),
      shared_inter_(shared_inter),
      routed_(device, static_cast<size_t>(local_experts) *
                          (((up_elems(routed_inter) + down_elems(routed_inter)) / 2) +
                           scale_elems(routed_inter))),
      shared_(device,
              up_elems(shared_inter) + down_elems(shared_inter) + scale_elems(shared_inter)) {
}
size_t MegaMoeWeights::bytes() const noexcept {
    return routed_.size() + shared_.size();
}
int MegaMoeWeights::experts() const noexcept {
    return experts_;
}
int MegaMoeWeights::routed_inter() const noexcept {
    return routed_inter_;
}
int MegaMoeWeights::shared_inter() const noexcept {
    return shared_inter_;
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
    const int inter = shared ? shared_inter_ : routed_inter_;
    const size_t elems = down ? down_elems(inter) : up_elems(inter);
    const int bits = shared ? 8 : 4;
    const auto p = megamoe_detail::packed_weights(data(shared), shared ? 1 : experts_, bits, inter);
    const size_t idx = shared ? 0 : static_cast<size_t>(expert);
    auto* out_v = (down ? p.down : p.up) + (idx * elems * bits / 8);
    auto* out_s =
        (down ? p.down_scales : p.up_scales) + (idx * elems / megamoe_detail::scale_width);
    const DeviceGuard guard(device_);
    staging.reserve(device_, values.size() + scales.size());
    auto* in_v = static_cast<uint8_t*>(staging.data());
    auto* in_s = in_v + values.size();
    check_cuda(cudaMemcpy(in_v, values.data(), values.size(), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(in_s, scales.data(), scales.size(), cudaMemcpyHostToDevice));
    megamoe_detail::launch_pack_projection(in_v, in_s, out_v, out_s, proj, shared, inter);
    uploaded_.set(slot);
}
void enable_mega_moe_peers(std::span<const int> devices) {
    for (const int dev : devices) {
        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, dev));
        if (prop.major != 10 || prop.minor != 0 || prop.multiProcessorCount != target_mega_sms)
            throw std::runtime_error("DeepSeek-V4.1 requires B200 GPUs (SM100, 148 SMs)");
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
size_t FfnWorkspace::device_bytes() const noexcept {
    return logits.size() + routing.size();
}
void reserve_ffn_gate(const FfnRank& rank) {
    const int ex = rank.weights->router.rows;
    int slots = rank.rows * 8;
    if (ex == megamoe_detail::target_experts) {
        slots = 0;
        for (int r = 1; r <= rank.rows; ++r)
            slots = std::max(slots, r * ops_deepseek_v41().megamoe.gate_split_count(r, 1));
    }
    rank.workspace->logits.reserve(rank.device, static_cast<size_t>(slots) * ex * 4U);
}
void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes) {
    const auto& w = *rank.weights;
    const int ex = w.router.rows;
    const int sp = ops_deepseek_v41().megamoe.gate_split_count(
        rank.rows, ex == megamoe_detail::target_experts ? 1 : 0);
    auto& scores = rank.workspace->logits;
    scores.reserve(rank.device, static_cast<size_t>(rank.rows) * ex * sp * sizeof(float));
    const SglangOpsDeepSeekGateLaunchV1 req{
        rank.input,
        w.router.data,
        w.bias,
        w.image_bias,
        rank.image_mask,
        static_cast<float*>(scores.data()),
        routes.ids,
        routes.weights,
        rank.rows,
        ex,
        sp,
    };
    check_cuda(ops_deepseek_v41().megamoe.gate_launch(&req, rank.stream));
}
FfnWeights load_ffn(const RankWeights& w, std::string_view pfx, int rank) {
    if (rank < 0 || rank >= max_ranks)
        throw std::invalid_argument("Invalid DeepSeek expert rank");
    const std::string p = std::string(pfx) + ".ffn";
    const Matrix r = w.at(p + ".gate.weight");
    const Matrix b = w.at(p + ".gate.bias");
    const Matrix ib = w.at(p + ".gate.bias_vl");
    if ((r.rows != megamoe_detail::target_experts && r.rows != megamoe_detail::draft_experts) ||
        r.cols != hidden_width || r.format != WeightFormat::bf16 || b.rows != r.rows ||
        b.cols != 1 || b.format != WeightFormat::fp32 || ib.rows != r.rows || ib.cols != 1 ||
        ib.format != WeightFormat::fp32)
        throw std::invalid_argument("Invalid DeepSeek routing tensors at " + p);
    const auto* packed = w.packed_ffn(pfx);
    if (packed == nullptr)
        throw std::runtime_error("Missing packed MegaMoE weights at " + p);
    return {
        r,
        static_cast<const float*>(b.data),
        static_cast<const float*>(ib.data),
        packed->experts(),
        r.rows == megamoe_detail::target_experts ? megamoe_detail::target_top_k
                                                 : megamoe_detail::draft_top_k,
        packed,
    };
}
}
