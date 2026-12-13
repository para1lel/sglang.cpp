#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include "sglang/model_deepseek_v41/detail/rank_pool.h"
#include "sglang/model_deepseek_v41/megamoe_gemm.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using megamoe_detail::PeerTable;
using megamoe_detail::RankArena;
using megamoe_detail::SlotMeta;
constexpr int capacity = 4096;
constexpr int sm_count = target_mega_sms;
constexpr int target_experts = 384;
constexpr int target_top_k = 6;
constexpr int draft_experts = 128;
constexpr int draft_top_k = 3;
constexpr int scale_width = 32;
constexpr int scale_rows = 128;
constexpr int max_graph_rows = 384;
constexpr size_t output_row_bytes = size_t{hidden_width} * sizeof(__nv_bfloat16);
constexpr std::array target_graph_buckets{
    0, 8, 16, 32, 64, 96, 144, 168, 192, 216, 240, 288, 336, 384,
};
constexpr std::array draft_graph_buckets{0, 5, 10, 20, 40, 60, 120, 160, 240, 320};
constexpr size_t up_elems(int inter) noexcept {
    return size_t{2} * static_cast<size_t>(inter) * hidden_width;
}
constexpr size_t down_elems(int inter) noexcept {
    return static_cast<size_t>(inter) * hidden_width;
}
constexpr size_t scale_elems(int inter) noexcept {
    return (up_elems(inter) + down_elems(inter)) / scale_width;
}
constexpr int round_cap_for(ParallelConfig par) noexcept {
    return par.dp >= 8 ? 2048 : capacity;
}
constexpr int tp_max_inter(int32_t tp) noexcept {
    return tp == 2 ? 1152 : 640;
}
struct ArenaGeom {
    int max_local_experts, max_slots, max_routed_inter, max_shared_inter, round_cap;
};
ArenaGeom arena_geom(ParallelConfig par) noexcept {
    const int loc_e = target_experts / par.ep;
    const int rcap = round_cap_for(par);
    const int slots = rcap * par.dp * target_top_k;
    const int r_inter = (par.tp > 1 && par.ep == 1) ? tp_max_inter(par.tp) : 2304;
    const int s_inter = par.tp > 1 ? tp_max_inter(par.tp) : 2304;
    return {loc_e, slots, r_inter, s_inter, rcap};
}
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
    std::array<int, max_ranks> scratch;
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
    int local_experts;
    int routed_inter;
    int shared_inter;
};
constexpr size_t align256(size_t n) noexcept {
    return (n + 255U) & ~size_t{255};
}
constexpr size_t padded_rows(size_t rows) noexcept {
    return ((rows + scale_rows - 1) / scale_rows) * scale_rows;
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
    RankArena a{};
    a.peer_x_fp8 = alloc(rcap * hidden_width);
    a.peer_x_sf = alloc(rcap * (hidden_width / scale_width));
    a.peer_topk_idx = reinterpret_cast<int32_t*>(alloc(rcap * target_top_k * 4));
    a.peer_topk_w = reinterpret_cast<float*>(alloc(rcap * target_top_k * 4));
    a.peer_combine_buf = reinterpret_cast<__nv_bfloat16*>(
        alloc(rcap * target_top_k * hidden_width * sizeof(__nv_bfloat16)));
    a.barrier_flags = reinterpret_cast<uint64_t*>(alloc(max_ranks * sizeof(uint64_t)));
    a.local_epoch = reinterpret_cast<uint64_t*>(alloc(sizeof(uint64_t)));
    a.req_rows = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
    a.staged_rows = reinterpret_cast<int32_t*>(alloc(sizeof(int32_t)));
    a.shared_x_sf = alloc(padded_rows(rcap) * (hidden_width / scale_width));
    a.shared_l1_out =
        reinterpret_cast<__nv_bfloat16*>(alloc(rcap * 2 * s_int * sizeof(__nv_bfloat16)));
    a.shared_act_fp8 = alloc(rcap * s_int);
    a.shared_act_sf = alloc(padded_rows(rcap) * (s_int / scale_width));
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
MegaExpertTail mega_expert_tail(std::span<const int> rows, std::span<const int> output_capacity,
                                int rcap) {
    const int world = static_cast<int>(rows.size());
    const auto owner = static_cast<int>(std::max_element(rows.begin(), rows.end()) - rows.begin());
    MegaExpertTail tail{owner, rows[owner], 0, {}};
    if (rows[owner] <= rcap)
        return tail;
    int second = 0;
    int donor = 0;
    for (int rank = 0; rank < world; ++rank) {
        if (rank == owner)
            continue;
        second = std::max(second, rows[rank]);
        tail.scratch[rank] = std::clamp(output_capacity[rank] - rows[rank], 0, rcap);
        donor += tail.scratch[rank];
    }
    const int first = ((second + rcap - 1) / rcap) * rcap;
    const int length = rows[owner] - first;
    if (length > rcap && donor != 0 &&
        (length + rcap + donor - 1) / (rcap + donor) < (length + rcap - 1) / rcap) {
        tail.first = first;
        tail.length = length;
    }
    return tail;
}
void destroy_on_device(int dev, auto&& fn) noexcept {
    int prev = -1;
    if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess)
        fn(), static_cast<void>(cudaSetDevice(prev));
}
struct RankBuffer {
    RankBuffer() = default;
    RankBuffer(const RankBuffer&) = delete;
    RankBuffer& operator=(const RankBuffer&) = delete;
    RankBuffer(RankBuffer&&) = delete;
    RankBuffer& operator=(RankBuffer&&) = delete;
    ~RankBuffer() {
        if (device >= 0) {
            destroy_on_device(device, [&] {
                if (transfer != nullptr)
                    static_cast<void>(cudaEventDestroy(transfer));
                if (shared_fork != nullptr)
                    static_cast<void>(cudaEventDestroy(shared_fork));
                if (quant_done != nullptr)
                    static_cast<void>(cudaEventDestroy(quant_done));
                if (shared_join != nullptr)
                    static_cast<void>(cudaEventDestroy(shared_join));
                if (shared_stream != nullptr)
                    static_cast<void>(cudaStreamDestroy(shared_stream));
            });
        }
        if (pinned_table != nullptr)
            static_cast<void>(cudaFreeHost(pinned_table));
    }
    int device = -1;
    DeviceBuffer data;
    RankArena arena{};
    cudaEvent_t transfer = nullptr;
    cudaEvent_t shared_fork = nullptr;
    cudaEvent_t quant_done = nullptr;
    cudaEvent_t shared_join = nullptr;
    cudaStream_t shared_stream = nullptr;
    int32_t* pinned_table = nullptr;
    mutable int32_t last_req_rows = -1;
};
struct GraphKey {
    const void* input;
    const void* output;
    const void* routing;
    const void* logits;
    int bucket;
    bool operator==(const GraphKey&) const = default;
};
struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const noexcept {
        const auto mix = [](size_t& h, size_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        size_t h = 0;
        mix(h, std::hash<const void*>{}(k.input));
        mix(h, std::hash<const void*>{}(k.output));
        mix(h, std::hash<const void*>{}(k.routing));
        mix(h, std::hash<const void*>{}(k.logits));
        mix(h, static_cast<size_t>(k.bucket));
        return h;
    }
};
struct GraphSlot {
    int device = -1;
    cudaGraphExec_t exec = nullptr;
    GraphSlot() = default;
    GraphSlot(int d, cudaGraphExec_t e) : device(d), exec(e) {
    }
    GraphSlot(const GraphSlot&) = delete;
    GraphSlot& operator=(const GraphSlot&) = delete;
    GraphSlot(GraphSlot&& o) noexcept
        : device(std::exchange(o.device, -1)), exec(std::exchange(o.exec, nullptr)) {
    }
    GraphSlot& operator=(GraphSlot&&) = delete;
    void reset() noexcept {
        if (exec != nullptr && device >= 0)
            destroy_on_device(device, [&] { static_cast<void>(cudaGraphExecDestroy(exec)); });
        exec = nullptr;
        device = -1;
    }
    ~GraphSlot() {
        reset();
    }
};
template <int Experts> int pick_graph_bucket(int rows) {
    const std::span<const int> buckets = Experts == draft_experts
                                             ? std::span<const int>(draft_graph_buckets)
                                             : std::span<const int>(target_graph_buckets);
    for (const int b : buckets)
        if (rows <= b)
            return b;
    return -1;
}
size_t gate_max_logits_bytes(int rows, int experts) {
    return static_cast<size_t>(rows) * static_cast<size_t>(experts) * 8U * sizeof(float);
}
struct GemmCacheDeleter {
    void operator()(megamoe_detail::GemmCache* c) const noexcept {
        if (c != nullptr)
            megamoe_detail::destroy_gemm_cache(c);
    }
};
template <class F> void par_ranks(const RankLaunchPool* pool, int world, const F& fn) {
    RankLaunchPool::dispatch(
        pool, world, [](int r, const void* p) { (*static_cast<const F*>(p))(r); }, &fn);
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
    const auto p = packed_weights(data(shared), shared ? 1 : experts_, bits, inter);
    const size_t idx = shared ? 0 : static_cast<size_t>(expert);
    auto* out_v = (down ? p.down : p.up) + (idx * elems * bits / 8);
    auto* out_s = (down ? p.down_scales : p.up_scales) + (idx * elems / scale_width);
    const DeviceGuard guard(device_);
    staging.reserve(device_, values.size() + scales.size());
    auto* in_v = static_cast<uint8_t*>(staging.data());
    auto* in_s = in_v + values.size();
    check_cuda(cudaMemcpy(in_v, values.data(), values.size(), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(in_s, scales.data(), scales.size(), cudaMemcpyHostToDevice));
    megamoe_detail::launch_pack_projection(in_v, in_s, out_v, out_s, proj, shared, inter);
    uploaded_.set(slot);
}
class MegaMoeWorkspace::State {
  public:
    using LayerDesc = std::array<LayerBinding, max_ranks>;
    using GraphMap = std::unordered_map<GraphKey, GraphSlot, GraphKeyHash>;
    using LayerGraphs = std::array<GraphMap, max_ranks>;
    ParallelConfig parallel{};
    int world = 0, round_cap = capacity;
    std::array<RankBuffer, max_ranks> buffers;
    std::array<LayerDesc, target_layers> target_desc{};
    std::array<LayerDesc, detail::draft_layers> draft_desc{};
    mutable std::array<LayerGraphs, target_layers> target_graphs{};
    mutable std::array<LayerGraphs, detail::draft_layers> draft_graphs{};
    std::array<cudaStream_t, max_ranks> streams{};
    std::array<std::unique_ptr<megamoe_detail::GemmCache, GemmCacheDeleter>, max_ranks> gemm_caches;
    const RankLaunchPool* pool = nullptr;
    bool local_only() const noexcept {
        return parallel.tp > 1;
    }
    struct CombineSpec {
        int out_offset, top_k, experts;
        bool dyn;
    };
    megamoe_detail::CombineConfig combine_cfg(int rank, const LayerBinding& w,
                                              CombineSpec sp) const noexcept {
        const bool tep = local_only() && parallel.ep > 1;
        const int eb = tep ? rank * w.local_experts : 0;
        const int ee = tep ? eb + w.local_experts : sp.experts;
        return {sp.out_offset, sp.top_k, eb, ee, sp.dyn};
    }
    template <int Experts, int TopK>
    void bind(LayerDesc& desc, std::span<const MegaMoeWeights* const> weights,
              std::span<const int> devices, bool warm_shared) const {
        if (static_cast<int>(weights.size()) != world || static_cast<int>(devices.size()) != world)
            throw std::invalid_argument("MegaMoE bind rank count mismatch");
        const int exp_loc = Experts / parallel.ep;
        for (int i = 0; i < world; ++i) {
            if (weights[i] == nullptr || weights[i]->experts() != exp_loc ||
                !weights[i]->complete())
                throw std::runtime_error("Incomplete MegaMoE weights");
            desc[i] = {
                packed_weights(weights[i]->data(false), weights[i]->experts(), 4,
                               weights[i]->routed_inter()),
                packed_weights(weights[i]->data(true), 1, 8, weights[i]->shared_inter()),
                weights[i]->experts(),
                weights[i]->routed_inter(),
                weights[i]->shared_inter(),
            };
            const DeviceGuard guard(devices[i]);
            const auto [r1_l1, r1_l2] = routed_ops<Experts, TopK>(i, desc[i], devices[i], false);
            megamoe_detail::prepare_routed_grouped_gemm(*gemm_caches[i], r1_l1);
            megamoe_detail::prepare_routed_grouped_gemm(*gemm_caches[i], r1_l2);
            const auto [r2_l1, r2_l2] = routed_ops<Experts, TopK>(i, desc[i], devices[i], true);
            megamoe_detail::prepare_routed_grouped_gemm(*gemm_caches[i], r2_l1);
            megamoe_detail::prepare_routed_grouped_gemm(*gemm_caches[i], r2_l2);
            if (warm_shared) {
                const auto [s_l1, s_l2] = shared_ops(i, desc[i], devices[i], round_cap);
                megamoe_detail::prepare_shared_dense_gemm(*gemm_caches[i], s_l1);
                megamoe_detail::prepare_shared_dense_gemm(*gemm_caches[i], s_l2);
            }
        }
    }
    PeerTable make_peers() const {
        PeerTable pt{};
        pt.ep_ranks = local_only() ? 1 : parallel.ep;
        for (int i = 0; i < world; ++i) {
            const auto& a = buffers[i].arena;
            pt.x_fp8[i] = a.peer_x_fp8;
            pt.x_sf[i] = a.peer_x_sf;
            pt.topk_idx[i] = a.peer_topk_idx;
            pt.combine_buf[i] = a.peer_combine_buf;
            pt.barrier_flags[i] = a.barrier_flags;
            pt.staged_rows[i] = a.staged_rows;
        }
        return pt;
    }
    template <int Experts, int TopK>
    std::pair<megamoe_detail::RoutedGemmOp, megamoe_detail::RoutedGemmOp>
    routed_ops(int rank, const LayerBinding& w, int device, bool use_2sm,
               int est_active_rows = -1) const {
        const int cap_n = round_cap * parallel.dp;
        const int max_n = est_active_rows > 0 ? std::clamp(est_active_rows, 1, cap_n) : cap_n;
        const auto& a = buffers[rank].arena;
        return {
            {
                2 * w.routed_inter,
                max_n,
                hidden_width,
                w.local_experts,
                Experts,
                TopK,
                device,
                sm_count,
                use_2sm,
                a.tokens_per_expert,
                w.routed.up,
                w.routed.up_scales,
                a.ptr_b_l1,
                a.ptr_sfb_l1,
                a.ptr_d_l1,
                a.cutlass_ws,
                a.cutlass_ws_bytes,
            },
            {
                hidden_width,
                max_n,
                w.routed_inter,
                w.local_experts,
                Experts,
                TopK,
                device,
                sm_count,
                use_2sm,
                a.tokens_per_expert,
                w.routed.down,
                w.routed.down_scales,
                a.ptr_b_l2,
                a.ptr_sfb_l2,
                a.ptr_d_l2,
                a.cutlass_ws,
                a.cutlass_ws_bytes,
            },
        };
    }
    std::pair<megamoe_detail::SharedGemmOp, megamoe_detail::SharedGemmOp>
    shared_ops(int rank, const LayerBinding& w, int device, int rows) const {
        const auto& a = buffers[rank].arena;
        return {
            {
                rows,
                2 * w.shared_inter,
                hidden_width,
                device,
                sm_count,
                a.peer_x_fp8,
                a.shared_x_sf,
                w.shared.up,
                w.shared.up_scales,
                a.shared_l1_out,
            },
            {
                rows,
                hidden_width,
                w.shared_inter,
                device,
                sm_count,
                a.shared_act_fp8,
                a.shared_act_sf,
                w.shared.down,
                w.shared.down_scales,
                a.shared_l2_out,
            },
        };
    }
    template <int Experts, int TopK>
    void launch_routed_rank(int rank, const LayerBinding& w, const FfnRank& r,
                            const PeerTable& peers, megamoe_detail::BarrierSpec bar, bool use_2sm,
                            int est_active_rows, bool small_disp) const {
        const auto& a = buffers[rank].arena;
        const auto [l1, l2] =
            routed_ops<Experts, TopK>(rank, w, r.device, use_2sm, est_active_rows);
        const int base_ex = parallel.ep == 1 ? 0 : rank * w.local_experts;
        megamoe_detail::launch_barrier_plan_gather(
            peers, a, bar, {rank, w.local_experts, TopK, base_ex, w.routed_inter, local_only()},
            small_disp, r.stream);
        megamoe_detail::launch_routed_grouped_gemm(*gemm_caches[rank], l1, r.stream);
        megamoe_detail::launch_swiglu_requant_routed(a, w.routed_inter, !use_2sm, r.stream);
        megamoe_detail::launch_routed_grouped_gemm(*gemm_caches[rank], l2, r.stream);
        megamoe_detail::launch_scatter_routed(peers, a, TopK, !use_2sm, r.stream);
    }
    void launch_shared_rank(int rank, const LayerBinding& w, const FfnRank& r, int rows,
                            cudaStream_t stream, bool dynamic_rows) const {
        if (rows == 0)
            return;
        const auto& a = buffers[rank].arena;
        const auto [l1, l2] = shared_ops(rank, w, r.device, rows);
        megamoe_detail::launch_shared_dense_gemm(*gemm_caches[rank], l1, stream);
        megamoe_detail::launch_swiglu_requant_shared(a, rows, w.shared_inter, dynamic_rows, stream);
        megamoe_detail::launch_shared_dense_gemm(*gemm_caches[rank], l2, stream);
    }
    template <int Experts, int TopK>
    void prepare_rank_capture(int rank, const LayerBinding& w, const FfnRank& r, int bucket) const {
        const DeviceGuard guard(r.device);
        const int est_active = local_only() ? std::max(1, bucket) : round_cap * parallel.dp;
        const auto [rl1, rl2] = routed_ops<Experts, TopK>(rank, w, r.device, false, est_active);
        megamoe_detail::prepare_routed_grouped_gemm(*gemm_caches[rank], rl1);
        megamoe_detail::prepare_routed_grouped_gemm(*gemm_caches[rank], rl2);
        if (bucket > 0) {
            const auto [sl1, sl2] = shared_ops(rank, w, r.device, bucket);
            megamoe_detail::prepare_shared_dense_gemm(*gemm_caches[rank], sl1);
            megamoe_detail::prepare_shared_dense_gemm(*gemm_caches[rank], sl2);
        }
    }
    template <int Experts, int TopK>
    void enqueue_rank_capture(int rank, const LayerBinding& w, const FfnRank& r, int bucket,
                              const PeerTable& peers) const {
        const auto& buf = buffers[rank];
        const auto& a = buf.arena;
        FfnRank cap_r = r;
        cap_r.rows = bucket;
        if (bucket > 0) {
            check_cuda(cudaEventRecord(buf.shared_fork, r.stream));
            check_cuda(cudaStreamWaitEvent(buf.shared_stream, buf.shared_fork, 0));
            megamoe_detail::launch_stage_quantize(cap_r.input, nullptr, nullptr, a,
                                                  {bucket, 0, TopK, true, false},
                                                  buf.shared_stream);
            check_cuda(cudaEventRecord(buf.quant_done, buf.shared_stream));
            launch_shared_rank(rank, w, cap_r, bucket, buf.shared_stream, true);
            check_cuda(cudaEventRecord(buf.shared_join, buf.shared_stream));
            launch_ffn_gate(cap_r, {a.peer_topk_idx, a.peer_topk_w});
            check_cuda(cudaStreamWaitEvent(r.stream, buf.quant_done, 0));
        }
        const int est_active = local_only() ? std::max(1, bucket) : round_cap * parallel.dp;
        launch_routed_rank<Experts, TopK>(rank, w, cap_r, peers, {true, -1}, false, est_active,
                                          true);
        if (!local_only())
            megamoe_detail::launch_p2p_barrier(peers, rank, a, false, -1, r.stream);
        if (bucket > 0) {
            check_cuda(cudaStreamWaitEvent(r.stream, buf.shared_join, 0));
            megamoe_detail::launch_combine_reduce(
                a, cap_r.output, bucket, combine_cfg(rank, w, {0, TopK, Experts, true}), r.stream);
        }
    }
    template <int Experts, int TopK>
    cudaGraphExec_t get_or_capture_graph(GraphMap& map, int rank, const LayerBinding& w,
                                         const FfnRank& r, int bucket,
                                         const PeerTable& peers) const {
        const GraphKey key{
            r.input, r.output, r.workspace->routing.data(), r.workspace->logits.data(), bucket,
        };
        if (const auto it = map.find(key); it != map.end())
            return it->second.exec;
        if (map.size() >= 32)
            map.clear();
        prepare_rank_capture<Experts, TopK>(rank, w, r, bucket);
        const DeviceGuard guard(r.device);
        cudaGraph_t graph = nullptr;
        check_cuda(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal));
        try {
            enqueue_rank_capture<Experts, TopK>(rank, w, r, bucket, peers);
            check_cuda(cudaStreamEndCapture(r.stream, &graph));
        } catch (...) {
            cudaGraph_t discarded = nullptr;
            static_cast<void>(cudaStreamEndCapture(r.stream, &discarded));
            if (discarded != nullptr)
                static_cast<void>(cudaGraphDestroy(discarded));
            throw;
        }
        cudaGraphExec_t exec = nullptr;
        const auto st = cudaGraphInstantiate(&exec, graph, 0);
        static_cast<void>(cudaGraphDestroy(graph));
        check_cuda(st);
        map.emplace(key, GraphSlot{r.device, exec});
        return exec;
    }
    template <int Experts, int TopK>
    bool try_forward_graphed(const LayerDesc& desc, LayerGraphs& graphs,
                             std::span<const FfnRank> ranks) const {
        std::array<int, max_ranks> buckets{};
        int total = 0;
        for (int i = 0; i < world; ++i) {
            const auto& r = ranks[i];
            if (r.image_mask != nullptr)
                return false;
            const int b = pick_graph_bucket<Experts>(r.rows);
            if (b < 0)
                return false;
            if (b > 0) {
                const size_t need_r = static_cast<size_t>(b) * TopK * (sizeof(int32_t) + 4U);
                if (r.workspace->routing.size() < need_r ||
                    r.workspace->logits.size() < gate_max_logits_bytes(b, Experts))
                    return false;
            }
            buckets[i] = b;
            total += r.rows;
        }
        const int active = local_only() ? ranks[0].rows : total;
        if (active == 0 || (active * TopK) > (64 * Experts))
            return false;
        const PeerTable peers = make_peers();
        std::array<cudaGraphExec_t, max_ranks> execs{};
        for (int i = 0; i < world; ++i)
            execs[i] = get_or_capture_graph<Experts, TopK>(graphs[i], i, desc[i], ranks[i],
                                                           buckets[i], peers);
        par_ranks(pool, world, [&](int i) {
            const auto& r = ranks[i];
            const auto& buf = buffers[i];
            const DeviceGuard guard(r.device);
            if (buf.last_req_rows != r.rows) {
                check_cuda(cudaMemcpyAsync(buf.arena.req_rows, buf.pinned_table + r.rows,
                                           sizeof(int32_t), cudaMemcpyHostToDevice, r.stream));
                buf.last_req_rows = r.rows;
            }
            check_cuda(cudaGraphLaunch(execs[i], r.stream));
        });
        return true;
    }
    template <int Experts, int TopK>
    void forward_round(const LayerDesc& desc, std::span<const FfnRank> ranks,
                       const std::array<FfnRoutes, max_ranks>& routes,
                       const std::array<MegaExpertSlice, max_ranks>& slices) const {
        int total = 0;
        for (int i = 0; i < world; ++i)
            total += slices[i].rows;
        if (total == 0)
            return;
        const int active = local_only() ? slices[0].rows : total;
        const bool use_2sm = (active * TopK) >= (56 * Experts);
        const bool small_disp = (active * TopK) <= 8192;
        const PeerTable peers = make_peers();
        par_ranks(pool, world, [&](int i) {
            const auto& sl = slices[i];
            const auto& r = ranks[i];
            const auto& buf = buffers[i];
            const DeviceGuard guard(r.device);
            if (sl.rows != 0) {
                const auto& src = ranks[sl.source];
                megamoe_detail::launch_stage_quantize(
                    src.input, routes[sl.source].ids, routes[sl.source].weights, buf.arena,
                    {sl.rows, sl.first, TopK, false, true}, r.stream);
                check_cuda(cudaEventRecord(buf.shared_fork, r.stream));
            }
            launch_routed_rank<Experts, TopK>(i, desc[i], r, peers, {false, sl.rows}, use_2sm,
                                              active, small_disp);
            if (!local_only())
                megamoe_detail::launch_p2p_barrier(peers, i, buf.arena, false, -1, r.stream);
            if (sl.rows != 0) {
                check_cuda(cudaStreamWaitEvent(buf.shared_stream, buf.shared_fork, 0));
                launch_shared_rank(i, desc[i], r, sl.rows, buf.shared_stream, false);
                check_cuda(cudaEventRecord(buf.shared_join, buf.shared_stream));
                check_cuda(cudaStreamWaitEvent(r.stream, buf.shared_join, 0));
                megamoe_detail::launch_combine_reduce(
                    buf.arena, r.output, sl.rows,
                    combine_cfg(i, desc[i], {sl.output, TopK, Experts, false}), r.stream);
            }
        });
    }
    template <int Experts, int TopK>
    void forward_tail(const LayerDesc& desc, std::span<const FfnRank> ranks,
                      const std::array<FfnRoutes, max_ranks>& routes,
                      const std::array<int, max_ranks>& rows, const MegaExpertTail& tail) const {
        const auto& owner = ranks[tail.owner];
        auto* const ready = buffers[tail.owner].transfer;
        {
            const DeviceGuard guard(owner.device);
            check_cuda(cudaEventRecord(ready, owner.stream));
        }
        for (int w = 0; w < world; ++w) {
            if (tail.scratch[w] == 0)
                continue;
            const DeviceGuard guard(ranks[w].device);
            check_cuda(cudaStreamWaitEvent(ranks[w].stream, ready, 0));
        }
        std::array<bool, max_ranks> borrowed{};
        for (int first = tail.first; first < owner.rows;) {
            std::array<MegaExpertSlice, max_ranks> slices{};
            const int last = tail.first + tail.length;
            const int loc = std::min(last - first, round_cap);
            slices[tail.owner] = {tail.owner, first, loc, first};
            first += loc;
            for (int r = 0; r < world; ++r) {
                if (r == tail.owner)
                    continue;
                const int cnt = std::min(last - first, tail.scratch[r]);
                slices[r] = {tail.owner, first, cnt, rows[r]};
                first += cnt;
            }
            forward_round<Experts, TopK>(desc, ranks, routes, slices);
            for (int w = 0; w < world; ++w) {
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
        for (int w = 0; w < world; ++w) {
            if (!borrowed[w])
                continue;
            const DeviceGuard guard(ranks[w].device);
            check_cuda(cudaEventRecord(buffers[w].transfer, ranks[w].stream));
        }
        const DeviceGuard guard(owner.device);
        for (int w = 0; w < world; ++w)
            if (borrowed[w])
                check_cuda(cudaStreamWaitEvent(owner.stream, buffers[w].transfer, 0));
    }
    template <int Experts, int TopK>
    void forward(const LayerDesc& desc, LayerGraphs& graphs, std::span<const FfnRank> ranks) const {
        if (static_cast<int>(ranks.size()) != world)
            throw std::invalid_argument("MegaMoE forward rank count mismatch");
        for (int i = 0; i < world; ++i)
            if (ranks[i].stream != streams[i])
                throw std::logic_error("MegaMoE requires single stream per rank");
        if (try_forward_graphed<Experts, TopK>(desc, graphs, ranks))
            return;
        std::array<FfnRoutes, max_ranks> routes{};
        std::array<int, max_ranks> rows{};
        std::array<int, max_ranks> cap{};
        par_ranks(pool, world, [&](int i) {
            const auto& r = ranks[i];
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
        });
        if (local_only()) {
            for (int s = 0; s < rows[0]; s += round_cap) {
                std::array<MegaExpertSlice, max_ranks> slices{};
                const int cnt = std::clamp(rows[0] - s, 0, round_cap);
                for (int r = 0; r < world; ++r)
                    slices[r] = {r, s, cnt, s};
                forward_round<Experts, TopK>(desc, ranks, routes, slices);
            }
            return;
        }
        const auto tail =
            mega_expert_tail(std::span(rows).first(world), std::span(cap).first(world), round_cap);
        for (int s = 0; s < tail.first; s += round_cap) {
            std::array<MegaExpertSlice, max_ranks> slices{};
            for (int r = 0; r < world; ++r)
                slices[r] = {r, s, std::clamp(rows[r] - s, 0, round_cap), s};
            forward_round<Experts, TopK>(desc, ranks, routes, slices);
        }
        if (tail.length != 0)
            forward_tail<Experts, TopK>(desc, ranks, routes, rows, tail);
    }
};
MegaMoeWorkspace::MegaMoeWorkspace(std::span<const int> devices,
                                   std::span<const cudaStream_t> streams,
                                   [[maybe_unused]] bool use_draft, ParallelConfig parallel)
    : state_(std::make_unique<State>()) {
    const int world = world_size(parallel);
    if (world <= 0 || world > max_ranks || static_cast<int>(devices.size()) != world ||
        static_cast<int>(streams.size()) != world)
        throw std::invalid_argument("Invalid MegaMoE workspace rank count");
    state_->parallel = parallel;
    state_->world = world;
    const auto geom = arena_geom(parallel);
    state_->round_cap = geom.round_cap;
    const size_t cutlass_ws = megamoe_detail::routed_gemm_workspace_bytes(
        {geom.max_local_experts, geom.round_cap * parallel.dp, devices[0], sm_count});
    const size_t bytes = layout_arena(nullptr, geom, cutlass_ws).total_bytes;
    for (int i = 0; i < world; ++i)
        state_->streams[i] = streams[i],
        state_->gemm_caches[i].reset(megamoe_detail::create_gemm_cache());
    for (int i = 0; i < world; ++i) {
        const DeviceGuard guard(devices[i]);
        auto& buf = state_->buffers[i];
        buf.device = devices[i];
        buf.data.reserve(devices[i], bytes);
        buf.arena = layout_arena(buf.data.data(), geom, cutlass_ws);
        check_cuda(cudaMemset(buf.arena.barrier_flags, 0, max_ranks * sizeof(uint64_t)));
        check_cuda(cudaMemset(buf.arena.local_epoch, 0, sizeof(uint64_t)));
        check_cuda(cudaMemset(buf.arena.req_rows, 0, sizeof(int32_t)));
        check_cuda(cudaMemset(buf.arena.staged_rows, 0, sizeof(int32_t)));
        check_cuda(cudaMemset(buf.arena.grouped_x_sf, 0, buf.arena.grouped_x_sf_bytes));
        check_cuda(cudaMemset(buf.arena.grouped_act_sf, 0, buf.arena.grouped_act_sf_bytes));
        check_cuda(cudaEventCreateWithFlags(&buf.transfer, cudaEventDisableTiming));
        check_cuda(cudaEventCreateWithFlags(&buf.shared_fork, cudaEventDisableTiming));
        check_cuda(cudaEventCreateWithFlags(&buf.quant_done, cudaEventDisableTiming));
        check_cuda(cudaEventCreateWithFlags(&buf.shared_join, cudaEventDisableTiming));
        check_cuda(cudaStreamCreateWithFlags(&buf.shared_stream, cudaStreamNonBlocking));
        check_cuda(cudaMallocHost(&buf.pinned_table, static_cast<size_t>(max_graph_rows + 1) * 4U));
        for (int r = 0; r <= max_graph_rows; ++r)
            buf.pinned_table[r] = r;
    }
}
MegaMoeWorkspace::~MegaMoeWorkspace() = default;
void MegaMoeWorkspace::bind(int layer, std::span<const MegaMoeWeights* const> weights,
                            std::span<const int> devices, MegaMoePass pass) const {
    if (pass == MegaMoePass::draft)
        state_->bind<draft_experts, draft_top_k>(state_->draft_desc.at(layer), weights, devices,
                                                 false);
    else
        state_->bind<target_experts, target_top_k>(state_->target_desc.at(layer), weights, devices,
                                                   true);
}
void MegaMoeWorkspace::reserve_routes(const FfnRank& rank) {
    const DeviceGuard guard(rank.device);
    const auto slots = static_cast<size_t>(rank.rows) * rank.weights->top_k;
    rank.workspace->routing.reserve(rank.device, slots * (sizeof(int32_t) + sizeof(float)));
    reserve_ffn_gate(rank);
}
size_t MegaMoeWorkspace::bytes() const noexcept {
    size_t total = 0;
    for (int i = 0; i < state_->world; ++i)
        total += state_->buffers[i].data.size();
    return total;
}
void MegaMoeWorkspace::forward(int layer, std::span<const FfnRank> ranks, MegaMoePass pass) const {
    if (pass == MegaMoePass::draft)
        state_->forward<draft_experts, draft_top_k>(state_->draft_desc.at(layer),
                                                    state_->draft_graphs.at(layer), ranks);
    else
        state_->forward<target_experts, target_top_k>(state_->target_desc.at(layer),
                                                      state_->target_graphs.at(layer), ranks);
}
void MegaMoeWorkspace::prepare_capture(int layer, int rank, const FfnRank& r,
                                       MegaMoePass pass) const {
    if (pass == MegaMoePass::draft)
        state_->prepare_rank_capture<draft_experts, draft_top_k>(
            rank, state_->draft_desc.at(layer)[rank], r, r.rows);
    else
        state_->prepare_rank_capture<target_experts, target_top_k>(
            rank, state_->target_desc.at(layer)[rank], r, r.rows);
}
void MegaMoeWorkspace::enqueue_rank_capture(int layer, int rank, const FfnRank& r,
                                            MegaMoePass pass) const {
    const PeerTable peers = state_->make_peers();
    if (pass == MegaMoePass::draft)
        state_->enqueue_rank_capture<draft_experts, draft_top_k>(
            rank, state_->draft_desc.at(layer)[rank], r, r.rows, peers);
    else
        state_->enqueue_rank_capture<target_experts, target_top_k>(
            rank, state_->target_desc.at(layer)[rank], r, r.rows, peers);
}
void MegaMoeWorkspace::set_req_rows(int rank, cudaStream_t stream, int rows) const {
    if (rows < 0 || rows > max_graph_rows)
        throw std::invalid_argument("MegaMoE graph row count out of range");
    const auto& buf = state_->buffers.at(rank);
    if (buf.last_req_rows == rows)
        return;
    const DeviceGuard guard(buf.device);
    check_cuda(cudaMemcpyAsync(buf.arena.req_rows, buf.pinned_table + rows, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    buf.last_req_rows = rows;
}
void MegaMoeWorkspace::set_launch_pool(const RankLaunchPool* pool) const noexcept {
    state_->pool = pool;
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
    if (ex == target_experts) {
        slots = 0;
        for (int r = 1; r <= rank.rows; ++r)
            slots = std::max(slots, r * ops_deepseek_v41().megamoe.gate_split_count(r, 1));
    }
    rank.workspace->logits.reserve(rank.device, static_cast<size_t>(slots) * ex * 4U);
}
void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes) {
    const auto& w = *rank.weights;
    const int ex = w.router.rows;
    const int sp =
        ops_deepseek_v41().megamoe.gate_split_count(rank.rows, ex == target_experts ? 1 : 0);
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
    if ((r.rows != target_experts && r.rows != draft_experts) || r.cols != hidden_width ||
        r.format != WeightFormat::bf16 || b.rows != r.rows || b.cols != 1 ||
        b.format != WeightFormat::fp32 || ib.rows != r.rows || ib.cols != 1 ||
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
        r.rows == target_experts ? target_top_k : draft_top_k,
        packed,
    };
}
}
