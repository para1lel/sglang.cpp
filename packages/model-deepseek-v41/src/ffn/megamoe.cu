#include "sglang/model_deepseek_v41/attention.h"
#include <cuda.h>
#include <cuda_fp8.h>
#include <stdexcept>
#ifndef __CUDA_ARCH__
    #define DG_UNIFIED_ASSERT(cond)                                                                \
        do {                                                                                       \
            if (!(cond))                                                                           \
                throw std::logic_error("MegaMoE layout assertion failed");                         \
        } while (0)
#endif
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
namespace dg = deep_gemm;
constexpr int intermediate = 2304;
constexpr int capacity = 1920;
constexpr int sm_count = target_mega_sms;
constexpr int target_experts = 384;
constexpr int target_top_k = 6;
constexpr int draft_experts = 128;
constexpr int draft_top_k = 3;
static_assert(capacity % dg::layout::kLCMCandidateBlockM == 0);
constexpr float swiglu_limit = 10.F;
constexpr int shared_scales = dg::layout::get_num_max_shared_sf_tokens(capacity);
constexpr size_t up_elements = size_t{2} * intermediate * hidden_width;
constexpr size_t down_elements = size_t{intermediate} * hidden_width;
constexpr size_t all_scales = (up_elements + down_elements) / 32;
constexpr size_t output_row_bytes = size_t{hidden_width} * sizeof(__nv_bfloat16);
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
struct Tile {
    int rows;
    int store_l1;
    int store_l2;
    int scale_rows;
    int stages;
    int shared_bytes;
};
constexpr std::array tiles{
    Tile{16, 8, 8, 128, 11, 230100},   Tile{32, 16, 16, 128, 10, 226244},
    Tile{64, 16, 16, 128, 9, 225204},  Tile{128, 32, 32, 128, 7, 219540},
    Tile{192, 32, 32, 256, 6, 221572}, Tile{240, 24, 8, 256, 6, 229508},
};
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
template <int Experts, int TopK> size_t select_tile(int rows) {
    const float expected = static_cast<float>(rows * TopK) / Experts;
    if (expected <= 24.F)
        return expected <= 10.F ? 0 : 1;
    const float covered = expected + std::sqrt(expected);
    const int blocks = static_cast<int>(std::ceil(covered / 240.F));
    size_t tile = 2;
    while (tile < tiles.size() - 1 && static_cast<float>(blocks * tiles[tile].rows) < covered)
        ++tile;
    return tile;
}
template <int Experts, int TopK> constexpr int ring_tokens() {
    int result = 0;
    const int local = Experts / dep_ranks;
    const int max_routed = capacity * dep_ranks * std::min(TopK, local);
    for (const int block : dg::layout::kCandidateBlockM) {
        const int blocks = ((max_routed + block - 1) / block) + local;
        result = std::max(result, dg::sched::get_num_max_live_pool_blocks(
                                      blocks, sm_count, hidden_width, intermediate) *
                                      block);
    }
    constexpr int align = dg::layout::kLCMCandidateBlockM;
    return ((result + align - 1) / align) * align;
}
constexpr int scale_ring_tokens(int ring) {
    int result = 0;
    for (const int block : dg::layout::kCandidateBlockM)
        result = std::max(result, dg::layout::get_num_sf_ring_tokens(ring, block));
    return result;
}
template <int Experts, int TopK> dg::layout::MegaMoEBuffer model_layout(void* base) {
    constexpr int ring = ring_tokens<Experts, TopK>();
    return {base,
            hidden_width,
            intermediate,
            dep_ranks,
            Experts,
            capacity,
            TopK,
            ring,
            scale_ring_tokens(ring),
            true,
            1};
}
template <size_t Rank>
CUtensorMap tensor_map(CUtensorMapDataType type, void* base, std::array<uint64_t, Rank> dims,
                       std::array<uint64_t, Rank - 1> strides, std::array<uint32_t, Rank> box,
                       CUtensorMapSwizzle swizzle) {
    std::array<uint32_t, Rank> unit{};
    unit.fill(1);
    CUtensorMap result{};
    const auto status = cuTensorMapEncodeTiled(
        &result, type, Rank, base, dims.data(), strides.data(), box.data(), unit.data(),
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* detail = nullptr;
        cuGetErrorString(status, &detail);
        throw std::runtime_error(std::string("MegaMoE TMA: ") +
                                 (detail != nullptr ? detail : "CUDA error"));
    }
    return result;
}
CUtensorMap act_map(void* base, uint32_t cols, uint32_t rows, uint32_t tile, bool store = false) {
    return tensor_map<2>(CU_TENSOR_MAP_DATA_TYPE_UINT8, base, {cols, rows}, {cols},
                         {store ? 64U : 128U, tile},
                         store ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
}
CUtensorMap scale_map(void* base, uint32_t rows, uint32_t cols, uint32_t groups,
                      uint32_t tile_rows = 128) {
    return tensor_map<2>(CU_TENSOR_MAP_DATA_TYPE_INT32, base, {rows, size_t{cols} / 128 * groups},
                         {size_t{rows} * 4}, {tile_rows, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
}
CUtensorMap weight_map(void* base, uint32_t rows, uint32_t cols, uint32_t groups, bool fp4) {
    const size_t stride = fp4 ? cols / 2 : cols;
    const auto type = fp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8;
    return tensor_map<4>(type, base, {cols, rows / 2, 2, groups},
                         {stride, stride * rows / 2, stride * rows}, {128, 128, 1, 1},
                         CU_TENSOR_MAP_SWIZZLE_128B);
}
struct PackedWeights {
    uint8_t* up;
    uint8_t* up_scales;
    uint8_t* down;
    uint8_t* down_scales;
};
PackedWeights packed_weights(const DeviceBuffer& storage, int count, int bits) {
    auto* base = static_cast<uint8_t*>(storage.data());
    const size_t up_sz = static_cast<size_t>(count) * up_elements * bits / 8;
    const size_t down_sz = static_cast<size_t>(count) * down_elements * bits / 8;
    return {
        base,
        base + up_sz + down_sz,
        base + up_sz,
        base + up_sz + down_sz + (static_cast<size_t>(count) * up_elements / 32),
    };
}
__device__ int packed_scale_row(int row) {
    return (row / 128 * 128) + ((row % 32) * 4) + ((row % 128) / 32);
}
__global__ void pack_projection(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                                uint8_t* out_s, ExpertProjection proj, bool shared) {
    const int src_row = static_cast<int>(blockIdx.x);
    const bool down = proj == ExpertProjection::down;
    const int cols = down ? intermediate : hidden_width;
    const int rows = down ? hidden_width : 2 * intermediate;
    const int row =
        down ? src_row
             : (src_row / 8 * 16) + (src_row % 8) + (proj == ExpertProjection::up ? 8 : 0);
    const int bytes = shared ? cols : cols / 2;
    for (int c = static_cast<int>(threadIdx.x); c < bytes; c += static_cast<int>(blockDim.x))
        out_v[(row * bytes) + c] = in_v[(src_row * bytes) + c];
    const int s_cols = cols / 32;
    const int s_row = shared ? src_row / 32 : src_row;
    for (int c = static_cast<int>(threadIdx.x); c < s_cols; c += static_cast<int>(blockDim.x))
        out_s[((((c / 4) * rows) + packed_scale_row(row)) * 4) + (c % 4)] =
            in_s[(s_row * s_cols) + c];
}
struct StageOut {
    uint8_t* tokens;
    uint32_t* scales;
    uint32_t* shared_scales;
    int64_t* ids;
    float* weights;
};
struct StageParams {
    int top_k;
    int start;
    int block;
};
__global__ void stage_tokens(const __nv_bfloat16* input, const int32_t* ids, const float* weights,
                             StageOut out, StageParams params) {
    const int top_k = params.top_k;
    const int start = params.start;
    const int block = params.block;
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>((blockIdx.y * 128) + threadIdx.x);
    const int index = (row * hidden_width) + col;
    const float val = __bfloat162float(input[(start * hidden_width) + index]);
    float mx = fabsf(val);
    for (int o = 16; o > 0; o /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    const unsigned bits = __float_as_uint(__fdiv_rn(fmaxf(mx, 1.0e-4F), 448.F));
    const unsigned exp =
        min(254U, max(1U, ((bits >> 23) & 255) + ((bits & 0x7fffff) != 0 ? 1U : 0U)));
    out.tokens[index] = __nv_cvt_float_to_fp8(val * __fdiv_rn(1.F, __uint_as_float(exp << 23)),
                                              __NV_SATFINITE, __NV_E4M3);
    __shared__ unsigned exps[4];
    if (threadIdx.x % 32 == 0)
        exps[threadIdx.x / 32] = exp;
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned packed = exps[0] | (exps[1] << 8) | (exps[2] << 16) | (exps[3] << 24);
        out.scales[(row * (hidden_width / 128)) + blockIdx.y] = packed;
        const int s_rows = ((block + 127) / 128) * 128;
        const int s_row = (row / block * s_rows) + packed_scale_row(row % block);
        out.shared_scales[(blockIdx.y * shared_scales) + s_row] = packed;
    }
    if (blockIdx.y == 0 && threadIdx.x < static_cast<unsigned>(top_k)) {
        const int slot = (row * top_k) + static_cast<int>(threadIdx.x);
        const int src = (start * top_k) + slot;
        out.ids[slot] = ids[src];
        out.weights[slot] = weights[src];
    }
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
    DeviceBuffer domains;
    cudaEvent_t transfer = nullptr;
};
std::array<CUtensorMap, 18> maps(const MegaMoeWeights& w, const dg::layout::MegaMoEBuffer& b,
                                 Tile t) {
    const uint32_t load = t.rows / 2;
    const auto experts = static_cast<uint32_t>(w.experts());
    const auto r = packed_weights(w.data(false), w.experts(), 4);
    const auto s = packed_weights(w.data(true), 1, 8);
    const uint32_t rr = b.l1_token_buffer.num_max_tokens_per_rank;
    const uint32_t rs = b.l1_sf_buffer.num_max_tokens_per_rank;
    return {
        act_map(b.l1_token_buffer.base, hidden_width, rr, load),
        scale_map(b.l1_sf_buffer.base, rs, hidden_width, 1, t.scale_rows),
        weight_map(r.up, 2 * intermediate, hidden_width, experts, true),
        scale_map(r.up_scales, 2 * intermediate, hidden_width, experts),
        act_map(b.l2_token_buffer.base, intermediate, rr, t.store_l1, true),
        act_map(b.l2_token_buffer.base, intermediate, rr, load),
        scale_map(b.l2_sf_buffer.base, rs, intermediate, 1, t.scale_rows),
        weight_map(r.down, hidden_width, intermediate, experts, true),
        scale_map(r.down_scales, hidden_width, intermediate, experts),
        act_map(b.shared_l1_token_buffer.base, hidden_width, capacity, load),
        scale_map(b.shared_l1_sf_buffer.base, shared_scales, hidden_width, 1, t.scale_rows),
        weight_map(s.up, 2 * intermediate, hidden_width, 1, false),
        scale_map(s.up_scales, 2 * intermediate, hidden_width, 1),
        act_map(b.shared_l2_token_buffer.base, intermediate, capacity, t.store_l1, true),
        act_map(b.shared_l2_token_buffer.base, intermediate, capacity, load),
        scale_map(b.shared_l2_sf_buffer.base, shared_scales, intermediate, 1, t.scale_rows),
        weight_map(s.down, hidden_width, intermediate, 1, false),
        scale_map(s.down_scales, hidden_width, intermediate, 1),
    };
}
template <int Experts, int TopK, size_t I> constexpr auto mega_kernel() {
    constexpr int ring = ring_tokens<Experts, TopK>();
    constexpr Tile t = tiles[I];
    return dg::sm100_fp8_fp4_mega_moe_impl<
        capacity, hidden_width, intermediate, Experts, 1, TopK, t.rows, 128, 128, t.store_l1,
        t.store_l2, t.scale_rows, 128, ring, scale_ring_tokens(ring), t.stages, hidden_width, 128,
        128, 256, sm_count, dep_ranks, swiglu_limit, false, 1.F, 0.F, true,
        cutlass::detail::float_e2m1_unpacksmem_t>;
}
template <int Experts, int TopK, size_t... I>
constexpr auto mega_kernels([[maybe_unused]] std::index_sequence<I...> idx) {
    return std::array{mega_kernel<Experts, TopK, I>()...};
}
template <int Experts, int TopK>
constexpr auto kernels = mega_kernels<Experts, TopK>(std::make_index_sequence<tiles.size()>{});
template <typename Kernel>
void launch_moe(const FfnRank& rank, const RankBuffer& buf, const std::array<CUtensorMap, 18>& m,
                const dg::layout::SymBuffer<dep_ranks>& peers, const MegaExpertSlice& sl,
                size_t tile, Kernel kernel) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2, 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = sm_count;
    cfg.blockDim = 512;
    cfg.dynamicSmemBytes = tiles[tile].shared_bytes;
    cfg.stream = rank.stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto* out = static_cast<__nv_bfloat16*>(rank.output) +
                (sl.rows != 0 ? static_cast<size_t>(sl.output) * hidden_width : 0);
    check_cuda(cudaLaunchKernelEx(&cfg, kernel, static_cast<void*>(out), static_cast<int*>(nullptr),
                                  sl.rows, peers, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7],
                                  m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15], m[16],
                                  m[17], static_cast<const uint8_t*>(buf.domains.data())));
}
template <int Experts, int TopK> void configure_megamoe() {
    for (size_t i = 0; i < tiles.size(); ++i)
        check_cuda(cudaFuncSetAttribute(kernels<Experts, TopK>[i],
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        tiles[i].shared_bytes));
}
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
    auto* out_s = (down ? p.down_scales : p.up_scales) + (idx * elems / 32);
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
    using LayerMaps = std::array<std::array<std::array<CUtensorMap, 18>, dep_ranks>, tiles.size()>;
    std::array<RankBuffer, dep_ranks> buffers;
    std::array<LayerMaps, target_layers> target_maps{};
    std::array<LayerMaps, detail::draft_layers> draft_maps{};
    std::array<cudaStream_t, dep_ranks> streams{};
    std::array<int64_t, dep_ranks> pointers{};
    template <int Experts, int TopK>
    void bind(LayerMaps& desc, const std::array<const MegaMoeWeights*, dep_ranks>& weights,
              const std::array<int, dep_ranks>& devices) const {
        for (int i = 0; i < dep_ranks; ++i) {
            if (weights[i] == nullptr || weights[i]->experts() != Experts / dep_ranks ||
                !weights[i]->complete())
                throw std::runtime_error("Incomplete MegaMoE weights");
            const DeviceGuard guard(devices[i]);
            const auto layout = model_layout<Experts, TopK>(buffers[i].data.data());
            for (size_t t = 0; t < tiles.size(); ++t)
                desc[t][i] = maps(*weights[i], layout, tiles[t]);
        }
    }
    template <int Experts, int TopK>
    void forward_round(const LayerMaps& desc, const std::array<FfnRank, dep_ranks>& ranks,
                       const std::array<FfnRoutes, dep_ranks>& routes,
                       const std::array<MegaExpertSlice, dep_ranks>& slices) const {
        int total = 0;
        for (const auto& sl : slices)
            total += sl.rows;
        const size_t tile = select_tile<Experts, TopK>(total);
        const int block = tiles[tile].rows;
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& sl = slices[i];
            if (sl.rows == 0)
                continue;
            const auto& r = ranks[i];
            const auto& src = ranks[sl.source];
            const DeviceGuard guard(r.device);
            const auto l = model_layout<Experts, TopK>(buffers[i].data.data());
            const StageOut out{
                static_cast<uint8_t*>(l.input_token_buffer.base),
                static_cast<uint32_t*>(l.input_sf_buffer.base),
                static_cast<uint32_t*>(l.shared_l1_sf_buffer.base),
                static_cast<int64_t*>(l.input_topk_idx_buffer.base),
                static_cast<float*>(l.input_topk_weights_buffer.base),
            };
            stage_tokens<<<dim3(sl.rows, hidden_width / 128), 128, 0, r.stream>>>(
                static_cast<const __nv_bfloat16*>(src.input), routes[sl.source].ids,
                routes[sl.source].weights, out, {src.weights->top_k, sl.first, block});
            check_cuda(cudaGetLastError());
        }
        for (int i = 0; i < dep_ranks; ++i) {
            const DeviceGuard guard(ranks[i].device);
            const dg::layout::SymBuffer<dep_ranks> peers(pointers, static_cast<uint32_t>(i));
            launch_moe(ranks[i], buffers[i], desc[tile][i], peers, slices[i], tile,
                       kernels<Experts, TopK>[tile]);
        }
    }
    template <int Experts, int TopK>
    void forward_tail(const LayerMaps& desc, const std::array<FfnRank, dep_ranks>& ranks,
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
    void forward(const LayerMaps& desc, const std::array<FfnRank, dep_ranks>& ranks) const {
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
                                   bool use_draft)
    : state_(std::make_unique<State>()) {
    std::array<uint8_t, 512> domains{};
    for (size_t sm = 0; sm < domains.size(); ++sm)
        domains[sm] = (sm / 2) % 2;
    const auto bytes = model_layout<target_experts, target_top_k>(nullptr).get_num_bytes();
    if (use_draft && model_layout<draft_experts, draft_top_k>(nullptr).get_num_bytes() > bytes)
        throw std::logic_error("DSpark MegaMoE exceeds target arena");
    state_->streams = streams;
    for (int i = 0; i < dep_ranks; ++i) {
        const DeviceGuard guard(devices[i]);
        configure_megamoe<target_experts, target_top_k>();
        if (use_draft)
            configure_megamoe<draft_experts, draft_top_k>();
        auto& buf = state_->buffers[i];
        buf.data.reserve(devices[i], bytes);
        buf.domains.reserve(devices[i], domains.size());
        check_cuda(
            cudaMemcpy(buf.domains.data(), domains.data(), domains.size(), cudaMemcpyHostToDevice));
        check_cuda(cudaMemsetAsync(buf.data.data(), 0, bytes, streams[i]));
        check_cuda(cudaEventCreateWithFlags(&buf.transfer, cudaEventDisableTiming));
        state_->pointers[i] = reinterpret_cast<int64_t>(buf.data.data());
    }
}
MegaMoeWorkspace::~MegaMoeWorkspace() = default;
void MegaMoeWorkspace::bind(int layer, const std::array<const MegaMoeWeights*, dep_ranks>& weights,
                            const std::array<int, dep_ranks>& devices, MegaMoePass pass) {
    if (pass == MegaMoePass::draft)
        state_->bind<draft_experts, draft_top_k>(state_->draft_maps.at(layer), weights, devices);
    else
        state_->bind<target_experts, target_top_k>(state_->target_maps.at(layer), weights, devices);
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
        total += b.data.size() + b.domains.size();
    return total;
}
void MegaMoeWorkspace::forward(int layer, const std::array<FfnRank, dep_ranks>& ranks,
                               MegaMoePass pass) const {
    if (pass == MegaMoePass::draft)
        state_->forward<draft_experts, draft_top_k>(state_->draft_maps.at(layer), ranks);
    else
        state_->forward<target_experts, target_top_k>(state_->target_maps.at(layer), ranks);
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
