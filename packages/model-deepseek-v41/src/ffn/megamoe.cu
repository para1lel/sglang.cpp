#include "sglang/model_deepseek_v41/detail/dspark/context_scratch.h"
#include "sglang/model_deepseek_v41/detail/megamoe.h"
#include "sglang/model_deepseek_v41/detail/megamoe_slices.h"

#include <cuda.h>
#include <cuda_fp8.h>
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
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
    constexpr int alignment = dg::layout::kLCMCandidateBlockM;
    return ((result + alignment - 1) / alignment) * alignment;
}

constexpr int scale_ring_tokens(int ring) {
    int result = 0;
    for (const int block : dg::layout::kCandidateBlockM)
        result = std::max(result, dg::layout::get_num_sf_ring_tokens(ring, block));
    return result;
}

template <int Experts, int TopK> dg::layout::MegaMoEBuffer model_layout(void* base) {
    constexpr int ring = ring_tokens<Experts, TopK>();
    return {
        base,
        hidden_width,
        intermediate,
        dep_ranks,
        Experts,
        capacity,
        TopK,
        ring,
        scale_ring_tokens(ring),
        true,
        1,
    };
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
        throw std::runtime_error(std::string("Encode DeepSeek MegaMoE TMA map: ") +
                                 (detail != nullptr ? detail : "unknown CUDA error"));
    }
    return result;
}

CUtensorMap activation_map(void* base, uint32_t columns, uint32_t rows, uint32_t tile,
                           bool store = false) {
    return tensor_map<2>(CU_TENSOR_MAP_DATA_TYPE_UINT8, base, {columns, rows}, {columns},
                         {store ? 64U : 128U, tile},
                         store ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
}

CUtensorMap scale_map(void* base, uint32_t rows, uint32_t columns, uint32_t groups,
                      uint32_t tile_rows = 128) {
    return tensor_map<2>(CU_TENSOR_MAP_DATA_TYPE_INT32, base,
                         {rows, size_t{columns} / 128 * groups}, {size_t{rows} * 4}, {tile_rows, 1},
                         CU_TENSOR_MAP_SWIZZLE_NONE);
}

CUtensorMap weight_map(void* base, uint32_t rows, uint32_t columns, uint32_t groups, bool fp4) {
    const size_t stride = fp4 ? columns / 2 : columns;
    const auto type = fp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8;
    return tensor_map<4>(type, base, {columns, rows / 2, 2, groups},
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
    const size_t up_size = static_cast<size_t>(count) * up_elements * bits / 8;
    const size_t down_size = static_cast<size_t>(count) * down_elements * bits / 8;
    return {
        base,
        base + up_size + down_size,
        base + up_size,
        base + up_size + down_size + (static_cast<size_t>(count) * up_elements / 32),
    };
}

__device__ int packed_scale_row(int row) {
    return (row / 128 * 128) + ((row % 32) * 4) + ((row % 128) / 32);
}

struct ProjectionInput {
    const uint8_t* values;
    const uint8_t* scales;
};

struct ProjectionOutput {
    uint8_t* values;
    uint8_t* scales;
};

__global__ void pack_projection(ProjectionInput input, ProjectionOutput packed,
                                ExpertProjection projection, bool shared) {
    const int source_row = static_cast<int>(blockIdx.x);
    const bool down = projection == ExpertProjection::down;
    const int columns = down ? intermediate : hidden_width;
    const int rows = down ? hidden_width : 2 * intermediate;
    const int row = down ? source_row
                         : (source_row / 8 * 16) + (source_row % 8) +
                               (projection == ExpertProjection::up ? 8 : 0);
    const int bytes = shared ? columns : columns / 2;
    for (int col = static_cast<int>(threadIdx.x); col < bytes; col += static_cast<int>(blockDim.x))
        packed.values[(row * bytes) + col] = input.values[(source_row * bytes) + col];
    const int scale_columns = columns / 32;
    const int scale_row = shared ? source_row / 32 : source_row;
    for (int col = static_cast<int>(threadIdx.x); col < scale_columns;
         col += static_cast<int>(blockDim.x))
        packed.scales[((((col / 4) * rows) + packed_scale_row(row)) * 4) + (col % 4)] =
            input.scales[(scale_row * scale_columns) + col];
}

struct StageOutput {
    uint8_t* tokens;
    uint32_t* scales;
    uint32_t* shared_scales;
    int64_t* ids;
    float* weights;
};

struct TokenSlice {
    int start;
    int rows;
    int block;
};

__global__ void stage_tokens(const __nv_bfloat16* input, const int32_t* ids, const float* weights,
                             StageOutput output, int top_k, TokenSlice slice) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>((blockIdx.y * 128) + threadIdx.x);
    const int index = (row * hidden_width) + col;
    const float value = __bfloat162float(input[(slice.start * hidden_width) + index]);
    float maximum = fabsf(value);
    for (int offset = 16; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    const unsigned bits = __float_as_uint(__fdiv_rn(fmaxf(maximum, 1.0e-4F), 448.F));
    const unsigned round_up = ((bits & 0x7fffff) != 0) ? 1U : 0U;
    const unsigned exponent = min(254U, max(1U, ((bits >> 23) & 255) + round_up));
    const float inv = __fdiv_rn(1.F, __uint_as_float(exponent << 23));
    output.tokens[index] = __nv_cvt_float_to_fp8(value * inv, __NV_SATFINITE, __NV_E4M3);
    __shared__ unsigned exponents[4];
    if (threadIdx.x % 32 == 0)
        exponents[threadIdx.x / 32] = exponent;
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned packed =
            exponents[0] | (exponents[1] << 8) | (exponents[2] << 16) | (exponents[3] << 24);
        output.scales[(row * (hidden_width / 128)) + blockIdx.y] = packed;
        const int scale_rows = ((slice.block + 127) / 128) * 128;
        const int shared_row =
            (row / slice.block * scale_rows) + packed_scale_row(row % slice.block);
        output.shared_scales[(blockIdx.y * shared_scales) + shared_row] = packed;
    }
    if (blockIdx.y == 0 && threadIdx.x < static_cast<unsigned>(top_k)) {
        const int slot = (row * top_k) + static_cast<int>(threadIdx.x);
        const int source = (slice.start * top_k) + slot;
        output.ids[slot] = ids[source];
        output.weights[slot] = weights[source];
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

std::array<CUtensorMap, 18> maps(const MegaMoeWeights& weights,
                                 const dg::layout::MegaMoEBuffer& buffer, Tile tile) {
    const uint32_t load = tile.rows / 2;
    const auto experts = static_cast<uint32_t>(weights.experts());
    const auto routed = packed_weights(weights.data(false), weights.experts(), 4);
    const auto shared = packed_weights(weights.data(true), 1, 8);
    const uint32_t ring_rows = buffer.l1_token_buffer.num_max_tokens_per_rank;
    const uint32_t ring_scales = buffer.l1_sf_buffer.num_max_tokens_per_rank;
    return {
        activation_map(buffer.l1_token_buffer.base, hidden_width, ring_rows, load),
        scale_map(buffer.l1_sf_buffer.base, ring_scales, hidden_width, 1, tile.scale_rows),
        weight_map(routed.up, 2 * intermediate, hidden_width, experts, true),
        scale_map(routed.up_scales, 2 * intermediate, hidden_width, experts),
        activation_map(buffer.l2_token_buffer.base, intermediate, ring_rows, tile.store_l1, true),
        activation_map(buffer.l2_token_buffer.base, intermediate, ring_rows, load),
        scale_map(buffer.l2_sf_buffer.base, ring_scales, intermediate, 1, tile.scale_rows),
        weight_map(routed.down, hidden_width, intermediate, experts, true),
        scale_map(routed.down_scales, hidden_width, intermediate, experts),
        activation_map(buffer.shared_l1_token_buffer.base, hidden_width, capacity, load),
        scale_map(buffer.shared_l1_sf_buffer.base, shared_scales, hidden_width, 1, tile.scale_rows),
        weight_map(shared.up, 2 * intermediate, hidden_width, 1, false),
        scale_map(shared.up_scales, 2 * intermediate, hidden_width, 1),
        activation_map(buffer.shared_l2_token_buffer.base, intermediate, capacity, tile.store_l1,
                       true),
        activation_map(buffer.shared_l2_token_buffer.base, intermediate, capacity, load),
        scale_map(buffer.shared_l2_sf_buffer.base, shared_scales, intermediate, 1, tile.scale_rows),
        weight_map(shared.down, hidden_width, intermediate, 1, false),
        scale_map(shared.down_scales, hidden_width, intermediate, 1),
    };
}

template <int Experts, int TopK, size_t Index> constexpr auto mega_kernel() {
    constexpr int ring = ring_tokens<Experts, TopK>();
    constexpr Tile tile = tiles[Index];
    return dg::sm100_fp8_fp4_mega_moe_impl<
        capacity, hidden_width, intermediate, Experts, 1, TopK, tile.rows, 128, 128, tile.store_l1,
        tile.store_l2, tile.scale_rows, 128, ring, scale_ring_tokens(ring), tile.stages,
        hidden_width, 128, 128, 256, sm_count, dep_ranks, swiglu_limit, false, 1.F, 0.F, true,
        cutlass::detail::float_e2m1_unpacksmem_t>;
}

template <int Experts, int TopK, size_t... Index>
constexpr auto mega_kernels([[maybe_unused]] std::index_sequence<Index...> indices) {
    return std::array{mega_kernel<Experts, TopK, Index>()...};
}

template <int Experts, int TopK>
constexpr auto kernels = mega_kernels<Experts, TopK>(std::make_index_sequence<tiles.size()>{});

template <typename Kernel>
void launch(const FfnRank& rank, const RankBuffer& buffer, const std::array<CUtensorMap, 18>& m,
            const dg::layout::SymBuffer<dep_ranks>& peers, const MegaExpertSlice& slice,
            size_t tile, Kernel kernel) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = sm_count;
    config.blockDim = 512;
    config.dynamicSmemBytes = tiles[tile].shared_bytes;
    config.stream = rank.stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    auto* output = static_cast<__nv_bfloat16*>(rank.output);
    if (slice.rows != 0)
        output += static_cast<size_t>(slice.output) * hidden_width;
    check_cuda(cudaLaunchKernelEx(&config, kernel, static_cast<void*>(output),
                                  static_cast<int*>(nullptr), slice.rows, peers, m[0], m[1], m[2],
                                  m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12],
                                  m[13], m[14], m[15], m[16], m[17],
                                  static_cast<const uint8_t*>(buffer.domains.data())),
               "Launch DeepSeek MegaMoE");
}

void stage(const FfnRank& rank, const dg::layout::MegaMoEBuffer& layout, TokenSlice slice,
           const FfnRank& source, FfnRoutes routes) {
    const auto* input = static_cast<const __nv_bfloat16*>(source.input);
    const int top_k = source.weights->top_k;
    const StageOutput output{
        static_cast<uint8_t*>(layout.input_token_buffer.base),
        static_cast<uint32_t*>(layout.input_sf_buffer.base),
        static_cast<uint32_t*>(layout.shared_l1_sf_buffer.base),
        static_cast<int64_t*>(layout.input_topk_idx_buffer.base),
        static_cast<float*>(layout.input_topk_weights_buffer.base),
    };
    stage_tokens<<<dim3(slice.rows, hidden_width / 128), 128, 0, rank.stream>>>(
        input, routes.ids, routes.weights, output, top_k, slice);
    check_cuda(cudaGetLastError(), "Stage DeepSeek MegaMoE tokens");
}

void prepare_buffer(int device, cudaStream_t stream, RankBuffer& buffer, size_t bytes,
                    const std::array<uint8_t, 512>& domains) {
    buffer.data.reserve(device, bytes);
    buffer.domains.reserve(device, domains.size());
    check_cuda(
        cudaMemcpy(buffer.domains.data(), domains.data(), domains.size(), cudaMemcpyHostToDevice),
        "Load DeepSeek MegaMoE SM domains");
    check_cuda(cudaMemsetAsync(buffer.data.data(), 0, bytes, stream),
               "Initialize DeepSeek MegaMoE workspace");
    check_cuda(cudaEventCreateWithFlags(&buffer.transfer, cudaEventDisableTiming),
               "Create DeepSeek MegaMoE peer transfer event");
}

template <int Experts, int TopK> void configure_megamoe() {
    for (size_t i = 0; i < tiles.size(); ++i)
        check_cuda(cudaFuncSetAttribute(kernels<Experts, TopK>[i],
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        tiles[i].shared_bytes),
                   "Configure DeepSeek MegaMoE kernel");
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
    for (size_t slot = 0; slot < slots; ++slot) {
        if (!uploaded_[slot])
            return false;
    }
    return true;
}

void MegaMoeWeights::upload(DeviceBuffer& staging, int expert, ExpertProjection projection,
                            std::string_view values, std::string_view scales) {
    const bool shared = expert < 0;
    const auto slot =
        static_cast<size_t>(3 * (shared ? experts_ : expert)) + static_cast<size_t>(projection);
    if (uploaded_.test(slot))
        throw std::invalid_argument("Duplicate DeepSeek MegaMoE weight projection");
    const bool down = projection == ExpertProjection::down;
    const int index = shared ? 0 : expert;
    const size_t elements = down ? down_elements : up_elements;
    const int count = shared ? 1 : experts_;
    const int bits = shared ? 8 : 4;
    const auto packed = packed_weights(data(shared), count, bits);
    auto* output =
        (down ? packed.down : packed.up) + (static_cast<size_t>(index) * elements * bits / 8);
    auto* output_scales = (down ? packed.down_scales : packed.up_scales) +
                          (static_cast<size_t>(index) * elements / 32);
    const DeviceGuard guard(device_);
    staging.reserve(device_, values.size() + scales.size());
    auto* input = static_cast<uint8_t*>(staging.data());
    auto* input_scales = input + values.size();
    check_cuda(cudaMemcpy(input, values.data(), values.size(), cudaMemcpyHostToDevice),
               "Load DeepSeek MegaMoE projection values");
    check_cuda(cudaMemcpy(input_scales, scales.data(), scales.size(), cudaMemcpyHostToDevice),
               "Load DeepSeek MegaMoE projection scales");
    const ProjectionInput source{input, input_scales};
    const ProjectionOutput destination{output, output_scales};
    pack_projection<<<down ? hidden_width : intermediate, 128>>>(source, destination, projection,
                                                                 shared);
    check_cuda(cudaGetLastError(), "Pack DeepSeek MegaMoE projection");
    uploaded_.set(slot);
}

class MegaMoeWorkspace::State {
  public:
    std::array<RankBuffer, dep_ranks> buffers;
    using LayerMaps = std::array<std::array<std::array<CUtensorMap, 18>, dep_ranks>, tiles.size()>;
    template <int Experts, int TopK>
    void bind(LayerMaps& descriptors, const std::array<const MegaMoeWeights*, dep_ranks>& weights,
              const std::array<int, dep_ranks>& devices) const;
    template <int Experts, int TopK>
    void forward(const LayerMaps& descriptors, const std::array<FfnRank, dep_ranks>& ranks) const;
    template <int Experts, int TopK>
    void forward_round(const LayerMaps& descriptors, const std::array<FfnRank, dep_ranks>& ranks,
                       const std::array<FfnRoutes, dep_ranks>& routes,
                       const std::array<MegaExpertSlice, dep_ranks>& slices) const;
    template <int Experts, int TopK>
    void forward_tail(const LayerMaps& descriptors, const std::array<FfnRank, dep_ranks>& ranks,
                      const std::array<FfnRoutes, dep_ranks>& routes,
                      const std::array<int, dep_ranks>& rows, const MegaExpertTail& tail) const;

    std::array<LayerMaps, target_layers> target_maps{};
    std::array<LayerMaps, detail::draft_layers> draft_maps{};
    std::array<cudaStream_t, dep_ranks> streams{};
    std::array<int64_t, dep_ranks> pointers{};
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
        throw std::logic_error("DSpark MegaMoE layout exceeds target arena");
    state_->streams = streams;
    for (int i = 0; i < dep_ranks; ++i) {
        const DeviceGuard guard(devices[i]);
        configure_megamoe<target_experts, target_top_k>();
        if (use_draft)
            configure_megamoe<draft_experts, draft_top_k>();
        auto& buffer = state_->buffers[i];
        prepare_buffer(devices[i], streams[i], buffer, bytes, domains);
        state_->pointers[i] = reinterpret_cast<int64_t>(buffer.data.data());
    }
}

template <int Experts, int TopK>
void MegaMoeWorkspace::State::bind(LayerMaps& descriptors,
                                   const std::array<const MegaMoeWeights*, dep_ranks>& weights,
                                   const std::array<int, dep_ranks>& devices) const {
    for (int i = 0; i < dep_ranks; ++i) {
        if (weights[i] == nullptr || weights[i]->experts() != Experts / dep_ranks ||
            !weights[i]->complete())
            throw std::runtime_error("Incomplete DeepSeek MegaMoE weights");
        const DeviceGuard guard(devices[i]);
        const auto layout = model_layout<Experts, TopK>(buffers[i].data.data());
        for (size_t tile = 0; tile < tiles.size(); ++tile)
            descriptors[tile][i] = maps(*weights[i], layout, tiles[tile]);
    }
}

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

MegaMoeWorkspace::~MegaMoeWorkspace() = default;

size_t MegaMoeWorkspace::bytes() const noexcept {
    size_t bytes = 0;
    for (const auto& buffer : state_->buffers)
        bytes += buffer.data.size() + buffer.domains.size();
    return bytes;
}

template <int Experts, int TopK>
void MegaMoeWorkspace::State::forward_round(
    const LayerMaps& descriptors, const std::array<FfnRank, dep_ranks>& ranks,
    const std::array<FfnRoutes, dep_ranks>& routes,
    const std::array<MegaExpertSlice, dep_ranks>& slices) const {
    int rows = 0;
    for (const auto& slice : slices)
        rows += slice.rows;
    const size_t tile = select_tile<Experts, TopK>(rows);
    const int block = tiles[tile].rows;
    for (int i = 0; i < dep_ranks; ++i) {
        const auto& slice = slices[i];
        if (slice.rows == 0)
            continue;
        const auto& rank = ranks[i];
        const DeviceGuard guard(rank.device);
        const auto layout = model_layout<Experts, TopK>(buffers[i].data.data());
        stage(rank, layout, {slice.first, slice.rows, block}, ranks[slice.source],
              routes[slice.source]);
    }
    for (int i = 0; i < dep_ranks; ++i) {
        const auto& rank = ranks[i];
        const DeviceGuard guard(rank.device);
        const dg::layout::SymBuffer<dep_ranks> peers(pointers, static_cast<uint32_t>(i));
        launch(rank, buffers[i], descriptors[tile][i], peers, slices[i], tile,
               kernels<Experts, TopK>[tile]);
    }
}

template <int Experts, int TopK>
void MegaMoeWorkspace::State::forward_tail(const LayerMaps& descriptors,
                                           const std::array<FfnRank, dep_ranks>& ranks,
                                           const std::array<FfnRoutes, dep_ranks>& routes,
                                           const std::array<int, dep_ranks>& rows,
                                           const MegaExpertTail& tail) const {
    const auto& owner = ranks[tail.owner];
    auto* const ready = buffers[tail.owner].transfer;
    {
        const DeviceGuard guard(owner.device);
        check_cuda(cudaEventRecord(ready, owner.stream), "Publish DeepSeek MegaMoE tail input");
    }
    for (int worker = 0; worker < dep_ranks; ++worker) {
        if (tail.scratch[worker] == 0)
            continue;
        const auto& rank = ranks[worker];
        const DeviceGuard guard(rank.device);
        check_cuda(cudaStreamWaitEvent(rank.stream, ready, 0), "Wait for DeepSeek MegaMoE tail");
    }

    std::array<bool, dep_ranks> borrowed{};
    for (int first = tail.first; first < owner.rows;) {
        const auto slices = mega_tail_slices(rows, tail, first, capacity);
        forward_round<Experts, TopK>(descriptors, ranks, routes, slices);
        for (int worker = 0; worker < dep_ranks; ++worker) {
            const auto& slice = slices[worker];
            if (worker == tail.owner || slice.rows == 0)
                continue;
            const auto& rank = ranks[worker];
            const DeviceGuard guard(rank.device);
            const auto* result = static_cast<const uint8_t*>(rank.output) +
                                 (static_cast<size_t>(slice.output) * output_row_bytes);
            auto* destination = static_cast<uint8_t*>(owner.output) +
                                (static_cast<size_t>(slice.first) * output_row_bytes);
            check_cuda(cudaMemcpyPeerAsync(destination, owner.device, result, rank.device,
                                           static_cast<size_t>(slice.rows) * output_row_bytes,
                                           rank.stream),
                       "Return DeepSeek MegaMoE tail output");
            borrowed[worker] = true;
        }
    }
    for (int worker = 0; worker < dep_ranks; ++worker) {
        if (!borrowed[worker])
            continue;
        const auto& rank = ranks[worker];
        const DeviceGuard guard(rank.device);
        check_cuda(cudaEventRecord(buffers[worker].transfer, rank.stream),
                   "Publish DeepSeek MegaMoE tail output");
    }
    const DeviceGuard guard(owner.device);
    for (int worker = 0; worker < dep_ranks; ++worker) {
        if (borrowed[worker])
            check_cuda(cudaStreamWaitEvent(owner.stream, buffers[worker].transfer, 0),
                       "Join DeepSeek MegaMoE tail output");
    }
}

template <int Experts, int TopK>
void MegaMoeWorkspace::State::forward(const LayerMaps& descriptors,
                                      const std::array<FfnRank, dep_ranks>& ranks) const {
    std::array<FfnRoutes, dep_ranks> routes{};
    std::array<int, dep_ranks> rows{};
    std::array<int, dep_ranks> output_capacity{};
    for (int i = 0; i < dep_ranks; ++i) {
        const auto& rank = ranks[i];
        if (rank.stream != streams[i])
            throw std::logic_error("DeepSeek MegaMoE arena requires a single stream per rank");
        rows[i] = rank.rows;
        output_capacity[i] = rank.output_capacity;
        if (rank.rows != 0) {
            const DeviceGuard guard(rank.device);
            auto* ids = static_cast<int32_t*>(rank.workspace->routing.data());
            const auto slots = static_cast<size_t>(rank.rows) * TopK;
            routes[i] = {ids, reinterpret_cast<float*>(ids + slots)};
            launch_ffn_gate(rank, routes[i]);
        }
    }
    const auto tail = mega_expert_tail(rows, output_capacity, capacity);
    for (int start = 0; start < tail.first; start += capacity) {
        const auto slices = mega_local_slices(rows, start, capacity);
        forward_round<Experts, TopK>(descriptors, ranks, routes, slices);
    }
    if (tail.length != 0)
        forward_tail<Experts, TopK>(descriptors, ranks, routes, rows, tail);
}

void MegaMoeWorkspace::forward(int layer, const std::array<FfnRank, dep_ranks>& ranks,
                               MegaMoePass pass) const {
    if (pass == MegaMoePass::draft)
        state_->forward<draft_experts, draft_top_k>(state_->draft_maps.at(layer), ranks);
    else
        state_->forward<target_experts, target_top_k>(state_->target_maps.at(layer), ranks);
}
}
