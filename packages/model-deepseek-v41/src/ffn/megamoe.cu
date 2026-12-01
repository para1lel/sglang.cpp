#include "sglang/model_deepseek_v41/ffn/megamoe.h"

#include "sglang/model_deepseek_v41/ffn/forward.h"
#include "sglang/model_deepseek_v41/detail/mega_gate.h"
#include "sglang/model_deepseek_v41/detail/small_target_gate.h"

#include <cuda.h>
#include <cuda_fp8.h>
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::deepseek_v41 {
namespace {

namespace dg = deep_gemm;

constexpr int intermediate = 2304;
constexpr int capacity = dg::layout::kLCMCandidateBlockM;
constexpr int sm_count = 148;
constexpr int target_experts = 384;
constexpr int draft_experts = 128;
constexpr float route_scale = 1.5F;
constexpr float swiglu_limit = 10.F;
constexpr int shared_scales = dg::layout::get_num_max_shared_sf_tokens(capacity);
constexpr int full_block = 128;
constexpr size_t up_elements = size_t{2} * intermediate * hidden_width;
constexpr size_t down_elements = size_t{intermediate} * hidden_width;
constexpr size_t all_scales = (up_elements + down_elements) / 32;

constexpr int store_rows(int block) {
    return block == full_block ? 32 : block / 2;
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
    return ((result + capacity - 1) / capacity) * capacity;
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

dg::layout::MegaMoEBuffer layout(void* base, int experts) {
    return experts == target_experts ? model_layout<target_experts, 6>(base)
                                     : model_layout<draft_experts, 3>(base);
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

CUtensorMap scale_map(void* base, uint32_t rows, uint32_t columns, uint32_t groups) {
    return tensor_map<2>(CU_TENSOR_MAP_DATA_TYPE_INT32, base,
                         {rows, size_t{columns} / 128 * groups}, {size_t{rows} * 4}, {128, 1},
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

struct RouteSource {
    const int32_t* legacy_ids;
    const int64_t* fused_ids;
    const float* weights;
};

__global__ void stage_tokens(const __nv_bfloat16* input, RouteSource source, StageOutput output,
                             int top_k, TokenSlice slice) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>((blockIdx.y * 128) + threadIdx.x);
    const int index = (row * hidden_width) + col;
    const float value = __bfloat162float(input[index]);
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
        const int shared_row = (row / slice.block * 128) + packed_scale_row(row % slice.block);
        output.shared_scales[(blockIdx.y * shared_scales) + shared_row] = packed;
    }
    if (blockIdx.y == 0 && threadIdx.x < static_cast<unsigned>(top_k)) {
        const int slot = (row * top_k) + static_cast<int>(threadIdx.x);
        output.ids[slot] =
            source.fused_ids != nullptr ? source.fused_ids[slot] : source.legacy_ids[slot];
        output.weights[slot] = source.weights[slot];
    }
}

struct RankBuffer {
    DeviceBuffer data;
    DeviceBuffer domains;
    DeviceBuffer gate_barriers;
    int shared_bytes = 0;
};

std::array<CUtensorMap, 18> maps(const FfnRank& rank, const dg::layout::MegaMoEBuffer& buffer,
                                 int block) {
    const auto load = static_cast<uint32_t>(block / 2);
    const auto store = static_cast<uint32_t>(store_rows(block));
    const auto experts = static_cast<uint32_t>(rank.weights->local_experts);
    const auto& weights = *rank.weights->mega;
    const auto routed = packed_weights(weights.data(false), rank.weights->local_experts, 4);
    const auto shared = packed_weights(weights.data(true), 1, 8);
    const uint32_t ring_rows = buffer.l1_token_buffer.num_max_tokens_per_rank;
    const uint32_t ring_scales = buffer.l1_sf_buffer.num_max_tokens_per_rank;
    return {
        activation_map(buffer.l1_token_buffer.base, hidden_width, ring_rows, load),
        scale_map(buffer.l1_sf_buffer.base, ring_scales, hidden_width, 1),
        weight_map(routed.up, 2 * intermediate, hidden_width, experts, true),
        scale_map(routed.up_scales, 2 * intermediate, hidden_width, experts),
        activation_map(buffer.l2_token_buffer.base, intermediate, ring_rows, store, true),
        activation_map(buffer.l2_token_buffer.base, intermediate, ring_rows, load),
        scale_map(buffer.l2_sf_buffer.base, ring_scales, intermediate, 1),
        weight_map(routed.down, hidden_width, intermediate, experts, true),
        scale_map(routed.down_scales, hidden_width, intermediate, experts),
        activation_map(buffer.shared_l1_token_buffer.base, hidden_width, capacity, load),
        scale_map(buffer.shared_l1_sf_buffer.base, shared_scales, hidden_width, 1),
        weight_map(shared.up, 2 * intermediate, hidden_width, 1, false),
        scale_map(shared.up_scales, 2 * intermediate, hidden_width, 1),
        activation_map(buffer.shared_l2_token_buffer.base, intermediate, capacity, store, true),
        activation_map(buffer.shared_l2_token_buffer.base, intermediate, capacity, load),
        scale_map(buffer.shared_l2_sf_buffer.base, shared_scales, intermediate, 1),
        weight_map(shared.down, hidden_width, intermediate, 1, false),
        scale_map(shared.down_scales, hidden_width, intermediate, 1),
    };
}

template <int Experts, int TopK, int Block> constexpr auto mega_kernel() {
    constexpr int ring = ring_tokens<Experts, TopK>();
    constexpr int tile = store_rows(Block);
    constexpr int stages = (Block == full_block) ? 7 : 10 + static_cast<int>(Block == 16);
    return dg::sm100_fp8_fp4_mega_moe_impl<
        capacity, hidden_width, intermediate, Experts, 1, TopK, Block, 128, 128, tile, tile, 128,
        128, ring, scale_ring_tokens(ring), stages, hidden_width, 128, 128, 256, sm_count,
        dep_ranks, swiglu_limit, false, 1.F, 0.F, true, cutlass::detail::float_e2m1_unpacksmem_t>;
}

void set_shared_bytes(int bytes) {
    check_cuda(cudaFuncSetAttribute(mega_kernel<target_experts, 6, 16>(),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
               "Configure DeepSeek MegaMoE target kernel");
    check_cuda(cudaFuncSetAttribute(mega_kernel<target_experts, 6, 32>(),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
               "Configure DeepSeek MegaMoE target kernel");
    check_cuda(cudaFuncSetAttribute(mega_kernel<target_experts, 6, full_block>(),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
               "Configure DeepSeek MegaMoE target kernel");
    check_cuda(cudaFuncSetAttribute(mega_kernel<draft_experts, 3, 16>(),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
               "Configure DeepSeek MegaMoE draft kernel");
    check_cuda(cudaFuncSetAttribute(mega_kernel<draft_experts, 3, 32>(),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
               "Configure DeepSeek MegaMoE draft kernel");
}

void launch(const FfnRank& rank, const RankBuffer& buffer, const std::array<CUtensorMap, 18>& m,
            const dg::layout::SymBuffer<dep_ranks>& peers, TokenSlice slice) {
    const bool draft = rank.weights->local_experts == draft_experts / dep_ranks;
    const auto small =
        draft ? mega_kernel<draft_experts, 3, 16>() : mega_kernel<target_experts, 6, 16>();
    const auto big =
        draft ? mega_kernel<draft_experts, 3, 32>() : mega_kernel<target_experts, 6, 32>();
    auto kernel = slice.block == 32 ? big : small;
    if (slice.block == full_block)
        kernel = mega_kernel<target_experts, 6, full_block>();
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = sm_count;
    config.blockDim = 512;
    config.dynamicSmemBytes = buffer.shared_bytes;
    config.stream = rank.stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    auto* output = static_cast<__nv_bfloat16*>(rank.output);
    if (slice.rows != 0)
        output += static_cast<size_t>(slice.start) * hidden_width;
    check_cuda(cudaLaunchKernelEx(&config, kernel, static_cast<void*>(output),
                                  static_cast<int*>(nullptr), slice.rows, peers, m[0], m[1], m[2],
                                  m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12],
                                  m[13], m[14], m[15], m[16], m[17],
                                  static_cast<const uint8_t*>(buffer.domains.data())),
               "Launch DeepSeek MegaMoE");
}

RouteSource prepare_routes(const FfnRank& rank, RankBuffer& buffer) {
    auto& ws = *rank.workspace;
    const auto& router = rank.weights->router;
    const int top_k = rank.weights->top_k;
    const size_t slots = static_cast<size_t>(rank.rows) * top_k;
    if (rank.rows > (router.rows == draft_experts ? 1 : 16)) {
        ws.routing.reserve(rank.device, slots * (sizeof(int64_t) + sizeof(float)));
        auto* ids = static_cast<int64_t*>(ws.routing.data());
        auto* weights = reinterpret_cast<float*>(ids + slots);
        const MegaGateInput input{
            rank.input,  router.data, rank.weights->bias, rank.rows,
            router.rows, rank.device, rank.stream,
        };
        launch_mega_gate(input, {ids, weights}, ws.logits, buffer.gate_barriers);
        return {nullptr, ids, weights};
    }
    const bool small_target = router.rows == target_experts;
    const size_t scratch = small_target
                               ? small_target_gate::scratch_bytes(rank.rows)
                               : static_cast<size_t>(rank.rows) * router.rows * sizeof(float);
    ws.logits.reserve(rank.device, scratch);
    ws.routing.reserve(rank.device, slots * (sizeof(int32_t) + sizeof(float)));
    auto* logits = static_cast<float*>(ws.logits.data());
    auto* ids = static_cast<int32_t*>(ws.routing.data());
    auto* weights = reinterpret_cast<float*>(ids + slots);
    if (small_target) {
        check_cuda(small_target_gate::launch({rank.input, router.data}, rank.weights->bias, logits,
                                             ids, weights, rank.rows, route_scale, rank.stream),
                   "Select small-wave DeepSeek target experts");
        return {ids, nullptr, weights};
    }
    check_cuda(linear_bf16(rank.input, router, logits, rank.rows, Scalar::fp32, rank.stream),
               "Project DeepSeek MegaMoE routing logits");
    check_cuda(route(logits, rank.weights->bias, ids, weights, rank.rows, router.rows, top_k, 1.F,
                     route_scale, rank.stream),
               "Select DeepSeek MegaMoE experts");
    return {ids, nullptr, weights};
}

void stage(const FfnRank& rank, const dg::layout::MegaMoEBuffer& layout, TokenSlice slice,
           RouteSource source) {
    const auto* input = static_cast<const __nv_bfloat16*>(rank.input) +
                        (static_cast<size_t>(slice.start) * hidden_width);
    const int top_k = rank.weights->top_k;
    const size_t offset = static_cast<size_t>(slice.start) * top_k;
    if (source.fused_ids != nullptr)
        source.fused_ids += offset;
    else
        source.legacy_ids += offset;
    source.weights += offset;
    const StageOutput output{
        static_cast<uint8_t*>(layout.input_token_buffer.base),
        static_cast<uint32_t*>(layout.input_sf_buffer.base),
        static_cast<uint32_t*>(layout.shared_l1_sf_buffer.base),
        static_cast<int64_t*>(layout.input_topk_idx_buffer.base),
        static_cast<float*>(layout.input_topk_weights_buffer.base),
    };
    stage_tokens<<<dim3(slice.rows, hidden_width / 128), 128, 0, rank.stream>>>(
        input, source, output, top_k, slice);
    check_cuda(cudaGetLastError(), "Stage DeepSeek MegaMoE tokens");
}

int shared_memory(int device) {
    int bytes = 0;
    check_cuda(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
               "Query DeepSeek MegaMoE shared memory");
    return bytes;
}

void prepare_buffer(const FfnRank& rank, RankBuffer& buffer, size_t bytes) {
    if (buffer.data.size() != 0)
        return;
    buffer.data.reserve(rank.device, bytes);
    buffer.domains.reserve(rank.device, 512);
    std::array<uint8_t, 512> domains{};
    for (size_t sm = 0; sm < domains.size(); ++sm)
        domains[sm] = static_cast<uint8_t>((sm / 2) % 2);
    check_cuda(
        cudaMemcpy(buffer.domains.data(), domains.data(), domains.size(), cudaMemcpyHostToDevice),
        "Load DeepSeek MegaMoE SM domains");
    check_cuda(cudaMemsetAsync(buffer.data.data(), 0, bytes, rank.stream),
               "Initialize DeepSeek MegaMoE workspace");
    buffer.shared_bytes = shared_memory(rank.device);
}

void destroy_events(const std::array<int, dep_ranks>& devices,
                    const std::array<cudaEvent_t, dep_ranks>& events) noexcept {
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess)
        return;
    for (int rank = 0; rank < dep_ranks; ++rank) {
        if (events[rank] != nullptr && cudaSetDevice(devices[rank]) == cudaSuccess)
            cudaEventDestroy(events[rank]);
    }
    cudaSetDevice(previous);
}

}

bool enable_megamoe(const std::array<int, dep_ranks>& devices) {
    for (const int device : devices) {
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "Query DeepSeek MegaMoE device");
        if (properties.major != 10 || properties.minor != 0 ||
            properties.multiProcessorCount != sm_count)
            return false;
        for (const int peer : devices) {
            if (device == peer)
                continue;
            int atomic = 0;
            check_cuda(cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported,
                                                 device, peer),
                       "Query DeepSeek MegaMoE peer atomics");
            if (atomic == 0)
                return false;
        }
    }
    for (const int device : devices) {
        const DeviceGuard guard(device);
        for (const int peer : devices) {
            if (device == peer)
                continue;
            const auto status = cudaDeviceEnablePeerAccess(peer, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled)
                static_cast<void>(cudaGetLastError());
            else
                check_cuda(status, "Enable DeepSeek MegaMoE peer access");
        }
    }
    return true;
}

MegaMoeGroup::MegaMoeGroup(const std::array<int, dep_ranks>& devices) : devices_(devices) {
    try {
        for (int rank = 0; rank < dep_ranks; ++rank) {
            const DeviceGuard guard(devices_[rank]);
            set_shared_bytes(shared_memory(devices_[rank]));
            check_cuda(cudaEventCreateWithFlags(&complete_[rank], cudaEventDisableTiming),
                       "Create DeepSeek MegaMoE completion event");
        }
    } catch (...) {
        destroy_events(devices_, complete_);
        throw;
    }
}

MegaMoeGroup::~MegaMoeGroup() {
    destroy_events(devices_, complete_);
}

std::unique_lock<std::mutex> MegaMoeGroup::acquire() {
    return std::unique_lock(mutex_);
}

void MegaMoeGroup::wait(const std::array<FfnRank, dep_ranks>& ranks) const {
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const DeviceGuard guard(ranks[rank].device);
        check_cuda(cudaStreamWaitEvent(ranks[rank].stream, complete_[rank]),
                   "Order DeepSeek MegaMoE waves");
    }
}

void MegaMoeGroup::record(const std::array<FfnRank, dep_ranks>& ranks) const {
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const DeviceGuard guard(ranks[rank].device);
        check_cuda(cudaEventRecord(complete_[rank], ranks[rank].stream),
                   "Record DeepSeek MegaMoE wave");
    }
}

MegaMoeWeights::MegaMoeWeights(int device, int local_experts, MegaMoeGroup& group)
    : device_(device), experts_(local_experts), group_(&group),
      routed_(device, static_cast<size_t>(local_experts) *
                          (((up_elements + down_elements) / 2) + all_scales)),
      shared_(device, up_elements + down_elements + all_scales) {
}

size_t MegaMoeWeights::bytes() const noexcept {
    return routed_.size() + shared_.size();
}

MegaMoeGroup& MegaMoeWeights::group() const noexcept {
    return *group_;
}

const DeviceBuffer& MegaMoeWeights::data(bool shared) const noexcept {
    return shared ? shared_ : routed_;
}

void MegaMoeWeights::upload(DeviceBuffer& staging, int expert, ExpertProjection projection,
                            std::string_view values, std::string_view scales) const {
    const bool shared = expert < 0;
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
}

class MegaMoeWorkspace::State {
  public:
    std::array<RankBuffer, 2> buffers;
};

MegaMoeWorkspace::MegaMoeWorkspace() : state_(std::make_unique<State>()) {
}
MegaMoeWorkspace::~MegaMoeWorkspace() = default;

size_t MegaMoeWorkspace::bytes() const noexcept {
    size_t result = 0;
    for (const auto& buffer : state_->buffers)
        result += buffer.data.size() + buffer.domains.size() + buffer.gate_barriers.size();
    return result;
}

void forward_megamoe(const std::array<FfnRank, dep_ranks>& ranks) {
    const int experts = ranks[0].weights->router.rows;
    const int top_k = ranks[0].weights->top_k;
    int total = 0;
    for (const auto& rank : ranks)
        total = std::max(total, rank.rows);
    if (total == 0)
        return;

    auto& group = ranks[0].weights->mega->group();
    const auto lock = group.acquire();
    group.wait(ranks);
    std::array<RankBuffer*, dep_ranks> buffers{};
    std::array<RouteSource, dep_ranks> routing{};
    std::array<int64_t, dep_ranks> pointers{};
    const auto bytes = layout(nullptr, experts).get_num_bytes();
    for (int i = 0; i < dep_ranks; ++i) {
        const auto& rank = ranks[i];
        auto& ws = *rank.workspace;
        const DeviceGuard guard(rank.device);
        if (ws.mega == nullptr)
            ws.mega = std::make_unique<MegaMoeWorkspace>();
        auto& buffer = ws.mega->state_->buffers[experts == draft_experts ? 1 : 0];
        prepare_buffer(rank, buffer, bytes);
        buffers[i] = &buffer;
        pointers[i] = reinterpret_cast<int64_t>(buffer.data.data());
        if (rank.rows != 0)
            routing[i] = prepare_routes(rank, buffer);
    }
    int previous_block = 0;
    std::array<std::array<CUtensorMap, 18>, dep_ranks> descriptors{};
    for (int start = 0; start < total; start += capacity) {
        const int largest = std::min(total - start, capacity);
        const bool wide = largest * dep_ranks * top_k > 10 * experts;
        int block = wide ? 32 : 16;
        if (experts == target_experts && largest == capacity)
            block = full_block;
        std::array<int, dep_ranks> rows{};
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& rank = ranks[i];
            const DeviceGuard guard(rank.device);
            const auto buffer = layout(buffers[i]->data.data(), experts);
            rows[i] = std::clamp(rank.rows - start, 0, capacity);
            if (previous_block != block)
                descriptors[i] = maps(rank, buffer, block);
            if (rows[i] != 0)
                stage(rank, buffer, {start, rows[i], block}, routing[i]);
        }
        previous_block = block;
        for (int i = 0; i < dep_ranks; ++i) {
            const auto& rank = ranks[i];
            const DeviceGuard guard(rank.device);
            const dg::layout::SymBuffer<dep_ranks> peers(pointers, static_cast<uint32_t>(i));
            launch(rank, *buffers[i], descriptors[i], peers, {start, rows[i], block});
        }
    }
    group.record(ranks);
}

}
