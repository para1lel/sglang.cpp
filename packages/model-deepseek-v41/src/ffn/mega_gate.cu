#include "sglang/model_deepseek_v41/detail/mega_gate.h"

#include <cuda.h>
#include <deep_gemm/impls/sm100_bf16_mega_gate.cuh>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <tuple>

namespace sglang::deepseek_v41 {
namespace {

namespace gate = deep_gemm::layout::mega_gate;
constexpr int hidden = 5120;
constexpr int sms = 148;
constexpr int shared_limit = 232448;
constexpr int max_gate_groups = 7;
constexpr int expert_alignment = static_cast<int>(gate::kExpertAlignment);
constexpr int stage_offset = static_cast<int>(gate::kStageDataOffset);
constexpr int stage_row_bytes = static_cast<int>(gate::BLOCK_K * sizeof(__nv_bfloat16));

struct Geometry {
    int cluster;
    int splits;
    int warpgroups;
};

struct Plan {
    Geometry kernel;
    int tile;
    int workers;
    int tiles;
    int grid;
    int stages;
    int shared;
};

struct Distribution {
    int ctas;
    int tile;
    int waves;
};

constexpr int ceil_divide(int numerator, int denominator) {
    return (numerator + denominator - 1) / denominator;
}

int token_tile(int rows, int workers) {
    const int max_tile = gate::kNumMaxBlockTokens;
    const int min_tile = gate::kNumMinBlockTokens;
    const int waves = ceil_divide(ceil_divide(rows, max_tile), workers);
    return std::min(max_tile, ceil_divide(rows, waves * workers * min_tile) * min_tile);
}

bool exclude_candidate(int rows, Geometry geometry, Distribution distribution) {
    if (distribution.ctas * 2 >= static_cast<int>(gate::kNumMaxLogicalCtas))
        return false;
    const int workers = sms / (2 * distribution.ctas);
    const int doubled_tile = token_tile(rows, workers);
    if (geometry.cluster == 1 && geometry.splits != 8)
        return ceil_divide(rows, doubled_tile * workers) <= distribution.waves + 2;
    return geometry.cluster == 2 && geometry.splits == 1 && distribution.waves == 1 &&
           doubled_tile == distribution.tile;
}

int balanced_groups(int units) {
    return ceil_divide(units, ceil_divide(units, max_gate_groups));
}

Plan plan_for(const MegaGateInput& input) {
    const int rows = input.rows;
    const int groups = input.experts / expert_alignment;
    Plan result{};
    std::tuple<int, int, int, int, int> best{};
    for (const int cluster : {1, 2}) {
        for (const int splits : {1, 2, 4, 8}) {
            if (cluster == 2 && splits == 8)
                continue;
            const Geometry geom{cluster, splits, 0};
            const int ctas = groups * cluster * splits;
            const int workers = sms / ctas;
            const int tile = token_tile(rows, workers);
            const int tiles = ceil_divide(rows, tile);
            const int waves = ceil_divide(tiles, workers);
            if (exclude_candidate(rows, geom, {ctas, tile, waves}))
                continue;
            const int launch = std::min(workers, tiles) * ctas;
            const int columns = tile / cluster;
            const auto order = std::tuple{std::min(columns, 56), launch, cluster, -splits, -waves};
            if (order <= best)
                continue;
            best = order;
            const int warpgroups = waves > 1
                                       ? max_gate_groups
                                       : std::max(balanced_groups(ceil_divide(columns, 8)),
                                                  balanced_groups(ceil_divide(tile, 4 * ctas)));
            const int stage_bytes = (columns + (expert_alignment / cluster)) * stage_row_bytes;
            const int stages = std::min(static_cast<int>(gate::kNumMaxStages),
                                        (shared_limit - stage_offset) / stage_bytes);
            const int align = gate::kSharedMemoryAlignment;
            const int shared = ceil_divide(stage_offset + (stages * stage_bytes), align) * align;
            result = {
                {cluster, splits, warpgroups},
                tile,
                std::min(workers, tiles),
                tiles,
                launch,
                stages,
                shared,
            };
        }
    }
    return result;
}

struct TensorRows {
    cuuint64_t full;
    cuuint32_t tile;
};

CUtensorMap map(const void* address, TensorRows rows) {
    const std::array<cuuint64_t, 2> dims{hidden, rows.full};
    const std::array<cuuint32_t, 2> box{gate::BLOCK_K, rows.tile};
    const std::array<cuuint32_t, 2> steps{1, 1};
    const cuuint64_t stride = hidden * sizeof(__nv_bfloat16);
    CUtensorMap result{};
    const auto base = reinterpret_cast<CUdeviceptr>(address);
    if (cuTensorMapEncodeTiled(&result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dims.size(),
                               reinterpret_cast<void*>(base), dims.data(), &stride, box.data(),
                               steps.data(), CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        throw std::runtime_error("Encode DeepSeek MegaGate tensor map");
    }
    return result;
}

struct Arguments {
    const MegaGateInput* input;
    MegaGateOutput output;
    void* scores;
    void* barriers;
};

struct Dispatch {
    Geometry geometry;
    void (*launch)(const Arguments&, const Plan&);
};

template <int Experts, int Cluster, int Splits, int Warpgroups>
void invoke(const Arguments& args, const Plan& plan) {
    constexpr int groups = Experts / gate::kExpertAlignment;
    constexpr int top_k = Experts == 384 ? 6 : 3;
    constexpr auto kernel =
        deep_gemm::sm100_bf16_mega_gate_impl<hidden, Experts, Warpgroups * 128, Cluster, Splits,
                                             groups, top_k, false, true, false, false, false, false,
                                             false, false>;
    check_cuda(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_limit),
        "Configure DeepSeek MegaGate shared memory");
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim = {Cluster, 1, 1};
    cudaLaunchConfig_t launch{};
    launch.gridDim = static_cast<unsigned>(plan.grid);
    launch.blockDim = gate::kNumNonEpilogueThreads + (Warpgroups * 128);
    launch.dynamicSmemBytes = plan.shared;
    launch.stream = args.input->stream;
    launch.attrs = Cluster == 1 ? nullptr : &cluster;
    launch.numAttrs = Cluster == 1 ? 0 : 1;
    gate::RoutingArgs routing{};
    routing.topk_idx = args.output.ids;
    routing.topk_weights = args.output.weights;
    routing.num_routed_experts = Experts;
    routing.routed_scaling_factor = 1.5F;
    const TensorRows rows{
        static_cast<cuuint64_t>(args.input->rows),
        static_cast<cuuint32_t>(plan.tile / Cluster),
    };
    const auto activations = map(args.input->activations, rows);
    const auto weight = map(args.input->weight, {Experts, gate::kExpertAlignment / Cluster});
    check_cuda(
        cudaLaunchKernelEx(&launch, kernel, activations, weight, args.input->bias,
                           static_cast<const float*>(nullptr), static_cast<const bool*>(nullptr),
                           static_cast<const bool*>(nullptr), static_cast<const bool*>(nullptr),
                           static_cast<const bool*>(nullptr), routing, args.scores, args.barriers,
                           static_cast<uint32_t>(args.input->rows),
                           static_cast<uint32_t>(plan.tile), static_cast<uint32_t>(plan.stages),
                           static_cast<uint32_t>(plan.workers), static_cast<uint32_t>(plan.tiles)),
        "Launch DeepSeek MegaGate");
}

template <int Experts, int Cluster, int Splits, int Warpgroups> constexpr Dispatch variant() {
    return {{Cluster, Splits, Warpgroups}, invoke<Experts, Cluster, Splits, Warpgroups>};
}

template <int Experts> constexpr auto variants() {
    return std::array{
        variant<Experts, 1, 8, 2>(), variant<Experts, 1, 8, 4>(), variant<Experts, 1, 8, 5>(),
        variant<Experts, 1, 8, 6>(), variant<Experts, 2, 1, 6>(), variant<Experts, 2, 1, 7>(),
        variant<Experts, 2, 2, 4>(), variant<Experts, 2, 2, 5>(), variant<Experts, 2, 2, 6>(),
        variant<Experts, 2, 2, 7>(), variant<Experts, 2, 4, 4>(), variant<Experts, 2, 4, 5>(),
        variant<Experts, 2, 4, 6>(), variant<Experts, 2, 4, 7>(),
    };
}

template <int Experts> void dispatch(const Arguments& args, const Plan& plan) {
    if constexpr (Experts == 384) {
        if (plan.kernel.cluster == 1 && plan.kernel.splits == 1 && plan.kernel.warpgroups == 7) {
            invoke<Experts, 1, 1, 7>(args, plan);
            return;
        }
    }
    constexpr auto kernels = variants<Experts>();
    for (const auto& entry : kernels) {
        const auto& g = entry.geometry;
        if (g.cluster == plan.kernel.cluster && g.splits == plan.kernel.splits &&
            g.warpgroups == plan.kernel.warpgroups) {
            entry.launch(args, plan);
            return;
        }
    }
    throw std::runtime_error("Unsupported DeepSeek MegaGate configuration");
}

}

void launch_mega_gate(const MegaGateInput& input, MegaGateOutput output, DeviceBuffer& scores,
                      DeviceBuffer& barriers) {
    const auto plan = plan_for(input);
    const auto bytes = gate::Workspace<>::get_num_scratch_bytes(plan.tiles, plan.kernel.splits,
                                                                plan.tile, input.experts);
    scores.reserve(input.device, bytes);
    const auto barrier_bytes = static_cast<size_t>(plan.tiles) * gate::kScoreBarrierLineBytes;
    if (barriers.size() < barrier_bytes) {
        barriers.reserve(input.device, barrier_bytes);
        check_cuda(cudaMemsetAsync(barriers.data(), 0, barrier_bytes, input.stream),
                   "Initialize DeepSeek MegaGate score barriers");
    }
    const Arguments args{&input, output, scores.data(), barriers.data()};
    if (input.experts == 384)
        dispatch<384>(args, plan);
    else
        dispatch<128>(args, plan);
}

}
