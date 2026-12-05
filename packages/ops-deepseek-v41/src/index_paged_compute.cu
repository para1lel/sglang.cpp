#include "sglang/ops/detail/index_paged_device.cuh"

#include <bit>
#include <deep_gemm/impls/sm100_stock_ordered_mqa_logits.cuh>

namespace sglang::deepseek_v41::detail {
namespace {

struct StockReduction {
    template <uint32_t Heads>
    static __device__ __forceinline__ void accumulate(const float* values, const float* weights,
                                                      float& sum) {
#pragma unroll
        for (uint32_t head = 0; head < Heads; ++head) {
            sum = fmaf(fmaxf(values[head], 0.0F), weights[head], sum);
        }
    }

    static __device__ __forceinline__ float finish(float sum, float scale) {
        return sum * scale;
    }
};

constexpr uint32_t sms = 148;
constexpr uint32_t token_block = 4;
constexpr uint32_t split = 384;
constexpr uint32_t metadata_threads = 256;
using Fp4 = cutlass::float_e2m1_t;
constexpr auto score =
    deep_gemm::sm100_paged_mqa_logits<32, 128, 64, token_block, 128, 2, 8, 3, split, 8, 128, 384,
                                      Fp4, float, float, 3, StockReduction>;
constexpr auto shared_bytes =
    sizeof(deep_gemm::layout::MQALogitsSharedStorage<32, 128, token_block, split, 128, 2, 8, 3, Fp4,
                                                     float>);
static_assert(shared_bytes == 227840);

}

cudaError_t configure_paged_scores() {
    return cudaFuncSetAttribute(score, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
}

void compute_paged_scores(PagedScoreLaunch launch, const PagedScoreMaps& maps,
                          cudaStream_t stream) {
    const auto metadata_bytes = ((2 * launch.rows) + 9) * sizeof(uint32_t);
    deep_gemm::sched::sm100_paged_mqa_logits_metadata<split, sms, token_block, metadata_threads>
        <<<1, metadata_threads, metadata_bytes, stream>>>(launch.rows, launch.ends, launch.starts,
                                                          launch.schedule);
    using Descriptor = cute::TmaDescriptor;
    score<<<sms, 512, shared_bytes, stream>>>(
        launch.rows, launch.stride, launch.subpages, launch.ends, launch.scores, launch.page_ids,
        launch.starts, launch.schedule, launch.weight_scale, std::bit_cast<Descriptor>(maps.q),
        std::bit_cast<Descriptor>(maps.q_scales), std::bit_cast<Descriptor>(maps.k),
        std::bit_cast<Descriptor>(maps.k_scales), std::bit_cast<Descriptor>(maps.weights));
}

}
