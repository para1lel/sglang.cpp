#include "sglang/text/bf16_head_projection.h"

#include "sglang/text/decode_proj.h"

#include <cstdint>

namespace sglang {
namespace {

constexpr int max_rows = 32;
constexpr int width_limit = 1 << 28;
constexpr int width_quantum = 64;
constexpr int pack_bytes = 16;
constexpr int pack_width = pack_bytes / static_cast<int>(sizeof(__nv_bfloat16));

template <int Capacity> struct RowInputs {
    const __nv_bfloat16* input[Capacity];
};

struct RowOutputs {
    __nv_bfloat16* output[max_rows];
};

template <int Capacity>
__global__ void pack_bf16_rows(RowInputs<Capacity> sources, __nv_bfloat16* packed, int in_width) {
    const auto row = blockIdx.y;
    const int block_elements = static_cast<int>(blockDim.x) * pack_width;
    const int base = static_cast<int>(blockIdx.x) * block_elements;
    const auto* source = sources.input[row] + base;
    auto* target = packed + (static_cast<std::size_t>(row) * in_width) + base;
    const int step = static_cast<int>(blockDim.x);
    for (int lane = static_cast<int>(threadIdx.x); lane < block_elements; lane += step) {
        if (base + lane < in_width) {
            target[lane] = source[lane];
        }
    }
}

__global__ void scatter_bf16_logits(const __nv_bfloat16* packed, int out_width,
                                    RowOutputs destinations) {
    const auto row = blockIdx.y;
    const int block_elements = static_cast<int>(blockDim.x) * pack_width;
    const int base = static_cast<int>(blockIdx.x) * block_elements;
    const auto* source = packed + (static_cast<std::size_t>(row) * out_width) + base;
    auto* output = destinations.output[row];
    const int step = static_cast<int>(blockDim.x);
    for (int lane = static_cast<int>(threadIdx.x); lane < block_elements; lane += step) {
        if (base + lane < out_width) {
            output[base + lane] = source[lane];
        }
    }
}

int block_count(int width, int threads) {
    return (width + (threads * pack_width) - 1) / (threads * pack_width);
}

template <int Capacity>
cudaError_t pack_head_rows(const Bf16HeadRow* rows, int count, __nv_bfloat16* packed, int in_width,
                           __nv_bfloat16** outputs, cudaStream_t stream) {
    if (rows == nullptr)
        return cudaErrorInvalidValue;
    RowInputs<Capacity> inputs{};
    for (int row = 0; row < count; ++row) {
        if (rows[row].input == nullptr || rows[row].output == nullptr)
            return cudaErrorInvalidValue;
        inputs.input[row] = rows[row].input;
        outputs[row] = rows[row].output;
    }
    constexpr int threads = 128;
    pack_bf16_rows<<<dim3(block_count(in_width, threads), count), threads, 0, stream>>>(
        inputs, packed, in_width);
    return cudaGetLastError();
}
}

std::optional<cudaError_t> project_bf16_head(const __nv_bfloat16* weight, int out_width,
                                             int in_width, const Bf16HeadRow* rows, int count,
                                             __nv_bfloat16* packed, __nv_bfloat16* packed_logits,
                                             cudaStream_t stream) {
    if (count <= 0 || count > max_rows) {
        return std::nullopt;
    }
    if (in_width <= 0 || out_width <= 0 || in_width > width_limit || out_width > width_limit) {
        return cudaErrorInvalidValue;
    }
    if ((weight == nullptr) || (packed == nullptr) || (packed_logits == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (!decode_proj::aligned16(weight) || !decode_proj::aligned16(packed) ||
        !decode_proj::aligned16(packed_logits) || in_width % width_quantum != 0) {
        return std::nullopt;
    }
    RowOutputs outputs{};
    const auto status =
        pack_head_rows<max_rows>(rows, count, packed, in_width, outputs.output, stream);
    if (status != cudaSuccess)
        return status;
    auto projected = try_text_bf16_decode_sm100(weight, packed, out_width, in_width, count,
                                                packed_logits, stream);
    if (!projected || *projected != cudaSuccess) {
        return projected;
    }
    constexpr int threads = 128;
    const dim3 scatter_grid(block_count(out_width, threads), count);
    scatter_bf16_logits<<<scatter_grid, threads, 0, stream>>>(packed_logits, out_width, outputs);
    return cudaGetLastError();
}

std::optional<cudaError_t> project_bf16_head_wide(const __nv_bfloat16* weight, int out_width,
                                                  int in_width, const Bf16HeadRow* rows, int count,
                                                  __nv_bfloat16* packed, cudaStream_t stream) {
    if (count < 2 || count > bf16_head_wide_rows)
        return std::nullopt;
    if (in_width <= 0 || out_width <= 0 || in_width > width_limit || out_width > width_limit ||
        weight == nullptr || packed == nullptr || rows == nullptr)
        return cudaErrorInvalidValue;
    if (!decode_proj::aligned16(weight) || !decode_proj::aligned16(packed) ||
        in_width % width_quantum != 0)
        return std::nullopt;
    __nv_bfloat16* outputs[bf16_head_wide_rows];
    const auto status =
        pack_head_rows<bf16_head_wide_rows>(rows, count, packed, in_width, outputs, stream);
    if (status != cudaSuccess)
        return status;
    return decode_proj::scatter_bf16_head(weight, packed, out_width, in_width, count, outputs,
                                          stream);
}
}
