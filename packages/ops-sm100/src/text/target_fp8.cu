#include "sglang/text/target_fp8.h"

#include "sglang/text/decode_proj.h"

#include <cuda_runtime.h>

namespace sglang {
namespace {

constexpr int group_size = text_fp8_group_size;

struct Operands {
    const std::uint8_t* values[text_target_fp8_max_rows];
};

__global__ void pack_input(Operands operands, std::uint8_t* packed, int width) {
    const int row = static_cast<int>(blockIdx.y);
    const int element = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (element < width / 16) {
        reinterpret_cast<uint4*>(packed)[(row * (width / 16)) + element] =
            reinterpret_cast<const uint4*>(operands.values[row])[element];
    }
}

bool supported_projections(const TextFp8DecodeTarget& target, const TextFp8Projection* inputs,
                           const TextFp8Projection* projections, int count) {
    if (target.weight == nullptr || target.weight_scales == nullptr ||
        target.out_width < group_size || target.out_width % group_size != 0 ||
        !decode_proj::aligned16(target.weight)) {
        return false;
    }
    for (int row = 0; row < count; ++row) {
        if (projections[row].output == nullptr ||
            projections[row].input.values != inputs[row].input.values ||
            projections[row].input.scales != inputs[row].input.scales) {
            return false;
        }
    }
    return true;
}

}

std::optional<cudaError_t> try_target_fp8_tc(const TextFp8DecodeTarget* targets, int target_count,
                                             int in_width, const TextFp8Projection* rows, int count,
                                             __nv_bfloat16* scratch, cudaStream_t stream) {
    if ((rows == nullptr) || (targets == nullptr) || target_count < 1 ||
        target_count > text_decode_max_targets || in_width < group_size ||
        ((in_width % group_size) != 0) || count < 1 ||
        (count > text_target_fp8_max_rows && !target_fp8_wide_rows(count))) {
        return std::nullopt;
    }
    for (int index = 0; index < target_count; ++index) {
        if (!supported_projections(targets[index], rows, rows + (std::ptrdiff_t{index} * count),
                                   count)) {
            return std::nullopt;
        }
    }
    if (count == 1) {
        return try_text_fp8_decode_sm100(targets, target_count, rows[0].input, in_width, 1, stream);
    }
    if ((scratch == nullptr) || !decode_proj::aligned16(scratch)) {
        return std::nullopt;
    }
    Operands operands{};
    auto* packed_input = reinterpret_cast<std::uint8_t*>(scratch);
    bool already_packed = true;
    for (int row = 0; row < count; ++row) {
        if ((rows[row].input.values == nullptr) ||
            !decode_proj::aligned16(rows[row].input.values) ||
            (rows[row].input.scales == nullptr)) {
            return std::nullopt;
        }
        if (row < text_target_fp8_max_rows) {
            operands.values[row] = rows[row].input.values;
        }
        already_packed &= rows[row].input.values == packed_input + (std::ptrdiff_t{row} * in_width);
    }
    if (!already_packed && count > text_target_fp8_max_rows) {
        return std::nullopt;
    }
    if (!already_packed) {
        constexpr int threads = 128;
        pack_input<<<dim3(((in_width / 16) + threads - 1) / threads, count), threads, 0, stream>>>(
            operands, packed_input, in_width);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) {
            return status;
        }
    }
    return try_text_fp8_decode_sm100_rows(targets, target_count, packed_input, in_width, rows,
                                          count, stream);
}

}
