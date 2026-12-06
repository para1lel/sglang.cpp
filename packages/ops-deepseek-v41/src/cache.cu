#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;

__device__ uint8_t rounded_e8m0(float value) {
    return (__float_as_uint(value) + 0x007fffffU) >> 23;
}

__device__ float decode_e4m3(uint8_t bits) {
    __nv_fp8_e4m3 value{};
    value.__x = bits;
    return static_cast<float>(value);
}

template <CacheFormat format>
__device__ void pack_value(uint8_t* values, int32_t column, uint8_t* scales, float value) {
    constexpr bool fp8 = format == CacheFormat::swa_mxfp8;
    constexpr bool nvfp4 = format == CacheFormat::global_nvfp4;
    constexpr int32_t group = nvfp4 ? 16 : 32;
    float maximum = fabsf(value);
    for (int32_t offset = group / 2; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, offset));
    }
    uint8_t scale_bits = 0;
    float scale = NAN;
    if constexpr (nvfp4) {
        const float bounded = fminf(fmaxf(maximum * (1.0F / 6.0F), 0x1p-9F), 448.0F);
        scale_bits = __nv_fp8_e4m3(bounded).__x;
        scale = decode_e4m3(scale_bits);
    } else {
        constexpr float floor = fp8 ? 1.e-4F : 6.0F * 0x1p-126F;
        constexpr float inverse_maximum = fp8 ? (1.0F / 448.0F) : (1.0F / 6.0F);
        scale_bits = rounded_e8m0(fmaxf(maximum, floor) * inverse_maximum);
        scale = __uint_as_float(static_cast<uint32_t>(scale_bits) << 23);
    }
    if (column % group == 0) {
        scales[column / group] = scale_bits;
    }
    if constexpr (fp8) {
        values[column] = __nv_fp8_e4m3(value / scale).__x;
    } else {
        const float scaled = nvfp4 ? __fdiv_rn(value, scale) : value / scale;
        const uint8_t code = __nv_cvt_float_to_fp4(scaled, __NV_E2M1, cudaRoundNearest);
        const uint32_t other = __shfl_xor_sync(0xffffffffU, static_cast<uint32_t>(code), 1);
        if (column % 2 == 0) {
            values[column / 2] = code | (other << 4);
        }
    }
}

template <CacheFormat format, bool paged = false>
__global__ void pack_kernel(const __nv_bfloat16* input, const int64_t* slots, uint8_t* output) {
    constexpr int32_t width = format == CacheFormat::index_mxfp4 ? index_width : head_width;
    constexpr int32_t group = format == CacheFormat::global_nvfp4 ? 16 : 32;
    constexpr int32_t values_bytes = format == CacheFormat::swa_mxfp8 ? width : width / 2;
    constexpr int32_t bytes = values_bytes + (width / group);
    const int64_t row = blockIdx.x;
    const int64_t slot = slots != nullptr ? slots[row] : row;
    if (slot >= 0) {
        const auto column = static_cast<int32_t>(threadIdx.x);
        const float value = __bfloat162float(input[(row * width) + column]);
        auto* values = output + (slot * bytes);
        auto* scales = values + values_bytes;
        if constexpr (paged) {
            static_assert(format == CacheFormat::index_mxfp4);
            const auto relative = slot % index_subpage_rows;
            auto* subpage = output + ((slot - relative) * bytes);
            values = subpage + (relative * values_bytes);
            constexpr int64_t subpage_values_bytes = index_subpage_rows * int64_t{values_bytes};
            scales = subpage + subpage_values_bytes + (relative * (width / group));
        }
        pack_value<format>(values, column, scales, value);
    }
}

struct GlobalCacheInput {
    const __nv_bfloat16* normalized;
    const float* frequencies;
    const int32_t* positions;
    const int64_t* slots;
};

__global__ void pack_global_kernel(GlobalCacheInput input, uint8_t* output) {
    constexpr int32_t rotary_first = head_width - 64;
    const int64_t row = blockIdx.x;
    const int64_t slot = input.slots != nullptr ? input.slots[row] : row;
    if (slot < 0) {
        return;
    }
    const auto column = static_cast<int32_t>(threadIdx.x);
    const float value = __bfloat162float(input.normalized[(row * head_width) + column]);
    float rotated = value;
    if (column >= rotary_first) {
        const int32_t pair = (column - rotary_first) / 2;
        const float angle = static_cast<float>(input.positions[row]) * input.frequencies[pair];
        const float other = __shfl_xor_sync(0xffffffffU, value, 1);
        float sine = NAN;
        float cosine = NAN;
        sincosf(angle, &sine, &cosine);
        rotated = (value * cosine) + (other * (column % 2 == 0 ? -sine : sine));
    }
    auto* record = output + (slot * global_row_bytes);
    pack_value<CacheFormat::global_nvfp4>(record, column, record + (head_width / 2), rotated);
}

__global__ void copy_rows_kernel(const uint32_t* source, const int32_t* source_rows,
                                 const int64_t* destination_rows, uint32_t* destination,
                                 int32_t row_words) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const int32_t src = source_rows != nullptr ? source_rows[row] : row;
    const int64_t dst = destination_rows != nullptr ? destination_rows[row] : row;
    if (src >= 0 && dst >= 0) {
        for (auto word = static_cast<int32_t>(threadIdx.x); word < row_words; word += threads) {
            destination[(dst * row_words) + word] =
                source[(static_cast<int64_t>(src) * row_words) + word];
        }
    }
}

__device__ const float* pair_left(const float* rows, const float* saved, int32_t left) {
    return left >= 0 ? rows + (static_cast<int64_t>(left) * head_width)
                     : saved + ((-static_cast<int64_t>(left) - 1) * head_width);
}

struct CompressorInput {
    const float* projected;
    const float* gates;
    const float* saved;
    const float* saved_gates;
};

__global__ void compress_kernel(CompressorInput input, const PairEmission* emissions,
                                const __nv_bfloat16* norm, __nv_bfloat16* latent, float epsilon) {
    __shared__ float sums[threads / 32];
    const PairEmission emission = emissions[blockIdx.x];
    if (emission.right < 0) {
        return;
    }
    const float* left = pair_left(input.projected, input.saved, emission.left);
    const float* left_gates = pair_left(input.gates, input.saved_gates, emission.left);
    const float* right = input.projected + (static_cast<int64_t>(emission.right) * head_width);
    const float* right_gates = input.gates + (static_cast<int64_t>(emission.right) * head_width);
    float pooled[head_width / threads];
    float sum = 0.0F;
    for (int32_t i = 0; i < head_width / threads; ++i) {
        const int32_t c = (i * threads) + static_cast<int32_t>(threadIdx.x);
        const float maximum = fmaxf(left_gates[c], right_gates[c]);
        const float a = __expf(left_gates[c] - maximum);
        const float b = __expf(right_gates[c] - maximum);
        const float reciprocal = __fdividef(1.0F, a + b);
        pooled[i] =
            __fadd_rn(__fmul_rn(a * reciprocal, left[c]), __fmul_rn(b * reciprocal, right[c]));
        sum = __fadd_rn(sum, __fmul_rn(pooled[i], pooled[i]));
    }
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
    for (int32_t delta = 16; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffU, sum, delta);
    }
    if (lane == 0) {
        sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = lane < threads / 32 ? sums[lane] : 0.0F;
        for (int32_t delta = 16; delta > 0; delta /= 2) {
            sum += __shfl_down_sync(0xffffffffU, sum, delta);
        }
        if (lane == 0) {
            sums[0] = rsqrtf((sum / static_cast<float>(head_width)) + epsilon);
        }
    }
    __syncthreads();
    for (int32_t i = 0; i < head_width / threads; ++i) {
        const int32_t c = (i * threads) + static_cast<int32_t>(threadIdx.x);
        const float w = norm != nullptr ? __bfloat162float(norm[c]) : 1.0F;
        latent[(static_cast<int64_t>(blockIdx.x) * head_width) + c] =
            __float2bfloat16(pooled[i] * sums[0] * w);
    }
}

}

cudaError_t pack(const void* input, const int64_t* slots, uint8_t* output, int32_t rows,
                 CacheFormat format, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || input == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    const auto* values = static_cast<const __nv_bfloat16*>(input);
    switch (format) {
    case CacheFormat::swa_mxfp8:
        pack_kernel<CacheFormat::swa_mxfp8><<<rows, head_width, 0, stream>>>(values, slots, output);
        break;
    case CacheFormat::global_nvfp4:
        pack_kernel<CacheFormat::global_nvfp4>
            <<<rows, head_width, 0, stream>>>(values, slots, output);
        break;
    case CacheFormat::index_mxfp4:
        pack_kernel<CacheFormat::index_mxfp4>
            <<<rows, index_width, 0, stream>>>(values, slots, output);
        break;
    case CacheFormat::index_mxfp4_page64:
        pack_kernel<CacheFormat::index_mxfp4, true>
            <<<rows, index_width, 0, stream>>>(values, slots, output);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t pack_global_nvfp4(const void* normalized, const float* frequencies,
                              const int32_t* positions, const int64_t* slots, uint8_t* output,
                              int32_t rows, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || normalized == nullptr || frequencies == nullptr || positions == nullptr ||
        output == nullptr) {
        return cudaErrorInvalidValue;
    }
    pack_global_kernel<<<rows, head_width, 0, stream>>>(
        GlobalCacheInput{
            .normalized = static_cast<const __nv_bfloat16*>(normalized),
            .frequencies = frequencies,
            .positions = positions,
            .slots = slots,
        },
        output);
    return cudaGetLastError();
}

cudaError_t copy_cache_rows(const void* source, const int32_t* source_rows,
                            const int64_t* destination_rows, void* destination, int32_t rows,
                            int32_t row_bytes, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || source == nullptr || destination == nullptr || row_bytes <= 0 ||
        row_bytes % sizeof(uint32_t) != 0 ||
        (reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination)) % 4 != 0) {
        return cudaErrorInvalidValue;
    }
    copy_rows_kernel<<<rows, threads, 0, stream>>>(
        static_cast<const uint32_t*>(source), source_rows, destination_rows,
        static_cast<uint32_t*>(destination), row_bytes / static_cast<int32_t>(sizeof(uint32_t)));
    return cudaGetLastError();
}

cudaError_t commit_swa(const uint8_t* chunk, const int32_t* chunk_rows, const int64_t* ring_slots,
                       uint8_t* ring, int32_t rows, cudaStream_t stream) {
    return copy_cache_rows(chunk, chunk_rows, ring_slots, ring, rows, swa_row_bytes, stream);
}

cudaError_t compress_pairs(const float* projected, const float* gates, const float* saved,
                           const float* saved_gates, const PairEmission* emissions,
                           const void* norm, void* latent, int32_t rows, float epsilon,
                           cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || projected == nullptr || gates == nullptr || emissions == nullptr ||
        latent == nullptr || !(epsilon > 0.0F) ||
        ((saved == nullptr) != (saved_gates == nullptr))) {
        return cudaErrorInvalidValue;
    }
    compress_kernel<<<rows, threads, 0, stream>>>(
        CompressorInput{
            .projected = projected,
            .gates = gates,
            .saved = saved,
            .saved_gates = saved_gates,
        },
        emissions, static_cast<const __nv_bfloat16*>(norm), static_cast<__nv_bfloat16*>(latent),
        epsilon);
    return cudaGetLastError();
}

}
