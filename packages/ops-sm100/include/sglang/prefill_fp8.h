#pragma once

#include "sglang/ops/sm100/fp8_records.h"
#include "sglang/text_ops.h"

#include <initializer_list>
#include <optional>

namespace sglang {

inline constexpr int serial_prefill_max_rows = 2048;
inline constexpr int grouped_prefill_max_rows = 4096;

std::optional<cudaError_t> try_text_fp8_gemm_sm100(const std::uint8_t* weight,
                                                   const __nv_bfloat16* weight_scales,
                                                   TextFp8ActivationView input, int rows,
                                                   int out_width, int in_width,
                                                   __nv_bfloat16* output, cudaStream_t stream);

std::optional<cudaError_t>
try_text_fp8_gemm_sm100(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                        TextFp8ActivationView input, int rows, int out_width, int in_width,
                        __nv_bfloat16* output, cudaStream_t stream, bool allow_large_rows,
                        bool grouped_projection = false);

using PrefillScaledShape = SglangOpsSm100PrefillScaledShapeV1;

std::optional<cudaError_t> try_prefill_scaled_sm100(TextFp8ActivationView input,
                                                    const std::uint8_t* weight,
                                                    const __nv_bfloat16* weight_scales,
                                                    PrefillScaledShape shape, __nv_bfloat16* output,
                                                    __nv_bfloat16* gate_scratch,
                                                    __nv_bfloat16* up_scratch, cudaStream_t stream);

using PrefillFp8Projection = SglangOpsSm100PrefillFp8ProjectionV1;

std::optional<cudaError_t>
try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows, int in_width,
                             std::initializer_list<PrefillFp8Projection> projections,
                             cudaStream_t stream, bool grouped_projection = false);

std::optional<cudaError_t> try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows,
                                                        int in_width,
                                                        const PrefillFp8Projection* projections,
                                                        std::size_t count, cudaStream_t stream,
                                                        bool grouped_projection);

}
