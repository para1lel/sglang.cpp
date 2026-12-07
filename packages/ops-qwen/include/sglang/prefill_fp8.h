#pragma once
#include "sglang/ops/sm100/fp8_records.h"
#include "sglang/text_ops.h"
#include <initializer_list>
#include <optional>
namespace sglang {
inline constexpr int serial_prefill_max_rows = 2048;
inline constexpr int grouped_prefill_max_rows = 4096;
std::optional<cudaError_t> try_text_fp8_gemm_sm100(const std::uint8_t* weight,
                                                   const __nv_bfloat16* ws,
                                                   TextFp8ActivationView input, int rows,
                                                   int out_width, int in_width,
                                                   __nv_bfloat16* output, cudaStream_t stream);
std::optional<cudaError_t> try_text_fp8_gemm_sm100(const std::uint8_t* weight,
                                                   const __nv_bfloat16* ws,
                                                   TextFp8ActivationView input, int rows,
                                                   int out_width, int in_width,
                                                   __nv_bfloat16* output, cudaStream_t stream,
                                                   bool allow_large_rows, bool grp = false);
using PrefillScaledShape = SglangOpsSm100PrefillScaledShapeV1;
std::optional<cudaError_t> try_prefill_scaled_sm100(TextFp8ActivationView input,
                                                    const std::uint8_t* wt, const __nv_bfloat16* ws,
                                                    PrefillScaledShape shape, __nv_bfloat16* output,
                                                    __nv_bfloat16* gs, __nv_bfloat16* us,
                                                    cudaStream_t stream);
using PrefillFp8Projection = SglangOpsSm100PrefillFp8ProjectionV1;
std::optional<cudaError_t>
try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows, int in_width,
                             std::initializer_list<PrefillFp8Projection> ps, cudaStream_t stream,
                             bool grp = false);
std::optional<cudaError_t> try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows,
                                                        int in_width,
                                                        const PrefillFp8Projection* ps,
                                                        std::size_t cnt, cudaStream_t stream,
                                                        bool grp);
}
