#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/prefill_fp8.h"

namespace sglang {
namespace {

int32_t submit_try_text_fp8_gemm_sm100_plain(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const uint8_t* weight,
    const SglangOpsSm100Bf16* weight_scales, const SglangOpsSm100TextFp8ActivationViewV1* input,
    int32_t rows, int32_t out_width, int32_t in_width, SglangOpsSm100Bf16* output, void* stream) {
    const auto result =
        try_text_fp8_gemm_sm100(weight, weight_scales, *input, rows, out_width, in_width, output,
                                static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_text_fp8_gemm_sm100_staged(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const uint8_t* weight,
    const SglangOpsSm100Bf16* weight_scales, const SglangOpsSm100TextFp8ActivationViewV1* input,
    int32_t rows, int32_t out_width, int32_t in_width, SglangOpsSm100Bf16* output, void* stream,
    int32_t allow_large_rows, int32_t grouped_projection) {
    const auto result = try_text_fp8_gemm_sm100(weight, weight_scales, *input, rows, out_width,
                                                in_width, output, static_cast<cudaStream_t>(stream),
                                                allow_large_rows != 0, grouped_projection != 0);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_prefill_scaled_sm100([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100TextFp8ActivationViewV1* input,
                                        const uint8_t* weight,
                                        const SglangOpsSm100Bf16* weight_scales,
                                        const SglangOpsSm100PrefillScaledShapeV1* shape,
                                        SglangOpsSm100Bf16* output,
                                        SglangOpsSm100Bf16* gate_scratch,
                                        SglangOpsSm100Bf16* up_scratch, void* stream) {
    const auto result =
        try_prefill_scaled_sm100(*input, weight, weight_scales, *shape, output, gate_scratch,
                                 up_scratch, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_prefill_fp8_packed_sm100([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100TextFp8ActivationViewV1* input,
                                            int32_t rows, int32_t in_width,
                                            const SglangOpsSm100PrefillFp8ProjectionV1* projections,
                                            uint64_t count, void* stream,
                                            int32_t grouped_projection) {
    const auto result =
        try_prefill_fp8_packed_sm100(*input, rows, in_width, projections, count,
                                     static_cast<cudaStream_t>(stream), grouped_projection != 0);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100Fp8V1 fp8_table{
    .struct_size = sizeof(SglangOpsSm100Fp8V1),
    .try_text_fp8_gemm_sm100_plain = sglang::submit_try_text_fp8_gemm_sm100_plain,
    .try_text_fp8_gemm_sm100_staged = sglang::submit_try_text_fp8_gemm_sm100_staged,
    .try_prefill_scaled_sm100 = sglang::submit_try_prefill_scaled_sm100,
    .try_prefill_fp8_packed_sm100 = sglang::submit_try_prefill_fp8_packed_sm100,
};

}
