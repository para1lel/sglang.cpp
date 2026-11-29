#pragma once

#include "sglang/ops/sm100/fp8_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100Fp8V1 SglangOpsSm100Fp8V1;
#endif

struct SglangOpsSm100Fp8V1 {
    uint32_t struct_size;
    int32_t (*try_text_fp8_gemm_sm100_plain)(const SglangOpsSm100ContextV1* context,
                                             const uint8_t* weight,
                                             const SglangOpsSm100Bf16* weight_scales,
                                             const SglangOpsSm100TextFp8ActivationViewV1* input,
                                             int32_t rows, int32_t out_width, int32_t in_width,
                                             SglangOpsSm100Bf16* output, void* stream);
    int32_t (*try_text_fp8_gemm_sm100_staged)(const SglangOpsSm100ContextV1* context,
                                              const uint8_t* weight,
                                              const SglangOpsSm100Bf16* weight_scales,
                                              const SglangOpsSm100TextFp8ActivationViewV1* input,
                                              int32_t rows, int32_t out_width, int32_t in_width,
                                              SglangOpsSm100Bf16* output, void* stream,
                                              int32_t allow_large_rows, int32_t grouped_projection);
    int32_t (*try_prefill_scaled_sm100)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100TextFp8ActivationViewV1* input,
        const uint8_t* weight, const SglangOpsSm100Bf16* weight_scales,
        const SglangOpsSm100PrefillScaledShapeV1* shape, SglangOpsSm100Bf16* output,
        SglangOpsSm100Bf16* gate_scratch, SglangOpsSm100Bf16* up_scratch, void* stream);
    int32_t (*try_prefill_fp8_packed_sm100)(const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100TextFp8ActivationViewV1* input,
                                            int32_t rows, int32_t in_width,
                                            const SglangOpsSm100PrefillFp8ProjectionV1* projections,
                                            uint64_t count, void* stream,
                                            int32_t grouped_projection);
};
