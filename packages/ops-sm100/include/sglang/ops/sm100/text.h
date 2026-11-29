#pragma once

#include "sglang/ops/sm100/text_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100TextV1 SglangOpsSm100TextV1;
#endif

struct SglangOpsSm100TextV1 {
    uint32_t struct_size;
    int32_t (*text_fp8_group_count)(const SglangOpsSm100ContextV1* context, int32_t width);
    int32_t (*text_argmax_scratch_count)(const SglangOpsSm100ContextV1* context,
                                         int32_t vocab_size);
    int32_t (*text_bf16_gemv)(const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100Bf16* weight, const SglangOpsSm100Bf16* input,
                              int32_t out_width, int32_t in_width, SglangOpsSm100Bf16* output,
                              void* stream);
    int32_t (*text_bf16_gemv_rows)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Bf16* weight,
                                   const SglangOpsSm100Bf16* input, int32_t out_width,
                                   int32_t in_width, int32_t rows, SglangOpsSm100Bf16* output,
                                   void* stream);
    int32_t (*text_bf16_seed_fc)(const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100Bf16* weight, const SglangOpsSm100Bf16* input,
                                 int32_t out_width, int32_t in_width, int32_t rows,
                                 SglangOpsSm100Bf16* output, void* stream);
    int32_t (*text_bf16_gemm)(const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100Bf16* weight, int32_t out_width, int32_t in_width,
                              const SglangOpsSm100TextBf16ProjectionV1* projections, int32_t count,
                              void* stream);
    int32_t (*text_quantize_fp8_single)(const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100Bf16* input, int32_t width,
                                        const SglangOpsSm100TextFp8ActivationV1* output,
                                        void* stream);
    int32_t (*text_quantize_fp8_batched)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100TextFp8QuantizeRowV1* rows,
                                         int32_t count, int32_t width, void* stream);
    int32_t (*text_quantize_fp8_rows)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100Bf16* input, int32_t width, int32_t rows,
                                      const SglangOpsSm100TextFp8ActivationV1* output,
                                      void* stream);
    int32_t (*text_fp8_gemv)(const SglangOpsSm100ContextV1* context, const uint8_t* weight,
                             const SglangOpsSm100Bf16* weight_scales,
                             const SglangOpsSm100TextFp8ActivationViewV1* input, int32_t out_width,
                             int32_t in_width, SglangOpsSm100Bf16* output, void* stream);
    int32_t (*text_fp8_gemm)(const SglangOpsSm100ContextV1* context, const uint8_t* weight,
                             const SglangOpsSm100Bf16* weight_scales, int32_t out_width,
                             int32_t in_width, const SglangOpsSm100TextFp8ProjectionV1* projections,
                             int32_t count, void* stream);
    int32_t (*text_fp8_gemv_rows)(const SglangOpsSm100ContextV1* context, const uint8_t* weight,
                                  const SglangOpsSm100Bf16* weight_scales,
                                  const SglangOpsSm100TextFp8ActivationViewV1* input,
                                  int32_t out_width, int32_t in_width, int32_t rows,
                                  SglangOpsSm100Bf16* output, void* stream);
    int32_t (*text_fp8_decode_rows)(const SglangOpsSm100ContextV1* context, const uint8_t* weight,
                                    const SglangOpsSm100Bf16* weight_scales,
                                    const SglangOpsSm100TextFp8ActivationViewV1* input,
                                    int32_t out_width, int32_t in_width, int32_t rows,
                                    SglangOpsSm100Bf16* output, void* stream);
    int32_t (*text_fp8_decode_rows_fused)(const SglangOpsSm100ContextV1* context,
                                          const SglangOpsSm100TextFp8DecodeTargetV1* targets,
                                          int32_t count,
                                          const SglangOpsSm100TextFp8ActivationViewV1* input,
                                          int32_t in_width, int32_t rows, void* stream);
    int32_t (*text_bf16_decode_rows)(const SglangOpsSm100ContextV1* context,
                                     const SglangOpsSm100Bf16* weight,
                                     const SglangOpsSm100Bf16* input, int32_t out_width,
                                     int32_t in_width, int32_t rows, SglangOpsSm100Bf16* output,
                                     void* stream);
    int32_t (*text_bf16_decode_gates)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100Bf16* weight_b,
                                      const SglangOpsSm100Bf16* weight_a,
                                      const SglangOpsSm100Bf16* input, int32_t rows,
                                      SglangOpsSm100Bf16* output_b, SglangOpsSm100Bf16* output_a,
                                      void* stream);
    int32_t (*text_rms_norm)(const SglangOpsSm100ContextV1* context,
                             const SglangOpsSm100Bf16* branch, const SglangOpsSm100Bf16* residual,
                             const SglangOpsSm100Bf16* weight, int32_t width,
                             SglangOpsSm100Bf16* output, SglangOpsSm100Bf16* residual_output,
                             void* stream);
    int32_t (*text_final_rms_bound)(const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100Bf16* branch,
                                    const SglangOpsSm100Bf16* residual,
                                    const SglangOpsSm100Bf16* weight, SglangOpsSm100Bf16* output,
                                    const SglangOpsSm100TextModelStateRowV1* device_state,
                                    void* stream);
    int32_t (*text_rms_norm_rows)(const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100Bf16* branch,
                                  const SglangOpsSm100Bf16* residual,
                                  const SglangOpsSm100Bf16* weight, int32_t width, int32_t rows,
                                  SglangOpsSm100Bf16* output, SglangOpsSm100Bf16* residual_output,
                                  void* stream);
    int32_t (*text_rms_norm_pair_rows)(const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100Bf16* first,
                                       const SglangOpsSm100Bf16* second,
                                       const SglangOpsSm100Bf16* first_weight,
                                       const SglangOpsSm100Bf16* second_weight, int32_t width,
                                       int32_t rows, SglangOpsSm100Bf16* output, void* stream);
    int32_t (*text_swiglu)(const SglangOpsSm100ContextV1* context, const SglangOpsSm100Bf16* gate,
                           const SglangOpsSm100Bf16* up, int32_t width, SglangOpsSm100Bf16* output,
                           void* stream);
    int32_t (*text_argmax_bf16)(const SglangOpsSm100ContextV1* context,
                                const SglangOpsSm100Bf16* logits, int32_t vocab_size,
                                SglangOpsSm100LogitCandidateV1* scratch,
                                SglangOpsSm100LogitCandidateV1* output, void* stream);
    int32_t (*text_argmax_fp32)(const SglangOpsSm100ContextV1* context, const float* logits,
                                int32_t vocab_size, SglangOpsSm100LogitCandidateV1* scratch,
                                SglangOpsSm100LogitCandidateV1* output, void* stream);
    int32_t (*text_argmax_finite)(const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100Bf16* logits, int32_t vocab_size,
                                  SglangOpsSm100LogitCandidateV1* scratch,
                                  SglangOpsSm100LogitCandidateV1* output, void* stream);
};
