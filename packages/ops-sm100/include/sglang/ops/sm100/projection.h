#pragma once

#include "sglang/ops/sm100/text_records.h"
#include "sglang/ops/sm100/tensor_map.h"

struct SglangOpsSm100TensorEncoderV1;

#ifndef __cplusplus
typedef struct SglangOpsSm100ProjectionV1 SglangOpsSm100ProjectionV1;
typedef struct SglangOpsSm100Bf16HeadRowV1 SglangOpsSm100Bf16HeadRowV1;
typedef struct SglangOpsSm100TargetFp8GateActivationsV1 SglangOpsSm100TargetFp8GateActivationsV1;
typedef struct SglangOpsSm100Fp8DecodeInputProducerV1 SglangOpsSm100Fp8DecodeInputProducerV1;
#endif

#ifndef __cplusplus
typedef struct SglangOpsSm100LaunchTargetV1 SglangOpsSm100LaunchTargetV1;
#endif

struct SglangOpsSm100LaunchTargetV1 {
    int32_t device;
    int32_t sm_count;
    const struct SglangOpsSm100TensorEncoderV1* encoder;
};

#ifndef __cplusplus
typedef struct SglangOpsSm100TensorMapShapeV1 SglangOpsSm100TensorMapShapeV1;
#endif

struct SglangOpsSm100TensorMapShapeV1 {
    int32_t element_type;
    int32_t element_bytes;
    int32_t rows;
    int32_t width;
    int32_t box_rows;
};

struct SglangOpsSm100Bf16HeadRowV1 {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100Bf16* output;
};

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_TARGET_FP8_GATE_ROWS_V1 = 10;
#else
enum { SGLANG_OPS_SM100_TARGET_FP8_GATE_ROWS_V1 = 10 };
#endif

struct SglangOpsSm100TargetFp8GateActivationsV1 {
    const SglangOpsSm100TextFp8ActivationV1* input;
    const SglangOpsSm100TextFp8ActivationV1* quantized;
};

struct SglangOpsSm100Fp8DecodeInputProducerV1 {
    const void* context;
    int32_t (*launch)(const void* context, int32_t prefetch_weights);
};

struct SglangOpsSm100ProjectionV1 {
    uint32_t struct_size;
    int32_t (*target_fp8_wide_rows)(const SglangOpsSm100ContextV1* context, int32_t count);
    int32_t (*try_target_fp8_tc)(const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100TextFp8DecodeTargetV1* targets,
                                 int32_t target_count, int32_t in_width,
                                 const SglangOpsSm100TextFp8ProjectionV1* rows, int32_t count,
                                 SglangOpsSm100Bf16* scratch, void* stream);
    int32_t (*try_target_fp8_gate_up)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100TextFp8DecodeTargetV1 (*targets)[2],
                                      int32_t in_width,
                                      const SglangOpsSm100TargetFp8GateActivationsV1* activations,
                                      void* stream);
    int32_t (*project_bf16_head_wide)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100Bf16* weight, int32_t out_width,
                                      int32_t in_width, const SglangOpsSm100Bf16HeadRowV1* rows,
                                      int32_t count, SglangOpsSm100Bf16* packed, void* stream);
    int32_t (*project_bf16_head)(const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100Bf16* weight, int32_t out_width,
                                 int32_t in_width, const SglangOpsSm100Bf16HeadRowV1* rows,
                                 int32_t count, SglangOpsSm100Bf16* packed,
                                 SglangOpsSm100Bf16* packed_logits, void* stream);
    int32_t (*try_text_fp8_decode_sm100)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100TextFp8DecodeTargetV1* targets,
                                         int32_t count,
                                         const SglangOpsSm100TextFp8ActivationViewV1* input,
                                         int32_t in_width, int32_t rows, void* stream,
                                         const SglangOpsSm100Fp8DecodeInputProducerV1* producer);
    int32_t (*try_text_fp8_decode_sm100_rows)(const SglangOpsSm100ContextV1* context,
                                              const SglangOpsSm100TextFp8DecodeTargetV1* targets,
                                              int32_t target_count, const uint8_t* packed_values,
                                              int32_t in_width,
                                              const SglangOpsSm100TextFp8ProjectionV1* rows,
                                              int32_t count, void* stream);
    int32_t (*try_text_bf16_decode_sm100)(const SglangOpsSm100ContextV1* context,
                                          const SglangOpsSm100Bf16* weight,
                                          const SglangOpsSm100Bf16* input, int32_t out_width,
                                          int32_t in_width, int32_t rows,
                                          SglangOpsSm100Bf16* output, void* stream);
    int32_t (*try_text_bf16_decode_gates)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Bf16* weight_b,
        const SglangOpsSm100Bf16* weight_a, const SglangOpsSm100Bf16* input, int32_t rows,
        SglangOpsSm100Bf16* output_b, SglangOpsSm100Bf16* output_a, int32_t channels, void* stream);
    int32_t (*prepare_launch)(const SglangOpsSm100ContextV1* context, void* stream,
                              SglangOpsSm100LaunchTargetV1* target);
    int32_t (*aligned16)(const SglangOpsSm100ContextV1* context, const void* pointer);
    int32_t (*prepare_bf16_single_split)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100LaunchTargetV1* target,
                                         int32_t row_blocks, int32_t chunks);
    int32_t (*encode_map)(const SglangOpsSm100ContextV1* context,
                          const SglangOpsSm100LaunchTargetV1* target, SglangOpsSm100TensorMap* map,
                          const void* data, SglangOpsSm100TensorMapShapeV1 shape);
};
