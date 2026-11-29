#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/text_ops.h"

namespace sglang {
namespace {

int32_t submit_text_fp8_group_count([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    int32_t width) {
    return text_fp8_group_count(width);
}

int32_t submit_text_argmax_scratch_count([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         int32_t vocab_size) {
    return text_argmax_scratch_count(vocab_size);
}

int32_t submit_text_bf16_gemv([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100Bf16* weight, const SglangOpsSm100Bf16* input,
                              int32_t out_width, int32_t in_width, SglangOpsSm100Bf16* output,
                              void* stream) {
    return text_bf16_gemv(weight, input, out_width, in_width, output,
                          static_cast<cudaStream_t>(stream));
}

int32_t submit_text_bf16_gemv_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Bf16* weight,
                                   const SglangOpsSm100Bf16* input, int32_t out_width,
                                   int32_t in_width, int32_t rows, SglangOpsSm100Bf16* output,
                                   void* stream) {
    return text_bf16_gemv_rows(weight, input, out_width, in_width, rows, output,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_text_bf16_seed_fc([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100Bf16* weight, const SglangOpsSm100Bf16* input,
                                 int32_t out_width, int32_t in_width, int32_t rows,
                                 SglangOpsSm100Bf16* output, void* stream) {
    return text_bf16_seed_fc(weight, input, out_width, in_width, rows, output,
                             static_cast<cudaStream_t>(stream));
}

int32_t submit_text_bf16_gemm([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100Bf16* weight, int32_t out_width, int32_t in_width,
                              const SglangOpsSm100TextBf16ProjectionV1* projections, int32_t count,
                              void* stream) {
    return text_bf16_gemm(weight, out_width, in_width, projections, count,
                          static_cast<cudaStream_t>(stream));
}

int32_t submit_text_quantize_fp8_single([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100Bf16* input, int32_t width,
                                        const SglangOpsSm100TextFp8ActivationV1* output,
                                        void* stream) {
    return text_quantize_fp8(input, width, *output, static_cast<cudaStream_t>(stream));
}

int32_t submit_text_quantize_fp8_batched([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100TextFp8QuantizeRowV1* rows,
                                         int32_t count, int32_t width, void* stream) {
    return text_quantize_fp8(rows, count, width, static_cast<cudaStream_t>(stream));
}

int32_t submit_text_quantize_fp8_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100Bf16* input, int32_t width, int32_t rows,
                                      const SglangOpsSm100TextFp8ActivationV1* output,
                                      void* stream) {
    return text_quantize_fp8_rows(input, width, rows, *output, static_cast<cudaStream_t>(stream));
}

int32_t submit_text_fp8_gemv([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                             const uint8_t* weight, const SglangOpsSm100Bf16* weight_scales,
                             const SglangOpsSm100TextFp8ActivationViewV1* input, int32_t out_width,
                             int32_t in_width, SglangOpsSm100Bf16* output, void* stream) {
    return text_fp8_gemv(weight, weight_scales, *input, out_width, in_width, output,
                         static_cast<cudaStream_t>(stream));
}

int32_t submit_text_fp8_gemm([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                             const uint8_t* weight, const SglangOpsSm100Bf16* weight_scales,
                             int32_t out_width, int32_t in_width,
                             const SglangOpsSm100TextFp8ProjectionV1* projections, int32_t count,
                             void* stream) {
    return text_fp8_gemm(weight, weight_scales, out_width, in_width, projections, count,
                         static_cast<cudaStream_t>(stream));
}

int32_t submit_text_fp8_gemv_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  const uint8_t* weight, const SglangOpsSm100Bf16* weight_scales,
                                  const SglangOpsSm100TextFp8ActivationViewV1* input,
                                  int32_t out_width, int32_t in_width, int32_t rows,
                                  SglangOpsSm100Bf16* output, void* stream) {
    return text_fp8_gemv_rows(weight, weight_scales, *input, out_width, in_width, rows, output,
                              static_cast<cudaStream_t>(stream));
}

int32_t submit_text_fp8_decode_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const uint8_t* weight, const SglangOpsSm100Bf16* weight_scales,
                                    const SglangOpsSm100TextFp8ActivationViewV1* input,
                                    int32_t out_width, int32_t in_width, int32_t rows,
                                    SglangOpsSm100Bf16* output, void* stream) {
    return text_fp8_decode_rows(weight, weight_scales, *input, out_width, in_width, rows, output,
                                static_cast<cudaStream_t>(stream));
}

int32_t submit_text_fp8_decode_rows_fused([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                          const SglangOpsSm100TextFp8DecodeTargetV1* targets,
                                          int32_t count,
                                          const SglangOpsSm100TextFp8ActivationViewV1* input,
                                          int32_t in_width, int32_t rows, void* stream) {
    return text_fp8_decode_rows_fused(targets, count, *input, in_width, rows,
                                      static_cast<cudaStream_t>(stream));
}

int32_t submit_text_bf16_decode_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                     const SglangOpsSm100Bf16* weight,
                                     const SglangOpsSm100Bf16* input, int32_t out_width,
                                     int32_t in_width, int32_t rows, SglangOpsSm100Bf16* output,
                                     void* stream) {
    return text_bf16_decode_rows(weight, input, out_width, in_width, rows, output,
                                 static_cast<cudaStream_t>(stream));
}

int32_t submit_text_bf16_decode_gates([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100Bf16* weight_b,
                                      const SglangOpsSm100Bf16* weight_a,
                                      const SglangOpsSm100Bf16* input, int32_t rows,
                                      SglangOpsSm100Bf16* output_b, SglangOpsSm100Bf16* output_a,
                                      void* stream) {
    return text_bf16_decode_gates(weight_b, weight_a, input, rows, output_b, output_a,
                                  static_cast<cudaStream_t>(stream));
}

int32_t submit_text_rms_norm([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                             const SglangOpsSm100Bf16* branch, const SglangOpsSm100Bf16* residual,
                             const SglangOpsSm100Bf16* weight, int32_t width,
                             SglangOpsSm100Bf16* output, SglangOpsSm100Bf16* residual_output,
                             void* stream) {
    return text_rms_norm(branch, residual, weight, width, output, residual_output,
                         static_cast<cudaStream_t>(stream));
}

int32_t submit_text_final_rms_bound([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100Bf16* branch,
                                    const SglangOpsSm100Bf16* residual,
                                    const SglangOpsSm100Bf16* weight, SglangOpsSm100Bf16* output,
                                    const SglangOpsSm100TextModelStateRowV1* device_state,
                                    void* stream) {
    return text_final_rms_bound(branch, residual, weight, output, device_state,
                                static_cast<cudaStream_t>(stream));
}

int32_t submit_text_rms_norm_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100Bf16* branch,
                                  const SglangOpsSm100Bf16* residual,
                                  const SglangOpsSm100Bf16* weight, int32_t width, int32_t rows,
                                  SglangOpsSm100Bf16* output, SglangOpsSm100Bf16* residual_output,
                                  void* stream) {
    return text_rms_norm_rows(branch, residual, weight, width, rows, output, residual_output,
                              static_cast<cudaStream_t>(stream));
}

int32_t submit_text_rms_norm_pair_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100Bf16* first,
                                       const SglangOpsSm100Bf16* second,
                                       const SglangOpsSm100Bf16* first_weight,
                                       const SglangOpsSm100Bf16* second_weight, int32_t width,
                                       int32_t rows, SglangOpsSm100Bf16* output, void* stream) {
    return text_rms_norm_pair_rows(first, second, first_weight, second_weight, width, rows, output,
                                   static_cast<cudaStream_t>(stream));
}

int32_t submit_text_swiglu([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                           const SglangOpsSm100Bf16* gate, const SglangOpsSm100Bf16* up,
                           int32_t width, SglangOpsSm100Bf16* output, void* stream) {
    return text_swiglu(gate, up, width, output, static_cast<cudaStream_t>(stream));
}

int32_t submit_text_argmax_bf16([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                const SglangOpsSm100Bf16* logits, int32_t vocab_size,
                                SglangOpsSm100LogitCandidateV1* scratch,
                                SglangOpsSm100LogitCandidateV1* output, void* stream) {
    return text_argmax(logits, vocab_size, scratch, output, static_cast<cudaStream_t>(stream));
}

int32_t submit_text_argmax_fp32([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                const float* logits, int32_t vocab_size,
                                SglangOpsSm100LogitCandidateV1* scratch,
                                SglangOpsSm100LogitCandidateV1* output, void* stream) {
    return text_argmax(logits, vocab_size, scratch, output, static_cast<cudaStream_t>(stream));
}

int32_t submit_text_argmax_finite([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100Bf16* logits, int32_t vocab_size,
                                  SglangOpsSm100LogitCandidateV1* scratch,
                                  SglangOpsSm100LogitCandidateV1* output, void* stream) {
    return text_argmax_finite(logits, vocab_size, scratch, output,
                              static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100TextV1 text_table{
    .struct_size = sizeof(SglangOpsSm100TextV1),
    .text_fp8_group_count = sglang::submit_text_fp8_group_count,
    .text_argmax_scratch_count = sglang::submit_text_argmax_scratch_count,
    .text_bf16_gemv = sglang::submit_text_bf16_gemv,
    .text_bf16_gemv_rows = sglang::submit_text_bf16_gemv_rows,
    .text_bf16_seed_fc = sglang::submit_text_bf16_seed_fc,
    .text_bf16_gemm = sglang::submit_text_bf16_gemm,
    .text_quantize_fp8_single = sglang::submit_text_quantize_fp8_single,
    .text_quantize_fp8_batched = sglang::submit_text_quantize_fp8_batched,
    .text_quantize_fp8_rows = sglang::submit_text_quantize_fp8_rows,
    .text_fp8_gemv = sglang::submit_text_fp8_gemv,
    .text_fp8_gemm = sglang::submit_text_fp8_gemm,
    .text_fp8_gemv_rows = sglang::submit_text_fp8_gemv_rows,
    .text_fp8_decode_rows = sglang::submit_text_fp8_decode_rows,
    .text_fp8_decode_rows_fused = sglang::submit_text_fp8_decode_rows_fused,
    .text_bf16_decode_rows = sglang::submit_text_bf16_decode_rows,
    .text_bf16_decode_gates = sglang::submit_text_bf16_decode_gates,
    .text_rms_norm = sglang::submit_text_rms_norm,
    .text_final_rms_bound = sglang::submit_text_final_rms_bound,
    .text_rms_norm_rows = sglang::submit_text_rms_norm_rows,
    .text_rms_norm_pair_rows = sglang::submit_text_rms_norm_pair_rows,
    .text_swiglu = sglang::submit_text_swiglu,
    .text_argmax_bf16 = sglang::submit_text_argmax_bf16,
    .text_argmax_fp32 = sglang::submit_text_argmax_fp32,
    .text_argmax_finite = sglang::submit_text_argmax_finite,
};

}
