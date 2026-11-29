#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text_ops.h"

#include <exception>

namespace sglang {

int text_fp8_group_count(int width) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->text->text_fp8_group_count(ops_sm100::context(), width);
}

int text_argmax_scratch_count(int vocab_size) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->text->text_argmax_scratch_count(ops_sm100::context(), vocab_size);
}

cudaError_t text_bf16_gemv(const __nv_bfloat16* weight, const __nv_bfloat16* input, int out_width,
                           int in_width, __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_bf16_gemv(ops_sm100::context(), weight, input,
                                                              out_width, in_width, output, stream));
}

cudaError_t text_bf16_gemv_rows(const __nv_bfloat16* weight, const __nv_bfloat16* input,
                                int out_width, int in_width, int rows, __nv_bfloat16* output,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_bf16_gemv_rows(
        ops_sm100::context(), weight, input, out_width, in_width, rows, output, stream));
}

cudaError_t text_bf16_seed_fc(const __nv_bfloat16* weight, const __nv_bfloat16* input,
                              int out_width, int in_width, int rows, __nv_bfloat16* output,
                              cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_bf16_seed_fc(
        ops_sm100::context(), weight, input, out_width, in_width, rows, output, stream));
}

cudaError_t text_bf16_gemm(const __nv_bfloat16* weight, int out_width, int in_width,
                           const TextBf16Projection* projections, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_bf16_gemm(
        ops_sm100::context(), weight, out_width, in_width, projections, count, stream));
}

cudaError_t text_quantize_fp8(const __nv_bfloat16* input, int width, TextFp8Activation output,
                              cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->text->text_quantize_fp8_single(ops_sm100::context(), input, width, &output, stream));
}

cudaError_t text_quantize_fp8(const TextFp8QuantizeRow* rows, int count, int width,
                              cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->text->text_quantize_fp8_batched(ops_sm100::context(), rows, count, width, stream));
}

cudaError_t text_quantize_fp8_rows(const __nv_bfloat16* input, int width, int rows,
                                   TextFp8Activation output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_quantize_fp8_rows(
        ops_sm100::context(), input, width, rows, &output, stream));
}

cudaError_t text_fp8_gemv(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                          TextFp8ActivationView input, int out_width, int in_width,
                          __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_fp8_gemv(
        ops_sm100::context(), weight, weight_scales, &input, out_width, in_width, output, stream));
}

cudaError_t text_fp8_gemm(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                          int out_width, int in_width, const TextFp8Projection* projections,
                          int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_fp8_gemm(ops_sm100::context(), weight,
                                                             weight_scales, out_width, in_width,
                                                             projections, count, stream));
}

cudaError_t text_fp8_gemv_rows(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                               TextFp8ActivationView input, int out_width, int in_width, int rows,
                               __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_fp8_gemv_rows(ops_sm100::context(), weight,
                                                                  weight_scales, &input, out_width,
                                                                  in_width, rows, output, stream));
}

cudaError_t text_fp8_decode_rows(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                                 TextFp8ActivationView input, int out_width, int in_width, int rows,
                                 __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->text->text_fp8_decode_rows(ops_sm100::context(), weight, weight_scales, &input,
                                        out_width, in_width, rows, output, stream));
}

cudaError_t text_fp8_decode_rows_fused(const TextFp8DecodeTarget* targets, int count,
                                       TextFp8ActivationView input, int in_width, int rows,
                                       cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_fp8_decode_rows_fused(
        ops_sm100::context(), targets, count, &input, in_width, rows, stream));
}

cudaError_t text_bf16_decode_rows(const __nv_bfloat16* weight, const __nv_bfloat16* input,
                                  int out_width, int in_width, int rows, __nv_bfloat16* output,
                                  cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_bf16_decode_rows(
        ops_sm100::context(), weight, input, out_width, in_width, rows, output, stream));
}

cudaError_t text_bf16_decode_gates(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                   const __nv_bfloat16* input, int rows, __nv_bfloat16* output_b,
                                   __nv_bfloat16* output_a, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_bf16_decode_gates(
        ops_sm100::context(), weight_b, weight_a, input, rows, output_b, output_a, stream));
}

cudaError_t text_rms_norm(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                          const __nv_bfloat16* weight, int width, __nv_bfloat16* output,
                          __nv_bfloat16* residual_output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_rms_norm(
        ops_sm100::context(), branch, residual, weight, width, output, residual_output, stream));
}

cudaError_t text_final_rms_bound(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                 const __nv_bfloat16* weight, __nv_bfloat16* output,
                                 const TextModelStateRow* device_state, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_final_rms_bound(
        ops_sm100::context(), branch, residual, weight, output, device_state, stream));
}

cudaError_t text_rms_norm_rows(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                               const __nv_bfloat16* weight, int width, int rows,
                               __nv_bfloat16* output, __nv_bfloat16* residual_output,
                               cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_rms_norm_rows(ops_sm100::context(), branch,
                                                                  residual, weight, width, rows,
                                                                  output, residual_output, stream));
}

cudaError_t text_rms_norm_pair_rows(const __nv_bfloat16* first, const __nv_bfloat16* second,
                                    const __nv_bfloat16* first_weight,
                                    const __nv_bfloat16* second_weight, int width, int rows,
                                    __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->text->text_rms_norm_pair_rows(ops_sm100::context(), first, second, first_weight,
                                           second_weight, width, rows, output, stream));
}

cudaError_t text_swiglu(const __nv_bfloat16* gate, const __nv_bfloat16* up, int width,
                        __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->text->text_swiglu(ops_sm100::context(), gate, up, width, output, stream));
}

cudaError_t text_argmax(const __nv_bfloat16* logits, int vocab_size, TextLogitCandidate* scratch,
                        TextLogitCandidate* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_argmax_bf16(
        ops_sm100::context(), logits, vocab_size, scratch, output, stream));
}

cudaError_t text_argmax(const float* logits, int vocab_size, TextLogitCandidate* scratch,
                        TextLogitCandidate* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_argmax_fp32(
        ops_sm100::context(), logits, vocab_size, scratch, output, stream));
}

cudaError_t text_argmax_finite(const __nv_bfloat16* logits, int vocab_size,
                               TextLogitCandidate* scratch, TextLogitCandidate* output,
                               cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->text->text_argmax_finite(
        ops_sm100::context(), logits, vocab_size, scratch, output, stream));
}

}

namespace sglang::ops_sm100 {

bool valid_text(const SglangOpsSm100TextV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->text_fp8_group_count != nullptr && table->text_argmax_scratch_count != nullptr &&
           table->text_bf16_gemv != nullptr && table->text_bf16_gemv_rows != nullptr &&
           table->text_bf16_seed_fc != nullptr && table->text_bf16_gemm != nullptr &&
           table->text_quantize_fp8_single != nullptr &&
           table->text_quantize_fp8_batched != nullptr &&
           table->text_quantize_fp8_rows != nullptr && table->text_fp8_gemv != nullptr &&
           table->text_fp8_gemm != nullptr && table->text_fp8_gemv_rows != nullptr &&
           table->text_fp8_decode_rows != nullptr && table->text_fp8_decode_rows_fused != nullptr &&
           table->text_bf16_decode_rows != nullptr && table->text_bf16_decode_gates != nullptr &&
           table->text_rms_norm != nullptr && table->text_final_rms_bound != nullptr &&
           table->text_rms_norm_rows != nullptr && table->text_rms_norm_pair_rows != nullptr &&
           table->text_swiglu != nullptr && table->text_argmax_bf16 != nullptr &&
           table->text_argmax_fp32 != nullptr && table->text_argmax_finite != nullptr;
}

}
