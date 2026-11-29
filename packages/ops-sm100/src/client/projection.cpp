#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text/target_fp8.h"
#include "sglang/text/bf16_head_projection.h"
#include "sglang/text/decode_proj.h"

#include <exception>

namespace sglang {

bool target_fp8_wide_rows(int count) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->projection->target_fp8_wide_rows(ops_sm100::context(), count) != 0;
}

std::optional<cudaError_t> try_target_fp8_tc(const TextFp8DecodeTarget* targets, int target_count,
                                             int in_width, const TextFp8Projection* rows, int count,
                                             __nv_bfloat16* scratch, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->try_target_fp8_tc(
        ops_sm100::context(), targets, target_count, in_width, rows, count, scratch, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_target_fp8_gate_up(const TextFp8DecodeTarget (&targets)[2],
                                                  int in_width,
                                                  TargetFp8GateActivations activations,
                                                  cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->try_target_fp8_gate_up(ops_sm100::context(), &targets,
                                                                in_width, &activations, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> project_bf16_head_wide(const __nv_bfloat16* weight, int out_width,
                                                  int in_width, const Bf16HeadRow* rows, int count,
                                                  __nv_bfloat16* packed, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->project_bf16_head_wide(
        ops_sm100::context(), weight, out_width, in_width, rows, count, packed, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> project_bf16_head(const __nv_bfloat16* weight, int out_width,
                                             int in_width, const Bf16HeadRow* rows, int count,
                                             __nv_bfloat16* packed, __nv_bfloat16* packed_logits,
                                             cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status =
        api->projection->project_bf16_head(ops_sm100::context(), weight, out_width, in_width, rows,
                                           count, packed, packed_logits, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_text_fp8_decode_sm100(const TextFp8DecodeTarget* targets, int count,
                                                     TextFp8ActivationView input, int in_width,
                                                     int rows, cudaStream_t stream,
                                                     const Fp8DecodeInputProducer* producer) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->try_text_fp8_decode_sm100(
        ops_sm100::context(), targets, count, &input, in_width, rows, stream, producer);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t>
try_text_fp8_decode_sm100_rows(const TextFp8DecodeTarget* projections, int target_count,
                               const std::uint8_t* packed_values, int in_width,
                               const TextFp8Projection* rows, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->try_text_fp8_decode_sm100_rows(
        ops_sm100::context(), projections, target_count, packed_values, in_width, rows, count,
        stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_text_bf16_decode_sm100(const __nv_bfloat16* weight,
                                                      const __nv_bfloat16* input, int out_width,
                                                      int in_width, int rows, __nv_bfloat16* output,
                                                      cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->try_text_bf16_decode_sm100(
        ops_sm100::context(), weight, input, out_width, in_width, rows, output, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t>
try_text_bf16_decode_gates(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                           const __nv_bfloat16* input, int rows, __nv_bfloat16* output_b,
                           __nv_bfloat16* output_a, int channels, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status =
        api->projection->try_text_bf16_decode_gates(ops_sm100::context(), weight_b, weight_a, input,
                                                    rows, output_b, output_a, channels, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

}

namespace sglang::decode_proj {

std::optional<cudaError_t> prepare_launch(cudaStream_t stream, LaunchTarget& target) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->prepare_launch(ops_sm100::context(), stream, &target);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

bool aligned16(const void* pointer) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->projection->aligned16(ops_sm100::context(), pointer) != 0;
}

std::optional<cudaError_t> prepare_bf16_single_split(const LaunchTarget& target, int row_blocks,
                                                     int chunks) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->projection->prepare_bf16_single_split(ops_sm100::context(), &target,
                                                                   row_blocks, chunks);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

CUresult encode_map(const LaunchTarget& target, CUtensorMap& map, const void* data,
                    CUtensorMapDataType type, int element_bytes, int rows, int width,
                    int box_rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    const SglangOpsSm100TensorMapShapeV1 shape{
        .element_type = static_cast<int32_t>(type),
        .element_bytes = element_bytes,
        .rows = rows,
        .width = width,
        .box_rows = box_rows,
    };
    return static_cast<CUresult>(
        api->projection->encode_map(ops_sm100::context(), &target, &map, data, shape));
}

}

namespace sglang::ops_sm100 {

bool valid_projection(const SglangOpsSm100ProjectionV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->target_fp8_wide_rows != nullptr && table->try_target_fp8_tc != nullptr &&
           table->try_target_fp8_gate_up != nullptr && table->project_bf16_head_wide != nullptr &&
           table->project_bf16_head != nullptr && table->try_text_fp8_decode_sm100 != nullptr &&
           table->try_text_fp8_decode_sm100_rows != nullptr &&
           table->try_text_bf16_decode_sm100 != nullptr &&
           table->try_text_bf16_decode_gates != nullptr && table->prepare_launch != nullptr &&
           table->aligned16 != nullptr && table->prepare_bf16_single_split != nullptr &&
           table->encode_map != nullptr;
}

}
