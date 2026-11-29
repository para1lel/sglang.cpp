#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/prefill_fp8.h"

#include <exception>

namespace sglang {

std::optional<cudaError_t> try_text_fp8_gemm_sm100(const std::uint8_t* weight,
                                                   const __nv_bfloat16* weight_scales,
                                                   TextFp8ActivationView input, int rows,
                                                   int out_width, int in_width,
                                                   __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status =
        api->fp8->try_text_fp8_gemm_sm100_plain(ops_sm100::context(), weight, weight_scales, &input,
                                                rows, out_width, in_width, output, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_text_fp8_gemm_sm100(const std::uint8_t* weight,
                                                   const __nv_bfloat16* weight_scales,
                                                   TextFp8ActivationView input, int rows,
                                                   int out_width, int in_width,
                                                   __nv_bfloat16* output, cudaStream_t stream,
                                                   bool allow_large_rows, bool grouped_projection) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->fp8->try_text_fp8_gemm_sm100_staged(
        ops_sm100::context(), weight, weight_scales, &input, rows, out_width, in_width, output,
        stream, static_cast<int32_t>(allow_large_rows), static_cast<int32_t>(grouped_projection));
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t>
try_prefill_scaled_sm100(TextFp8ActivationView input, const std::uint8_t* weight,
                         const __nv_bfloat16* weight_scales, PrefillScaledShape shape,
                         __nv_bfloat16* output, __nv_bfloat16* gate_scratch,
                         __nv_bfloat16* up_scratch, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status =
        api->fp8->try_prefill_scaled_sm100(ops_sm100::context(), &input, weight, weight_scales,
                                           &shape, output, gate_scratch, up_scratch, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows,
                                                        int in_width,
                                                        const PrefillFp8Projection* projections,
                                                        std::size_t count, cudaStream_t stream,
                                                        bool grouped_projection) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->fp8->try_prefill_fp8_packed_sm100(
        ops_sm100::context(), &input, rows, in_width, projections, count, stream,
        static_cast<int32_t>(grouped_projection));
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t>
try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows, int in_width,
                             std::initializer_list<PrefillFp8Projection> projections,
                             cudaStream_t stream, bool grouped_projection) {
    return try_prefill_fp8_packed_sm100(input, rows, in_width, projections.begin(),
                                        projections.size(), stream, grouped_projection);
}

}

namespace sglang::ops_sm100 {

bool valid_fp8(const SglangOpsSm100Fp8V1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->try_text_fp8_gemm_sm100_plain != nullptr &&
           table->try_text_fp8_gemm_sm100_staged != nullptr &&
           table->try_prefill_scaled_sm100 != nullptr &&
           table->try_prefill_fp8_packed_sm100 != nullptr;
}

}
