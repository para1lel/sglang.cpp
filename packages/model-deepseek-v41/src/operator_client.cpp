#include "sglang/model_deepseek_v41/detail/operators.h"

#include <cstddef>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

bool complete(const SglangOpsDeepSeekV41V1* api) noexcept {
    constexpr auto required = offsetof(SglangOpsDeepSeekV41V1, linear_expert_mxfp8_bounded);
    return api != nullptr && api->struct_size >= required && api->linear != nullptr &&
           api->linear_bf16 != nullptr && api->grouped_linear != nullptr &&
           api->grouped_linear_compact != nullptr && api->grouped_linear_mxfp8 != nullptr &&
           api->linear_mxfp8 != nullptr && api->linear_prefill_mxfp8 != nullptr &&
           api->linear_prefill_mxfp8_wide != nullptr && api->linear_pair_mxfp8 != nullptr &&
           api->linear_experts != nullptr && api->linear_expert_mxfp8 != nullptr &&
           api->embedding != nullptr && api->rms_norm != nullptr && api->rms_norm_fp32 != nullptr &&
           api->rope != nullptr && api->quantize_mxfp8 != nullptr && api->add != nullptr &&
           api->gather_rows != nullptr && api->pack != nullptr &&
           api->pack_global_nvfp4 != nullptr && api->commit_swa != nullptr &&
           api->copy_cache_rows != nullptr && api->compress_pairs != nullptr &&
           api->sparse_attention != nullptr && api->sparse_attention_workspace != nullptr &&
           api->sparse_attention_mxfp8 != nullptr && api->attention_rotary_rows != nullptr &&
           api->index_selection_scratch_bytes != nullptr && api->index_select != nullptr &&
           api->index_workspace != nullptr && api->index_select_bounded != nullptr &&
           api->mhc_expand != nullptr && api->mhc_mix != nullptr && api->mhc_pre != nullptr &&
           api->mhc_post != nullptr && api->mhc_post_standalone != nullptr &&
           api->mhc_mean != nullptr && api->swiglu != nullptr && api->dspark_tokens != nullptr;
}

bool has_retained_sparse_attention(const SglangOpsDeepSeekV41V1* api) noexcept {
    constexpr auto size = offsetof(SglangOpsDeepSeekV41V1, retained_sparse_attention) +
                          sizeof(api->retained_sparse_attention);
    return api->struct_size >= size && api->retained_sparse_workspace != nullptr &&
           api->retained_sparse_attention != nullptr;
}
}

Operators::Operators(SglangCapabilityV1 capability)
    : api_(static_cast<const SglangOpsDeepSeekV41V1*>(capability.api)),
      context_(static_cast<const SglangDeepSeekV41ContextV1*>(capability.context)) {
    if (!complete(api_))
        throw std::invalid_argument("Incompatible DeepSeek CUDA operator capability");
}

cudaError_t Operators::linear(const void* input, Matrix weight, void* output, int32_t rows,
                              Scalar input_type, Scalar output_type,
                              cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->linear(context_, input, weight, output, rows,
                                                 static_cast<uint8_t>(input_type),
                                                 static_cast<uint8_t>(output_type), stream));
}

cudaError_t Operators::linear_bf16(const void* input, Matrix weight, void* output, int32_t rows,
                                   Scalar output_type, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->linear_bf16(context_, input, weight, output, rows,
                                                      static_cast<uint8_t>(output_type), stream));
}

cudaError_t Operators::grouped_linear(const void* input, Matrix weight, void* output, int32_t rows,
                                      int32_t groups, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->grouped_linear(context_, input, weight, output, rows, groups, stream));
}

cudaError_t Operators::grouped_linear_compact(const void* input, Matrix weight, void* output,
                                              int32_t rows, int32_t groups,
                                              cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->grouped_linear_compact(context_, input, weight, output, rows, groups, stream));
}

cudaError_t Operators::grouped_linear_mxfp8(const uint8_t* input, const uint8_t* input_scales,
                                            Matrix weight, uint8_t* output, uint8_t* output_scales,
                                            int32_t rows, int32_t groups,
                                            cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->grouped_linear_mxfp8(
        context_, input, input_scales, weight, output, output_scales, rows, groups, stream));
}

cudaError_t Operators::linear_mxfp8(const uint8_t* input, const uint8_t* input_scales,
                                    Matrix weight, void* output, int32_t rows,
                                    cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->linear_mxfp8(context_, input, input_scales, weight, output, rows, stream));
}

cudaError_t Operators::linear_prefill_mxfp8(const void* input, Matrix weight, void* output,
                                            int32_t rows, uint8_t* packed, uint8_t* scales,
                                            cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->linear_prefill_mxfp8(context_, input, weight, output, rows, packed, scales, stream));
}

cudaError_t Operators::linear_prefill_mxfp8_wide(const void* input, Matrix weight, void* output,
                                                 int32_t rows, uint8_t* packed, uint8_t* scales,
                                                 cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->linear_prefill_mxfp8_wide(context_, input, weight, output,
                                                                    rows, packed, scales, stream));
}

cudaError_t Operators::linear_pair_mxfp8(const void* input, Bf16Projection first,
                                         Bf16Projection second, int32_t rows, uint8_t* packed,
                                         uint8_t* scales, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->linear_pair_mxfp8(context_, input, first, second, rows, packed, scales, stream));
}

cudaError_t Operators::linear_experts(const void* input, const Matrix* weights, void* output,
                                      const ExpertTile* jobs, int32_t job_count, int32_t columns,
                                      bool tensor, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->linear_experts(context_, input, weights, output, jobs,
                                                         job_count, columns,
                                                         static_cast<uint8_t>(tensor), stream));
}

cudaError_t Operators::linear_expert_mxfp8(ExpertFp8Input input, Matrix weight,
                                           const Matrix* weights, void* output, ExpertFp8Jobs jobs,
                                           cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->linear_expert_mxfp8(context_, input, weight, weights, output, jobs, stream));
}

bool Operators::supports_routed_tma() const noexcept {
    constexpr auto size = offsetof(SglangOpsDeepSeekV41V1, linear_expert_mxfp8_tma) +
                          sizeof(api_->linear_expert_mxfp8_tma);
    return api_->struct_size >= size && api_->encode_routed_mxfp4_map != nullptr &&
           api_->linear_expert_mxfp8_tma != nullptr;
}

cudaError_t Operators::encode_routed_mxfp4_map(Matrix weight, RoutedTensorMap* map) const noexcept {
    return static_cast<cudaError_t>(api_->encode_routed_mxfp4_map(context_, weight, map));
}

cudaError_t Operators::linear_expert_mxfp8_tma(ExpertFp8Input input, RoutedExpertBank bank,
                                               void* output, ExpertFp8Jobs jobs,
                                               const int32_t* active_jobs,
                                               cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->linear_expert_mxfp8_tma(context_, input, bank, output, jobs, active_jobs, stream));
}

cudaError_t Operators::embedding(const void* table, int32_t vocabulary, int32_t width,
                                 const int32_t* tokens, void* output, int32_t rows,
                                 cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->embedding(context_, table, vocabulary, width, tokens, output, rows, stream));
}

cudaError_t Operators::rms_norm(const void* input, const void* weight, void* output, int32_t rows,
                                int32_t width, float epsilon, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->rms_norm(context_, input, weight, output, rows, width, epsilon, stream));
}

cudaError_t Operators::rms_norm_fp32(const float* input, const void* weight, void* output,
                                     int32_t rows, int32_t width, float epsilon,
                                     cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->rms_norm_fp32(context_, input, weight, output, rows, width, epsilon, stream));
}

cudaError_t Operators::rope(void* input, const float* frequencies, const int32_t* positions,
                            int32_t rows, int32_t heads, int32_t width, int32_t rotary_width,
                            bool inverse, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->rope(context_, input, frequencies, positions, rows, heads,
                                               width, rotary_width, static_cast<uint8_t>(inverse),
                                               stream));
}

cudaError_t Operators::quantize_mxfp8(void* input, int32_t rows, int32_t width,
                                      cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->quantize_mxfp8(context_, input, rows, width, stream));
}

cudaError_t Operators::add(void* destination, const void* source, int64_t elements,
                           cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->add(context_, destination, source, elements, stream));
}

cudaError_t Operators::gather_rows(const void* input, const int32_t* indices, void* output,
                                   int32_t rows, int32_t width,
                                   cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->gather_rows(context_, input, indices, output, rows, width, stream));
}

cudaError_t Operators::pack(const void* input, const int64_t* slots, uint8_t* output, int32_t rows,
                            CacheFormat format, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->pack(context_, input, slots, output, rows, static_cast<uint8_t>(format), stream));
}

cudaError_t Operators::pack_global_nvfp4(const void* normalized, const float* frequencies,
                                         const int32_t* positions, const int64_t* slots,
                                         uint8_t* output, int32_t rows,
                                         cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->pack_global_nvfp4(
        context_, normalized, frequencies, positions, slots, output, rows, stream));
}

cudaError_t Operators::commit_swa(const uint8_t* chunk, const int32_t* chunk_rows,
                                  const int64_t* ring_slots, uint8_t* ring, int32_t rows,
                                  cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->commit_swa(context_, chunk, chunk_rows, ring_slots, ring, rows, stream));
}

cudaError_t Operators::copy_cache_rows(const void* source, const int32_t* source_rows,
                                       const int64_t* destination_rows, void* destination,
                                       int32_t rows, int32_t row_bytes,
                                       cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->copy_cache_rows(
        context_, source, source_rows, destination_rows, destination, rows, row_bytes, stream));
}

cudaError_t Operators::compress_pairs(const float* projected, const float* gates,
                                      const float* saved, const float* saved_gates,
                                      const PairEmission* emissions, const void* norm, void* latent,
                                      int32_t rows, float epsilon,
                                      cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->compress_pairs(context_, projected, gates, saved,
                                                         saved_gates, emissions, norm, latent, rows,
                                                         epsilon, stream));
}

cudaError_t Operators::sparse_attention(const void* query, const float* sink,
                                        const QuerySpan* spans, CacheView cache,
                                        const int32_t* selected, void* output, int32_t rows,
                                        int32_t heads, int32_t top_k, float scale,
                                        cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->sparse_attention(
        context_, query, sink, spans, cache, selected, output, rows, heads, top_k, scale, stream));
}

size_t Operators::sparse_attention_workspace(int32_t rows, int32_t top_k) const noexcept {
    return api_->sparse_attention_workspace(context_, rows, top_k);
}

cudaError_t Operators::sparse_attention_mxfp8(const void* query, const float* sink,
                                              const QuerySpan* spans, const int32_t* selected,
                                              const float* rotary, SparseAttentionOutput output,
                                              SparseAttentionPlan plan, void* workspace,
                                              cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->sparse_attention_mxfp8(
        context_, query, sink, spans, selected, rotary, output, plan, workspace, stream));
}

bool Operators::supports_wide_sparse_prefill() const noexcept {
    constexpr auto size =
        offsetof(SglangOpsDeepSeekV41V1, wide_sparse_prefill) + sizeof(api_->wide_sparse_prefill);
    return api_->struct_size >= size && api_->wide_sparse_prefill != nullptr &&
           api_->wide_sparse_prefill_initialize != nullptr;
}

cudaError_t Operators::wide_sparse_prefill_initialize() const noexcept {
    return static_cast<cudaError_t>(api_->wide_sparse_prefill_initialize(context_));
}

cudaError_t Operators::wide_sparse_prefill(const void* query, const float* sink,
                                           const QuerySpan* spans, const int32_t* selected,
                                           const float* rotary, SparseAttentionOutput output,
                                           SparseAttentionPlan plan, int32_t physical_pages,
                                           cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->wide_sparse_prefill(
        context_, query, sink, spans, selected, rotary, output, plan, physical_pages, stream));
}

bool Operators::supports_fused_sparse_prefill() const noexcept {
    constexpr auto size =
        offsetof(SglangOpsDeepSeekV41V1, fused_sparse_prefill) + sizeof(api_->fused_sparse_prefill);
    return api_->struct_size >= size && api_->gather_sparse_prefill != nullptr &&
           api_->fused_sparse_prefill != nullptr;
}

int32_t Operators::fused_sparse_prefill_shared_kv_limit() const noexcept {
    constexpr auto size = offsetof(SglangOpsDeepSeekV41V1, fused_sparse_prefill_shared_kv_limit) +
                          sizeof(api_->fused_sparse_prefill_shared_kv_limit);
    if (api_->struct_size < size || api_->fused_sparse_prefill_shared_kv_limit == nullptr)
        return 0;
    return api_->fused_sparse_prefill_shared_kv_limit(context_);
}

cudaError_t Operators::gather_sparse_prefill(SglangDeepSeekV41PrefillCacheV1 cache, void* kv,
                                             cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->gather_sparse_prefill(context_, cache, kv, stream));
}

cudaError_t Operators::fused_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                            cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->fused_sparse_prefill(context_, batch, stream));
}

size_t Operators::fast_sparse_prefill_workspace(int32_t rows) const noexcept {
    constexpr auto size =
        offsetof(SglangOpsDeepSeekV41V1, fast_sparse_prefill) + sizeof(api_->fast_sparse_prefill);
    if (api_->struct_size < size || api_->fast_sparse_prefill_workspace == nullptr ||
        api_->fast_sparse_prefill == nullptr)
        return 0;
    return api_->fast_sparse_prefill_workspace(context_, rows);
}

cudaError_t Operators::fast_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                           cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->fast_sparse_prefill(context_, batch, workspace, stream));
}

size_t Operators::compact_sparse_prefill_workspace(int32_t rows) const noexcept {
    constexpr auto size = offsetof(SglangOpsDeepSeekV41V1, compact_sparse_prefill) +
                          sizeof(api_->compact_sparse_prefill);
    if (api_->struct_size < size || api_->compact_sparse_prefill_workspace == nullptr ||
        api_->compact_sparse_prefill == nullptr)
        return 0;
    return api_->compact_sparse_prefill_workspace(context_, rows);
}

cudaError_t Operators::compact_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                              SglangDeepSeekV41PrefillCacheV1 cache,
                                              void* workspace, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->compact_sparse_prefill(context_, batch, cache, workspace, stream));
}

size_t Operators::retained_sparse_workspace(int32_t rows) const {
    if (!has_retained_sparse_attention(api_))
        throw std::runtime_error(
            "DeepSeek CUDA provider is missing retained sparse attention callbacks");
    return api_->retained_sparse_workspace(context_, rows);
}

cudaError_t Operators::retained_sparse_attention(SglangDeepSeekV41RetainedBatchV1 batch,
                                                 cudaStream_t stream) const noexcept {
    if (!has_retained_sparse_attention(api_))
        return cudaErrorNotSupported;
    return static_cast<cudaError_t>(api_->retained_sparse_attention(context_, batch, stream));
}

cudaError_t Operators::attention_rotary_rows(const int32_t* positions, const float* inv_freq,
                                             float* rotary, int32_t rows,
                                             cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->attention_rotary_rows(context_, positions, inv_freq, rotary, rows, stream));
}

size_t Operators::index_selection_scratch_bytes(int32_t max_rows,
                                                int32_t max_score_elements) const noexcept {
    return api_->index_selection_scratch_bytes(context_, max_rows, max_score_elements);
}

cudaError_t Operators::index_select(const uint8_t* queries, const void* weights, IndexPlan plan,
                                    float weight_scale, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->index_select(context_, queries, weights, plan, weight_scale, stream));
}

size_t Operators::index_workspace(int32_t rows, int32_t max_visible,
                                  bool restricted) const noexcept {
    return api_->index_workspace(context_, rows, max_visible, static_cast<uint8_t>(restricted));
}

cudaError_t Operators::index_select_bounded(const uint8_t* queries, const void* weights,
                                            IndexPlan plan, float weight_scale, void* workspace,
                                            cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->index_select_bounded(context_, queries, weights, plan,
                                                               weight_scale, workspace, stream));
}

cudaError_t Operators::mhc_expand(const void* input, void* residual, float* initial_pre,
                                  int32_t rows, int32_t width, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->mhc_expand(context_, input, residual, initial_pre, rows, width, stream));
}

cudaError_t Operators::mhc_mix(const void* residual, const float* projection, const float* scale,
                               const float* base, float* coefficients, int32_t rows, int32_t width,
                               float norm_epsilon, float mix_epsilon, int32_t iterations,
                               cudaStream_t stream, MhcPrecision precision) const noexcept {
    return static_cast<cudaError_t>(api_->mhc_mix(
        context_, residual, projection, scale, base, coefficients, rows, width, norm_epsilon,
        mix_epsilon, iterations, stream, static_cast<int32_t>(precision)));
}

cudaError_t Operators::mhc_pre(const void* residual, const float* coefficients, void* output,
                               int32_t rows, int32_t width, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->mhc_pre(context_, residual, coefficients, output, rows, width, stream));
}

cudaError_t Operators::mhc_post(const void* input, const void* residual, const float* coefficients,
                                void* output, int32_t rows, int32_t width,
                                cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->mhc_post(context_, input, residual, coefficients, output, rows, width, stream));
}

cudaError_t Operators::mhc_post_standalone(const void* input, const void* residual,
                                           const float* coefficients, void* output, int32_t rows,
                                           int32_t width, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(api_->mhc_post_standalone(
        context_, input, residual, coefficients, output, rows, width, stream));
}

cudaError_t Operators::mhc_mean(const void* residual, void* output, int32_t rows, int32_t width,
                                int32_t output_stride, cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->mhc_mean(context_, residual, output, rows, width, output_stride, stream));
}

cudaError_t Operators::swiglu(const void* gate, const void* up, const float* weights, void* output,
                              int32_t rows, int32_t width, float limit,
                              cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->swiglu(context_, gate, up, weights, output, rows, width, limit, stream));
}

cudaError_t Operators::dspark_tokens(const int32_t* anchors, int32_t noise_token, int32_t* output,
                                     int32_t rows, int32_t block_size,
                                     cudaStream_t stream) const noexcept {
    return static_cast<cudaError_t>(
        api_->dspark_tokens(context_, anchors, noise_token, output, rows, block_size, stream));
}

cudaError_t Operators::dspark_output_mxfp8(const void* input, Matrix weight, void* output,
                                           int32_t rows, void* scratch, size_t scratch_bytes,
                                           cudaStream_t stream) const noexcept {
    constexpr auto required = offsetof(SglangOpsDeepSeekV41V1, dspark_output_mxfp8) +
                              sizeof(SglangOpsDeepSeekV41V1::dspark_output_mxfp8);
    if (api_->struct_size < required || api_->dspark_output_mxfp8 == nullptr) {
        return linear(input, weight, output, rows, Scalar::bf16, Scalar::bf16, stream);
    }
    return static_cast<cudaError_t>(api_->dspark_output_mxfp8(context_, input, weight, output, rows,
                                                              scratch, scratch_bytes, stream));
}
}
