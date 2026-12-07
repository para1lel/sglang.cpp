#pragma once
#include "sglang/model_batch_api.h"
#include "sglang/server/batch_request.h"
#include <chrono>
#include <exception>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>
namespace sglang::server {
struct ModelOptionView {
    ModelOptionView(const DecoderOptions& options, const SglangModelConstraintV1* constraint);
    std::vector<int> stops;
    std::vector<SglangModelLogitBiasV1> bias;
    SglangModelOptionsV1 value{};
};
DecoderPrefixCacheStats read_model_cache_stats(const SglangModelCacheStatsV1& v);
decoder::TpArCounters read_model_ar(const SglangModelArV1& input);
std::optional<DecoderFinishReason> read_model_finish(int reason);
std::shared_ptr<const DecoderTokenLogprobs>
read_model_logprobs(const SglangModelTokenLogprobsV1* p);
void read_model_step(const SglangModelStepV1& input, DecoderBatchStep& output);
bool emit_step(const DecoderBatchStep& step, const DecoderCallbacks& cb, DecoderResult& res);
void check_model_status(int status, const SglangErrorV1& error);
void check_scheduler_status(int status, const SglangErrorV1& error);
void set_batch_error(SglangErrorV1* e, std::string_view msg) noexcept;
int batch_exception(std::exception_ptr failure, SglangErrorV1* error) noexcept;
std::uint64_t clock_ns(std::chrono::steady_clock::time_point time);
std::chrono::steady_clock::time_point time_from_ns(std::uint64_t ns);
}
