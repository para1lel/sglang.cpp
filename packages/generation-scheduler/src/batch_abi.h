#pragma once

#include "sglang/model_batch_api.h"
#include "sglang/server/batch_request.h"

#include <exception>

namespace sglang::server {

struct ModelOptionView {
    ModelOptionView(const DecoderOptions& options, const SglangModelConstraintV1* constraint);

    std::vector<int> stops;
    std::vector<SglangModelLogitBiasV1> bias;
    SglangModelOptionsV1 value;
};

DecoderOptions read_model_options(const SglangModelOptionsV1& input);
DecoderPrefixCacheStats read_model_cache_stats(const SglangModelCacheStatsV1& input);
SglangModelCacheStatsV1 write_model_cache_stats(const DecoderPrefixCacheStats& input);
decoder::TpArCounters read_model_ar(const SglangModelArV1& input);
std::optional<DecoderFinishReason> read_model_finish(int reason);
DecoderFinishReason read_scheduler_finish(int reason);
int write_scheduler_finish(DecoderFinishReason reason);
void read_scheduler_output(const SglangSchedulerOutputV1& output, DecoderResult& result);
std::shared_ptr<const DecoderTokenLogprobs>
read_model_logprobs(const SglangModelTokenLogprobsV1* input);
std::uint64_t clock_ns(std::chrono::steady_clock::time_point time);
std::chrono::steady_clock::time_point time_from_ns(std::uint64_t nanos);
void check_model_status(int status, const SglangErrorV1& error);
void check_scheduler_status(int status, const SglangErrorV1& error);
void set_batch_error(SglangErrorV1* error, std::string_view message) noexcept;
int batch_exception(std::exception_ptr failure, SglangErrorV1* error) noexcept;

}
