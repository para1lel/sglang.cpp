#include "sglang/decoder.h"
#include "sglang/decoder_batch.h"
#include "sglang/parallel/counters.h"
#include "sglang/generation_scheduler/testing/batch/fixtures/service_script.h"

#include <cstdlib>

namespace sglang {

struct Decoder::Model {};
#define SGLANG_TEST_TP_HEADER "sglang/runtime/execution/decoder_tp.h"
#if __has_include(SGLANG_TEST_TP_HEADER)
struct Decoder::TpRuntime {
    decoder::TpArCounters counters;
};
const decoder::TpRuntimeInfo* Decoder::tensor_parallel_info() const {
    return tp_ ? &tp_info_ : nullptr;
}
#endif
Decoder::Decoder([[maybe_unused]] const std::filesystem::path& checkpoint,
                 [[maybe_unused]] int cuda_device) {
}
Decoder::Decoder([[maybe_unused]] const std::filesystem::path& checkpoint,
                 [[maybe_unused]] int cuda_device, [[maybe_unused]] bool enable_mtp) {
}
Decoder::Decoder([[maybe_unused]] const std::filesystem::path& checkpoint,
                 [[maybe_unused]] int cuda_device, [[maybe_unused]] bool enable_mtp,
                 [[maybe_unused]] int tensor_parallel,
                 [[maybe_unused]] DecoderMemoryOptions memory) {
}
Decoder::~Decoder() = default;
decoder::TpArCounters Decoder::tp_ar_counters() const {
    return tp_ ? tp_->counters : decoder::TpArCounters{};
}

std::size_t DecoderBatch::request_device_allocation_bytes() const {
    server::test::require(state_ != nullptr, "Missing scripted decoder batch");
    return 0;
}
DecoderPrefixCacheStats DecoderBatch::prefix_cache_stats() const {
    server::test::require(state_ != nullptr, "Missing scripted decoder batch");
    return {};
}
bool DecoderBatch::prefix_backup_pending() const {
    return prefix_cache_stats().pending_backups != 0;
}
DecoderBatchPrefixUpdate DecoderBatch::poll_prefix([[maybe_unused]] int slot) {
    server::test::require(state_ != nullptr, "Missing scripted decoder batch");
    std::abort();
}
#ifdef SGLANG_TEST_PREFIX_RESTORE_WAITING
bool DecoderBatch::prefix_restore_waiting([[maybe_unused]] int slot) const {
    return false;
}
#endif
void DecoderBatch::release_retired_allocations() {
}

}
