#include "sglang/runtime/server/batch_session.h"
#include "sglang/runtime/server/batch_executor.h"

#include <stdexcept>
#include <utility>

namespace sglang::server {

int BatchSession::admit_model(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                              const SglangModelConstraintV1* constraint,
                              const SglangModelMediaV1* media) {
    if ((constraint != nullptr) || (media != nullptr))
        throw std::invalid_argument("Batch session does not support model handles");
    return admit(slot, std::move(prompt), options);
}

BatchSession::BatchSession() = default;

BatchSession::~BatchSession() = default;

BatchExecutor::~BatchExecutor() = default;

bool BatchExecutor::tp_ar_counters([[maybe_unused]] decoder::TpArCounters& counters) const {
    return false;
}

const BatchExecutor::Options& BatchExecutor::options() const noexcept {
    return options_;
}

BatchExecutor::BatchExecutor(Options options) : options_(options) {
}

}
