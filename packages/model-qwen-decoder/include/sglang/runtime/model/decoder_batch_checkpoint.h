#pragma once

#include "sglang/decoder.h"
#include "sglang/decoder_prefix_cache.h"

#include <chrono>
#include <future>
#include <optional>
#include <utility>

namespace sglang::decoder {

struct PendingBatchPrefix {
    explicit PendingBatchPrefix(PrefixDeviceTransfer&& view);

    ~PendingBatchPrefix();
    PendingBatchPrefix(const PendingBatchPrefix&) = delete;
    PendingBatchPrefix& operator=(const PendingBatchPrefix&) = delete;
    PendingBatchPrefix(PendingBatchPrefix&&) = delete;
    PendingBatchPrefix& operator=(PendingBatchPrefix&&) = delete;

    void begin(const DecoderOptions& options);
    bool active() const;
    bool ready();
    bool restored() const;

    PrefixDeviceTransfer command;
    bool discard = false;
    std::shared_future<bool> completion;

  private:
    std::function<std::optional<bool>()> poll_;
    std::optional<bool> restored_;
    std::exception_ptr failure_;
};

struct DeferredPrefixStore {
    const Workspace* row = nullptr;
    std::shared_ptr<void> reservation = nullptr;
};

}
