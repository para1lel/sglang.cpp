#pragma once

#include "sglang/decoder_batch.h"
#include "sglang/model_api.h"
#include "sglang/server/batch_runtime.h"

#include <span>

namespace sglang::server {

class BatchSession {
  public:
    using Selection = std::array<bool, decoder_batch_max_lanes>;
    using Steps = std::array<DecoderBatchStep, decoder_batch_max_lanes>;

    virtual ~BatchSession();
    BatchSession(const BatchSession&) = delete;
    BatchSession& operator=(const BatchSession&) = delete;
    BatchSession(BatchSession&&) = delete;
    BatchSession& operator=(BatchSession&&) = delete;

    virtual int admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options) = 0;
    virtual int admit_multimodal(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                                 const std::vector<DecoderMedia>& media) = 0;
    virtual int admit_model(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                            const SglangModelConstraintV1* constraint,
                            const SglangModelMediaV1* media);
    virtual void cancel(int slot) = 0;
    virtual DecoderBatchPrefixUpdate poll_prefix(int slot);
    virtual Steps advance_chunked(const Selection& selected, std::span<const int> order,
                                  DecoderBatchStepStats* stats) = 0;

    virtual bool available() const = 0;
    virtual DecoderPrefixCacheStats prefix_cache_stats() const = 0;
    virtual bool prefix_backup_pending() const = 0;
    virtual void reset_prefix_cache() = 0;
    virtual std::size_t request_device_allocation_bytes() const = 0;
    virtual void release_retired_allocations() = 0;
    virtual bool prefix_restore_waiting(int slot) const;

  protected:
    BatchSession();
};

}
