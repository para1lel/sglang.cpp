#pragma once

#include "sglang/runtime/server/batch_executor.h"

#include <thread>

namespace sglang::server {

class SingleDeviceBatchExecutor final : public BatchExecutor {
  public:
    SingleDeviceBatchExecutor(const Decoder& decoder, Options options);
    ~SingleDeviceBatchExecutor() override;
    SingleDeviceBatchExecutor(const SingleDeviceBatchExecutor&) = delete;
    SingleDeviceBatchExecutor& operator=(const SingleDeviceBatchExecutor&) = delete;
    SingleDeviceBatchExecutor(SingleDeviceBatchExecutor&&) = delete;
    SingleDeviceBatchExecutor& operator=(SingleDeviceBatchExecutor&&) = delete;

    BatchTopology topology() const noexcept override;
    void start(Ready ready, Process process) override;
    void join() noexcept override;

  private:
    const Decoder* decoder_;
    std::thread worker_;
};

}
