#pragma once

#include "sglang/parallel/dep_api.h"

#include <nccl.h>

#include <array>
#include <mutex>

struct SglangDepGroupV1 {
    explicit SglangDepGroupV1(const int32_t* devices);

    void initialize();
    void exchange(const SglangDepRankExchangeV1* ranks);
    void quiesce();
    void close();

    std::mutex mutex;
    bool retiring = false;

  private:
    bool validate(const SglangDepRankExchangeV1* ranks) const;
    void validate_stream(int rank, SglangParallelStreamV1 stream) const;
    void enqueue_remote(const SglangDepRankExchangeV1* ranks);
    void check_async() const;
    void drain(bool monitor_nccl);
    void release_comms(bool abort);

    std::array<int, SGLANG_DEP_RANKS> devices_{};
    std::array<ncclComm_t, SGLANG_DEP_RANKS> comms_{};
    std::array<SglangParallelStreamV1, SGLANG_DEP_RANKS> streams_{};
    bool failed_ = false;
};
