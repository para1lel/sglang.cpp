#pragma once

#include "sglang/parallel/dep_api.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace sglang {

class Tokenizer;

namespace deepseek_v41 {

class Operators;
class RankWeights;

struct EngramRankBatch {
    const int32_t* ids_history;
    void* residual;
    int rows;
    cudaStream_t stream;
    const uint16_t* image_mask = nullptr;
};

class Engram {
  public:
    Engram(const Operators& operators, const Tokenizer& tokenizer,
           const std::array<const RankWeights*, SGLANG_DEP_RANKS>& weights,
           const std::array<int, SGLANG_DEP_RANKS>& devices, int max_rows, const SglangDepV1& dep,
           SglangDepGroupV1* group);
    ~Engram();

    Engram(const Engram&) = delete;
    Engram& operator=(const Engram&) = delete;
    Engram(Engram&&) = delete;
    Engram& operator=(Engram&&) = delete;

    void apply(int layer, const std::array<EngramRankBatch, SGLANG_DEP_RANKS>& batches);
    size_t device_bytes() const noexcept;

  private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};

}
}
