#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>

namespace sglang::deepseek_v41 {

class DecodeGraph {
  public:
    DecodeGraph(int device, cudaStream_t stream);
    ~DecodeGraph();
    DecodeGraph(const DecodeGraph&) = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;
    DecodeGraph(DecodeGraph&&) = delete;
    DecodeGraph& operator=(DecodeGraph&&) = delete;

    bool capture(const std::function<void()>& enqueue);
    void launch() const;

  private:
    int device_;
    cudaStream_t stream_;
    cudaGraphExec_t exec_ = nullptr;
};

struct DecodeBucket {
    int32_t rows = 0;
    bool retained_decode = false;
    std::array<std::unique_ptr<DecodeGraph>, target_layers + 1> segments;
    std::array<std::unique_ptr<DecodeGraph>, target_layers> retained;

    uint32_t capture(int device, cudaStream_t stream, int32_t first_global_layer,
                     const std::function<void(int32_t, bool)>& enqueue);
};
}
