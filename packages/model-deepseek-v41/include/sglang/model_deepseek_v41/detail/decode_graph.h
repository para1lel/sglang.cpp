#pragma once

#include <cuda_runtime_api.h>

#include <functional>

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

}
