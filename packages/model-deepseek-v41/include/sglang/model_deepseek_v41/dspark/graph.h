#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <functional>

namespace sglang::deepseek_v41 {

class DraftGraphSwitch {
  public:
    DraftGraphSwitch(int device, cudaStream_t stream);
    ~DraftGraphSwitch();
    DraftGraphSwitch(const DraftGraphSwitch&) = delete;
    DraftGraphSwitch& operator=(const DraftGraphSwitch&) = delete;
    DraftGraphSwitch(DraftGraphSwitch&&) = delete;
    DraftGraphSwitch& operator=(DraftGraphSwitch&&) = delete;

    bool capture(const int32_t* active, int32_t first, int32_t last,
                 const std::function<void(int32_t)>& enqueue);
    void launch() const;

  private:
    int device_;
    cudaStream_t stream_;
    cudaGraphExec_t exec_ = nullptr;
};

}
