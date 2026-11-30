#include "sglang/runtime/cache/prefix_snapshot.h"

#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/model/qwen_text_model.h"

#include <utility>

namespace sglang::decoder {
namespace {

constexpr auto gdn_layers = qwen_text_model.layer_count -
                            (qwen_text_model.layer_count / qwen_text_model.full_attention_interval);

void check_prefix_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        const auto recorded = cudaGetLastError();
        if (!CudaError::terminal(status) && CudaError::terminal(recorded))
            status = recorded;
    }
    check(status, operation);
}
}

PrefixPrefillSnapshot::PrefixPrefillSnapshot(std::array<std::size_t, 4> sizes,
                                             std::shared_ptr<void> storage, std::byte* data)
    : sizes_(sizes), storage_(std::move(storage)), data_(data) {
}

PrefixPrefillSnapshot::~PrefixPrefillSnapshot() = default;

TextGdnState PrefixPrefillSnapshot::state(int bank) const {
    return {
        reinterpret_cast<SglangOpsSm100Bf16*>(data_ + (bank * sizes_[0] / gdn_layers)),
        reinterpret_cast<float*>(data_ + sizes_[0] + (bank * sizes_[1] / gdn_layers)),
    };
}

void PrefixPrefillSnapshot::capture_row(const void* hidden, const void* residual,
                                        cudaStream_t stream) const {
    auto* destination = data_ + sizes_[0] + sizes_[1];
    check_prefix_cuda(
        cudaMemcpyAsync(destination, hidden, sizes_[2], cudaMemcpyDeviceToDevice, stream),
        "Capture prefill checkpoint hidden row");
    check_prefix_cuda(cudaMemcpyAsync(destination + sizes_[2], residual, sizes_[3],
                                      cudaMemcpyDeviceToDevice, stream),
                      "Capture prefill checkpoint residual row");
}

void PrefixPrefillSnapshot::capture_state(TextGdnState state, cudaStream_t stream) const {
    check_prefix_cuda(
        cudaMemcpyAsync(data_, state.history, sizes_[0], cudaMemcpyDeviceToDevice, stream),
        "Capture prefill checkpoint convolution");
    check_prefix_cuda(cudaMemcpyAsync(data_ + sizes_[0], state.recurrent, sizes_[1],
                                      cudaMemcpyDeviceToDevice, stream),
                      "Capture prefill checkpoint recurrent state");
}

void PrefixPrefillSnapshot::restore(const std::array<void*, 4>& destinations,
                                    cudaStream_t stream) const {
    const auto* source = data_;
    for (std::size_t plane = 0; plane < destinations.size(); ++plane) {
        check_prefix_cuda(cudaMemcpyAsync(destinations[plane], source, sizes_[plane],
                                          cudaMemcpyDeviceToDevice, stream),
                          "Restore pooled decoder checkpoint state");
        source += sizes_[plane];
    }
}

std::byte* PrefixPrefillSnapshot::data() const {
    return data_;
}

const std::array<std::size_t, 4>& PrefixPrefillSnapshot::sizes() const {
    return sizes_;
}

}
