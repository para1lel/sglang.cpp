#include "sglang/runtime/execution/tp_verify_graph.h"

namespace sglang::decoder {

template <>
tp_verify_graph::DeviceBinding*
Allocations::allocate<tp_verify_graph::DeviceBinding>(std::size_t count) {
    return static_cast<tp_verify_graph::DeviceBinding*>(
        allocate_elements(count, sizeof(tp_verify_graph::DeviceBinding)));
}

}

namespace sglang::decoder::tp_verify_graph {

cudaError_t exchange_rows(const DeviceBinding* table, int rows, bool output, cudaStream_t stream) {
    const auto& api = cuda_execution_api(current_cuda_execution());
    constexpr auto row_bytes = hidden_size * sizeof(Bf16);
    const auto* source = output ? table->resident : table->request;
    const auto* destination = output ? table->request : table->resident;
    return static_cast<cudaError_t>(api.rows->copy_paired_device(
        source, destination, rows, row_bytes, static_cast<int32_t>(output), stream));
}

}
