#include "sglang/runtime/execution/tp_verify_graph.h"

#include "sglang/decoder_cuda.cuh"

#include <algorithm>

namespace sglang::decoder::tp_verify_graph {

int packet_rows(const VerificationRow* rows, int remaining) {
    constexpr int lanes = decoder_batch_max_mtp_lanes;
    const int packet = rows[0].binding_lane / lanes;
    const int limit = std::min(remaining, verification_packet_rows);
    int count = 1;
    while (count < limit && rows[count].binding_lane / lanes == packet)
        ++count;
    return count;
}

bool SplitGroup::operator==(const SplitGroup& other) const {
    return first == other.first && count == other.count && variant == other.variant;
}

cudaError_t read(const GqaBinding* live, const std::array<int, max_rows>& indices, int rows,
                 int query_heads, cudaStream_t stream) {
    return decoder::read_short_gqa_graph(live->reads, indices.data(), rows, query_heads, stream);
}

}
