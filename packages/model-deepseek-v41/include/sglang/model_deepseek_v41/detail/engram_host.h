#pragma once
#include "sglang/model_deepseek_v41/core.h"
namespace sglang::deepseek_v41::detail {
static_assert(sizeof(EngramPackedRow) == engram_row_width + engram_scale_width);
struct EngramHostSource {
    uint32_t rows;
    std::string_view values, scales;
};
struct EngramHostTable {
    std::array<const void*, dep_ranks> packed_rows{};
    uint32_t total_rows = 0;
    int numa_node = -1;
    size_t mapped_bytes = 0, huge_page_bytes = 0, vmm_alignment_bytes = 0;
};
std::shared_ptr<const EngramHostTable>
load_engram_host_table(const std::array<int, dep_ranks>& devices, EngramHostSource source);
bool retry_engram_host_releases() noexcept;
}
