#include "sglang/model_deepseek_v41/engram/hash.h"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

constexpr uint32_t first_bucket_size = 16000000;
constexpr std::array<uint32_t, engram_layers.size()> table_rows{384006168, 384016682};
constexpr uint64_t multipliers[engram_layers.size()][engram_lookbacks]{
    {76632096046245, 4839876093313, 35959672319349, 73987337458391},
    {67716810739261, 51510806800915, 30921347202721, 82619226485591},
};

bool is_prime(uint32_t value) {
    for (uint32_t divisor = 3; divisor * divisor <= value; divisor += 2) {
        if (value % divisor == 0) {
            return false;
        }
    }
    return true;
}

}

std::array<EngramHashLayout, engram_layers.size()> engram_hash_layouts() {
    std::array<EngramHashLayout, engram_layers.size()> layouts{};
    uint32_t prime = first_bucket_size - 1;
    for (std::size_t layer = 0; layer < layouts.size(); ++layer) {
        auto& layout = layouts[layer];
        uint32_t offset = 0;
        for (auto& column : layout.columns) {
            prime += 2;
            while (!is_prime(prime)) {
                prime += 2;
            }
            column = {std::numeric_limits<uint64_t>::max() / prime, prime, offset};
            offset += prime;
        }
        if (offset != table_rows[layer]) {
            throw std::logic_error("DeepSeek V4.1 Engram hash layout differs from checkpoint");
        }
        for (int i = 0; i < engram_lookbacks; ++i) {
            layout.multipliers[i] = multipliers[layer][i];
        }
        for (std::size_t rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
            layout.shard_end[rank] = offset * (rank + 1) / SGLANG_DEP_RANKS;
        }
    }
    return layouts;
}

}
