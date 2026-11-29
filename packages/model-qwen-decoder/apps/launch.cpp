#include "sglang/model_qwen_decoder/detail/launch.h"

#include "sglang/decoder.h"

#include <iostream>
#include <string_view>

namespace sglang {

void print_tp_receipt(const Decoder& decoder) {
    const auto* info = decoder.tensor_parallel_info();
    if (info == nullptr) {
        return;
    }
    constexpr std::string_view hex = "0123456789abcdef";
    for (int rank = 0; rank < info->world_size && rank < 2; ++rank) {
        const auto& entry = info->ranks[rank];
        char uuid[33];
        auto* out = uuid;
        for (const unsigned char byte : entry.uuid) {
            *out++ = hex[byte >> 4];
            *out++ = hex[byte & 0xf];
        }
        *out = '\0';
        std::cerr << "tp2 rank=" << rank << " device=" << entry.cuda_device << " uuid=" << uuid
                  << " pid=" << entry.pid << " nccl=" << (entry.nccl_established ? "ok" : "missing")
                  << " weights=" << entry.weight_bytes << " lm_head=" << (entry.lm_head ? 1 : 0)
                  << " mtp=" << (entry.mtp ? 1 : 0) << '\n';
        std::cerr << "tp2 draft rank=" << rank << " bytes=" << entry.draft_weight_bytes
                  << " vocab_begin=" << entry.draft_vocab_begin
                  << " vocab_rows=" << entry.draft_vocab_rows
                  << " kv_heads=" << entry.draft_kv_heads << '\n';
    }
    std::cerr << "tp2 world=" << info->world_size << " ranks=" << info->world_size << '\n';
}

}
