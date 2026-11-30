#include "sglang/decoder_prefix_cache.h"

#include "sglang/decoder_mtp.h"

#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/prefix_device_transfer.h"
#include "sglang/runtime/model/qwen_request.h"

#include "sglang/runtime/cache/prefix_cache_layout.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {

constexpr PrefixAllocationSource borrowed_allocations;

PrefixAllocationSource prefix_allocation_source(const Allocations& memory) {
    return {
        &memory,
        [](const PrefixAllocationSource& source, const void* address) {
            return static_cast<const Allocations*>(source.context)->retain_block(address);
        },
    };
}

int capacity(const Request& request) {
    return request.pages.page_count * mxfp8_page_size;
}

}

void restore_prefill_snapshot(Request& request, const PrefixPrefillSnapshot& snapshot,
                              cudaStream_t stream) {
    snapshot.restore(
        {
            request.states.front().history,
            request.states.front().recurrent,
            request.work.hidden,
            request.work.residual,
        },
        stream);
}

namespace {

void validate_restore_extent(const Request& request, const PrefixCacheRead& read,
                             PrefixRestoreExtent rows, const MtpDraftRequest* draft,
                             const PrefixCacheLayout* layout, bool has_extent) {
    const bool draft_count_binding = draft != nullptr || layout == nullptr || layout->draft_lane;
    const bool aligned_gdn = rows.gdn_end % prefix_gdn_checkpoint_tokens == 0;
    if (rows.gqa_begin < 0 || rows.gqa_begin > rows.gqa_end || rows.gqa_end > capacity(request) ||
        rows.gdn_end < 0 || !aligned_gdn || rows.draft_begin < 0 ||
        (draft != nullptr && rows.draft_begin > rows.draft_end) ||
        (!has_extent && (rows.gqa_end > read.matched_gqa || rows.gdn_end > rows.gqa_end ||
                         rows.gdn_end > read.matched_gdn ||
                         (draft_count_binding && read.usable_draft != rows.draft_end)))) {
        throw std::logic_error("Invalid decoder prefix restore extent");
    }
}

PrefixDeviceMxfp8 restore_draft_view(PrefixViewBuilder& view, const MtpDraftRequest& draft,
                                     Mxfp8KvCache cache, PrefixRestoreExtent rows) {
    const auto* draft_map =
        draft.resident_prefix_pages().empty()
            ? nullptr
            : draft.prefix_physical_pages().data() + (rows.draft_begin / mxfp8_page_size);
    return view.mxfp8(cache, 1, rows.draft_begin, rows.draft_end, borrowed_allocations, draft_map);
}

}

PrefixDeviceTransfer restore_prefix_view(Request& request, const PrefixCacheRead& read,
                                         cudaStream_t initialized, const MtpDraftRequest* draft,
                                         const PrefixCacheLayout* layout,
                                         const std::shared_ptr<PrefixPrefillSnapshot>& snapshot,
                                         const PrefixRestoreExtent* extent) {
    const bool has_extent = extent != nullptr;
    if (!has_extent &&
        (request.cached_gqa_tokens != 0 || (draft != nullptr && draft->valid_prefix() != 0))) {
        throw std::logic_error("Restore an already initialized decoder prefix");
    }
    if (draft != nullptr && layout != nullptr && !layout->draft_lane) {
        throw std::logic_error("Restore a draft decoder prefix on a non-draft lane");
    }
    const int coherent = has_extent ? extent->gdn_end : read.usable_gdn;
    const int gqa_begin = has_extent ? extent->gqa_begin : 0;
    const int gqa_end = has_extent ? extent->gqa_end : read.usable_gqa;
    const int draft_begin = has_extent ? extent->draft_begin : 0;
    int draft_rows = 0;
    if (draft != nullptr) {
        draft_rows = has_extent ? extent->draft_end : std::max(0, coherent - 1);
    }
    const PrefixRestoreExtent rows{gqa_begin, gqa_end, draft_begin, draft_rows, coherent};
    validate_restore_extent(request, read, rows, draft, layout, has_extent);
    PrefixViewBuilder view(layout);
    if (has_extent) {
        view.require_metadata();
    }
    PrefixDeviceLayout payload;
    const auto* target_map = request.shared_prefix_pages.empty()
                                 ? nullptr
                                 : request.memory.transfers().logical_pages.data();
    const auto* mapped =
        target_map != nullptr ? target_map + (gqa_begin / mxfp8_page_size) : nullptr;
    payload.gqa = view.mxfp8(request.caches.front(), full_attention_layers, gqa_begin, gqa_end,
                             borrowed_allocations, mapped);
    if (draft != nullptr && draft_rows > draft_begin) {
        payload.draft =
            restore_draft_view(view, *draft, draft->prefix_cache_view(draft_rows, false), rows);
    }
    if (coherent != 0) {
        const auto storage = snapshot ? snapshot : std::make_shared<PrefixPrefillSnapshot>(layout);
        payload.gdn = view.gdn(storage, coherent, false);
    }
    auto transfer = view.finish(std::move(payload), initialized);
    if (coherent > 0 || (gqa_end > gqa_begin && draft_rows > draft_begin))
        transfer.attention_only_restore = std::make_shared<bool>(false);
    return transfer;
}

PrefixDeviceTransfer export_prefix_view(const Request& request, int gqa_begin, int draft_begin,
                                        int end, cudaStream_t source_ready,
                                        const MtpDraftRequest* draft, const Workspace* row,
                                        bool attention_only, const PrefixCacheLayout* layout,
                                        const std::shared_ptr<PrefixPrefillSnapshot>& snapshot) {
    if (draft != nullptr && layout != nullptr && !layout->draft_lane) {
        throw std::logic_error("Export a draft decoder prefix from a non-draft lane");
    }
    const bool valid_gdn = attention_only || end % prefix_gdn_checkpoint_tokens == 0;
    if (end <= 0 || end > capacity(request) || gqa_begin < 0 || gqa_begin > end || !valid_gdn ||
        draft_begin < 0 || draft_begin > (draft != nullptr ? end - 1 : 0)) {
        throw std::logic_error("Invalid decoder prefix checkpoint extent");
    }
    PrefixViewBuilder view(layout, true);
    PrefixDeviceLayout payload;
    const auto source = prefix_allocation_source(request.memory);
    payload.gqa = view.mxfp8(request.caches.front(), full_attention_layers, gqa_begin, end, source);
    if (draft != nullptr && draft_begin < end - 1) {
        payload.draft = view.mxfp8(draft->prefix_cache_view(end - 1, true), 1, draft_begin, end - 1,
                                   prefix_allocation_source(draft->prefix_cache_memory()));
    }
    if (snapshot && !attention_only) {
        payload.gdn = view.gdn(snapshot, end);
    } else if (!attention_only) {
        const auto& state = request.states.front();
        const auto& final_row = row != nullptr ? *row : request.work;
        payload.gdn = view.gdn(
            {state.history, state.recurrent, final_row.hidden, final_row.residual}, end, source);
    }
    return view.finish(std::move(payload), source_ready);
}

int commit_restored_prefix(Request& request, const PrefixDeviceTransfer& view,
                           MtpDraftRequest* draft, cudaStream_t stream) {
    const bool attention_only = view.attention_only_restore && *view.attention_only_restore;
    if (!attention_only && view.restore_snapshot) {
        restore_prefill_snapshot(request, *view.restore_snapshot, stream);
    }
    if (view.restore_snapshot) {
        synchronize_cuda(stream, "Complete decoder prefix checkpoint restore");
    }
    if (draft != nullptr)
        draft->commit_restored_prefix(attention_only ? 0 : view.layout.draft.end);
    request.cached_gqa_tokens = view.layout.gqa.end;
    return attention_only ? 0 : view.layout.gdn.end;
}

}
