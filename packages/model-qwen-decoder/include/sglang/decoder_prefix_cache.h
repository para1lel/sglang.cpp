#pragma once

#include "sglang/runtime/cache/prefix_snapshot.h"
#include "sglang/runtime/cache/prefix_residency.h"

namespace sglang::decoder {

struct Request;
struct Workspace;
class MtpDraftRequest;

void restore_prefill_snapshot(Request& request, const PrefixPrefillSnapshot& snapshot,
                              cudaStream_t stream);

struct PrefixRestoreExtent {
    int gqa_begin = 0;
    int gqa_end = 0;
    int draft_begin = 0;
    int draft_end = 0;
    int gdn_end = 0;
};

PrefixDeviceTransfer
restore_prefix_view(Request& request, const PrefixCacheRead& read, cudaStream_t initialized,
                    const MtpDraftRequest* draft = nullptr,
                    const PrefixCacheLayout* layout = nullptr,
                    const std::shared_ptr<PrefixPrefillSnapshot>& snapshot = nullptr,
                    const PrefixRestoreExtent* extent = nullptr);
PrefixDeviceTransfer
export_prefix_view(const Request& request, int gqa_begin, int draft_begin, int end,
                   cudaStream_t source_ready, const MtpDraftRequest* draft = nullptr,
                   const Workspace* row = nullptr, bool attention_only = false,
                   const PrefixCacheLayout* layout = nullptr,
                   const std::shared_ptr<PrefixPrefillSnapshot>& snapshot = nullptr);
int commit_restored_prefix(Request& request, const PrefixDeviceTransfer& view,
                           MtpDraftRequest* draft = nullptr, cudaStream_t stream = nullptr);
}
