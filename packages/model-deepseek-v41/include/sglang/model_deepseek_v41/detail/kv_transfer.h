#pragma once
#include "sglang/abi/model.h"
#include <cstddef>
#include <cstdint>
#include <memory>
namespace sglang::deepseek_v41 {
struct TargetState;
struct KvAcquireSpec {
    int32_t rank = 0;
    uint32_t page_count = 0;
};
struct KvTransferSpec {
    int32_t rank = 0;
    const uint32_t* page_ids = nullptr;
    uint32_t page_count = 0;
    uint64_t handle = 0;
};
struct KvWaitSpec {
    uint64_t handle = 0;
    int64_t timeout_ns = 0;
};
inline constexpr uint32_t kv_staging_slots_per_rank = 4U;
inline constexpr uint32_t kv_staging_max_pages = 64U;
inline constexpr size_t kv_staging_slot_bytes =
    static_cast<size_t>(kv_staging_max_pages) * static_cast<size_t>(SGLANG_MODEL_DEP_PAGE_BYTES_V2);
struct KvTransferImpl;
struct KvTransferPool {
    explicit KvTransferPool(TargetState& target);
    ~KvTransferPool();
    KvTransferPool(const KvTransferPool&) = delete;
    KvTransferPool& operator=(const KvTransferPool&) = delete;
    KvTransferPool(KvTransferPool&&) = delete;
    KvTransferPool& operator=(KvTransferPool&&) = delete;
    int32_t acquire(KvAcquireSpec spec, SglangModelKvStagingV2* out, SglangErrorV1* err);
    void release(uint64_t handle) noexcept;
    int32_t export_async(KvTransferSpec spec, SglangErrorV1* err);
    int32_t import_async(KvTransferSpec spec, SglangErrorV1* err);
    int32_t wait(KvWaitSpec spec, int32_t* ready_out, SglangErrorV1* err);
    void record_compute_ready(int32_t gpu_idx);
    void quiesce();
    size_t device_bytes() const noexcept;
    std::shared_ptr<KvTransferImpl> impl_;
};
}
