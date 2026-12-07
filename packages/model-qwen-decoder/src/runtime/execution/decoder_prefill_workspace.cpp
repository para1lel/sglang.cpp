#include "sglang/decoder_prefill.h"

#include "sglang/prefill_fp8.h"
#include "sglang/runtime/backend/device_arena.h"

#include <algorithm>
#include <cstdio>

namespace sglang {
namespace {

using namespace decoder;

bool peer_setup(cudaError_t status, const char* op) {
    if (status == cudaSuccess)
        return true;
    const auto recorded = cudaGetLastError();
    if (recorded != status && !CudaError::terminal(status))
        check(recorded, op);
    const bool unavail = status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
                         status == cudaErrorInvalidValue;
    if (!unavail)
        check(status, op);
    return false;
}

cudaError_t peer_status(cudaError_t status) {
    const auto recorded = cudaGetLastError();
    return !CudaError::terminal(status) && CudaError::terminal(recorded) ? recorded : status;
}

void check_peer_sub(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        check(peer_status(status), op);
}

bool fast_prefill_peer(int device, int remote) {
    int major = 0;
    int minor = 0;
    int access = 0;
    int perf = 0;
    int atomics = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "Peer arch");
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "Peer arch");
    if (major != 10 || minor != 0)
        return false;
    check(cudaDeviceGetP2PAttribute(&access, cudaDevP2PAttrAccessSupported, device, remote),
          "Peer access");
    if (access == 0)
        return false;
    check(cudaDeviceGetP2PAttribute(&perf, cudaDevP2PAttrPerformanceRank, device, remote),
          "Peer perf");
    check(cudaDeviceGetP2PAttribute(&atomics, cudaDevP2PAttrNativeAtomicSupported, device, remote),
          "Peer atomics");
    return perf == 0 && atomics != 0;
}
}

void decoder::reclaim_prefill_workspaces(int device) {
    DeviceArena::current(device)->reclaim();
}

PrefillWorkspace::PrefillWorkspace(cudaStream_t stream, int capacity, GqaGeometry staged_geometry,
                                   PrefillStagingPlan plan)
    : stream(stream), capacity(capacity) {
    const int kvh = staged_geometry.kv_heads;
    if ((stream == nullptr) || capacity < 1 || capacity > grouped_prefill_max_rows ||
        (kvh != gqa_rank_geometry.kv_heads && kvh != gqa_full_geometry.kv_heads)) {
        throw std::invalid_argument("Invalid decoder prefill workspace");
    }
    if (capacity == 1)
        return;
    check(cudaGetLastError(), "Check CUDA state before prefill workspace");
    int device = 0;
    check(cudaStreamGetDevice(stream, &device), "Get prefill workspace device");
    arena_ = DeviceArena::current(device);
    constexpr std::size_t align = 128;
    constexpr std::size_t bpp =
        static_cast<std::size_t>(mxfp8_page_size) * mxfp8_head_dim * sizeof(__nv_bfloat16);
    static_assert(bpp % align == 0);
    const auto base = prefill_workspace_bytes(capacity);
    const auto offset = (base + align - 1) / align * align;
    const auto page_heads = [kvh](int extent) {
        const auto vis = std::clamp(extent, 0, text_attention_max_tokens);
        return static_cast<std::size_t>((vis + mxfp8_page_size - 1) / mxfp8_page_size) * kvh;
    };
    const auto alloc = [&](std::size_t ph, bool res) {
        const auto plane = ph * bpp;
        const auto vals = plane + (ph * sizeof(int));
        const auto total = plane != 0 ? offset + plane + vals : base;
        try {
            data = arena_->allocate(total);
        } catch (const CudaError& e) {
            if (e.status != cudaErrorMemoryAllocation)
                throw;
            return false;
        }
        bytes = total;
        if (plane != 0) {
            auto* keys = static_cast<std::byte*>(data) + offset;
            staging = {keys, plane, keys + plane, vals};
            resident_staging = res;
        }
        return true;
    };
    const auto pref = page_heads(plan.preferred.visible);
    const auto tail = page_heads(plan.ranked_tail_visible);
    if (tail > pref && alloc(tail, true))
        return;
    if (alloc(pref, plan.preferred.resident || (tail != 0 && tail <= pref)) || pref == 0)
        return;
    const auto fb = page_heads(plan.fallback.visible);
    if (fb != 0 && fb < pref && alloc(fb, plan.fallback.resident))
        return;
    alloc(0, false);
}

bool PrefillWorkspace::resident_gqa_staging() const {
    return resident_staging && staging.keys != nullptr;
}

bool PrefillWorkspace::allow_peer_access(int peer_device) {
    return arena_ && arena_->allows_peer_access(peer_device);
}

PrefillWorkspace::~PrefillWorkspace() {
    if (release_status_ == cudaSuccess) {
        if (const auto status = release(); status != cudaSuccess) {
            static_cast<void>(std::fputs(
                (std::string("Release prefill workspace: ") + cudaGetErrorString(status) + "\n")
                    .c_str(),
                stderr));
        }
    }
}

cudaError_t PrefillWorkspace::release() noexcept {
    if (data != nullptr && release_status_ == cudaSuccess) {
        release_status_ = arena_->release_after(data, stream);
        data = nullptr;
        staging = {};
    }
    stream = nullptr;
    return release_status_;
}

void PrefillWorkspace::close() {
    check(release(), "Release prefill workspace");
}

PrefillPeerNorm::PrefillPeerNorm() noexcept = default;

PrefillPeerNorm::~PrefillPeerNorm() {
    for (const auto& r : ranks_) {
        if (r.produced != nullptr)
            (void)cudaEventDestroy(r.produced);
        if (r.consumed != nullptr)
            (void)cudaEventDestroy(r.consumed);
    }
}

void PrefillPeerNorm::prepare(PrefillWorkspace& root, PrefillWorkspace& peer, int root_dev,
                              int peer_dev) {
    if (root_dev == peer_dev || !fast_prefill_peer(root_dev, peer_dev) ||
        !fast_prefill_peer(peer_dev, root_dev))
        return;
    ranks_ = {{{root_dev, root.stream}, {peer_dev, peer.stream}}};
    for (const auto& r : ranks_) {
        cudaStreamCaptureStatus cap{};
        check(cudaStreamIsCapturing(r.stream, &cap), "Check prefill peer stream capture");
        if (cap != cudaStreamCaptureStatusNone)
            return;
    }
    if (!root.allow_peer_access(peer_dev))
        return;
    {
        const DeviceScope scope(peer_dev);
        if (!peer.allow_peer_access(root_dev))
            return;
    }
    for (auto& r : ranks_) {
        const DeviceScope scope(r.device);
        if (!peer_setup(cudaEventCreateWithFlags(&r.produced, cudaEventDisableTiming), "Peer ev") ||
            !peer_setup(cudaEventCreateWithFlags(&r.consumed, cudaEventDisableTiming), "Peer ev"))
            return;
    }
    ready_ = true;
}

bool PrefillPeerNorm::enqueue(const std::array<PrefillPeerNormRow, 2>& norms, int rows, bool vec,
                              bool full_causal, bool full_group) const {
    if (!ready_ || rows <= 0 || rows > grouped_prefill_max_rows ||
        !aligned_prefill_peer_norm(norms[0]) || !aligned_prefill_peer_norm(norms[1]))
        return false;
    try {
        for (const auto& r : ranks_) {
            const DeviceScope scope(r.device);
            check_peer_sub(cudaEventRecord(r.produced, r.stream), "Publish prefill projection");
        }
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& r = ranks_[i];
            const DeviceScope scope(r.device);
            check_peer_sub(cudaStreamWaitEvent(r.stream, ranks_[1 - i].produced, 0), "Wait peer");
            const auto* src = norms[1 - i].branch;
            const auto st = full_causal
                                ? prefill_peer_rms_quantize(norms[i], src, r.stream)
                                : prefill_peer_rms_quantize_rows(norms[i], src, static_cast<int>(i),
                                                                 rows, vec, full_group, r.stream);
            check(st, "Reduce, normalize and quantize paired prefill");
            check_peer_sub(cudaEventRecord(r.consumed, r.stream), "Publish peer read end");
        }
        for (std::size_t i = 0; i < 2; ++i) {
            check_peer_sub(cudaStreamWaitEvent(ranks_[i].stream, ranks_[1 - i].consumed, 0),
                           "Fence peer prefill");
        }
    } catch (...) {
        cudaError_t term = cudaSuccess;
        for (const auto& r : ranks_) {
            const auto st = peer_status(cudaStreamSynchronize(r.stream));
            if (term == cudaSuccess && CudaError::terminal(st))
                term = st;
        }
        check(term, "Drain grouped prefill after failed peer submission");
        throw;
    }
    return true;
}
}
