#include "sglang/parallel/detail/rank_group.h"

#include "sglang/parallel/detail/cuda_error.h"
#include "sglang/parallel/detail/mnnvl_ar.h"

#include <nccl.h>

#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sglang::decoder {

bool MnnvlRmsQuantizeRows::supports(int count) {
    return count == size || (count >= 3 && count <= 5);
}

}

namespace sglang::decoder::parallel {
namespace {

void check_nccl(ncclResult_t status, const char* operation) {
    if (status != ncclSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + ncclGetErrorString(status));
    }
}

struct CollectiveStreams {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    bool same_capture = true;
};

CollectiveStreams validate_collective_streams(const std::vector<int>& devices,
                                              const cudaStream_t* streams, std::size_t ranks) {
    CollectiveStreams state;
    unsigned long long capture_id = 0;
    for (std::size_t rank = 0; rank < ranks; ++rank) {
        int device = -1;
        if (cudaStreamGetDevice(streams[rank], &device) != cudaSuccess || device != devices[rank]) {
            (void)cudaGetLastError();
            throw std::invalid_argument(
                "TensorParallel collectives require each rank's stream on that rank's device.");
        }
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        unsigned long long id = 0;
        if (cudaStreamGetCaptureInfo(streams[rank], &status, &id) != cudaSuccess ||
            (status != cudaStreamCaptureStatusNone && status != cudaStreamCaptureStatusActive)) {
            (void)cudaGetLastError();
            throw std::invalid_argument(
                "TensorParallel collectives require a usable stream capture state.");
        }
        if (rank == 0) {
            state.status = status;
            capture_id = id;
            if (status == cudaStreamCaptureStatusActive && id == 0) {
                state.same_capture = false;
            }
        } else {
            if (status != state.status) {
                throw std::invalid_argument(
                    "TensorParallel collectives require one capture state across ranks.");
            }
            if (status == cudaStreamCaptureStatusActive && (id == 0 || id != capture_id)) {
                state.same_capture = false;
            }
        }
    }
    return state;
}

#if defined(NCCL_MAJOR) && defined(NCCL_MINOR)
constexpr bool nccl_supports_cuda_graphs = NCCL_MAJOR > 2 || (NCCL_MAJOR == 2 && NCCL_MINOR >= 9);
#else
constexpr bool nccl_supports_cuda_graphs = false;
#endif

enum class ArFallback {
    Disabled,
    SetupUnavailable,
    Oversize,
    CaptureMismatch,
    Unaligned,
    AfterError,
};

constexpr std::size_t mnnvl_ar_hidden_width = 5120;

bool owned_capture(const SglangParallelCaptureV1* capture, const CollectiveStreams& streams,
                   std::size_t rows) {
    return capture != nullptr && capture->record != nullptr && capture->rows > 0 &&
           static_cast<std::size_t>(capture->rows) == rows && streams.same_capture &&
           streams.status == cudaStreamCaptureStatusActive;
}

}

struct RankGroup::State {
    std::vector<int> devices;
    std::vector<ncclComm_t> comms;
    bool failed = false;
    bool closing = false;

    std::unique_ptr<MnnvlAllReduce> mnnvl;
    bool mnnvl_sticky = false;

    bool mnnvl_active_mirror = false;

    std::array<TpArRankCounters, SGLANG_PARALLEL_MAX_RANKS> ar_counters{};
    std::map<std::size_t, SglangParallelWidthCountersV1> ar_widths;

    template <typename Enqueue>
    ncclResult_t run_group(const char* operation, const Enqueue& enqueue);

    void enqueue_nccl_allreduce(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                                std::size_t count);
    bool bump_transport_width(std::size_t count, bool vendor, std::size_t calls = 1);
    void record_nccl_success(std::size_t count, ArFallback reason);
    ArFallback vendor_fallback_reason(std::size_t count, const CollectiveStreams& capture_state,
                                      bool two_shot) const;
    bool vendor_allreduce(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                          std::size_t count, const CollectiveStreams& capture_state, bool two_shot,
                          const MnnvlRmsQuantizeRows* rms_rows = nullptr,
                          const __nv_bfloat16* const* gains = nullptr);
    template <typename Submit> bool submit_vendor(const Submit& submit);
    void note_vendor_failure();
    void record_vendor_success(std::size_t count, bool two_shot, std::size_t calls = 1);
    void close_comms();
};

void RankGroup::State::close_comms() {
    const CallerDevice device_scope;
    for (std::size_t rank = 0; rank < comms.size(); ++rank) {
        auto& comm = comms[rank];
        if (comm == nullptr)
            continue;
        select_device(devices[rank], "Select a rank for NCCL teardown");
        ncclResult_t asynchronous = ncclSuccess;
        const auto polled = ncclCommGetAsyncError(comm, &asynchronous);
        const bool abort = failed || polled != ncclSuccess || asynchronous != ncclSuccess;
        check_nccl(abort ? ncclCommAbort(comm) : ncclCommDestroy(comm),
                   "Release a rank's NCCL communicator");
        comm = nullptr;
    }
}

template <typename Enqueue>
ncclResult_t RankGroup::State::run_group(const char* operation, const Enqueue& enqueue) {
    const auto start = ncclGroupStart();
    if (start != ncclSuccess) {
        failed = true;
        check_nccl(start, operation);
    }
    try {
        const CallerDevice caller;
        for (std::size_t rank = 0; rank < devices.size(); ++rank) {
            select_device(devices[rank], "Select a tensor-parallel device");
            enqueue(rank);
        }
    } catch (...) {
        (void)ncclGroupEnd();
        failed = true;
        throw;
    }
    const auto status = ncclGroupEnd();
    if (status != ncclSuccess)
        failed = true;
    return status;
}

void RankGroup::State::enqueue_nccl_allreduce(__nv_bfloat16* const buffers[],
                                              const cudaStream_t streams[], std::size_t count) {
    const auto status = run_group("Open the NCCL operation group", [&](std::size_t rank) {
        check_nccl(ncclAllReduce(buffers[rank], buffers[rank], count, ncclBfloat16, ncclSum,
                                 comms[rank], streams[rank]),
                   "Enqueue the NCCL BF16 allreduce");
    });
    check_nccl(status, "Close the NCCL operation group");
}

bool RankGroup::State::bump_transport_width(std::size_t count, bool vendor, std::size_t calls) {
    const auto payload = count * sizeof(__nv_bfloat16);
    const auto [entry, inserted] = ar_widths.try_emplace(count);
    auto& width = entry->second;
    width.width = count;
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        if (vendor) {
            width.mnnvl_calls_total[rank] += calls;
        } else {
            width.nccl_calls_total[rank] += calls;
        }
        width.bytes_payload_total[rank] += calls * payload;
    }
    return inserted;
}

void RankGroup::State::record_nccl_success(std::size_t count, ArFallback reason) {
    const auto payload = count * sizeof(__nv_bfloat16);
    std::uint64_t TpArRankCounters::* reason_counter = nullptr;
    switch (reason) {
    case ArFallback::Disabled:
        reason_counter = &TpArRankCounters::ar_fallback_disabled_total;
        break;
    case ArFallback::SetupUnavailable:
        reason_counter = &TpArRankCounters::ar_fallback_setup_unavailable_total;
        break;
    case ArFallback::Oversize:
        reason_counter = &TpArRankCounters::ar_fallback_oversize_total;
        break;
    case ArFallback::CaptureMismatch:
        reason_counter = &TpArRankCounters::ar_fallback_capture_mismatch_total;
        break;
    case ArFallback::Unaligned:
        reason_counter = &TpArRankCounters::ar_fallback_unaligned_total;
        break;
    case ArFallback::AfterError:
        reason_counter = &TpArRankCounters::ar_fallback_after_error_total;
        break;
    }
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        TpArRankCounters& counter = ar_counters[rank];
        ++counter.ar_calls_total;
        ++counter.ar_nccl_total;
        ++(counter.*reason_counter);
        counter.ar_bytes_payload_total += payload;
        counter.ar_bytes_aggregated_total += payload * devices.size();
    }
    const bool first = bump_transport_width(count, false);
    mnnvl_active_mirror = mnnvl != nullptr && !mnnvl_sticky && mnnvl->healthy();
    if (first) {
        std::cerr << "tp2_transport width=" << count << " transport=nccl\n";
    }
}

ArFallback RankGroup::State::vendor_fallback_reason(std::size_t count,
                                                    const CollectiveStreams& capture_state,
                                                    bool two_shot) const {
    if (mnnvl == nullptr) {
        return ArFallback::SetupUnavailable;
    }
    if (mnnvl_sticky || !mnnvl->healthy()) {
        return ArFallback::AfterError;
    }
    if (!two_shot && (count > mnnvl->max_count() || count % mnnvl_ar_hidden_width != 0)) {
        return ArFallback::Oversize;
    }
    if (capture_state.status == cudaStreamCaptureStatusActive && !capture_state.same_capture) {
        return ArFallback::CaptureMismatch;
    }
    return ArFallback::Unaligned;
}

bool RankGroup::State::vendor_allreduce(__nv_bfloat16* const buffers[],
                                        const cudaStream_t streams[], std::size_t count,
                                        const CollectiveStreams& capture_state, bool two_shot,
                                        const MnnvlRmsQuantizeRows* rms_rows,
                                        const __nv_bfloat16* const* gains) {
    if (mnnvl == nullptr || mnnvl_sticky || !mnnvl->healthy() ||
        (!two_shot && (count > mnnvl->max_count() || count % mnnvl_ar_hidden_width != 0))) {
        return false;
    }
    if (capture_state.status == cudaStreamCaptureStatusActive && !capture_state.same_capture) {
        return false;
    }
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        if (reinterpret_cast<std::uintptr_t>(buffers[rank]) % 16 != 0) {
            return false;
        }
    }
    return submit_vendor([&] {
        if (rms_rows)
            return mnnvl->try_allreduce_rms_quantize(buffers, streams, rms_rows, gains);
        mnnvl->allreduce_bf16(buffers, streams, count, two_shot);
        return true;
    });
}

template <typename Submit> bool RankGroup::State::submit_vendor(const Submit& submit) {
    try {
        return submit();
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const CudaError&) {
        throw;
    } catch (const MnnvlArError& error) {
        if (error.peer_enqueued) {
            failed = true;
        } else {
            mnnvl_sticky = true;
        }
        note_vendor_failure();
        throw;
    } catch (...) {
        failed = true;
        note_vendor_failure();
        throw;
    }
}

void RankGroup::State::note_vendor_failure() {
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        ++ar_counters[rank].ar_vendor_failed_total;
    }
    mnnvl_active_mirror = false;
}

void RankGroup::State::record_vendor_success(std::size_t count, bool two_shot, std::size_t calls) {
    const auto payload = count * sizeof(__nv_bfloat16);
    const auto transport = two_shot ? &TpArRankCounters::ar_mnnvl_twoshot_total
                                    : &TpArRankCounters::ar_mnnvl_oneshot_total;
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        TpArRankCounters& counter = ar_counters[rank];
        counter.ar_calls_total += calls;
        (counter.*transport) += calls;
        counter.ar_bytes_payload_total += calls * payload;
        counter.ar_bytes_aggregated_total += calls * payload * devices.size();
    }
    const bool first = bump_transport_width(count, true, calls);
    mnnvl_active_mirror = true;
    if (first) {
        std::cerr << "tp2_transport width=" << count << " transport=mnnvl\n";
    }
}

RankGroup::RankGroup(std::vector<int> devices) : state_(std::make_unique<State>()) {
    state_->devices = std::move(devices);
}

void RankGroup::initialize(const SglangCapabilityV1& execution,
                           const std::size_t* workspace_limits) {
    const std::size_t ranks = state_->devices.size();
    if (ranks == 1)
        return;

    ncclUniqueId id{};
    check_nccl(ncclGetUniqueId(&id), "Create an NCCL communicator id");
    state_->comms.assign(ranks, nullptr);

    ncclResult_t first = ncclSuccess;
    const auto grouped =
        state_->run_group("Open the NCCL communicator group", [&](std::size_t rank) {
            const auto status = ncclCommInitRank(&state_->comms[rank], static_cast<int>(ranks), id,
                                                 static_cast<int>(rank));
            if (status != ncclSuccess && first == ncclSuccess)
                first = status;
        });
    if (first != ncclSuccess || grouped != ncclSuccess) {
        state_->failed = true;
        throw std::runtime_error(std::string("Initialize NCCL tensor-parallel communicators: ") +
                                 ncclGetErrorString(first != ncclSuccess ? first : grouped));
    }

    state_->mnnvl = std::make_unique<MnnvlAllReduce>(state_->devices);
    if (!state_->mnnvl->initialize(execution, workspace_limits))
        state_->mnnvl.reset();
    state_->mnnvl_active_mirror = state_->mnnvl != nullptr;
}

RankGroup::~RankGroup() = default;

void RankGroup::quiesce() {
    const CallerDevice device_scope;
    auto failure = cudaSuccess;
    for (const int device : state_->devices) {
        auto status = cudaSetDevice(device);
        if (status == cudaSuccess)
            status = cudaDeviceSynchronize();
        if (failure == cudaSuccess)
            failure = status;
    }
    check(failure, "Quiesce the tensor-parallel rank devices");
}

void RankGroup::close() {
    state_->closing = true;
    quiesce();
    if (state_->mnnvl) {
        state_->mnnvl->close();
        state_->mnnvl.reset();
    }
    state_->close_comms();
}

std::size_t RankGroup::workspace_bytes() const noexcept {
    return state_->mnnvl ? state_->mnnvl->workspace_bytes() : 0;
}

int RankGroup::rank_count() const noexcept {
    return static_cast<int>(state_->devices.size());
}

int RankGroup::device(int rank) const {
    if (rank < 0 || static_cast<std::size_t>(rank) >= state_->devices.size()) {
        throw std::invalid_argument("TensorParallel::device requires a rank of the group.");
    }
    return state_->devices[static_cast<std::size_t>(rank)];
}

void RankGroup::ensure_healthy() {
    if (state_->closing)
        throw std::runtime_error("The tensor-parallel group is closing.");
    if (state_->failed) {
        throw std::runtime_error("A tensor-parallel collective failed earlier.");
    }
    for (ncclComm_t comm : state_->comms) {
        ncclResult_t asynchronous = ncclSuccess;
        const ncclResult_t polled = ncclCommGetAsyncError(comm, &asynchronous);
        if (polled != ncclSuccess || asynchronous != ncclSuccess) {
            state_->failed = true;
            throw std::runtime_error(
                std::string("A tensor-parallel collective failed asynchronously: ") +
                ncclGetErrorString(polled != ncclSuccess ? polled : asynchronous));
        }
    }
}

void RankGroup::warm_nccl(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                          std::size_t count) {
    for (int rank = 0; rank < rank_count(); ++rank) {
        if (buffers[rank] == nullptr || streams[rank] == nullptr || count == 0)
            throw std::invalid_argument("NCCL warmup requires a buffer and stream for every rank.");
    }
    ensure_healthy();
    validate_collective_streams(state_->devices, streams, state_->devices.size());
    if (rank_count() == 1)
        return;
    state_->enqueue_nccl_allreduce(buffers, streams, 1);
    state_->enqueue_nccl_allreduce(buffers, streams, count);
}

TpAllReduceRoute RankGroup::allreduce_bf16(__nv_bfloat16* const buffers[],
                                           const cudaStream_t streams[], std::size_t count,
                                           const SglangParallelCaptureV1* capture) {
    const std::size_t ranks = state_->devices.size();
    if (count == 0) {
        throw std::invalid_argument(
            "TensorParallel::allreduce_bf16 requires a positive element count.");
    }
    for (std::size_t rank = 0; rank < ranks; ++rank) {
        if (buffers[rank] == nullptr || streams[rank] == nullptr) {
            throw std::invalid_argument(
                "TensorParallel::allreduce_bf16 requires a buffer and a stream for every rank.");
        }
    }
    ensure_healthy();
    const auto capture_state = validate_collective_streams(state_->devices, streams, ranks);
    if (ranks == 1)
        return TpAllReduceRoute::nccl;
    const auto rows = count / mnnvl_ar_hidden_width;
    const bool owned = capture != nullptr && capture->rows != 0;
    if (owned && !owned_capture(capture, capture_state, rows))
        throw CudaError(cudaErrorNotSupported, "Capture TP verification rank pair");
    const bool two_shot = (owned || capture_state.status == cudaStreamCaptureStatusNone) &&
                          supports_mnnvl_twoshot(count);
    if (state_->vendor_allreduce(buffers, streams, count, capture_state, two_shot)) {
        if (owned)
            capture->record(capture->context, two_shot ? 1 : 0);
        else
            state_->record_vendor_success(count, two_shot);
        return two_shot ? TpAllReduceRoute::mnnvl_two_shot : TpAllReduceRoute::mnnvl_one_shot;
    }
    if (owned) {
        throw CudaError(cudaErrorNotSupported, "Capture TP verification allreduce");
    }
    const ArFallback reason = state_->vendor_fallback_reason(count, capture_state, two_shot);
    state_->enqueue_nccl_allreduce(buffers, streams, count);
    state_->record_nccl_success(count, reason);
    return TpAllReduceRoute::nccl;
}

bool RankGroup::supports_mnnvl_oneshot(std::size_t count) const noexcept {
    return state_->mnnvl && !state_->closing && !state_->mnnvl_sticky && state_->mnnvl->healthy() &&
           count > 0 && count <= state_->mnnvl->max_count() && count % mnnvl_ar_hidden_width == 0;
}

bool RankGroup::supports_mnnvl_twoshot(std::size_t count) const noexcept {
    return state_->mnnvl && !state_->closing && !state_->mnnvl_sticky && state_->mnnvl->healthy() &&
           state_->mnnvl->supports_twoshot(count);
}

bool RankGroup::try_allreduce_rms_quantize(__nv_bfloat16* const buffers[],
                                           const cudaStream_t streams[],
                                           const MnnvlRmsQuantizeRows rows[],
                                           const __nv_bfloat16* const gains[],
                                           const SglangParallelCaptureV1* capture_binding) {
    ensure_healthy();
    if (!state_->mnnvl || state_->mnnvl_sticky || !state_->mnnvl->healthy() ||
        streams[0] == nullptr || streams[1] == nullptr)
        return false;
    const auto width = rows[0].count;
    if (!MnnvlRmsQuantizeRows::supports(width) || rows[1].count != width)
        return false;
    const std::size_t count = width * mnnvl_ar_hidden_width;
    const auto capture = validate_collective_streams(state_->devices, streams, 2);
    const bool owned = owned_capture(capture_binding, capture, width);
    if ((capture.status != cudaStreamCaptureStatusNone && !owned) ||
        !state_->vendor_allreduce(buffers, streams, count, capture, false, rows, gains)) {
        return false;
    }
    if (owned)
        capture_binding->record(capture_binding->context, 0);
    else
        state_->record_vendor_success(count, false);
    return true;
}

template <int Width>
bool RankGroup::try_allreduce_rms_quantize_wide(__nv_bfloat16* const buffers[],
                                                const cudaStream_t streams[],
                                                const MnnvlWideRmsQuantizeRows<Width> rows[],
                                                const __nv_bfloat16* const gains[],
                                                const SglangParallelCaptureV1* capture_binding) {
    ensure_healthy();
    if (!state_->mnnvl || state_->mnnvl_sticky || !state_->mnnvl->healthy() ||
        streams[0] == nullptr || streams[1] == nullptr)
        return false;
    const auto capture = validate_collective_streams(state_->devices, streams, 2);
    const bool owned = owned_capture(capture_binding, capture, Width);
    if (capture.status != cudaStreamCaptureStatusNone && !owned)
        return false;
    if (!state_->submit_vendor([&] {
            return state_->mnnvl->try_allreduce_rms_quantize_wide(buffers, streams, rows, gains);
        }))
        return false;
    constexpr std::size_t count = Width * mnnvl_ar_hidden_width;
    if (owned)
        capture_binding->record(capture_binding->context, 0);
    else
        state_->record_vendor_success(count, false);
    return true;
}

template bool RankGroup::try_allreduce_rms_quantize_wide<40>(__nv_bfloat16* const[],
                                                             const cudaStream_t[],
                                                             const MnnvlWideRmsQuantizeRows<40>[],
                                                             const __nv_bfloat16* const[],
                                                             const SglangParallelCaptureV1*);
template bool RankGroup::try_allreduce_rms_quantize_wide<80>(__nv_bfloat16* const[],
                                                             const cudaStream_t[],
                                                             const MnnvlWideRmsQuantizeRows<80>[],
                                                             const __nv_bfloat16* const[],
                                                             const SglangParallelCaptureV1*);

void RankGroup::snapshot_transport(const SglangParallelCounterSinkV1& sink) const {
    const SglangParallelCounterInfoV1 info{
        rank_count(),
        1,
        state_->mnnvl_active_mirror ? 1 : 0,
        state_->ar_widths.size(),
    };
    if (sink.begin(sink.context, &info, state_->ar_counters.data()) != 0) {
        throw std::runtime_error("The tensor-parallel counter sink rejected the snapshot.");
    }
    for (const auto& [width, entry] : state_->ar_widths) {
        if (sink.width(sink.context, &entry) != 0)
            throw std::runtime_error("The tensor-parallel counter sink rejected the width.");
    }
}

void RankGroup::allgather_bf16(const __nv_bfloat16* const input[], __nv_bfloat16* const output[],
                               const cudaStream_t streams[], std::size_t rank_elements) {
    const std::size_t ranks = state_->devices.size();
    if (rank_elements == 0) {
        throw std::invalid_argument("TensorParallel::allgather_bf16 requires a positive count.");
    }
    for (std::size_t rank = 0; rank < ranks; ++rank) {
        if (input[rank] == nullptr || output[rank] == nullptr || streams[rank] == nullptr) {
            throw std::invalid_argument("TensorParallel::allgather_bf16 requires rank buffers.");
        }
    }
    ensure_healthy();
    validate_collective_streams(state_->devices, streams, ranks);
    if (ranks == 1) {
        if (input[0] != output[0]) {
            const CallerDevice device_scope;
            select_device(device(0), "Select the rank for BF16 allgather");
            check(cudaMemcpyAsync(output[0], input[0], rank_elements * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, streams[0]),
                  "Copy the single rank's BF16 allgather");
        }
        return;
    }
    const auto status = state_->run_group("Open NCCL allgather group", [&](std::size_t rank) {
        check_nccl(ncclAllGather(input[rank], output[rank], rank_elements, ncclBfloat16,
                                 state_->comms[rank], streams[rank]),
                   "Enqueue NCCL BF16 allgather");
    });
    check_nccl(status, "Close NCCL allgather group");
}

void RankGroup::broadcast_int32(std::int32_t* const buffers[], const cudaStream_t streams[],
                                std::size_t count, int root) {
    const std::size_t ranks = state_->devices.size();
    if (count == 0) {
        throw std::invalid_argument(
            "TensorParallel::broadcast_int32 requires a positive element count.");
    }
    if (root < 0 || static_cast<std::size_t>(root) >= ranks) {
        throw std::invalid_argument(
            "TensorParallel::broadcast_int32 requires a rank of the group as root.");
    }
    for (std::size_t rank = 0; rank < ranks; ++rank) {
        if (buffers[rank] == nullptr || streams[rank] == nullptr) {
            throw std::invalid_argument(
                "TensorParallel::broadcast_int32 requires a buffer and a stream for every rank.");
        }
    }
    ensure_healthy();
    validate_collective_streams(state_->devices, streams, ranks);
    if (ranks == 1)
        return;

    const auto status = state_->run_group("Open the NCCL operation group", [&](std::size_t rank) {
        check_nccl(ncclBroadcast(buffers[rank], buffers[rank], count, ncclInt32, root,
                                 state_->comms[rank], streams[rank]),
                   "Enqueue the NCCL int32 broadcast");
    });
    check_nccl(status, "Close the NCCL operation group");
}

bool RankGroup::graph_eligible() const noexcept {
    return rank_count() == 1 || nccl_supports_cuda_graphs;
}

bool RankGroup::fused_graph_eligible() const noexcept {
    return !state_->closing && !state_->failed && !state_->mnnvl_sticky && state_->mnnvl &&
           state_->mnnvl->healthy();
}

void RankGroup::record_fused_graph_replay(int rows, int collectives, int two_shot) {
    if (rows <= 0 || collectives < 0 || two_shot < 0 || two_shot > collectives)
        throw std::invalid_argument("Invalid TP verification replay statistics.");
    const auto [count, one_shot] = std::pair{rows * mnnvl_ar_hidden_width, collectives - two_shot};
    if (one_shot != 0)
        state_->record_vendor_success(count, false, one_shot);
    if (two_shot != 0)
        state_->record_vendor_success(count, true, two_shot);
}

void RankGroup::fail_fused_graph_replay() noexcept {
    state_->failed = true;
}

}
