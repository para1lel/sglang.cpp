#include "sglang/execution_cuda/detail/arena.h"
#include "sglang/sequence_cache_api.h"

#include <cstdio>
#include <iterator>
#include <utility>

namespace sglang::execution {

void report(cudaError_t status, const char* operation) noexcept {
    if (status != cudaSuccess) {
        static_cast<void>(std::fputs(operation, stderr));
        static_cast<void>(std::fputs(": ", stderr));
        static_cast<void>(std::fputs(cudaGetErrorString(status), stderr));
        static_cast<void>(std::fputc('\n', stderr));
    }
}

ArenaDevice::ArenaDevice(int device) noexcept {
    status = cudaGetDevice(&previous_);
    if (status == cudaSuccess && previous_ != device) {
        status = cudaSetDevice(device);
        switched_ = status == cudaSuccess;
    }
}

ArenaDevice::~ArenaDevice() {
    if (switched_)
        report(cudaSetDevice(previous_), "Restore device after CUDA arena operation");
}

ArenaLoanStream::ArenaLoanStream() noexcept = default;

ArenaLoanStream::~ArenaLoanStream() {
    if (maintenance == nullptr)
        return;
    const ArenaDevice selected(arena->device());
    const auto status =
        selected.status == cudaSuccess ? cudaStreamDestroy(maintenance) : selected.status;
    arena->report_cleanup_error(status);
    report(status, "Destroy CUDA checkpoint loan stream");
}

namespace {

cudaError_t prepare(ArenaLoanStream& stream, const SglangCacheLoanCopyRankV1& copy) {
    const ArenaDevice selected(stream.arena->device());
    if (selected.status != cudaSuccess)
        return selected.status;
    stream.copy = static_cast<cudaStream_t>(copy.stream);
    if (stream.copy == nullptr) {
        if (stream.maintenance == nullptr) {
            const auto status =
                cudaStreamCreateWithFlags(&stream.maintenance, cudaStreamNonBlocking);
            if (status != cudaSuccess)
                return status;
        }
        stream.copy = stream.maintenance;
    }
    cudaStreamCaptureStatus capturing{};
    const auto status = cudaStreamIsCapturing(stream.copy, &capturing);
    if (status != cudaSuccess)
        return status;
    return capturing == cudaStreamCaptureStatusNone ? cudaSuccess
                                                    : cudaErrorStreamCaptureUnsupported;
}

cudaError_t enqueue(ArenaLoanStream& stream, const SglangCacheLoanCopyRankV1& copy) {
    const ArenaDevice selected(stream.arena->device());
    if (selected.status != cudaSuccess)
        return selected.status;
    for (std::size_t plane = 0; plane < std::size(copy.bytes); ++plane) {
        const auto bytes = copy.bytes[plane];
        if (bytes == 0)
            continue;
        stream.pending = true;
        const auto status = cudaMemcpyAsync(copy.destinations[plane], copy.sources[plane], bytes,
                                            cudaMemcpyDeviceToDevice, stream.copy);
        if (status != cudaSuccess)
            return status;
    }
    return cudaSuccess;
}

cudaError_t fence(const ArenaLoanStream& stream) {
    const ArenaDevice selected(stream.arena->device());
    return selected.status == cudaSuccess ? cudaStreamSynchronize(stream.copy) : selected.status;
}

}

cudaError_t copy_checkpoint_ranks(std::span<ArenaLoanStream> streams,
                                  const SglangCacheLoanCopyRankV1* copies, int32_t& complete) {
    complete = 1;
    for (std::size_t rank = 0; rank < streams.size(); ++rank) {
        const auto status = prepare(streams[rank], copies[rank]);
        if (status != cudaSuccess)
            return status;
    }

    auto result = cudaSuccess;
    for (std::size_t rank = 0; rank < streams.size() && result == cudaSuccess; ++rank)
        result = enqueue(streams[rank], copies[rank]);
    for (auto& stream : streams) {
        if (!stream.pending)
            continue;
        const auto status = fence(stream);
        stream.pending = status != cudaSuccess;
        if (stream.pending && result == cudaSuccess)
            result = status;
    }
    for (auto& stream : streams) {
        if (std::exchange(stream.pending, false) && fence(stream) != cudaSuccess)
            complete = 0;
    }
    return result;
}

}
