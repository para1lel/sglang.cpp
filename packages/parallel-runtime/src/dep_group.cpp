#include "sglang/parallel/detail/dep_group.h"

#include "sglang/parallel/detail/cuda_error.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <string>
#include <thread>

using sglang::decoder::parallel::CallerDevice;
using sglang::decoder::parallel::check;
using sglang::decoder::parallel::select_device;

namespace {

void check_nccl(ncclResult_t status, const char* operation) {
    if (status != ncclSuccess)
        throw std::runtime_error(std::string(operation) + ": " + ncclGetErrorString(status));
}

}

SglangDepGroupV1::SglangDepGroupV1(const int32_t* devices) {
    std::copy_n(devices, SGLANG_DEP_RANKS, devices_.begin());
}

void SglangDepGroupV1::initialize() {
    const CallerDevice caller;
    for (const int device : devices_)
        select_device(device, "Select a DEP rank device for NCCL initialization");
    const auto status = ncclCommInitAll(comms_.data(), SGLANG_DEP_RANKS, devices_.data());
    failed_ = status != ncclSuccess;
    check_nccl(status, "Initialize DEP rank communicators");
}

void SglangDepGroupV1::validate_stream(int rank, SglangParallelStreamV1 stream) const {
    if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
        throw std::invalid_argument("DEP exchange requires an explicit CUDA stream per rank.");
    if (streams_[rank] != nullptr && stream != streams_[rank])
        throw std::invalid_argument("DEP exchange streams stay bound until quiescence.");
    if (streams_[rank] == nullptr) {
        int device = -1;
        check(cudaStreamGetDevice(stream, &device), "Read the DEP exchange stream device");
        if (device != devices_[rank])
            throw std::invalid_argument("The DEP exchange stream is on the wrong device.");
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capture), "Read DEP exchange stream capture status");
    if (capture != cudaStreamCaptureStatusNone)
        throw std::invalid_argument("DEP exchange requires eager CUDA streams.");
}

bool SglangDepGroupV1::validate(const SglangDepRankExchangeV1* ranks) const {
    bool remote = false;
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        validate_stream(rank, ranks[rank].stream);
        for (int peer = 0; peer < SGLANG_DEP_RANKS; ++peer) {
            const auto& transfer = ranks[rank].peers[peer];
            if (transfer.send_bytes != ranks[peer].peers[rank].receive_bytes)
                throw std::invalid_argument(
                    "DEP exchange send and receive byte counts must match.");
            if ((transfer.send_bytes != 0 && transfer.send == nullptr) ||
                (transfer.receive_bytes != 0 && transfer.receive == nullptr))
                throw std::invalid_argument(
                    "DEP exchange requires buffers for nonempty transfers.");
            remote |= rank != peer && transfer.send_bytes != 0;
        }
    }
    return remote;
}

void SglangDepGroupV1::enqueue_remote(const SglangDepRankExchangeV1* ranks) {
    check_nccl(ncclGroupStart(), "Open the NCCL DEP exchange");
    auto first = ncclSuccess;
    try {
        for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
            select_device(devices_[rank], "Select a DEP rank for remote exchange");
            const auto& exchange = ranks[rank];
            for (int peer = 0; peer < SGLANG_DEP_RANKS; ++peer) {
                if (peer == rank)
                    continue;
                const auto& transfer = exchange.peers[peer];
                if (transfer.send_bytes != 0) {
                    const auto status = ncclSend(transfer.send, transfer.send_bytes, ncclUint8,
                                                 peer, comms_[rank], exchange.stream);
                    if (first == ncclSuccess)
                        first = status;
                }
                if (transfer.receive_bytes != 0) {
                    const auto status = ncclRecv(transfer.receive, transfer.receive_bytes,
                                                 ncclUint8, peer, comms_[rank], exchange.stream);
                    if (first == ncclSuccess)
                        first = status;
                }
            }
        }
    } catch (...) {
        (void)ncclGroupEnd();
        throw;
    }
    const auto end = ncclGroupEnd();
    check_nccl(first, "Enqueue an NCCL DEP peer transfer");
    check_nccl(end, "Submit the NCCL DEP exchange");
}

void SglangDepGroupV1::exchange(const SglangDepRankExchangeV1* ranks) {
    if (failed_)
        throw std::runtime_error("The DEP exchange group has failed.");
    const bool remote = validate(ranks);
    const CallerDevice caller;
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank)
        streams_[rank] = ranks[rank].stream;
    try {
        check_async();
        for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
            const auto& self = ranks[rank].peers[rank];
            if (self.send_bytes == 0 || self.send == self.receive)
                continue;
            select_device(devices_[rank], "Select a DEP rank for local exchange");
            check(cudaMemcpyAsync(self.receive, self.send, self.send_bytes,
                                  cudaMemcpyDeviceToDevice, streams_[rank]),
                  "Enqueue a DEP local transfer");
        }
        if (remote)
            enqueue_remote(ranks);
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void SglangDepGroupV1::check_async() const {
    for (auto* const comm : comms_) {
        if (comm == nullptr)
            continue;
        ncclResult_t asynchronous = ncclSuccess;
        check_nccl(ncclCommGetAsyncError(comm, &asynchronous), "Query DEP communicator status");
        check_nccl(asynchronous, "Progress the NCCL DEP exchange");
    }
}

void SglangDepGroupV1::drain(bool monitor_nccl) {
    for (;;) {
        if (monitor_nccl)
            check_async();
        bool pending = false;
        for (auto& stream : streams_) {
            if (stream == nullptr)
                continue;
            const auto status = cudaStreamQuery(stream);
            if (status == cudaErrorNotReady) {
                pending = true;
                continue;
            }
            check(status, "Quiesce a DEP rank stream");
            stream = nullptr;
        }
        if (!pending)
            return;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

void SglangDepGroupV1::release_comms(bool abort) {
    const CallerDevice caller;
    std::exception_ptr first;
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        auto& comm = comms_[rank];
        if (comm == nullptr)
            continue;
        try {
            select_device(devices_[rank], "Select a DEP rank for NCCL teardown");
            check_nccl(abort ? ncclCommAbort(comm) : ncclCommDestroy(comm),
                       "Release a DEP rank communicator");
            comm = nullptr;
        } catch (...) {
            if (!first)
                first = std::current_exception();
        }
    }
    if (first)
        std::rethrow_exception(first);
}

void SglangDepGroupV1::quiesce() {
    if (failed_) {
        release_comms(true);
        drain(false);
        return;
    }
    try {
        drain(true);
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void SglangDepGroupV1::close() {
    try {
        if (!failed_)
            quiesce();
    } catch (...) {
        failed_ = true;
    }
    if (failed_) {
        quiesce();
        return;
    }
    try {
        release_comms(false);
    } catch (...) {
        failed_ = true;
        throw;
    }
}
