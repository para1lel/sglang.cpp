#include "sglang/runtime_cuda/detail/runtime.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace sglang::runtime_cuda {

CudaError::CudaError(cudaError_t s, const char* op)
    : std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s)),
      status(static_cast<int>(s)) {
}

void check_cuda(cudaError_t s, const char* op) {
    if (s != cudaSuccess)
        throw CudaError(s, op);
}

void select_device(int dev, const char* op) {
    check_cuda(cudaSetDevice(dev), op);
}

void check_nccl(ncclResult_t s, const char* op) {
    if (s != ncclSuccess)
        throw std::runtime_error(std::string(op) + ": " + ncclGetErrorString(s));
}

std::vector<int> validate_devices(const int* devs, std::size_t n, const char* label) {
    if (devs == nullptr)
        throw std::invalid_argument(std::string(label) + " device list is null.");
    int cnt = 0;
    check_cuda(cudaGetDeviceCount(&cnt), "Query visible CUDA devices");
    std::vector<int> out(devs, devs + n);
    for (std::size_t r = 0; r < n; ++r) {
        if (out[r] < 0 || out[r] >= cnt)
            throw std::invalid_argument(std::string(label) + " device index out of range.");
        if (std::find(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(r), out[r]) !=
            out.begin() + static_cast<std::ptrdiff_t>(r))
            throw std::invalid_argument(std::string(label) + " requires distinct CUDA devices.");
    }
    return out;
}

void destroy_comms(const int* devs, ncclComm_t* comms, std::size_t n, bool abort_comm,
                   bool sync_before) noexcept {
    const CallerDevice scope;
    for (std::size_t r = 0; r < n; ++r) {
        if (comms[r] == nullptr)
            continue;
        if (cudaSetDevice(devs[r]) == cudaSuccess && sync_before && !abort_comm)
            (void)cudaDeviceSynchronize();
        (void)(abort_comm ? ncclCommAbort(comms[r]) : ncclCommDestroy(comms[r]));
        comms[r] = nullptr;
    }
}

std::size_t round_up(std::size_t v, std::size_t a) {
    return a == 0 ? v : ((v + a - 1) / a) * a;
}

CallerDevice::CallerDevice() noexcept {
    if (cudaGetDevice(&dev_) != cudaSuccess)
        dev_ = -1;
}

CallerDevice::~CallerDevice() noexcept {
    if (dev_ >= 0)
        (void)cudaSetDevice(dev_);
}

namespace {

void req(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}

bool valid_dep_ranks(std::size_t n) noexcept {
    return n == 2 || n == 4 || n == 8;
}

void check_dep(const int* devs, std::size_t group_ranks, const SglangGpuDepRankExchangeV2* ranks,
               std::size_t n) {
    req(ranks != nullptr && n == group_ranks && valid_dep_ranks(n),
        "DEP exchange descriptor is invalid.");
    for (std::size_t r = 0; r < n; ++r) {
        int dev = -1;
        req(ranks[r].stream != nullptr, "DEP rank stream is null.");
        check_cuda(cudaStreamGetDevice(ranks[r].stream, &dev), "Query DEP stream device");
        req(dev == devs[r], "DEP stream belongs to another CUDA device.");
        for (std::size_t p = 0; p < n; ++p) {
            const auto& x = ranks[r].peers[p];
            req((x.send_bytes == 0 || x.send != nullptr) &&
                    (x.receive_bytes == 0 || x.receive != nullptr),
                "DEP exchange buffer is null.");
            req(x.send_bytes == ranks[p].peers[r].receive_bytes,
                "DEP send and receive byte counts must match.");
        }
    }
}
}

void dep_exchange_comms(const int* devs, const ncclComm_t* comms, std::size_t group_ranks,
                        bool& failed, const SglangGpuDepRankExchangeV2* ranks,
                        std::size_t rank_count) {
    if (failed)
        throw std::runtime_error("DEP group failed earlier.");
    check_dep(devs, group_ranks, ranks, rank_count);
    const CallerDevice scope;
    for (std::size_t r = 0; r < rank_count; ++r)
        if (const auto& s = ranks[r].peers[r]; s.send_bytes != 0 && s.send != s.receive)
            select_device(devs[r], "Select DEP rank"),
                check_cuda(cudaMemcpyAsync(s.receive, s.send, s.send_bytes,
                                           cudaMemcpyDeviceToDevice, ranks[r].stream),
                           "Copy DEP local partition");
    bool in = false;
    try {
        check_nccl(ncclGroupStart(), "Start DEP NCCL group"), in = true;
        for (std::size_t r = 0; r < rank_count; ++r) {
            select_device(devs[r], "Select DEP rank for NCCL");
            for (std::size_t p = 0; p < rank_count; ++p) {
                if (p == r)
                    continue;
                const auto& x = ranks[r].peers[p];
                if (x.send_bytes != 0)
                    check_nccl(ncclSend(x.send, x.send_bytes, ncclUint8, static_cast<int>(p),
                                        comms[r], ranks[r].stream),
                               "Enqueue DEP NCCL send");
                if (x.receive_bytes != 0)
                    check_nccl(ncclRecv(x.receive, x.receive_bytes, ncclUint8, static_cast<int>(p),
                                        comms[r], ranks[r].stream),
                               "Enqueue DEP NCCL receive");
            }
        }
        in = false, check_nccl(ncclGroupEnd(), "End DEP NCCL group");
    } catch (...) {
        if (in)
            (void)ncclGroupEnd();
        failed = true;
        throw;
    }
}

DepGroup::DepGroup(const int* devs, std::size_t n) : num_ranks(n) {
    req(valid_dep_ranks(n), "DEP requires 2, 4, or 8 devices.");
    const auto v = validate_devices(devs, n, "DEP");
    std::copy_n(v.begin(), n, devices.begin());
    const CallerDevice scope;
    if (const auto s = ncclCommInitAll(comms.data(), static_cast<int>(n), devices.data());
        s != ncclSuccess)
        comms.fill(nullptr), check_nccl(s, "Initialize DEP NCCL communicators");
}

DepGroup::~DepGroup() {
    close();
}

void DepGroup::exchange(const SglangGpuDepRankExchangeV2* ranks, std::size_t rank_count) {
    dep_exchange_comms(devices.data(), comms.data(), num_ranks, failed, ranks, rank_count);
}

void DepGroup::quiesce() {
    if (failed)
        return;
    const CallerDevice scope;
    for (std::size_t r = 0; r < num_ranks; ++r)
        select_device(devices[r], "Select DEP rank"),
            check_cuda(cudaDeviceSynchronize(), "Synchronize DEP rank");
}

void DepGroup::close() noexcept {
    destroy_comms(devices.data(), comms.data(), num_ranks, failed, false);
}

}
