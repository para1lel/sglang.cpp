#include "sglang/parallel/dep_api.h"
#include "sglang/parallel/detail/runtime.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace sglang::decoder::parallel {
CudaError::CudaError(cudaError_t s, const char* op)
    : std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s)),
      status(static_cast<int>(s)) {
}
void check(cudaError_t s, const char* op) {
    if (s != cudaSuccess)
        throw CudaError(s, op);
}
void select_device(int dev, const char* op) {
    check(cudaSetDevice(dev), op);
}
void check_nccl(ncclResult_t s, const char* op) {
    if (s != ncclSuccess)
        throw std::runtime_error(std::string(op) + ": " + ncclGetErrorString(s));
}
std::vector<int> validate_devices(const int* devs, std::size_t n, const char* label) {
    if (devs == nullptr)
        throw std::invalid_argument(std::string(label) + " device list is null.");
    int cnt = 0;
    check(cudaGetDeviceCount(&cnt), "Query visible CUDA devices");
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
}

namespace {
using namespace sglang::decoder::parallel;
void req(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
void check_dep(const SglangDepGroupV1& g, const SglangDepRankExchangeV1* ranks) {
    req(ranks != nullptr, "DEP exchange descriptor is null.");
    for (int r = 0; r < SGLANG_DEP_RANKS; ++r) {
        int dev = -1;
        req(ranks[r].stream != nullptr, "DEP rank stream is null.");
        check(cudaStreamGetDevice(ranks[r].stream, &dev), "Query DEP stream device");
        req(dev == g.devices[r], "DEP stream belongs to another CUDA device.");
        for (int p = 0; p < SGLANG_DEP_RANKS; ++p) {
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

SglangDepGroupV1::SglangDepGroupV1(const int* devs, std::size_t n) {
    req(n == SGLANG_DEP_RANKS, "DEP requires 4 devices.");
    const auto v = validate_devices(devs, n, "DEP");
    std::copy_n(v.begin(), SGLANG_DEP_RANKS, devices.begin());
    const CallerDevice scope;
    if (const auto s = ncclCommInitAll(comms.data(), SGLANG_DEP_RANKS, devices.data());
        s != ncclSuccess)
        comms.fill(nullptr), check_nccl(s, "Initialize DEP NCCL communicators");
}
SglangDepGroupV1::~SglangDepGroupV1() {
    close();
}
void SglangDepGroupV1::exchange(const SglangDepRankExchangeV1* ranks) {
    if (failed)
        throw std::runtime_error("DEP group failed earlier.");
    check_dep(*this, ranks);
    const CallerDevice scope;
    for (int r = 0; r < SGLANG_DEP_RANKS; ++r)
        if (const auto& s = ranks[r].peers[r]; s.send_bytes != 0 && s.send != s.receive)
            select_device(devices[r], "Select DEP rank"),
                check(cudaMemcpyAsync(s.receive, s.send, s.send_bytes, cudaMemcpyDeviceToDevice,
                                      ranks[r].stream),
                      "Copy DEP local partition");
    bool in = false;
    try {
        check_nccl(ncclGroupStart(), "Start DEP NCCL group"), in = true;
        for (int r = 0; r < SGLANG_DEP_RANKS; ++r) {
            select_device(devices[r], "Select DEP rank for NCCL");
            for (int p = 0; p < SGLANG_DEP_RANKS; ++p) {
                if (p == r)
                    continue;
                const auto& x = ranks[r].peers[p];
                if (x.send_bytes != 0)
                    check_nccl(
                        ncclSend(x.send, x.send_bytes, ncclUint8, p, comms[r], ranks[r].stream),
                        "Enqueue DEP NCCL send");
                if (x.receive_bytes != 0)
                    check_nccl(ncclRecv(x.receive, x.receive_bytes, ncclUint8, p, comms[r],
                                        ranks[r].stream),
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
void SglangDepGroupV1::quiesce() {
    if (failed)
        return;
    const CallerDevice scope;
    for (const int dev : devices)
        select_device(dev, "Select DEP rank"),
            check(cudaDeviceSynchronize(), "Synchronize DEP rank");
}
void SglangDepGroupV1::close() noexcept {
    destroy_comms(devices.data(), comms.data(), SGLANG_DEP_RANKS, failed, false);
}
