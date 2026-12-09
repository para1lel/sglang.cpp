#pragma once

#include "sglang/abi/gpu_runtime.h"
#include "sglang/tp_ar_counters.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace sglang::decoder {

struct MnnvlRmsQuantizeRows {
    static constexpr int size = 10;
    using Row = SglangGpuRmsRowV2;
    int count;
    Row entries[size];
    static bool supports(int count);
};

template <int Width> struct MnnvlWideRmsQuantizeRows {
    static_assert(Width == 40 || Width == 80);
    static constexpr int size = Width;
    int count;
    MnnvlRmsQuantizeRows::Row entries[size];
};

enum class TpAllReduceRoute {
    nccl = SGLANG_GPU_COMM_ROUTE_NCCL,
    mnnvl_one_shot = SGLANG_GPU_COMM_ROUTE_MNNVL_ONESHOT,
    mnnvl_two_shot = SGLANG_GPU_COMM_ROUTE_MNNVL_TWOSHOT,
};

class TensorParallel {
  public:
    using ThrowCudaError = void (*)(int status, const char* message);
    using RecordCapture = void (*)(cudaStream_t stream, bool two_shot);
    static std::array<int, 2> place(const SglangCapabilityV1& cap, int pri, int ranks);
    static std::unique_ptr<TensorParallel> create(const SglangCapabilityV1& cap, const int* devs,
                                                  int ranks, const std::size_t* lim = nullptr,
                                                  ThrowCudaError ce = nullptr);
    ~TensorParallel();
    TensorParallel(const TensorParallel&) = delete;
    TensorParallel& operator=(const TensorParallel&) = delete;
    TensorParallel(TensorParallel&&) = delete;
    TensorParallel& operator=(TensorParallel&&) = delete;
    int rank_count() const noexcept;
    int device(int rank) const;
    void quiesce();
    void warm_nccl(__nv_bfloat16* const b[], const cudaStream_t s[], std::size_t n);
    TpAllReduceRoute allreduce_bf16(__nv_bfloat16* const b[], const cudaStream_t s[], std::size_t n,
                                    std::optional<int> cap_rows = std::nullopt,
                                    RecordCapture rec = nullptr);
    void allgather_bf16(const __nv_bfloat16* const in[], __nv_bfloat16* const out[],
                        const cudaStream_t s[], std::size_t n);
    bool try_allreduce_rms_quantize(__nv_bfloat16* const b[], const cudaStream_t s[],
                                    const MnnvlRmsQuantizeRows rows[],
                                    const __nv_bfloat16* const g[], int cap = 0,
                                    RecordCapture rec = nullptr);
    template <int W>
    bool try_allreduce_rms_quantize_wide(__nv_bfloat16* const b[], const cudaStream_t s[],
                                         const MnnvlWideRmsQuantizeRows<W> rows[],
                                         const __nv_bfloat16* const g[], int cap = 0,
                                         RecordCapture rec = nullptr);
    bool supports_mnnvl_oneshot(std::size_t n) const noexcept;
    bool supports_mnnvl_twoshot(std::size_t n) const noexcept;
    bool graph_eligible() const noexcept;
    bool fused_graph_eligible() const noexcept;
    void record_fused_graph_replay(int rows, int collectives, int two_shot);
    void fail_fused_graph_replay() noexcept;
    void snapshot_transport(TpArCounters& out) const;

  private:
    TensorParallel(const SglangCapabilityV1& cap, ThrowCudaError ce);
    bool try_rms(__nv_bfloat16* const b[], const cudaStream_t s[],
                 const SglangGpuRmsRowV2* const rows[], int n, const __nv_bfloat16* const gains[],
                 int cap_rows, RecordCapture rec);
    const SglangGpuRuntimeV2* api_;
    void* context_;
    ThrowCudaError cuda_error_;
    SglangGpuCommGroupV2* group_ = nullptr;
    int ranks_ = 0;
    std::array<int, 2> devices_{-1, -1};
};

}
