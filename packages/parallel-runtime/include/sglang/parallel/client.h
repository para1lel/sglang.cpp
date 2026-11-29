#pragma once

#include "sglang/parallel/api.h"
#include "sglang/parallel/counters.h"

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
    using Row = SglangParallelRmsRowV1;

    int count;
    Row entries[size];

    static bool supports(int count);
};

template <int Width> struct MnnvlWideRmsQuantizeRows {
    static_assert(Width == 40 || Width == 80);
    static constexpr int size = Width;

    MnnvlRmsQuantizeRows::Row entries[size];
};

enum class TpAllReduceRoute {
    nccl = SGLANG_PARALLEL_NCCL,
    mnnvl_one_shot = SGLANG_PARALLEL_MNNVL_ONESHOT,
    mnnvl_two_shot = SGLANG_PARALLEL_MNNVL_TWOSHOT,
};

class TensorParallel {
  public:
    using ThrowCudaError = void (*)(int status, const char* message);
    using RecordCapture = void (*)(cudaStream_t stream, bool two_shot);

    static std::array<int, 2> place(const SglangCapabilityV1& capability, int primary, int ranks);
    static std::unique_ptr<TensorParallel> create(const SglangCapabilityV1& capability,
                                                  const int* devices, int ranks,
                                                  const std::size_t* workspace_limits = nullptr,
                                                  ThrowCudaError cuda_error = nullptr);
    ~TensorParallel();

    TensorParallel(const TensorParallel&) = delete;
    TensorParallel& operator=(const TensorParallel&) = delete;
    TensorParallel(TensorParallel&&) = delete;
    TensorParallel& operator=(TensorParallel&&) = delete;

    int rank_count() const noexcept;
    int device(int rank) const;
    void quiesce();
    void warm_nccl(__nv_bfloat16* const buffers[], const cudaStream_t streams[], std::size_t count);
    TpAllReduceRoute allreduce_bf16(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                                    std::size_t count,
                                    std::optional<int> capture_rows = std::nullopt,
                                    RecordCapture record = nullptr);
    void allgather_bf16(const __nv_bfloat16* const input[], __nv_bfloat16* const output[],
                        const cudaStream_t streams[], std::size_t rank_elements);
    void broadcast_int32(std::int32_t* const buffers[], const cudaStream_t streams[],
                         std::size_t count, int root);
    bool try_allreduce_rms_quantize(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                                    const MnnvlRmsQuantizeRows rows[],
                                    const __nv_bfloat16* const gains[], int capture_rows = 0,
                                    RecordCapture record = nullptr);
    template <int Width>
    bool try_allreduce_rms_quantize_wide(__nv_bfloat16* const buffers[],
                                         const cudaStream_t streams[],
                                         const MnnvlWideRmsQuantizeRows<Width> rows[],
                                         const __nv_bfloat16* const gains[], int capture_rows = 0,
                                         RecordCapture record = nullptr);

    bool supports_mnnvl_oneshot(std::size_t count) const noexcept;
    bool supports_mnnvl_twoshot(std::size_t count) const noexcept;
    bool graph_eligible() const noexcept;
    bool fused_graph_eligible() const noexcept;
    void record_fused_graph_replay(int rows, int collectives, int two_shot);
    void fail_fused_graph_replay() noexcept;
    void snapshot_transport(TpArCounters& out) const;

  private:
    TensorParallel(const SglangCapabilityV1& capability, ThrowCudaError cuda_error);
    void require(int result, const SglangErrorV1& error) const;
    bool try_rms(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                 const SglangParallelRmsRowV1* const rows[], int row_count,
                 const __nv_bfloat16* const gains[], int capture_rows, RecordCapture record);

    const SglangParallelV1* api_;
    void* context_;
    ThrowCudaError cuda_error_;
    SglangParallelGroupV1* group_ = nullptr;
    SglangParallelInfoV1 info_{};
};

}
