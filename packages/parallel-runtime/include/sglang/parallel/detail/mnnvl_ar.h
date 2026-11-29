#pragma once

#include "sglang/parallel/client.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <stdexcept>
#include <string>

namespace sglang::decoder::parallel {

struct MnnvlArError : std::runtime_error {
    MnnvlArError(const std::string& what, bool peer_enqueued_arg);

    bool peer_enqueued;
};

class MnnvlAllReduce {
  public:
    explicit MnnvlAllReduce(const std::vector<int>& devices);
    ~MnnvlAllReduce();

    MnnvlAllReduce(const MnnvlAllReduce&) = delete;
    MnnvlAllReduce& operator=(const MnnvlAllReduce&) = delete;
    MnnvlAllReduce(MnnvlAllReduce&&) = delete;
    MnnvlAllReduce& operator=(MnnvlAllReduce&&) = delete;

    void allreduce_bf16(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                        std::size_t count, bool two_shot);

    bool try_allreduce_rms_quantize(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                                    const MnnvlRmsQuantizeRows rows[],
                                    const __nv_bfloat16* const gains[]);
    template <int Width>
    bool try_allreduce_rms_quantize_wide(__nv_bfloat16* const buffers[],
                                         const cudaStream_t streams[],
                                         const MnnvlWideRmsQuantizeRows<Width> rows[],
                                         const __nv_bfloat16* const gains[]);

    std::size_t max_count() const noexcept;
    std::size_t workspace_bytes() const noexcept;
    void close();
    bool initialize(const SglangCapabilityV1& execution, const std::size_t* workspace_limits);
    bool supports_twoshot(std::size_t count) const noexcept;

    bool healthy() const noexcept;

  private:
    struct State;

    void ensure_healthy() const;
    bool rms_capacity(bool narrow, int width) const noexcept;
    const char* try_initialize(const SglangCapabilityV1& execution,
                               const std::size_t* workspace_limits);

    static void probe_devices(State& state);
    static std::uint64_t size_workspace(State& state, std::uint64_t requested);
    static void create_physical(State& state, const SglangCapabilityV1& execution,
                                const std::size_t* workspace_limits);
    static void map_workspace(State& state, std::uint64_t mc_granularity);
    static void init_lamport(State& state);
    static cudaStreamCaptureStatus preflight(State& state, __nv_bfloat16* const buffers[],
                                             const cudaStream_t streams[]);
    void reject_reduce_norm(cudaError_t status, bool captured, const cudaStream_t streams[],
                            int rank, std::uint64_t epoch);

    template <typename Rows>
    bool try_reduce_norm(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                         const Rows rows[], const __nv_bfloat16* const gains[], int width);

    std::unique_ptr<State> state_;
};

}
