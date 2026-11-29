#pragma once

#include "sglang/parallel/client.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sglang::decoder::parallel {

class RankGroup {
  public:
    explicit RankGroup(std::vector<int> devices);
    ~RankGroup();

    RankGroup(const RankGroup&) = delete;
    RankGroup& operator=(const RankGroup&) = delete;
    RankGroup(RankGroup&&) = delete;
    RankGroup& operator=(RankGroup&&) = delete;

    void initialize(const SglangCapabilityV1& execution, const std::size_t* workspace_limits);
    void quiesce();
    void close();
    std::size_t workspace_bytes() const noexcept;

    int rank_count() const noexcept;
    int device(int rank) const;
    void warm_nccl(__nv_bfloat16* const buffers[], const cudaStream_t streams[], std::size_t count);

    TpAllReduceRoute allreduce_bf16(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                                    std::size_t count, const SglangParallelCaptureV1* capture);
    void allgather_bf16(const __nv_bfloat16* const input[], __nv_bfloat16* const output[],
                        const cudaStream_t streams[], std::size_t rank_elements);
    bool supports_mnnvl_oneshot(std::size_t count) const noexcept;
    bool supports_mnnvl_twoshot(std::size_t count) const noexcept;
    bool try_allreduce_rms_quantize(__nv_bfloat16* const buffers[], const cudaStream_t streams[],
                                    const MnnvlRmsQuantizeRows rows[],
                                    const __nv_bfloat16* const gains[],
                                    const SglangParallelCaptureV1* capture);
    template <int Width>
    bool try_allreduce_rms_quantize_wide(__nv_bfloat16* const buffers[],
                                         const cudaStream_t streams[],
                                         const MnnvlWideRmsQuantizeRows<Width> rows[],
                                         const __nv_bfloat16* const gains[],
                                         const SglangParallelCaptureV1* capture);

    void broadcast_int32(std::int32_t* const buffers[], const cudaStream_t streams[],
                         std::size_t count, int root);

    void snapshot_transport(const SglangParallelCounterSinkV1& sink) const;

    bool graph_eligible() const noexcept;
    bool fused_graph_eligible() const noexcept;
    void record_fused_graph_replay(int rows, int collectives, int two_shot);
    void fail_fused_graph_replay() noexcept;

  private:
    void ensure_healthy();

    struct State;
    std::unique_ptr<State> state_;
};

}
