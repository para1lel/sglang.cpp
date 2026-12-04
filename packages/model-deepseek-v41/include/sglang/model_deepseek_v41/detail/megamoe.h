#pragma once

#include "sglang/model_deepseek_v41/ffn/forward.h"

#include <array>
#include <bitset>
#include <memory>
#include <string_view>

namespace sglang::deepseek_v41 {

inline constexpr int target_mega_sms = 148;

TargetFfn select_target_ffn(const std::array<int, dep_ranks>& devices);

enum class ExpertProjection { gate, up, down };
enum class MegaMoePass { target, draft };

class MegaMoeWeights {
  public:
    MegaMoeWeights(int device, int local_experts);
    size_t bytes() const noexcept;
    int experts() const noexcept;
    void upload(DeviceBuffer& staging, int expert, ExpertProjection projection,
                std::string_view values, std::string_view scales);
    const DeviceBuffer& data(bool shared) const noexcept;
    bool complete() const noexcept;

  private:
    int device_;
    int experts_;
    DeviceBuffer routed_;
    DeviceBuffer shared_;
    std::bitset<size_t{3} * ((384 / dep_ranks) + 1)> uploaded_;
};

class MegaMoeWorkspace {
  public:
    MegaMoeWorkspace(const std::array<int, dep_ranks>& devices,
                     const std::array<cudaStream_t, dep_ranks>& streams, bool use_draft);
    ~MegaMoeWorkspace();
    MegaMoeWorkspace(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace& operator=(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace(MegaMoeWorkspace&&) = delete;
    MegaMoeWorkspace& operator=(MegaMoeWorkspace&&) = delete;

    size_t bytes() const noexcept;
    void bind(int layer, const std::array<const MegaMoeWeights*, dep_ranks>& weights,
              const std::array<int, dep_ranks>& devices, MegaMoePass pass = MegaMoePass::target);
    void forward(int layer, const std::array<FfnRank, dep_ranks>& ranks,
                 MegaMoePass pass = MegaMoePass::target) const;
    static void reserve_routes(const FfnRank& rank);

  private:
    class State;
    std::unique_ptr<State> state_;
};

}
