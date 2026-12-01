#pragma once

#include "sglang/model_deepseek_v41/device.h"

#include <array>
#include <memory>
#include <mutex>
#include <string_view>

namespace sglang::deepseek_v41 {

struct FfnRank;

enum class ExpertProjection { gate, up, down };

bool enable_megamoe(const std::array<int, 4>& devices);

class MegaMoeGroup {
  public:
    explicit MegaMoeGroup(const std::array<int, 4>& devices);
    ~MegaMoeGroup();
    MegaMoeGroup(const MegaMoeGroup&) = delete;
    MegaMoeGroup& operator=(const MegaMoeGroup&) = delete;
    MegaMoeGroup(MegaMoeGroup&&) = delete;
    MegaMoeGroup& operator=(MegaMoeGroup&&) = delete;

    std::unique_lock<std::mutex> acquire();
    void wait(const std::array<FfnRank, 4>& ranks) const;
    void record(const std::array<FfnRank, 4>& ranks) const;

  private:
    std::array<int, 4> devices_;
    std::array<cudaEvent_t, 4> complete_{};
    std::mutex mutex_;
};

class MegaMoeWeights {
  public:
    MegaMoeWeights(int device, int local_experts, MegaMoeGroup& group);
    size_t bytes() const noexcept;
    MegaMoeGroup& group() const noexcept;
    void upload(DeviceBuffer& staging, int expert, ExpertProjection projection,
                std::string_view values, std::string_view scales) const;
    const DeviceBuffer& data(bool shared) const noexcept;

  private:
    int device_;
    int experts_;
    MegaMoeGroup* group_;
    DeviceBuffer routed_;
    DeviceBuffer shared_;
};

class MegaMoeWorkspace {
  public:
    MegaMoeWorkspace();
    ~MegaMoeWorkspace();
    MegaMoeWorkspace(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace& operator=(const MegaMoeWorkspace&) = delete;
    MegaMoeWorkspace(MegaMoeWorkspace&&) = delete;
    MegaMoeWorkspace& operator=(MegaMoeWorkspace&&) = delete;

    size_t bytes() const noexcept;

  private:
    friend void forward_megamoe(const std::array<FfnRank, 4>& ranks);
    class State;
    std::unique_ptr<State> state_;
};

void forward_megamoe(const std::array<FfnRank, 4>& ranks);

}
