#pragma once
#include <memory>
#include <span>
namespace sglang::deepseek_v41 {
class RankLaunchPool {
  public:
    explicit RankLaunchPool(std::span<const int> devices);
    ~RankLaunchPool();
    RankLaunchPool(const RankLaunchPool&) = delete;
    RankLaunchPool& operator=(const RankLaunchPool&) = delete;
    RankLaunchPool(RankLaunchPool&&) = delete;
    RankLaunchPool& operator=(RankLaunchPool&&) = delete;
    int size() const noexcept;
    void run(void (*fn)(int rank, const void* ctx), const void* ctx) const;
    static void dispatch(const RankLaunchPool* pool, int world,
                         void (*fn)(int rank, const void* ctx), const void* ctx);

  private:
    struct State;
    std::unique_ptr<State> state_;
};
}
