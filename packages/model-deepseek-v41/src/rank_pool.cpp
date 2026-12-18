#include "sglang/model_deepseek_v41/detail/rank_pool.h"
#include "sglang/model_deepseek_v41/core.h"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cuda_runtime_api.h>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>
namespace sglang::deepseek_v41 {
namespace {
constexpr int kSpinIters = 16000;
void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}
bool& in_rank_pool() noexcept {
    thread_local bool active = false;
    return active;
}
struct ActiveGuard {
    bool prev;
    ActiveGuard() noexcept : prev(in_rank_pool()) {
        in_rank_pool() = true;
    }
    ~ActiveGuard() {
        in_rank_pool() = prev;
    }
    ActiveGuard(const ActiveGuard&) = delete;
    ActiveGuard& operator=(const ActiveGuard&) = delete;
    ActiveGuard(ActiveGuard&&) = delete;
    ActiveGuard& operator=(ActiveGuard&&) = delete;
};
}
struct RankLaunchPool::State {
    std::vector<int> devices;
    int world = 0;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> generation{0};
    std::atomic<int> sleepers{0};
    std::atomic<int> ready{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    void (*fn)(int, const void*) = nullptr;
    const void* ctx = nullptr;
    const DevicePools* pools = nullptr;
    std::array<std::exception_ptr, max_ranks> errors{};
    std::array<cudaError_t, max_ranks> init_err{};

    void worker_loop(int rank) noexcept {
        init_err[rank] = cudaSetDevice(devices[rank]);
        ready.fetch_add(1, std::memory_order_release);
        uint64_t seen = 0;
        for (;;) {
            uint64_t gen = generation.load(std::memory_order_acquire);
            if (gen == seen) {
                for (int i = 0; i < kSpinIters; ++i) {
                    cpu_pause();
                    gen = generation.load(std::memory_order_acquire);
                    if (gen != seen)
                        break;
                }
            }
            if (gen == seen) {
                sleepers.fetch_add(1, std::memory_order_seq_cst);
                {
                    std::unique_lock lk(mu);
                    cv.wait(lk, [&] {
                        return generation.load(std::memory_order_acquire) != seen ||
                               stop.load(std::memory_order_acquire);
                    });
                }
                sleepers.fetch_sub(1, std::memory_order_release);
                gen = generation.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire))
                return;
            seen = gen;
            try {
                const ActiveGuard ag;
                std::optional<DevicePoolScope> scope;
                if (pools != nullptr)
                    scope.emplace(*pools);
                fn(rank, ctx);
            } catch (...) {
                errors[rank] = std::current_exception();
            }
            done.fetch_add(1, std::memory_order_release);
        }
    }
};
RankLaunchPool::RankLaunchPool(std::span<const int> devices) : state_(std::make_unique<State>()) {
    const int n = static_cast<int>(devices.size());
    if (n <= 0 || n > max_ranks)
        throw std::invalid_argument("Invalid DeepSeek rank launch pool size");
    state_->devices.assign(devices.begin(), devices.end());
    state_->world = n;
    state_->init_err.fill(cudaSuccess);
    if (n <= 1)
        return;
    state_->workers.reserve(static_cast<size_t>(n - 1));
    try {
        for (int r = 1; r < n; ++r)
            state_->workers.emplace_back([st = state_.get(), r] { st->worker_loop(r); });
    } catch (...) {
        {
            const std::scoped_lock lk(state_->mu);
            state_->stop.store(true, std::memory_order_release);
            state_->generation.fetch_add(1, std::memory_order_seq_cst);
        }
        state_->cv.notify_all();
        for (auto& t : state_->workers)
            if (t.joinable())
                t.join();
        throw;
    }
    while (state_->ready.load(std::memory_order_acquire) < n - 1)
        cpu_pause();
    for (int r = 1; r < n; ++r) {
        if (state_->init_err[r] != cudaSuccess) {
            const cudaError_t err = state_->init_err[r];
            {
                const std::scoped_lock lk(state_->mu);
                state_->stop.store(true, std::memory_order_release);
                state_->generation.fetch_add(1, std::memory_order_seq_cst);
            }
            state_->cv.notify_all();
            for (auto& t : state_->workers)
                if (t.joinable())
                    t.join();
            check_cuda(err, "Initialize rank launch worker device");
        }
    }
}
RankLaunchPool::~RankLaunchPool() {
    if (!state_ || state_->workers.empty())
        return;
    {
        const std::scoped_lock lk(state_->mu);
        state_->stop.store(true, std::memory_order_release);
        state_->generation.fetch_add(1, std::memory_order_seq_cst);
    }
    state_->cv.notify_all();
    for (auto& t : state_->workers)
        if (t.joinable())
            t.join();
}
int RankLaunchPool::size() const noexcept {
    return state_ ? state_->world : 0;
}
void RankLaunchPool::run(void (*fn)(int rank, const void* ctx), const void* ctx) const {
    auto& st = *state_;
    if (st.world <= 1 || in_rank_pool()) {
        for (int r = 0; r < st.world; ++r)
            fn(r, ctx);
        return;
    }
    st.fn = fn;
    st.ctx = ctx;
    st.pools = current_device_pools();
    st.errors.fill(nullptr);
    st.done.store(0, std::memory_order_relaxed);
    st.generation.fetch_add(1, std::memory_order_seq_cst);
    if (st.sleepers.load(std::memory_order_seq_cst) != 0) {
        const std::scoped_lock lk(st.mu);
        st.cv.notify_all();
    }
    try {
        const ActiveGuard ag;
        const DeviceGuard guard(st.devices[0]);
        fn(0, ctx);
    } catch (...) {
        st.errors[0] = std::current_exception();
    }
    unsigned spin = 0;
    while (st.done.load(std::memory_order_acquire) < st.world - 1) {
        if ((++spin & 4095U) == 0)
            std::this_thread::yield();
        else
            cpu_pause();
    }
    for (int r = 0; r < st.world; ++r)
        if (st.errors[r] != nullptr)
            std::rethrow_exception(st.errors[r]);
}
void RankLaunchPool::dispatch(const RankLaunchPool* pool, int world,
                              void (*fn)(int rank, const void* ctx), const void* ctx) {
    if (pool == nullptr || world <= 1 || pool->size() != world) {
        for (int r = 0; r < world; ++r)
            fn(r, ctx);
        return;
    }
    pool->run(fn, ctx);
}
}
