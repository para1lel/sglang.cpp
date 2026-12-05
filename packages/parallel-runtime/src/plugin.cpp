#include "sglang/parallel/detail/rank_group.h"

#include "sglang/execution/cuda_api.h"
#include "sglang/parallel/detail/cuda_error.h"
#include "sglang/parallel/detail/dep_group.h"
#include "sglang/service_control.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

using sglang::decoder::MnnvlRmsQuantizeRows;
using sglang::decoder::MnnvlWideRmsQuantizeRows;
using sglang::decoder::parallel::check;
using sglang::decoder::parallel::CudaError;
using sglang::decoder::parallel::RankGroup;
using sglang::decoder::parallel::select_device;

struct SglangParallelGroupV1 {
    explicit SglangParallelGroupV1(std::vector<int> devices);

    RankGroup ranks;
    std::mutex mutex;
    bool retiring = false;
};

SglangParallelGroupV1::SglangParallelGroupV1(std::vector<int> devices) : ranks(std::move(devices)) {
}

namespace {

struct Provider {
    SglangCapabilityV1 execution{};
    SglangCapabilityV1 service{};
    std::uint64_t registration = 0;
    std::mutex mutex;
    bool stopping = false;
    std::vector<std::unique_ptr<SglangParallelGroupV1>> groups;
    std::vector<std::unique_ptr<SglangDepGroupV1>> dep_groups;
};

int fail(SglangErrorV1* error, const char* message, int status = SGLANG_PARALLEL_ERROR) noexcept {
    if (error != nullptr) {
        const auto length =
            std::min(std::char_traits<char>::length(message), sizeof(error->message) - 1);
        std::memcpy(error->message, message, length);
        error->message[length] = '\0';
    }
    return status;
}

template <typename Operation> int run(SglangErrorV1* error, const Operation& operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const CudaError& exception) {
        return fail(error, exception.what(), exception.status);
    } catch (const std::invalid_argument& exception) {
        return fail(error, exception.what(), SGLANG_PARALLEL_INVALID_ARGUMENT);
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    } catch (...) {
        return fail(error, "Unexpected tensor-parallel failure");
    }
}

void require(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}

template <typename Operation>
int use_group(SglangParallelGroupV1* group, SglangErrorV1* error,
              const Operation& operation) noexcept {
    return run(error, [&] {
        require(group != nullptr, "Missing tensor-parallel rank group");
        const std::scoped_lock lock(group->mutex);
        if (group->retiring)
            throw std::runtime_error("The tensor-parallel group is closing.");
        operation(group->ranks);
    });
}

int device_count(int ranks) {
    require(ranks == 1 || ranks == 2, "Tensor-parallel placement requires one or two ranks.");
    int count = 0;
    check(cudaGetDeviceCount(&count), "Query CUDA placement devices");
    return count;
}

int place(void* context, int32_t primary, int32_t ranks, int32_t* devices,
          SglangErrorV1* error) noexcept {
    return run(error, [&] {
        require(context && devices, "Missing tensor-parallel placement arguments");
        const int available = device_count(ranks);
        require(primary >= 0 && primary <= available - ranks,
                "Tensor-parallel placement requires consecutive visible CUDA devices.");
        for (int rank = 0; rank < ranks; ++rank)
            devices[rank] = primary + rank;
    });
}

int create(void* context, const int32_t* devices, int32_t ranks, const size_t* workspace_limits,
           SglangParallelGroupV1** group, SglangParallelInfoV1* info,
           SglangErrorV1* error) noexcept {
    if (group != nullptr)
        *group = nullptr;
    return run(error, [&] {
        require(context && devices && group && info, "Missing tensor-parallel group arguments");
        const int available = device_count(ranks);
        for (int rank = 0; rank < ranks; ++rank)
            require(devices[rank] >= 0 && devices[rank] < available, "Invalid CUDA rank device");
        require(ranks == 1 || devices[0] != devices[1], "Rank devices must be distinct.");
        const sglang::decoder::parallel::CallerDevice device_scope;
        for (int rank = 0; rank < ranks; ++rank)
            select_device(devices[rank], "Select the CUDA rank device");
        auto& provider = *static_cast<Provider*>(context);
        const std::scoped_lock lock(provider.mutex);
        if (provider.stopping)
            throw std::runtime_error("The tensor-parallel provider is stopping.");
        auto& owner = provider.groups.emplace_back(
            std::make_unique<SglangParallelGroupV1>(std::vector<int>(devices, devices + ranks)));
        try {
            owner->ranks.initialize(provider.execution, workspace_limits);
        } catch (...) {
            owner->retiring = true;
            owner->ranks.close();
            provider.groups.pop_back();
            throw;
        }
        *info = {ranks, {-1, -1}, owner->ranks.workspace_bytes()};
        std::copy_n(devices, ranks, info->devices);
        *group = owner.get();
    });
}

int quiesce(SglangParallelGroupV1* group, SglangErrorV1* error) noexcept {
    return use_group(group, error, [](RankGroup& ranks) { ranks.quiesce(); });
}

void close(SglangParallelGroupV1& group) {
    const std::scoped_lock lock(group.mutex);
    group.retiring = true;
    group.ranks.close();
}

int destroy(void* context, SglangParallelGroupV1* group, SglangErrorV1* error) noexcept {
    return run(error, [&] {
        require(context && group, "Missing tensor-parallel group owner");
        auto& provider = *static_cast<Provider*>(context);
        const std::scoped_lock lock(provider.mutex);
        const auto found =
            std::ranges::find(provider.groups, group, &std::unique_ptr<SglangParallelGroupV1>::get);
        require(found != provider.groups.end(), "Tensor-parallel group has another owner");
        close(**found);
        provider.groups.erase(found);
    });
}

template <typename Value, typename Pointer>
std::array<Value*, SGLANG_PARALLEL_MAX_RANKS> rank_pointers(Pointer const* values, int ranks) {
    require(values != nullptr, "Missing tensor-parallel rank buffers");
    std::array<Value*, SGLANG_PARALLEL_MAX_RANKS> result{};
    for (int rank = 0; rank < ranks; ++rank)
        result[rank] = static_cast<Value*>(values[rank]);
    return result;
}

int warm_nccl(SglangParallelGroupV1* group, void* const* buffers,
              const SglangParallelStreamV1* streams, size_t count, SglangErrorV1* error) noexcept {
    return use_group(group, error, [&](RankGroup& ranks) {
        require(streams != nullptr, "Missing tensor-parallel rank streams");
        const auto values = rank_pointers<__nv_bfloat16>(buffers, ranks.rank_count());
        ranks.warm_nccl(values.data(), streams, count);
    });
}

int allreduce_bf16(SglangParallelGroupV1* group, void* const* buffers,
                   const SglangParallelStreamV1* streams, size_t count,
                   const SglangParallelCaptureV1* capture, int32_t* route,
                   SglangErrorV1* error) noexcept {
    return use_group(group, error, [&](RankGroup& ranks) {
        require(streams && route, "Missing tensor-parallel allreduce arguments");
        const auto values = rank_pointers<__nv_bfloat16>(buffers, ranks.rank_count());
        *route = static_cast<int32_t>(ranks.allreduce_bf16(values.data(), streams, count, capture));
    });
}

int allgather_bf16(SglangParallelGroupV1* group, const void* const* input, void* const* output,
                   const SglangParallelStreamV1* streams, size_t rank_elements,
                   SglangErrorV1* error) noexcept {
    return use_group(group, error, [&](RankGroup& ranks) {
        require(streams != nullptr, "Missing tensor-parallel rank streams");
        const auto sources = rank_pointers<const __nv_bfloat16>(input, ranks.rank_count());
        const auto destinations = rank_pointers<__nv_bfloat16>(output, ranks.rank_count());
        ranks.allgather_bf16(sources.data(), destinations.data(), streams, rank_elements);
    });
}

int broadcast_int32(SglangParallelGroupV1* group, int32_t* const* buffers,
                    const SglangParallelStreamV1* streams, size_t count, int32_t root,
                    SglangErrorV1* error) noexcept {
    return use_group(group, error, [&](RankGroup& ranks) {
        require(buffers && streams, "Missing tensor-parallel broadcast arguments");
        ranks.broadcast_int32(buffers, streams, count, root);
    });
}

struct RmsSubmission {
    __nv_bfloat16* const* buffers;
    const SglangParallelStreamV1* streams;
    const __nv_bfloat16* const* gains;
    const SglangParallelCaptureV1* capture;
};

template <int Width>
bool try_wide(RankGroup& ranks, const RmsSubmission& submission,
              const SglangParallelRmsRowV1* const* rows) {
    MnnvlWideRmsQuantizeRows<Width> packed[SGLANG_PARALLEL_MAX_RANKS];
    for (int rank = 0; rank < ranks.rank_count(); ++rank)
        std::copy_n(rows[rank], Width, packed[rank].entries);
    return ranks.try_allreduce_rms_quantize_wide(submission.buffers, submission.streams, packed,
                                                 submission.gains, submission.capture);
}

bool try_rms(RankGroup& ranks, const RmsSubmission& submission,
             const SglangParallelRmsRowV1* const* rows, int32_t width) {
    if (width == 40)
        return try_wide<40>(ranks, submission, rows);
    if (width == 80)
        return try_wide<80>(ranks, submission, rows);
    if (!MnnvlRmsQuantizeRows::supports(width))
        return false;
    MnnvlRmsQuantizeRows packed[SGLANG_PARALLEL_MAX_RANKS]{};
    for (int rank = 0; rank < ranks.rank_count(); ++rank) {
        packed[rank].count = width;
        std::copy_n(rows[rank], width, packed[rank].entries);
    }
    return ranks.try_allreduce_rms_quantize(submission.buffers, submission.streams, packed,
                                            submission.gains, submission.capture);
}

int try_allreduce_rms_quantize(SglangParallelGroupV1* group, void* const* buffers,
                               const SglangParallelStreamV1* streams,
                               const SglangParallelRmsRowV1* const* rows, const void* const* gains,
                               int32_t row_count, const SglangParallelCaptureV1* capture,
                               int32_t* submitted, SglangErrorV1* error) noexcept {
    return use_group(group, error, [&](RankGroup& ranks) {
        require(streams && rows && submitted, "Missing tensor-parallel RMS arguments");
        *submitted = 0;
        if (ranks.rank_count() != 2)
            return;
        for (int rank = 0; rank < ranks.rank_count(); ++rank)
            require(rows[rank] != nullptr, "Missing a rank's RMS rows");
        const auto values = rank_pointers<__nv_bfloat16>(buffers, ranks.rank_count());
        const auto scales = rank_pointers<const __nv_bfloat16>(gains, ranks.rank_count());
        const RmsSubmission submission{values.data(), streams, scales.data(), capture};
        *submitted = try_rms(ranks, submission, rows, row_count) ? 1 : 0;
    });
}

uint32_t graph_flags(SglangParallelGroupV1* group, size_t count) noexcept {
    uint32_t flags = 0;
    (void)use_group(group, nullptr, [&](RankGroup& ranks) {
        if (ranks.graph_eligible())
            flags |= SGLANG_PARALLEL_GRAPH;
        if (ranks.fused_graph_eligible())
            flags |= SGLANG_PARALLEL_FUSED_GRAPH;
        if (ranks.supports_mnnvl_oneshot(count))
            flags |= SGLANG_PARALLEL_ONESHOT;
        if (ranks.supports_mnnvl_twoshot(count))
            flags |= SGLANG_PARALLEL_TWOSHOT;
    });
    return flags;
}

int record_fused_graph_replay(SglangParallelGroupV1* group, int32_t rows, int32_t collectives,
                              int32_t two_shot, SglangErrorV1* error) noexcept {
    return use_group(group, error, [&](RankGroup& ranks) {
        ranks.record_fused_graph_replay(rows, collectives, two_shot);
    });
}

void fail_fused_graph_replay(SglangParallelGroupV1* group) noexcept {
    (void)use_group(group, nullptr, [](RankGroup& ranks) { ranks.fail_fused_graph_replay(); });
}

int snapshot_transport(SglangParallelGroupV1* group, const SglangParallelCounterSinkV1* sink,
                       SglangErrorV1* error) noexcept {
    return use_group(group, error, [&](RankGroup& ranks) {
        require(sink && sink->begin && sink->width, "Missing tensor-parallel counter sink");
        ranks.snapshot_transport(*sink);
    });
}

constexpr SglangParallelV1 api{
    sizeof(SglangParallelV1),
    place,
    create,
    quiesce,
    destroy,
    warm_nccl,
    allreduce_bf16,
    allgather_bf16,
    broadcast_int32,
    try_allreduce_rms_quantize,
    graph_flags,
    record_fused_graph_replay,
    fail_fused_graph_replay,
    snapshot_transport,
};

int dep_place(void* context, int32_t primary, int32_t* devices, SglangErrorV1* error) noexcept {
    return run(error, [&] {
        require(context && devices, "Missing DEP placement arguments");
        int available = 0;
        check(cudaGetDeviceCount(&available), "Query CUDA placement devices");
        require(primary >= 0 && primary <= available - SGLANG_DEP_RANKS,
                "DEP placement requires four consecutive visible CUDA devices.");
        for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank)
            devices[rank] = primary + rank;
    });
}

int dep_create(void* context, const int32_t* devices, SglangDepGroupV1** group,
               SglangErrorV1* error) noexcept {
    if (group != nullptr)
        *group = nullptr;
    return run(error, [&] {
        require(context && devices && group, "Missing DEP rank group arguments");
        int available = 0;
        check(cudaGetDeviceCount(&available), "Query CUDA rank devices");
        for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
            require(devices[rank] >= 0 && devices[rank] < available, "Invalid DEP rank device");
            require(std::find(devices, devices + rank, devices[rank]) == devices + rank,
                    "DEP rank devices must be distinct.");
        }
        auto& provider = *static_cast<Provider*>(context);
        const std::scoped_lock lock(provider.mutex);
        if (provider.stopping)
            throw std::runtime_error("The DEP provider is stopping.");
        auto& owner = provider.dep_groups.emplace_back(std::make_unique<SglangDepGroupV1>(devices));
        try {
            owner->initialize();
        } catch (...) {
            owner->retiring = true;
            owner->close();
            provider.dep_groups.pop_back();
            throw;
        }
        *group = owner.get();
    });
}

template <typename Operation>
int use_dep_group(SglangDepGroupV1* group, SglangErrorV1* error,
                  const Operation& operation) noexcept {
    return run(error, [&] {
        require(group != nullptr, "Missing DEP rank group");
        const std::scoped_lock lock(group->mutex);
        if (group->retiring)
            throw std::runtime_error("The DEP rank group is closing.");
        operation(*group);
    });
}

int dep_exchange(SglangDepGroupV1* group, const SglangDepRankExchangeV1* ranks,
                 SglangErrorV1* error) noexcept {
    return use_dep_group(group, error, [&](SglangDepGroupV1& owner) {
        require(ranks != nullptr, "Missing DEP rank exchange descriptors");
        owner.exchange(ranks);
    });
}

int dep_quiesce(SglangDepGroupV1* group, SglangErrorV1* error) noexcept {
    return use_dep_group(group, error, [](SglangDepGroupV1& owner) { owner.quiesce(); });
}

void close_dep(SglangDepGroupV1& group) {
    const std::scoped_lock lock(group.mutex);
    group.retiring = true;
    group.close();
}

int dep_destroy(void* context, SglangDepGroupV1* group, SglangErrorV1* error) noexcept {
    return run(error, [&] {
        require(context && group, "Missing DEP rank group owner");
        auto& provider = *static_cast<Provider*>(context);
        const std::scoped_lock lock(provider.mutex);
        const auto found =
            std::ranges::find(provider.dep_groups, group, &std::unique_ptr<SglangDepGroupV1>::get);
        require(found != provider.dep_groups.end(), "DEP rank group has another owner");
        close_dep(**found);
        provider.dep_groups.erase(found);
    });
}

constexpr SglangDepV1 dep_api{
    sizeof(SglangDepV1), dep_place, dep_create, dep_exchange, dep_quiesce, dep_destroy,
};

int quiesce_provider(void* context, SglangErrorV1* error) noexcept {
    auto& provider = *static_cast<Provider*>(context);
    return run(error, [&] {
        const std::scoped_lock lock(provider.mutex);
        for (auto group = provider.groups.begin(); group != provider.groups.end();) {
            if ((*group)->retiring) {
                close(**group);
                group = provider.groups.erase(group);
            } else {
                const std::scoped_lock group_lock((*group)->mutex);
                (*group)->ranks.quiesce();
                ++group;
            }
        }
        for (auto group = provider.dep_groups.begin(); group != provider.dep_groups.end();) {
            if ((*group)->retiring) {
                close_dep(**group);
                group = provider.dep_groups.erase(group);
            } else {
                const std::scoped_lock group_lock((*group)->mutex);
                (*group)->quiesce();
                ++group;
            }
        }
    });
}

constexpr SglangServiceHooksV1 hooks{
    sizeof(SglangServiceHooksV1), nullptr, nullptr, quiesce_provider, nullptr,
};

int start(const SglangHostV1* host, [[maybe_unused]] const SglangPluginArgsV1* args,
          void** instance, SglangErrorV1* error) noexcept {
    return run(error, [&] {
        require(host && host->resolve && instance, "Missing tensor-parallel plugin host");
        *instance = nullptr;
        auto provider = std::make_unique<Provider>();
        SglangErrorV1 reason{};
        if (host->resolve(host->context, SGLANG_SERVICE_CONTROL_CAPABILITY, &provider->service,
                          &reason) != SGLANG_RESOLVE_FOUND ||
            host->resolve(host->context, SGLANG_CUDA_EXECUTION_CAPABILITY, &provider->execution,
                          &reason) != SGLANG_RESOLVE_FOUND)
            throw std::runtime_error(reason.message);
        const auto* service = static_cast<const SglangServiceControlV1*>(provider->service.api);
        const auto* execution = static_cast<const SglangCudaExecutionV1*>(provider->execution.api);
        require(service && service->struct_size >= sizeof(*service) && service->add_hooks &&
                    service->remove_hooks,
                "Invalid service-control capability for tensor parallelism");
        require(execution && execution->struct_size >= sizeof(*execution) && execution->arena,
                "Missing CUDA arena capability for tensor parallelism");
        const auto* arena = execution->arena;
        require(arena->struct_size >= sizeof(*arena) && arena->active && arena->current &&
                    arena->charge_startup && arena->refund_startup && arena->release_owner,
                "Invalid CUDA arena capability for tensor parallelism");
        if (service->add_hooks(provider->service.context, &hooks, provider.get(),
                               &provider->registration, &reason) != 0)
            throw std::runtime_error(reason.message);
        *instance = provider.release();
    });
}

int stop(void* instance, SglangErrorV1* error) noexcept {
    auto* provider = static_cast<Provider*>(instance);
    if (provider == nullptr)
        return 0;
    const int closed = run(error, [&] {
        const std::scoped_lock lock(provider->mutex);
        if (std::ranges::any_of(provider->groups,
                                [](const auto& group) { return !group->retiring; }))
            throw std::runtime_error("The tensor-parallel provider still owns live rank groups.");
        if (std::ranges::any_of(provider->dep_groups,
                                [](const auto& group) { return !group->retiring; }))
            throw std::runtime_error("The DEP provider still owns live rank groups.");
        provider->stopping = true;
        while (!provider->groups.empty()) {
            close(*provider->groups.back());
            provider->groups.pop_back();
        }
        while (!provider->dep_groups.empty()) {
            close_dep(*provider->dep_groups.back());
            provider->dep_groups.pop_back();
        }
    });
    if (closed != 0)
        return closed;
    const auto* service = static_cast<const SglangServiceControlV1*>(provider->service.api);
    const int removed =
        service->remove_hooks(provider->service.context, provider->registration, error);
    if (removed != 0)
        return removed;
    delete provider;
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (instance == nullptr || name == nullptr || capability == nullptr)
        return fail(error, "Unknown tensor-parallel capability");
    if (std::strcmp(name, SGLANG_PARALLEL_CAPABILITY) == 0)
        *capability = {&api, instance};
    else if (std::strcmp(name, SGLANG_DEP_CAPABILITY) == 0)
        *capability = {&dep_api, instance};
    else
        return fail(error, "Unknown tensor-parallel capability");
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_PARALLEL_CAPABILITY, SGLANG_PARALLEL_VERSION},
    {SGLANG_DEP_CAPABILITY, SGLANG_DEP_VERSION},
};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_SERVICE_CONTROL_CAPABILITY, "^1.0.0"},
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^2.0.0"},
};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "parallel-runtime",
    "2.0.0",
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};
}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}
