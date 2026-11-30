#include "sglang/execution/cuda_api.h"
#include "sglang/parallel/client.h"
#include "sglang/service_control.h"
#include "sglang/telemetry.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

using sglang::decoder::TensorParallel;
using sglang::decoder::TpArCounters;
using sglang::decoder::TpArRankCounters;
using RankCounter = decltype(&TpArRankCounters::ar_calls_total);
constexpr int ranks = 2;
constexpr int row = 5120;
constexpr int wide = 80 * row;
constexpr int capacity = (81 * row) + 8;
constexpr auto bytes = capacity * sizeof(__nv_bfloat16);

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
}

void require(bool condition, const char* operation) {
    if (!condition) {
        std::cerr << operation << '\n';
        std::exit(1);
    }
}

void check_caller(int caller, const char* operation) {
    int actual = -1;
    check(cudaGetDevice(&actual), "cudaGetDevice");
    require(actual == caller, operation);
}

struct PluginIdentity {
    const char* package;
    const char* capability;
};

struct Plugin {
    const char* package;
    const char* capability;
    void* library = nullptr;
    const SglangPluginV1* descriptor = nullptr;
    void* instance = nullptr;
    SglangCapabilityV1 binding{};

    explicit Plugin(PluginIdentity identity);
    Plugin(const Plugin&) = delete;
    Plugin& operator=(const Plugin&) = delete;
    Plugin(Plugin&&) = delete;
    Plugin& operator=(Plugin&&) = delete;
    ~Plugin();
    void start(const std::filesystem::path& directory, const SglangHostV1& host);
};

Plugin::Plugin(PluginIdentity identity)
    : package(identity.package), capability(identity.capability) {
}

Plugin::~Plugin() {
    SglangErrorV1 error{};
    if (instance != nullptr)
        require(descriptor->stop(instance, &error) == 0, error.message);
    if (library != nullptr)
        require(dlclose(library) == 0, "close provider library");
}

void Plugin::start(const std::filesystem::path& directory, const SglangHostV1& host) {
    const auto* version =
        std::string_view(package) == "parallel-runtime" ? SGLANG_PARALLEL_VERSION : "1.0.0";
    const auto library_path =
        directory / package / (std::string("libsglang-") + package + ".so." + version);
    library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr)
        throw std::runtime_error(dlerror());
    const auto entry = reinterpret_cast<SglangPluginEntryV1>(dlsym(library, "sglang_plugin_v1"));
    require(entry != nullptr, "resolve provider descriptor");
    descriptor = entry();
    require(descriptor->abi_version == SGLANG_PLUGIN_ABI_V1, "provider ABI mismatch");
    const SglangPluginArgsV1 arguments{};
    SglangErrorV1 error{};
    require(descriptor->start(&host, &arguments, &instance, &error) == 0, error.message);
    require(descriptor->get_capability(instance, capability, &binding, &error) == 0, error.message);
}

using Plugins = std::array<Plugin, 4>;

int resolve(void* context, const char* name, SglangCapabilityV1* binding, SglangErrorV1* error) {
    if (error != nullptr)
        *error = {};
    const auto* plugins = static_cast<const Plugins*>(std::as_const(context));
    for (const auto& plugin : *plugins) {
        if (plugin.binding.api != nullptr && std::string_view(name) == plugin.capability) {
            *binding = plugin.binding;
            return SGLANG_RESOLVE_FOUND;
        }
    }
    return SGLANG_RESOLVE_NOT_FOUND;
}

void start_plugins(Plugins& plugins) {
    const auto bin = std::filesystem::canonical("/proc/self/exe");
    const auto directory = bin.parent_path().parent_path() / "packages";
    const SglangHostV1 host{
        SGLANG_PLUGIN_ABI_V1, sizeof(SglangHostV1), &plugins, resolve, nullptr, nullptr,
    };
    for (auto& plugin : plugins)
        plugin.start(directory, host);
}

void drain_service(const Plugins& plugins) {
    const auto& service = plugins[1];
    SglangCapabilityV1 binding{};
    SglangErrorV1 error{};
    require(service.descriptor->get_capability(service.instance, SGLANG_LIFECYCLE_CAPABILITY,
                                               &binding, &error) == 0,
            error.message);
    std::array<SglangPackageVersionV1, 4> packages{};
    for (std::size_t index = 0; index < plugins.size(); ++index)
        packages[index] = {plugins[index].descriptor->name, plugins[index].descriptor->version};
    const SglangCompositionV1 composition{1, packages.data(), packages.size(), nullptr, nullptr};
    const auto* lifecycle = static_cast<const SglangLifecycleV1*>(binding.api);
    require(lifecycle->after_change(binding.context, &composition, &error) == 0, error.message);
    require(lifecycle->before_change(binding.context, 1, &error) == 0, error.message);
}

void check_quiescence(TensorParallel& group, int caller, const Plugins* plugins = nullptr) {
    std::array<cudaStream_t, ranks> streams{};
    std::array<cudaEvent_t, ranks> events{};
    for (int rank = 0; rank < group.rank_count(); ++rank) {
        check(cudaSetDevice(group.device(rank)), "select rank for quiescence");
        check(cudaStreamCreateWithFlags(&streams[rank], cudaStreamNonBlocking), "create stream");
        check(cudaEventCreateWithFlags(&events[rank], cudaEventDisableTiming), "create event");
        check(cudaEventRecord(events[rank], streams[rank]), "record rank event");
    }
    check(cudaSetDevice(caller), "restore caller before quiescence");
    if (plugins != nullptr)
        drain_service(*plugins);
    else
        group.quiesce();
    check_caller(caller, "quiescence changed the caller device");
    for (int rank = 0; rank < group.rank_count(); ++rank) {
        check(cudaSetDevice(group.device(rank)), "select rank after quiescence");
        check(cudaEventQuery(events[rank]), "rank event must complete during quiescence");
        check(cudaEventDestroy(events[rank]), "destroy event");
        check(cudaStreamDestroy(streams[rank]), "destroy stream");
    }
    check(cudaSetDevice(caller), "restore caller after quiescence");
}

struct RankElement {
    int rank;
    int index;
};

float input(RankElement element, int generation) {
    const auto [rank, index] = element;
    if (index % 29 == 0)
        return -0.0F;
    if (index % 29 == 1)
        return rank == 0 ? 256.0F : 1.0F;
    if (rank == 0)
        return static_cast<float>((index % 23) - 13 + generation);
    return static_cast<float>((2 * (index % 17)) + 35 - (3 * generation));
}

std::uint16_t bits(__nv_bfloat16 value) {
    std::uint16_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

TpArCounters snapshot(const TensorParallel& group) {
    TpArCounters result;
    group.snapshot_transport(result);
    require(result.ranks == ranks, "unexpected counter rank count");
    return result;
}

struct RouteCounters {
    RankCounter transport;
    RankCounter fallback;
};

void expect_route(const TensorParallel& group, const TpArCounters& before, RouteCounters route) {
    const auto [transport, fallback] = route;
    const auto after = snapshot(group);
    for (int r = 0; r < ranks; ++r) {
        const auto& old = before.per_rank[r];
        const auto& now = after.per_rank[r];
        require(now.ar_calls_total == old.ar_calls_total + 1 &&
                    now.*transport == old.*transport + 1 &&
                    now.ar_calls_total ==
                        now.ar_nccl_total + now.ar_mnnvl_oneshot_total + now.ar_mnnvl_twoshot_total,
                "unexpected collective transport");
        require((fallback == nullptr) || now.*fallback == old.*fallback + 1,
                "unexpected fallback reason");
    }
}

constexpr auto one_shot = &TpArRankCounters::ar_mnnvl_oneshot_total;
constexpr auto two_shot = &TpArRankCounters::ar_mnnvl_twoshot_total;
constexpr auto nccl = &TpArRankCounters::ar_nccl_total;
constexpr auto oversize = &TpArRankCounters::ar_fallback_oversize_total;

struct ReductionRange {
    int count;
    int offset = 0;
};

struct Fixture {
    std::array<int, ranks> devices;
    cudaStream_t streams[ranks]{};
    __nv_bfloat16* buffers[ranks]{};
    __nv_bfloat16* host[ranks]{};
    cudaGraph_t graphs[ranks]{};
    cudaGraphExec_t execs[ranks]{};
    cudaEvent_t fork{};
    cudaEvent_t join{};

    explicit Fixture(const TensorParallel& group) : devices{group.device(0), group.device(1)} {
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]), "select allocation device");
            check(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking), "create stream");
            check(cudaMalloc(&buffers[r], bytes), "allocate device rows");
            check(cudaMallocHost(&host[r], bytes), "allocate pinned staging");
        }
        check(cudaSetDevice(devices[0]), "select fork device");
        check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming), "create capture fork");
        check(cudaSetDevice(devices[1]), "select join device");
        check(cudaEventCreateWithFlags(&join, cudaEventDisableTiming), "create capture join");
    }

    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    Fixture(Fixture&&) = delete;
    Fixture& operator=(Fixture&&) = delete;

    void upload(int generation) {
        for (int r = 0; r < ranks; ++r) {
            for (int i = 0; i < capacity; ++i) {
                host[r][i] = __float2bfloat16_rn(input({r, i}, generation));
            }
            check(cudaSetDevice(devices[r]), "select input device");
            check(cudaMemcpyAsync(buffers[r], host[r], bytes, cudaMemcpyHostToDevice, streams[r]),
                  "upload rank input");
        }
    }

    void verify(int generation, ReductionRange range, RankCounter transport) {
        const auto [count, offset] = range;
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]), "select result device");
            check(cudaMemcpyAsync(host[r], buffers[r], bytes, cudaMemcpyDeviceToHost, streams[r]),
                  "download rank result");
        }
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]), "select completion device");
            check(cudaStreamSynchronize(streams[r]), "complete result copy");
            for (int i = 0; i < capacity; ++i) {
                const bool active = i >= offset && i < offset + count;
                const float sum = input({0, i}, generation) + input({1, i}, generation);
                const float expected = active ? sum : input({r, i}, generation);
                const auto want = bits(__float2bfloat16_rn(expected));
                const auto actual = bits(host[r][i]);
                if (active && expected == 0.0F) {
                    if (actual == 0 || (transport == nccl && actual == 0x8000))
                        continue;
                } else if (actual == want) {
                    continue;
                }
                std::cerr << "generation " << generation << " rank " << r << " index " << i
                          << ": expected " << std::hex << std::setfill('0') << std::setw(4) << want
                          << ", got " << std::setw(4) << actual << '\n';
                std::exit(1);
            }
        }
    }

    bool reduce(TensorParallel& group, ReductionRange range) {
        const auto [count, offset] = range;
        check(cudaSetDevice(devices[0]), "select collective caller");
        __nv_bfloat16* const shifted[ranks]{buffers[0] + offset, buffers[1] + offset};
        const auto route = group.allreduce_bf16(shifted, streams, count);
        check_caller(devices[0], "allreduce changed the caller device");
        return route == sglang::decoder::TpAllReduceRoute::mnnvl_two_shot;
    }

    void capture(TensorParallel& group, int count) {
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]), "select capture device");
            check(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal),
                  "begin rank stream capture");
        }
        require(!reduce(group, {count}), "captured split submission certified eager two-shot");
        for (int r = ranks - 1; r >= 0; --r) {
            check(cudaSetDevice(devices[r]), "select graph device");
            check(cudaStreamEndCapture(streams[r], &graphs[r]), "end rank stream capture");
        }
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]), "select graph execution device");
            check(cudaGraphInstantiateWithFlags(&execs[r], graphs[r], 0), "instantiate rank graph");
        }
    }

    void capture_joined(TensorParallel& group, int count, bool owned_two_shot) {
        check(cudaSetDevice(devices[0]), "select capture root");
        check(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeThreadLocal),
              "begin joined capture");
        check(cudaEventRecord(fork, streams[0]), "record capture fork");
        check(cudaSetDevice(devices[1]), "select capture peer");
        check(cudaStreamWaitEvent(streams[1], fork), "join peer to capture");
        if (owned_two_shot) {
            check(cudaSetDevice(devices[0]), "select owned capture caller");
            const auto record = [](cudaStream_t, bool two_shot) {
                require(two_shot, "owned capture recorded the wrong transport");
            };
            require(group.allreduce_bf16(buffers, streams, count, count / row, record) ==
                        sglang::decoder::TpAllReduceRoute::mnnvl_two_shot,
                    "owned capture declined two-shot");
            check_caller(devices[0], "owned capture changed caller device");
        } else {
            require(!reduce(group, {count}), "captured joined submission certified eager two-shot");
        }
        check(cudaSetDevice(devices[1]), "select capture peer after reduce");
        check(cudaEventRecord(join, streams[1]), "record capture join");
        check(cudaSetDevice(devices[0]), "select capture root after reduce");
        check(cudaStreamWaitEvent(streams[0], join), "finish peer capture");
        check(cudaStreamEndCapture(streams[0], &graphs[0]), "end joined capture");
        check(cudaGraphInstantiateWithFlags(&execs[0], graphs[0], 0), "instantiate joined graph");
    }

    void reject_mixed_capture(TensorParallel& group) {
        const auto before = snapshot(group);
        check(cudaSetDevice(devices[0]), "select mixed capture rank");
        check(cudaStreamBeginCapture(streams[0], cudaStreamCaptureModeThreadLocal),
              "begin capture on one rank");
        try {
            reduce(group, {wide});
            require(false, "accepted mixed eager and captured streams");
        } catch (const std::invalid_argument&) {
            check_caller(devices[0], "mixed capture rejection changed the caller device");
        }
        cudaGraph_t empty{};
        check(cudaStreamEndCapture(streams[0], &empty), "end rejected capture");
        check(cudaGraphDestroy(empty), "destroy rejected graph");
        const auto after = snapshot(group);
        for (int r = 0; r < ranks; ++r) {
            require(after.per_rank[r].ar_calls_total == before.per_rank[r].ar_calls_total,
                    "mixed capture enqueued a collective");
        }
    }

    void replay() {
        for (int r = 0; r < ranks; ++r) {
            if (execs[r] == nullptr)
                continue;
            check(cudaSetDevice(devices[r]), "select replay device");
            check(cudaGraphLaunch(execs[r], streams[r]), "launch rank graph");
        }
    }

    ~Fixture() {
        check(cudaSetDevice(devices[0]), "select fork teardown device");
        check(cudaEventDestroy(fork), "destroy capture fork");
        check(cudaSetDevice(devices[1]), "select join teardown device");
        check(cudaEventDestroy(join), "destroy capture join");
        for (int r = 0; r < ranks; ++r) {
            check(cudaSetDevice(devices[r]), "select teardown device");
            if (execs[r] != nullptr)
                check(cudaGraphExecDestroy(execs[r]), "destroy executable graph");
            if (graphs[r] != nullptr)
                check(cudaGraphDestroy(graphs[r]), "destroy captured graph");
            check(cudaStreamDestroy(streams[r]), "destroy rank stream");
            check(cudaFree(buffers[r]), "free rank buffer");
            check(cudaFreeHost(host[r]), "free pinned staging");
        }
    }
};

void check_eager(TensorParallel& group, bool vendor, RankCounter unavailable) {
    struct Case {
        int count;
        int offset;
        RankCounter transport;
        RankCounter fallback;
    };
    const std::array<Case, 9> cases{
        {
            {row, 0, one_shot, nullptr},
            {51 * row, 0, one_shot, nullptr},
            {52 * row, 0, two_shot, nullptr},
            {wide, 0, two_shot, nullptr},
            {53 * row, 8, two_shot, nullptr},
            {79 * row, 0, two_shot, nullptr},
            {81 * row, 0, nccl, oversize},
            {wide - 1, 0, nccl, oversize},
            {wide, 1, nccl, &TpArRankCounters::ar_fallback_unaligned_total},
        },
    };
    Fixture fixture(group);
    int generation = 0;
    for (int epoch = 0; epoch < 3; ++epoch) {
        for (const auto& test : cases) {
            const auto transport = vendor ? test.transport : nccl;
            const auto before = snapshot(group);
            fixture.upload(generation);
            const ReductionRange range{test.count, test.offset};
            require(fixture.reduce(group, range) == (transport == two_shot),
                    "eager two-shot certificate disagrees with submitted transport");
            expect_route(group, before, {transport, vendor ? test.fallback : unavailable});
            fixture.verify(generation++, range, transport);
        }
    }
    fixture.reject_mixed_capture(group);
    std::puts("eager: 27 exact BF16 sums, signed zero, guard regions and width routes");
}

void check_capture(TensorParallel& group, bool joined, int count, RouteCounters route) {
    Fixture fixture(group);
    const bool owned_two_shot = joined && route.transport == two_shot;
    const auto before = snapshot(group);
    if (joined)
        fixture.capture_joined(group, count, owned_two_shot);
    else
        fixture.capture(group, count);
    if (!owned_two_shot)
        expect_route(group, before, route);
    for (int generation = 1; generation <= 4; ++generation) {
        const auto before_replay = snapshot(group);
        fixture.upload(generation);
        if (joined) {
            for (int r = 0; r < ranks; ++r) {
                check(cudaSetDevice(fixture.devices[r]), "select joined replay input device");
                check(cudaStreamSynchronize(fixture.streams[r]), "finish joined replay input");
            }
        }
        fixture.replay();
        if (joined) {
            check(cudaStreamSynchronize(fixture.streams[0]), "finish joined replay");
        }
        if (owned_two_shot) {
            group.record_fused_graph_replay(count / row, 1, 1);
            expect_route(group, before_replay, route);
        }
        fixture.verify(generation, {count}, route.transport);
    }
    if (!owned_two_shot)
        expect_route(group, before, route);
}

}

int main(int argc, char* const* argv) try {
    const std::string_view mode = argc == 2 ? argv[1] : "";
    const bool require_mnnvl = mode == "--require-mnnvl";
    const bool require_nccl = mode == "--require-nccl";
    require(argc == 1 || require_mnnvl || require_nccl, "invalid collective check arguments");
    const int caller = require_mnnvl ? 0 : 1;
    Plugins plugins{
        Plugin({"telemetry", SGLANG_TELEMETRY_CAPABILITY}),
        Plugin({"service-control", SGLANG_SERVICE_CONTROL_CAPABILITY}),
        Plugin({"execution-cuda", SGLANG_CUDA_EXECUTION_CAPABILITY}),
        Plugin({"parallel-runtime", SGLANG_PARALLEL_CAPABILITY}),
    };
    start_plugins(plugins);
    const auto& capability = plugins.back().binding;
    int visible = 0;
    check(cudaGetDeviceCount(&visible), "count visible GPUs");
    require(visible == ranks, "expose exactly two reserved GPUs through CUDA_VISIBLE_DEVICES");
    check(cudaSetDevice(caller), "select initial caller");
    const auto single = TensorParallel::place(capability, caller, 1);
    require(single[0] == caller && single[1] == -1, "wrong single-rank placement");
    auto one = TensorParallel::create(capability, single.data(), 1);
    require(one->rank_count() == 1 && one->device(0) == caller, "wrong single-rank group");
    check_quiescence(*one, 1 - caller);
    one.reset();
    check_caller(1 - caller, "single-rank destruction changed caller device");
    check(cudaSetDevice(caller), "select caller after single-rank test");
    const auto devices = TensorParallel::place(capability, 0, ranks);
    require(devices == std::array{0, 1}, "wrong two-rank placement");
    const std::array ordered{caller, 1 - caller};
    const std::array<std::size_t, ranks> workspace_limits{};
    auto group = TensorParallel::create(capability, ordered.data(), ranks,
                                        require_nccl ? workspace_limits.data() : nullptr);
    check_caller(caller, "create changed the caller device");
    require(group->rank_count() == ranks, "unexpected rank count");
    for (int r = 0; r < ranks; ++r)
        require(group->device(r) == ordered[r], "wrong rank device");
    const auto counters = snapshot(*group);
    const bool vendor = counters.mnnvl_active;
    require(!require_mnnvl || vendor, "MNNVL is required for this run");
    require(!require_nccl || !vendor, "NCCL is required for this run");
    const auto unavailable = counters.mnnvl_built
                                 ? &TpArRankCounters::ar_fallback_setup_unavailable_total
                                 : &TpArRankCounters::ar_fallback_disabled_total;
    check_eager(*group, vendor, unavailable);
    require(group->graph_eligible(), "paired capture unavailable on the managed NCCL runtime");
    check_capture(
        *group, false, row,
        {nccl, vendor ? &TpArRankCounters::ar_fallback_capture_mismatch_total : unavailable});
    check_capture(*group, false, wide, {nccl, vendor ? oversize : unavailable});
    check_capture(*group, true, 40 * row,
                  {vendor ? one_shot : nccl, vendor ? nullptr : unavailable});
    check_capture(*group, true, wide, {nccl, vendor ? oversize : unavailable});
    if (vendor) {
        check_capture(*group, true, 53 * row, {two_shot, nullptr});
        check_capture(*group, true, 60 * row, {two_shot, nullptr});
    }
    std::puts("capture: joined and independent routes, four fresh-input replays each");
    check_quiescence(*group, caller, &plugins);
    std::puts("quiescence: direct TP1 and service lifecycle TP2 CUDA events");
    check(cudaSetDevice(caller), "select destruction caller");
    group.reset();
    check_caller(caller, "destruction changed the caller device");
    bool rejected = false;
    try {
        const std::array invalid{ordered.back(), visible};
        TensorParallel::create(capability, invalid.data(), ranks);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "create accepted an invalid second device");
    check_caller(caller, "failed create changed the caller device");
    std::puts("caller device preserved across create, enqueue, capture and destruction");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
