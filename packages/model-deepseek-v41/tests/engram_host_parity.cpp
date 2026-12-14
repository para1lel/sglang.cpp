#include "sglang/model_deepseek_v41/detail/engram_host.h"
#include "sglang/model_deepseek_v41/detail/target_cleanup.h"
#include "sglang/ops_deepseek_v41/abi.h"
#include <cuda.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace model = sglang::deepseek_v41;
using model::check_cuda;
using Api = SglangOpsDeepSeekSamplingEngramV1;
using Layout = SglangOpsDeepSeekEngramHashLayoutV1;
using Peers = SglangOpsDeepSeekEngramPeerTablesV1;
using Row = SglangOpsDeepSeekEngramPackedRowV1;
using View = SglangOpsDeepSeekEngramHostTableV1;
constexpr std::array<int, 4> devices{0, 1, 2, 3};
constexpr std::array sizes{1, 6, 48, 96, 384, 2048, 2500, 4097};
constexpr size_t width = model::engram_row_width;
constexpr size_t columns = model::engram_columns;
constexpr size_t lookbacks = model::engram_lookbacks;
constexpr size_t output_width = columns * width;
constexpr int tile = 2048;
constexpr uint32_t high_rows = 1U << 24U;
constexpr size_t high_bytes = high_rows * sizeof(Row);
static_assert(sizeof(Row) == 264 && high_bytes > UINT32_MAX);
static_assert(7943 * sizeof(Row) < (2U << 20U) && 7944 * sizeof(Row) > (2U << 20U));
static_assert(columns == 24 && width == 256 && lookbacks == 4 && sizes.back() == (2 * tile) + 1);

void require(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
void driver(CUresult status, const char* op) {
    if (status != CUDA_SUCCESS) {
        const char* reason = nullptr;
        static_cast<void>(cuGetErrorString(status, &reason));
        throw std::runtime_error(std::string(op) + ": " + (reason != nullptr ? reason : "unknown"));
    }
}
void cleanup(bool ok) noexcept {
    if (!ok) {
        static_cast<void>(std::fputs("Engram parity resource cleanup failed\n", stderr));
        std::terminate();
    }
}
struct DeviceFree {
    int device = 0;
    void operator()(void* p) const noexcept {
        int previous = 0;
        cleanup(cudaGetDevice(&previous) == cudaSuccess);
        cleanup(cudaSetDevice(device) == cudaSuccess);
        cleanup(cudaFree(p) == cudaSuccess);
        cleanup(cudaSetDevice(previous) == cudaSuccess);
    }
};
template <class T> using Buffer = std::unique_ptr<T, DeviceFree>;
template <class T> Buffer<T> allocate(size_t count) {
    int device = 0;
    check_cuda(cudaGetDevice(&device));
    void* raw = nullptr;
    check_cuda(cudaMalloc(&raw, count * sizeof(T)));
    return Buffer<T>(static_cast<T*>(raw), DeviceFree{device});
}
template <class T> Buffer<T> upload(const void* src, size_t count) {
    auto result = allocate<T>(count);
    check_cuda(cudaMemcpy(result.get(), src, count * sizeof(T), cudaMemcpyHostToDevice));
    return result;
}

Layout make_layout(size_t layer) {
    constexpr uint64_t multipliers[][lookbacks]{
        {76632096046245, 4839876093313, 35959672319349, 73987337458391},
        {67716810739261, 51510806800915, 30921347202721, 82619226485591},
    };
    constexpr std::array<uint32_t, columns> primes{
        509, 547, 563, 521, 503, 557, 509, 547, 563, 521, 503, 557,
        509, 547, 487, 569, 571, 577, 587, 593, 599, 601, 607, 613,
    };
    Layout layout{};
    std::copy_n(multipliers[layer], lookbacks, layout.multipliers);
    uint32_t offset = 0;
    for (size_t i = 0; i < columns; ++i) {
        const auto p = primes[i];
        layout.columns[i] = {UINT64_MAX / p, p, offset};
        offset += p;
    }
    layout.num_shards = static_cast<int32_t>(devices.size());
    for (size_t r = 0; r < devices.size(); ++r)
        layout.shard_end[r] = static_cast<uint32_t>(offset * (r + 1) / devices.size());
    require(layout.columns[15].offset == 7943 && offset < (1U << 15U), "invalid compact geometry");
    return layout;
}
void encode(uint8_t* out, uint32_t id, size_t layer) {
    for (unsigned i = 0; i < 5; ++i)
        out[i] = static_cast<uint8_t>(0x38U + ((id >> (3U * i)) & 7U));
    out[5] = static_cast<uint8_t>(0x38U + layer);
    out[6] = 0;
    out[7] = 0x80;
    out[8] = 0x7f;
    out[9] = 0xff;
    out[10] = 0x7e;
    out[11] = 0xfe;
    for (size_t i = 12; i < width; ++i)
        out[i] = static_cast<uint8_t>(id + (17 * i) + (31 * layer));
    for (size_t i = 32; i <= 128; i += 32)
        out[i] = 0x38;
    out[129] = 0x7e;
}
std::string_view bytes(const std::vector<uint8_t>& data) {
    return {reinterpret_cast<const char*>(data.data()), data.size()};
}
struct Tables {
    size_t layer;
    Layout layout;
    Peers peers{};
    std::array<Buffer<uint64_t>, devices.size()> values, scales;
    std::shared_ptr<const model::detail::EngramHostTable> host;

    explicit Tables(size_t index) : layer(index), layout(make_layout(index)) {
        constexpr size_t groups = model::engram_scale_width;
        static_assert(groups == 8);
        constexpr std::array<uint8_t, 5> exponents{127, 0, 255, 1, 254};
        const auto rows = layout.shard_end[devices.size() - 1];
        std::vector<uint8_t> fp8(rows * width);
        std::vector<uint8_t> ue8(rows * groups);
        for (uint32_t id = 0; id < rows; ++id) {
            encode(fp8.data() + (id * width), id, layer);
            auto* row = ue8.data() + (id * groups);
            std::copy(exponents.begin(), exponents.end(), row);
            row[5] = static_cast<uint8_t>(96U + (id % 64U));
            row[6] = static_cast<uint8_t>(96U + ((id / 64U) % 64U));
            row[7] = static_cast<uint8_t>(125U + (id / 4096U));
        }
        host = model::detail::load_engram_host_table(devices, {rows, bytes(fp8), bytes(ue8)});
        size_t first = 0;
        for (size_t r = 0; r < devices.size(); ++r) {
            const model::DeviceGuard guard(devices[r]);
            const size_t count = layout.shard_end[r] - first;
            values[r] =
                upload<uint64_t>(fp8.data() + (first * width), count * width / sizeof(uint64_t));
            scales[r] = upload<uint64_t>(ue8.data() + (first * groups), count);
            peers.values[r] = values[r].get();
            peers.scales[r] = scales[r].get();
            check_cuda(cudaStreamSynchronize(nullptr));
            first += count;
        }
    }
};

struct SparseTable {
    CUdeviceptr base = 0;
    size_t extent = 0;
    bool mapped = false;
    SparseTable() = default;
    SparseTable(const SparseTable&) = delete;
    SparseTable& operator=(const SparseTable&) = delete;
    SparseTable(SparseTable&&) = delete;
    SparseTable& operator=(SparseTable&&) = delete;
    ~SparseTable() {
        if (mapped)
            cleanup(cuMemUnmap(base + high_bytes, extent) == CUDA_SUCCESS);
        if (base != 0)
            cleanup(cuMemAddressFree(base, high_bytes + extent) == CUDA_SUCCESS);
    }
    View map(const model::detail::EngramHostTable& host) {
        const auto alignment = host.vmm_alignment_bytes;
        require(alignment != 0 && high_bytes % alignment == 0, "need aligned HOST_NUMA VMM");
        extent = host.mapped_bytes;
        driver(cuMemAddressReserve(&base, high_bytes + extent, alignment, 0, 0),
               "reserve sparse VA");
        CUmemGenericAllocationHandle handle{};
        const auto original = reinterpret_cast<CUdeviceptr>(host.packed_rows.front());
        require(original % alignment == 0, "unaligned source VMM address");
        driver(cuMemRetainAllocationHandle(&handle, reinterpret_cast<void*>(original)),
               "retain packed host table");
        const auto result = cuMemMap(base + high_bytes, extent, 0, handle, 0);
        mapped = result == CUDA_SUCCESS;
        driver(cuMemRelease(handle), "release retained handle");
        driver(result, "map sparse tail");
        std::array<CUmemAccessDesc, devices.size()> access{};
        for (size_t r = 0; r < devices.size(); ++r) {
            access[r].location = {CU_MEM_LOCATION_TYPE_DEVICE, {devices[r]}};
            access[r].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        driver(cuMemSetAccess(base + high_bytes, extent, access.data(), access.size()),
               "enable sparse reads");
        return {reinterpret_cast<const void*>(base), host.total_rows + high_rows, sizeof(Row)};
    }
};

using TokenMap = std::array<uint32_t, 257>;
using History = std::array<int32_t, sizes.back() * lookbacks>;
TokenMap token_map() {
    TokenMap result{};
    for (size_t i = 1; i < result.size(); ++i)
        result[i] = static_cast<uint32_t>((65537 * i) % 99092);
    result[1] = 1;
    result[2] = UINT32_MAX;
    return result;
}
History history(unsigned seed) {
    History ids{};
    ids.front() = seed == 0 ? 0 : 1;
    uint32_t state = 123456U + seed;
    for (size_t i = lookbacks; i < ids.size(); ++i) {
        state = (state * 1664525U) + 1013904223U;
        ids[i] = static_cast<int32_t>(state % std::tuple_size_v<TokenMap>);
    }
    return ids;
}
void check_row(const uint16_t* out, uint32_t expected, const Tables& table) {
    uint32_t decoded = 0;
    for (unsigned i = 0; i < 5; ++i) {
        const unsigned bits = out[i];
        require(bits >= 0x3f80 && bits <= 0x3ff0 && bits % 16 == 0, "invalid BF16 row tag");
        decoded |= ((bits - 0x3f80U) / 16U) << (3U * i);
    }
    require(decoded == expected, "gather disagrees with CPU modulo oracle");
    require(out[5] == 0x3f80 + (16 * table.layer), "wrong layer tag");
    require(out[6] == 0 && out[7] == 0x8000, "E4M3 signed zero changed");
    require(out[32] == 0x0040 && out[96] == 0x0080, "incorrect minimum UE8M0 scales");
    require((out[64] & 0x7fffU) > 0x7f80U, "UE8M0 NaN scale became numeric");
    require(out[128] == 0x7f00 && out[129] == 0x7f80, "incorrect UE8M0 maximum or overflow");
}
void verify(const Tables& table, const TokenMap& map, const History& ids, const uint16_t* host,
            const uint16_t* peer, size_t count) {
    const auto n = count * output_width;
    if (std::memcmp(host, peer, n * sizeof(uint16_t)) != 0) {
        const auto* first = std::mismatch(host, host + n, peer).first;
        const auto i = static_cast<size_t>(first - host);
        std::cerr << "BF16 mismatch row=" << i / output_width << " column=" << i / width % columns
                  << " lane=" << i % width << " host=0x" << std::hex << host[i] << " peer=0x"
                  << peer[i] << std::dec << '\n';
        throw std::runtime_error("packed host and P2P bytes differ");
    }
    for (size_t row = 0; row < count; ++row) {
        uint64_t hash = 0;
        for (size_t k = 0; k < lookbacks; ++k) {
            const auto token = static_cast<size_t>(ids[(row * lookbacks) + k]);
            hash ^= map[token] * table.layout.multipliers[k];
            if (k == 0)
                continue;
            for (size_t head = 0; head < model::engram_heads; ++head) {
                const auto col = ((k - 1) * model::engram_heads) + head;
                const auto& c = table.layout.columns[col];
                const auto expected = c.offset + static_cast<uint32_t>(hash % c.prime);
                check_row(host + (row * output_width) + (col * width), expected, table);
            }
        }
    }
}

struct Launch {
    int rows;
    int cap;
};
struct Probe {
    const Api& api;
    const Tables& table;
    int device;
    View view;
    model::DeviceStream main;
    cudaStream_t background = nullptr;
    cudaEvent_t fork = nullptr;
    std::array<cudaEvent_t, 2> ready{}, consumed{};
    model::detail::TargetEventOwner events;
    const TokenMap map = token_map();
    Buffer<uint32_t> tm = upload<uint32_t>(map.data(), map.size());
    Buffer<int32_t> ids = allocate<int32_t>(std::tuple_size_v<History>);
    Buffer<uint16_t> host = allocate<uint16_t>(sizes.back() * output_width);
    Buffer<uint16_t> peer = allocate<uint16_t>(sizes.back() * output_width);
    std::array<Buffer<uint16_t>, 2> slot{
        allocate<uint16_t>(tile * output_width),
        allocate<uint16_t>(tile * output_width),
    };
    std::unique_ptr<uint16_t[]> actual =
        std::make_unique_for_overwrite<uint16_t[]>(sizes.back() * output_width);
    std::unique_ptr<uint16_t[]> expected =
        std::make_unique_for_overwrite<uint16_t[]>(sizes.back() * output_width);

    Probe(const Api& ops, const Tables& tables, size_t rank)
        : api(ops), table(tables), device(devices[rank]),
          view{table.host->packed_rows[rank], table.host->total_rows, sizeof(Row)}, main(device),
          events(model::detail::create_target_events(
              device, {&fork, ready.data(), &ready[1], consumed.data(), &consumed[1]},
              &background)) {
        check_cuda(cudaStreamSynchronize(nullptr));
    }
    ~Probe() {
        cleanup(cudaStreamSynchronize(main.get()) == cudaSuccess);
        cleanup(cudaStreamSynchronize(background) == cudaSuccess);
    }
    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;
    Probe(Probe&&) = delete;
    Probe& operator=(Probe&&) = delete;
    void validate() const {
        const auto launch = [&](const Layout& layout, View input, int rows, int cap) {
            return api.engram_gather_host(ids.get(), tm.get(), layout, input, host.get(), rows, cap,
                                          main.get());
        };
        check_cuda(api.engram_gather_host(nullptr, nullptr, {}, {}, nullptr, 0, 0, main.get()));
        const auto& l = table.layout;
        require(launch(l, view, -1, 24) == cudaErrorInvalidValue, "accepted negative rows");
        require(launch(l, view, 1, 0) == cudaErrorInvalidValue, "accepted zero CTA cap");
        auto bad = view;
        bad.row_stride_bytes = 256;
        require(launch(l, bad, 1, 24) == cudaErrorInvalidValue, "accepted unpacked stride");
        bad = view;
        bad.packed_rows = static_cast<const uint8_t*>(view.packed_rows) + 1;
        require(launch(l, bad, 1, 24) == cudaErrorInvalidValue, "accepted misaligned table");
        bad = view;
        --bad.total_rows;
        require(launch(l, bad, 1, 24) == cudaErrorInvalidValue, "accepted undersized table");
        auto layout = l;
        layout.columns[0].offset = UINT32_MAX;
        require(launch(layout, view, 1, 24) == cudaErrorInvalidValue, "accepted wrapped range");
        layout = l;
        ++layout.columns[0].reciprocal;
        require(launch(layout, view, 1, 24) == cudaErrorInvalidValue,
                "accepted invalid reciprocal");
        layout = l;
        layout.columns[0].prime = 0;
        require(launch(layout, view, 1, 24) == cudaErrorInvalidValue, "accepted zero divisor");
    }
    void reference(const History& input, int rows) const {
        const auto n = static_cast<size_t>(rows);
        model::copy_h2d(ids.get(), n * lookbacks * sizeof(int32_t), input.data(), main.get());
        model::fill_async(peer.get(), 0xa5, n * output_width * sizeof(uint16_t), main.get());
        check_cuda(api.engram_gather_p2p(ids.get(), tm.get(), table.layout, table.peers, peer.get(),
                                         rows, main.get()));
    }
    void compare(const History& input, int rows) const {
        const auto n = static_cast<size_t>(rows) * output_width * sizeof(uint16_t);
        model::copy_d2h(actual.get(), n, host.get(), main.get());
        model::copy_d2h(expected.get(), n, peer.get(), main.get());
        main.synchronize();
        verify(table, map, input, actual.get(), expected.get(), static_cast<size_t>(rows));
    }
    void direct(const Layout& layout, View input, Launch launch) const {
        const auto n = static_cast<size_t>(launch.rows) * output_width * sizeof(uint16_t);
        model::fill_async(host.get(), 0x5a, n, main.get());
        check_cuda(api.engram_gather_host(ids.get(), tm.get(), layout, input, host.get(),
                                          launch.rows, launch.cap, main.get()));
    }
    void tiled(Launch launch) const {
        check_cuda(cudaEventRecord(fork, main.get()));
        check_cuda(cudaStreamWaitEvent(background, fork, 0));
        size_t index = 0;
        for (int first = 0; first < launch.rows; first += tile, index ^= 1U) {
            const auto offset = static_cast<size_t>(first);
            const int count = std::min(tile, launch.rows - first);
            const auto n = static_cast<size_t>(count) * output_width * sizeof(uint16_t);
            if (first >= 2 * tile)
                check_cuda(cudaStreamWaitEvent(background, consumed[index], 0));
            model::fill_async(slot[index].get(), 0x5a, n, background);
            check_cuda(api.engram_gather_host(ids.get() + (offset * lookbacks), tm.get(),
                                              table.layout, view, slot[index].get(), count,
                                              launch.cap, background));
            check_cuda(cudaEventRecord(ready[index], background));
            check_cuda(cudaStreamWaitEvent(main.get(), ready[index], 0));
            model::copy_d2d(host.get() + (offset * output_width), n, slot[index].get(), main.get());
            check_cuda(cudaEventRecord(consumed[index], main.get()));
        }
    }
    void exercise(View sparse) const {
        const auto original = history(0);
        const auto changed = history(1);
        require(table.layout.multipliers[0] % table.layout.columns[0].prime != 0,
                "replay inputs do not distinguish the first row");
        auto shifted = table.layout;
        for (auto& c : shifted.columns)
            c.offset += high_rows;
        reference(original, 6);
        direct(shifted, sparse, {.rows = 6, .cap = 24});
        compare(original, 6);
        validate();
        for (const int rows : sizes) {
            for (const int cap : {24, 148}) {
                const Launch launch{.rows = rows, .cap = cap};
                std::cout << "layer=" << model::engram_layers[table.layer] << " rank=" << device
                          << " rows=" << rows << " ctas=" << cap << '\n';
                reference(original, rows);
                direct(table.layout, view, launch);
                compare(original, rows);
                model::DecodeGraph graph(device, main.get());
                require(graph.capture([&] { tiled(launch); }), "gather graph capture rejected");
                for (const auto* input : {&original, &changed}) {
                    reference(*input, rows);
                    model::fill_async(host.get(), 0x55,
                                      static_cast<size_t>(rows) * output_width * sizeof(uint16_t),
                                      main.get());
                    graph.launch();
                    compare(*input, rows);
                }
            }
        }
    }
};

void gate_masks(const Api& api, int device) {
    constexpr int rows = 6;
    constexpr size_t hidden = static_cast<size_t>(model::hidden_width) * model::hc_streams;
    constexpr size_t projected = hidden + model::hidden_width;
    constexpr uint16_t one = 0x3f80;
    constexpr uint16_t two = 0x4000;
    using Mask = std::array<uint16_t, rows>;
    constexpr Mask image{0, 1, 0, 0x8000, 0xffff, 0};
    constexpr Mask changed{1, 0, 1, 0, 0, 1};
    const model::DeviceStream stream(device);
    const std::vector<uint16_t> ones(rows * projected, one);
    const auto projection = upload<uint16_t>(ones.data(), ones.size());
    const auto gains = upload<uint16_t>(ones.data(), hidden);
    const auto mask = allocate<uint16_t>(rows);
    const auto residual = allocate<uint16_t>(rows * hidden);
    std::vector<uint16_t> out(rows * hidden);
    check_cuda(cudaStreamSynchronize(nullptr));
    const auto launch = [&](const uint16_t* bits) {
        check_cuda(api.engram_gate(residual.get(), gains.get(), projection.get(), gains.get(), bits,
                                   rows, stream.get()));
    };
    model::DecodeGraph graph(device, stream.get());
    require(graph.capture([&] { launch(mask.get()); }), "gate graph capture rejected");
    for (const Mask* pattern : std::array<const Mask*, 3>{nullptr, &image, &changed}) {
        model::copy_h2d(residual.get(), out.size() * sizeof(uint16_t), ones.data(), stream.get());
        if (pattern == nullptr) {
            launch(nullptr);
        } else {
            model::copy_h2d(mask.get(), sizeof(Mask), pattern->data(), stream.get());
            graph.launch();
        }
        model::copy_d2h(out.data(), out.size() * sizeof(uint16_t), residual.get(), stream.get());
        stream.synchronize();
        for (size_t i = 0; i < out.size(); ++i) {
            const bool masked = pattern != nullptr && (*pattern)[i / hidden] != 0;
            require(out[i] == (masked ? one : two), "image mask or projected residual mismatch");
        }
    }
}
void run(const Api& api) {
    driver(cuInit(0), "cuInit");
    for (const int device : devices) {
        check_cuda(cudaSetDevice(device));
        for (const int peer : devices)
            if (peer != device)
                check_cuda(cudaDeviceEnablePeerAccess(peer, 0));
    }
    for (size_t layer = 0; layer < model::engram_layers.size(); ++layer) {
        const Tables tables(layer);
        SparseTable alias;
        const auto sparse = alias.map(*tables.host);
        for (size_t r = 0; r < devices.size(); ++r) {
            const model::DeviceGuard guard(devices[r]);
            Probe(api, tables, r).exercise(sparse);
            if (layer == 0)
                gate_masks(api, devices[r]);
        }
    }
    require(model::detail::retry_engram_host_releases(), "host teardown pending");
    for (const int device : devices) {
        check_cuda(cudaSetDevice(device));
        for (const int peer : devices)
            if (peer != device)
                check_cuda(cudaDeviceDisablePeerAccess(peer));
    }
    for (const int device : devices) {
        check_cuda(cudaSetDevice(device));
        check_cuda(cudaDeviceReset());
    }
}
void exercise_plugin(std::string_view expected_path, const SglangPluginArgsV1& args) {
    const auto* plugin = sglang_plugin_v2();
    Dl_info loaded{};
    require(dladdr(plugin, &loaded) != 0 && loaded.dli_fname != nullptr &&
                expected_path == loaded.dli_fname,
            "linked plugin differs from selected installation");
    require(plugin != nullptr && plugin->abi_version == SGLANG_PLUGIN_ABI_V2 &&
                plugin->struct_size == sizeof(SglangPluginV2) && plugin->start != nullptr &&
                plugin->activate != nullptr && plugin->ready != nullptr &&
                plugin->get_capability != nullptr && plugin->quiesce != nullptr &&
                plugin->stop != nullptr,
            "incompatible plugin ABI");
    SglangErrorV1 error{};
    void* state = nullptr;
    require(plugin->start(nullptr, &args, &state, &error) == 0, error.message);
    const auto stop = [plugin](void* instance) {
        cleanup(plugin->quiesce(instance, nullptr) == 0);
        cleanup(plugin->stop(instance, nullptr) == 0);
    };
    const std::unique_ptr<void, decltype(stop)> owner(state, stop);
    require(plugin->activate(state, &error) == 0, error.message);
    require(plugin->ready(state) == 1, "plugin not ready");
    SglangCapabilityV1 capability{};
    require(
        plugin->get_capability(state, SGLANG_OPS_DEEPSEEK_V41_CAPABILITY, &capability, &error) == 0,
        error.message);
    const auto* ops = static_cast<const SglangOpsDeepSeekV41V1*>(capability.api);
    require(ops != nullptr && ops->abi_version == SGLANG_OPS_DEEPSEEK_V41_ABI_V5 &&
                ops->struct_size == sizeof(*ops),
            "incompatible DeepSeek ops ABI");
    const auto& api = ops->sampling_engram;
    require(api.engram_gather_host != nullptr && api.engram_gather_p2p != nullptr &&
                api.engram_gate != nullptr,
            "missing Engram entry");
    run(api);
}
}

int main(int argc, char* const* argv) {
    try {
        require(argc == 3 && std::string_view(argv[1]) == "--lmcache-disable",
                "usage: engram_host_parity --lmcache-disable OPS_PLUGIN");
        exercise_plugin(argv[2], {1, argv + 1});
        std::puts("engram_host_parity passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "engram_host_parity: " << error.what() << '\n';
        return 1;
    }
}
