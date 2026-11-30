#include "sglang/core/plugin_api.h"
#include "sglang/ops/sm100.h"
#include "sglang/ops/sm100_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <dlfcn.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
constexpr int width = 5120;
constexpr int group = 128;
constexpr int max_rows = 4096;
constexpr std::size_t max_elements = static_cast<std::size_t>(max_rows) * width;

enum class Inputs { finite, subnormal, nonfinite };

void require(bool condition, const char* detail) {
    if (!condition)
        throw std::runtime_error(detail);
}
void cuda(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}
void nccl(ncclResult_t status) {
    require(status == ncclSuccess, ncclGetErrorString(status));
}

struct Plugin {
    void* library;
    const SglangPluginV1* descriptor = nullptr;
    void* instance = nullptr;
    SglangCapabilityV1 capability{};

    Plugin(const std::filesystem::path& path, const SglangHostV1& host, const char* name)
        : library(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        if (library == nullptr)
            throw std::runtime_error(dlerror());
        const auto entry =
            reinterpret_cast<SglangPluginEntryV1>(dlsym(library, "sglang_plugin_v1"));
        require(entry != nullptr, "plugin entry");
        descriptor = entry();
        SglangErrorV1 error{};
        const SglangPluginArgsV1 args{};
        require(descriptor->start(&host, &args, &instance, &error) == 0, error.message);
        require(descriptor->get_capability(instance, name, &capability, &error) == 0,
                error.message);
    }
    Plugin(const Plugin&) = delete;
    Plugin& operator=(const Plugin&) = delete;
    Plugin(Plugin&&) = delete;
    Plugin& operator=(Plugin&&) = delete;
    ~Plugin() {
        SglangErrorV1 error{};
        descriptor->stop(instance, &error);
        dlclose(library);
    }
};

int resolve_attention(void* ptr, const char* name, SglangCapabilityV1* binding,
                      SglangErrorV1* error) {
    if (ptr == nullptr || std::string_view(name) != SGLANG_OPS_SM100_ATTENTION_CAPABILITY)
        return SGLANG_RESOLVE_NOT_FOUND;
    if (error != nullptr)
        *error = {};
    *binding = *static_cast<SglangCapabilityV1*>(ptr);
    return SGLANG_RESOLVE_FOUND;
}

struct Buffers {
    __nv_bfloat16* residual = nullptr;
    __nv_bfloat16* normalized = nullptr;
    SglangOpsSm100TextFp8ActivationV1 activation{};
    void allocate() {
        cuda(cudaMalloc(&residual, max_elements * sizeof(*residual)));
        cuda(cudaMalloc(&normalized, max_elements * sizeof(*normalized)));
        cuda(cudaMalloc(&activation.values, max_elements));
        cuda(cudaMalloc(&activation.scales, (max_elements / group) * sizeof(float)));
    }
};

struct Rank {
    cudaStream_t stream = nullptr;
    cudaEvent_t produced = nullptr;
    cudaEvent_t consumed = nullptr;
    __nv_bfloat16* branch = nullptr;
    __nv_bfloat16* initial = nullptr;
    __nv_bfloat16* gain = nullptr;
    __nv_bfloat16* sum = nullptr;
    Buffers outputs[2];
};

void allocate(Rank& rank, int index) {
    cuda(cudaSetDevice(index));
    cuda(cudaDeviceEnablePeerAccess(1 - index, 0));
    cuda(cudaStreamCreateWithFlags(&rank.stream, cudaStreamNonBlocking));
    cuda(cudaEventCreateWithFlags(&rank.produced, cudaEventDisableTiming));
    cuda(cudaEventCreateWithFlags(&rank.consumed, cudaEventDisableTiming));
    cuda(cudaMalloc(&rank.branch, max_elements * sizeof(*rank.branch)));
    cuda(cudaMalloc(&rank.initial, max_elements * sizeof(*rank.initial)));
    cuda(cudaMalloc(&rank.gain, width * sizeof(*rank.gain)));
    cuda(cudaMalloc(&rank.sum, max_elements * sizeof(*rank.sum)));
    for (auto& out : rank.outputs)
        out.allocate();
}

void initialize_inputs(const Rank& rank, int index, Inputs inputs) {
    cuda(cudaSetDevice(index));
    std::vector<__nv_bfloat16> host(max_elements);
    const auto fill = [&](auto sampler, __nv_bfloat16* device, int size) {
        for (int i = 0; i < size; ++i)
            host[i] = sampler(i);
        cuda(cudaMemcpy(device, host.data(), size * sizeof(host[0]), cudaMemcpyHostToDevice));
    };
    constexpr std::array<std::array<std::uint16_t, 2>, 8> subnormal{
        {
            {0x0001, 0x0000},
            {0x8001, 0x8000},
            {0x007f, 0x0001},
            {0x807f, 0x8001},
            {0x007f, 0x807f},
            {0x0001, 0x8002},
            {0x0080, 0x8001},
            {0x8080, 0x0001},
        },
    };
    constexpr std::array<std::array<std::uint16_t, 2>, 8> nonfinite{
        {
            {0x7f80, 0x3f80},
            {0xff80, 0x7f80},
            {0x7f80, 0xff80},
            {0xff80, 0xff80},
            {0x7fc1, 0x3f80},
            {0x3f80, 0xffc2},
            {0x7f81, 0xff82},
            {0x7fc3, 0xffc4},
        },
    };
    fill(
        [&](int i) -> __nv_bfloat16 {
            if (inputs == Inputs::subnormal)
                return __nv_bfloat16_raw{subnormal[i % subnormal.size()][index]};
            if (inputs == Inputs::nonfinite && i % width == 0)
                return __nv_bfloat16_raw{nonfinite[i / width % nonfinite.size()][index]};
            float value = 0.0F;
            switch (i % 16) {
            case 0:
                value = -0.0F;
                break;
            case 1:
                value = index == 0 ? -0.0F : 0.0F;
                break;
            case 2:
                value = index == 0 ? 0.0F : -0.0F;
                break;
            case 3:
                value = 0.0F;
                break;
            case 4:
                value = index == 0 ? 1.0F : -1.0F;
                break;
            case 5:
                value = index == 0 ? -1.0F : 1.0F;
                break;
            default:
                value = static_cast<float>((((i * 29) + (index * 47)) % 191) - 95) / 32.0F;
                break;
            }
            return __float2bfloat16(value);
        },
        rank.branch, max_rows* width);
    fill(
        [](int i) {
            const auto value = static_cast<float>((((i * 19) + 73) % 127) - 63) / 32.0F;
            return __float2bfloat16(i % 16 < 6 ? -0.0F : value);
        },
        rank.initial, max_rows * width);
    fill([](int i) { return __float2bfloat16(0.8125F + (static_cast<float>(i % 127) / 512.0F)); },
         rank.gain, width);
}

void sync(const std::array<Rank, 2>& ranks) {
    for (int rank = 0; rank < 2; ++rank) {
        cuda(cudaSetDevice(rank));
        cuda(cudaStreamSynchronize(ranks[rank].stream));
    }
}

void reference(const std::array<Rank, 2>& ranks, const std::array<ncclComm_t, 2>& comm,
               const SglangOpsSm100DecodeV1& ops, int rows, int launch, bool vector) {
    nccl(ncclGroupStart());
    for (int i = 0; i < 2; ++i) {
        cuda(cudaSetDevice(i));
        const auto& rank = ranks[i];
        nccl(ncclAllReduce(rank.branch, rank.sum, static_cast<std::size_t>(rows) * width,
                           ncclBfloat16, ncclSum, comm[i], rank.stream));
    }
    nccl(ncclGroupEnd());
    for (int i = 0; i < 2; ++i) {
        cuda(cudaSetDevice(i));
        const auto& rank = ranks[i];
        const auto& out = rank.outputs[0];
        if (vector) {
            cuda(static_cast<cudaError_t>(
                ops.try_prefill_rms_quantize_vector(nullptr, rank.sum, out.residual, rank.gain,
                                                    out.normalized, &out.activation, rank.stream)));
        } else {
            cuda(static_cast<cudaError_t>(ops.tensor_core_prefill_rms_quantize(
                nullptr, rank.sum, out.residual, rank.gain, width, rows, out.normalized,
                &out.activation, rank.stream, launch)));
        }
    }
}

void peer(const std::array<Rank, 2>& ranks, const SglangOpsSm100DecodeV1& ops, int rows, int launch,
          bool vector) {
    for (int i = 0; i < 2; ++i) {
        cuda(cudaSetDevice(i));
        cuda(cudaEventRecord(ranks[i].produced, ranks[i].stream));
    }
    for (int i = 0; i < 2; ++i) {
        cuda(cudaSetDevice(i));
        const auto& rank = ranks[i];
        const auto& remote = ranks[1 - i];
        const auto& out = rank.outputs[1];
        cuda(cudaStreamWaitEvent(rank.stream, remote.produced));
        const SglangOpsSm100PrefillPeerNormRowV1 row{
            rank.branch, out.residual, rank.gain, out.normalized, out.activation,
        };
        cuda(static_cast<cudaError_t>(
            ops.prefill_peer_rms_quantize_rows(nullptr, &row, remote.branch, i, rows,
                                               static_cast<int32_t>(vector), launch, rank.stream)));
        cuda(cudaEventRecord(rank.consumed, rank.stream));
    }
    for (int i = 0; i < 2; ++i) {
        cuda(cudaSetDevice(i));
        cuda(cudaStreamWaitEvent(ranks[i].stream, ranks[1 - i].consumed));
    }
}

std::size_t differing_bytes(const void* first, const void* second, std::size_t bytes) {
    std::vector<unsigned char> a(bytes);
    std::vector<unsigned char> b(bytes);
    cuda(cudaMemcpy(a.data(), first, bytes, cudaMemcpyDeviceToHost));
    cuda(cudaMemcpy(b.data(), second, bytes, cudaMemcpyDeviceToHost));
    std::size_t differences = 0;
    for (std::size_t offset = 0; offset < bytes; ++offset)
        differences += static_cast<std::size_t>(a[offset] != b[offset]);
    return differences;
}

bool compare(const std::array<Rank, 2>& ranks, int rows, int launch, bool vector) {
    bool same = true;
    for (int i = 0; i < 2; ++i) {
        cuda(cudaSetDevice(i));
        const auto& a = ranks[i].outputs[0];
        const auto& b = ranks[i].outputs[1];
        const auto elements = static_cast<std::size_t>(rows) * width;
        const auto bfloat_bytes = elements * sizeof(__nv_bfloat16);
        const auto residual = differing_bytes(a.residual, b.residual, bfloat_bytes);
        const auto normalized = differing_bytes(a.normalized, b.normalized, bfloat_bytes);
        const auto values = differing_bytes(a.activation.values, b.activation.values, elements);
        const auto scales = differing_bytes(a.activation.scales, b.activation.scales,
                                            (elements / group) * sizeof(float));
        std::cout << "rows=" << rows << " rank=" << i << " plan=" << launch << " vector=" << vector
                  << " differing_bytes " << residual << ' ' << normalized << ' ' << values << ' '
                  << scales << '\n';
        same &= (residual == 0 && normalized == 0 && values == 0 && scales == 0);
    }
    return same;
}
}

int main(int argc, const char* const* argv) try {
    require(argc == 1 || argc == 4, "prefill-peer-parity [ATTENTION BASE_OPS CANDIDATE_OPS]");
    const auto* attention_path =
        argc == 4 ? argv[1] : std::getenv("SGLANG_TEST_OPS_SM100_ATTENTION_PLUGIN");
    const auto* candidate_path = argc == 4 ? argv[3] : std::getenv("SGLANG_TEST_OPS_SM100_PLUGIN");
    const auto* baseline_path = argc == 4 ? argv[2] : candidate_path;
    require(attention_path != nullptr && baseline_path != nullptr && candidate_path != nullptr,
            "provide the attention and operator plugin paths");
    SglangHostV1 host{
        SGLANG_PLUGIN_ABI_V1, sizeof(SglangHostV1), nullptr, resolve_attention, nullptr, nullptr,
    };
    Plugin attention(attention_path, host, SGLANG_OPS_SM100_ATTENTION_CAPABILITY);
    host.context = &attention.capability;
    const Plugin baseline(baseline_path, host, SGLANG_OPS_SM100_CAPABILITY);
    const Plugin candidate(candidate_path, host, SGLANG_OPS_SM100_CAPABILITY);
    const auto& reference_ops =
        *static_cast<const SglangOpsSm100V1*>(baseline.capability.api)->decode;
    const auto& candidate_ops =
        *static_cast<const SglangOpsSm100V1*>(candidate.capability.api)->decode;
    require(candidate_ops.struct_size >= sizeof(SglangOpsSm100DecodeV1) &&
                candidate_ops.prefill_peer_rms_quantize_rows != nullptr,
            "candidate fused entry");
    require(candidate_ops.prefill_peer_rms_quantize_rows(nullptr, nullptr, nullptr, 0, 1, 0, 0,
                                                         nullptr) == cudaErrorInvalidValue,
            "null peer record was not rejected");
    std::array<Rank, 2> ranks;
    for (int i = 0; i < 2; ++i)
        allocate(ranks[i], i);
    std::array<ncclComm_t, 2> comm{};
    std::array devices{0, 1};
    nccl(ncclCommInitAll(comm.data(), 2, devices.data()));
    struct Check {
        int rows;
        int launch;
        bool vector;
    };
    const Check controls[]{
        {1, 0, false},   {7, 0, false},    {31, 1, false},   {32, 1, false},   {33, 2, false},
        {51, 0, false},  {52, 0, false},   {63, 0, false},   {80, 0, false},   {81, 0, false},
        {255, 0, false}, {1024, 0, false}, {3072, 0, false}, {4096, 3, false}, {4096, 0, true},
    };
    bool identical = true;
    for (const auto [inputs, label] : {
             std::pair{Inputs::finite, "finite"},
             std::pair{Inputs::subnormal, "subnormal"},
             std::pair{Inputs::nonfinite, "nonfinite"},
         }) {
        std::cout << "inputs=" << label << '\n';
        for (int i = 0; i < 2; ++i)
            initialize_inputs(ranks[i], i, inputs);
        for (const auto [rows, launch, vector] : controls) {
            for (int i = 0; i < 2; ++i) {
                cuda(cudaSetDevice(i));
                const auto& rank = ranks[i];
                for (const auto& out : rank.outputs) {
                    cuda(cudaMemcpyAsync(out.residual, rank.initial,
                                         static_cast<std::size_t>(rows) * width *
                                             sizeof(*rank.initial),
                                         cudaMemcpyDeviceToDevice, rank.stream));
                }
            }
            reference(ranks, comm, reference_ops, rows, launch, vector);
            peer(ranks, candidate_ops, rows, launch, vector);
            sync(ranks);
            identical &= compare(ranks, rows, launch, vector);
        }
    }
    for (int i = 0; i < 2; ++i) {
        cuda(cudaSetDevice(i));
        nccl(ncclCommDestroy(comm[i]));
    }
    return identical ? 0 : 2;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
