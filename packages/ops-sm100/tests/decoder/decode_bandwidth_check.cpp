#include "sglang/ops_sm100/testing/cuda_fixture.h"
#include "sglang/decoder_cuda.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using BFloat = __nv_bfloat16;
using sglang::TextFp8Activation;
using sglang::decoder::decode_bf16_gdn_gates;
using sglang::decoder::decode_bf16_lm_head;
using sglang::decoder::decode_bf16_lm_head_batch_rows;
using sglang::decoder::decode_quantize_fp8;
using sglang::decoder::DecodeHeadProjections;
using sglang::decoder::try_verify_bf16_gdn_gates;
using sglang::decoder::try_verify_bf16_gdn_gates_local;
using sglang::decoder::VerifyGdnGateRow;

constexpr int hidden = 5120;
constexpr int gates = sglang::text_gdn_value_heads;

struct Launch {
    dim3 grid;
    dim3 block;
};

struct ExpectedLaunches {
    unsigned count;
    unsigned blocks;
    unsigned threads;
    unsigned packets = 1;
};

struct LaunchTrace {
    std::array<Launch, 4> launches;
    unsigned successful_launches = 0;
    unsigned attempted_launches = 0;
    bool reject_launch = false;
};

LaunchTrace& launch_trace() {
    static LaunchTrace state{};
    return state;
}

using cuda_fixture::check;

void require_launches(ExpectedLaunches expected, const char* message) {
    if (launch_trace().successful_launches != expected.count) {
        throw std::runtime_error(message);
    }
    for (unsigned index = 0; index < expected.count; ++index) {
        const auto [grid, block] = launch_trace().launches[index];
        if (grid.x != expected.blocks || grid.y != expected.packets || grid.z != 1 ||
            block.x != expected.threads || block.y != 1 || block.z != 1) {
            throw std::runtime_error(message);
        }
    }
}

template <typename Value> class Device : public cuda_fixture::DeviceBuffer<Value> {
    using Buffer = cuda_fixture::DeviceBuffer<Value>;

  public:
    using Buffer::Buffer;

    void reset() {
        check(cudaMemset(Buffer::data, 0x55, Buffer::count * sizeof(Value)));
    }

    void match(const Device& reference, const char* message) const {
        std::vector<Value> actual(Buffer::count);
        std::vector<Value> expected(Buffer::count);
        Buffer::download(actual);
        reference.download(expected);
        if (std::memcmp(actual.data(), expected.data(), Buffer::count * sizeof(Value)) != 0) {
            throw std::runtime_error(message);
        }
    }
};

void fill(const Device<BFloat>& device, unsigned seed) {
    const auto count = device.count;
    std::vector<BFloat> host(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto sample =
            static_cast<int>((((index + seed) * (31 + seed)) ^ (index >> 4U)) % 127) - 63;
        host[index] = __float2bfloat16(static_cast<float>(sample) * 0.03125F);
    }
    device.upload(host.data());
}

void verification_gates(int channels, decltype(&try_verify_bf16_gdn_gates) gate) {
    constexpr int packet = sglang::decoder::target_split_eager_max_rows;
    constexpr int capacity = SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1;
    constexpr int input_elements = (capacity * hidden) + 1;
    const auto channel_count = static_cast<std::size_t>(channels);
    const auto weight_elements = channel_count * hidden;
    const auto result_elements = (channel_count * 2 * capacity) + 2;
    Device<BFloat> input(input_elements);
    Device<BFloat> weight_b(weight_elements);
    Device<BFloat> weight_a(weight_elements);
    Device<BFloat> expected(result_elements);
    Device<BFloat> actual(result_elements);
    fill(input, 5);
    fill(weight_b, 17);
    fill(weight_a, 19);
    const auto make_rows = [&](BFloat* output) {
        std::array<VerifyGdnGateRow, capacity> rows{};
        for (std::size_t row = 0; row < rows.size(); ++row) {
            rows[row] = {
                input.data + (row * hidden),
                output + 1 + (row * channel_count),
                output + 1 + ((capacity + row) * channel_count),
            };
        }
        return rows;
    };
    const auto reference = make_rows(expected.data);
    auto rows = make_rows(actual.data);
    const auto launch = [&](const VerifyGdnGateRow* projection_rows, int count) {
        if (const auto result =
                gate(weight_b.data, weight_a.data, projection_rows, count, nullptr)) {
            check(*result);
        } else {
            throw std::runtime_error("Verification gate rejected a supported shape");
        }
    };
    for (const int count : {
             2,
             3,
             4,
             5,
             6,
             10,
             packet - 1,
             packet,
             packet + 1,
             packet + 3,
             2 * packet,
             3 * packet,
             capacity - 2,
             capacity - 1,
             capacity,
         }) {
        actual.reset();
        expected.reset();
        const int tile_rows = count < packet ? count : packet;
        for (int first = 0; first < count;) {
            const int remaining = count - first;
            const int packet_rows = remaining == 6 ? 4 : std::min(remaining, 5);
            launch(reference.data() + first, packet_rows);
            first += packet_rows;
        }
        launch_trace().successful_launches = 0;
        launch(rows.data(), count);
        require_launches(
            {
                1,
                static_cast<unsigned>(2 * channels),
                static_cast<unsigned>(32 * tile_rows),
                static_cast<unsigned>((count + tile_rows - 1) / tile_rows),
            },
            "Verification gate grid mismatch");
        actual.match(expected, "Verification gates changed BF16 output or guards");
    }
    launch_trace().attempted_launches = 0;
    for (const int count : {0, 1, capacity + 1}) {
        if (gate(weight_b.data, weight_a.data, rows.data(), count, nullptr)) {
            throw std::runtime_error("Verification gates accepted an unsupported tail");
        }
    }
    rows.back().input += 1;
    if (gate(weight_b.data, weight_a.data, rows.data(), capacity, nullptr) ||
        launch_trace().attempted_launches != 0) {
        throw std::runtime_error("Verification gates submitted an invalid wide packet");
    }
}

struct ProjectionShape {
    int width;
    int rows;
    int offset;
    bool gdn;
};

void projection(ProjectionShape shape, ExpectedLaunches expected_launches) {
    const auto [width, rows, offset, gdn] = shape;
    const Device<BFloat> input(width + 1);
    const Device<BFloat> first((rows * width) + 1);
    const Device<BFloat> second((rows * width) + 1);
    Device<BFloat> expected((2 * rows) + 2);
    Device<BFloat> actual((2 * rows) + 2);
    fill(input, 1);
    fill(first, 3);
    fill(second, 5);
    expected.reset();
    actual.reset();

    const auto* activation = input.data + offset;
    const auto* weights = first.data + offset;
    check(sglang::text_bf16_gemv(weights, activation, rows, width, expected.data + 1, nullptr));
    if (gdn) {
        check(sglang::text_bf16_gemv(second.data, activation, rows, width, expected.data + rows + 1,
                                     nullptr));
    }
    launch_trace().successful_launches = 0;
    if (gdn) {
        check(decode_bf16_gdn_gates(weights, second.data, activation, rows, width, actual.data + 1,
                                    actual.data + rows + 1, nullptr));
    } else {
        check(decode_bf16_lm_head(weights, activation, rows, width, actual.data + 1, nullptr));
    }
    check(cudaDeviceSynchronize());
    actual.match(expected,
                 gdn ? "GDN gate bits or guards differ" : "LM head bits or guards differ");
    require_launches(expected_launches,
                     gdn ? "GDN gate launch geometry differs" : "LM head launch geometry differs");
}

struct GroupedHeadShape {
    int width;
    int rows;
    int weight_offset;
    int input_offset;
};

void grouped_head(GroupedHeadShape shape, ExpectedLaunches expected_launches) {
    const auto [width, rows, weight_offset, input_offset] = shape;
    constexpr int lanes = std::tuple_size_v<DecodeHeadProjections>;
    const int stride = 8 * ((width + 8) / 8);
    const int output_stride = rows + 2;
    const Device<BFloat> inputs(static_cast<std::size_t>(lanes * stride));
    const Device<BFloat> weight((rows * width) + 1);
    Device<BFloat> expected(static_cast<std::size_t>(lanes * output_stride));
    Device<BFloat> actual(static_cast<std::size_t>(lanes * output_stride));
    fill(inputs, 11);
    fill(weight, 17);
    expected.reset();
    actual.reset();

    DecodeHeadProjections projections;
    for (int lane = 0; lane < lanes; ++lane) {
        const auto* input =
            inputs.data + (std::ptrdiff_t{lane} * stride) + (lane == 2 ? input_offset : 0);
        const int first = (lane * output_stride) + 1;
        projections[lane] = {input, actual.data + first};
        check(sglang::text_bf16_gemv(weight.data + weight_offset, input, rows, width,
                                     expected.data + first, nullptr));
    }
    launch_trace().successful_launches = 0;
    check(decode_bf16_lm_head_batch_rows(weight.data + weight_offset, rows, width,
                                         projections.data(), nullptr));
    check(cudaDeviceSynchronize());
    require_launches(expected_launches, "Grouped LM head launch geometry differs");
    actual.match(expected, "Grouped LM head bits or guards differ");
}

void grouped_head_errors() {
    Device<BFloat> const input(hidden);
    Device<BFloat> const weight(static_cast<std::size_t>(2 * hidden));
    Device<BFloat> const output(8);
    DecodeHeadProjections projections;
    for (std::size_t lane = 0; lane < projections.size(); ++lane) {
        projections[lane] = {input.data, output.data + (2 * lane)};
    }
    auto missing_input = projections;
    missing_input.back().input = nullptr;
    auto missing_output = projections;
    missing_output.back().output = nullptr;
    const auto before = launch_trace().attempted_launches;
    const std::array statuses{
        decode_bf16_lm_head_batch_rows(nullptr, 2, hidden, projections.data(), nullptr),
        decode_bf16_lm_head_batch_rows(weight.data, 0, hidden, projections.data(), nullptr),
        decode_bf16_lm_head_batch_rows(weight.data, 2, 0, projections.data(), nullptr),
        decode_bf16_lm_head_batch_rows(weight.data, 2, hidden, missing_input.data(), nullptr),
        decode_bf16_lm_head_batch_rows(weight.data, 2, hidden, missing_output.data(), nullptr),
    };
    for (const auto status : statuses) {
        if (status != cudaErrorInvalidValue) {
            throw std::runtime_error("Invalid grouped LM head input accepted");
        }
    }
    if (launch_trace().attempted_launches != before) {
        throw std::runtime_error("Invalid grouped LM head input submitted a kernel");
    }
    launch_trace().reject_launch = true;
    const auto status =
        decode_bf16_lm_head_batch_rows(weight.data, 2, hidden, projections.data(), nullptr);
    launch_trace().reject_launch = false;
    if (status != cudaErrorInvalidConfiguration ||
        launch_trace().attempted_launches != before + 1) {
        throw std::runtime_error("Grouped LM head did not propagate the launch failure");
    }
}

struct QuantizationShape {
    int width;
    int input_offset;
    int output_offset;
};

void quantization(QuantizationShape shape, ExpectedLaunches expected_launches) {
    const auto [width, input_offset, output_offset] = shape;
    const auto groups = sglang::text_fp8_group_count(width);
    Device<BFloat> const input(width + 1);
    Device<std::uint8_t> actual_values(width + 8);
    Device<std::uint8_t> expected_values(width + 8);
    Device<float> actual_scales(groups + 2);
    Device<float> expected_scales(groups + 2);
    constexpr std::array<float, 10> samples{
        -448.0F,        416.0F,       1.0625F,       -1.1875F, 0.0009765625F,
        -0.0029296875F, 0.001953125F, -0.005859375F, 0.0F,     -0.0F,
    };
    std::vector<BFloat> host(width + 1);
    for (int index = 0; index <= width; ++index) {
        const float scale = index < sglang::text_fp8_group_size ? 1.0F : 0x1p-48F;
        host[index] = __float2bfloat16(samples[index % samples.size()] * scale);
    }
    input.upload(host.data());
    actual_values.reset();
    expected_values.reset();
    actual_scales.reset();
    expected_scales.reset();

    const TextFp8Activation actual{actual_values.data + output_offset, actual_scales.data + 1};
    const TextFp8Activation expected{
        expected_values.data + output_offset,
        expected_scales.data + 1,
    };
    check(sglang::text_quantize_fp8(input.data + input_offset, width, expected, nullptr));
    launch_trace().successful_launches = 0;
    check(decode_quantize_fp8(input.data + input_offset, width, actual, nullptr));
    check(cudaDeviceSynchronize());
    actual_values.match(expected_values, "E4M3 bytes or guards differ");
    actual_scales.match(expected_scales, "FP8 scale bits or guards differ");
    require_launches(expected_launches, "FP8 quantization launch geometry differs");
}

void invalid_inputs() {
    Device<BFloat> const input(hidden);
    Device<BFloat> const weight(static_cast<std::size_t>(hidden * gates));
    Device<BFloat> const output(static_cast<std::size_t>(gates * 2));
    Device<std::uint8_t> const values(hidden);
    Device<float> const scales(sglang::text_fp8_group_count(hidden));
    const TextFp8Activation fp8{values.data, scales.data};
    const auto before = launch_trace().attempted_launches;
    const std::array statuses{
        decode_bf16_lm_head(weight.data, input.data, 2, hidden, nullptr, nullptr),
        decode_bf16_lm_head(weight.data, input.data, 0, hidden, output.data, nullptr),
        decode_bf16_gdn_gates(weight.data, weight.data, input.data, gates, -1, output.data,
                              output.data + gates, nullptr),
        decode_bf16_gdn_gates(weight.data, nullptr, input.data, gates, hidden, output.data,
                              output.data + gates, nullptr),
        decode_quantize_fp8(input.data, 0, fp8, nullptr),
        decode_quantize_fp8(input.data, hidden, {values.data, nullptr}, nullptr),
    };
    for (const auto status : statuses) {
        if (status != cudaErrorInvalidValue) {
            throw std::runtime_error(
                "Invalid bandwidth input did not return cudaErrorInvalidValue");
        }
    }
    if (launch_trace().attempted_launches != before) {
        throw std::runtime_error("Invalid bandwidth input submitted a CUDA kernel");
    }
}

}

extern "C" cudaError_t real_cudaLaunchKernel(const void*, dim3, dim3, void**, std::size_t,
                                             cudaStream_t) asm("__real_cudaLaunchKernel");

extern "C" cudaError_t wrap_cudaLaunchKernel(const void* function, dim3 grid, dim3 block,
                                             void** args, std::size_t shared,
                                             cudaStream_t stream) asm("__wrap_cudaLaunchKernel");
extern "C" cudaError_t wrap_cudaLaunchKernel(const void* function, dim3 grid, dim3 block,
                                             void** args, std::size_t shared, cudaStream_t stream) {
    ++launch_trace().attempted_launches;
    if (launch_trace().reject_launch)
        return cudaErrorInvalidConfiguration;
    const auto status = real_cudaLaunchKernel(function, grid, block, args, shared, stream);
    if (status == cudaSuccess) {
        if (launch_trace().successful_launches < launch_trace().launches.size()) {
            launch_trace().launches[launch_trace().successful_launches] = {grid, block};
        }
        ++launch_trace().successful_launches;
    }
    return status;
}

int main() try {
    check(cudaSetDevice(0));
    projection({hidden, 18, 0, false}, {1, 2, 256});
    projection({hidden, 17, 0, false}, {1, 3, 256});
    projection({hidden, 18, 1, false}, {1, 3, 256});
    projection({hidden - 1, 18, 0, false}, {1, 3, 256});
    grouped_head({hidden, 2, 0, 0}, {1, 1, 128});
    grouped_head({hidden, 8, 0, 0}, {1, 1, 128});
    grouped_head({hidden, 10, 0, 0}, {1, 2, 128});
    grouped_head({hidden, 1, 0, 0}, {1, 1, 256});
    grouped_head({hidden, 9, 0, 0}, {1, 2, 256});
    grouped_head({hidden, 10, 1, 0}, {4, 2, 256});
    grouped_head({hidden, 10, 0, 1}, {4, 2, 256});
    grouped_head({hidden - 8, 10, 0, 0}, {1, 2, 256});
    grouped_head_errors();
    projection({hidden, gates, 0, true}, {1, 2 * gates, 32});
    projection({hidden, gates - 1, 0, true}, {2, 6, 256});
    projection({hidden, gates, 1, true}, {2, 6, 256});
    projection({hidden - 1, gates, 0, true}, {2, 6, 256});
    verification_gates(gates, try_verify_bf16_gdn_gates);
    verification_gates(gates / 2, try_verify_bf16_gdn_gates_local);
    quantization({256, 0, 4}, {1, 2, 32});
    quantization({257, 0, 4}, {1, 3, 128});
    quantization({256, 1, 4}, {1, 2, 128});
    quantization({256, 0, 1}, {1, 2, 128});
    invalid_inputs();
    std::cout << "Decode bandwidth operator checks passed\n";
} catch (const std::exception& error) {
    std::cerr << "Decode bandwidth operator check failed: " << error.what() << '\n';
    return 1;
}
