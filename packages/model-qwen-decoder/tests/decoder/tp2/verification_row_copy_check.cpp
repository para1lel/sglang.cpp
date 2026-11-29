#include "sglang/testing/cuda_execution_fixture.h"
#include "sglang/ops_sm100/testing/cuda_fixture.h"
#include "sglang/runtime/execution/verification_row_copy.h"
#include "sglang/runtime/model/qwen_text_model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace sglang::decoder;
using Bits = std::uint16_t;
using DeviceElement = __nv_bfloat16;

constexpr int width = qwen_text_model.hidden_size;
constexpr int capacity = VerificationCopyRows::capacity;
constexpr int vocabulary = 193;
constexpr int guard = 8;
constexpr int stride = width + (3 * guard);
constexpr Bits canary = 0xa5a5;
static_assert(sizeof(Bits) == sizeof(DeviceElement));

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

using cuda_fixture::check;

class DeviceBuffer : public cuda_fixture::DeviceBuffer<DeviceElement> {
  public:
    explicit DeviceBuffer(std::size_t elements)
        : cuda_fixture::DeviceBuffer<DeviceElement>(elements, "Allocate CUDA buffer") {
    }

    void upload(const std::vector<Bits>& host, cudaStream_t stream) const {
        require(host.size() == count, "Incorrect upload size");
        upload_async(reinterpret_cast<const DeviceElement*>(host.data()), count, stream,
                     "Upload input bits");
    }

    void clear(cudaStream_t stream) const {
        check(cudaMemsetAsync(data, canary & 255, count * sizeof(Bits), stream), "Set guard bytes");
    }

    std::vector<Bits> download(cudaStream_t stream) const {
        std::vector<Bits> host(count);
        download_async(reinterpret_cast<DeviceElement*>(host.data()), count, stream,
                       "Read output bits");
        check(cudaStreamSynchronize(stream), "Finish copy check");
        return host;
    }
};

struct SourcePattern {
    unsigned salt;
    int rows;
};

std::vector<Bits> source_data(SourcePattern pattern) {
    const auto [salt, rows] = pattern;
    std::vector<Bits> data((static_cast<std::size_t>(rows) * width));
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < width; ++column) {
            data[(row * width) + column] =
                static_cast<Bits>(static_cast<unsigned>((row * 257) + (column * 13)) ^ salt);
        }
    }
    return data;
}

int permuted_slot(int row) {
    return ((row * 37) + 11) % capacity;
}

VerificationEmbeddingTokens embedding_tokens() {
    VerificationEmbeddingTokens tokens{};
    tokens.id[0] = 0;
    tokens.id[1] = vocabulary - 1;
    for (int row = 2; row < capacity; ++row) {
        tokens.id[row] = ((row * 31) % (vocabulary - 2)) + 1;
    }
    tokens.id[3] = tokens.id[0];
    return tokens;
}

VerificationCopyRows destinations(DeviceBuffer const& output) {
    VerificationCopyRows rows{};
    for (int row = 0; row < capacity; ++row) {
        rows.destination[row] = output.data + (std::ptrdiff_t{permuted_slot(row)} * stride) + guard;
    }
    return rows;
}

int check_rows(const DeviceBuffer& output, const std::vector<Bits>& source, const int* source_rows,
               int count, cudaStream_t stream) {
    const auto actual = output.download(stream);
    std::array<int, capacity> expected{};
    expected.fill(-1);
    for (int row = 0; row < count; ++row) {
        expected[permuted_slot(row)] = (source_rows != nullptr) ? source_rows[row] : row;
    }
    const auto guard_bits = [](Bits bits) { return bits == canary; };
    int mismatches = 0;
    for (int slot = 0; slot < capacity; ++slot) {
        const auto begin = actual.begin() + (std::ptrdiff_t{slot} * stride);
        const int row = expected[slot];
        if (row < 0) {
            require(std::all_of(begin, begin + stride, guard_bits), "Unused destination changed");
            continue;
        }
        require(std::all_of(begin, begin + guard, guard_bits), "Prefix guard changed");
        require(std::all_of(begin + guard + width, begin + stride, guard_bits),
                "Suffix guard changed");
        mismatches += static_cast<int>(!std::equal(begin + guard, begin + guard + width,
                                                   source.begin() + (std::ptrdiff_t{row} * width)));
    }
    return mismatches;
}

void check_scatter(const DeviceElement* slab, const DeviceBuffer& output,
                   const std::vector<Bits>& input, const VerificationCopyRows& rows, int count,
                   cudaStream_t stream) {
    output.clear(stream);
    check(scatter_verification_hidden(slab, rows, count, stream), "Scatter hidden rows");
    require(check_rows(output, input, nullptr, count, stream) == 0, "Scatter bits differ");
    if (count > 1) {
        auto wrong = rows;
        std::rotate(wrong.destination, wrong.destination + 1, wrong.destination + count);
        output.clear(stream);
        check(scatter_verification_hidden(slab, wrong, count, stream), "Scatter control");
        require(check_rows(output, input, nullptr, count, stream) == count,
                "Scatter did not detect every permuted row");
    }
}

void check_gather(const DeviceElement* weights, const DeviceBuffer& output,
                  const std::vector<Bits>& input, const VerificationCopyRows& rows,
                  const VerificationEmbeddingTokens& tokens, int count, cudaStream_t stream) {
    output.clear(stream);
    check(gather_verification_embeddings(weights, vocabulary, tokens, rows, count, stream),
          "Gather embedding rows");
    require(check_rows(output, input, tokens.id, count, stream) == 0, "Gather bits differ");
    if (count > 1) {
        auto wrong = rows;
        std::rotate(wrong.destination, wrong.destination + 1, wrong.destination + count);
        output.clear(stream);
        check(gather_verification_embeddings(weights, vocabulary, tokens, wrong, count, stream),
              "Gather control");
        require(check_rows(output, input, tokens.id, count, stream) == count,
                "Gather did not detect every permuted row");
    }
}

void check_rejected(const DeviceBuffer& slab, const DeviceBuffer& weights,
                    const VerificationCopyRows& rows, VerificationEmbeddingTokens tokens,
                    cudaStream_t stream) {
    for (int const count : {0, capacity + 1}) {
        require(scatter_verification_hidden(slab.data, rows, count, stream) ==
                    cudaErrorInvalidValue,
                "Scatter accepted an invalid count");
        require(gather_verification_embeddings(weights.data, vocabulary, tokens, rows, count,
                                               stream) == cudaErrorInvalidValue,
                "Gather accepted an invalid count");
    }
    for (int const token : {-1, vocabulary}) {
        tokens.id[1] = token;
        require(gather_verification_embeddings(weights.data, vocabulary, tokens, rows, 2, stream) ==
                    cudaErrorInvalidValue,
                "Gather accepted an invalid token");
    }
}

void check_checkpoint(DeviceBuffer const& slab, const VerificationCopyRows& rows,
                      const DeviceBuffer& output, const std::vector<Bits>& input,
                      cudaStream_t stream) {
    DeviceBuffer const checkpoint(width);
    constexpr int row = 7;
    check(scatter_verification_hidden(slab.data, rows, 10, stream), "Scatter checkpoint rows");
    check(cudaMemcpyAsync(checkpoint.data, rows.destination[row], width * sizeof(Bits),
                          cudaMemcpyDeviceToDevice, stream),
          "Copy selected hidden row");
    slab.clear(stream);
    const auto saved = checkpoint.download(stream);
    require(std::equal(saved.begin(), saved.end(), input.begin() + (std::ptrdiff_t{row} * width)),
            "Checkpoint changed after slab reuse");
    const auto owned = output.download(stream);
    const auto begin = owned.begin() + (std::ptrdiff_t{permuted_slot(row)} * stride) + guard;
    require(std::equal(begin, begin + width, saved.begin()), "Owned hidden row changed");
}

}

int main() try {
    const sglang::testing::CudaExecutionFixture execution;
    const cuda_fixture::Stream owner(cudaStreamNonBlocking, "Create stream");
    auto* const stream = owner.get();
    const DeviceBuffer slab(static_cast<std::size_t>(capacity * width));
    DeviceBuffer const weights(static_cast<std::size_t>(vocabulary * width));
    const DeviceBuffer output(static_cast<std::size_t>(capacity * stride));
    const auto slab_input = source_data({0x753cU, capacity});
    const auto weight_input = source_data({0x9341U, vocabulary});
    const auto tokens = embedding_tokens();
    const auto rows = destinations(output);
    slab.upload(slab_input, stream);
    weights.upload(weight_input, stream);
    for (int const count : {1, 5, 10, 40, 80, capacity}) {
        check_scatter(slab.data, output, slab_input, rows, count, stream);
        check_gather(weights.data, output, weight_input, rows, tokens, count, stream);
    }
    output.clear(stream);
    check_rejected(slab, weights, rows, tokens, stream);
    const auto cleared = output.download(stream);
    require(std::all_of(cleared.begin(), cleared.end(), [](Bits bits) { return bits == canary; }),
            "A rejected copy modified a destination");
    require(slab.download(stream) == slab_input, "Scatter modified its input");
    require(weights.download(stream) == weight_input, "Gather modified its input");
    check_checkpoint(slab, rows, output, slab_input, stream);
    std::cout << "TP2 verification row copy checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
