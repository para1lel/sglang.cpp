#pragma once

#include "sglang/checkpoint.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/model/qwen_layers.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace sglang::decoder {

struct WeightSlice {
    int first;
    int count;
};

struct Fp8RowPack {
    std::string_view stem;
    int full_rows;
    std::initializer_list<WeightSlice> slices;
    Fp8Weight* weight;
};

class QwenWeightUpload {
  public:
    QwenWeightUpload(const Checkpoint& checkpoint, Allocations& memory, cudaStream_t stream);

    const Bf16* bf16(const std::string& name, std::initializer_list<std::uint64_t> shape);

    Bf16Weight bf16_matrix(const std::string& name, int rows, int columns);

    Bf16Weight bf16_matrix_rows(const std::string& name, int full_rows, int columns, int first_row,
                                int row_count);

    const Bf16* bf16_packed_rows(const std::string& name,
                                 std::initializer_list<std::uint64_t> shape,
                                 std::initializer_list<WeightSlice> slices);

    Fp8Weight fp8_matrix_columns(std::string stem, int rows, int full_columns, WeightSlice slice);

    void packed_fp8(const std::string& prefix, int columns,
                    std::initializer_list<Fp8RowPack> packs);

  private:
    enum class Axis { rows, columns };

    Fp8Weight upload_fp8(std::string& name, int rows, int columns, WeightSlice slice, Axis axis,
                         std::uint8_t* values = nullptr, Bf16* scales = nullptr);

    const std::uint8_t* upload(const std::string& name, TensorDtype dtype,
                               std::initializer_list<std::uint64_t> shape, WeightSlice slice,
                               Axis axis = Axis::rows, std::uint8_t* destination = nullptr);

    const Checkpoint* checkpoint_;
    Allocations* memory_;
    cudaStream_t stream_;
};

}
