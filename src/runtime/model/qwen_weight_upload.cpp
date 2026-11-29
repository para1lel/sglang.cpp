#include "sglang/runtime/model/qwen_weight_upload.h"

#include <stdexcept>

namespace sglang::decoder {
namespace {

std::uint64_t extent(int size) {
    return static_cast<std::uint64_t>(size);
}

}

QwenWeightUpload::QwenWeightUpload(const Checkpoint& checkpoint, Allocations& memory,
                                   cudaStream_t stream)
    : checkpoint_(checkpoint), memory_(memory), stream_(stream) {
}

const Bf16* QwenWeightUpload::bf16(const std::string& name,
                                   std::initializer_list<std::uint64_t> shape) {
    return reinterpret_cast<const Bf16*>(
        upload(name, TensorDtype::BF16, shape, {0, static_cast<int>(*shape.begin())}));
}

Bf16Weight QwenWeightUpload::bf16_matrix(const std::string& name, int rows, int columns) {
    return bf16_matrix_rows(name, rows, columns, 0, rows);
}

Bf16Weight QwenWeightUpload::bf16_matrix_rows(const std::string& name, int full_rows, int columns,
                                              int first_row, int row_count) {
    return {reinterpret_cast<const Bf16*>(upload(name, TensorDtype::BF16,
                                                 {extent(full_rows), extent(columns)},
                                                 {first_row, row_count})),
            row_count, columns};
}

const Bf16* QwenWeightUpload::bf16_packed_rows(const std::string& name,
                                               std::initializer_list<std::uint64_t> shape,
                                               std::initializer_list<WeightSlice> slices) {
    std::uint64_t row_elements = 1;
    for (const auto* dimension = shape.begin() + 1; dimension != shape.end(); ++dimension) {
        row_elements *= *dimension;
    }
    std::size_t total_rows = 0;
    for (const auto& slice : slices) {
        if (slice.count < 0) {
            throw std::invalid_argument("negative row slice of " + name);
        }
        total_rows += static_cast<std::size_t>(slice.count);
    }
    auto* destination = memory_.allocate<Bf16>(total_rows * row_elements);
    auto* cursor = destination;
    for (const auto& slice : slices) {
        upload(name, TensorDtype::BF16, shape, slice, Axis::rows,
               reinterpret_cast<std::uint8_t*>(cursor));
        cursor += static_cast<std::size_t>(slice.count) * row_elements;
    }
    return destination;
}

Fp8Weight QwenWeightUpload::fp8_matrix_columns(std::string stem, int rows, int full_columns,
                                               WeightSlice slice) {
    if (slice.first % text_fp8_group_size != 0 || slice.count % text_fp8_group_size != 0) {
        throw std::invalid_argument("FP8 column slice of " + stem + " must align to " +
                                    std::to_string(text_fp8_group_size) + "-column blocks");
    }
    return upload_fp8(stem, rows, full_columns, slice, Axis::columns);
}

void QwenWeightUpload::packed_fp8(const std::string& prefix, int columns,
                                  std::initializer_list<Fp8RowPack> packs) {
    if (columns % text_fp8_group_size != 0) {
        throw std::invalid_argument("FP8 bank width must align to " +
                                    std::to_string(text_fp8_group_size) + " columns");
    }
    int total_rows = 0;
    for (const auto& pack : packs) {
        pack.weight->rows = 0;
        for (const auto& slice : pack.slices) {
            if (slice.first % text_fp8_group_size != 0 || slice.count % text_fp8_group_size != 0) {
                throw std::invalid_argument(std::string("FP8 row slice of ") + prefix +
                                            std::string(pack.stem) + " must align to " +
                                            std::to_string(text_fp8_group_size) + "-row blocks");
            }
            pack.weight->rows += slice.count;
        }
        total_rows += pack.weight->rows;
    }
    const int scale_columns = text_fp8_group_count(columns);
    auto* values = memory_.allocate<std::uint8_t>(static_cast<std::size_t>(total_rows) * columns);
    auto* scales = memory_.allocate<Bf16>(
        static_cast<std::size_t>(text_fp8_group_count(total_rows)) * scale_columns);
    std::string name;
    for (const auto& pack : packs) {
        *pack.weight = {values, scales, pack.weight->rows, columns};
        name.assign(prefix).append(pack.stem);
        for (const auto& slice : pack.slices) {
            upload_fp8(name, pack.full_rows, columns, slice, Axis::rows, values, scales);
            values += static_cast<std::size_t>(slice.count) * columns;
            scales += static_cast<std::size_t>(slice.count / text_fp8_group_size) * scale_columns;
        }
    }
}

Fp8Weight QwenWeightUpload::upload_fp8(std::string& name, int rows, int columns, WeightSlice slice,
                                       Axis axis, std::uint8_t* values, Bf16* scales) {
    const auto stem_size = name.size();
    const auto* device_values = upload(name.append(".weight"), TensorDtype::F8_E4M3,
                                       {extent(rows), extent(columns)}, slice, axis, values);
    name.resize(stem_size);
    const auto* device_scales = reinterpret_cast<const Bf16*>(
        upload(name.append(".weight_scale_inv"), TensorDtype::BF16,
               {extent(text_fp8_group_count(rows)), extent(text_fp8_group_count(columns))},
               {slice.first / text_fp8_group_size, slice.count / text_fp8_group_size}, axis,
               reinterpret_cast<std::uint8_t*>(scales)));
    name.resize(stem_size);
    return {
        device_values,
        device_scales,
        axis == Axis::rows ? slice.count : rows,
        axis == Axis::columns ? slice.count : columns,
    };
}

const std::uint8_t* QwenWeightUpload::upload(const std::string& name, TensorDtype dtype,
                                             std::initializer_list<std::uint64_t> shape,
                                             WeightSlice slice, Axis axis,
                                             std::uint8_t* destination) {
    const auto& tensor = checkpoint_.tensor(name, dtype, shape);
    const auto rows = *shape.begin();
    const bool columns = axis == Axis::columns;
    const auto full_extent = columns ? *(shape.begin() + 1) : rows;
    if (slice.first < 0 || slice.count < 0 ||
        static_cast<std::uint64_t>(slice.first) + slice.count > full_extent) {
        throw std::invalid_argument((columns ? "column slice outside " : "row slice outside ") +
                                    name);
    }
    const bool whole = static_cast<std::uint64_t>(slice.count) == full_extent;
    const bool strided = columns && rows != 0 && !whole;
    const auto pitch = strided ? tensor.size_bytes / rows : tensor.size_bytes;
    const auto unit_bytes = whole ? 0 : pitch / full_extent;
    const auto width = whole ? tensor.size_bytes : unit_bytes * slice.count;
    const auto* source = tensor.data + (unit_bytes * slice.first);
    const auto bytes = strided ? width * rows : width;
    if (!destination) {
        destination = memory_.allocate<std::uint8_t>(bytes);
    }
    if (strided) {
        check(cudaMemcpy2DAsync(destination, width, source, pitch, width, rows,
                                cudaMemcpyHostToDevice, stream_),
              name.c_str());
    } else {
        copy_cuda_async(destination, source, bytes, cudaMemcpyHostToDevice, stream_, name.c_str());
    }
    return destination;
}
}
