#include "sglang/ops/sm100.h"
#include "sglang/vision/device.h"

namespace sglang::ops_sm100 {
namespace {

using namespace vision_detail;

int32_t cast_patches(const float* input, void* output, int32_t count, void* stream) {
    return submit_cast_patches(input, static_cast<Bf16*>(output), count,
                               static_cast<cudaStream_t>(stream));
}

int32_t linear(const void* input, const void* weight, const void* bias, void* output, int32_t rows,
               int32_t input_width, int32_t output_width, void* stream) {
    return submit_linear(static_cast<const Bf16*>(input),
                         {static_cast<const Bf16*>(weight), static_cast<const Bf16*>(bias)},
                         static_cast<Bf16*>(output), rows, {input_width, output_width},
                         static_cast<cudaStream_t>(stream));
}

int32_t positions(const void* table, void* output, SglangOpsSm100VisionGridV1 grid, void* stream) {
    return submit_positions(static_cast<const Bf16*>(table), static_cast<Bf16*>(output),
                            {grid.rows, grid.height, grid.width, grid.frame},
                            static_cast<cudaStream_t>(stream));
}

int32_t add(void* destination, const void* value, int32_t count, void* stream) {
    return submit_add(static_cast<Bf16*>(destination), static_cast<const Bf16*>(value), count,
                      static_cast<cudaStream_t>(stream));
}

int32_t normalize(const void* input, const void* weight, const void* bias, void* output,
                  int32_t rows, void* stream) {
    return submit_normalize(static_cast<const Bf16*>(input),
                            {static_cast<const Bf16*>(weight), static_cast<const Bf16*>(bias)},
                            static_cast<Bf16*>(output), rows, static_cast<cudaStream_t>(stream));
}

int32_t gelu(void* data, int32_t count, int32_t approximate, void* stream) {
    return submit_gelu(static_cast<Bf16*>(data), count, approximate != 0,
                       static_cast<cudaStream_t>(stream));
}

int32_t make_rotary(void* table, SglangOpsSm100VisionGridV1 grid, void* stream) {
    return submit_make_rotary(static_cast<float2*>(table),
                              {grid.rows, grid.height, grid.width, grid.frame},
                              static_cast<cudaStream_t>(stream));
}

int32_t rotate(const void* qkv, const void* table, void* qk, SglangOpsSm100VisionGridV1 grid,
               void* stream) {
    return submit_rotate(static_cast<const Bf16*>(qkv), static_cast<const float2*>(table),
                         static_cast<Bf16*>(qk), {grid.rows, grid.height, grid.width, grid.frame},
                         static_cast<cudaStream_t>(stream));
}

int32_t attend(const void* qk, const void* qkv, void* context, SglangOpsSm100VisionGridV1 grid,
               void* stream) {
    return submit_attend(
        static_cast<const Bf16*>(qk), static_cast<const Bf16*>(qkv), static_cast<Bf16*>(context),
        {grid.rows, grid.height, grid.width, grid.frame}, static_cast<cudaStream_t>(stream));
}

}

extern constinit const SglangOpsSm100VisionV1 vision{
    .struct_size = sizeof(SglangOpsSm100VisionV1),
    .cast_patches = cast_patches,
    .linear = linear,
    .positions = positions,
    .add = add,
    .normalize = normalize,
    .gelu = gelu,
    .make_rotary = make_rotary,
    .rotate = rotate,
    .attend = attend,
};

}
