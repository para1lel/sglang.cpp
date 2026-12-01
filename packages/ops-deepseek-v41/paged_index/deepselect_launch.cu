#include "sglang/ops/detail/paged_index_launch.h"

#include <cuda_bf16.h>
#include <limits>
#include "cuda_kernels/v3/topk_select.cuh"
#include "cuda_kernels/v3_fp32/topk_select.cuh"

namespace sglang::deepseek_v41::detail {

cudaError_t aot_deepselect_bf16(__nv_bfloat16* scores, int* ends, int* output,
                                SelectLaunchShape shape, cudaStream_t stream) {
    TopkSelectArgs args{
        shape.rows,
        shape.width,
        shape.topk,
        scores,
        nullptr,
        output,
        nullptr,
        ends,
        nullptr,
        shape.stride,
        0,
        shape.topk,
        false,
        false,
        false,
        -1,
        -std::numeric_limits<float>::infinity(),
        false,
        227328,
        stream,
    };
    if (shape.rows <= 148) {
        topk_select_bf16_normal::run_topk_select_kernel<
            TopkSelectConfig<__nv_bfloat16, int, false, false, false, 512, 512, 1, 8192, 4096, 5>>(
            args);
    } else {
        topk_select_bf16_normal::run_topk_select_kernel<
            TopkSelectConfig<__nv_bfloat16, int, false, false, false, 512, 256, 2, 4096, 4096, 4>>(
            args);
    }
    return cudaGetLastError();
}

cudaError_t aot_deepselect_candidates(float* scores, int* ends, int* output,
                                      SelectLaunchShape shape, cudaStream_t stream) {
    TopkSelectArgs args{
        shape.rows,
        shape.width,
        shape.topk,
        scores,
        nullptr,
        output,
        nullptr,
        ends,
        nullptr,
        shape.stride,
        0,
        shape.topk,
        false,
        false,
        false,
        -1,
        -std::numeric_limits<float>::infinity(),
        false,
        227328,
        stream,
    };
    topk_select_fp32::run_topk_select_kernel<
        TopkSelectConfig<float, int, false, false, false, 4096, 256, 1, 4096, 4096, 3>>(args);
    return cudaGetLastError();
}

}
