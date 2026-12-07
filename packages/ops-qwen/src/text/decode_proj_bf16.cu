#include "sglang/ops/sm100_host.h"
#include "sglang/text/bf16_head_projection.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include <cuda_runtime.h>
namespace sglang {
namespace {
using namespace decode_proj;
using bf16 = __nv_bfloat16;
template <typename F> const void* fptr(F fn) {
    return reinterpret_cast<const void*>(fn);
}
struct Bf16Shape {
    int ow, rows, chunks;
};
template <int C>
__global__ __launch_bounds__(threads, 1) void bf16_decode(const __grid_constant__ CUtensorMap wm,
                                                          const __grid_constant__ CUtensorMap am,
                                                          Bf16Shape sh, bf16* out) {
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ Pipeline pipe;
    const auto [ow, rows, ch] = sh;
    const int sp = static_cast<int>(gridDim.x);
    const int first = static_cast<int>(blockIdx.x * ch / sp);
    const int cnt = static_cast<int>((blockIdx.x + 1) * ch / sp) - first;
    const int wr = static_cast<int>(blockIdx.y * tile_rows);
    const int ar = static_cast<int>(blockIdx.z * C);
    const int act = min(C, rows - ar);
    float res[C];
    bf16_tile(pipe, tiles, &wm, &am, wr, ar, first, cnt, act, res);
    store_result(res, reinterpret_cast<float*>(tiles), sp, act, wr, ow, ar, out);
}
constexpr int scatter_stages = 4;
struct HeadOutputs {
    bf16* rows[bf16_head_wide_rows];
};
template <int C>
__global__ __launch_bounds__(threads,
                             1) void bf16_decode_scatter(const __grid_constant__ CUtensorMap wm,
                                                         const __grid_constant__ CUtensorMap am,
                                                         int ow, int act, int ch,
                                                         const __grid_constant__ HeadOutputs out) {
    alignas(1024) extern __shared__ unsigned char scatter_tiles[];
    __shared__ DecodePipeline<scatter_stages> pipe;
    const int rb = static_cast<int>(blockIdx.y) * tile_rows;
    float res[C];
    bf16_tile_scatter(pipe, scatter_tiles, &wm, &am, rb, ch, act, res);
    store_result(res, nullptr, 1, act, rb, ow, out.rows);
}
cudaError_t plan_bf16(const LaunchTarget& t, int rbs, int ch, SplitPlan& p) {
    return plan_splits(fptr(bf16_decode<tile_cols>), t, rbs, ch, stages * stage_bytes<tile_cols>, 0,
                       p);
}
std::optional<cudaError_t> encode_bf16(const LaunchTarget& t, CUtensorMap& wm, const bf16* w,
                                       int ow, CUtensorMap& am, const bf16* x, int arows, int cols,
                                       int iw) {
    auto s = encode_map(t, wm, w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ow, iw, tile_rows);
    if (s == CUDA_SUCCESS)
        s = encode_map(t, am, x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, arows, iw, cols);
    return sm100_host::driver_status_or_skip(s);
}
}
std::optional<cudaError_t> decode_proj::prepare_bf16_single_split(const LaunchTarget& t, int rbs,
                                                                  int ch) {
    SplitPlan p{};
    if (const auto s = plan_bf16(t, rbs, ch, p); s != cudaSuccess)
        return s;
    if (p.splits != 1)
        return std::nullopt;
    int lim = 0;
    return configure(fptr(bf16_decode<16>), t.device, lim);
}
std::optional<cudaError_t> try_text_bf16_decode_sm100(const bf16* w, const bf16* x, int ow, int iw,
                                                      int rows, bf16* out, cudaStream_t st) {
    if (iw % bf16_chunk_elements != 0 || !aligned16(w) || !aligned16(x))
        return std::nullopt;
    LaunchTarget t{};
    if (const auto p = prepare_launch(st, t); !p || *p != cudaSuccess)
        return p;
    const int ch = iw / bf16_chunk_elements;
    const int rbs = (ow + tile_rows - 1) / tile_rows;
    SplitPlan p{};
    if (const auto s = plan_bf16(t, rbs, ch, p); s != cudaSuccess)
        return s;
    if (p.splits == 0)
        return std::nullopt;
    const int cols = bf16_columns(rows);
    const void* k = fptr(bf16_decode<tile_cols>);
    if (cols != tile_cols) {
        k = cols == 16 ? fptr(bf16_decode<16>) : fptr(bf16_decode<32>);
        int lim = 0;
        if (const auto s = configure(k, t.device, lim); s != cudaSuccess)
            return s;
    }
    CUtensorMap wm;
    CUtensorMap am;
    if (const auto e = encode_bf16(t, wm, w, ow, am, x, rows, cols, iw); !e || *e != cudaSuccess)
        return e;
    Bf16Shape sh{ow, rows, ch};
    void* args[] = {&wm, &am, &sh, static_cast<void*>(&out)};
    const dim3 grid(p.splits, rbs, ((rows - 1) / cols) + 1);
    return launch_split(k, grid, stages * (weight_bytes + (cols * 128)), args, st, grid.x);
}
std::optional<cudaError_t> decode_proj::scatter_bf16_head(const bf16* w, const bf16* x, int ow,
                                                          int iw, int rows, bf16* const* out,
                                                          cudaStream_t st) {
    LaunchTarget t{};
    if (const auto p = prepare_launch(st, t); !p || *p != cudaSuccess)
        return p;
    int ch = iw / bf16_chunk_elements;
    const int rbs = (ow + tile_rows - 1) / tile_rows;
    SplitPlan p{};
    if (const auto s = plan_bf16(t, rbs, ch, p); s != cudaSuccess)
        return s;
    if (p.splits != 1)
        return std::nullopt;
    int cols = bf16_head_wide_rows;
    const void* k = fptr(bf16_decode_scatter<bf16_head_wide_rows>);
    if (rows <= tile_cols) {
        cols = rows <= 32 ? 32 : tile_cols;
        k = cols == 32 ? fptr(bf16_decode_scatter<32>) : fptr(bf16_decode_scatter<tile_cols>);
    }
    int lim = 0;
    if (const auto s = configure(k, t.device, lim); s != cudaSuccess)
        return s;
    const int shared = scatter_stages * (weight_bytes + (cols * 128));
    if (shared > lim)
        return std::nullopt;
    CUtensorMap wm;
    CUtensorMap am;
    if (const auto e = encode_bf16(t, wm, w, ow, am, x, rows, cols, iw); !e || *e != cudaSuccess)
        return e;
    HeadOutputs dst{};
    for (int r = 0; r < rows; ++r)
        dst.rows[r] = out[r];
    void* args[] = {&wm, &am, &ow, &rows, &ch, &dst};
    return launch_split(k, dim3(1, rbs, 1), shared, args, st, 1);
}
}
