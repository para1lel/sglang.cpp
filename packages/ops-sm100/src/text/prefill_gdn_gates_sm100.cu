#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/sm100_host.h"
#include "sglang/prefill_fp8.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include "sglang/text/gdn_local.h"
#include <cuda_runtime.h>
namespace sglang::decoder {
namespace {
using namespace decode_proj;
namespace sh = sm100_host;
constexpr int MIN_R = 512, MAX_R = grouped_prefill_max_rows, C = 32, CS = 3, SP = 10, RT = 256;
constexpr int CPS = sm100_hidden_width * sizeof(Bf16) / 128 / SP;
static_assert(sm100_hidden_width == 5120 && (sm100_hidden_width * sizeof(Bf16) / 128) % SP == 0);
struct GateMaps {
    const CUtensorMap *wb, *wa, *in;
};
struct GatePos {
    int row, split;
};
__device__ void copy_gate_tiles(DecodePipeline<CS>& pipe, unsigned tiles, GateMaps m, GatePos p) {
    for (int ch = 0; ch < CPS; ++ch) {
        const int st = ch % CS;
        auto* rdy = &pipe.copy_ready[st];
        if (ch >= CS)
            wait_barrier(&pipe.copy_empty[st], static_cast<unsigned>((ch / CS) - 1) & 1U);
        expect_bytes(rdy, stage_bytes<C>);
        const unsigned base = tiles + (st * stage_bytes<C>);
        const int k = ((p.split * CPS) + ch) * 128;
        copy_tile(m.wb, base, rdy, {.column = k, .row = 0});
        copy_tile(m.wa, base + (weight_bytes / 2), rdy, {.column = k, .row = 0});
        copy_tile(m.in, base + weight_bytes, rdy, {.column = k, .row = p.row});
    }
}
template <int Ch>
__global__ __launch_bounds__(threads) void project_gdn_gate_partials(
    const __grid_constant__ CUtensorMap wb, const __grid_constant__ CUtensorMap wa,
    const __grid_constant__ CUtensorMap in, int rows, float* part) {
    constexpr int gates = 2 * Ch;
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ DecodePipeline<CS> pipe;
    alignas(16) __shared__ float res[C][tile_rows + 2];
    const int row = static_cast<int>(blockIdx.x * C);
    const int sp = static_cast<int>(blockIdx.y);
    const int th = static_cast<int>(threadIdx.x);
    const int warp = th / warp_size;
    const int lane = th % warp_size;
    if (th == 0)
        init_pipeline(pipe);
    if (warp == mma_warp)
        allocate_tmem(&pipe.tmem, tmem_columns<C, 1>);
    __syncthreads();
    if (warp == copy_warp && lane == 0) {
        copy_gate_tiles(pipe, shared_address(tiles), {&wb, &wa, &in}, {row, sp});
    } else if (warp == mma_warp && lane == 0) {
        multiply<bf16_instruction<C>, false, C>(shared_address(tiles), pipe, CPS);
    } else if (warp < consumer_warps) {
        wait_barrier(&pipe.accum_ready[0], 0);
        fence_after_sync();
        const unsigned src = pipe.tmem + (static_cast<unsigned>(warp * warp_size) << 16);
#pragma unroll
        for (int o = 0; o < C; o += 8) {
            unsigned v[8];
            load_tmem8(src + o, v);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                res[o + i][(warp * warp_size) + lane] = __uint_as_float(v[i]);
        }
        fence_before_sync();
    }
    __syncthreads();
    if (warp == mma_warp) {
        fence_after_sync();
        free_tmem(&pipe.tmem, tmem_columns<C, 1>);
    }
    for (int i = th * 2; i < C * gates; i += threads * 2) {
        const int lr = i / gates;
        if (row + lr >= rows)
            break;
        const int g = i % gates;
        const auto* src = &res[lr][(g / Ch * (tile_rows / 2)) + (g % Ch)];
        *reinterpret_cast<float2*>(part + (static_cast<std::ptrdiff_t>(sp) * rows * gates) +
                                   (static_cast<std::ptrdiff_t>(row) * gates) + i) =
            *reinterpret_cast<const float2*>(src);
    }
}
template <int Ch> __global__ void round_gdn_gates(const float* part, int elems, Bf16* b, Bf16* a) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i >= elems)
        return;
    constexpr int gates = 2 * Ch;
    float sum = part[i];
#pragma unroll
    for (int sp = 1; sp < SP; ++sp)
        sum += part[(sp * elems) + i];
    const int g = i % gates;
    (g < Ch ? b : a)[(i / gates * Ch) + (g % Ch)] = __float2bfloat16_rn(sum);
}
CUresult encode_gate_map(const LaunchTarget& t, CUtensorMap& m, const Bf16* d, int h, int tile) {
    return encode_tiled_map(
        t, m, d, {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, h, sm100_hidden_width * sizeof(Bf16), tile},
        CU_TENSOR_MAP_L2_PROMOTION_NONE);
}
template <int Ch>
std::optional<cudaError_t>
prefill_bf16_gdn_gates_sm100(const Bf16* wb, const Bf16* wa, const Bf16* in, int rows, Bf16* b,
                             Bf16* a, void* scratch, std::size_t sb, cudaStream_t st) {
    static_assert(Ch == text_gdn_value_heads || Ch == text_gdn_value_heads / 2);
    constexpr int gates = 2 * Ch;
    if (rows < MIN_R || rows > MAX_R)
        return std::nullopt;
    if (const auto p = cudaGetLastError(); p != cudaSuccess)
        return p;
    const int elems = rows * gates;
    if (!wb || !wa || !in || !b || !a || !scratch ||
        sb < static_cast<std::size_t>(SP) * elems * sizeof(float) || !aligned16(wb) ||
        !aligned16(wa) || !aligned16(in) || !aligned16(scratch))
        return std::nullopt;
    LaunchTarget tgt{};
    const auto prep = prepare_launch(st, tgt);
    if (!prep) {
        const auto rec = cudaGetLastError();
        return (rec == cudaSuccess || rec == cudaErrorNotSupported)
                   ? std::nullopt
                   : std::optional<cudaError_t>(rec);
    }
    if (*prep != cudaSuccess)
        return sh::take_launch_status(*prep);
    constexpr int shb = CS * stage_bytes<C>;
    int lim = 0;
    const void* k = reinterpret_cast<const void*>(project_gdn_gate_partials<Ch>);
    if (const auto cfg = configure(k, tgt.device, lim); cfg != cudaSuccess)
        return sh::take_launch_status(cfg);
    if (lim < shb)
        return std::nullopt;
    CUtensorMap m[3];
    auto enc = encode_gate_map(tgt, m[0], wb, Ch, tile_rows / 2);
    if (enc == CUDA_SUCCESS)
        enc = encode_gate_map(tgt, m[1], wa, Ch, tile_rows / 2);
    if (enc == CUDA_SUCCESS)
        enc = encode_gate_map(tgt, m[2], in, rows, C);
    if (enc != CUDA_SUCCESS)
        return sh::driver_status_or_skip(enc);
    auto* part = static_cast<float*>(scratch);
    project_gdn_gate_partials<Ch>
        <<<dim3((rows + C - 1) / C, SP), threads, shb, st>>>(m[0], m[1], m[2], rows, part);
    if (const auto s = sh::take_launch_status(cudaGetLastError()); s != cudaSuccess)
        return s;
    round_gdn_gates<Ch><<<(elems + RT - 1) / RT, RT, 0, st>>>(part, elems, b, a);
    return sh::take_launch_status(cudaGetLastError());
}
}
std::optional<cudaError_t> try_prefill_bf16_gdn_gates_sm100(const Bf16* wb, const Bf16* wa,
                                                            const Bf16* in, int rows, Bf16* b,
                                                            Bf16* a, void* scratch, std::size_t sb,
                                                            cudaStream_t st) {
    return prefill_bf16_gdn_gates_sm100<text_gdn_value_heads>(wb, wa, in, rows, b, a, scratch, sb,
                                                              st);
}
std::optional<cudaError_t> try_prefill_bf16_gdn_gates_sm100_local(const Bf16* wb, const Bf16* wa,
                                                                  const Bf16* in, int rows, Bf16* b,
                                                                  Bf16* a, void* scratch,
                                                                  std::size_t sb, cudaStream_t st) {
    return prefill_bf16_gdn_gates_sm100<text_gdn_value_heads / 2>(wb, wa, in, rows, b, a, scratch,
                                                                  sb, st);
}
}
