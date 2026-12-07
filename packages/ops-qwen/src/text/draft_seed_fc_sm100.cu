#include "sglang/ops/sm100_host.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include "sglang/text/mtp/draft_depth.h"
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <optional>
namespace sglang::decoder {
namespace {
namespace dp = decode_proj;
namespace sh = sm100_host;
using bf16 = __nv_bfloat16;
constexpr int IW = 10240, C = 128, R = 32, DB = 128, ST = 5, TB = (C + R) * DB;
constexpr int G = IW * sizeof(bf16) / DB, TH = 192;
struct Pipe {
    unsigned tmem;
    unsigned long long ready[ST], empty[ST], complete;
};
struct TilePos {
    int col, row;
};
struct SeedOut {
    int h, w;
    bf16* v;
};
__device__ void stage(Pipe& p, unsigned s, const CUtensorMap* wt, const CUtensorMap* in,
                      TilePos t) {
    for (int g = 0; g < G; ++g) {
        const int sl = g % ST;
        if (g >= ST)
            dp::wait_barrier(&p.empty[sl], ((g / ST) - 1) % 2);
        auto* b = &p.ready[sl];
        dp::expect_bytes(b, TB);
        const unsigned st = s + (sl * TB);
        dp::copy_tile(wt, st, b, {g * DB, t.col});
        dp::copy_tile(in, st + (C * DB), b, {g * DB, t.row});
    }
}
__device__ void multiply(Pipe& p, unsigned s) {
    constexpr unsigned ins = dp::bf16_instruction<R>;
    for (int g = 0; g < G; ++g) {
        const int sl = g % ST;
        dp::wait_barrier(&p.ready[sl], (g / ST) % 2);
        dp::fence_after_sync();
        const unsigned st = s + (sl * TB);
#pragma unroll
        for (int o = 0; o < DB; o += 32) {
            const auto l = dp::matrix_desc(st + o);
            const auto r = dp::matrix_desc(st + (C * DB) + o);
            asm volatile(
                "{ .reg .pred acc; setp.ne.u32 acc, %4, 0;"
                "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, acc; }" ::"r"(p.tmem),
                "l"(l), "l"(r), "r"(ins), "r"((g * DB) + o)
                : "memory");
        }
        dp::commit_mma(&p.empty[sl]);
    }
    dp::commit_mma(&p.complete);
}
__global__ void seed_tc_kernel(const __grid_constant__ CUtensorMap wts,
                               const __grid_constant__ CUtensorMap in, SeedOut out) {
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ Pipe p;
    alignas(16) __shared__ bf16 res[R][C + 2];
    const int blk = static_cast<int>(blockIdx.x);
    const int col = (blk % (out.w / C)) * C;
    const int row = (blk / (out.w / C)) * R;
    const auto warp = threadIdx.x / 32;
    const auto lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            dp::init_barrier(&p.ready[s], 1);
            dp::init_barrier(&p.empty[s], 1);
        }
        dp::init_barrier(&p.complete, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 4)
        dp::allocate_tmem(&p.tmem, 32);
    __syncthreads();
    if (warp < 4) {
        dp::wait_barrier(&p.complete, 0);
        dp::fence_after_sync();
#pragma unroll
        for (int r = 0; r < R; r += 8) {
            unsigned v[8];
            dp::load_tmem8(p.tmem + (static_cast<unsigned>(warp * 32) << 16) + r, v);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                res[r + i][(warp * 32) + lane] = __float2bfloat16_rn(__uint_as_float(v[i]));
        }
        dp::fence_before_sync();
    } else if (warp == 4 && lane == 0) {
        multiply(p, dp::shared_address(tiles));
    } else if (warp == 5 && lane == 0) {
        stage(p, dp::shared_address(tiles), &wts, &in, {col, row});
    }
    __syncthreads();
    if (warp == 4) {
        dp::fence_after_sync();
        dp::free_tmem(&p.tmem, 32);
    }
    for (int i = static_cast<int>(threadIdx.x) * 2; i < R * C; i += TH * 2) {
        const int o = i / C;
        const int ch = i % C;
        if (row + o < out.h) {
            const auto st = static_cast<std::ptrdiff_t>(row + o) * out.w;
            *reinterpret_cast<unsigned*>(out.v + st + col + ch) =
                *reinterpret_cast<const unsigned*>(&res[o][ch]);
        }
    }
}
std::optional<cudaError_t> try_seed_fc_sm100(const bf16* wt, const bf16* in, int h, int ow,
                                             bf16* out, cudaStream_t st) {
    if (ow % C != 0)
        return std::nullopt;
    if (const auto p = cudaGetLastError(); p != cudaSuccess)
        return p;
    dp::LaunchTarget tgt{};
    const auto prep = dp::prepare_launch(st, tgt);
    if (!prep) {
        const auto rec = cudaGetLastError();
        return (rec != cudaSuccess && rec != cudaErrorNotSupported)
                   ? std::optional<cudaError_t>(rec)
                   : std::nullopt;
    }
    if (*prep != cudaSuccess)
        return sh::take_launch_status(*prep);
    constexpr int shared = ST * TB;
    sh::DeviceInfo info{};
    if (const auto s = sh::query_device(tgt.device, info); !s || *s != cudaSuccess)
        return s ? sh::take_launch_status(*s) : s;
    if (const auto s = sh::configure_dynamic_smem(reinterpret_cast<const void*>(seed_tc_kernel),
                                                  shared, info.max_smem_optin);
        !s || *s != cudaSuccess)
        return s ? sh::take_launch_status(*s) : s;
    CUtensorMap wts{};
    CUtensorMap act{};
    constexpr int mw = IW * sizeof(bf16);
    auto enc = dp::encode_tiled_map(tgt, wts, wt, {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, ow, mw, C},
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE);
    if (enc == CUDA_SUCCESS)
        enc = dp::encode_tiled_map(tgt, act, in, {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, h, mw, R},
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE);
    if (enc != CUDA_SUCCESS)
        return sh::driver_status_or_skip(enc);
    seed_tc_kernel<<<(ow / C) * ((h + R - 1) / R), TH, shared, st>>>(wts, act, SeedOut{h, ow, out});
    return sh::take_launch_status(cudaGetLastError());
}
}
}
namespace sglang {
cudaError_t text_bf16_seed_fc(const __nv_bfloat16* wt, const __nv_bfloat16* in, int ow, int iw,
                              int rows, __nv_bfloat16* out, cudaStream_t st) {
    if ((wt != nullptr) && (in != nullptr) && (out != nullptr) && ow > 0 && ow % 128 == 0 &&
        iw == 2 * decoder::sm100_hidden_width && rows >= 4 && rows <= 512 &&
        reinterpret_cast<std::uintptr_t>(wt) % sizeof(uint4) == 0 &&
        reinterpret_cast<std::uintptr_t>(in) % sizeof(uint4) == 0 &&
        reinterpret_cast<std::uintptr_t>(out) % alignof(unsigned) == 0)
        if (const auto s = decoder::try_seed_fc_sm100(wt, in, rows, ow, out, st))
            return *s;
    return text_bf16_gemv_rows(wt, in, ow, iw, rows, out, st);
}
}
