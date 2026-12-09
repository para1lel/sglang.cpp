#pragma once
#include "sglang/text_ops.h"
#include <cstddef>
#include <cuda.h>
#include <cudaTypedefs.h>
namespace sglang {
OptErr try_text_fp8_decode_sm100(const TextFp8DecodeTarget* t, int cnt, TextFp8ActivationView in,
                                 int iw, int rows, CuSt s);
OptErr try_text_fp8_decode_sm100_rows(const TextFp8DecodeTarget* p, int nt, const std::uint8_t* pv,
                                      int iw, const TextFp8Projection* r, int count, CuSt s);
OptErr try_text_bf16_decode_sm100(const CuBf16* w, const CuBf16* x, int ow, int iw, int rows,
                                  CuBf16* o, CuSt s);
namespace decode_proj {
struct TensorEncoder;
struct LaunchTarget {
    int32_t device, sm_count;
    const TensorEncoder* encoder;
};
struct SplitPlan {
    int splits, shared_bytes;
};
struct GateClusterWork {
    int clusters, shared_bytes;
};
struct TiledMapShape {
    CUtensorMapDataType type;
    int element_bytes, rows, width, box_rows;
};
OptErr prepare_launch(CuSt s, LaunchTarget& tgt);
bool aligned16(const void* p);
OptErr scatter_bf16_head(const CuBf16* w, const CuBf16* x, int ow, int iw, int rows,
                         CuBf16* const* o, CuSt s);
CuErr configure(const void* k, int dev, int& limit);
OptErr prepare_gate_cluster(const void* k, const LaunchTarget& tgt, GateClusterWork w,
                            int cta_threads = 192);
CuErr plan_splits(const void* k, const LaunchTarget& tgt, int rb, int kb, int fx, int pb,
                  SplitPlan& plan, int cta_threads = 192);
OptErr prepare_bf16_single_split(const LaunchTarget& tgt, int rbs, int chunks);
CUresult encode_map(const LaunchTarget& tgt, CUtensorMap& m, const void* d, CUtensorMapDataType t,
                    int eb, int rows, int w, int br);
CUresult encode_tiled_map(PFN_cuTensorMapEncodeTiled_v12000 enc, CUtensorMap& m, const void* d,
                          TiledMapShape sh, CUtensorMapL2promotion p);
CUresult encode_tiled_map(const LaunchTarget& tgt, CUtensorMap& m, const void* d, TiledMapShape sh,
                          CUtensorMapL2promotion p);
CuErr launch_split(const void* k, dim3 g, int bytes, void** a, CuSt s, unsigned cl);
CuErr launch_split(const void* k, dim3 g, int bytes, void** a, CuSt s, unsigned cl, dim3 b);
}
}
