#pragma once
#include "sglang/ops/text_types.h"
namespace sglang {
inline constexpr int text_fp8_group_size = 128, text_fp8_max_batch = 5, text_argmax_tile = 1024,
                     text_decode_max_targets = 3, text_embedding_max_rows = 128;
int text_fp8_group_count(int w);
int text_argmax_scratch_count(int v);
CuErr text_embedding(const CuBf16* wts, int vocab, int w, int tok, CuBf16* out, CuSt st);
CuErr text_embedding_rows(const CuBf16* wts, int vocab, int w, const int* toks, int cnt,
                          CuBf16* out, CuSt st);
CuErr text_bf16_gemv(const CuBf16* w, const CuBf16* in, int ow, int iw, CuBf16* o, CuSt s);
CuErr text_bf16_gemv_rows(const CuBf16* w, const CuBf16* in, int ow, int iw, int r, CuBf16* o,
                          CuSt s);
CuErr text_bf16_seed_fc(const CuBf16* w, const CuBf16* in, int ow, int iw, int r, CuBf16* o,
                        CuSt s);
CuErr text_bf16_gemm(const CuBf16* w, int ow, int iw, const TextBf16Projection* p, int cnt, CuSt s);
CuErr text_quantize_fp8(const CuBf16* in, int w, TextFp8Activation o, CuSt s);
CuErr text_quantize_fp8(const TextFp8QuantizeRow* r, int cnt, int w, CuSt s);
CuErr text_quantize_fp8_rows(const CuBf16* in, int w, int r, TextFp8Activation o, CuSt s);
CuErr text_fp8_gemv(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in, int ow,
                    int iw, CuBf16* o, CuSt s);
CuErr text_fp8_gemm(const std::uint8_t* w, const CuBf16* ws, int ow, int iw,
                    const TextFp8Projection* p, int n, CuSt s);
CuErr text_fp8_gemv_rows(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in, int ow,
                         int iw, int r, CuBf16* o, CuSt s);
CuErr text_rms_norm(const CuBf16* b, const CuBf16* res, const CuBf16* w, int width, CuBf16* o,
                    CuBf16* ro, CuSt s);
struct TextFinalRmsRow {
    const CuBf16* branch;
    const CuBf16* residual;
    CuBf16* normalized;
};
CuErr text_final_rms_bound(const CuBf16* b, const CuBf16* res, const CuBf16* w, CuBf16* o,
                           const TextModelStateRow* dst, CuSt s);
CuErr text_final_rms_batch(const TextFinalRmsRow* r, int cnt, const CuBf16* w, CuBf16* packed,
                           CuSt s);
CuErr text_rms_norm_rows(const CuBf16* b, const CuBf16* res, const CuBf16* w, int width, int r,
                         CuBf16* o, CuBf16* ro, CuSt s);
CuErr text_rms_norm_pair_rows(const CuBf16* f, const CuBf16* sc, const CuBf16* fw, const CuBf16* sw,
                              int width, int r, CuBf16* o, CuSt s);
CuErr text_swiglu(const CuBf16* g, const CuBf16* u, int w, CuBf16* o, CuSt s);
CuErr text_argmax(const CuBf16* l, int v, TextLogitCandidate* sc, TextLogitCandidate* o, CuSt s);
CuErr text_argmax(const float* l, int v, TextLogitCandidate* sc, TextLogitCandidate* o, CuSt s);
CuErr text_argmax_finite(const CuBf16* l, int v, TextLogitCandidate* sc, TextLogitCandidate* o,
                         CuSt s);
}
