#pragma once

#include "sglang/ops/verify_launch.h"

#include <cstdint>
#include <memory>

namespace sglang::decoder {

class Allocations;
struct TcVocabWeights;
struct TcVocabScratch;

std::shared_ptr<const TcVocabWeights> prepare_tc_vocab(const __nv_bfloat16* original,
                                                       const std::uint8_t* quantized,
                                                       const float* maxima, Allocations& memory);
std::shared_ptr<const TcVocabScratch> prepare_tc_vocab_scratch(const Allocations& memory, bool wide,
                                                               bool resident, bool short_packet);
bool try_tc_vocab(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                  const TcVocabRow* batch, int count, cudaStream_t stream);
bool try_tc_vocab_short(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                        const TcVocabRow* batch, cudaStream_t stream);
bool try_tc_vocab_final(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                        const TcVocabRow* batch, const TcVocabRmsRows& rms,
                        const __nv_bfloat16* gain, cudaStream_t stream);
bool try_tc_vocab_final_pair(const TcVocabWeights& weights, const TcVocabScratch& scratch,
                             const TcVocabRow* batch, const TcVocabRmsRows (&rms)[2],
                             const __nv_bfloat16* gain, cudaStream_t stream);
}
