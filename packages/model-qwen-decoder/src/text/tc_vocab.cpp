#include "sglang/text/mtp/tc_vocab.h"

#include "sglang/decoder_internal.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/mtp/tc_vocab_launch.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <iterator>

namespace sglang::decoder {

struct TcVocabWeights {
    CUtensorMap map{};
    CUtensorMap short_bf16_map{};
    bool short_ready = false;
    const Bf16* original{};
    tc_vocab::Stats* stats{};
};

namespace {

using namespace tc_vocab;
static_assert(vocab_size == vocabulary && hidden_size == width);

void check_direct(cudaError_t st, const char* op) {
    if (st == cudaSuccess)
        return;
    const auto rec = cudaGetLastError();
    check(!CudaError::terminal(st) && CudaError::terminal(rec) ? rec : st, op);
}

struct ScoreRows {
    Bf16* packed{};
    std::uint8_t* quantized{};
    float* maxima{};
    Stats* stats{};
    int* scores{};
    float* threshold{};
    int* count{};
    int* ids{};
    Winner* partial{};
};

template <int Rows> struct WideScoreStorage {
    std::uint8_t quantized[Rows * width];
    Bf16 packed[Rows * width];
    float maxima[Rows];
    Stats stats[Rows];
    int scores[Rows * vocabulary];
    float threshold[rows];
    int count[rows];
    int ids[rows * slots];
    Winner partial[rows * refine_tiles];
};

struct WideScores {
    bool prepare;
    ScoreRows rows{};
    CUtensorMap map{};
};

struct ScoreScratch {
    Allocations memory;
    int capacity;
    ScoreRows buffers{};
    CUtensorMap map{};
    std::array<CUtensorMap, tc_vocab_narrow_rows> narrow_maps{};
    CUtensorMap short_q_map{};
    CUtensorMap short_p_map{};
    float* short_lower{};
    int* short_seeds{};
    ShortCandidates* short_cands{};
    Winner* short_partial{};

    ScoreScratch(const decode_proj::LaunchTarget& t, int cap) : memory(t.device), capacity(cap) {
        buffers.quantized = memory.allocate<std::uint8_t>(static_cast<std::size_t>(cap) * width);
    }
};
}

struct TcVocabScratch {
    decode_proj::LaunchTarget target;
    bool resident;
    std::unique_ptr<ScoreScratch> score;
    mutable WideScores wide;
    mutable WideScores paired;
};

namespace {

CUresult encode_w(const decode_proj::LaunchTarget& t, CUtensorMap& m, const void* w,
                  CUtensorMapDataType ty, int bytes) {
    const int rows = vocabulary;
    const int box_rows = decode_proj::tile_rows;
    return decode_proj::encode_map(t, m, w, ty, bytes, rows, width, box_rows);
}

bool check_wide_map(CUresult st) {
    const auto direct = CudaError::from_driver(st);
    const auto rec = cudaGetLastError();
    if (CudaError::terminal(direct))
        check(direct, "Encode wide INT8 verification tensor map");
    const bool decl = st == CUDA_ERROR_INVALID_VALUE || st == CUDA_ERROR_NOT_SUPPORTED;
    if (!decl || rec != direct)
        check(rec, "Encode wide INT8 verification tensor map");
    if (decl)
        return false;
    check(st == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown,
          "Encode wide INT8 verification tensor map");
    return true;
}

template <int Rows, int Columns>
bool prepare_wide(const TcVocabScratch& sc, WideScores& ws, const ScoreRows& reuse = ScoreRows{}) {
    if (ws.rows.packed)
        return true;
    if (!ws.prepare)
        return false;
    ws.prepare = false;
    check(cudaPeekAtLastError(), "Check CUDA status before preparing wide vocabulary scratch");
    const DeviceScope dev(sc.target.device);
    using Storage = WideScoreStorage<Rows>;
    if (!reuse.packed && sc.resident &&
        available_device_bytes() < decoder_shared_reserve + sizeof(Storage))
        return false;
    const auto cfg =
        Rows == paired_columns ? configure_paired_scores() : configure_packet_scores(Rows);
    if (cfg == cudaErrorNotSupported || cfg == cudaErrorInvalidValue) {
        if (const auto p = cudaGetLastError(); p != cfg)
            check(p, "Check CUDA status before vocabulary fallback");
        return false;
    }
    check_direct(cfg, "Configure wide INT8 verification projection");
    auto buf = reuse;
    Storage* storage = nullptr;
    if (!buf.packed) {
        try {
            storage = static_cast<Storage*>(sc.score->memory.allocate_elements(1, sizeof(Storage)));
        } catch (const CudaError& e) {
            if (e.status != cudaErrorMemoryAllocation)
                throw;
            if (const auto p = cudaGetLastError(); p != e.status)
                check(p, "Check CUDA status before vocabulary fallback");
            return false;
        }
        buf = {
            storage->packed, storage->quantized, storage->maxima,
            storage->stats,  storage->scores,    storage->threshold,
            storage->count,  storage->ids,       storage->partial,
        };
    }
    if (!check_wide_map(decode_proj::encode_map(sc.target, ws.map, buf.quantized,
                                                CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, Rows, width,
                                                Columns))) {
        if (storage != nullptr)
            sc.score->memory.free_block(storage, sizeof(Storage));
        return false;
    }
    ws.rows = buf;
    return true;
}

void quantize(const ScoreRows& sc, int count, cudaStream_t stream) {
    check_direct(quantize_draft_head_int8(sc.packed, count, sc.quantized, sc.maxima, stream),
                 "Quantize shared INT8 verification inputs");
    check(launch_shared_stats(count, sc.packed, sc.quantized, sc.maxima, sc.stats, stream),
          "Prepare shared INT8 verification input bounds");
}

void certify(const TcVocabWeights& w, const ScoreRows& sc, const TcVocabRow* batch, int count,
             cudaStream_t stream) {
    Inputs in{};
    Outputs out{};
    for (int i = 0; i < count; ++i) {
        in.rows[i] = batch[i].input;
        out.rows[i] = batch[i].winner;
    }
    check(launch_lower_bounds(count, sc.scores, w.stats, sc.stats, sc.partial, stream),
          "Bound shared INT8 verification scores");
    check(launch_thresholds(count, sc.partial, w.original, in, sc.threshold, stream),
          "Rescore the best verification vocabulary lower bound");
    check_direct(cudaMemsetAsync(sc.count, 0, count * sizeof(int), stream),
                 "Clear verification vocabulary candidate counts");
    check(launch_candidates(count, sc.scores, sc.threshold, sc.count, sc.ids, stream),
          "Collect shared INT8 verification candidates");
    check(launch_refine(count, w.original, in, sc.count, sc.ids, sc.partial, stream),
          "Refine shared INT8 verification candidates");
    check(launch_finish(count, sc.partial, out, stream),
          "Certify greedy verification vocabulary winners");
}

void score(const TcVocabWeights& w, const ScoreRows& sc, const CUtensorMap& map,
           const TcVocabRow* batch, int count, cudaStream_t stream, bool packed) {
    if (!packed) {
        Inputs in{};
        for (int i = 0; i < count; ++i)
            in.rows[i] = batch[i].input;
        check(launch_pack_inputs(count, in, sc.packed, stream),
              "Pack shared INT8 verification inputs");
    }
    quantize(sc, count, stream);
    check(launch_vocabulary_scores(w.map, map, sc.scores, count, stream),
          "Run native INT8 verification projection");
    certify(w, sc, batch, count, stream);
}

bool can_pack(const TcVocabRmsRows& rms, const Bf16* gain) {
    return gain != nullptr && decode_proj::aligned16(gain) &&
           std::all_of(std::begin(rms.rows), std::end(rms.rows), [](const auto& r) {
               return r.branch && r.residual && r.normalized && decode_proj::aligned16(r.branch) &&
                      decode_proj::aligned16(r.residual);
           });
}
}

std::shared_ptr<const TcVocabWeights> prepare_tc_vocab(const Bf16* original,
                                                       const std::uint8_t* quantized,
                                                       const float* maxima, Allocations& memory) {
    decode_proj::LaunchTarget target{};
    const auto st = decode_proj::prepare_launch(memory.stream(), target);
    if (!st || *st == cudaErrorNotSupported || !decode_proj::aligned16(quantized))
        return {};
    check_direct(*st, "Prepare native INT8 verification projection");
    auto w = std::make_shared<TcVocabWeights>();
    if (encode_w(target, w->map, quantized, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1) != CUDA_SUCCESS)
        return {};
    check_direct(configure_packet_scores(tc_vocab_rows),
                 "Configure native INT8 verification projection");
    check_direct(configure_packet_scores(tc_vocab_narrow_rows),
                 "Configure narrow INT8 verification projection");
    w->original = original;
    if (decode_proj::aligned16(original)) {
        if (const auto s = decode_proj::prepare_bf16_single_split(
                target, short_tiles, width / decode_proj::bf16_chunk_elements)) {
            check_direct(*s, "Prepare packed BF16 verification replay");
            w->short_ready = encode_w(target, w->short_bf16_map, original,
                                      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2) == CUDA_SUCCESS;
        }
    }
    w->stats = static_cast<Stats*>(memory.allocate_elements(vocabulary, sizeof(Stats)));
    check(launch_shared_stats(vocabulary, original, quantized, maxima, w->stats, memory.stream()),
          "Prepare shared INT8 verification weight bounds");
    static_cast<void>(
        std::fputs("sglang tc_vocab: enabled B200 native INT8 Tensor Core projection\n", stderr));
    return w;
}

std::shared_ptr<const TcVocabScratch> prepare_tc_vocab_scratch(const Allocations& memory, bool wide,
                                                               bool resident, bool short_packet) {
    decode_proj::LaunchTarget target{};
    const auto st = decode_proj::prepare_launch(memory.stream(), target);
    if (!st || *st == cudaErrorNotSupported)
        return {};
    check_direct(*st, "Prepare native INT8 verification scratch");
    int cap = tc_vocab_narrow_rows;
    if (wide)
        cap = tc_vocab_rows;
    else if (short_packet)
        cap = short_rows;
    auto sc = std::make_unique<ScoreScratch>(target, cap);
    if (cap >= tc_vocab_rows &&
        decode_proj::encode_map(target, sc->map, sc->buffers.quantized,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, tc_vocab_rows, width,
                                score_columns) != CUDA_SUCCESS)
        return {};
    for (int c = 1; c <= tc_vocab_narrow_rows; ++c) {
        if (decode_proj::encode_map(target, sc->narrow_maps[c - 1], sc->buffers.quantized,
                                    CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, c, width,
                                    narrow_columns) != CUDA_SUCCESS)
            return {};
    }
    const auto n = static_cast<std::size_t>(cap);
    auto& b = sc->buffers;
    b.packed = sc->memory.allocate<Bf16>(n * width);
    b.maxima = sc->memory.allocate<float>(n);
    b.stats = static_cast<Stats*>(sc->memory.allocate_elements(n, sizeof(Stats)));
    b.scores = sc->memory.allocate<int>(n * vocabulary);
    b.threshold = sc->memory.allocate<float>(n);
    b.count = sc->memory.allocate<int>(n);
    b.ids = sc->memory.allocate<int>(n * slots);
    b.partial =
        static_cast<Winner*>(sc->memory.allocate_elements(n * refine_tiles, sizeof(Winner)));
    if (short_packet &&
        decode_proj::encode_map(target, sc->short_q_map, b.quantized, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                1, short_rows, width, short_columns) == CUDA_SUCCESS &&
        decode_proj::encode_map(target, sc->short_p_map, b.packed, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                                2, short_rows, width, short_columns) == CUDA_SUCCESS) {
        check_direct(configure_short_screen(), "Configure ten-row INT8 verification projection");
        check_direct(configure_short_seeds(), "Configure ten-row packed BF16 verification seeds");
        check_direct(configure_short_replay(), "Configure ten-row packed BF16 verification replay");
        constexpr auto pc = static_cast<std::size_t>(short_rows) * short_tiles;
        sc->short_lower = sc->memory.allocate<float>(pc);
        sc->short_seeds = sc->memory.allocate<int>(short_rows);
        sc->short_cands =
            static_cast<ShortCandidates*>(sc->memory.allocate_elements(1, sizeof(ShortCandidates)));
        sc->short_partial = static_cast<Winner*>(sc->memory.allocate_elements(pc, sizeof(Winner)));
    }
    return std::make_shared<TcVocabScratch>(
        TcVocabScratch{target, resident, std::move(sc), WideScores{wide}, WideScores{wide}});
}

bool try_tc_vocab(const TcVocabWeights& w, const TcVocabScratch& sc, const TcVocabRow* batch,
                  int count, cudaStream_t stream) {
    if (count < 1 || count > sc.score->capacity ||
        (count > tc_vocab_narrow_rows && count != tc_vocab_rows))
        return false;
    const auto& p = *sc.score;
    score(w, p.buffers, count <= tc_vocab_narrow_rows ? p.narrow_maps[count - 1] : p.map, batch,
          count, stream, false);
    return true;
}

bool try_tc_vocab_short(const TcVocabWeights& w, const TcVocabScratch& sc, const TcVocabRow* batch,
                        cudaStream_t stream) {
    const auto& p = *sc.score;
    const auto& b = p.buffers;
    if (!w.short_ready || p.short_partial == nullptr)
        return false;
    Inputs in{};
    Outputs out{};
    for (int i = 0; i < short_rows; ++i) {
        in.rows[i] = batch[i].input;
        out.rows[i] = batch[i].winner;
    }
    check(launch_pack_inputs(short_rows, in, b.packed, stream), "Pack ten-row verification inputs");
    quantize(b, short_rows, stream);
    check(launch_screen_short(w.map, p.short_q_map, w.stats, b.stats, b.scores, p.short_lower,
                              stream),
          "Screen ten-row verification scores");
    check(launch_select_short(p.short_lower, b.threshold, p.short_seeds, stream),
          "Select ten-row verification seed tiles");
    check(launch_improve_short(w.short_bf16_map, p.short_p_map, p.short_seeds, b.threshold, stream),
          "Score ten-row verification seed tiles");
    check_direct(cudaMemsetAsync(p.short_cands, 0, offsetof(ShortCandidates, tiles), stream),
                 "Clear ten-row verification candidate counts");
    check(launch_collect_short(b.scores, b.threshold, p.short_cands, stream),
          "Collect ten-row verification candidates");
    check(launch_replay_short(w.short_bf16_map, p.short_p_map, b.scores, b.threshold, p.short_cands,
                              p.short_partial, stream),
          "Replay ten-row verification BF16 tiles");
    check(launch_finish_short(p.short_cands, p.short_partial, out, stream),
          "Select ten-row verification BF16 winners");
    return true;
}

bool try_tc_vocab_final(const TcVocabWeights& w, const TcVocabScratch& sc, const TcVocabRow* batch,
                        const TcVocabRmsRows& rms, const Bf16* gain, cudaStream_t stream) {
    if (!can_pack(rms, gain) || !prepare_wide<rows, wide_columns>(sc, sc.wide, sc.paired.rows))
        return false;
    check_direct(pack_tc_vocab_rms(rms, gain, sc.wide.rows.packed, stream),
                 "Normalize and pack shared INT8 verification inputs");
    score(w, sc.wide.rows, sc.wide.map, batch, rows, stream, true);
    return true;
}

bool try_tc_vocab_final_pair(const TcVocabWeights& w, const TcVocabScratch& sc,
                             const TcVocabRow* batch, const TcVocabRmsRows (&rms)[2],
                             const Bf16* gain, cudaStream_t stream) {
    if (!can_pack(rms[0], gain) || !can_pack(rms[1], gain))
        return false;
    auto& p = sc.paired;
    if (p.rows.packed == nullptr) {
        if (!p.prepare)
            return false;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(stream, &cap), "Check vocabulary stream capture");
        if (cap != cudaStreamCaptureStatusNone ||
            !prepare_wide<paired_columns, paired_columns>(sc, p))
            return false;
    }
    const auto& b = p.rows;
    for (int h = 0; h < 2; ++h)
        check_direct(pack_tc_vocab_rms(rms[h], gain,
                                       b.packed + (static_cast<std::ptrdiff_t>(h) * rows * width),
                                       stream),
                     "Normalize and pack shared INT8 verification inputs");
    quantize(b, paired_columns, stream);
    check(launch_paired_scores(w.map, p.map, b.scores, stream),
          "Run paired INT8 verification projection");
    certify(w, b, batch, rows, stream);
    auto b2 = b;
    b2.stats += rows;
    b2.scores += static_cast<std::ptrdiff_t>(rows) * vocabulary;
    certify(w, b2, batch + rows, rows, stream);
    return true;
}
}
