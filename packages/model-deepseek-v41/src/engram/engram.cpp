#include "sglang/model_deepseek_v41/core.h"
#include "sglang/tokenizer/digest.h"
#include "sglang/tokenizer/tokenizer.h"
#include "sglang/utf8.h"
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>
namespace sglang::deepseek_v41 {
namespace {
constexpr int engram_input_width = engram_columns * engram_row_width,
              projection_width = (hc_streams + 1) * hidden_width, projection_tile_rows = 2048,
              packed_projection_min_rows = 17, packed_projection_max_rows = 256,
              projection_scale_columns = engram_columns * engram_scale_width;
constexpr uint32_t first_bucket_size = 16000000, compressed_vocabulary = 99092;
constexpr std::string_view map_sha256 =
    "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481";
constexpr std::array<uint32_t, engram_layers.size()> table_rows_expected{384006168, 384016682};
constexpr uint64_t hash_multipliers[engram_layers.size()][engram_lookbacks]{
    {76632096046245, 4839876093313, 35959672319349, 73987337458391},
    {67716810739261, 51510806800915, 30921347202721, 82619226485591},
};
using RankCounts = std::array<uint32_t, SGLANG_DEP_RANKS>;
using WaveCounts = std::array<RankCounts, SGLANG_DEP_RANKS>;
using Exchange = std::array<SglangDepRankExchangeV1, SGLANG_DEP_RANKS>;
struct LayerWeights {
    Matrix table, projection, query_gain, key_gain;
};
struct RankScratch {
    int device;
    DeviceBuffer token_map, counts, routes, requests, incoming_ids, outgoing_rows, incoming_rows,
        gathered, projection_packed, projected;
    std::array<LayerWeights, engram_layers.size()> layers;
};
struct ExchangeLayout {
    EngramOffsets requests, responses;
    int received_requests;
};
std::string normalize_piece(std::string_view piece, const icu::Normalizer2& nfkd) {
    UErrorCode err = U_ZERO_ERROR;
    const auto dec = nfkd.normalize(
        icu::UnicodeString::fromUTF8({piece.data(), static_cast<int32_t>(piece.size())}), err);
    if (U_FAILURE(err) != 0)
        throw std::runtime_error("Cannot normalize Engram token");
    icu::UnicodeString flt;
    bool sp = false;
    for (int32_t i = 0; i < dec.length();) {
        const auto c = dec.char32At(i);
        i += U16_LENGTH(c);
        const auto cat = u_charType(c);
        if (cat == U_NON_SPACING_MARK || cat == U_COMBINING_SPACING_MARK || cat == U_ENCLOSING_MARK)
            continue;
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            flt.append(u_tolower(c));
            sp = false;
        } else if (!sp) {
            flt.append(static_cast<UChar32>(' '));
            sp = true;
        }
    }
    if (flt.length() == 1 && flt.char32At(0) == ' ')
        return " ";
    int32_t lo = 0;
    int32_t hi = flt.length();
    while (lo < hi && u_isUWhiteSpace(flt.char32At(lo)) != 0)
        lo = flt.moveIndex32(lo, 1);
    while (lo < hi) {
        const auto prev = flt.moveIndex32(hi, -1);
        if (u_isUWhiteSpace(flt.char32At(prev)) == 0)
            break;
        hi = prev;
    }
    if (lo == hi)
        return std::string(piece);
    std::string out;
    for (int32_t i = lo; i < hi;) {
        const auto c = flt.char32At(i);
        i += U16_LENGTH(c);
        append_utf8(out, c == 0xe000 ? U' ' : static_cast<char32_t>(c));
    }
    return out;
}
LayerWeights layer_weights(int layer, const RankWeights& weights, int rows) {
    const std::string p = "layers." + std::to_string(layer) + ".engram.";
    LayerWeights out(weights.at(p + "embed.weight"), weights.at(p + "wkv.weight"),
                     weights.at(p + "q_weight"), weights.at(p + "k_weight"));
    const auto check = [](Matrix m, int a, int b, WeightFormat fmt) {
        if (m.rows != a || m.cols != b || m.data == nullptr || m.format != fmt ||
            (fmt == WeightFormat::mxfp8 && m.scales == nullptr))
            throw std::runtime_error("Invalid DeepSeek V4.1 Engram checkpoint tensor");
    };
    check(out.table, rows, engram_row_width, WeightFormat::mxfp8);
    check(out.projection, projection_width, engram_input_width, WeightFormat::mxfp8);
    check(out.query_gain, hc_streams, hidden_width, WeightFormat::bf16);
    check(out.key_gain, hc_streams, hidden_width, WeightFormat::bf16);
    return out;
}
std::vector<uint32_t> engram_token_map(const Tokenizer& tokenizer) {
    if (tokenizer.vocab_size() != vocabulary)
        throw std::invalid_argument("DeepSeek V4.1 Engram needs the checkpoint tokenizer");
    UErrorCode err = U_ZERO_ERROR;
    const auto* nfkd = icu::Normalizer2::getNFKDInstance(err);
    if (U_FAILURE(err) != 0)
        throw std::runtime_error("Cannot initialize Engram Unicode normalization");
    std::array<char32_t, 256> alpha{};
    char32_t extra = 256;
    for (char32_t b = 0; b < alpha.size(); ++b)
        alpha[b] = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) ? b : extra++;
    std::unordered_map<std::string, uint32_t> comp;
    comp.reserve(compressed_vocabulary);
    std::vector<uint32_t> map(vocabulary);
    for (uint32_t id = 0; id < map.size(); ++id) {
        const auto piece = tokenizer.piece(id);
        std::string key;
        if (!valid_utf8(piece) || piece.find("\xef\xbf\xbd") != std::string_view::npos) {
            for (const unsigned char b : piece)
                append_utf8(key, alpha[b]);
        } else {
            key = normalize_piece(piece, *nfkd);
        }
        map[id] =
            comp.try_emplace(std::move(key), static_cast<uint32_t>(comp.size())).first->second;
    }
    if (comp.size() != compressed_vocabulary ||
        tokenizer::sha256({reinterpret_cast<const char*>(map.data()), map.size() * 4}) !=
            map_sha256)
        throw std::runtime_error("DeepSeek V4.1 Engram compressed tokenizer map differs");
    return map;
}
std::array<EngramHashLayout, engram_layers.size()> engram_hash_layouts() {
    std::array<EngramHashLayout, engram_layers.size()> layouts{};
    uint32_t prime = first_bucket_size - 1;
    const auto is_prime = [](uint32_t v) {
        for (uint32_t d = 3; d * d <= v; d += 2)
            if (v % d == 0)
                return false;
        return true;
    };
    for (size_t layer = 0; layer < layouts.size(); ++layer) {
        auto& l = layouts[layer];
        uint32_t offset = 0;
        for (auto& col : l.columns) {
            for (prime += 2; !is_prime(prime); prime += 2) {
            }
            col = {std::numeric_limits<uint64_t>::max() / prime, prime, offset};
            offset += prime;
        }
        if (offset != table_rows_expected[layer])
            throw std::logic_error("DeepSeek V4.1 Engram hash layout differs from checkpoint");
        for (int i = 0; i < engram_lookbacks; ++i)
            l.multipliers[i] = hash_multipliers[layer][i];
        for (size_t rank = 0; rank < SGLANG_DEP_RANKS; ++rank)
            l.shard_end[rank] = offset * (rank + 1) / SGLANG_DEP_RANKS;
    }
    return layouts;
}
struct ScratchConfig {
    int device = 0;
    size_t rank = 0;
    int max_rows = 0;
};
void allocate_scratch(RankScratch& s, ScratchConfig cfg, const std::vector<uint32_t>& map,
                      const std::array<EngramHashLayout, engram_layers.size()>& layouts) {
    const auto max_ids = static_cast<size_t>(cfg.max_rows) * engram_columns;
    const auto tile = static_cast<size_t>(std::min(cfg.max_rows, projection_tile_rows));
    s.device = cfg.device;
    s.token_map.reserve(cfg.device, map.size() * sizeof(uint32_t));
    s.counts.reserve(cfg.device, sizeof(RankCounts));
    s.routes.reserve(cfg.device, max_ids * sizeof(uint32_t));
    s.requests.reserve(cfg.device, SGLANG_DEP_RANKS * max_ids * sizeof(uint32_t));
    s.gathered.reserve(cfg.device, tile * engram_input_width * sizeof(uint16_t));
    s.projection_packed.reserve(cfg.device, std::min(tile, size_t{packed_projection_max_rows}) *
                                                (engram_input_width + projection_scale_columns));
    s.projected.reserve(cfg.device, tile * projection_width * sizeof(uint16_t));
    size_t in_cols = 0;
    size_t out_cols = 0;
    for (const auto& l : layouts) {
        const uint32_t first = cfg.rank == 0 ? 0 : l.shard_end[cfg.rank - 1];
        const uint32_t last = l.shard_end[cfg.rank];
        size_t in = 0;
        size_t out = 0;
        for (const auto& col : l.columns) {
            const uint32_t end = col.offset + col.prime;
            in += static_cast<size_t>(col.offset < last && end > first);
            out += static_cast<size_t>(col.offset < first || end > last);
        }
        in_cols = std::max(in_cols, in);
        out_cols = std::max(out_cols, out);
    }
    const auto rows = static_cast<size_t>(cfg.max_rows);
    const size_t recv = rows * (SGLANG_DEP_RANKS - 1) * in_cols;
    s.incoming_ids.reserve(cfg.device, recv * sizeof(uint32_t));
    s.outgoing_rows.reserve(cfg.device, recv * sizeof(EngramPackedRow));
    s.incoming_rows.reserve(cfg.device, rows * out_cols * sizeof(EngramPackedRow));
    const DeviceGuard guard(cfg.device);
    check_cuda(
        cudaMemcpy(s.token_map.data(), map.data(), s.token_map.size(), cudaMemcpyHostToDevice));
}
void submit_exchange(const SglangDepV1& dep, SglangDepGroupV1* group, const Exchange& ex) {
    SglangErrorV1 err{};
    if (dep.exchange(group, ex.data(), &err) != 0)
        throw std::runtime_error(err.message);
}
void apply_rank(const RankScratch& s, const EngramRankBatch& b, const LayerWeights& w,
                EngramOffsets offsets, int tile_rows) {
    const DeviceGuard guard(s.device);
    const auto* routes = static_cast<const uint32_t*>(s.routes.data());
    const auto* incoming = static_cast<const EngramPackedRow*>(s.incoming_rows.data());
    const auto* input = static_cast<const uint16_t*>(s.gathered.data());
    auto* residual = static_cast<uint16_t*>(b.residual);
    auto* output = static_cast<uint16_t*>(s.projected.data());
    auto* packed = static_cast<uint8_t*>(s.projection_packed.data());
    for (int first = 0; first < b.rows; first += tile_rows) {
        const int rows = std::min(tile_rows, b.rows - first);
        check_cuda(engram_unpack(routes + (static_cast<size_t>(first) * engram_columns),
                                 b.rows * engram_columns, offsets, w.table, incoming,
                                 s.gathered.data(), rows, b.stream));
        for (int p0 = 0; p0 < rows;) {
            const int rem = rows - p0;
            int cnt = std::min(rem, packed_projection_max_rows);
            if (rem > cnt && rem - cnt < packed_projection_min_rows)
                cnt = rem - packed_projection_min_rows;
            const auto off = static_cast<size_t>(p0);
            check_cuda(linear_prefill_mxfp8(
                input + (off * engram_input_width), w.projection, output + (off * projection_width),
                cnt, packed, packed + (static_cast<size_t>(cnt) * engram_input_width), b.stream));
            p0 += cnt;
        }
        check_cuda(engram_gate(residual + (static_cast<size_t>(first) * hc_streams * hidden_width),
                               w.query_gain, s.projected.data(), w.key_gain,
                               b.image_mask == nullptr ? nullptr : b.image_mask + first, rows,
                               b.stream));
    }
}
void build_id_exchange(const std::array<RankScratch, SGLANG_DEP_RANKS>& scratch,
                       const std::array<EngramRankBatch, SGLANG_DEP_RANKS>& batches,
                       const WaveCounts& counts,
                       std::array<ExchangeLayout, SGLANG_DEP_RANKS>& layouts, Exchange& exchanges) {
    for (int r = 0; r < SGLANG_DEP_RANKS; ++r) {
        const auto& s = scratch[r];
        const auto stride = static_cast<size_t>(batches[r].rows) * engram_columns;
        const auto* req = static_cast<const uint32_t*>(s.requests.data());
        int sending = 0;
        for (int p = 0; p < SGLANG_DEP_RANKS; ++p) {
            layouts[r].requests.start[p] = layouts[r].received_requests;
            layouts[r].responses.start[p] = sending;
            layouts[r].received_requests += static_cast<int>(counts[p][r]);
            sending += static_cast<int>(counts[r][p]);
        }
        exchanges[r].stream = batches[r].stream;
        for (int p = 0; p < SGLANG_DEP_RANKS; ++p) {
            const auto send = counts[r][p];
            const auto recv = counts[p][r];
            exchanges[r].peers[p] = SglangDepPeerExchangeV1(
                send != 0 ? req + (static_cast<size_t>(p) * stride) : nullptr,
                send * sizeof(uint32_t),
                recv != 0
                    ? static_cast<uint32_t*>(s.incoming_ids.data()) + layouts[r].requests.start[p]
                    : nullptr,
                recv * sizeof(uint32_t));
        }
    }
}
void pack_and_build_rows(const std::array<RankScratch, SGLANG_DEP_RANKS>& scratch,
                         const std::array<EngramRankBatch, SGLANG_DEP_RANKS>& batches, size_t idx,
                         const WaveCounts& counts,
                         const std::array<ExchangeLayout, SGLANG_DEP_RANKS>& layouts,
                         Exchange& exchanges) {
    for (int r = 0; r < SGLANG_DEP_RANKS; ++r) {
        const auto& s = scratch[r];
        if (layouts[r].received_requests != 0) {
            const DeviceGuard guard(s.device);
            check_cuda(engram_pack_responses(static_cast<const uint32_t*>(s.incoming_ids.data()),
                                             s.layers[idx].table,
                                             static_cast<EngramPackedRow*>(s.outgoing_rows.data()),
                                             layouts[r].received_requests, batches[r].stream));
        }
        const auto* out = static_cast<const EngramPackedRow*>(s.outgoing_rows.data());
        for (int p = 0; p < SGLANG_DEP_RANKS; ++p) {
            const auto send = counts[p][r];
            const auto recv = counts[r][p];
            exchanges[r].peers[p] = SglangDepPeerExchangeV1(
                send != 0 ? out + layouts[r].requests.start[p] : nullptr,
                send * sizeof(EngramPackedRow),
                recv != 0 ? static_cast<EngramPackedRow*>(s.incoming_rows.data()) +
                                layouts[r].responses.start[p]
                          : nullptr,
                recv * sizeof(EngramPackedRow));
        }
    }
}
}
struct Engram::Storage {
    std::array<RankScratch, SGLANG_DEP_RANKS> scratch{};
    std::array<EngramHashLayout, engram_layers.size()> layouts = engram_hash_layouts();
    std::shared_ptr<WaveCounts> counts;
    const SglangDepV1* dep = nullptr;
    SglangDepGroupV1* group = nullptr;
    int max_rows = 0;
    int tile_rows = 0;
};
Engram::Engram(const Tokenizer& tokenizer,
               const std::array<const RankWeights*, SGLANG_DEP_RANKS>& weights,
               const std::array<int, SGLANG_DEP_RANKS>& devices, int max_rows,
               const SglangDepV1& dep, SglangDepGroupV1* group)
    : storage_(std::make_shared<Storage>()) {
    if (group == nullptr || dep.exchange == nullptr || max_rows <= 0 ||
        max_rows > std::numeric_limits<int>::max() / SGLANG_DEP_RANKS / engram_columns)
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram DEP4 configuration");
    auto& state = *storage_;
    state.dep = &dep;
    state.group = group;
    state.max_rows = max_rows;
    state.tile_rows = std::min(max_rows, projection_tile_rows);
    void* counts = nullptr;
    check_cuda(cudaMallocHost(&counts, sizeof(WaveCounts)));
    state.counts.reset(std::construct_at(static_cast<WaveCounts*>(counts)),
                       [](WaveCounts* p) { cudaFreeHost(p); });
    const auto map = engram_token_map(tokenizer);
    for (int rank = 0; rank < SGLANG_DEP_RANKS; ++rank) {
        auto& s = state.scratch[rank];
        for (size_t l = 0; l < engram_layers.size(); ++l) {
            const auto& layout = state.layouts[l];
            const auto begin = rank == 0 ? 0 : layout.shard_end[rank - 1];
            s.layers[l] = layer_weights(engram_layers[l], *weights[rank],
                                        static_cast<int>(layout.shard_end[rank] - begin));
        }
        allocate_scratch(s, ScratchConfig{devices[rank], static_cast<size_t>(rank), max_rows}, map,
                         state.layouts);
    }
}
void Engram::apply(int layer, const std::array<EngramRankBatch, SGLANG_DEP_RANKS>& batches) {
    const auto* const id = std::ranges::find(engram_layers, layer);
    if (id == engram_layers.end())
        throw std::invalid_argument("DeepSeek V4.1 Engram layer is not present");
    const size_t idx = id - engram_layers.begin();
    auto& state = *storage_;
    auto& counts = *state.counts;
    for (const auto& b : batches)
        if (b.rows < 0 || b.rows > state.max_rows || b.stream == nullptr ||
            (b.rows != 0 && (b.ids_history == nullptr || b.residual == nullptr)))
            throw std::invalid_argument("Invalid DeepSeek V4.1 Engram rank batch");
    if (std::ranges::none_of(batches, [](const auto& b) { return b.rows != 0; }))
        return;
    for (int r = 0; r < SGLANG_DEP_RANKS; ++r) {
        const auto& s = state.scratch[r];
        const auto& b = batches[r];
        if (b.rows == 0) {
            counts[r].fill(0);
            continue;
        }
        const DeviceGuard guard(s.device);
        const EngramRoutes routes(static_cast<uint32_t*>(s.requests.data()),
                                  static_cast<uint32_t*>(s.routes.data()),
                                  static_cast<uint32_t*>(s.counts.data()));
        fill_async(routes.counts, 0, sizeof(RankCounts), b.stream);
        check_cuda(engram_pack_requests(b.ids_history,
                                        static_cast<const uint32_t*>(s.token_map.data()),
                                        state.layouts[idx], b.rows, r, routes, b.stream));
        copy_d2h(counts[r].data(), sizeof(RankCounts), routes.counts, b.stream);
    }
    for (int r = 0; r < SGLANG_DEP_RANKS; ++r) {
        const DeviceGuard guard(state.scratch[r].device);
        check_cuda(cudaStreamSynchronize(batches[r].stream));
    }
    std::array<ExchangeLayout, SGLANG_DEP_RANKS> layouts{};
    Exchange exchanges{};
    build_id_exchange(state.scratch, batches, counts, layouts, exchanges);
    submit_exchange(*state.dep, state.group, exchanges);
    pack_and_build_rows(state.scratch, batches, idx, counts, layouts, exchanges);
    submit_exchange(*state.dep, state.group, exchanges);
    for (int r = 0; r < SGLANG_DEP_RANKS; ++r)
        if (batches[r].rows != 0)
            apply_rank(state.scratch[r], batches[r], state.scratch[r].layers[idx],
                       layouts[r].responses, state.tile_rows);
}
size_t Engram::device_bytes() const noexcept {
    size_t bytes = 0;
    for (const auto& r : storage_->scratch)
        bytes += r.token_map.size() + r.counts.size() + r.routes.size() + r.requests.size() +
                 r.incoming_ids.size() + r.outgoing_rows.size() + r.incoming_rows.size() +
                 r.gathered.size() + r.projection_packed.size() + r.projected.size();
    return bytes;
}
}
