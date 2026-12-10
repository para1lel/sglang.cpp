#include "sglang/model_deepseek_v41/core.h"
#include "sglang/sha256.h"
#include "sglang/utf8.h"
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using u32 = uint32_t;
constexpr int kR = dep_ranks, kCols = engram_columns, kInW = kCols * engram_row_width,
              kPrW = (hc_streams + 1) * hidden_width, kTile = 2048, kPMin = 17, kPMax = 256,
              kScW = kCols * engram_scale_width;
constexpr u32 kBucket0 = 16000000, kCompVocab = 99092;
constexpr std::string_view kSha =
    "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481";
constexpr std::array<u32, engram_layers.size()> kRowsExp{384006168, 384016682};
constexpr uint64_t kMult[engram_layers.size()][engram_lookbacks]{
    {76632096046245, 4839876093313, 35959672319349, 73987337458391},
    {67716810739261, 51510806800915, 30921347202721, 82619226485591},
};
void ck(cudaError_t e) {
    check_cuda(e);
}
template <typename T> T* ptr(const DeviceBuffer& b) noexcept {
    return static_cast<T*>(b.data());
}
struct LayerWeights {
    Matrix table, projection, query_gain, key_gain;
};
struct RankScratch {
    int device;
    DeviceBuffer token_map, gathered, projection_packed, projected;
    std::array<LayerWeights, engram_layers.size()> layers;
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
        if (const auto cat = u_charType(c);
            cat == U_NON_SPACING_MARK || cat == U_COMBINING_SPACING_MARK || cat == U_ENCLOSING_MARK)
            continue;
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n')
            flt.append(u_tolower(c)), sp = false;
        else if (!sp)
            flt.append(static_cast<UChar32>(' ')), sp = true;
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
        i += U16_LENGTH(c), append_utf8(out, c == 0xe000 ? U' ' : static_cast<char32_t>(c));
    }
    return out;
}
LayerWeights layer_weights(int layer, const RankWeights& w, int rows) {
    const std::string p = "layers." + std::to_string(layer) + ".engram.";
    LayerWeights o(w.at(p + "embed.weight"), w.at(p + "wkv.weight"), w.at(p + "q_weight"),
                   w.at(p + "k_weight"));
    const auto chk = [](Matrix m, int a, int b, WeightFormat f) {
        if (m.rows != a || m.cols != b || m.data == nullptr || m.format != f ||
            (f == WeightFormat::mxfp8 && m.scales == nullptr))
            throw std::runtime_error("Invalid DeepSeek V4.1 Engram checkpoint tensor");
    };
    chk(o.table, rows, engram_row_width, WeightFormat::mxfp8);
    chk(o.projection, kPrW, kInW, WeightFormat::mxfp8);
    chk(o.query_gain, hc_streams, hidden_width, WeightFormat::bf16);
    chk(o.key_gain, hc_streams, hidden_width, WeightFormat::bf16);
    return o;
}
std::vector<u32> engram_token_map(TokenizerBinding tok) {
    if (tok.api == nullptr || tok.handle == nullptr ||
        tok.api->vocab_size(tok.handle) != vocabulary)
        throw std::invalid_argument("DeepSeek V4.1 Engram needs the checkpoint tokenizer");
    UErrorCode err = U_ZERO_ERROR;
    const auto* nfkd = icu::Normalizer2::getNFKDInstance(err);
    if (U_FAILURE(err) != 0)
        throw std::runtime_error("Cannot initialize Engram Unicode normalization");
    std::array<char32_t, 256> alpha{};
    char32_t extra = 256;
    for (char32_t b = 0; b < 256; ++b)
        alpha[b] = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) ? b : extra++;
    std::unordered_map<std::string, u32> comp;
    comp.reserve(kCompVocab);
    std::vector<u32> map(vocabulary);
    for (u32 id = 0; id < map.size(); ++id) {
        SglangStringV1 raw{};
        SglangErrorV1 terr{};
        if (tok.api->decode_piece(tok.handle, static_cast<int32_t>(id), 0, &raw, &terr) !=
            SGLANG_TOKENIZER_OK)
            throw std::runtime_error(terr.message[0] != '\0' ? terr.message
                                                             : "Cannot decode Engram token piece");
        const std::string_view piece =
            raw.size == 0 ? std::string_view{} : std::string_view(raw.data, raw.size);
        std::string key;
        if (!valid_utf8(piece) || piece.find("\xef\xbf\xbd") != std::string_view::npos)
            for (const unsigned char b : piece)
                append_utf8(key, alpha[b]);
        else
            key = normalize_piece(piece, *nfkd);
        map[id] = comp.try_emplace(std::move(key), static_cast<u32>(comp.size())).first->second;
    }
    if (comp.size() != kCompVocab ||
        sha256({reinterpret_cast<const char*>(map.data()), map.size() * 4}) != kSha)
        throw std::runtime_error("DeepSeek V4.1 Engram compressed tokenizer map differs");
    return map;
}
std::array<EngramHashLayout, engram_layers.size()> engram_hash_layouts() {
    std::array<EngramHashLayout, engram_layers.size()> ls{};
    u32 prime = kBucket0 - 1;
    const auto is_p = [](u32 v) {
        for (u32 d = 3; d * d <= v; d += 2)
            if (v % d == 0)
                return false;
        return true;
    };
    for (sz l = 0; l < ls.size(); ++l) {
        auto& x = ls[l];
        u32 off = 0;
        for (auto& col : x.columns) {
            for (prime += 2; !is_p(prime); prime += 2) {
            }
            col = {std::numeric_limits<uint64_t>::max() / prime, prime, off}, off += prime;
        }
        if (off != kRowsExp[l])
            throw std::logic_error("DeepSeek V4.1 Engram hash layout differs from checkpoint");
        for (int i = 0; i < engram_lookbacks; ++i)
            x.multipliers[i] = kMult[l][i];
        for (sz r = 0; r < kR; ++r)
            x.shard_end[r] = off * (r + 1) / kR;
    }
    return ls;
}
struct ScratchSpec {
    int dev;
    sz rank;
    int max_rows;
};
void allocate_scratch(RankScratch& s, ScratchSpec spec, const std::vector<u32>& map) {
    const auto tile = static_cast<sz>(std::min(spec.max_rows, kTile));
    const auto res = [&](DeviceBuffer& b, sz n) { b.reserve(spec.dev, n); };
    s.device = spec.dev, res(s.token_map, map.size() * 4), res(s.gathered, tile * kInW * 2);
    res(s.projection_packed, std::min(tile, sz{kPMax}) * (kInW + kScW));
    res(s.projected, tile * kPrW * 2);
    const DeviceGuard guard(spec.dev);
    ck(cudaMemcpy(s.token_map.data(), map.data(), s.token_map.size(), cudaMemcpyHostToDevice));
}
}
struct Engram::Storage {
    std::array<RankScratch, kR> scratch{};
    std::array<EngramHashLayout, engram_layers.size()> layouts = engram_hash_layouts();
    std::array<EngramPeerTables, engram_layers.size()> peers{};
    int max_rows = 0, tile_rows = 0;
};
Engram::Engram(TokenizerBinding tok, const std::array<const RankWeights*, kR>& w,
               const std::array<int, kR>& devs, int max_rows, const SglangGpuCommV2& comm,
               SglangGpuCommGroupV2* group)
    : storage_(std::make_shared<Storage>()) {
    if (group == nullptr || comm.dep_exchange == nullptr || max_rows <= 0 ||
        max_rows > std::numeric_limits<int>::max() / kR / kCols)
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram DEP4 configuration");
    enable_mega_moe_peers(devs);
    auto& st = *storage_;
    st.max_rows = max_rows, st.tile_rows = std::min(max_rows, kTile);
    const auto map = engram_token_map(tok);
    for (int r = 0; r < kR; ++r) {
        auto& s = st.scratch[r];
        for (sz l = 0; l < engram_layers.size(); ++l) {
            const auto& lay = st.layouts[l];
            s.layers[l] = layer_weights(
                engram_layers[l], *w[r],
                static_cast<int>(lay.shard_end[r] - (r == 0 ? 0 : lay.shard_end[r - 1])));
            st.peers[l].values[r] = static_cast<const uint64_t*>(s.layers[l].table.data);
            st.peers[l].scales[r] = reinterpret_cast<const uint64_t*>(s.layers[l].table.scales);
        }
        allocate_scratch(s, {devs[r], static_cast<sz>(r), max_rows}, map);
    }
}
void Engram::apply_rank_p2p(int layer, const EngramRankBatch& b, int rank) const {
    const auto* const id = std::ranges::find(engram_layers, layer);
    if (id == engram_layers.end() || rank < 0 || rank >= kR)
        throw std::invalid_argument("DeepSeek V4.1 Engram layer or rank is not present");
    if (b.rows == 0)
        return;
    const auto& st = *storage_;
    if (b.rows < 0 || b.rows > st.max_rows || b.stream == nullptr || b.ids_history == nullptr ||
        b.residual == nullptr)
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram rank batch");
    const sz idx = id - engram_layers.begin();
    const auto& s = st.scratch[rank];
    const auto& w = s.layers[idx];
    const DeviceGuard guard(s.device);
    const auto* in = ptr<const uint16_t>(s.gathered);
    auto* res = static_cast<uint16_t*>(b.residual);
    auto* out = ptr<uint16_t>(s.projected);
    auto* pk = ptr<uint8_t>(s.projection_packed);
    for (int f = 0; f < b.rows; f += st.tile_rows) {
        const int n = std::min(st.tile_rows, b.rows - f);
        ck(engram_gather_p2p(b.ids_history + (static_cast<sz>(f) * engram_lookbacks),
                             ptr<const u32>(s.token_map), st.layouts[idx], st.peers[idx],
                             s.gathered.data(), n, b.stream));
        for (int p0 = 0; p0 < n;) {
            const int rem = n - p0;
            int c = std::min(rem, kPMax);
            if (rem > c && rem - c < kPMin)
                c = rem - kPMin;
            const auto o = static_cast<sz>(p0);
            ck(linear_prefill_mxfp8(in + (o * kInW), w.projection, out + (o * kPrW), c, pk,
                                    pk + (static_cast<sz>(c) * kInW), b.stream));
            p0 += c;
        }
        ck(engram_gate(res + (static_cast<sz>(f) * hc_streams * hidden_width), w.query_gain,
                       s.projected.data(), w.key_gain,
                       b.image_mask == nullptr ? nullptr : b.image_mask + f, n, b.stream));
    }
}
void Engram::apply(int layer, const std::array<EngramRankBatch, kR>& bs) {
    const auto* const id = std::ranges::find(engram_layers, layer);
    if (id == engram_layers.end())
        throw std::invalid_argument("DeepSeek V4.1 Engram layer is not present");
    const auto& st = *storage_;
    for (const auto& b : bs)
        if (b.rows < 0 || b.rows > st.max_rows || b.stream == nullptr ||
            (b.rows != 0 && (b.ids_history == nullptr || b.residual == nullptr)))
            throw std::invalid_argument("Invalid DeepSeek V4.1 Engram rank batch");
    for (int r = 0; r < kR; ++r)
        if (bs[r].rows != 0)
            apply_rank_p2p(layer, bs[r], r);
}
sz Engram::device_bytes() const noexcept {
    sz n = 0;
    for (const auto& r : storage_->scratch)
        n += r.token_map.size() + r.gathered.size() + r.projection_packed.size() +
             r.projected.size();
    return n;
}
}
