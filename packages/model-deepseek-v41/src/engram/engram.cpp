#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/model_deepseek_v41/core.h"
#include "sglang/model_deepseek_v41/detail/engram_host.h"
#include "sglang/model_deepseek_v41/detail/target_cleanup.h"
#include "sglang/sha256.h"
#include "sglang/utf8.h"
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <algorithm>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using u32 = uint32_t;
constexpr int kMaxR = max_ranks, kCols = engram_columns, kInW = kCols * engram_row_width,
              kPrW = (hc_streams + 1) * hidden_width, kTile = 2048, kHostGatherTile = 8192,
              kPMin = 17, kPMax = 256, kScW = kCols * engram_scale_width;
constexpr u32 kBucket0 = 16000000, kCompVocab = 99092;
constexpr std::string_view kSha =
    "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481";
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
    Matrix projection, query_gain, key_gain;
};
struct Prefetch {
    Prefetch() = default;
    ~Prefetch() = default;
    Prefetch(const Prefetch&) = delete;
    Prefetch& operator=(const Prefetch&) = delete;
    Prefetch(Prefetch&&) = delete;
    Prefetch& operator=(Prefetch&&) = delete;
    detail::TargetEventOwner events;
    cudaStream_t stream = nullptr;
    cudaEvent_t fork = nullptr;
    std::array<cudaEvent_t, 2> ready{}, consumed{};
    cudaStream_t main_stream = nullptr;
    const int32_t* history = nullptr;
    int rows = 0;
    sz index = 0;
};
struct RankScratch {
    int device;
    DeviceBuffer token_map, projection_packed, projected;
    std::array<DeviceBuffer, 2> gathered;
    std::array<LayerWeights, engram_layers.size()> layers;
    std::array<WideAttentionWeights, engram_layers.size()> wide_w{};
    std::optional<WideAttentionProjection> wide_proj;
    std::optional<Prefetch> prefetch;
};
struct GatherTile {
    int first, rows, in_offset;
    sz slot;
};
int host_gather_ctas(sz layer_idx, int first, int rows) noexcept {
    if (layer_idx == 1 && first == 0)
        return engram_l14_prefetch_ctas;
    return rows <= 512 ? engram_l1_small_ctas : engram_l1_large_ctas;
}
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
Matrix checked(Matrix m, int rows, int cols, WeightFormat format) {
    if (m.rows != rows || m.cols != cols || m.data == nullptr || m.format != format ||
        (format == WeightFormat::mxfp8 && m.scales == nullptr))
        throw std::runtime_error("Invalid DeepSeek V4.1 Engram checkpoint tensor");
    return m;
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
std::array<EngramHashLayout, engram_layers.size()> engram_hash_layouts(int world) {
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
        if (off != engram_rows[l])
            throw std::logic_error("DeepSeek V4.1 Engram hash layout differs from checkpoint");
        for (int i = 0; i < engram_lookbacks; ++i)
            x.multipliers[i] = kMult[l][i];
        x.num_shards = world;
        for (int r = 0; r < world; ++r)
            x.shard_end[r] = static_cast<u32>((uint64_t{off} * static_cast<uint64_t>(r + 1)) /
                                              static_cast<uint64_t>(world));
    }
    return ls;
}
struct ScratchSpec {
    int dev;
    int tile_rows;
    int gather_rows;
    bool host;
};
void allocate_scratch(RankScratch& s, ScratchSpec spec, const std::vector<u32>& map) {
    const auto tile = static_cast<sz>(spec.tile_rows);
    const auto gather = static_cast<sz>(spec.gather_rows);
    const auto res = [&](DeviceBuffer& b, sz n) { b.reserve(spec.dev, n); };
    s.device = spec.dev, res(s.token_map, map.size() * 4), res(s.gathered[0], gather * kInW * 2);
    res(s.projection_packed, std::min(tile, sz{kPMax}) * (kInW + kScW));
    res(s.projected, tile * kPrW * 2);
    const DeviceGuard guard(spec.dev);
    ck(cudaMemcpy(s.token_map.data(), map.data(), s.token_map.size(), cudaMemcpyHostToDevice));
    s.wide_proj.emplace(WideProjectionConfig{spec.dev, 1});
    if (s.wide_proj->supported()) {
        for (sz l = 0; l < engram_layers.size(); ++l)
            s.wide_w[l].query_b = s.layers[l].projection;
        s.wide_proj->reserve_compact({spec.tile_rows, kInW, 0});
        s.wide_proj->prepare(s.wide_w, nullptr);
        ck(cudaStreamSynchronize(nullptr));
    }
    if (spec.host) {
        ck(cudaStreamSynchronize(nullptr));
        res(s.gathered[1], tile * kInW * 2);
        auto& p = s.prefetch.emplace();
        p.events = detail::create_target_events(
            spec.dev, {&p.fork, p.ready.data(), &p.ready[1], p.consumed.data(), &p.consumed[1]},
            &p.stream);
    }
}
sz layer_index(int layer) {
    const auto* const id = std::ranges::find(engram_layers, layer);
    if (id == engram_layers.end())
        throw std::invalid_argument("DeepSeek V4.1 Engram layer is not present");
    return static_cast<sz>(id - engram_layers.begin());
}
void project_tile(const RankScratch& s, sz idx, const EngramRankBatch& b, GatherTile tile) {
    const auto& w = s.layers[idx];
    const auto* in =
        ptr<const uint16_t>(s.gathered[tile.slot]) + (static_cast<sz>(tile.in_offset) * kInW);
    auto* res = static_cast<uint16_t*>(b.residual);
    auto* out = ptr<uint16_t>(s.projected);
    const auto& ww = s.wide_w[idx].query_b;
    const bool wide_ok = s.wide_proj && s.wide_proj->prepared();
    if (wide_ok && tile.rows >= wide_projection_min_rows) {
        s.wide_proj->project(ww, {in, out, tile.rows, b.stream});
    } else if (!wide_ok || tile.rows < kPMin ||
               !s.wide_proj->try_project_1sm(ww, {in, out, tile.rows, b.stream})) {
        auto* pk = ptr<uint8_t>(s.projection_packed);
        for (int p0 = 0; p0 < tile.rows;) {
            const int rem = tile.rows - p0;
            int c = std::min(rem, kPMax);
            if (rem > c && rem - c < kPMin)
                c = rem - kPMin;
            const auto o = static_cast<sz>(p0);
            ck(linear_prefill_mxfp8(in + (o * kInW), w.projection, out + (o * kPrW), c, pk,
                                    pk + (static_cast<sz>(c) * kInW), b.stream));
            p0 += c;
        }
    }
    ck(engram_gate(res + (static_cast<sz>(tile.first) * hc_streams * hidden_width), w.query_gain,
                   s.projected.data(), w.key_gain,
                   b.image_mask == nullptr ? nullptr : b.image_mask + tile.first, tile.rows,
                   b.stream));
}
}
struct Engram::Storage {
    int world = 0;
    std::array<std::shared_ptr<WeightStorage>, kMaxR> weights{};
    std::array<RankScratch, kMaxR> scratch{};
    std::array<EngramHashLayout, engram_layers.size()> layouts{};
    std::array<EngramPeerTables, engram_layers.size()> peers{};
    std::array<std::shared_ptr<const detail::EngramHostTable>, engram_layers.size()> host{};
    int max_rows = 0, tile_rows = 0, gather_rows = 0;
    RankScratch& for_rank(int rank) {
        if (rank < 0 || rank >= world)
            throw std::invalid_argument("Invalid DeepSeek V4.1 Engram rank");
        return scratch[rank];
    }
    void bind(const RankWeights& w, int rank, sz index) {
        const auto& table = host[index];
        if (table != w.engram_host_[index] || static_cast<bool>(table) != (host[0] != nullptr))
            throw std::runtime_error("Inconsistent DeepSeek V4.1 Engram placement");
        const std::string p = "layers." + std::to_string(engram_layers[index]) + ".engram.";
        if (table) {
            if (table->total_rows != engram_rows[index] || table->packed_rows[rank] == nullptr)
                throw std::runtime_error("Invalid DeepSeek V4.1 Engram host table");
        } else {
            const auto& end = layouts[index].shard_end;
            const auto rows = static_cast<int>(end[rank] - (rank == 0 ? 0 : end[rank - 1]));
            const auto m =
                checked(w.at(p + "embed.weight"), rows, engram_row_width, WeightFormat::mxfp8);
            peers[index].values[rank] = static_cast<const uint64_t*>(m.data);
            peers[index].scales[rank] = reinterpret_cast<const uint64_t*>(m.scales);
        }
        scratch[rank].layers[index] = {
            checked(w.at(p + "wkv.weight"), kPrW, kInW, WeightFormat::mxfp8),
            checked(w.at(p + "q_weight"), hc_streams, hidden_width, WeightFormat::bf16),
            checked(w.at(p + "k_weight"), hc_streams, hidden_width, WeightFormat::bf16),
        };
    }
    void gather_host(int rank, const Prefetch& p, GatherTile tile) const {
        const auto& s = scratch[rank];
        const auto& table = *host[p.index];
        const EngramHostTableView view{
            table.packed_rows[rank],
            table.total_rows,
            sizeof(EngramPackedRow),
        };
        ck(engram_gather_host(p.history + (static_cast<sz>(tile.first) * engram_lookbacks),
                              ptr<const u32>(s.token_map), layouts[p.index], view,
                              s.gathered[tile.slot].data(), tile.rows,
                              host_gather_ctas(p.index, tile.first, tile.rows), p.stream));
        ck(cudaEventRecord(p.ready[tile.slot], p.stream));
    }
};
Engram::Engram(TokenizerBinding tok, std::span<const RankWeights* const> w,
               std::span<const int> devs, int max_rows, const SglangGpuCommV2& comm,
               SglangGpuCommGroupV2* group)
    : storage_(std::make_shared<Storage>()) {
    const int world = static_cast<int>(w.size());
    if (group == nullptr || comm.dep_exchange == nullptr || world <= 0 || world > kMaxR ||
        devs.size() != w.size() || max_rows <= 0 ||
        max_rows > std::numeric_limits<int>::max() / world / kCols)
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram configuration");
    enable_mega_moe_peers(devs);
    auto& st = *storage_;
    st.world = world;
    st.layouts = engram_hash_layouts(world);
    st.max_rows = max_rows, st.tile_rows = std::min(max_rows, kTile);
    const auto map = engram_token_map(tok);
    st.host = w[0]->engram_host_;
    st.gather_rows = host_offload() ? std::min(max_rows, kHostGatherTile) : st.tile_rows;
    for (int r = 0; r < world; ++r) {
        st.weights[r] = w[r]->storage_;
        for (sz l = 0; l < engram_layers.size(); ++l)
            st.bind(*w[r], r, l);
        allocate_scratch(st.scratch[r], {devs[r], st.tile_rows, st.gather_rows, host_offload()},
                         map);
    }
}
bool Engram::host_offload() const noexcept {
    return storage_->host[0] != nullptr;
}
void Engram::prefetch_rank(int layer, const int32_t* hist, int rows, cudaStream_t main_stream,
                           int rank) const {
    const auto idx = layer_index(layer);
    auto& st = *storage_;
    auto& s = st.for_rank(rank);
    if (rows == 0)
        return;
    if (!s.prefetch || rows < 0 || rows > st.max_rows || hist == nullptr || main_stream == nullptr)
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram prefetch");
    auto& p = *s.prefetch;
    if (p.main_stream != nullptr)
        throw std::logic_error("DeepSeek V4.1 Engram prefetch still pending");
    const DeviceGuard guard(s.device);
    ck(cudaEventRecord(p.fork, main_stream));
    ck(cudaStreamWaitEvent(p.stream, p.fork, 0));
    p.main_stream = main_stream, p.history = hist, p.rows = rows, p.index = idx;
    st.gather_host(rank, p, {0, std::min(rows, st.gather_rows), 0, 0});
}
void Engram::apply_prefetched_rank(int layer, const EngramRankBatch& b, int rank) const {
    const auto idx = layer_index(layer);
    auto& st = *storage_;
    auto& s = st.for_rank(rank);
    if (b.rows == 0)
        return;
    if (!s.prefetch || b.residual == nullptr || b.stream == nullptr)
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram host batch");
    auto& p = *s.prefetch;
    if (p.main_stream != b.stream || p.index != idx || p.history != b.ids_history ||
        p.rows != b.rows)
        throw std::logic_error("DeepSeek V4.1 Engram prefetch does not match batch");
    const DeviceGuard guard(s.device);
    const int g_end = std::min(b.rows, st.gather_rows);
    ck(cudaStreamWaitEvent(b.stream, p.ready[0], 0));
    if (b.rows > st.gather_rows)
        st.gather_host(rank, p,
                       {st.gather_rows, std::min(st.tile_rows, b.rows - st.gather_rows), 0, 1});
    for (int f = 0; f < g_end; f += st.tile_rows)
        project_tile(s, idx, b, {f, std::min(st.tile_rows, g_end - f), f, 0});
    if (b.rows <= st.gather_rows) {
        p.main_stream = nullptr;
        return;
    }
    ck(cudaEventRecord(p.consumed[0], b.stream));
    sz slot = 1;
    for (int f = st.gather_rows; f < b.rows; f += st.tile_rows, slot ^= 1U) {
        const int n = std::min(st.tile_rows, b.rows - f);
        const int next = f + n;
        ck(cudaStreamWaitEvent(b.stream, p.ready[slot], 0));
        if (next < b.rows) {
            const sz other = slot ^ 1U;
            ck(cudaStreamWaitEvent(p.stream, p.consumed[other], 0));
            st.gather_host(rank, p, {next, std::min(st.tile_rows, b.rows - next), 0, other});
        } else {
            p.main_stream = nullptr;
        }
        project_tile(s, idx, b, {f, n, 0, slot});
        if (next < b.rows)
            ck(cudaEventRecord(p.consumed[slot], b.stream));
    }
}
void Engram::join_rank(cudaStream_t main_stream, int rank) const {
    auto& s = storage_->for_rank(rank);
    if (!s.prefetch || s.prefetch->main_stream == nullptr)
        return;
    auto& p = *s.prefetch;
    if (p.main_stream != main_stream)
        throw std::logic_error("DeepSeek V4.1 Engram prefetch stream mismatch");
    const DeviceGuard guard(s.device);
    ck(cudaEventRecord(p.ready[0], p.stream));
    ck(cudaStreamWaitEvent(main_stream, p.ready[0], 0));
    p.main_stream = nullptr;
}
void Engram::synchronize() const {
    std::exception_ptr failure;
    for (int r = 0; r < storage_->world; ++r) {
        const auto& s = storage_->scratch[r];
        if (!s.prefetch)
            continue;
        try {
            const DeviceGuard guard(s.device);
            ck(cudaStreamSynchronize(s.prefetch->stream));
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}
void Engram::apply_rank_p2p(int layer, const EngramRankBatch& b, int rank) const {
    const auto idx = layer_index(layer);
    const auto& st = *storage_;
    const auto& s = storage_->for_rank(rank);
    if (b.rows == 0)
        return;
    if (host_offload() || b.rows < 0 || b.rows > st.max_rows || b.stream == nullptr ||
        b.ids_history == nullptr || b.residual == nullptr)
        throw std::invalid_argument("Invalid DeepSeek V4.1 Engram rank batch");
    const DeviceGuard guard(s.device);
    for (int f = 0; f < b.rows; f += st.tile_rows) {
        const int n = std::min(st.tile_rows, b.rows - f);
        ck(engram_gather_p2p(b.ids_history + (static_cast<sz>(f) * engram_lookbacks),
                             ptr<const u32>(s.token_map), st.layouts[idx], st.peers[idx],
                             s.gathered[0].data(), n, b.stream));
        project_tile(s, idx, b, {f, n, 0, 0});
    }
}
sz Engram::device_bytes() const noexcept {
    sz n = 0;
    for (int i = 0; i < storage_->world; ++i) {
        const auto& r = storage_->scratch[i];
        n += r.token_map.size() + r.gathered[0].size() + r.gathered[1].size() +
             r.projection_packed.size() + r.projected.size();
        if (r.wide_proj)
            n += r.wide_proj->device_bytes();
    }
    return n;
}
}
