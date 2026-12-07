#include "sglang/decoder_mtp.h"

namespace sglang::decoder::prefill_detail {
namespace {

template <typename T, std::size_t align = 16> T* take(ScratchLayout& layout, std::size_t count) {
    const auto off = (layout.bytes + align - 1) / align * align;
    layout.bytes = off + (count * sizeof(T));
    return layout.data ? reinterpret_cast<T*>(layout.data + off) : nullptr;
}

template <std::size_t align = 16> Bf16* take_rows(ScratchLayout& l, int rows, int width) {
    return take<Bf16, align>(l, static_cast<std::size_t>(rows) * width);
}

struct GdnPrefillCheckpoints {
    std::array<TextGdnPrefillCheckpoint, text_gdn_max_prefill_checkpoints> items{};
    int count = 0;
    GdnPrefillCheckpoints() = default;
    GdnPrefillCheckpoints(const PrefillGrant& grant, int bank) {
        const auto pts = prefill_checkpoints(grant);
        for (int i = 0; i < pts.size; ++i)
            items[count++] = {pts.data[i].end - grant.position, pts.data[i].snapshot->state(bank)};
    }
    TextGdnPrefillCheckpoints view() const {
        return {items.data(), count};
    }
};

int attention_width(const PrefillDims& d) {
    return std::max(d.gdn_value_width, d.q_width);
}
bool is_local_gdn(const PrefillDims& d) {
    return d.gdn_heads == GdnLocal::value_heads;
}
GqaGeometry gqa_geometry(const PrefillDims& d) {
    return {d.q_width / mxfp8_head_dim, d.kv_width / mxfp8_head_dim};
}
std::size_t gdn_workspace_bytes(const PrefillDims& d, int rows) {
    return is_local_gdn(d) ? text_gdn_local_workspace_bytes(rows) : text_gdn_workspace_bytes(rows);
}

PairedPrefillScratch gqa_scratch(const TileBuffers& b) {
    return {
        reinterpret_cast<std::byte*>(b.mlp_gate),
        reinterpret_cast<std::uintptr_t>(b.q_gate) - reinterpret_cast<std::uintptr_t>(b.mlp_gate),
        reinterpret_cast<std::byte*>(b.gdn_qkv),
        reinterpret_cast<std::uintptr_t>(b.activation.values) -
            reinterpret_cast<std::uintptr_t>(b.gdn_qkv),
    };
}

TileBuffers attention_segment(const TileBuffers& b, int offset) {
    const auto row = static_cast<std::ptrdiff_t>(offset);
    auto s = b;
    s.attention += row * attention_width(b.dims);
    s.q_gate += row * b.dims.q_gate_width;
    s.keys += row * b.dims.kv_width;
    s.values += row * b.dims.kv_width;
    s.rope_queries += row * b.dims.q_width;
    s.rope_keys += row * b.dims.kv_width;
    s.gdn_qkv += row * b.dims.gdn_qkv_width;
    s.gdn_z += row * b.dims.gdn_value_width;
    s.gdn_b += row * b.dims.gdn_heads;
    s.gdn_a += row * b.dims.gdn_heads;
    return s;
}

Chunk segment(const Chunk& c, const PrefillGrant& g, int offset) {
    return Chunk{
        {{}, g.rows, c.stream, c.tensor_core_fp8},
        attention_segment(c.work, offset),
        g.position,
        (g.media != nullptr) ? g.media->positions + g.position : nullptr,
        g.request->cached_gqa_tokens,
        c.long_staging,
    };
}

void project_or_packed(const Chunk& c, TextFp8ActivationView in,
                       std::initializer_list<std::pair<Fp8Weight, Bf16*>> items) {
    std::array<PrefillFp8Projection, 3> projs{};
    std::size_t n = 0;
    for (const auto& [w, out] : items)
        projs[n++] = {w.values, w.scales, out, w.rows};
    if (const auto st = try_prefill_fp8_packed_sm100(in, c.rows, hidden_size, projs.data(), n,
                                                     c.stream, c.grouped_projection)) {
        check(*st, "Run packed FP8 prefill projections");
        return;
    }
    for (const auto& [w, out] : items)
        c.project(w, in, out);
}

void project_scaled(const Chunk& c, Fp8Weight w, TextFp8ActivationView in, Bf16* out,
                    bool eligible) {
    if (eligible) {
        if (const auto st =
                try_prefill_scaled_sm100(in, w.values, w.scales, {c.rows, w.rows, w.columns}, out,
                                         c.work.mlp_gate, c.work.mlp_up, c.stream)) {
            check(*st, "Run scaled FP8 prefill projection");
            return;
        }
    }
    c.project(w, in, out);
}

void gdn_recur(const Chunk& c, const GdnLayer& layer, TextGdnState state, int bank,
               TextFp8Activation q, TextGdnPrefillCheckpoints cp) {
    const auto& d = c.work.dims;
    if (static_cast<std::size_t>(d.kv_width) * sizeof(Bf16) <
        static_cast<std::size_t>(d.gdn_heads) * sizeof(float2))
        throw std::logic_error("Prefill key buffer too narrow for GDN gates");
    auto* sc = (c.position != 0 || bank != 0) ? c.work.mlp_gate : nullptr;
    const auto sc_bytes = static_cast<std::size_t>(c.rows) * d.intermediate * sizeof(Bf16);
    const auto fn = is_local_gdn(d) ? tensor_core_prefill_gdn_local : tensor_core_prefill_gdn;
    check(fn(c.rows, c.work.gdn_qkv, c.work.gdn_z, c.work.gdn_b, c.work.gdn_a, layer.recurrent,
             state, c.work.gdn_scratch, reinterpret_cast<float2*>(c.work.keys), q, c.stream, sc,
             sc_bytes, cp),
          "Advance and quantize prefill GDN");
}

void gqa_append(const Chunk& c, const GqaLayer& layer, Mxfp8KvCache cache, Mxfp8PageTable pages) {
    const auto geo = gqa_geometry(c.work.dims);
    const int kvw = geo.kv_heads * mxfp8_head_dim;
    const int reused = std::clamp(c.cached_gqa_tokens - c.position, 0, c.rows);
    const auto off = static_cast<std::size_t>(reused) * kvw;
    if (reused == 0) {
        const auto rot =
            (c.mrope != nullptr)
                ? mrope_gqa_preprocess(c.mrope, c.rows, c.work.q_gate, c.work.keys,
                                       layer.query_norm, layer.key_norm, c.work.rope_queries,
                                       c.work.rope_keys, c.stream, geo)
                : text_gqa_preprocess(c.position, c.rows, c.work.q_gate, c.work.keys,
                                      layer.query_norm, layer.key_norm, c.work.rope_queries,
                                      c.work.rope_keys, c.stream, geo);
        check(rot, "Normalize and rotate prefill Q/K");
    } else {
        check(prefill_gqa_queries(c.position, c.mrope, c.rows, c.work.q_gate, layer.query_norm,
                                  c.work.rope_queries, c.stream, geo),
              "Normalize and rotate prefill Q");
        if (reused == c.rows)
            return;
        const auto rot =
            (c.mrope != nullptr)
                ? mrope_gqa_preprocess_keys(c.mrope + reused, c.rows - reused, c.work.keys + off,
                                            layer.key_norm, c.work.rope_keys + off, c.stream, geo)
                : text_gqa_preprocess_keys(c.position + reused, c.rows - reused, c.work.keys + off,
                                           layer.key_norm, c.work.rope_keys + off, c.stream, geo);
        check(rot, "Normalize and rotate suffix prefill K");
    }
    check(mxfp8_kv_append(cache, pages, c.position + reused, c.rows - reused,
                          c.work.rope_keys + off, c.work.values + off, c.stream, geo),
          "Append prefill MXFP8 KV");
}

void gqa_gate(const Chunk& c) {
    check(text_gqa_postgate(c.rows, c.work.q_gate, c.work.attention, c.work.attention, c.stream,
                            gqa_geometry(c.work.dims)),
          "Gate prefill GQA");
}

void gqa_read(const Chunk& c, Mxfp8KvCache cache, Mxfp8PageTable pages, PairedPrefillScratch sc) {
    std::optional<cudaError_t> st;
    if (c.long_staging.scratch.keys != nullptr) {
        const PagedPrefillSequence seq{
            cache, pages, c.position, c.rows, c.work.rope_queries, c.work.attention,
        };
        if (c.long_staging.resident && (c.mrope == nullptr) &&
            wants_resident_gqa_staging(c.cached_gqa_tokens, c.position, c.rows,
                                       cache.kv_heads == gqa_rank_geometry.kv_heads))
            st = try_resident_staged_paged_prefill(seq, c.stream, c.long_staging.scratch);
        if (!st)
            st = try_long_serial_staged_paged_prefill(seq, c.stream, c.long_staging.scratch);
    }
    if (!st)
        st = tensor_core_multirow_prefill_gqa(cache, pages, c.position, c.rows, c.work.rope_queries,
                                              c.work.attention, c.stream, sc);
    check(*st, "Read causal prefill MXFP8 attention");
}

void gqa_attention(const Chunk& c, const GqaLayer& layer, Mxfp8KvCache cache, Mxfp8PageTable pages,
                   PairedPrefillScratch sc, bool postgate = true) {
    gqa_append(c, layer, cache, pages);
    gqa_read(c, cache, pages, sc);
    if (postgate)
        gqa_gate(c);
}

PagedPrefillSequence append_seq(const Chunk& chunk, const GqaLayer& layer, int bank,
                                const PrefillGrant& grant, int row) {
    const auto seg = segment(chunk, grant, row);
    const auto cache = grant.request->caches[bank];
    const auto pages = grant.request->pages;
    gqa_append(seg, layer, cache, pages);
    return {cache, pages, grant.position, grant.rows, seg.work.rope_queries, seg.work.attention};
}

bool read_staged_group(const Chunk& chunk, const PagedPrefillSequence* seqs, int count,
                       PairedPrefillScratch scratch) {
    const auto staged = seqs[0].position <= staged_prefill_batch_max_position
                            ? try_batched_staged_paged_prefill(seqs, count, chunk.stream, scratch)
                            : try_long_staged_paged_prefill(seqs, count, chunk.stream, scratch);
    if (staged)
        check(*staged, "Read staged causal prefill MXFP8 attention");
    return staged.has_value();
}

void finish_gqa_group(const Chunk& chunk, const PrefillGrant* grants,
                      const PagedPrefillSequence* seqs, int count, int& off,
                      PairedPrefillScratch scratch, bool handled, bool postgate) {
    for (int l = 0; l < count; ++l) {
        const auto seg = segment(chunk, grants[l], off);
        if (!handled)
            gqa_read(seg, seqs[l].cache, seqs[l].pages, scratch);
        if (postgate)
            gqa_gate(seg);
        off += grants[l].rows;
    }
}

bool prefill_grouped_partial_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                                 const PrefillGrant* grants, int count,
                                 PairedPrefillScratch scratch, bool postgate) {
    constexpr int w = staged_prefill_batch_size;
    if (count < w)
        return false;
    const int rows = grants[0].rows;
    const bool ordered =
        count % w == 0 && (rows == 256 || rows == 512) &&
        std::all_of(grants, grants + count, [rows](const PrefillGrant& g) {
            return g.rows == rows && g.position >= 8192 && g.position <= 32768 - rows;
        });
    const auto staging = gqa_scratch(chunk.work);
    int off = 0;
    int first = 0;
    for (; first + w <= count; first += w) {
        std::array<PagedPrefillSequence, w> seqs;
        for (int l = 0, end = off; l < w; end += grants[first + l++].rows)
            seqs[l] = append_seq(chunk, layer, bank, grants[first + l], end);
        auto sub = launch_partial_staged_tmem_prefill(seqs.data(), w, chunk.stream, staging);
        if (!sub && ordered)
            sub = try_batched_partial_paged_prefill(seqs.data(), w, chunk.stream);
        if (sub)
            check(*sub, "Read grouped ordered partial prefill attention");
        finish_gqa_group(chunk, grants + first, seqs.data(), w, off, scratch, sub.has_value(),
                         postgate);
    }
    for (; first < count; off += grants[first++].rows) {
        const auto& g = grants[first];
        gqa_attention(segment(chunk, g, off), layer, g.request->caches[bank], g.request->pages,
                      scratch, postgate);
    }
    return true;
}

bool prefill_causal_group_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                              const PrefillGrant* grants, int count, PairedPrefillScratch scratch,
                              bool postgate) {
    constexpr int tile = batch_prefill_tile_rows;
    constexpr int grp = grouped_prefill_max_rows;
    constexpr int long_ctx = staged_prefill_batch_long_max_position + tile;
    const auto& first = grants[0];
    const int rows = count * tile;
    const bool res =
        chunk.long_staging.resident && (first.media == nullptr) &&
        first.request->cached_gqa_tokens >= staged_serial_min_position &&
        first.position >= staged_serial_min_position &&
        wants_resident_gqa_staging(first.request->cached_gqa_tokens, first.position, rows);
    if (res ? (rows != grp && rows != grp - tile)
            : (rows != grp || first.position < 0 || first.position > long_ctx - grp ||
               first.position % tile != 0))
        return false;
    for (int i = 0; i < count; ++i) {
        const auto& g = grants[i];
        if (g.request != first.request || (g.media != nullptr) || g.rows != tile ||
            g.position != first.position + (i * tile))
            return false;
    }
    const auto cache = first.request->caches[bank];
    const auto pages = first.request->pages;
    auto combined = first;
    combined.rows = rows;
    const auto seg = segment(chunk, combined, 0);
    gqa_append(seg, layer, cache, pages);
    const PagedPrefillSequence seq{
        cache, pages, first.position, rows, chunk.work.rope_queries, chunk.work.attention,
    };
    const auto sub =
        res ? try_resident_staged_paged_prefill(seq, chunk.stream, chunk.long_staging.scratch)
            : launch_causal_group_staged_tmem_prefill(seq, chunk.stream, gqa_scratch(chunk.work));
    if (sub) {
        check(*sub, "Read staged single-request causal prefill group");
    } else {
        for (int l = 0, off = 0; l < count; off += grants[l++].rows) {
            const auto& g = grants[l];
            const auto t = segment(chunk, g, off);
            check(tensor_core_multirow_prefill_gqa(cache, pages, g.position, g.rows,
                                                   t.work.rope_queries, t.work.attention,
                                                   chunk.stream, scratch),
                  "Read causal prefill MXFP8 attention");
        }
    }
    if (postgate)
        gqa_gate(seg);
    return true;
}

PairedPrefillScratch serial_gqa_scratch(const TileBuffers& buf, int serial_cap) {
    ScratchLayout lay{reinterpret_cast<std::byte*>(buf.hidden)};
    const auto sz = gqa_scratch(TileBuffers(lay, serial_cap, buf.dims));
    auto sc = gqa_scratch(buf);
    sc.key_bytes = sz.key_bytes;
    sc.value_bytes = sz.value_bytes;
    return sc;
}

TextFp8Activation gdn_act_at(TextFp8Activation base, const PrefillDims& dims, int row) {
    return {
        base.values + (static_cast<std::size_t>(row) * dims.gdn_value_width),
        base.scales + (static_cast<std::size_t>(row) * dims.gdn_heads),
    };
}

void prefill_group_gdn(const Chunk& chunk, const GdnLayer& layer, int bank,
                       std::span<const PrefillGrant> grants, int offset) {
    const int count = static_cast<int>(grants.size());
    const auto& buf = chunk.work;
    const auto& d = buf.dims;
    GdnPrefillSegment segs[max_gdn_prefill_segments]{};
    std::array<GdnPrefillCheckpoints, max_gdn_prefill_segments> caps;
    bool grouped = count > 1;
    for (int l = 0, row = offset; l < count; row += grants[l++].rows) {
        const auto& g = grants[l];
        const auto s = attention_segment(buf, row);
        grouped = grouped && g.rows % prefill_chunk_rows == 0 && (g.position != 0 || bank != 0);
        caps[l] = GdnPrefillCheckpoints(g, bank);
        segs[l] = {
            g.rows,
            s.gdn_qkv,
            s.gdn_z,
            s.gdn_b,
            s.gdn_a,
            g.request->states[bank],
            reinterpret_cast<Bf16*>(reinterpret_cast<std::byte*>(buf.gdn_scratch) +
                                    gdn_workspace_bytes(d, row)),
            reinterpret_cast<float2*>(s.keys),
            gdn_act_at(buf.activation, d, row),
            buf.mlp_gate + (static_cast<std::ptrdiff_t>(row) * d.intermediate),
            static_cast<std::size_t>(g.rows) * d.intermediate * sizeof(Bf16),
            caps[l].view(),
        };
    }
    if (grouped) {
        const auto fn =
            is_local_gdn(d) ? tensor_core_prefill_gdn_group_local : tensor_core_prefill_gdn_group;
        if (const auto st = fn(segs, count, layer.recurrent, chunk.stream)) {
            if (*st != cudaSuccess && cudaPeekAtLastError() == *st)
                (void)cudaGetLastError();
            check(*st, "Advance grouped prefill GDN");
            return;
        }
    }
    for (int l = 0, row = offset; l < count; row += grants[l++].rows)
        gdn_recur(segment(chunk, grants[l], row), layer, segs[l].state, bank, segs[l].output,
                  segs[l].checkpoints);
}

bool is_full_partial_prefill_group(const PrefillGrant* grants, PrefillGroup group) {
    const int rows = grants[0].rows;
    if (group.rows != grouped_prefill_max_rows || (rows != 256 && rows != 512) ||
        group.grants % max_gdn_prefill_segments != 0)
        return false;
    return std::all_of(grants + 1, grants + group.grants,
                       [rows](const PrefillGrant& g) { return g.rows == rows; });
}

void prefill_partial_gdn(const Chunk& chunk, const GdnLayer& layer, int bank,
                         const PrefillGrant* grants, int count, bool grouped) {
    const auto& act = chunk.work.activation;
    const auto& d = chunk.work.dims;
    if (grouped) {
        for (int i = 0, off = 0; i < count;
             off += max_gdn_prefill_segments * grants[i].rows, i += max_gdn_prefill_segments)
            prefill_group_gdn(chunk, layer, bank, {grants + i, max_gdn_prefill_segments}, off);
        return;
    }
    const auto recur_one = [&](const PrefillGrant& g, int off) {
        const GdnPrefillCheckpoints cp(g, bank);
        gdn_recur(segment(chunk, g, off), layer, g.request->states[bank], bank,
                  gdn_act_at(act, d, off), cp.view());
    };
    for (int i = 0, row = 0; i < count;) {
        const auto& first = grants[i];
        int run = 1;
        while (i + run < count && grants[i + run].request == first.request &&
               (grants[i + run].media == nullptr) && grants[i + run].rows == first.rows &&
               grants[i + run].position == first.position + (run * first.rows))
            ++run;
        const int rows = run * first.rows;
        if (is_local_gdn(d) && count == 4 && run == 4 && rows == grouped_prefill_max_rows &&
            first.rows == batch_prefill_tile_rows && (first.media == nullptr) &&
            first.position % batch_prefill_tile_rows == 0) {
            const bool first_tile = bank == 0 && first.position == 0;
            if (first_tile)
                recur_one(first, row);
            const int start = first_tile ? 1 : 0;
            const int off = row + (start * batch_prefill_tile_rows);
            auto comb = grants[i + start];
            comb.rows = rows - (start * batch_prefill_tile_rows);
            recur_one(comb, off);
            row += rows;
        } else {
            for (int k = 0; k < run; ++k) {
                recur_one(grants[i + k], row);
                row += grants[i + k].rows;
            }
        }
        i += run;
    }
}

void prefill_serial_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                        std::span<const PrefillGrant> grants, int serial_cap, bool causal,
                        bool postgate) {
    const int n = static_cast<int>(grants.size());
    const auto sc = serial_gqa_scratch(chunk.work, serial_cap);
    if (causal ? prefill_causal_group_gqa(chunk, layer, bank, grants.data(), n, sc, postgate)
               : prefill_grouped_partial_gqa(chunk, layer, bank, grants.data(), n, sc, postgate))
        return;
    if (!causal && n == 2 && (chunk.long_staging.scratch.keys == nullptr) &&
        grants[0].request != grants[1].request && (grants[0].media == nullptr) &&
        (grants[1].media == nullptr) &&
        grants[0].request->caches[bank].kv_heads == gqa_rank_geometry.kv_heads &&
        grants[0].position >= staged_serial_min_position &&
        grants[1].position >= staged_serial_min_position) {
        const PagedPrefillSequence seqs[]{
            append_seq(chunk, layer, bank, grants[0], 0),
            append_seq(chunk, layer, bank, grants[1], grants[0].rows),
        };
        const auto packed = try_pair_raw_paged_prefill(seqs, chunk.stream);
        if (packed)
            check(*packed, "Read grouped raw prefill MXFP8 attention");
        int off = 0;
        finish_gqa_group(chunk, grants.data(), seqs, 2, off, sc, packed.has_value(), postgate);
        return;
    }
    for (int l = 0, off = 0; l < n; off += grants[l++].rows) {
        const auto& g = grants[l];
        gqa_attention(segment(chunk, g, off), layer, g.request->caches[bank], g.request->pages, sc,
                      postgate);
    }
}

void prefill_group_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                       std::span<const PrefillGrant> grants, bool staged_batch = false) {
    const int n = static_cast<int>(grants.size());
    std::array<PagedPrefillSequence, staged_prefill_batch_size> seqs;
    for (int l = 0, row = 0; l < n; row += grants[l++].rows)
        seqs[l] = append_seq(chunk, layer, bank, grants[l], row);
    const auto sc = gqa_scratch(chunk.work);
    if (!staged_batch) {
        if (const auto st = try_batched_paged_prefill(seqs.data(), n, chunk.stream)) {
            check(*st, "Read batched causal prefill MXFP8 attention");
            return;
        }
    }
    const int vis = grants[0].position + batch_prefill_tile_rows;
    for (int l = 0, row = 0; l < n;) {
        const int left = n - l;
        int w = 1;
        if (left == 4 && vis <= 32768)
            w = 4;
        else if (left >= 2 && vis <= 65536)
            w = 2;
        const bool ok = staged_batch && read_staged_group(chunk, seqs.data() + l, w, sc);
        finish_gqa_group(chunk, grants.data() + l, seqs.data() + l, w, row, sc, ok, false);
        l += w;
    }
}

std::optional<PrefillPartners> mixed_prefill_partners(const PrefillGrant* grants, int count) {
    if (count < 2 || count > staged_prefill_batch_size)
        return std::nullopt;
    PrefillPartners p;
    for (int l = 0; l < count; ++l) {
        if (grants[l].rows != batch_prefill_tile_rows)
            return std::nullopt;
        for (int q = 0; q < l; ++q)
            if (grants[q].request == grants[l].request)
                return std::nullopt;
        p[l] = l;
    }
    bool paired = false;
    for (int l = 0; l < count; ++l) {
        const int pos = grants[l].position;
        if ((grants[l].media != nullptr) || p[l] != l || pos <= staged_prefill_batch_max_position ||
            pos > 65536 - batch_prefill_tile_rows || pos % batch_prefill_tile_rows != 0)
            continue;
        for (int n = l + 1; n < count; ++n) {
            if ((grants[n].media != nullptr) || p[n] != n || grants[n].position != pos)
                continue;
            p[l] = n;
            p[n] = l;
            paired = true;
            break;
        }
    }
    return paired ? std::optional{p} : std::nullopt;
}

void prefill_mixed_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                       const PrefillGrant* grants, int count, const PrefillPartners& partners) {
    const auto sc = gqa_scratch(chunk.work);
    const auto read = [&](int l, const PagedPrefillSequence& seq) {
        gqa_read(segment(chunk, grants[l], l * batch_prefill_tile_rows), seq.cache, seq.pages, sc);
    };
    for (int l = 0; l < count; ++l) {
        const int o = partners[l];
        if (o < l)
            continue;
        const auto first = append_seq(chunk, layer, bank, grants[l], l * batch_prefill_tile_rows);
        if (o == l) {
            const bool lng = (grants[l].media == nullptr) &&
                             chunk.rows == grouped_prefill_max_rows &&
                             first.position >= staged_serial_min_position;
            if (!lng || !read_staged_group(chunk, &first, 1, sc))
                read(l, first);
            continue;
        }
        const PagedPrefillSequence pair[]{
            first,
            append_seq(chunk, layer, bank, grants[o], o * batch_prefill_tile_rows),
        };
        if (!read_staged_group(chunk, pair, 2, sc)) {
            read(l, pair[0]);
            read(o, pair[1]);
        }
    }
}

bool can_batch_staged_gqa(const PrefillGrant* grants, int count) {
    if (count != staged_prefill_batch_size && count != 2)
        return false;
    const int pos = grants[0].position;
    const int lo =
        count == 2 ? staged_prefill_batch_max_position + 1 : staged_prefill_batch_min_position;
    const int hi =
        count == 2 ? 65536 - batch_prefill_tile_rows : staged_prefill_batch_long_max_position;
    return pos >= lo && pos <= hi && pos % batch_prefill_tile_rows == 0 &&
           std::all_of(grants, grants + count, [pos](const PrefillGrant& g) {
               return !g.media && g.position == pos && g.rows == batch_prefill_tile_rows;
           });
}
}

PrefillDims PrefillDims::from_layers(const std::array<Layer, layer_count>& layers) {
    PrefillDims d;
    for (const auto& l : layers) {
        if (l.gqa.q_gate.rows != 0) {
            d.q_gate_width = l.gqa.q_gate.rows;
            d.kv_width = l.gqa.key.rows;
            d.q_width = l.gqa.output.columns;
        } else if (l.gdn.qkv.rows != 0) {
            d.gdn_qkv_width = l.gdn.qkv.rows;
            d.gdn_value_width = l.gdn.z.rows;
            d.gdn_heads = l.gdn.b.rows;
        }
        if (l.mlp_gate.rows != 0)
            d.intermediate = l.mlp_gate.rows;
    }
    const bool loc = d.gdn_heads == GdnLocal::value_heads;
    if (d.q_gate_width != 2 * d.q_width || d.q_width <= 0 || !gqa_geometry_valid(gqa_geometry(d)) ||
        (d.gdn_heads != text_gdn_value_heads && !loc) ||
        d.gdn_qkv_width != (loc ? GdnLocal::qkv_width : text_gdn_qkv_width) ||
        d.gdn_value_width != (loc ? GdnLocal::value_width : text_gdn_value_width) ||
        d.intermediate <= 0 || d.intermediate % text_fp8_group_size != 0)
        throw std::logic_error("Inconsistent decoder prefill weight layout");
    return d;
}

TileBuffers::TileBuffers(ScratchLayout& l, int r, const PrefillDims& d)
    : dims(d), hidden(take_rows(l, r, hidden_size)), normalized(take_rows(l, r, hidden_size)),
      residual(take_rows(l, r, hidden_size)), projected_attention(take_rows(l, r, hidden_size)),
      attention(take_rows(l, r, attention_width(d))), mlp_gate(take_rows<32>(l, r, d.intermediate)),
      mlp_up(take_rows(l, r, d.intermediate)), q_gate(take_rows(l, r, d.q_gate_width)),
      keys(take_rows(l, r, d.kv_width)), values(take_rows(l, r, d.kv_width)),
      rope_queries(take_rows(l, r, d.q_width)), rope_keys(take_rows(l, r, d.kv_width)),
      gdn_qkv(take_rows(l, r, d.gdn_qkv_width)), gdn_z(take_rows(l, r, d.gdn_value_width)),
      gdn_b(take_rows(l, r, d.gdn_heads)), gdn_a(take_rows(l, r, d.gdn_heads)),
      gdn_scratch(take<Bf16>(l, gdn_workspace_bytes(d, r) / sizeof(Bf16))),
      activation{
          take<std::uint8_t>(l, static_cast<std::size_t>(r) * d.intermediate),
          take<float>(l, static_cast<std::size_t>(r) * text_fp8_group_count(d.intermediate)),
      } {
}

bool wants_resident_gqa_staging(int cached, int pos, int rows, bool allow_short_tail) {
    if (cached < staged_resident_min_position || pos < staged_resident_min_position || rows < 1 ||
        pos > text_attention_max_tokens - rows)
        return false;
    return rows >= staged_resident_min_rows ||
           (allow_short_tail && pos + rows > staged_serial_min_position);
}

PrefillGqaStaging select_gqa_staging(const PrefillWorkspace& target, const PrefillWorkspace* peer) {
    auto sc = target.staging;
    bool res = target.resident_staging && target.staging.keys != nullptr;
    if (peer != nullptr) {
        if (peer->staging.keys == nullptr)
            return {};
        sc.key_bytes = std::min(sc.key_bytes, peer->staging.key_bytes);
        sc.value_bytes = std::min(sc.value_bytes, peer->staging.value_bytes);
        res = res && peer->resident_staging;
    }
    return {sc, res};
}

PrefillGroupPlan plan_group(const PrefillGrant* grants, PrefillGroup g, PrefillAttentionMode mode) {
    PrefillGroupPlan p;
    p.native = mode == PrefillAttentionMode::native;
    p.causal = mode == PrefillAttentionMode::causal_segments;
    p.full_causal = p.causal && g.rows == grouped_prefill_max_rows;
    p.serial_attention = p.native || p.causal || mode == PrefillAttentionMode::serial_segments;
    p.wide_partial =
        mode == PrefillAttentionMode::serial_segments && is_full_partial_prefill_group(grants, g);
    p.staged_group = !p.serial_attention && can_batch_staged_gqa(grants, g.grants);
    p.partners = !p.serial_attention && !p.staged_group ? mixed_prefill_partners(grants, g.grants)
                                                        : std::nullopt;
    p.packed_preparation = mode == PrefillAttentionMode::full_group || p.wide_partial;
    return p;
}

void run_group_gqa(const Chunk& chunk, const GqaLayer& layer, int bank, const PrefillGrant* grants,
                   int count, const PrefillGroupPlan& plan, int serial_cap) {
    const std::span gs(grants, static_cast<std::size_t>(count));
    if (plan.native)
        gqa_attention(segment(chunk, grants[0], 0), layer, grants[0].request->caches[bank],
                      grants[0].request->pages, gqa_scratch(chunk.work));
    else if (plan.serial_attention)
        prefill_serial_gqa(chunk, layer, bank, gs, serial_cap, plan.causal,
                           !plan.wide_partial && !plan.full_causal);
    else if (plan.staged_group)
        prefill_group_gqa(chunk, layer, bank, gs, true);
    else if (plan.partners)
        prefill_mixed_gqa(chunk, layer, bank, grants, count, *plan.partners);
    else
        prefill_group_gqa(chunk, layer, bank, gs);
}

void project_group_gqa(const Chunk& chunk, const GqaLayer& layer, const PrefillGrant* grants,
                       int count, const PrefillGroupPlan& plan, bool scaled_out) {
    const auto& w = chunk.work;
    if (plan.packed_preparation || plan.full_causal) {
        if (const auto st =
                try_prefill_gqa_postgate_quantize(chunk.rows, w.q_gate, w.attention, w.activation,
                                                  chunk.stream, gqa_geometry(w.dims))) {
            check(*st, "Gate and quantize prefill GQA");
            project_scaled(chunk, layer.output, {w.activation.values, w.activation.scales},
                           w.projected_attention, scaled_out);
            return;
        }
    }
    if (plan.wide_partial) {
        for (int i = 0, row = 0; i < count; row += grants[i++].rows)
            gqa_gate(segment(chunk, grants[i], row));
    } else if (!plan.serial_attention || plan.full_causal) {
        gqa_gate(chunk);
    }
    project_scaled(chunk, layer.output, chunk.quantize(w.attention, w.dims.q_width),
                   w.projected_attention, scaled_out);
}

void run_group_gdn(const Chunk& chunk, const GdnLayer& layer, int bank, const PrefillGrant* grants,
                   int count, const PrefillGroupPlan& plan, bool scaled_out) {
    if (plan.native) {
        auto seg = chunk;
        seg.position = grants[0].position;
        const GdnPrefillCheckpoints cap(grants[0], bank);
        gdn_recur(seg, layer, grants[0].request->states[bank], bank, seg.activation, cap.view());
        seg.project(layer.output, {seg.activation.values, seg.activation.scales},
                    seg.work.projected_attention);
        return;
    }
    if (plan.serial_attention)
        prefill_partial_gdn(chunk, layer, bank, grants, count, plan.wide_partial);
    else
        prefill_group_gdn(chunk, layer, bank, {grants, static_cast<std::size_t>(count)}, 0);
    project_scaled(chunk, layer.output, {chunk.activation.values, chunk.activation.scales},
                   chunk.work.projected_attention, scaled_out);
}

void Chunk::seed_draft(MtpDraftRequest& draft, const int* shifted_tokens, int seed_rows,
                       const Bf16* final_norm, bool wmma, const MediaPrefill* media) const {
    if (work.dims.intermediate < 2 * hidden_size || attention_width(work.dims) < hidden_size ||
        work.dims.kv_width < text_gqa_kv_width)
        throw std::logic_error("Prefill tile buffers too narrow for MTP draft seeding");
    const PrefillProjections p{activation, seed_rows, stream, false, false, wmma};
    draft.seed_prefill(position, shifted_tokens, work.hidden, work.residual, final_norm, p,
                       {
                           work.normalized,
                           work.projected_attention,
                           work.mlp_gate,
                           work.attention,
                           work.keys,
                           work.values,
                           work.rope_keys,
                       },
                       media);
}

void Chunk::gdn_input(const GdnLayer& layer) const {
    const auto& d = work.dims;
    project_or_packed(*this, {activation.values, activation.scales},
                      {{layer.qkv, work.gdn_qkv}, {layer.z, work.gdn_z}});
    if (layer.b.rows == d.gdn_heads && layer.a.rows == d.gdn_heads &&
        layer.b.columns == hidden_size && layer.a.columns == hidden_size) {
        const auto sc = static_cast<std::size_t>(rows) * d.intermediate * sizeof(Bf16);
        const auto sm100 = is_local_gdn(d) ? try_prefill_bf16_gdn_gates_sm100_local
                                           : try_prefill_bf16_gdn_gates_sm100;
        const auto generic =
            is_local_gdn(d) ? try_prefill_bf16_gdn_gates_local : try_prefill_bf16_gdn_gates;
        auto st = sm100(layer.b.values, layer.a.values, work.normalized, rows, work.gdn_b,
                        work.gdn_a, work.mlp_gate, sc, stream);
        if (!st)
            st = generic(layer.b.values, layer.a.values, work.normalized, rows, work.gdn_b,
                         work.gdn_a, stream);
        if (st) {
            check(*st, "Project BF16 prefill GDN gates");
            return;
        }
    }
    project(layer.b, work.normalized, work.gdn_b);
    project(layer.a, work.normalized, work.gdn_a);
}

void Chunk::gqa_input(const GqaLayer& layer, bool reuse_all) const {
    const TextFp8ActivationView in{activation.values, activation.scales};
    if (reuse_all || cached_gqa_tokens >= position + rows) {
        project(layer.q_gate, in, work.q_gate);
        return;
    }
    project_or_packed(
        *this, in,
        {{layer.q_gate, work.q_gate}, {layer.key, work.keys}, {layer.value, work.values}});
}

void Chunk::mlp(const Layer& layer) const {
    const TextFp8ActivationView in{activation.values, activation.scales};
    project_or_packed(*this, in, {{layer.mlp_gate, work.mlp_gate}, {layer.mlp_up, work.mlp_up}});
    check(tensor_core_prefill_swiglu_quantize(work.mlp_gate, work.mlp_up, work.dims.intermediate,
                                              rows, activation, stream),
          "Apply and quantize prefill SwiGLU");
    project_scaled(*this, layer.mlp_down, in, work.hidden,
                   rows == 1024 || (grouped_projection && rows == grouped_prefill_max_rows));
}

void Chunk::normalize(const Bf16* branch, Bf16* res, const Bf16* w, bool full_group) const {
    check(tensor_core_prefill_rms_quantize(branch, res, w, hidden_size, rows, work.normalized,
                                           activation, stream, full_group),
          "Normalize and quantize prefill residual");
}

void Chunk::normalize_tp(const Bf16* branch, Bf16* res, const Bf16* w, bool full_group,
                         bool save_norm) const {
    if (rows == grouped_prefill_max_rows) {
        if (const auto st = try_prefill_rms_quantize_vector(
                branch, res, w, save_norm ? work.normalized : nullptr, activation, stream)) {
            check(*st, "Normalize and quantize TP prefill residual");
            return;
        }
    }
    normalize(branch, res, w, full_group);
}

void gather_embeddings(const Bf16* emb, const int* tokens, int rows, Bf16* res,
                       cudaStream_t stream) {
    for (int off = 0; off < rows; off += text_embedding_max_rows) {
        const int n = std::min(text_embedding_max_rows, rows - off);
        check(text_embedding_rows(emb, vocab_size, hidden_size, tokens + off, n,
                                  res + (static_cast<std::ptrdiff_t>(off) * hidden_size), stream),
              "Gather prefill embeddings");
    }
}

void stage_prefill_row(const Request& req, const TileBuffers& work, int row, cudaStream_t stream) {
    const int off = row * hidden_size;
    constexpr auto bytes = hidden_size * sizeof(Bf16);
    copy_cuda_async(req.work.hidden, work.hidden + off, bytes, cudaMemcpyDeviceToDevice, stream,
                    "Stage prefill hidden");
    copy_cuda_async(req.work.residual, work.residual + off, bytes, cudaMemcpyDeviceToDevice, stream,
                    "Stage prefill residual");
}

PrefillCheckpoints prefill_checkpoints(const PrefillGrant& grant) {
    auto p = grant.checkpoints;
    while (p.size != 0 && p.data[0].end <= grant.position) {
        ++p.data;
        --p.size;
    }
    while (p.size != 0 && p.data[p.size - 1].end > grant.position + grant.rows)
        --p.size;
    return p;
}

void seed_ranked_prefill_draft(const std::array<const DecoderModel*, 2>& models,
                               const std::array<const PrefillGrant*, 2>& grants,
                               const std::array<const Chunk*, 2>& chunks, int offset,
                               TensorParallel& group) {
    const auto& grant = *grants[0];
    if ((grant.draft == nullptr) || grant.prompt_remaining <= 1)
        return;
    const int rows = std::min(grant.rows, grant.prompt_remaining - 1);
    const Bf16* hid[2];
    const Bf16* res[2];
    const Bf16* norm[2];
    PrefillProjections projs[2];
    MtpPrefillBuffers bufs[2];
    const bool wmma = grant.position + grant.prompt_remaining >= wmma_seed_min_prompt_tokens;
    const auto rbytes = static_cast<std::size_t>(rows) * hidden_size * sizeof(Bf16);
    const auto cbytes = static_cast<std::size_t>(std::min(rows, prefill_chunk_rows)) * 2 *
                        hidden_size * sizeof(Bf16);
    const auto hoff = static_cast<std::ptrdiff_t>(offset) * hidden_size;
    for (int r = 0; r < 2; ++r) {
        const auto& w = chunks[r]->work;
        const auto sc = gqa_scratch(w);
        if (sc.key_bytes < 2 * rbytes || sc.value_bytes < cbytes)
            throw std::logic_error("Prefill tile buffers too narrow for TP draft seeding");
        hid[r] = w.hidden + hoff;
        res[r] = w.residual + hoff;
        norm[r] = models[r]->final_norm;
        projs[r] = {chunks[r]->activation, rows, chunks[r]->stream, false, false, wmma};
        bufs[r] = {
            w.normalized, w.projected_attention, w.gdn_qkv, w.mlp_gate, w.keys,
            w.values,     w.rope_keys,
        };
    }
    MtpDraftRequest::seed_prefill_tp(*grant.draft, *grants[1]->draft, grant.position,
                                     grant.tokens + 1, hid, res, norm, projs, bufs, group);
}

void seed_scalar_prefill_draft_tp(const DecoderModel& model, const DecoderModel& peer,
                                  const PrefillGrant& g, const PrefillGrant& pg, cudaStream_t s,
                                  cudaStream_t ps, TensorParallel& group) {
    if ((g.draft == nullptr) || g.prompt_remaining <= 1 ||
        (g.position < g.draft->prefix && g.position < pg.draft->prefix))
        return;
    model.normalize_final(g.request->work, s);
    {
        const DeviceScope scope(peer.device);
        peer.normalize_final(pg.request->work, ps);
    }
    MtpDraftRequest::seed_tp({g.draft, g.position, g.tokens[1], g.request->work.normalized},
                             {pg.draft, pg.position, pg.tokens[1], pg.request->work.normalized},
                             group, s, ps);
}

void capture_prefill_checkpoints(const PrefillGrant& grant, const TileBuffers* work, int offset,
                                 cudaStream_t stream) {
    const auto pts = prefill_checkpoints(grant);
    for (int i = 0; i < pts.size; ++i) {
        const auto& pt = pts.data[i];
        if (work != nullptr) {
            const int row = (offset + pt.end - grant.position - 1) * hidden_size;
            pt.snapshot->capture_row(work->hidden + row, work->residual + row, stream);
        } else {
            pt.snapshot->capture_state(grant.request->states.front(), stream);
            pt.snapshot->capture_row(grant.request->work.hidden, grant.request->work.residual,
                                     stream);
        }
    }
}

void capture_prefill_scores(const DecoderModel& model, const PrefillGrant& grant,
                            const TileBuffers* bufs, int offset, cudaStream_t stream) {
    if (grant.scores == nullptr)
        return;
    const auto& cap = *grant.scores;
    const int first = std::max(0, cap.start - grant.position);
    const int end = cap.score_end(grant.position, grant.rows) - grant.position;
    for (int s = first; s < end; s += decoder_batch_max_lanes) {
        const int n = std::min(end - s, decoder_batch_max_lanes);
        for (int i = 0; i < n; ++i) {
            auto w = grant.request->work;
            if (bufs != nullptr) {
                const auto roff = static_cast<std::ptrdiff_t>(offset + s + i) * hidden_size;
                w.hidden = bufs->hidden + roff;
                w.residual = bufs->residual + roff;
            }
            cap.enqueue(model, w, grant.position + s + i, stream, i);
        }
        cap.collect(n, stream);
    }
}
}

namespace sglang::decoder {

std::size_t prefill_workspace_bytes(int rows) {
    prefill_detail::ScratchLayout layout;
    const prefill_detail::TileBuffers buffers(layout, rows);
    return layout.bytes;
}

TextFp8ActivationView PrefillProjections::quantize(const Bf16* input, int width) const {
    check(text_quantize_fp8_rows(input, width, rows, activation, stream),
          "Quantize prefill projection input");
    return {activation.values, activation.scales};
}

void PrefillProjections::project(Fp8Weight w, TextFp8ActivationView in, Bf16* out) const {
    if (tensor_core_fp8) {
        if (const auto st =
                try_text_fp8_gemm_sm100(w.values, w.scales, in, rows, w.rows, w.columns, out,
                                        stream, rows > prefill_chunk_rows, grouped_projection)) {
            check(*st, "Run tensor-core prefill FP8 projection");
            return;
        }
    }
    check(text_fp8_gemv_rows(w.values, w.scales, in, w.rows, w.columns, rows, out, stream),
          "Run exact prefill FP8 projection");
}

void PrefillProjections::project(Bf16Weight w, const Bf16* in, Bf16* out) const {
    check(text_bf16_gemv_rows(w.values, in, w.rows, w.columns, rows, out, stream),
          "Run exact prefill BF16 projection");
}

void PrefillProjections::project_seed_fc(Bf16Weight w, const Bf16* in, Bf16* out) const {
    if (!wmma_draft_seed) {
        project(w, in, out);
        return;
    }
    check(text_bf16_seed_fc(w.values, in, w.rows, w.columns, rows, out, stream),
          "Run MTP prefill seed FC");
}
}
