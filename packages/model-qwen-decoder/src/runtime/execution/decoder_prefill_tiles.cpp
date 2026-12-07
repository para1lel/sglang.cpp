#include "sglang/runtime/execution/decoder_prefill_tiles.h"

#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_mtp.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/prefill_fp8.h"
#include "sglang/text/gdn_local.h"
#include "sglang/text/prefill_attn_sm100.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sglang::decoder::prefill_detail {
namespace {

template <typename T, std::size_t align = 16> T* take(ScratchLayout& layout, std::size_t count) {
    const auto off = (layout.bytes + align - 1) / align * align;
    layout.bytes = off + (count * sizeof(T));
    return layout.data ? reinterpret_cast<T*>(layout.data + off) : nullptr;
}

PagedPrefillSequence append_seq(const Chunk& chunk, const GqaLayer& layer, int bank,
                                const PrefillGrant& grant, int row) {
    const auto seg = prefill_attention_segment(chunk, grant, row);
    const auto cache = grant.request->caches[bank];
    const auto pages = grant.request->pages;
    seg.gqa_append(layer, cache, pages);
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
    const auto staging = chunk.work.gqa_scratch();
    int off = 0;
    int first = 0;
    for (; first + w <= count; first += w) {
        std::array<PagedPrefillSequence, w> seqs;
        int end = off;
        for (int l = 0; l < w; ++l) {
            seqs[l] = append_seq(chunk, layer, bank, grants[first + l], end);
            end += grants[first + l].rows;
        }
        auto sub = launch_partial_staged_tmem_prefill(seqs.data(), w, chunk.stream, staging);
        if (!sub && ordered)
            sub = try_batched_partial_paged_prefill(seqs.data(), w, chunk.stream);
        if (sub)
            check(*sub, "Read grouped ordered partial prefill attention");
        for (int l = 0; l < w; ++l) {
            const auto& g = grants[first + l];
            const auto seg = prefill_attention_segment(chunk, g, off);
            if (!sub)
                seg.gqa_read(seqs[l].cache, seqs[l].pages, scratch);
            if (postgate)
                seg.gqa_gate();
            off += g.rows;
        }
    }
    for (; first < count; ++first) {
        const auto& g = grants[first];
        prefill_attention_segment(chunk, g, off)
            .gqa_attention(layer, g.request->caches[bank], g.request->pages, scratch, postgate);
        off += g.rows;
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
    const auto seg = prefill_attention_segment(chunk, combined, 0);
    seg.gqa_append(layer, cache, pages);
    const PagedPrefillSequence seq{
        cache, pages, first.position, rows, chunk.work.rope_queries, chunk.work.attention,
    };
    const auto sub =
        res ? try_resident_staged_paged_prefill(seq, chunk.stream, chunk.long_staging.scratch)
            : launch_causal_group_staged_tmem_prefill(seq, chunk.stream, chunk.work.gqa_scratch());
    if (sub) {
        check(*sub, "Read staged single-request causal prefill group");
    } else {
        for (int l = 0, off = 0; l < count; off += grants[l++].rows) {
            const auto& g = grants[l];
            const auto t = prefill_attention_segment(chunk, g, off);
            check(tensor_core_multirow_prefill_gqa(cache, pages, g.position, g.rows,
                                                   t.work.rope_queries, t.work.attention,
                                                   chunk.stream, scratch),
                  "Read causal prefill MXFP8 attention");
        }
    }
    if (postgate)
        seg.gqa_gate();
    return true;
}

PairedPrefillScratch serial_gqa_scratch(const TileBuffers& buf, int serial_cap) {
    ScratchLayout lay{reinterpret_cast<std::byte*>(buf.hidden)};
    const auto sz = TileBuffers(lay, serial_cap, buf.dims).gqa_scratch();
    auto sc = buf.gqa_scratch();
    sc.key_bytes = sz.key_bytes;
    sc.value_bytes = sz.value_bytes;
    return sc;
}

void prefill_raw_pair(const Chunk& chunk, const GqaLayer& layer, int bank,
                      const PrefillGrant* grants, PairedPrefillScratch scratch, bool postgate) {
    const PagedPrefillSequence seqs[]{
        append_seq(chunk, layer, bank, grants[0], 0),
        append_seq(chunk, layer, bank, grants[1], grants[0].rows),
    };
    const auto packed = try_pair_raw_paged_prefill(seqs, chunk.stream);
    if (packed)
        check(*packed, "Read grouped raw prefill MXFP8 attention");
    for (int l = 0, off = 0; l < 2; off += grants[l++].rows) {
        const auto seg = prefill_attention_segment(chunk, grants[l], off);
        if (!packed)
            seg.gqa_read(seqs[l].cache, seqs[l].pages, scratch);
        if (postgate)
            seg.gqa_gate();
    }
}

TextFp8Activation gdn_act_at(TextFp8Activation base, const PrefillDims& dims, int row) {
    return {
        base.values + (static_cast<std::size_t>(row) * dims.gdn_value_width),
        base.scales + (static_cast<std::size_t>(row) * dims.gdn_heads),
    };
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
    d.validate();
    return d;
}

void PrefillDims::validate() const {
    const bool loc = gdn_heads == GdnLocal::value_heads;
    if (q_gate_width != 2 * q_width || q_width <= 0 ||
        !gqa_geometry_valid(GqaGeometry{q_width / mxfp8_head_dim, kv_width / mxfp8_head_dim}) ||
        (gdn_heads != text_gdn_value_heads && !loc) ||
        gdn_qkv_width != (loc ? GdnLocal::qkv_width : text_gdn_qkv_width) ||
        gdn_value_width != (loc ? GdnLocal::value_width : text_gdn_value_width) ||
        intermediate <= 0 || intermediate % text_fp8_group_size != 0)
        throw std::logic_error("Inconsistent decoder prefill weight layout");
}

int PrefillDims::attention_width() const {
    return std::max(gdn_value_width, q_width);
}
bool PrefillDims::is_local_gdn() const {
    return gdn_heads == GdnLocal::value_heads;
}
GqaGeometry PrefillDims::gqa_geometry() const {
    return {q_width / mxfp8_head_dim, kv_width / mxfp8_head_dim};
}
std::size_t PrefillDims::gdn_workspace_bytes(int rows) const {
    return is_local_gdn() ? text_gdn_local_workspace_bytes(rows) : text_gdn_workspace_bytes(rows);
}

TileBuffers::TileBuffers(ScratchLayout& l, int r, const PrefillDims& d)
    : dims(d), hidden(take<Bf16>(l, static_cast<std::size_t>(r) * hidden_size)),
      normalized(take<Bf16>(l, static_cast<std::size_t>(r) * hidden_size)),
      residual(take<Bf16>(l, static_cast<std::size_t>(r) * hidden_size)),
      projected_attention(take<Bf16>(l, static_cast<std::size_t>(r) * hidden_size)),
      attention(take<Bf16>(l, static_cast<std::size_t>(r) * d.attention_width())),
      mlp_gate(take<Bf16, 32>(l, static_cast<std::size_t>(r) * d.intermediate)),
      mlp_up(take<Bf16>(l, static_cast<std::size_t>(r) * d.intermediate)),
      q_gate(take<Bf16>(l, static_cast<std::size_t>(r) * d.q_gate_width)),
      keys(take<Bf16>(l, static_cast<std::size_t>(r) * d.kv_width)),
      values(take<Bf16>(l, static_cast<std::size_t>(r) * d.kv_width)),
      rope_queries(take<Bf16>(l, static_cast<std::size_t>(r) * d.q_width)),
      rope_keys(take<Bf16>(l, static_cast<std::size_t>(r) * d.kv_width)),
      gdn_qkv(take<Bf16>(l, static_cast<std::size_t>(r) * d.gdn_qkv_width)),
      gdn_z(take<Bf16>(l, static_cast<std::size_t>(r) * d.gdn_value_width)),
      gdn_b(take<Bf16>(l, static_cast<std::size_t>(r) * d.gdn_heads)),
      gdn_a(take<Bf16>(l, static_cast<std::size_t>(r) * d.gdn_heads)),
      gdn_scratch(take<Bf16>(l, d.gdn_workspace_bytes(r) / sizeof(Bf16))),
      activation{
          take<std::uint8_t>(l, static_cast<std::size_t>(r) * d.intermediate),
          take<float>(l, static_cast<std::size_t>(r) * text_fp8_group_count(d.intermediate)),
      } {
}

PairedPrefillScratch TileBuffers::gqa_scratch() const {
    return {
        reinterpret_cast<std::byte*>(mlp_gate),
        reinterpret_cast<std::uintptr_t>(q_gate) - reinterpret_cast<std::uintptr_t>(mlp_gate),
        reinterpret_cast<std::byte*>(gdn_qkv),
        reinterpret_cast<std::uintptr_t>(activation.values) -
            reinterpret_cast<std::uintptr_t>(gdn_qkv),
    };
}

TileBuffers TileBuffers::attention_segment(int offset) const {
    const auto row = static_cast<std::ptrdiff_t>(offset);
    auto s = *this;
    s.attention += row * dims.attention_width();
    s.q_gate += row * dims.q_gate_width;
    s.keys += row * dims.kv_width;
    s.values += row * dims.kv_width;
    s.rope_queries += row * dims.q_width;
    s.rope_keys += row * dims.kv_width;
    s.gdn_qkv += row * dims.gdn_qkv_width;
    s.gdn_z += row * dims.gdn_value_width;
    s.gdn_b += row * dims.gdn_heads;
    s.gdn_a += row * dims.gdn_heads;
    return s;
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
    bool res = target.resident_gqa_staging();
    if (peer != nullptr) {
        if (peer->staging.keys == nullptr)
            return {};
        sc.key_bytes = std::min(sc.key_bytes, peer->staging.key_bytes);
        sc.value_bytes = std::min(sc.value_bytes, peer->staging.value_bytes);
        res = res && peer->resident_gqa_staging();
    }
    return {sc, res};
}

Chunk::Chunk(PrefillProjections p, const TileBuffers& buf, int pos, const MropePosition* mr,
             int cached, PrefillGqaStaging st)
    : PrefillProjections(p), work(buf), position(pos), mrope(mr), cached_gqa_tokens(cached),
      long_staging(st) {
}

bool Chunk::project_packed(TextFp8ActivationView input,
                           std::initializer_list<PrefillFp8Projection> projs) const {
    const auto st =
        try_prefill_fp8_packed_sm100(input, rows, hidden_size, projs, stream, grouped_projection);
    if (!st)
        return false;
    check(*st, "Run packed FP8 prefill projections");
    return true;
}

void Chunk::seed_draft(MtpDraftRequest& draft, const int* shifted_tokens, int seed_rows,
                       const Bf16* final_norm, bool wmma, const MediaPrefill* media) const {
    if (work.dims.intermediate < 2 * hidden_size || work.dims.attention_width() < hidden_size ||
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
    const TextFp8ActivationView in{activation.values, activation.scales};
    if (!project_packed(in, {
                                {layer.qkv.values, layer.qkv.scales, work.gdn_qkv, layer.qkv.rows},
                                {layer.z.values, layer.z.scales, work.gdn_z, layer.z.rows},
                            })) {
        project(layer.qkv, in, work.gdn_qkv);
        project(layer.z, in, work.gdn_z);
    }
    if (layer.b.rows == d.gdn_heads && layer.a.rows == d.gdn_heads &&
        layer.b.columns == hidden_size && layer.a.columns == hidden_size) {
        const auto sc = static_cast<std::size_t>(rows) * d.intermediate * sizeof(Bf16);
        auto st = d.is_local_gdn()
                      ? try_prefill_bf16_gdn_gates_sm100_local(
                            layer.b.values, layer.a.values, work.normalized, rows, work.gdn_b,
                            work.gdn_a, work.mlp_gate, sc, stream)
                      : try_prefill_bf16_gdn_gates_sm100(layer.b.values, layer.a.values,
                                                         work.normalized, rows, work.gdn_b,
                                                         work.gdn_a, work.mlp_gate, sc, stream);
        if (!st)
            st = d.is_local_gdn()
                     ? try_prefill_bf16_gdn_gates_local(layer.b.values, layer.a.values,
                                                        work.normalized, rows, work.gdn_b,
                                                        work.gdn_a, stream)
                     : try_prefill_bf16_gdn_gates(layer.b.values, layer.a.values, work.normalized,
                                                  rows, work.gdn_b, work.gdn_a, stream);
        if (st) {
            check(*st, "Project BF16 prefill GDN gates");
            return;
        }
    }
    project(layer.b, work.normalized, work.gdn_b);
    project(layer.a, work.normalized, work.gdn_a);
}

void Chunk::gdn_recur(const GdnLayer& layer, TextGdnState state, int bank, TextFp8Activation q,
                      TextGdnPrefillCheckpoints cp) const {
    const auto& d = work.dims;
    if (static_cast<std::size_t>(d.kv_width) * sizeof(Bf16) <
        static_cast<std::size_t>(d.gdn_heads) * sizeof(float2))
        throw std::logic_error("Prefill key buffer too narrow for GDN gates");
    auto* gates = reinterpret_cast<float2*>(work.keys);
    auto* sc = (position != 0 || bank != 0) ? work.mlp_gate : nullptr;
    const auto sc_bytes = static_cast<std::size_t>(rows) * d.intermediate * sizeof(Bf16);
    const auto fn = d.is_local_gdn() ? tensor_core_prefill_gdn_local : tensor_core_prefill_gdn;
    check(fn(rows, work.gdn_qkv, work.gdn_z, work.gdn_b, work.gdn_a, layer.recurrent, state,
             work.gdn_scratch, gates, q, stream, sc, sc_bytes, cp),
          "Advance and quantize prefill GDN");
}

void Chunk::gdn_attention(const GdnLayer& layer, TextGdnState state, int bank,
                          TextGdnPrefillCheckpoints cp) const {
    gdn_recur(layer, state, bank, activation, cp);
    project(layer.output, {activation.values, activation.scales}, work.projected_attention);
}

void Chunk::gqa_input(const GqaLayer& layer, bool reuse_all) const {
    const TextFp8ActivationView in{activation.values, activation.scales};
    if (reuse_all || cached_gqa_tokens >= position + rows) {
        project(layer.q_gate, in, work.q_gate);
        return;
    }
    if (!project_packed(
            in, {
                    {layer.q_gate.values, layer.q_gate.scales, work.q_gate, layer.q_gate.rows},
                    {layer.key.values, layer.key.scales, work.keys, layer.key.rows},
                    {layer.value.values, layer.value.scales, work.values, layer.value.rows},
                })) {
        project(layer.q_gate, in, work.q_gate);
        project(layer.key, in, work.keys);
        project(layer.value, in, work.values);
    }
}

void Chunk::gqa_append(const GqaLayer& layer, Mxfp8KvCache cache, Mxfp8PageTable pages) const {
    const auto geo = work.dims.gqa_geometry();
    const int kvw = geo.kv_heads * mxfp8_head_dim;
    const int reused = std::clamp(cached_gqa_tokens - position, 0, rows);
    const auto off = static_cast<std::size_t>(reused) * kvw;
    if (reused == 0) {
        const auto rot = (mrope != nullptr)
                             ? mrope_gqa_preprocess(mrope, rows, work.q_gate, work.keys,
                                                    layer.query_norm, layer.key_norm,
                                                    work.rope_queries, work.rope_keys, stream, geo)
                             : text_gqa_preprocess(position, rows, work.q_gate, work.keys,
                                                   layer.query_norm, layer.key_norm,
                                                   work.rope_queries, work.rope_keys, stream, geo);
        check(rot, "Normalize and rotate prefill Q/K");
    } else {
        check(prefill_gqa_queries(position, mrope, rows, work.q_gate, layer.query_norm,
                                  work.rope_queries, stream, geo),
              "Normalize and rotate prefill Q");
        if (reused == rows)
            return;
        const auto rot =
            (mrope != nullptr)
                ? mrope_gqa_preprocess_keys(mrope + reused, rows - reused, work.keys + off,
                                            layer.key_norm, work.rope_keys + off, stream, geo)
                : text_gqa_preprocess_keys(position + reused, rows - reused, work.keys + off,
                                           layer.key_norm, work.rope_keys + off, stream, geo);
        check(rot, "Normalize and rotate suffix prefill K");
    }
    check(mxfp8_kv_append(cache, pages, position + reused, rows - reused, work.rope_keys + off,
                          work.values + off, stream, geo),
          "Append prefill MXFP8 KV");
}

void Chunk::gqa_gate() const {
    check(text_gqa_postgate(rows, work.q_gate, work.attention, work.attention, stream,
                            work.dims.gqa_geometry()),
          "Gate prefill GQA");
}

void Chunk::gqa_read(Mxfp8KvCache cache, Mxfp8PageTable pages, PairedPrefillScratch sc) const {
    std::optional<cudaError_t> st;
    if (long_staging.scratch.keys != nullptr) {
        const PagedPrefillSequence seq{
            cache, pages, position, rows, work.rope_queries, work.attention,
        };
        if (long_staging.resident && (mrope == nullptr) &&
            wants_resident_gqa_staging(cached_gqa_tokens, position, rows,
                                       cache.kv_heads == gqa_rank_geometry.kv_heads))
            st = try_resident_staged_paged_prefill(seq, stream, long_staging.scratch);
        if (!st)
            st = try_long_serial_staged_paged_prefill(seq, stream, long_staging.scratch);
    }
    if (!st)
        st = tensor_core_multirow_prefill_gqa(cache, pages, position, rows, work.rope_queries,
                                              work.attention, stream, sc);
    check(*st, "Read causal prefill MXFP8 attention");
}

void Chunk::gqa_attention(const GqaLayer& layer, Mxfp8KvCache cache, Mxfp8PageTable pages,
                          PairedPrefillScratch sc, bool postgate) const {
    gqa_append(layer, cache, pages);
    gqa_read(cache, pages, sc);
    if (postgate)
        gqa_gate();
}

void Chunk::project_scaled(Fp8Weight w, TextFp8ActivationView in, Bf16* out, bool eligible) const {
    if (eligible) {
        if (const auto st =
                try_prefill_scaled_sm100(in, w.values, w.scales, {rows, w.rows, w.columns}, out,
                                         work.mlp_gate, work.mlp_up, stream)) {
            check(*st, "Run scaled FP8 prefill projection");
            return;
        }
    }
    project(w, in, out);
}

void Chunk::mlp(const Layer& layer) const {
    const TextFp8ActivationView in{activation.values, activation.scales};
    if (!project_packed(
            in,
            {
                {layer.mlp_gate.values, layer.mlp_gate.scales, work.mlp_gate, layer.mlp_gate.rows},
                {layer.mlp_up.values, layer.mlp_up.scales, work.mlp_up, layer.mlp_up.rows},
            })) {
        project(layer.mlp_gate, in, work.mlp_gate);
        project(layer.mlp_up, in, work.mlp_up);
    }
    check(tensor_core_prefill_swiglu_quantize(work.mlp_gate, work.mlp_up, work.dims.intermediate,
                                              rows, activation, stream),
          "Apply and quantize prefill SwiGLU");
    project_scaled(layer.mlp_down, in, work.hidden,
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
    for (int r = 0; r < 2; ++r) {
        const auto& w = chunks[r]->work;
        const auto sc = w.gqa_scratch();
        const auto rbytes = static_cast<std::size_t>(rows) * hidden_size * sizeof(Bf16);
        const auto cbytes = static_cast<std::size_t>(std::min(rows, prefill_chunk_rows)) * 2 *
                            hidden_size * sizeof(Bf16);
        if (sc.key_bytes < 2 * rbytes || sc.value_bytes < cbytes)
            throw std::logic_error("Prefill tile buffers too narrow for TP draft seeding");
        const auto hoff = static_cast<std::ptrdiff_t>(offset) * hidden_size;
        hid[r] = w.hidden + hoff;
        res[r] = w.residual + hoff;
        norm[r] = models[r]->final_norm;
        projs[r] = {
            chunks[r]->activation,
            rows,
            chunks[r]->stream,
            false,
            false,
            grant.position + grant.prompt_remaining >= wmma_seed_min_prompt_tokens,
        };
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
        (g.position < g.draft->valid_prefix() && g.position < pg.draft->valid_prefix()))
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

GdnPrefillCheckpoints::GdnPrefillCheckpoints() = default;

GdnPrefillCheckpoints::GdnPrefillCheckpoints(const PrefillGrant& grant, int bank) {
    const auto pts = prefill_checkpoints(grant);
    for (int i = 0; i < pts.size; ++i)
        items[count++] = {pts.data[i].end - grant.position, pts.data[i].snapshot->state(bank)};
}

TextGdnPrefillCheckpoints GdnPrefillCheckpoints::view() const {
    return {items.data(), count};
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

Chunk prefill_attention_segment(const Chunk& chunk, const PrefillGrant& grant, int offset) {
    return Chunk{{{}, grant.rows, chunk.stream, chunk.tensor_core_fp8},
                 chunk.work.attention_segment(offset),
                 grant.position,
                 (grant.media != nullptr) ? grant.media->positions + grant.position : nullptr,
                 grant.request->cached_gqa_tokens,
                 chunk.long_staging};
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
        const auto s = buf.attention_segment(row);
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
                                    d.gdn_workspace_bytes(row)),
            reinterpret_cast<float2*>(s.keys),
            gdn_act_at(buf.activation, d, row),
            buf.mlp_gate + (static_cast<std::ptrdiff_t>(row) * d.intermediate),
            static_cast<std::size_t>(g.rows) * d.intermediate * sizeof(Bf16),
            caps[l].view(),
        };
    }
    if (grouped) {
        const auto fn =
            d.is_local_gdn() ? tensor_core_prefill_gdn_group_local : tensor_core_prefill_gdn_group;
        if (const auto st = fn(segs, count, layer.recurrent, chunk.stream)) {
            if (*st != cudaSuccess && cudaPeekAtLastError() == *st)
                (void)cudaGetLastError();
            check(*st, "Advance grouped prefill GDN");
            return;
        }
    }
    for (int l = 0, row = offset; l < count; row += grants[l++].rows) {
        prefill_attention_segment(chunk, grants[l], row)
            .gdn_recur(layer, segs[l].state, bank, segs[l].output, segs[l].checkpoints);
    }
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
             off += max_gdn_prefill_segments * grants[i].rows, i += max_gdn_prefill_segments) {
            prefill_group_gdn(chunk, layer, bank, {grants + i, max_gdn_prefill_segments}, off);
        }
        return;
    }
    if (static_cast<std::size_t>(d.kv_width) * sizeof(Bf16) <
        static_cast<std::size_t>(d.gdn_heads) * sizeof(float2))
        throw std::logic_error("Prefill key buffer too narrow for GDN gates");
    for (int i = 0, row = 0; i < count;) {
        const auto& first = grants[i];
        int run = 1;
        while (i + run < count && grants[i + run].request == first.request &&
               (grants[i + run].media == nullptr) && grants[i + run].rows == first.rows &&
               grants[i + run].position == first.position + (run * first.rows))
            ++run;
        const int rows = run * first.rows;
        if (d.is_local_gdn() && count == 4 && run == 4 && rows == grouped_prefill_max_rows &&
            first.rows == batch_prefill_tile_rows && (first.media == nullptr) &&
            first.position % batch_prefill_tile_rows == 0) {
            const bool first_tile = bank == 0 && first.position == 0;
            if (first_tile) {
                const GdnPrefillCheckpoints cp(first, bank);
                prefill_attention_segment(chunk, first, row)
                    .gdn_recur(layer, first.request->states[bank], bank, act, cp.view());
            }
            const int start = first_tile ? 1 : 0;
            const int off = row + (start * batch_prefill_tile_rows);
            auto comb = grants[i + start];
            comb.rows = rows - (start * batch_prefill_tile_rows);
            const GdnPrefillCheckpoints cp(comb, bank);
            prefill_attention_segment(chunk, comb, off)
                .gdn_recur(layer, first.request->states[bank], bank, gdn_act_at(act, d, off),
                           cp.view());
            row += rows;
        } else {
            for (int k = 0; k < run; ++k) {
                const auto& g = grants[i + k];
                const GdnPrefillCheckpoints cp(g, bank);
                prefill_attention_segment(chunk, g, row)
                    .gdn_recur(layer, g.request->states[bank], bank, gdn_act_at(act, d, row),
                               cp.view());
                row += g.rows;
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
        prefill_raw_pair(chunk, layer, bank, grants.data(), sc, postgate);
        return;
    }
    for (int l = 0, off = 0; l < n; off += grants[l++].rows) {
        const auto& g = grants[l];
        prefill_attention_segment(chunk, g, off)
            .gqa_attention(layer, g.request->caches[bank], g.request->pages, sc, postgate);
    }
}

void prefill_group_gqa(const Chunk& chunk, const GqaLayer& layer, int bank,
                       std::span<const PrefillGrant> grants, int offset, bool staged_batch) {
    const int n = static_cast<int>(grants.size());
    std::array<PagedPrefillSequence, staged_prefill_batch_size> seqs;
    for (int l = 0, row = offset; l < n; row += grants[l++].rows)
        seqs[l] = append_seq(chunk, layer, bank, grants[l], row);
    const auto sc = chunk.work.gqa_scratch();
    if (!staged_batch) {
        if (const auto st = try_batched_paged_prefill(seqs.data(), n, chunk.stream)) {
            check(*st, "Read batched causal prefill MXFP8 attention");
            return;
        }
    }
    const int vis = grants[0].position + batch_prefill_tile_rows;
    for (int l = 0, row = offset; l < n;) {
        const int left = n - l;
        int w = 1;
        if (left == 4 && vis <= 32768)
            w = 4;
        else if (left >= 2 && vis <= 65536)
            w = 2;
        const bool ok = staged_batch && read_staged_group(chunk, seqs.data() + l, w, sc);
        for (const int end = l + w; l < end; ++l) {
            if (!ok)
                prefill_attention_segment(chunk, grants[l], row)
                    .gqa_read(seqs[l].cache, seqs[l].pages, sc);
            row += grants[l].rows;
        }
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
    const auto sc = chunk.work.gqa_scratch();
    const auto read = [&](int l, const PagedPrefillSequence& seq) {
        prefill_attention_segment(chunk, grants[l], l * batch_prefill_tile_rows)
            .gqa_read(seq.cache, seq.pages, sc);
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

int PromptLogprobCapture::score_end(int position, int rows) const {
    return std::min(position + rows, static_cast<int>(prompt->size()) - 1);
}

void PromptLogprobCapture::enqueue(const DecoderModel& model, Workspace& work, int position,
                                   cudaStream_t stream, int index) const {
    model.compute_prefill_logits(work, stream);
    check(enqueue_prompt_logprobs(work.logits, vocab_size, (*prompt)[position + 1], top, workspace,
                                  readback + index, stream),
          "Score prompt token");
}

void PromptLogprobCapture::collect(int rows, cudaStream_t stream) const {
    if (rows == 0)
        return;
    synchronize_cuda(stream, "Collect prompt token scores");
    for (int i = 0; i < rows; ++i)
        output->push_back(readback[i].selected.token_id < 0
                              ? nullptr
                              : collect_generated_logprobs(readback[i], top));
}

void finish_prompt_logprobs(const DecoderOptions& options, DecoderPromptLogprobs& scores,
                            DecoderBatchStep& result) {
    result.sampling_failed =
        std::any_of(scores.begin(), scores.end(), [](const auto& r) { return !r; });
    if (!result.sampling_failed)
        result.prompt_logprobs = std::make_shared<DecoderPromptLogprobs>(std::move(scores));
    if (options.max_new_tokens == 0 || result.sampling_failed)
        result.finish_reason = DecoderFinishReason::length;
}
}

namespace sglang {

void Decoder::Model::seed_draft(decoder::Workspace& work, decoder::MtpDraftRequest& draft,
                                int position, int shifted_token, cudaStream_t stream,
                                const decoder::MediaPrefill* media) const {
    if (position < draft.valid_prefix())
        return;
    normalize_final(work, stream);
    draft.enqueue(position, shifted_token, work.normalized, false, stream, nullptr, nullptr,
                  (media != nullptr) ? media->positions + position : nullptr, -1,
                  (media != nullptr) ? media->feature(position + 1) : nullptr);
}
}
