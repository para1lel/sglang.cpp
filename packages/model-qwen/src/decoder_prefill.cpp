#include "sglang/decoder_mtp.h"
#include "sglang/runtime/backend/tensor_parallel.h"
#include "sglang/text/prefill_attn_sm100.h"

#include <bitset>

namespace sglang {
namespace {

using namespace decoder;
using namespace decoder::prefill_detail;

struct ProjectionStep {
    PrefillGroup group{};
    PrefillAttentionMode attention = PrefillAttentionMode::serial_segments;
    std::array<std::pair<int, int>, decoder_batch_max_lanes> segments{};
};

struct GrantPair {
    const PrefillGrant* primary = nullptr;
    const PrefillGrant* peer = nullptr;
    int count = 0;
};

struct PrefillRank {
    const DecoderModel* model = nullptr;
    const PrefillGrant* grants = nullptr;
    std::optional<Chunk> chunk;
};

struct GroupedWorkspaces {
    std::optional<PrefillWorkspace> ws;
    std::optional<PrefillWorkspace> peer_ws;
    int max_rows = grouped_prefill_max_rows;
    bool resident = false;
    bool ready = false;
};

template <typename T> T& require_present(std::optional<T>& opt) {
    if (!opt)
        throw std::logic_error("Expected initialized prefill state");
    return *opt;
}

template <typename Fn> auto on_device(int device, Fn&& fn) {
    const DeviceScope scope(device);
    return std::forward<Fn>(fn)();
}

struct GrantSlice {
    int offset;
    int rows;
};

PrefillGrant slice_grant(PrefillGrant g, GrantSlice slice) {
    g.tokens += slice.offset;
    g.position += slice.offset;
    g.prompt_remaining -= slice.offset;
    g.rows = slice.rows;
    return g;
}

void close_workspaces(PrefillWorkspace& ws, PrefillWorkspace* peer_ws, const DecoderModel* peer) {
    ws.close();
    if (peer_ws != nullptr)
        on_device(peer->device, [&] { peer_ws->close(); });
}

void record_workspace_bytes(DecoderBatchStepStats& stats, const PrefillWorkspace& ws,
                            const PrefillWorkspace* peer_ws) {
    stats.prefill_workspace_bytes = std::max(stats.prefill_workspace_bytes, ws.bytes);
    if (peer_ws != nullptr)
        stats.prefill_workspace_bytes = std::max(stats.prefill_workspace_bytes, peer_ws->bytes);
}

void validate_tile(const PrefillGrant& g, const PrefillWorkspace& ws, int cap) {
    if ((ws.stream == nullptr) || (g.request == nullptr) || (g.tokens == nullptr) || g.rows < 1 ||
        g.rows > cap || cap > ws.capacity || g.position < 0 ||
        g.position > text_attention_max_tokens - g.rows ||
        (g.position + g.rows - 1) / mxfp8_page_size >= g.request->pages.page_count ||
        ((g.draft != nullptr) && g.prompt_remaining < g.rows))
        throw std::invalid_argument("Invalid decoder prefill tile");
}

void validate_ranked_grants(GrantPair pair) {
    for (int i = 0; i < pair.count; ++i) {
        const auto& g = pair.primary[i];
        const auto& m = pair.peer[i];
        if (g.tokens != m.tokens || g.position != m.position || g.rows != m.rows ||
            g.tile_rows != m.tile_rows || g.prompt_remaining != m.prompt_remaining ||
            g.request->cached_gqa_tokens != m.request->cached_gqa_tokens)
            throw std::invalid_argument("Mismatched prefill grants across tensor-parallel ranks");
        if ((g.draft != nullptr) != (m.draft != nullptr) || (m.scores != nullptr) ||
            (m.media != nullptr))
            throw std::invalid_argument("Invalid peer prefill draft, media, or score capture");
        if (g.media != nullptr)
            throw std::invalid_argument(
                "Multimodal prefill is unsupported under tensor parallelism");
    }
}

int long_serial_visible(const PrefillGrant* grants, int count, bool grouped) {
    int vis = 0;
    for (int i = 0; i < count; ++i) {
        const auto& g = grants[i];
        if (g.tile_rows < staged_serial_min_rows)
            continue;
        const int grp = grouped && g.tile_rows == batch_prefill_tile_rows &&
                                g.position % batch_prefill_tile_rows == 0
                            ? g.rows / grouped_prefill_max_rows * grouped_prefill_max_rows
                            : 0;
        for (int off = grp; off < g.rows; off += g.tile_rows) {
            const int r = std::min(g.tile_rows, g.rows - off);
            const int p = g.position + off;
            if (wants_long_serial_staging(p, r))
                vis = std::max(vis, p + r);
        }
    }
    return vis;
}

int resident_gqa_extent(int min_pos, int min_rows, const PrefillGrant* grants, int count) {
    int vis = 0;
    for (int i = 0; i < count; ++i) {
        const auto& g = grants[i];
        if ((g.request == nullptr) || (g.media != nullptr) || g.tile_rows < min_rows ||
            g.request->cached_gqa_tokens < min_pos)
            continue;
        const int tail = g.rows % g.tile_rows;
        const int r = tail >= min_rows ? tail : g.tile_rows;
        const int end = g.position + g.rows - (tail < min_rows ? tail : 0);
        if (end - g.position >= r && end - r >= min_pos && end <= text_attention_max_tokens)
            vis = std::max(vis, end);
    }
    return vis;
}

int ranked_tail_extent(const PrefillGrant* grants, int count) {
    int vis = 0;
    for (int i = 0; i < count; ++i) {
        const auto& g = grants[i];
        if ((g.request == nullptr) || (g.media != nullptr) || g.rows <= 1 || g.tile_rows <= 1 ||
            g.position < 0 || g.position > text_attention_max_tokens - g.rows)
            continue;
        const int r = ((g.rows - 1) % g.tile_rows) + 1;
        const int end = g.position + g.rows;
        if (r < staged_resident_min_rows &&
            wants_resident_gqa_staging(g.request->cached_gqa_tokens, end - r, r, true))
            vis = std::max(vis, end);
    }
    return vis;
}

PrefillStagingPlan plan_staging(int serial_vis, const PrefillGrant* grants, int count,
                                bool ranked = false) {
    const int ex =
        resident_gqa_extent(staged_serial_min_position, staged_resident_min_rows, grants, count);
    const int ex_full =
        resident_gqa_extent(staged_serial_min_position, staged_serial_min_rows, grants, count);
    const int fb = ex_full == 0 && serial_vis == 0 ? ex : ex_full;
    const int res = ex != 0 ? ex
                            : resident_gqa_extent(staged_resident_min_position,
                                                  staged_resident_min_rows, grants, count);
    return {
        {std::max(res, serial_vis), res != 0},
        {std::max(fb, serial_vis), fb != 0},
        ranked ? ranked_tail_extent(grants, count) : 0,
    };
}

void normalize_ranks(std::span<PrefillRank> r, PrefillGroup group, const PrefillGroupPlan& plan,
                     const PrefillPeerNorm& peer_norm, TensorParallel* comm, int layer,
                     bool post_attn, bool save_norm) {
    const auto pair = [layer, post_attn](const TileBuffers& w) -> std::pair<Bf16*, Bf16*> {
        if (post_attn)
            return {w.projected_attention, w.residual};
        return layer == 0 ? std::pair<Bf16*, Bf16*>{w.residual, nullptr}
                          : std::pair<Bf16*, Bf16*>{w.hidden, w.residual};
    };
    const auto wt = [layer, post_attn](const DecoderModel& m) {
        return post_attn ? m.layers[layer].attention_norm : m.layers[layer].input_norm;
    };
    const auto& c0 = require_present(r[0].chunk);
    const auto [b0, r0] = pair(c0.work);
    const auto* w0 = wt(*r[0].model);
    if (r.size() == 1) {
        c0.normalize(b0, r0, w0, plan.packed_preparation);
        return;
    }
    const auto& c1 = require_present(r[1].chunk);
    const auto [b1, r1] = pair(c1.work);
    const auto* w1 = wt(*r[1].model);
    if (r0 != nullptr) {
        const bool vec = !plan.native && group.rows == grouped_prefill_max_rows;
        const bool save = !vec || save_norm;
        const PrefillPeerNormRow row0{
            b0, r0, w0, save ? c0.work.normalized : nullptr, c0.activation,
        };
        const PrefillPeerNormRow row1{
            b1, r1, w1, save ? c1.work.normalized : nullptr, c1.activation,
        };
        if (peer_norm.enqueue({row0, row1}, group.rows, vec, plan.full_causal,
                              plan.packed_preparation))
            return;
        Bf16* const bufs[] = {b0, b1};
        const cudaStream_t ss[] = {c0.stream, c1.stream};
        comm->allreduce_bf16(bufs, ss, static_cast<std::size_t>(group.rows) * hidden_size);
    }
    const auto run = [&](const Chunk& c, Bf16* b, Bf16* res, const Bf16* w) {
        if (plan.native)
            c.normalize(b, res, w, plan.packed_preparation);
        else
            c.normalize_tp(b, res, w, plan.packed_preparation, save_norm);
    };
    run(c0, b0, r0, w0);
    on_device(r[1].model->device, [&] { run(c1, b1, r1, w1); });
}

void finish_group_ranks(std::span<PrefillRank> r, int count, TensorParallel* comm) {
    const auto& c0 = require_present(r[0].chunk);
    for (int i = 0, off = 0; i < count; off += r[0].grants[i++].rows) {
        const auto& g = r[0].grants[i];
        if (r.size() == 2) {
            seed_ranked_prefill_draft({r[0].model, r[1].model}, {&g, &r[1].grants[i]},
                                      {&c0, &require_present(r[1].chunk)}, off, *comm);
        } else if ((g.draft != nullptr) && g.prompt_remaining > 1) {
            auto seed = c0;
            seed.position = g.position;
            seed.work.hidden += static_cast<std::ptrdiff_t>(off) * hidden_size;
            seed.work.residual += static_cast<std::ptrdiff_t>(off) * hidden_size;
            const bool wmma = g.position + g.prompt_remaining >= wmma_seed_min_prompt_tokens;
            seed.seed_draft(*g.draft, g.tokens + 1, std::min(g.rows, g.prompt_remaining - 1),
                            r[0].model->final_norm, wmma, g.media);
        }
        capture_prefill_scores(*r[0].model, g, &c0.work, off, c0.stream);
        stage_prefill_row(*g.request, c0.work, off + g.rows - 1, c0.stream);
        capture_prefill_checkpoints(g, &c0.work, off, c0.stream);
        if (r.size() == 2) {
            const auto& c1 = require_present(r[1].chunk);
            on_device(r[1].model->device, [&] {
                stage_prefill_row(*r[1].grants[i].request, c1.work, off + g.rows - 1, c1.stream);
                capture_prefill_checkpoints(r[1].grants[i], &c1.work, off, c1.stream);
            });
        }
    }
}

void prefill_layerwise(const DecoderModel& model, const PrefillGrant* grants, PrefillGroup group,
                       PrefillWorkspace& ws, PrefillAttentionMode mode, int serial_cap = 0,
                       const DecoderModel* peer = nullptr,
                       const PrefillGrant* peer_grants = nullptr,
                       PrefillWorkspace* peer_ws = nullptr, cudaStream_t peer_stream = nullptr,
                       TensorParallel* comm = nullptr) {
    const auto plan = plan_group(grants, group, mode);
    const int ranks = (peer != nullptr) ? 2 : 1;
    PrefillRank r[2];
    const auto make_chunk = [&](const DecoderModel& m, PrefillWorkspace& w, PrefillWorkspace* other,
                                cudaStream_t s, int cap) {
        ScratchLayout lay{static_cast<std::byte*>(w.data)};
        const TileBuffers buf(lay, cap, PrefillDims::from_layers(m.layers));
        return Chunk{
            {buf.activation, group.rows, s, true, !plan.native},
            buf,
            0,
            nullptr,
            0,
            select_gqa_staging(w, other),
        };
    };
    r[0] = {
        &model,
        grants,
        make_chunk(model, ws, peer_ws, ws.stream, plan.native ? serial_cap : ws.capacity),
    };
    PrefillPeerNorm peer_norm;
    if (peer != nullptr) {
        r[1] = {
            peer,
            peer_grants,
            make_chunk(*peer, *peer_ws, &ws, peer_stream, peer_ws->capacity),
        };
        const auto elems = static_cast<std::size_t>(group.rows) * hidden_size;
        if (group.rows <= grouped_prefill_max_rows &&
            (plan.full_causal ||
             (!comm->supports_mnnvl_oneshot(elems) && !comm->supports_mnnvl_twoshot(elems))) &&
            comm->rank_count() == 2 && comm->device(0) == model.device &&
            comm->device(1) == peer->device)
            peer_norm.prepare(ws, *peer_ws, model.device, peer->device);
    }
    const std::span active_ranks(r, static_cast<std::size_t>(ranks));
    const auto for_ranks = [&](auto&& fn) {
        fn(r[0], require_present(r[0].chunk));
        if (ranks == 2)
            on_device(peer->device, [&] { fn(r[1], require_present(r[1].chunk)); });
    };
    for_ranks([&](PrefillRank& rk, Chunk& ck) {
        for (int i = 0, off = 0; i < group.grants; off += rk.grants[i++].rows) {
            const auto& g = rk.grants[i];
            auto* res = ck.work.residual + (static_cast<std::ptrdiff_t>(off) * hidden_size);
            gather_embeddings(rk.model->embedding, g.tokens, g.rows, res, ck.stream);
            if (g.media)
                g.media->substitute(res, g.position, g.rows, ck.stream);
        }
    });
    const bool scaled = !plan.native && group.rows == grouped_prefill_max_rows;
    bool reuse_gqa = true;
    for (int i = 0; i < group.grants; ++i)
        reuse_gqa = reuse_gqa &&
                    grants[i].position + grants[i].rows <= grants[i].request->cached_gqa_tokens;
    for (int i = 0; i < layer_count; ++i) {
        const auto route = qwen_text_model.layer_mapping(i);
        normalize_ranks(active_ranks, group, plan, peer_norm, comm, i, false,
                        !route.full_attention);
        if (route.full_attention) {
            for_ranks([&](PrefillRank& rk, Chunk& ck) {
                ck.gqa_input(rk.model->layers[i].gqa, reuse_gqa);
            });
            for_ranks([&](PrefillRank& rk, Chunk& ck) {
                run_group_gqa(ck, rk.model->layers[i].gqa, route.bank, rk.grants, group.grants,
                              plan, serial_cap);
            });
            for_ranks([&](PrefillRank& rk, Chunk& ck) {
                project_group_gqa(ck, rk.model->layers[i].gqa, rk.grants, group.grants, plan,
                                  scaled);
            });
        } else {
            for_ranks([&](PrefillRank& rk, Chunk& ck) { ck.gdn_input(rk.model->layers[i].gdn); });
            for_ranks([&](PrefillRank& rk, Chunk& ck) {
                run_group_gdn(ck, rk.model->layers[i].gdn, route.bank, rk.grants, group.grants,
                              plan, scaled);
            });
        }
        normalize_ranks(active_ranks, group, plan, peer_norm, comm, i, true, false);
        for_ranks([&](PrefillRank& rk, Chunk& ck) { ck.mlp(rk.model->layers[i]); });
        if (ranks == 2 && i + 1 == layer_count) {
            const auto& c0 = require_present(r[0].chunk);
            const auto& c1 = require_present(r[1].chunk);
            Bf16* const bufs[] = {c0.work.hidden, c1.work.hidden};
            const cudaStream_t ss[] = {c0.stream, c1.stream};
            comm->allreduce_bf16(bufs, ss, static_cast<std::size_t>(group.rows) * hidden_size);
        }
    }
    finish_group_ranks(active_ranks, group.grants, comm);
}

void prefill_scalar(const DecoderModel& model, const PrefillGrant& grant, cudaStream_t stream) {
    if (!std::all_of(grant.tokens, grant.tokens + grant.rows,
                     [](int t) { return t >= 0 && t < vocab_size; }))
        throw std::invalid_argument("Invalid decoder prefill token");
    const auto* scores = grant.scores;
    const auto* media = grant.media;
    const int first = (scores != nullptr) ? scores->start : grant.position;
    const int end =
        (scores != nullptr) ? scores->score_end(grant.position, grant.rows) : grant.position;
    int pending = 0;
    auto cps = prefill_checkpoints(grant);
    for (int row = 0; row < grant.rows; ++row) {
        const int pos = grant.position + row;
        const ForwardLane lane{
            grant.request,
            grant.tokens[row],
            pos,
            TextGdnMode::prefill,
            (media != nullptr) ? media->feature(pos) : nullptr,
            (media != nullptr) ? media->positions + pos : nullptr,
        };
        model.forward(&lane, 1, stream);
        if (pos >= first && pos < end) {
            scores->enqueue(model, grant.request->work, pos, stream, pending++);
            if (pending == decoder_batch_max_lanes)
                scores->collect(std::exchange(pending, 0), stream);
        }
        if ((grant.draft != nullptr) && row + 1 < grant.prompt_remaining)
            model.seed_draft(grant.request->work, *grant.draft, pos, grant.tokens[row + 1], stream,
                             media);
        if (cps.size != 0 && cps.data[0].end == pos + 1) {
            auto cur = grant;
            cur.position = pos;
            cur.rows = 1;
            cur.checkpoints = {cps.data, 1};
            capture_prefill_checkpoints(cur, nullptr, 0, stream);
            ++cps.data;
            --cps.size;
        }
    }
    if (scores != nullptr)
        scores->collect(pending, stream);
}

void finish_scalar_native_grant(const DecoderModel& model, const DecoderModel* peer,
                                const PrefillGrant& g, const PrefillGrant* pg, cudaStream_t stream,
                                cudaStream_t peer_stream, TensorParallel* comm) {
    if (peer != nullptr)
        seed_scalar_prefill_draft_tp(model, *peer, g, *pg, stream, peer_stream, *comm);
    else if ((g.draft != nullptr) && g.prompt_remaining > 1)
        model.seed_draft(g.request->work, *g.draft, g.position, g.tokens[1], stream, g.media);
    capture_prefill_scores(model, g, nullptr, 0, stream);
    capture_prefill_checkpoints(g, nullptr, 0, stream);
    if ((peer != nullptr) && pg->checkpoints.size != 0)
        on_device(peer->device, [&] { capture_prefill_checkpoints(*pg, nullptr, 0, peer_stream); });
}

void enqueue_native_grants(const DecoderModel& model, const DecoderModel* peer, GrantPair pair,
                           PrefillWorkspace& ws, PrefillWorkspace* peer_ws, int cap,
                           cudaStream_t peer_stream, int first_off, TensorParallel* comm) {
    for (int i = 0; i < pair.count; ++i) {
        const auto& g = pair.primary[i];
        const auto* pg = peer != nullptr ? pair.peer + i : nullptr;
        if (g.rows == 1) {
            finish_scalar_native_grant(model, peer, g, pg, ws.stream, peer_stream, comm);
            continue;
        }
        for (int off = i == 0 ? first_off : 0; off < g.rows;) {
            const int rows = std::min({g.tile_rows, cap, g.rows - off});
            const auto tile = slice_grant(g, {off, rows});
            validate_tile(tile, ws, cap);
            if (peer == nullptr) {
                if (rows == 1 || (ws.data == nullptr))
                    prefill_scalar(model, tile, ws.stream);
                else
                    prefill_layerwise(model, &tile, {1, rows}, ws, PrefillAttentionMode::native,
                                      cap);
            } else {
                const auto ptile = slice_grant(*pg, {off, rows});
                validate_tile(ptile, *peer_ws, cap);
                if ((ws.data == nullptr) || (peer_ws->data == nullptr))
                    throw std::runtime_error("Tensor-parallel prefill workspace unavailable");
                prefill_layerwise(model, &tile, {1, rows}, ws, PrefillAttentionMode::native, cap,
                                  peer, &ptile, peer_ws, peer_stream, comm);
            }
            off += rows;
        }
    }
}

struct ProjectionCursor {
    const PrefillGrant* grants = nullptr;
    int count = 0;
    int min_rows = 0;
    int max_rows = 0;
    bool ranked = false;
    bool resident = false;
    std::array<int, decoder_batch_max_lanes> offsets{};

    int rem(int s) const {
        return grants[s].rows - offsets[s];
    }
    int pos(int s) const {
        return grants[s].position + offsets[s];
    }
    bool has_tile(int s) const {
        return grants[s].tile_rows == batch_prefill_tile_rows && rem(s) >= batch_prefill_tile_rows;
    }
    void add(ProjectionStep& st, int s, int r) {
        st.segments[st.group.grants++] = {s, offsets[s]};
        st.group.rows += r;
        offsets[s] += r;
    }

    bool cold_pair(ProjectionStep& st, int first) {
        constexpr int tile = batch_prefill_tile_rows;
        const auto cold = [&](int s) {
            const auto& g = grants[s];
            return has_tile(s) && rem(s) >= 2 * tile && pos(s) == 0 && !g.media && g.request &&
                   g.request->cached_gqa_tokens == 0;
        };
        if (!ranked || max_rows < 4 * tile || !cold(first))
            return false;
        for (int p = first + 1; p < count; ++p) {
            if (!cold(p))
                continue;
            for (const int s : {first, p}) {
                add(st, s, tile);
                add(st, s, tile);
            }
            return true;
        }
        return false;
    }

    void pair_matching_tiles(int first, int avail, std::bitset<decoder_batch_max_lanes>& srcs,
                             int& lanes) const {
        constexpr int tile = batch_prefill_tile_rows;
        for (int n = first + 1; lanes + 2 <= avail && n + 1 < count; ++n) {
            const int sp = pos(n);
            if (srcs[n] || !has_tile(n) || (grants[n].media != nullptr) || sp % tile != 0 ||
                sp <= staged_prefill_batch_max_position || sp > 65536 - tile)
                continue;
            for (int p = n + 1; p < count; ++p) {
                if (srcs[p] || !has_tile(p) || (grants[p].media != nullptr) || pos(p) != sp)
                    continue;
                srcs.set(n);
                srcs.set(p);
                lanes += 2;
                break;
            }
        }
    }

    bool full_tiles(ProjectionStep& st, int first) {
        constexpr int tile = batch_prefill_tile_rows;
        if (!has_tile(first) || max_rows < 2 * tile)
            return false;
        std::bitset<decoder_batch_max_lanes> srcs;
        srcs.set(first);
        int lanes = 1;
        const int avail = max_rows / tile;
        const int start = pos(first);
        if ((grants[first].media == nullptr) && start >= staged_prefill_batch_min_position &&
            start <= 65536 - tile && start % tile == 0 &&
            (start > staged_prefill_batch_max_position || avail == 4)) {
            for (int n = first + 1; n < count && lanes < avail; ++n)
                if (has_tile(n) && (grants[n].media == nullptr) && pos(n) == start) {
                    srcs.set(n);
                    ++lanes;
                }
        }
        pair_matching_tiles(first, avail, srcs, lanes);
        for (int n = first + 1; n < count && lanes < avail; ++n)
            if (has_tile(n) && !srcs[n]) {
                srcs.set(n);
                ++lanes;
            }
        if (lanes < 2)
            return false;
        for (int s = first; s < count; ++s)
            if (srcs[s])
                add(st, s, tile);
        st.attention = st.group.rows == grouped_prefill_max_rows ? PrefillAttentionMode::full_group
                                                                 : PrefillAttentionMode::batched;
        return true;
    }

    bool next(ProjectionStep& st) {
        st.group = {};
        st.attention = PrefillAttentionMode::serial_segments;
        int first = 0;
        while (first < count && rem(first) == 0)
            ++first;
        if (first == count)
            return false;
        const int fr = rem(first);
        const int ct = std::min(fr, max_rows) / batch_prefill_tile_rows;
        const auto& fg = grants[first];
        const int sp = pos(first);
        const bool res_grp = resident && ct >= 3 && has_tile(first) && (fg.media == nullptr) &&
                             (fg.request != nullptr) && sp % batch_prefill_tile_rows == 0 &&
                             fg.request->cached_gqa_tokens >= staged_serial_min_position &&
                             sp >= staged_serial_min_position &&
                             wants_resident_gqa_staging(fg.request->cached_gqa_tokens, sp,
                                                        ct * batch_prefill_tile_rows);
        if (!res_grp && (cold_pair(st, first) || full_tiles(st, first)))
            return true;
        if (res_grp || (has_tile(first) && ct >= 3)) {
            st.attention = PrefillAttentionMode::causal_segments;
            for (int l = 0; l < ct; ++l)
                add(st, first, batch_prefill_tile_rows);
            return true;
        }
        add(st, first, fr);
        if (fr < min_rows || fr > fg.tile_rows || fr > batch_prefill_tile_rows)
            return true;
        for (int n = first + 1; n < count; ++n) {
            const int r = rem(n);
            if (r >= min_rows && r <= grants[n].tile_rows && r <= batch_prefill_tile_rows &&
                r <= max_rows - st.group.rows)
                add(st, n, r);
        }
        return true;
    }
};

int projection_capacity(ProjectionCursor cur) {
    ProjectionStep st;
    int cap = 0;
    while (cur.next(st))
        if (st.group.grants > 1)
            cap = std::max(cap, st.group.rows);
    return cap;
}

bool try_allocate_workspace_pair(GroupedWorkspaces& out, const DecoderModel* peer, int cap,
                                 bool req_res, const GqaGeometry& geo,
                                 const PrefillStagingPlan& staging, cudaStream_t stream,
                                 cudaStream_t peer_stream) {
    out.ws.emplace(stream, cap, geo, staging);
    auto& primary = out.ws.value();
    if (primary.data == nullptr)
        return false;
    out.resident = primary.resident_staging && primary.staging.keys != nullptr;
    bool ok = !req_res || out.resident;
    if (ok && (peer != nullptr)) {
        on_device(peer->device, [&] {
            if (out.peer_ws && (out.peer_ws.value().data != nullptr)) {
                out.peer_ws.value().close();
                check(cudaStreamSynchronize(peer_stream), "Release provisional peer prefill");
            }
            out.peer_ws.emplace(peer_stream, cap, geo, staging);
            const auto& pws = out.peer_ws.value();
            out.resident = out.resident && pws.resident_staging && pws.staging.keys != nullptr;
            ok = (pws.data != nullptr) && (!req_res || out.resident);
        });
    }
    if (ok)
        return true;
    primary.close();
    check(cudaStreamSynchronize(stream), "Release provisional prefill workspace");
    return false;
}

bool prepare_grouped_workspaces(GroupedWorkspaces& out, const DecoderModel* peer,
                                std::span<const PrefillGrant> grants, int serial_cap,
                                cudaStream_t stream, int min_rows, cudaStream_t peer_stream) {
    const int count = static_cast<int>(grants.size());
    const bool ranked = peer != nullptr;
    const auto geo = ranked ? gqa_rank_geometry : gqa_full_geometry;
    const auto staging = plan_staging(ranked ? long_serial_visible(grants.data(), count, true) : 0,
                                      grants.data(), count, ranked);
    for (;;) {
        ProjectionCursor cur{grants.data(), count, min_rows, out.max_rows, ranked};
        const int gcap = projection_capacity(cur);
        if (gcap == 0)
            break;
        const int cap = std::max(gcap, serial_cap);
        int rcap = 0;
        if (staging.fallback.resident && out.max_rows >= 3 * batch_prefill_tile_rows) {
            cur.resident = true;
            rcap = projection_capacity(cur);
            if (rcap > cap && try_allocate_workspace_pair(out, peer, rcap, true, geo, staging,
                                                          stream, peer_stream)) {
                out.ready = true;
                break;
            }
        }
        if (try_allocate_workspace_pair(out, peer, cap, false, geo, staging, stream, peer_stream)) {
            out.resident = staging.fallback.resident && out.resident && rcap <= cap;
            out.ready = true;
            break;
        }
        constexpr int pair = 2 * batch_prefill_tile_rows;
        if (cap <= std::max(pair, serial_cap))
            break;
        out.max_rows = pair;
    }
    if (!out.ready && out.peer_ws)
        on_device(peer->device, [&] { out.peer_ws.value().close(); });
    return out.ready;
}

int unique_serial_capacity(std::span<const PrefillGrant> grants) {
    int cap = 1;
    const int count = static_cast<int>(grants.size());
    for (int i = 0; i < count; ++i) {
        cap = std::max(cap, grants[i].tile_rows);
        for (int j = 0; j < i; ++j)
            if (grants[j].request == grants[i].request)
                return 0;
    }
    return cap;
}

bool try_projection_groups(const DecoderModel& model, const DecoderModel* peer, GrantPair pair,
                           cudaStream_t stream, cudaStream_t peer_stream, TensorParallel* comm,
                           DecoderBatchStepStats& stats) {
    if (pair.count < 0 || pair.count > decoder_batch_max_lanes)
        throw std::invalid_argument("Invalid number of prefill grants");
    const std::span primary(pair.primary, static_cast<std::size_t>(pair.count));
    const int serial_cap = unique_serial_capacity(primary);
    if (serial_cap == 0)
        return false;
    const bool ranked = peer != nullptr;
    const int min_rows = ranked ? prefill_chunk_rows : min_partial_prefill_rows;
    GroupedWorkspaces gw;
    if (!prepare_grouped_workspaces(gw, peer, primary, serial_cap, stream, min_rows, peer_stream))
        return false;
    auto& ws = require_present(gw.ws);
    auto* peer_ws = gw.peer_ws ? &require_present(gw.peer_ws) : nullptr;
    record_workspace_bytes(stats, ws, peer_ws);
    ProjectionCursor cur{pair.primary, pair.count, min_rows, gw.max_rows, ranked, gw.resident};
    ProjectionStep st;
    std::array<PrefillGrant, decoder_batch_max_lanes> tiles;
    std::array<PrefillGrant, decoder_batch_max_lanes> ptiles;
    while (cur.next(st)) {
        const auto [src, off] = st.segments[0];
        if (st.group.grants == 1) {
            enqueue_native_grants(
                model, peer, {pair.primary + src, (peer != nullptr) ? pair.peer + src : nullptr, 1},
                ws, peer_ws, serial_cap, peer_stream, off, comm);
            continue;
        }
        for (int l = 0; l < st.group.grants; ++l) {
            const auto [own, beg] = st.segments[l];
            const auto& g = pair.primary[own];
            const int r = std::min(g.tile_rows, g.rows - beg);
            tiles[l] = slice_grant(g, {beg, r});
            validate_tile(tiles[l], ws, serial_cap);
            if (peer != nullptr) {
                ptiles[l] = slice_grant(pair.peer[own], {beg, r});
                validate_tile(ptiles[l], *peer_ws, serial_cap);
            }
        }
        prefill_layerwise(model, tiles.data(), st.group, ws, st.attention, serial_cap, peer,
                          (peer != nullptr) ? ptiles.data() : nullptr, peer_ws, peer_stream, comm);
        ++stats.layerwise_prefill_groups;
        stats.layerwise_prefill_rows += st.group.rows;
    }
    close_workspaces(ws, peer_ws, peer);
    return true;
}

void allocate_serial_workspaces(const DecoderModel* peer, int cap,
                                const PrefillStagingPlan& staging, cudaStream_t stream,
                                cudaStream_t peer_stream, std::optional<PrefillWorkspace>& ws,
                                std::optional<PrefillWorkspace>& peer_ws) {
    if (peer == nullptr) {
        ws.emplace(stream, cap, gqa_full_geometry, staging);
        if ((ws.value().data == nullptr) && cap > prefill_chunk_rows)
            ws.emplace(stream, prefill_chunk_rows);
        return;
    }
    for (;;) {
        auto& primary = ws.emplace(stream, cap, gqa_rank_geometry, staging);
        if ((primary.data != nullptr) || cap == 1) {
            const bool peer_ok = on_device(peer->device, [&] {
                return peer_ws.emplace(peer_stream, cap, gqa_rank_geometry, staging).data !=
                       nullptr;
            });
            if (cap == 1 || peer_ok)
                return;
        }
        if (cap <= prefill_chunk_rows)
            throw std::runtime_error("Prefill workspace unavailable under tensor parallelism");
        if (primary.data != nullptr) {
            primary.close();
            check(cudaStreamSynchronize(stream), "Release provisional TP prefill workspace");
        }
        cap = prefill_chunk_rows;
    }
}

void prefill_grants_impl(const DecoderModel& model, const DecoderModel* peer, GrantPair pair,
                         cudaStream_t stream, cudaStream_t peer_stream, TensorParallel* comm,
                         DecoderBatchStepStats& stats) {
    const DeviceScope local(model.device);
    if (pair.count == 0)
        return;
    if (peer != nullptr)
        validate_ranked_grants(pair);
    if (try_projection_groups(model, peer, pair, stream, peer_stream, comm, stats))
        return;
    int cap = 1;
    for (int i = 0; i < pair.count; ++i)
        cap = std::max(cap, pair.primary[i].tile_rows);
    const auto staging =
        plan_staging((peer != nullptr) ? long_serial_visible(pair.primary, pair.count, false) : 0,
                     pair.primary, pair.count, peer != nullptr);
    std::optional<PrefillWorkspace> ws;
    std::optional<PrefillWorkspace> peer_ws;
    allocate_serial_workspaces(peer, cap, staging, stream, peer_stream, ws, peer_ws);
    auto& primary_ws = require_present(ws);
    auto* pws = peer_ws ? &require_present(peer_ws) : nullptr;
    record_workspace_bytes(stats, primary_ws, pws);
    enqueue_native_grants(model, peer, pair, primary_ws, pws, primary_ws.capacity, peer_stream, 0,
                          comm);
    close_workspaces(primary_ws, pws, peer);
}
}

void Decoder::Model::prefill_grants(const PrefillGrant* grants, int count, cudaStream_t stream,
                                    DecoderBatchStepStats& stats) const {
    prefill_grants_impl(*this, nullptr, {grants, nullptr, count}, stream, nullptr, nullptr, stats);
}

void Decoder::Model::prefill_grants_tp(const Model& peer, const PrefillGrant* grants,
                                       const PrefillGrant* peer_grants, int count,
                                       cudaStream_t stream, cudaStream_t peer_stream,
                                       TensorParallel& group, DecoderBatchStepStats& stats) const {
    prefill_grants_impl(*this, &peer, {grants, peer_grants, count}, stream, peer_stream, &group,
                        stats);
}

void Decoder::Model::seed_draft(decoder::Workspace& work, decoder::MtpDraftRequest& draft,
                                int position, int shifted_token, cudaStream_t stream,
                                const decoder::MediaPrefill* media) const {
    if (position < draft.prefix)
        return;
    normalize_final(work, stream);
    draft.enqueue(position, shifted_token, work.normalized, false, stream, nullptr, nullptr,
                  (media != nullptr) ? media->positions + position : nullptr, -1,
                  (media != nullptr) ? media->feature(position + 1) : nullptr);
}

namespace decoder {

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
}
