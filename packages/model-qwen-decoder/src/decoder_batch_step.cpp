#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_prefill.h"
#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"
#include "sglang/prefill_fp8.h"
#include "sglang/runtime/execution/decoder_batch_state.h"
#include "sglang/text/gqa_verify_batch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace sglang {

static_assert(decoder_batch_max_mtp_steps + 1 == target_verify_max_rows);

namespace {

struct BudgetLane {
    int prefill = 0;
    int proposals = 0;
    bool decode = false;
};

struct StepPlan {
    PrefillRows prefill{};
    PrefillRows decode{};
};

struct WideMtpCandidates {
    std::uint32_t speculative = 0;
    std::uint32_t eligible = 0;
    std::uint32_t replay = 0;
    std::uint32_t sampled = 0;
    int eligible_count = 0;
};

struct WideMtpGroups {
    std::array<std::uint8_t, decoder_batch_max_lanes> width{};
    std::uint32_t replay = 0;
    int largest = 0;
    bool sampled = false;
};

struct StepLanes {
    std::array<ForwardLane, decoder_batch_max_lanes> work{};
    std::array<ForwardLane, decoder_batch_max_lanes> peer_work{};
    std::array<ForwardLane, decoder_batch_max_lanes> single_prefill{};
    std::array<ForwardLane, decoder_batch_max_lanes> peer_single{};
    std::array<int, decoder_batch_max_lanes> packed_slots{};
    std::array<Request*, decoder_batch_max_lanes> scoring{};
    PrefillRows speculative{};
    int count = 0;
    int single_count = 0;
    bool contains_mtp = false;
};

struct SpeculativeWave {
    std::array<MtpRound, max_wide_mtp_lanes> rounds{};
    std::array<MtpRound, max_wide_mtp_lanes> peer_rounds{};
    std::array<int, max_wide_mtp_lanes> slots{};
    int count = 0;
    bool depth_scoring = false;
    bool joined_replay = false;
    bool joined_sampled = false;
};

template <typename Opt> decltype(auto) require_opt(Opt& v) {
    if (!v)
        throw std::bad_optional_access{};
    return *v;
}

Workspace& graph_work(BatchGraphScratch& sc, int i) {
    return require_opt(sc.work[i]);
}

bool decode_graph_shape(const ForwardLane* lanes, int count, DecodeGraphs::Slot& shape) {
    shape.width = count;
    for (int i = 0; i < count; ++i) {
        const auto& l = lanes[i];
        if (l.mode != TextGdnMode::decode || l.position < 0 || l.token_id < 0 ||
            l.token_id >= vocab_size)
            return false;
        const auto& req = *l.request;
        if (!std::all_of(req.caches.begin(), req.caches.end(), [&](const auto& c) {
                return gqa_geometry_matches(gqa_full_geometry, c) &&
                       cache_covers(c, req.pages, l.position + 1);
            }))
            return false;
        const bool split = target_split_position(l.position, text_attention_max_tokens);
        if (!split && l.position >= req.work.gqa_scores(text_attention_max_tokens).capacity)
            return false;
        if (split)
            shape.split |= std::uint32_t{1} << static_cast<unsigned>(i);
    }
    return true;
}

bool upload_decode_bindings(DecodeGraphs& graphs, const ForwardLane* lanes, int count,
                            cudaStream_t stream) {
    auto& host = *graphs.scratch->host_bindings;
    for (int i = 0; i < count; ++i) {
        const auto& l = lanes[i];
        const auto& req = *l.request;
        const auto& w = graph_work(*graphs.scratch, i);
        const int rot = l.rotary_position < 0 ? l.position : l.rotary_position;
        const TextModelStateRow sr = req.prefix_checkpoint_outputs
                                         ? TextModelStateRow{req.work.hidden, req.work.residual}
                                         : TextModelStateRow{};
        host.lanes[i] = {
            {0.0F, l.token_id},
            l.position,
            rot,
            w.gqa_scores(req.pages.page_count * mxfp8_page_size),
            req.pages,
            req.caches,
            req.gdn_replay,
            sr,
        };
        host.tokens[i] = l.token_id;
        host.rotary[i] = rot;
        for (int ly = 0; ly < full_attention_layers; ++ly)
            host.reads[ly][i] = {
                req.caches[ly],
                req.pages,
                l.position,
                paged_gqa_buffers(w),
            };
    }
    copy_cuda_async(graphs.scratch->device_bindings, &host, sizeof(host), cudaMemcpyHostToDevice,
                    stream, "Upload batch decode bindings");
    return true;
}

bool replay_decode_graph(const DecoderModel& model, Allocations& exec, DecodeGraphs& graphs,
                         const ForwardLane* lanes, int count, cudaStream_t stream) {
    DecodeGraphs::Slot shape;
    if (!decode_graph_shape(lanes, count, shape))
        return false;
    auto* beg = graphs.slots.begin();
    auto* end = graphs.slots.end();
    auto* slot = std::find_if(
        beg, end, [&](const auto& e) { return e.width == shape.width && e.split == shape.split; });
    if (slot == end) {
        slot = std::min_element(beg, end,
                                [](const auto& a, const auto& b) { return a.used < b.used; });
        if (slot->used != 0U)
            exec.reset_batch_graph(static_cast<int>(slot - beg));
        *slot = shape;
        slot->used = ++graphs.clock;
        return false;
    }
    slot->used = ++graphs.clock;
    return exec.replay_batch_graph(
        count,
        [&] {
            if (!graphs.scratch)
                graphs.scratch = std::make_unique<BatchGraphScratch>(model.device);
            graphs.scratch->prepare(count);
        },
        [&] {
            std::array<BatchGraphLane, decoder_batch_max_lanes> cap;
            for (int i = 0; i < shape.width; ++i) {
                const bool sp =
                    (shape.split & (std::uint32_t{1} << static_cast<unsigned>(i))) != 0U;
                cap[i] = {
                    &graph_work(*graphs.scratch, i),
                    &graphs.scratch->device_bindings->lanes[i],
                    sp ? BatchGraphAttention::split : BatchGraphAttention::direct,
                    graphs.scratch->device_bindings,
                };
            }
            model.capture_batch_decode(cap.data(), shape.width, stream);
        },
        [&] { return upload_decode_bindings(graphs, lanes, count, stream); },
        static_cast<int>(slot - beg));
}

DecodeRun run_decode_lanes(const DecoderModel& model, Allocations& exec, DecodeGraphs& graphs,
                           const ForwardLane* lanes, int count, bool cuda_graphs, bool graph_step) {
    DecodeRun run;
    if (count == 0)
        return run;
    auto* const stream = exec.stream();
    if (cuda_graphs && graph_step &&
        replay_decode_graph(model, exec, graphs, lanes, count, stream)) {
        for (int i = 0; i < count; ++i) {
            run.ready[i] = &graph_work(*graphs.scratch, i);
            run.graphed |= std::uint64_t{1} << static_cast<unsigned>(i);
        }
        return run;
    }
    model.forward(lanes, count, stream);
    return run;
}

void record_wide_candidate(const BatchStorage& st, const Lane& lane, unsigned slot,
                           const BudgetLane& job, WideMtpCandidates& wide, bool tp) {
    if (!lane.draft || lane.remaining_output() <= 1)
        return;
    const auto bit = std::uint32_t{1} << slot;
    wide.speculative |= bit;
    if (tp && lane.sampling && !lane.options.constraint)
        wide.sampled |= bit;
    if (st.verification_graph && !lane.options.eager)
        wide.replay |= bit;
    if (job.proposals == decoder_batch_max_mtp_steps &&
        lane.remaining_output() >= target_verify_max_rows && !lane.options.constraint &&
        !lane.sampling && lane.options.top_logits == 0 &&
        lane.progress.generated >= lane.options.min_new_tokens &&
        (!tp || lane.options.generated_top_logprobs < 0)) {
        wide.eligible |= bit;
        ++wide.eligible_count;
    }
}

StepPlan plan_step(const BatchStorage& st, std::span<const bool> selected,
                   std::span<const int> priority, int budget, bool chunked, WideMtpCandidates* wide,
                   bool tp) {
    std::array<BudgetLane, decoder_batch_max_lanes> work{};
    for (int s = 0; s < static_cast<int>(selected.size()); ++s) {
        const auto& lane = st.slots[s];
        if (!selected[s] || !lane || !lane->request || lane->restored_prompt)
            continue;
        const bool pref = lane->remaining_prompt() != 0;
        work[s] = pref ? BudgetLane{chunked ? lane->prefill_rows() : 1}
                       : BudgetLane{0, std::max(0, lane->proposals()), true};
        if ((wide != nullptr) && work[s].decode)
            record_wide_candidate(st, *lane, static_cast<unsigned>(s), work[s], *wide, tp);
    }
    StepPlan plan;
    int unused = budget != 0 ? budget : prefill_chunk_rows;
    const bool metered = budget != 0;
    for (const int s : priority) {
        if (!work[s].decode)
            continue;
        plan.decode[s] = std::min(unused, metered ? 1 + work[s].proposals : 1);
        unused -= plan.decode[s];
        if (unused == 0)
            return plan;
    }
    for (const int s : priority) {
        plan.prefill[s] = std::min(unused, work[s].prefill);
        unused -= plan.prefill[s];
        if (unused == 0)
            break;
    }
    return plan;
}

void group_replay_packets(const PrefillRows& decode, const WideMtpCandidates& cand,
                          WideMtpGroups& groups) {
    if (cand.replay == 0)
        return;
    std::array<int, decoder_batch_max_lanes> slots{};
    int count = 0;
    for (int s = 0; s < decoder_batch_max_lanes; ++s)
        if (decode[s] != 0 && ((cand.speculative >> static_cast<unsigned>(s)) & 1U) != 0)
            slots[count++] = s;
    int pending = 0;
    int start = 0;
    const auto flush = [&] {
        if (pending > decoder_batch_max_mtp_lanes) {
            groups.width[start] = static_cast<std::uint8_t>(pending);
            groups.replay |= std::uint32_t{1} << static_cast<unsigned>(start);
        }
        pending = 0;
    };
    for (int first = 0; first < count;) {
        const int s = slots[first];
        const int packed = groups.width[s];
        const int w = packed != 0 ? packed : std::min(count - first, decoder_batch_max_mtp_lanes);
        const bool rep = packed == 0 &&
                         std::all_of(slots.begin() + first, slots.begin() + first + w, [&](int l) {
                             return ((cand.replay >> static_cast<unsigned>(l)) & 1U) != 0;
                         });
        if (rep) {
            if (pending == 0)
                start = s;
            pending += w;
        } else {
            flush();
        }
        first += w;
    }
    flush();
}

void pack_sampled_groups(const PrefillRows& decode, std::uint32_t sampled, WideMtpGroups& groups,
                         int limit) {
    groups.sampled = true;
    if (limit <= decoder_batch_max_mtp_lanes)
        return;
    int first = 0;
    int w = 0;
    const auto flush = [&] {
        if (w > decoder_batch_max_mtp_lanes) {
            groups.width[first] = static_cast<std::uint8_t>(w);
            groups.largest = std::max(groups.largest, w);
        }
        w = 0;
    };
    for (int s = 0; s < decoder_batch_max_lanes; ++s) {
        if (decode[s] == 0 || (sampled & (std::uint32_t{1} << static_cast<unsigned>(s))) == 0)
            continue;
        if (w == 0)
            first = s;
        if (++w == limit)
            flush();
    }
    flush();
}

void pack_eligible_groups(const PrefillRows& decode, const WideMtpCandidates& cand, int limit,
                          WideMtpGroups& groups) {
    std::array<int, max_wide_mtp_lanes / wide_mtp_lanes> starts{};
    int pending = 0;
    const auto flush = [&] {
        for (int i = 0; i < pending;) {
            int w = limit;
            while (w > (pending - i) * wide_mtp_lanes)
                w /= 2;
            groups.width[starts[i]] = static_cast<std::uint8_t>(w);
            groups.largest = std::max(groups.largest, w);
            i += w / wide_mtp_lanes;
        }
        pending = 0;
    };
    int first = 0;
    int count = 0;
    bool elig = true;
    for (int s = 0; s < decoder_batch_max_lanes; ++s) {
        const auto bit = std::uint32_t{1} << static_cast<unsigned>(s);
        if (((cand.speculative & bit) == 0U) || decode[s] == 0)
            continue;
        if (count == 0)
            first = s;
        elig &= decode[s] == decoder_batch_max_mtp_steps + 1 && ((cand.eligible & bit) != 0U);
        ++count;
        if (!elig && count % decoder_batch_max_mtp_lanes == 0) {
            flush();
        } else if (count == wide_mtp_lanes) {
            starts[pending++] = first;
            if (pending * wide_mtp_lanes == limit)
                flush();
        } else {
            continue;
        }
        count = 0;
        elig = true;
    }
    flush();
}

WideMtpGroups wide_mtp_groups(const PrefillRows& decode, const WideMtpCandidates& cand, int limit) {
    WideMtpGroups groups;
    if (cand.sampled != 0 && cand.sampled == cand.speculative) {
        pack_sampled_groups(decode, cand.sampled, groups, limit);
        return groups;
    }
    if (limit >= wide_mtp_lanes && cand.eligible_count >= wide_mtp_lanes)
        pack_eligible_groups(decode, cand, limit, groups);
    group_replay_packets(decode, cand, groups);
    return groups;
}

bool prepare_wide_mtp(DecoderBatch::State& st, int lanes) {
    if (st.wide_mtp_capacity >= lanes)
        return true;
    constexpr auto per_lane = static_cast<std::size_t>(target_verify_max_rows) * intermediate_size;
    const auto bytes = lanes * per_lane;
    const auto cur = st.wide_mtp_capacity * per_lane;
    if (st.residency.resident() && available_device_bytes() < decoder_shared_reserve + bytes - cur)
        return false;
    check(cudaPeekAtLastError(), "Check CUDA status before allocating verification scratch");
    if (st.wide_mtp_activation != nullptr) {
        st.execution.free_block(st.wide_mtp_activation, cur);
        st.draft_depth.activation = nullptr;
        st.wide_mtp_activation = nullptr;
        st.wide_mtp_capacity = 0;
    }
    try {
        st.wide_mtp_activation = st.execution.allocate<std::uint8_t>(bytes);
        st.wide_mtp_capacity = lanes;
        return true;
    } catch (const CudaError& err) {
        if (err.status != cudaErrorMemoryAllocation)
            throw;
        const auto pend = cudaGetLastError();
        if (pend != cudaErrorMemoryAllocation)
            check(pend, "Check CUDA status before smaller verification fallback");
        return false;
    }
}

WideMtpGroups prepare_wide_groups(DecoderBatch::State& st, const PrefillRows& decode,
                                  const WideMtpCandidates& cand, bool& contains_mtp) {
    auto groups = wide_mtp_groups(decode, cand, st.wide_mtp_limit);
    if (st.tp != nullptr) {
        contains_mtp = groups.largest > 0;
        if (groups.largest != 0 && !groups.sampled)
            prepare_wide_mtp(st, groups.largest);
        return groups;
    }
    while (groups.largest != 0) {
        contains_mtp = true;
        if (prepare_wide_mtp(st, groups.largest))
            break;
        st.wide_mtp_limit = groups.largest / 2;
        groups = wide_mtp_groups(decode, cand, st.wide_mtp_limit);
    }
    return groups;
}

void score_lane(DecoderBatch::State& st, int slot, Lane& lane, Workspace& work, bool ready,
                bool decode) {
    auto* const s = st.execution.stream();
    if (!ready)
        st.model.compute_logits(work, s, decode);
    const auto* adj =
        lane.options.adjusts_logits(lane.progress.generated) ? &st.adjusted_workspace : nullptr;
    if (lane.options.generated_top_logprobs >= 0) {
        const bool rep = lane.options.repetition_penalty != 1;
        auto* rb = st.logprob_readback + slot;
        if (adj != nullptr)
            adj->select(*lane.request, work, lane.options, nullptr, nullptr,
                        lane.progress.generated, lane.progress.last_token, s, rep ? rb : nullptr);
        if (!rep)
            check(enqueue_generated_logprobs(
                      work.logits, vocab_size, work.argmax, lane.options.generated_top_logprobs,
                      st.logprob_workspace, rb, s, (adj != nullptr) ? adj->logits : nullptr),
                  "Score token");
        return;
    }
    if ((adj == nullptr) && lane.sampling && (st.sampling_workspace == nullptr))
        st.sampling_workspace = st.execution.allocate<std::byte>(sampling_workspace_bytes());
    if ((adj == nullptr) && lane.options.constraint)
        st.constraint_workspace.allocate(st.execution, lane.options.constraint->uses_wide_mask());
    lane.progress.select(*lane.request, work, lane.options, st.constraint_workspace,
                         lane.sampling ? &*lane.sampling : nullptr, st.sampling_workspace, s, adj);
}

void run_prefill(DecoderBatch::State& st, const PrefillRows& rows, DecoderBatchStepStats& stats,
                 const DecoderBatch::State::PrefillCheckpointBatch& cps) {
    auto* const s = st.execution.stream();
    std::array<PrefillGrant, decoder_batch_max_lanes> grants;
    std::array<PrefillGrant, decoder_batch_max_lanes> peer_grants;
    std::array<PromptLogprobCapture, decoder_batch_max_lanes> caps{};
    int n = 0;
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (rows[slot] == 0)
            continue;
        auto& lane = require_opt(st.storage->slots[slot]);
        const int pos = lane.progress.position;
        if (lane.options.score_prompt)
            caps[n] = {
                &lane.prompt,
                &lane.prompt_logprobs,
                st.logprob_readback,
                st.logprob_workspace,
                lane.options.generated_top_logprobs,
                lane.options.prompt_logprob_start,
            };
        const int tile = std::min(rows[slot], batch_prefill_tile_rows);
        grants[n] = {
            lane.request.get(),
            lane.prompt.data() + pos,
            pos,
            rows[slot],
            tile,
            lane.remaining_prompt(),
            lane.draft.get(),
            lane.media ? &lane.media_prefill : nullptr,
            lane.options.score_prompt ? &caps[n] : nullptr,
        };
        if (const int ep = cps.counts[slot])
            grants[n].checkpoints = {cps.local[slot].data(), ep};
        if (st.tp_driver) {
            peer_grants[n] = {
                lane.peer_request.get(), lane.prompt.data() + pos, pos,     rows[slot], tile,
                lane.remaining_prompt(), lane.peer_draft.get(),    nullptr, nullptr,
            };
            peer_grants[n].checkpoints = {cps.peer[slot].data(), cps.counts[slot]};
        }
        ++n;
    }
    if (st.tp_driver)
        st.tp_driver->prefill(grants.data(), peer_grants.data(), n, s, stats);
    else
        st.model.prefill_grants(grants.data(), n, s, stats);
}

int collect_rounds(DecoderBatch::State& st, const PrefillRows& vrows, int& next_slot,
                   SpeculativeWave& wave, const WideMtpGroups& groups) {
    auto* const s = st.execution.stream();
    constexpr int pkt = decoder_batch_max_mtp_lanes;
    int lim = pkt;
    int n = 0;
    while (next_slot < st.options.max_lanes && n < lim) {
        const int slot = next_slot++;
        const int rows = vrows[slot];
        if (rows == 0)
            continue;
        if (n == 0)
            lim = std::max(pkt, static_cast<int>(groups.width[slot]));
        auto& lane = require_opt(st.storage->slots[slot]);
        const int cap = lane.proposals() + 1;
        if (!lane.verification)
            lane.verification = std::make_unique<TargetVerification>(
                *lane.request, lane.capacity(), lane.progress.position, cap, s, nullptr,
                lane.options.generated_top_logprobs, st.tp != nullptr);
        if (st.tp_driver)
            st.tp_driver->prepare_peer_verification(lane, lane.progress.position, cap);
        if (lane.options.constraint) {
            if (!lane.constraint_round)
                lane.constraint_round.emplace(*lane.request, *lane.options.constraint, cap);
            lane.constraint_round->begin(lane.progress.constraint, lane.remaining_output());
        }
        auto& r = wave.rounds[n];
        r = {
            lane.draft.get(),
            lane.verification.get(),
            lane.request.get(),
            lane.constraint_round ? &*lane.constraint_round : nullptr,
            lane.sampling ? &*lane.sampling : nullptr,
            {lane.progress.last_token},
            lane.progress.position,
            lane.progress.generated,
            lane.remaining_output(),
            rows - 1,
        };
        r.media = lane.media ? &lane.media_prefill : nullptr;
        if (lane.progress.generated < lane.options.min_new_tokens) {
            r.minimum_options = &lane.options;
            r.adjustment = &st.adjusted_workspace;
        }
        if (st.tp_driver)
            wave.peer_rounds[n] = DecoderBatch::TpDriver::peer_round(lane, rows - 1);
        wave.slots[n++] = slot;
    }
    return n;
}

void commit_verification(DecoderBatch::State& st, MtpRound* rounds, const int* slots,
                         MtpRound const* peer_rounds, int size, Steps& results,
                         DecoderBatchStepStats& stats, cudaStream_t s) {
    std::array<DraftRepairs, draft_projection_rows> repairs{};
    for (int i = 0; i < size; ++i) {
        auto& r = rounds[i];
        const int slot = slots[i];
        stats.verification_rows += r.rows();
        auto* rep =
            st.tp_driver || (size > 1 && r.constraint == nullptr) ? repairs[i].data() : nullptr;
        auto& lane = require_opt(st.storage->slots[slot]);
        lane.finish_round(r, results[slot], s, st.no_cancel, rep);
        if (st.tp_driver)
            st.tp_driver->commit_peer_round(lane, r);
    }
    if (st.tp_driver) {
        st.tp_driver->repair(rounds, repairs.data(), peer_rounds, size, s);
    } else if (size > decoder_batch_max_mtp_lanes && (st.wide_mtp_activation != nullptr)) {
        MtpDraftRequest::repair_wave(repairs.data(), size,
                                     reinterpret_cast<Bf16*>(st.wide_mtp_activation), s);
    } else {
        for (int l = 0; l < size; l += decoder_batch_max_mtp_lanes)
            MtpDraftRequest::repair_wave(
                repairs.data() + l, std::min(size - l, decoder_batch_max_mtp_lanes), nullptr, s);
    }
    stats.verification_lanes += size;
}

bool verify_packet(DecoderBatch::State& st, SpeculativeWave& wave, int first, int size,
                   std::uint8_t* act, DecoderBatchStepStats& stats) {
    const bool cap =
        std::none_of(wave.slots.begin() + first, wave.slots.begin() + first + size,
                     [&](int slot) { return require_opt(st.storage->slots[slot]).options.eager; });
    auto* const s = st.execution.stream();
    auto* g = st.storage->verification_graph && cap ? &*st.storage->verification_graph : nullptr;
    auto* r = wave.rounds.data() + first;
    const bool rep =
        st.tp_driver
            ? st.tp_driver->verify(r, wave.peer_rounds.data() + first, size, s,
                                   st.constraint_workspace, st.sampling_workspace,
                                   st.logprob_workspace, st.storage->tc_vocab.get(),
                                   st.options.tp_verification_graphs && cap)
            : st.model.verify_mtp(r, size, st.constraint_workspace, st.sampling_workspace, s, g,
                                  st.storage->tc_vocab.get(), act, st.logprob_workspace);
    if (rep)
        for (int i = first; i < first + size; ++i)
            stats.verification_graph_slots |= std::uint32_t{1}
                                              << static_cast<unsigned>(wave.slots[i]);
    return rep;
}

int wave_commit_width(const DecoderBatch::State& st, const SpeculativeWave& w, int width) {
    if (st.tp_driver)
        return std::min(width, draft_projection_rows);
    if (width >= draft_projection_rows)
        return draft_projection_rows;
    if (w.depth_scoring && width == wide_mtp_lanes)
        return width;
    return decoder_batch_max_mtp_lanes;
}

void verify_and_commit_wave(DecoderBatch::State& st, SpeculativeWave& w,
                            const WideMtpGroups& groups, Steps& results,
                            DecoderBatchStepStats& stats, cudaStream_t s) {
    constexpr int pkt = decoder_batch_max_mtp_lanes;
    w.joined_sampled = groups.sampled && w.count > pkt;
    const auto commit = [&](int first, int sz) {
        commit_verification(st, w.rounds.data() + first, w.slots.data() + first,
                            w.peer_rounds.data() + first, sz, results, stats, s);
    };
    if (w.joined_replay || w.joined_sampled) {
        const bool rep = verify_packet(st, w, 0, w.count, nullptr, stats);
        for (int first = 0; first < w.count; first += pkt) {
            const int width = std::min(w.count - first, pkt);
            if (!rep && !w.joined_sampled)
                verify_packet(st, w, first, width, nullptr, stats);
            commit(first, width);
        }
        return;
    }
    const auto is_full = [](const MtpRound* r, int n) {
        return std::all_of(r, r + n,
                           [](const auto& x) { return x.rows() == target_verify_max_rows; });
    };
    const int max_wide = (st.tp != nullptr) ? wide_mtp_lanes * 2 : max_wide_mtp_lanes;
    const bool tp_ok =
        (st.tp == nullptr) || w.count == wide_mtp_lanes || w.count == wide_mtp_lanes * 2;
    const bool full =
        w.count > pkt && w.count <= max_wide && tp_ok && is_full(w.rounds.data(), w.count);
    for (int first = 0; first < w.count;) {
        int width = std::min(w.count - first, pkt);
        if (full) {
            width = w.count;
        } else if (first % wide_mtp_lanes == 0 && w.count - first >= wide_mtp_lanes &&
                   is_full(w.rounds.data() + first, wide_mtp_lanes)) {
            width = wide_mtp_lanes;
        }
        verify_packet(st, w, first, width, width > pkt ? st.wide_mtp_activation : nullptr, stats);
        const int cw = wave_commit_width(st, w, width);
        for (int next = 0; next < width; next += cw)
            commit(first + next, std::min(width - next, cw));
        first += width;
    }
}

void speculate_group(DecoderBatch::State& st, const PrefillRows& vrows, int& next_slot,
                     Steps& results, DecoderBatchStepStats& stats, const WideMtpGroups& groups) {
    auto* const s = st.execution.stream();
    SpeculativeWave w;
    w.count = collect_rounds(st, vrows, next_slot, w, groups);
    if (w.count == 0)
        return;
    w.joined_replay = ((groups.replay >> static_cast<unsigned>(w.slots[0])) & 1U) != 0;
    const bool together =
        !w.joined_replay && (w.count >= draft_projection_rows ||
                             (w.count == wide_mtp_lanes && (st.wide_mtp_activation != nullptr)));
    w.depth_scoring = !st.tp_driver && together &&
                      MtpDraftRequest::prepare_depth(*w.rounds.front().draft, st.draft_depth,
                                                     st.wide_mtp_activation, false, s);
    bool ok = true;
    if (st.tp_driver)
        ok = st.tp_driver->propose(w.rounds.data(), w.peer_rounds.data(), w.count, s,
                                   st.constraint_workspace, st.no_cancel);
    else if (w.depth_scoring)
        MtpRound::propose_depth(w.rounds.data(), w.count, st.draft_depth, s);
    else
        ok = MtpRound::propose_packets(w.rounds.data(), w.count, st.constraint_workspace, s,
                                       st.no_cancel);
    if (!ok) {
        check(cudaStreamSynchronize(s), "Complete cancelled MTP draft wave");
        for (int i = 0; i < w.count; ++i) {
            results[w.slots[i]].mtp_drafted_tokens = w.rounds[i].drafted;
            results[w.slots[i]].finish_reason = DecoderFinishReason::cancelled;
        }
        return;
    }
    verify_and_commit_wave(st, w, groups, results, stats, s);
}

void seed_lane_draft_if_behind(const DecoderBatch::State& st, Lane& lane, int token,
                               cudaStream_t s) {
    if (!lane.draft || lane.progress.position <= lane.draft->valid_prefix())
        return;
    const int pos = lane.progress.position - 1;
    if (st.tp_driver)
        st.tp_driver->seed_draft(lane, pos, token, s);
    else
        st.model.seed_draft(lane.request->work, *lane.draft, pos, token, s,
                            lane.media ? &lane.media_prefill : nullptr);
}

void enqueue_lane_decode_or_single(const DecoderBatch::State& st, Lane& lane, int slot,
                                   StepLanes& lanes, bool decode, cudaStream_t s, int pref) {
    if (decode) {
        if (lane.resident_prefix) {
            if (st.tp_driver)
                seed_lane_draft_if_behind(st, lane, lane.progress.last_token, s);
            lane.record_decode_input(s);
        }
        lanes.packed_slots[slot] = lanes.count;
        lanes.work[lanes.count++] = lane.input();
        if (st.tp_driver)
            lanes.peer_work[lanes.count - 1] = DecoderBatch::TpDriver::mirror_lane(
                lanes.work[lanes.count - 1], lane.peer_request.get());
        return;
    }
    if (pref == 1) {
        lanes.single_prefill[lanes.single_count++] = lane.input();
        if (st.tp_driver)
            lanes.peer_single[lanes.single_count - 1] = DecoderBatch::TpDriver::mirror_lane(
                lanes.single_prefill[lanes.single_count - 1], lane.peer_request.get());
    }
}

void collect_slot_lane(const DecoderBatch::State& st, int slot, Lane& lane,
                       const PrefillRows& decode, const DecoderBatchStepStats& stats,
                       DecoderBatchStep& res, StepLanes& lanes, cudaStream_t s) {
    if (lane.restored_prompt) {
        lanes.scoring[slot] = lane.request.get();
        return;
    }
    const int rem = lane.remaining_prompt();
    const int pref = stats.prefill_rows[slot];
    const int dec =
        st.options.max_num_batched_tokens != 0 || rem != 0 ? decode[slot] : lane.proposals() + 1;
    if (pref == 0 && dec == 0)
        return;
    if (lane.options.incremental_kv) {
        const int grow = lane.progress.position + std::max(pref, dec);
        lane.request->grow_kv(grow, lane.progress.position, s);
        if (st.tp_driver && lane.peer_request)
            st.tp_driver->grow_peer_kv(lane, grow, lane.progress.position);
    }
    res.decode = rem == 0;
    lanes.contains_mtp = lanes.contains_mtp || lane.draft != nullptr;
    if (pref != 0)
        seed_lane_draft_if_behind(st, lane, lane.prompt[lane.progress.position], s);
    if (res.decode && lane.draft && lane.remaining_output() > 1) {
        lanes.speculative[slot] = dec;
        return;
    }
    res.mtp_boundary = res.decode && lane.draft != nullptr;
    enqueue_lane_decode_or_single(st, lane, slot, lanes, res.decode, s, pref);
    if (pref == rem && (lane.options.max_new_tokens > 0 || lane.options.label_token_ids))
        lanes.scoring[slot] = lane.request.get();
}

void collect_step_lanes(const DecoderBatch::State& st, const Selection& selected,
                        const PrefillRows& decode, const DecoderBatchStepStats& stats,
                        Steps& results, StepLanes& lanes) {
    auto* const s = st.execution.stream();
    lanes.packed_slots.fill(-1);
    for (int slot = 0; slot < st.options.max_lanes; ++slot) {
        auto& active = st.storage->slots[slot];
        if (selected[slot] && active && active->request)
            collect_slot_lane(st, slot, *active, decode, stats, results[slot], lanes, s);
    }
}

bool enqueue_step_scores(DecoderBatch::State& st, const StepLanes& lanes, const DecodeRun& run,
                         Steps& results, DecoderBatchStepStats& stats, cudaStream_t s) {
    bool scored = false;
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        auto* req = lanes.scoring[slot];
        if (req == nullptr)
            continue;
        auto& lane = require_opt(st.storage->slots[slot]);
        const int idx = lane.restored_prompt ? -1 : lanes.packed_slots[slot];
        auto* ready = idx < 0 ? nullptr : run.ready[idx];
        if (lane.options.label_token_ids)
            st.model.enqueue_label_logits(*req, s);
        else
            score_lane(st, slot, lane, (ready != nullptr) ? *ready : req->work, ready != nullptr,
                       results[slot].decode);
        scored = true;
        if (idx >= 0 && ((run.graphed >> static_cast<unsigned>(idx)) & 1U) != 0)
            stats.graph_slots |= std::uint32_t{1} << static_cast<unsigned>(slot);
    }
    return scored;
}

void read_step_scores(const DecoderBatch::State& st, const StepLanes& lanes, Steps& results) {
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (lanes.scoring[slot] == nullptr)
            continue;
        const auto& lane = require_opt(st.storage->slots[slot]);
        if (lane.options.label_token_ids) {
            collect_label_score(lane.request->memory.transfers().logits,
                                *lane.options.label_token_ids, results[slot]);
            continue;
        }
        try {
            const int top = lane.options.generated_top_logprobs;
            if (top >= 0) {
                const auto& rb = st.logprob_readback[slot];
                results[slot].generated_logprobs = collect_generated_logprobs(rb, top);
                results[slot].token = rb.selected.token_id;
            } else {
                results[slot].token = read_token(*lanes.scoring[slot],
                                                 lane.sampling || lane.progress.generated <
                                                                      lane.options.min_new_tokens,
                                                 lane.options.constraint != nullptr);
            }
        } catch (const DecoderSamplingError&) {
            results[slot].sampling_failed = true;
        } catch (const DecoderConstraintError&) {
            results[slot].constraint_failed = true;
        }
    }
}

void submit_step(DecoderBatch::State& st, const Selection& selected, const PrefillRows& decode,
                 Steps& results, DecoderBatchStepStats& stats, bool& contains_mtp,
                 const WideMtpGroups& groups) {
    StepLanes lanes;
    auto cps = st.prepare_prefill_checkpoints(stats.prefill_rows);
    const int max_rows = *std::max_element(stats.prefill_rows.begin(), stats.prefill_rows.end());
    collect_step_lanes(st, selected, decode, stats, results, lanes);
    contains_mtp = lanes.contains_mtp;
    auto* const s = st.execution.stream();
    try {
        const bool reg = lanes.count >= 1 && lanes.count <= decoder_batch_max_lanes;
        bool cap = st.options.cuda_graphs;
        for (int slot = 0; cap && slot < st.options.max_lanes; ++slot)
            if (lanes.packed_slots[slot] >= 0)
                cap = !require_opt(st.storage->slots[slot]).options.eager;
        DecodeRun run{};
        if (st.tp_driver) {
            st.tp_driver->forward_decode(lanes.work.data(), lanes.peer_work.data(), lanes.count, s,
                                         reg, cap && reg, run);
            st.tp_driver->forward_single(lanes.single_prefill.data(), lanes.peer_single.data(),
                                         lanes.single_count, s);
        } else {
            run = run_decode_lanes(st.model, st.execution, st.storage->decode_graphs,
                                   lanes.work.data(), lanes.count, cap, reg);
            if (lanes.single_count != 0)
                st.model.forward(lanes.single_prefill.data(), lanes.single_count, s);
        }
        if (max_rows != 0)
            run_prefill(st, stats.prefill_rows, stats, cps);
        const bool scored = enqueue_step_scores(st, lanes, run, results, stats, s);
        stats.constraint_workspace_bytes = st.constraint_workspace.bytes();
        for (int next = 0; lanes.contains_mtp && next < st.options.max_lanes;)
            speculate_group(st, lanes.speculative, next, results, stats, groups);
        stats.sampling_workspace_bytes =
            (st.sampling_workspace != nullptr) ? sampling_workspace_bytes() : 0;
        if (stats.verification_lanes == 0 && (lanes.count != 0 || max_rows != 0 || scored))
            check(cudaStreamSynchronize(s), "Complete decoder batch step");
        read_step_scores(st, lanes, results);
        st.publish_resident_prefill(stats.prefill_rows, cps);
    } catch (...) {
        if (st.prefix_pool) {
            if (st.tp_driver && !st.tp_driver->sync_peer_stream()) {
                st.prefix_pool->quarantine();
                st.disable();
                throw;
            }
            st.drain("Fence failed prefill checkpoint writes");
        }
        throw;
    }
}

void finalize_step_lanes(DecoderBatch::State& st, const Selection& requested,
                         const DecoderBatchStepStats& cur, Steps& results) {
    auto& slots = st.storage->slots;
    for (int s = 0; s < decoder_batch_max_lanes; ++s) {
        auto& active = slots[s];
        if (!requested[s] || !active)
            continue;
        auto& res = results[s];
        if (res.sampling_failed || res.constraint_failed) {
            st.retire(active);
            continue;
        }
        if (!active->request) {
            res.finish_reason = DecoderFinishReason::length;
            continue;
        }
        const int rows = cur.prefill_rows[s];
        if (res.mtp_verified_rows != 0 || res.finish_reason == DecoderFinishReason::cancelled ||
            (!active->restored_prompt && !res.decode && rows == 0))
            continue;
        st.prefix_stats.prefill_tokens += rows;
        st.prefix_stats.gqa_computed_tokens += std::clamp(
            active->progress.position + rows - active->request->cached_gqa_tokens, 0, rows);
        if (res.token)
            res.finish_reason = active->progress.commit_single(active->options, *res.token);
        if (!std::exchange(active->restored_prompt, false))
            active->progress.advance(std::max(1, rows));
        if (active->options.score_prompt && active->remaining_prompt() == 0 && !res.decode)
            finish_prompt_logprobs(active->options, active->prompt_logprobs, res);
    }
}

void retire_finished_lanes(const DecoderBatch::State& st, const Selection& requested,
                           Steps& results) {
    auto& slots = st.storage->slots;
    for (int s = 0; s < st.options.max_lanes; ++s) {
        auto& lane = slots[s];
        auto& res = results[s];
        if (!requested[s] || !lane || !res.finish_reason)
            continue;
        if (lane->resident_prefix && res.finish_reason != DecoderFinishReason::cancelled &&
            lane->options.claim_completion && !lane->options.claim_completion())
            res.finish_reason = DecoderFinishReason::cancelled;
        st.retire(lane,
                  lane->resident_prefix && res.finish_reason != DecoderFinishReason::cancelled);
    }
}
}

Steps DecoderBatch::State::advance(const Selection& requested, std::span<const int> priority,
                                   bool chunked, DecoderBatchStepStats* stats) {
    require_ready();
    bool contains_mtp = false;
    try {
        DeviceScope dev(model.device);
        auto& slots = storage->slots;
        for (int s = 0; s < options.max_lanes; ++s) {
            if (!requested[s] || !slots[s])
                continue;
            auto& lane = require_opt(slots[s]);
            if (lane.remaining_prompt() != 0 && lane.resident_prefix &&
                lane.prefill_endpoint_count < 0)
                plan_prefill_checkpoints(lane);
        }
        Steps results{};
        DecoderBatchStepStats cur;
        WideMtpCandidates wide;
        const auto plan = plan_step(
            *storage, std::span<const bool>(requested.data(), options.max_lanes), priority,
            options.max_num_batched_tokens, chunked,
            (wide_mtp_limit >= wide_mtp_lanes || storage->verification_graph) ? &wide : nullptr,
            tp != nullptr);
        cur.prefill_rows = plan.prefill;
        const auto live_before = (stats != nullptr) ? request_bytes(*storage) : 0;
        const auto groups = prepare_wide_groups(*this, plan.decode, wide, contains_mtp);
        submit_step(*this, requested, plan.decode, results, cur, contains_mtp, groups);
        if (stats != nullptr)
            cur.peak_request_bytes =
                std::max(live_before + cur.prefill_workspace_bytes, request_bytes(*storage));
        finalize_step_lanes(*this, requested, cur, results);
        retire_finished_lanes(*this, requested, results);
        dev.restore();
        if (stats != nullptr) {
            for (int s = 0; s < options.max_lanes; ++s) {
                cur.target_rows += cur.prefill_rows[s];
                if (results[s].decode)
                    cur.target_rows += std::max(1, results[s].mtp_verified_rows);
            }
            *stats = cur;
        }
        return results;
    } catch (const CheckpointLoanError&) {
        disable();
        throw;
    } catch (const CudaError& err) {
        fail_step(!CudaError::terminal(err.status) && contains_mtp);
        throw;
    } catch (...) {
        fail_step(contains_mtp);
        throw;
    }
}
}
