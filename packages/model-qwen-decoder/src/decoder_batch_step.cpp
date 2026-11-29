#include "sglang/runtime/execution/decoder_batch_state.h"

#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_prefill.h"
#include "sglang/decoder_sampling.h"
#include "sglang/prefill_fp8.h"
#include "sglang/text/decoder_logprobs.h"

#include <algorithm>
#include <utility>

namespace sglang {

static_assert(decoder_batch_max_mtp_steps + 1 == target_verify_max_rows);

namespace {

template <typename Optional> decltype(auto) require_lane(Optional& lane) {
    if (!lane)
        throw std::bad_optional_access{};
    return *lane;
}

}

void DecoderBatch::State::score(int slot, Lane& lane, Workspace& work, bool logits_ready,
                                bool decode) {
    auto* const stream = execution.stream();
    if (!logits_ready)
        model.compute_logits(work, stream, decode);
    const auto* adjusted =
        lane.options.adjusts_logits(lane.progress.generated) ? &adjusted_workspace : nullptr;
    if (lane.options.generated_top_logprobs >= 0) {
        const bool repetition = lane.options.repetition_penalty != 1;
        auto* readback = logprob_readback + slot;
        if (adjusted != nullptr) {
            adjusted->select(*lane.request, work, lane.options, nullptr, nullptr,
                             lane.progress.generated, lane.progress.last_token, stream,
                             repetition ? readback : nullptr);
        }
        if (repetition)
            return;
        check(enqueue_generated_logprobs(work.logits, vocab_size, work.argmax,
                                         lane.options.generated_top_logprobs, logprob_workspace,
                                         readback, stream,
                                         adjusted != nullptr ? adjusted->logits : nullptr),
              "Score token");
        return;
    }
    if (adjusted == nullptr && lane.sampling && sampling_workspace == nullptr) {
        sampling_workspace = execution.allocate<std::byte>(sampling_workspace_bytes());
    }
    if (adjusted == nullptr && lane.options.constraint) {
        constraint_workspace.allocate(execution, lane.options.constraint->uses_wide_mask());
    }
    lane.progress.select(*lane.request, work, lane.options, constraint_workspace,
                         lane.sampling ? &*lane.sampling : nullptr, sampling_workspace, stream,
                         adjusted);
}

void DecoderBatch::State::submit(const Selection& selected, const PrefillRows& decode,
                                 Steps& results, DecoderBatchStepStats& stats, bool& contains_mtp,
                                 CheckpointRows* checkpoint_rows,
                                 const WideMtpGroups& wide_groups) {
    StepLanes lanes;
    auto checkpoints = prepare_prefill_checkpoints(stats.prefill_rows);
    const int max_rows = *std::max_element(stats.prefill_rows.begin(), stats.prefill_rows.end());
    if (max_rows == 0 && (checkpoints.blocked_resident || checkpoints.blocked_pool != nullptr) &&
        std::none_of(decode.begin(), decode.end(), [](int rows) { return rows != 0; })) {
        if (checkpoints.blocked_resident) {
            prefix_pool->wait_for_checkpoint();
        } else {
            checkpoints.blocked_pool->wait_available(checkpoints.blocked_capacity,
                                                     checkpoints.blocked_count);
        }
    }
    collect_step_lanes(selected, decode, stats, results, checkpoint_rows, lanes);
    contains_mtp = lanes.contains_mtp;
    try {
        dispatch_step_lanes(lanes, max_rows, results, stats, checkpoint_rows, wide_groups,
                            checkpoints);
        publish_resident_prefill(stats.prefill_rows, checkpoints);
    } catch (...) {
        if (prefix_pool) {
            if (tp_driver && !tp_driver->sync_peer_stream()) {
                prefix_pool->quarantine();
                disable();
                throw;
            }
            drain("Fence failed prefill checkpoint writes");
        }
        throw;
    }
}

void DecoderBatch::State::collect_step_lanes(const Selection& selected, const PrefillRows& decode,
                                             const DecoderBatchStepStats& stats, Steps& results,
                                             CheckpointRows* checkpoint_rows, StepLanes& lanes) {
    auto& slots = storage->slots;
    lanes.packed_slots.fill(-1);
    for (int slot = 0; slot < options.max_lanes; ++slot) {
        auto& active = slots[slot];
        if (!selected[slot] || !active.has_value() || !active->request) {
            continue;
        }
        collect_step_lane(*active, slot, {stats.prefill_rows[slot], decode[slot]}, results[slot],
                          checkpoint_rows, lanes);
    }
}

void DecoderBatch::State::collect_step_lane(Lane& lane, int slot, LaneStepRows rows,
                                            DecoderBatchStep& result,
                                            CheckpointRows* checkpoint_rows,
                                            StepLanes& lanes) const {
    auto* const stream = execution.stream();
    if (lane.restored_prompt) {
        lanes.scoring[slot] = lane.request.get();
        return;
    }
    const int remaining = lane.remaining_prompt();
    const int decode_rows =
        options.max_num_batched_tokens != 0 || remaining != 0 ? rows.decode : lane.proposals() + 1;
    if (rows.prefill == 0 && decode_rows == 0) {
        return;
    }
    if (lane.options.incremental_kv) {
        lane.request->grow_kv(lane.progress.position + std::max(rows.prefill, decode_rows),
                              lane.progress.position, stream);
        if (tp_driver && lane.peer_request) {
            tp_driver->grow_peer_kv(lane,
                                    lane.progress.position + std::max(rows.prefill, decode_rows),
                                    lane.progress.position);
        }
    }
    result.decode = remaining == 0;
    lanes.contains_mtp = lanes.contains_mtp || lane.draft != nullptr;
    if (rows.prefill != 0)
        prepare_step_prefill(lane, stream);
    if (result.decode && lane.draft && lane.remaining_output() > 1) {
        lanes.speculative[slot] = decode_rows;
        return;
    }
    result.mtp_boundary = result.decode && lane.draft != nullptr;
    if (result.decode) {
        append_step_decode(lane, slot, checkpoint_rows, lanes);
    } else if (rows.prefill == 1) {
        lanes.single_prefill[lanes.single_count++] = lane.input();
        if (tp_driver)
            lanes.peer_single[lanes.single_count - 1] = TpDriver::mirror_lane(
                lanes.single_prefill[lanes.single_count - 1], lane.peer_request.get());
    }
    if (rows.prefill == remaining &&
        (lane.options.max_new_tokens > 0 || lane.options.label_token_ids)) {
        lanes.scoring[slot] = lane.request.get();
    }
}

void DecoderBatch::State::prepare_step_prefill(Lane& lane, cudaStream_t stream) const {
    const int position = lane.progress.position;
    if (!lane.draft || position <= lane.draft->valid_prefix())
        return;
    if (tp_driver) {
        tp_driver->seed_draft(lane, position - 1, lane.prompt[position], stream);
    } else {
        model.seed_draft(lane.request->work, *lane.draft, position - 1, lane.prompt[position],
                         stream, lane.media ? &lane.media_prefill : nullptr);
    }
}

void DecoderBatch::State::append_step_decode(Lane& lane, int slot, CheckpointRows* checkpoint_rows,
                                             StepLanes& lanes) const {
    auto* const stream = execution.stream();
    const int position = lane.progress.position;
    if (lane.checkpoints()) {
        if (tp_driver && lane.draft && position > lane.draft->valid_prefix())
            tp_driver->seed_draft(lane, position - 1, lane.progress.last_token, stream);
        lane.record_decode_input(stream);
    }
    lanes.packed_slots[slot] = lanes.count;
    if (lane.checkpoints()) {
        (*checkpoint_rows)[slot] = &lane.request->work;
        if (tp_driver)
            lane.peer_checkpoint_row = &lane.peer_request->work;
    }
    lanes.work[lanes.count++] = lane.input();
    if (tp_driver)
        lanes.peer_work[lanes.count - 1] =
            TpDriver::mirror_lane(lanes.work[lanes.count - 1], lane.peer_request.get());
}

void DecoderBatch::State::dispatch_step_lanes(StepLanes& lanes, int max_rows, Steps& results,
                                              DecoderBatchStepStats& stats,
                                              CheckpointRows* checkpoint_rows,
                                              const WideMtpGroups& wide_groups,
                                              const PrefillCheckpointBatch& checkpoints) {
    auto* const stream = execution.stream();
    const bool regular_graph = DecoderExecutionPolicy::regular_decode_graph(lanes.count);
    bool capture = options.cuda_graphs;
    for (int slot = 0; capture && slot < options.max_lanes; ++slot) {
        if (lanes.packed_slots[slot] >= 0)
            capture = !require_lane(storage->slots[slot]).options.eager;
    }
    DecodeRun run{};
    if (tp_driver) {
        tp_driver->forward_decode(lanes.work.data(), lanes.peer_work.data(), lanes.count, stream,
                                  regular_graph, capture && regular_graph, run);
        tp_driver->forward_single(lanes.single_prefill.data(), lanes.peer_single.data(),
                                  lanes.single_count, stream);
    } else {
        run = run_decode_lanes(model, execution, storage->decode_graphs, lanes.work.data(),
                               lanes.count,
                               {capture, regular_graph, model.execution.narrow_eager_decode});
        if (lanes.single_count != 0)
            model.forward(lanes.single_prefill.data(), lanes.single_count, stream);
    }
    if (max_rows != 0)
        prefill(stats.prefill_rows, stats, checkpoints);
    const bool scored = score_step_lanes(lanes, run, results, stats);
    const bool submitted = lanes.count != 0 || max_rows != 0 || scored;
    stats.constraint_workspace_bytes = constraint_workspace.bytes();
    for (int next_slot = 0; lanes.contains_mtp && next_slot < options.max_lanes;) {
        speculate_group(lanes.speculative, next_slot, results, stats, wide_groups, checkpoint_rows);
    }
    stats.sampling_workspace_bytes = sampling_workspace != nullptr ? sampling_workspace_bytes() : 0;
    if (stats.verification_lanes == 0 && submitted) {
        check(cudaStreamSynchronize(stream), "Complete decoder batch step");
    }
    collect_scores(lanes.scoring, results);
}

bool DecoderBatch::State::score_step_lanes(const StepLanes& lanes, const DecodeRun& run,
                                           const Steps& results, DecoderBatchStepStats& stats) {
    auto* const stream = execution.stream();
    auto& slots = storage->slots;
    bool submitted = false;
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (auto* request = lanes.scoring[slot]) {
            auto& lane = require_lane(slots[slot]);
            const int index = lane.restored_prompt ? -1 : lanes.packed_slots[slot];
            auto* ready = index < 0 ? nullptr : run.ready[index];
            if (lane.options.label_token_ids) {
                model.enqueue_label_logits(*request, stream);
            } else {
                score(slot, lane, ready != nullptr ? *ready : request->work, ready != nullptr,
                      results[slot].decode);
            }
            submitted = true;
            if (index >= 0 && ((run.graphed >> static_cast<unsigned>(index)) & 1U) != 0) {
                stats.graph_slots |= std::uint32_t{1} << static_cast<unsigned>(slot);
            }
        }
    }
    return submitted;
}

void DecoderBatch::State::prefill(const PrefillRows& rows, DecoderBatchStepStats& stats,
                                  const PrefillCheckpointBatch& checkpoints) {
    auto* const stream = execution.stream();
    const int limit = model.execution.prefill_limit();
    std::array<PrefillGrant, decoder_batch_max_lanes> grants;
    std::array<PrefillGrant, decoder_batch_max_lanes> peer_grants;
    std::array<PromptLogprobCapture, decoder_batch_max_lanes> captures{};
    std::array<std::function<void(int)>, decoder_batch_max_lanes> publish;
    int count = 0;
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (rows[slot] == 0)
            continue;
        auto& lane = require_lane(storage->slots[slot]);
        const int position = lane.progress.position;
        if (lane.options.score_prompt) {
            captures[count] = {
                &lane.prompt,
                &lane.prompt_logprobs,
                logprob_readback,
                logprob_workspace,
                lane.options.generated_top_logprobs,
                lane.options.prompt_logprob_start,
            };
        }
        const int tile_rows = std::min(rows[slot], limit);
        grants[count] = {
            lane.request.get(),
            lane.prompt.data() + position,
            position,
            rows[slot],
            tile_rows,
            lane.remaining_prompt(),
            lane.draft.get(),
            lane.media ? &lane.media_prefill : nullptr,
            lane.options.score_prompt ? &captures[count] : nullptr,
        };
        if (const int endpoints = checkpoints.counts[slot]) {
            grants[count].checkpoints = {checkpoints.local[slot].data(), endpoints};
            if (!lane.resident_prefix) {
                publish[count] = [this, &lane, &checkpoints, slot](int end) {
                    publish_prefill_checkpoint_at(lane, checkpoints, slot, end);
                };
                grants[count].checkpoint = &publish[count];
            }
        }
        if (tp_driver) {
            peer_grants[count] = {
                lane.peer_request.get(),
                lane.prompt.data() + position,
                position,
                rows[slot],
                tile_rows,
                lane.remaining_prompt(),
                lane.peer_draft.get(),
                nullptr,
                nullptr,
            };
            peer_grants[count].checkpoints = {
                checkpoints.peer[slot].data(),
                checkpoints.counts[slot],
            };
        }
        ++count;
    }
    if (tp_driver) {
        tp_driver->prefill(grants.data(), peer_grants.data(), count, stream, stats);
    } else {
        model.prefill_grants(grants.data(), count, stream, stats);
    }
}

void DecoderBatch::State::collect_scores(
    const std::array<Request*, decoder_batch_max_lanes>& scoring, Steps& results) {
    const auto& slots = storage->slots;
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (scoring[slot] != nullptr) {
            const auto& lane = require_lane(slots[slot]);
            if (lane.options.label_token_ids) {
                collect_label_score(lane.request->memory.transfers().logits,
                                    *lane.options.label_token_ids, results[slot]);
                continue;
            }
            try {
                const int top = lane.options.generated_top_logprobs;
                if (top >= 0) {
                    const auto& readback = logprob_readback[slot];
                    results[slot].generated_logprobs = collect_generated_logprobs(readback, top);
                    results[slot].token = readback.selected.token_id;
                } else {
                    results[slot].token = read_token(
                        *scoring[slot],
                        lane.sampling || lane.progress.generated < lane.options.min_new_tokens,
                        lane.options.constraint != nullptr);
                }
            } catch (const DecoderSamplingError&) {
                results[slot].sampling_failed = true;
            } catch (const DecoderConstraintError&) {
                results[slot].constraint_failed = true;
            }
        }
    }
}

bool DecoderBatch::State::prepare_wide_mtp(int lanes) {
    if (wide_mtp_capacity >= lanes)
        return true;
    constexpr auto bytes_per_lane =
        static_cast<std::size_t>(target_verify_max_rows) * intermediate_size;
    const auto bytes = lanes * bytes_per_lane;
    const auto current_bytes = wide_mtp_capacity * bytes_per_lane;
    if (residency.resident() &&
        available_device_bytes() < decoder_shared_reserve + bytes - current_bytes) {
        return false;
    }
    check(cudaPeekAtLastError(), "Check CUDA status before allocating verification scratch");
    if (wide_mtp_activation != nullptr) {
        execution.free_block(wide_mtp_activation, current_bytes);
        draft_depth.activation = nullptr;
        wide_mtp_activation = nullptr;
        wide_mtp_capacity = 0;
    }
    try {
        wide_mtp_activation = execution.allocate<std::uint8_t>(bytes);
        wide_mtp_capacity = lanes;
        return true;
    } catch (const CudaError& error) {
        if (error.status != cudaErrorMemoryAllocation)
            throw;
        const auto pending = cudaGetLastError();
        if (pending != cudaErrorMemoryAllocation) {
            check(pending, "Check CUDA status before smaller verification fallback");
        }
        return false;
    }
}

WideMtpGroups DecoderBatch::State::prepare_wide_groups(const PrefillRows& decode,
                                                       const WideMtpCandidates& candidates,
                                                       bool& contains_mtp) {
    auto groups = wide_mtp_groups(decode, candidates, wide_mtp_limit);
    if (tp != nullptr) {
        contains_mtp = groups.largest > 0;
        if (groups.largest != 0 && !groups.sampled)
            prepare_wide_mtp(groups.largest);
        return groups;
    }
    while (groups.largest != 0) {
        contains_mtp = true;
        if (prepare_wide_mtp(groups.largest))
            break;
        wide_mtp_limit = groups.largest / 2;
        groups = wide_mtp_groups(decode, candidates, wide_mtp_limit);
    }
    return groups;
}

static bool full_verification(const MtpRound* rounds, int count) {
    return std::all_of(rounds, rounds + count,
                       [](const auto& round) { return round.rows() == target_verify_max_rows; });
}

static int verification_width(const MtpRound* rounds, int count, int first, bool full) {
    if (full)
        return count;
    if (first % wide_mtp_lanes == 0 && count - first >= wide_mtp_lanes &&
        full_verification(rounds + first, wide_mtp_lanes)) {
        return wide_mtp_lanes;
    }
    return std::min(count - first, decoder_batch_max_mtp_lanes);
}

static void repair_rounds(const DraftRepairs* repairs, int size, std::uint8_t* packed,
                          cudaStream_t stream) {
    if (packed != nullptr) {
        MtpDraftRequest::repair_wave(repairs, size, reinterpret_cast<Bf16*>(packed), stream);
        return;
    }
    constexpr int packet = decoder_batch_max_mtp_lanes;
    for (int lane = 0; lane < size; lane += packet) {
        MtpDraftRequest::repair_wave(repairs + lane, std::min(size - lane, packet), nullptr,
                                     stream);
    }
}

void DecoderBatch::State::repair_verification_group(const DraftRepairs* repairs, int count,
                                                    cudaStream_t stream) const {
    auto* packed = count > decoder_batch_max_mtp_lanes ? wide_mtp_activation : nullptr;
    repair_rounds(repairs, count, packed, stream);
}

void DecoderBatch::State::speculate_group(const PrefillRows& verification_rows, int& next_slot,
                                          Steps& results, DecoderBatchStepStats& stats,
                                          const WideMtpGroups& wide_groups,
                                          CheckpointRows* checkpoint_rows) {
    auto* const stream = execution.stream();
    SpeculativeWave wave;
    wave.count = collect_rounds(verification_rows, next_slot, wave.rounds, wave.slots,
                                wave.peer_rounds, wide_groups);
    const int count = wave.count;
    auto& rounds = wave.rounds;
    auto& peer_rounds = wave.peer_rounds;
    const auto& slots = wave.slots;
    if (count == 0)
        return;
    const auto& cancel = cancel_probe();
    const auto first_slot = static_cast<unsigned int>(slots[0]);
    wave.joined_replay = ((wide_groups.replay >> first_slot) & 1U) != 0;
    const bool score_together =
        !wave.joined_replay && (count >= draft_projection_rows ||
                                (count == wide_mtp_lanes && wide_mtp_activation != nullptr));
    wave.depth_scoring = !tp_driver && score_together && output == nullptr &&
                         MtpDraftRequest::prepare_depth(*rounds.front().draft, draft_depth,
                                                        wide_mtp_activation, false, stream);
    bool proposed = true;
    if (tp_driver) {
        proposed = tp_driver->propose(rounds.data(), peer_rounds.data(), count, stream,
                                      constraint_workspace, cancel);
    } else if (wave.depth_scoring) {
        MtpRound::propose_depth(rounds.data(), count, draft_depth, stream);
    } else {
        proposed =
            MtpRound::propose_packets(rounds.data(), count, constraint_workspace, stream, cancel);
    }
    if (!proposed) {
        check(cudaStreamSynchronize(stream), "Complete cancelled MTP draft wave");
        for (int index = 0; index < count; ++index) {
            auto& result = results[slots[index]];
            result.mtp_drafted_tokens = rounds[index].drafted;
            result.finish_reason = DecoderFinishReason::cancelled;
        }
        return;
    }
    wave.joined_sampled = wide_groups.sampled && count > decoder_batch_max_mtp_lanes;
    verify_speculative_wave(wave, results, stats, checkpoint_rows, cancel);
}

int DecoderBatch::State::speculative_commit_width(int width, bool depth_scoring) const {
    if (output == nullptr && tp_driver) {
        return std::min(width, draft_projection_rows);
    }
    if (output == nullptr && width >= draft_projection_rows) {
        return draft_projection_rows;
    }
    if (depth_scoring && width == wide_mtp_lanes) {
        return width;
    }
    return decoder_batch_max_mtp_lanes;
}

bool DecoderBatch::State::verify_wave_packet(SpeculativeWave& wave, int first, int size,
                                             std::uint8_t* activation,
                                             DecoderBatchStepStats& stats) {
    const auto& slots = wave.slots;
    const bool capture =
        std::none_of(slots.begin() + first, slots.begin() + first + size,
                     [&](int slot) { return require_lane(storage->slots[slot]).options.eager; });
    auto* const stream = execution.stream();
    auto* graph = storage->verification_graph && capture ? &*storage->verification_graph : nullptr;
    auto* rounds = wave.rounds.data() + first;
    const bool replayed =
        tp_driver
            ? tp_driver->verify(rounds, wave.peer_rounds.data() + first, size, stream,
                                constraint_workspace, sampling_workspace, logprob_workspace,
                                storage->tc_vocab.get(), options.tp_verification_graphs && capture)
            : model.verify_mtp(rounds, size, constraint_workspace, sampling_workspace, stream,
                               graph, storage->tc_vocab.get(), activation, logprob_workspace);
    if (replayed) {
        for (int index = first; index < first + size; ++index) {
            stats.verification_graph_slots |= std::uint32_t{1}
                                              << static_cast<unsigned int>(slots[index]);
        }
    }
    return replayed;
}

void DecoderBatch::State::verify_speculative_wave(SpeculativeWave& wave, Steps& results,
                                                  DecoderBatchStepStats& stats,
                                                  CheckpointRows* checkpoint_rows,
                                                  const MtpRound::Cancel& cancel) {
    auto* const stream = execution.stream();
    constexpr int packet = decoder_batch_max_mtp_lanes;
    const int count = wave.count;
    auto& rounds = wave.rounds;
    auto& peer_rounds = wave.peer_rounds;
    const auto& slots = wave.slots;
    const auto verify = [&](int first, int size, std::uint8_t* activation = nullptr) {
        return verify_wave_packet(wave, first, size, activation, stats);
    };
    const auto commit = [&](int first, int size) {
        commit_verification(rounds.data() + first, slots.data() + first, peer_rounds.data() + first,
                            size, results, stats, checkpoint_rows, stream, cancel);
    };
    if (wave.joined_replay || wave.joined_sampled) {
        const bool replayed = verify(0, count);
        for (int first = 0; first < count; first += packet) {
            const int width = std::min(count - first, packet);
            if (!replayed && !wave.joined_sampled)
                verify(first, width);
            commit(first, width);
        }
        return;
    }
    const bool full = count > packet &&
                      count <= (tp != nullptr ? wide_mtp_lanes * 2 : max_wide_mtp_lanes) &&
                      (tp == nullptr || count == wide_mtp_lanes || count == wide_mtp_lanes * 2) &&
                      full_verification(rounds.data(), count);
    for (int first = 0; first < count;) {
        const int width = verification_width(rounds.data(), count, first, full);
        verify(first, width, width > packet ? wide_mtp_activation : nullptr);
        const int commit_width = speculative_commit_width(width, wave.depth_scoring);
        for (int next = 0; next < width; next += commit_width)
            commit(first + next, std::min(width - next, commit_width));
        first += width;
    }
}

Selection DecoderBatch::State::prepare_step_selection(const Selection& requested) {
    auto selected = requested;
    for (int slot = 0; slot < options.max_lanes; ++slot) {
        auto& lane = storage->slots[slot];
        if (lane && (lane->prefix || lane->prefix_store || lane->waiting_for_restore_slot))
            selected[slot] = false;
        if (selected[slot] && lane && lane->remaining_prompt() != 0 && lane->checkpoints() &&
            lane->prefill_endpoint_count < 0)
            plan_prefill_checkpoints(*lane);
    }
    return selected;
}

Steps DecoderBatch::State::advance(const Selection& requested, std::span<const int> priority,
                                   bool chunked, DecoderBatchStepStats* stats) {
    require_ready();
    bool contains_mtp = false;
    bool publishing_prefix = false;
    try {
        DeviceScope device(model.device);
        auto& slots = storage->slots;
        const auto selected = prepare_step_selection(requested);
        CheckpointRows checkpoint_rows{};
        Steps results{};
        DecoderBatchStepStats current;
        WideMtpCandidates wide;
        const auto plan = plan_step(
            *storage, std::span<const bool>(selected.data(), options.max_lanes), priority,
            options.max_num_batched_tokens, chunked,
            output == nullptr && (wide_mtp_limit >= wide_mtp_lanes || storage->verification_graph)
                ? &wide
                : nullptr,
            tp != nullptr);
        current.prefill_rows = plan.prefill;
        const auto live_before = stats != nullptr ? request_bytes(*storage) : 0;
        const auto wide_groups = prepare_wide_groups(plan.decode, wide, contains_mtp);
        submit(selected, plan.decode, results, current, contains_mtp, &checkpoint_rows,
               wide_groups);
        if (stats != nullptr)
            current.peak_request_bytes =
                std::max(live_before + current.prefill_workspace_bytes, request_bytes(*storage));
        for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
            auto& lane = slots[slot];
            if (selected[slot] && lane.has_value()) {
                commit_step_lane(lane, results[slot], current.prefill_rows[slot]);
            }
        }
        for (int slot = 0; slot < options.max_lanes; ++slot) {
            auto& lane = slots[slot];
            auto& result = results[slot];
            if (selected[slot])
                finish_lane(lane, result, checkpoint_rows[slot], publishing_prefix);
        }
        device.restore();
        if (stats != nullptr) {
            for (int slot = 0; slot < options.max_lanes; ++slot) {
                current.target_rows += current.prefill_rows[slot];
                if (results[slot].decode) {
                    current.target_rows += std::max(1, results[slot].mtp_verified_rows);
                }
            }
            *stats = current;
        }
        return results;
    } catch (const CudaError& error) {
        fail_step(!CudaError::terminal(error.status) && (contains_mtp || publishing_prefix));
        throw;
    } catch (...) {
        fail_step(contains_mtp && !publishing_prefix);
        throw;
    }
}

void DecoderBatch::State::commit_step_lane(std::optional<Lane>& active, DecoderBatchStep& result,
                                           int rows) {
    if (result.sampling_failed || result.constraint_failed) {
        retire(active);
        return;
    }
    auto& lane = require_lane(active);
    if (!lane.request) {
        result.finish_reason = DecoderFinishReason::length;
        return;
    }
    if (result.mtp_verified_rows != 0 || result.finish_reason == DecoderFinishReason::cancelled ||
        (!lane.restored_prompt && !result.decode && rows == 0)) {
        return;
    }
    prefix_stats.prefill_tokens += rows;
    prefix_stats.gqa_computed_tokens +=
        std::clamp(lane.progress.position + rows - lane.request->cached_gqa_tokens, 0, rows);
    if (result.token) {
        if (cancelled()) {
            result.finish_reason = DecoderFinishReason::cancelled;
        } else {
            const auto& logits = lane.request->memory.transfers().logits;
            result.finish_reason =
                lane.progress.commit_single(lane.options, *result.token, logits.data(), output);
        }
    }
    if (!std::exchange(lane.restored_prompt, false)) {
        lane.progress.advance(std::max(1, rows));
    }
    if (lane.options.score_prompt && lane.remaining_prompt() == 0 && !result.decode) {
        finish_prompt_logprobs(lane.options, lane.prompt_logprobs, result);
    }
}

void DecoderBatch::State::finish_lane(std::optional<Lane>& lane, DecoderBatchStep& result,
                                      const Workspace* row, bool& publishing) {
    if (!lane)
        return;
    auto& active = *lane;
    if (active.resident_prefix) {
        if (result.finish_reason && result.finish_reason != DecoderFinishReason::cancelled) {
            if (active.options.claim_completion && !active.options.claim_completion()) {
                result.finish_reason = DecoderFinishReason::cancelled;
            } else {
                publish_resident_terminal(active, row);
            }
        }
    } else if (active.checkpoints()) {
        publish_checkpoint(active, result, row, publishing);
    }
    if (result.finish_reason && !result.prefix_pending)
        retire(lane);
}

}
