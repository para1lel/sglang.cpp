#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/abi/gpu_runtime.h"
#include "sglang/checkpoint.h"
#include "sglang/decoder_batch.h"
#include "sglang/decoder_constraint.h"
#include "sglang/decoder_media.h"
#include "sglang/json.h"
#include "sglang/model_qwen_decoder/detail/launch.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/sha256.h"
#include "sglang/tp_ar_counters.h"
#include "sglang/vision.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <span>
#include <sstream>
#include <sys/stat.h>

struct SglangModelMediaV2 {
    const void* owner = nullptr;
    std::vector<sglang::DecoderMedia> items;
    std::vector<std::vector<SglangTokenSpanV2>> timestamps;
    std::vector<SglangModelMediaInfoV2> metadata;
};

namespace sglang::model_qwen {

class VisionRuntime {
  public:
    SglangModelMediaV2* encode(const std::filesystem::path& checkpoint, int device,
                               SglangCapabilityV1 gpu_runtime, const void* owner,
                               const SglangMediaPartV2* parts, size_t count,
                               int (*cancelled)(void*), void* cancellation) {
        if (cancelled != nullptr && cancelled(cancellation) != 0)
            return nullptr;
        const decoder::DeviceScope selected(device);
        std::call_once(loaded, [&] {
            encoder = std::make_unique<VisionEncoder>(Checkpoint(checkpoint), gpu_runtime);
        });
        const auto storage = std::make_shared<decoder::Allocations>(device);
        auto result = std::make_unique<SglangModelMediaV2>();
        result->owner = owner;
        result->items.reserve(count);
        result->metadata.reserve(count);
        result->timestamps.resize(count);
        for (const auto& part : std::span(parts, count)) {
            if (cancelled != nullptr && cancelled(cancellation) != 0)
                return nullptr;
            auto layout = media_layout(part);
            const VisionGrid grid{layout.temporal_pairs, layout.patch_height, layout.patch_width};
            static_assert(vision_feature_width == decoder_media_feature_width);
            const auto elements = vision_feature_rows(grid) * decoder_media_feature_width;
            auto* features = storage->allocate<__nv_bfloat16>(elements);
            decoder::Allocations work(device);
            work.open_stream(storage);
            auto* pixels = work.allocate<float>(part.patch_count);
            decoder::copy_cuda_async(pixels, part.patches, part.patch_count * sizeof(float),
                                     cudaMemcpyHostToDevice, work.stream(),
                                     "Upload visual patches");
            encoder->encode(grid, pixels, part.patch_count, features, elements, work.stream());
            work.close_stream();
            auto& item = result->items.emplace_back(
                DecoderMedia{std::move(layout), {storage, features}, elements, {}});
            const auto bytes_n = part.patch_count * sizeof(float);
            item.cache_identity.reset(new DecoderMediaCacheIdentity(
                item, sha256({reinterpret_cast<const char*>(part.patches), bytes_n})));
            auto& ts = result->timestamps[result->metadata.size()];
            ts.reserve(item.layout.video_timestamp_tokens.size());
            for (const auto& t : item.layout.video_timestamp_tokens)
                ts.push_back({t.data(), t.size()});
            result->metadata.push_back({
                static_cast<int32_t>(item.layout.kind),
                item.layout.temporal_pairs,
                item.layout.patch_height,
                item.layout.patch_width,
                ts.data(),
                ts.size(),
                bytes(item.cache_identity->patches_digest()),
            });
        }
        return result.release();
    }

    std::once_flag loaded;
    std::unique_ptr<VisionEncoder> encoder;
};

struct DecoderRuntimeHandle {
    DecoderRuntimeHandle(DecoderRuntimeSettings settings, Providers bindings, uint64_t startup_ns)
        : config(std::move(settings)), providers(bindings), startup_monotonic_ns(startup_ns) {
    }

    const std::string& cache_identity() {
        std::call_once(cache_identified, [&] {
            std::vector<std::filesystem::path> files{
                config.checkpoint / "config.json",
                config.checkpoint / "model.safetensors.index.json",
            };
            for (const auto& e : std::filesystem::directory_iterator(config.checkpoint))
                if (e.path().extension() == ".safetensors")
                    files.push_back(e.path());
            std::sort(files.begin(), files.end());
            std::string id = "sglang-qwen3.8-prefix-v1\n";
            for (const auto& path : files) {
                struct stat st{};
                if (stat(path.c_str(), &st) != 0)
                    throw std::runtime_error("Cannot identify checkpoint file " + path.string());
                const auto name = path.filename().string();
                id += std::to_string(name.size()) + ':' + name;
                for (const auto f : {
                         static_cast<std::int64_t>(st.st_dev),
                         static_cast<std::int64_t>(st.st_ino),
                         st.st_size,
                         st.st_mtim.tv_sec,
                         st.st_mtim.tv_nsec,
                         st.st_ctim.tv_sec,
                         st.st_ctim.tv_nsec,
                     })
                    id += ':' + std::to_string(f);
                id += '\n';
            }
            checkpoint_identity = sha256(id);
        });
        return checkpoint_identity;
    }

    DecoderRuntimeSettings config;
    Providers providers;
    uint64_t startup_monotonic_ns;
    std::unique_ptr<Decoder> decoder;
    VisionRuntime vision;
    std::once_flag cache_identified;
    std::string checkpoint_identity;
};
}

struct SglangModelSessionV2 {
    sglang::model_qwen::DecoderRuntimeHandle& owner;
    sglang::DecoderBatch batch;
    int lanes;
    bool resident_prefix_cache;
    sglang::DecoderBatchStepStats last_step_stats{};
};

namespace sglang::model_qwen {
namespace {

template <class Fn> int32_t guard(SglangErrorV1* error, Fn&& fn) noexcept {
    try {
        return std::forward<Fn>(fn)();
    } catch (const DecoderCapacityError& f) {
        return status(error, f.retryable() ? SGLANG_MODEL_V2_RETRY : SGLANG_MODEL_V2_CAPACITY,
                      f.what());
    } catch (const DecoderConstraintError& f) {
        return status(error, SGLANG_MODEL_V2_CONSTRAINT_FAILED, f.what());
    } catch (const DecoderSamplingError& f) {
        return status(error, SGLANG_MODEL_V2_SAMPLING_FAILED, f.what());
    } catch (const std::length_error& f) {
        return status(error, SGLANG_MODEL_V2_LENGTH, f.what());
    } catch (const std::invalid_argument& f) {
        return status(error, SGLANG_MODEL_V2_INVALID, f.what());
    } catch (const std::exception& f) {
        return status(error, SGLANG_MODEL_V2_ERROR, f.what());
    } catch (...) {
        return status(error, SGLANG_MODEL_V2_ERROR, "Unknown model error");
    }
}

DecoderOptions request_options(const SglangModelRequestV2& req, const void* owner) {
    DecoderOptions out;
    out.max_new_tokens = req.max_new_tokens;
    if (req.stop_token_id >= 0)
        out.stop_token_id = req.stop_token_id;
    out.top_logits = req.top_logits;
    out.mtp_steps = req.mtp_steps;
    const std::span stop(req.additional_stop_token_ids.data, req.additional_stop_token_ids.size);
    out.additional_stop_token_ids.insert(stop.begin(), stop.end());
    out.eager = (req.flags & SGLANG_MODEL_REQ_FLAG_EAGER) != 0U;
    out.temperature = req.temperature;
    out.top_p = req.top_p;
    out.top_k = req.top_k;
    if ((req.flags & SGLANG_MODEL_REQ_FLAG_HAS_SEED) != 0U)
        out.seed = req.seed;
    if (req.constraint != nullptr)
        out.constraint = borrow_qwen_constraint(req.constraint, owner);
    out.prefix_cache_salt = view(req.prefix_cache_salt);
    out.min_p = req.min_p;
    out.max_num_batched_tokens = req.max_num_batched_tokens;
    out.incremental_kv = (req.flags & SGLANG_MODEL_REQ_FLAG_INCREMENTAL_KV) != 0U;
    out.generated_top_logprobs = req.generated_top_logprobs;
    if (req.logit_bias_count != 0) {
        auto biases = std::make_shared<std::vector<DecoderLogitBias>>();
        biases->reserve(req.logit_bias_count);
        for (const auto& e : std::span(req.logit_bias, req.logit_bias_count))
            biases->push_back({e.token_id, e.bias});
        out.logit_bias = std::move(biases);
    }
    out.frequency_penalty = req.frequency_penalty;
    out.presence_penalty = req.presence_penalty;
    out.repetition_penalty = req.repetition_penalty;
    out.min_new_tokens = req.min_new_tokens;
    out.ignore_eos = (req.flags & SGLANG_MODEL_REQ_FLAG_IGNORE_EOS) != 0U;
    out.score_prompt = (req.flags & SGLANG_MODEL_REQ_FLAG_SCORE_PROMPT) != 0U;
    out.prompt_logprob_start = req.prompt_logprob_start;
    if (req.label_token_ids.size != 0) {
        const std::span labels(req.label_token_ids.data, req.label_token_ids.size);
        out.label_token_ids =
            std::make_shared<const std::vector<int>>(labels.begin(), labels.end());
    }
    out.publish_prefix_checkpoints = (req.flags & SGLANG_MODEL_REQ_FLAG_PUBLISH_PREFIX_CKPT) != 0U;
    out.prompt_retention_end = req.prompt_retention_end;
    if (req.text_stop != nullptr) {
        out.text_stop = [stop_cb = req.text_stop, ctx = req.callback_ctx](const int* t, int n,
                                                                          bool final) {
            return stop_cb(ctx, {t, static_cast<size_t>(n)}, static_cast<int32_t>(final));
        };
    }
    if (req.claim_completion != nullptr) {
        out.claim_completion = [claim = req.claim_completion, ctx = req.callback_ctx] {
            return claim(ctx) != 0;
        };
    }
    return out;
}

int32_t finish_code(std::optional<DecoderFinishReason> reason) {
    if (!reason)
        return SGLANG_MODEL_FINISH_NONE_V2;
    static constexpr std::array<int32_t, 5> codes{
        SGLANG_MODEL_FINISH_LENGTH_V2,    SGLANG_MODEL_FINISH_STOP_V2,
        SGLANG_MODEL_FINISH_CANCELLED_V2, SGLANG_MODEL_FINISH_CONSTRAINT_V2,
        SGLANG_MODEL_FINISH_ABORTED_V2,
    };
    const auto idx = static_cast<size_t>(*reason);
    if (idx >= codes.size())
        throw std::logic_error("Invalid model finish reason");
    return codes[idx];
}

struct LogprobView {
    std::array<SglangModelLogprobV2, decoder_max_generated_top_logprobs> alts{};
    SglangModelTokenLogprobsV2 value{};

    const SglangModelTokenLogprobsV2* make(const DecoderTokenLogprobs* score) {
        if (score == nullptr)
            return nullptr;
        const auto n = score->alternatives.size();
        if (n > alts.size())
            throw std::logic_error("Invalid model logprob alternative count");
        std::ranges::transform(score->alternatives, alts.begin(), [](const auto& e) {
            return SglangModelLogprobV2{e.token_id, e.value};
        });
        value = {{score->selected.token_id, score->selected.value}, alts.data(), n};
        return &value;
    }
};

int deliver_step(const DecoderBatchStep& step, int slot, SglangModelStepSinkV2 sink, void* output) {
    LogprobView selected;
    std::array<LogprobView, decoder_batch_max_mtp_steps> extra_storage{};
    std::array<const SglangModelTokenLogprobsV2*, decoder_batch_max_mtp_steps> extra{};
    for (int i = 0; i < step.extra_token_count; ++i)
        extra[i] = extra_storage[i].make(step.extra_generated_logprobs[i].get());
    std::vector<LogprobView> prompt_storage;
    std::vector<const SglangModelTokenLogprobsV2*> prompt_views;
    const SglangModelTokenLogprobsV2* empty_prompt = nullptr;
    const SglangModelTokenLogprobsV2* const* prompt_data = nullptr;
    if (const auto* scores = step.prompt_logprobs.get(); scores != nullptr) {
        prompt_storage.resize(scores->size());
        prompt_views.reserve(scores->size());
        for (const auto& s : *scores)
            prompt_views.push_back(prompt_storage[prompt_views.size()].make(s.get()));
        prompt_data = prompt_views.empty() ? &empty_prompt : prompt_views.data();
    }
    const double empty_label = 0;
    const auto* labels = step.label_logprobs.get();
    const double* label_values = nullptr;
    if (labels != nullptr)
        label_values = labels->empty() ? &empty_label : labels->data();
    const SglangModelStepV2 result{
        .rank = 0,
        .lane = slot,
        .token = step.token.value_or(-1),
        .finish_reason = finish_code(step.finish_reason),
        .decode = static_cast<int32_t>(step.decode),
        .committed_end = 0,
        .draft_rows = 0,
        .mtp_drafted_tokens = step.mtp_drafted_tokens,
        .mtp_accepted_tokens = step.mtp_accepted_tokens,
        .mtp_replayed_rows = step.mtp_replayed_rows,
        .mtp_verified_rows = step.mtp_verified_rows,
        .mtp_boundary = static_cast<int32_t>(step.mtp_boundary),
        .sampling_failed = static_cast<int32_t>(step.sampling_failed),
        .constraint_failed = static_cast<int32_t>(step.constraint_failed),
        .extra_tokens = {step.extra_tokens.data(), static_cast<size_t>(step.extra_token_count)},
        .generated_logprobs = selected.make(step.generated_logprobs.get()),
        .extra_generated_logprobs = extra.data(),
        .prompt_logprobs = prompt_data,
        .prompt_logprob_count = prompt_views.size(),
        .label_logprobs = label_values,
        .label_logprob_count = labels != nullptr ? labels->size() : 0,
    };
    return sink(output, &result);
}

void build_prefix_keys(DecoderRuntimeHandle& m, const std::vector<int>& tokens,
                       const SglangModelMediaV2* decoded, DecoderOptions& opt) {
    static const decoder::PrefixCacheLayout tp2_layouts[2] = {
        decoder::tp2_prefix_cache_layout(0),
        decoder::tp2_prefix_cache_layout(1),
    };
    const auto& cid = m.cache_identity();
    const std::string dom = std::to_string(cid.size()) + ':' + cid + opt.prefix_cache_salt;
    const int world = m.config.ranks;
    opt.prefix_cache_keys.reserve(static_cast<size_t>(world));
    for (int r = 0; r < world; ++r) {
        const auto* layout = world == 2 ? &tp2_layouts[r] : nullptr;
        opt.prefix_cache_keys.push_back(std::make_shared<decoder::PrefixCacheKeys>(
            tokens, dom, decoded != nullptr ? &decoded->items : nullptr, layout));
    }
}

std::string format_backend_json(DecoderRuntimeHandle& m) {
    if (!m.decoder)
        throw std::runtime_error("Model decoder is unavailable");
    std::ostringstream o;
    std::string cid;
    json::append_quoted(cid, m.cache_identity());
    o << R"({"device":)" << m.config.device << R"(,"tp_size":)" << m.config.ranks
      << R"(,"dp_size":1,"pp_size":1,"gpu_memory_utilization":)" << m.config.utilization
      << R"(,"has_int8_draft_head":)" << (m.decoder->has_int8_draft_head() ? "true" : "false")
      << R"(,"has_certified_vocab":)" << (m.decoder->has_certified_vocab() ? "true" : "false")
      << R"(,"tensor_core_prefill":true,"grouped_target_attention":true,"paired_prefill":true)"
      << R"(,"paired_prefill_threshold":)" << Decoder::paired_prefill_threshold()
      << R"(,"draft_online_attention":true,"draft_wmma_seed_fc":true)"
      << R"(,"draft_seed_min_prompt_tokens":)" << decoder::wmma_seed_min_prompt_tokens
      << R"(,"draft_seed_min_rows":)" << decoder::wmma_seed_min_rows << R"(,"draft_seed_max_rows":)"
      << decoder::wmma_seed_max_rows << R"(,"startup_monotonic_ns":)" << m.startup_monotonic_ns
      << R"(,"cache_identity":)" << cid << '}';
    return o.str();
}

std::string format_devices_json(const DecoderRuntimeHandle& m) {
    std::ostringstream o;
    o << '[';
    bool first = true;
    for (int r = 0; r < m.config.ranks; ++r) {
        const auto ord = m.decoder ? m.decoder->cuda_device_for_rank(r) : std::nullopt;
        if (!ord)
            continue;
        const auto arena = decoder::DeviceArena::current(*ord);
        if (!first)
            o << ',';
        first = false;
        o << R"({"device":)" << *ord << R"(,"capacity_bytes":)" << arena->capacity()
          << R"(,"budget_bytes":)" << arena->budget_bytes() << R"(,"cache_bytes":)"
          << arena->cache_capacity() << R"(,"available_bytes":)" << arena->available_bytes()
          << R"(,"cache_available_bytes":)" << arena->cache_available_bytes() << '}';
    }
    o << ']';
    return o.str();
}

std::string format_prefix_cache_json(const DecoderPrefixCacheStats& st) {
    std::ostringstream o;
    o << R"({"device_bytes":)" << st.device_bytes << R"(,"entries":)" << st.entries
      << R"(,"pages":)" << st.pages << R"(,"hits":)" << st.hits << R"(,"cached_tokens":)"
      << st.cached_tokens << R"(,"prefill_tokens":)" << st.prefill_tokens << R"(,"stores":)"
      << st.stores << R"(,"evictions":)" << st.evictions << R"(,"draft_device_bytes":)"
      << st.draft_device_bytes << R"(,"draft_cached_rows":)" << st.draft_cached_rows
      << R"(,"draft_prefill_rows":)" << st.draft_prefill_rows << R"(,"draft_misses":)"
      << st.draft_misses << R"(,"gqa_restored_tokens":)" << st.gqa_restored_tokens
      << R"(,"gqa_read_only_tokens":)" << st.gqa_read_only_tokens << R"(,"gqa_computed_tokens":)"
      << st.gqa_computed_tokens << R"(,"gqa_matched_tokens":)" << st.gqa_matched_tokens
      << R"(,"gdn_matched_tokens":)" << st.gdn_matched_tokens
      << R"(,"prefill_checkpoints_planned":)" << st.prefill_checkpoints_planned
      << R"(,"prefill_checkpoints_resident":)" << st.prefill_checkpoints_resident
      << R"(,"prefill_checkpoints_published":)" << st.prefill_checkpoints_published
      << R"(,"prefill_checkpoints_declined":)" << st.prefill_checkpoints_declined
      << R"(,"pending_release_bytes":)" << st.pending_release_bytes << R"(,"failed_release_bytes":)"
      << st.failed_release_bytes << R"(,"gqa_page_capacity":)" << st.gqa_page_capacity
      << R"(,"gdn_slot_capacity":)" << st.gdn_slot_capacity << R"(,"draft_pages":)"
      << st.draft_pages << R"(,"gqa_resident_hits":)" << st.gqa_resident_hits
      << R"(,"gqa_resident_tokens":)" << st.gqa_resident_tokens << R"(,"gdn_resident_hits":)"
      << st.gdn_resident_hits << R"(,"gdn_resident_tokens":)" << st.gdn_resident_tokens << '}';
    return o.str();
}

void write_u64_arr(std::ostringstream& o, const std::vector<uint64_t>& v) {
    o << '[';
    for (size_t i = 0; i < v.size(); ++i)
        o << (i != 0 ? "," : "") << v[i];
    o << ']';
}

std::string format_tp_ar_json(const DecoderRuntimeHandle& m) {
    if (m.config.ranks <= 1 || !m.decoder)
        return R"({"present":false})";
    const auto stats = m.decoder->tp_ar_counters();
    std::ostringstream o;
    o << R"({"present":true,"mnnvl_built":)" << (stats.mnnvl_built ? "true" : "false")
      << R"(,"mnnvl_active":)" << (stats.mnnvl_active ? "true" : "false") << R"(,"per_rank":[)";
    for (size_t i = 0; i < stats.per_rank.size(); ++i) {
        const auto& r = stats.per_rank[i];
        if (i != 0)
            o << ',';
        o << R"({"ar_calls_total":)" << r.ar_calls_total << R"(,"ar_mnnvl_oneshot_total":)"
          << r.ar_mnnvl_oneshot_total << R"(,"ar_mnnvl_twoshot_total":)" << r.ar_mnnvl_twoshot_total
          << R"(,"ar_nccl_total":)" << r.ar_nccl_total << R"(,"ar_fallback_disabled_total":)"
          << r.ar_fallback_disabled_total << R"(,"ar_fallback_setup_unavailable_total":)"
          << r.ar_fallback_setup_unavailable_total << R"(,"ar_fallback_oversize_total":)"
          << r.ar_fallback_oversize_total << R"(,"ar_fallback_capture_mismatch_total":)"
          << r.ar_fallback_capture_mismatch_total << R"(,"ar_fallback_unaligned_total":)"
          << r.ar_fallback_unaligned_total << R"(,"ar_fallback_after_error_total":)"
          << r.ar_fallback_after_error_total << R"(,"ar_vendor_failed_total":)"
          << r.ar_vendor_failed_total << R"(,"ar_bytes_payload_total":)" << r.ar_bytes_payload_total
          << R"(,"ar_bytes_aggregated_total":)" << r.ar_bytes_aggregated_total << '}';
    }
    o << R"(],"widths":[)";
    for (size_t i = 0; i < stats.widths.size(); ++i) {
        const auto& w = stats.widths[i];
        if (i != 0)
            o << ',';
        o << R"({"width":)" << w.width << R"(,"mnnvl_calls_total":)";
        write_u64_arr(o, w.mnnvl_calls_total);
        o << R"(,"nccl_calls_total":)";
        write_u64_arr(o, w.nccl_calls_total);
        o << R"(,"bytes_payload_total":)";
        write_u64_arr(o, w.bytes_payload_total);
        o << '}';
    }
    o << "]}";
    return o.str();
}

std::string format_step_stats_json(const DecoderBatchStepStats& s) {
    std::ostringstream o;
    o << R"({"prefill_rows":[)";
    for (size_t i = 0; i < s.prefill_rows.size(); ++i)
        o << (i != 0 ? "," : "") << s.prefill_rows[i];
    o << R"(],"prefill_workspace_bytes":)" << s.prefill_workspace_bytes << R"(,"graph_slots":)"
      << s.graph_slots << R"(,"peak_request_bytes":)" << s.peak_request_bytes
      << R"(,"verification_lanes":)" << s.verification_lanes << R"(,"verification_rows":)"
      << s.verification_rows << R"(,"sampling_workspace_bytes":)" << s.sampling_workspace_bytes
      << R"(,"constraint_workspace_bytes":)" << s.constraint_workspace_bytes << R"(,"target_rows":)"
      << s.target_rows << R"(,"verification_graph_slots":)" << s.verification_graph_slots
      << R"(,"layerwise_prefill_groups":)" << s.layerwise_prefill_groups
      << R"(,"layerwise_prefill_rows":)" << s.layerwise_prefill_rows << '}';
    return o.str();
}
}

int32_t create_decoder_runtime(DecoderRuntimeSettings settings, Providers providers,
                               uint64_t startup_ns, DecoderRuntimeHandle** out,
                               SglangStringV1* accelerator, SglangErrorV1* error) {
    return guard(error, [&] {
        auto runtime =
            std::make_unique<DecoderRuntimeHandle>(std::move(settings), providers, startup_ns);
        if (!runtime->config.help) {
            runtime->decoder = std::make_unique<Decoder>(
                runtime->config.checkpoint, runtime->config.device, runtime->config.mtp_steps != 0,
                runtime->config.ranks,
                DecoderMemoryOptions{runtime->config.utilization, runtime->providers.gpu_runtime});
            print_tp_receipt(*runtime->decoder);
        }
        *accelerator =
            runtime->decoder ? bytes(runtime->decoder->accelerator_name()) : SglangStringV1{};
        *out = runtime.release();
        return SGLANG_MODEL_V2_OK;
    });
}

int32_t quiesce_decoder_runtime(DecoderRuntimeHandle* rt, SglangErrorV1* error) {
    return guard(error, [&] {
        if (rt != nullptr && rt->decoder)
            rt->decoder->quiesce();
        return SGLANG_MODEL_V2_OK;
    });
}

int32_t destroy_decoder_runtime(DecoderRuntimeHandle* rt, SglangErrorV1* error) {
    return guard(error, [&] {
        if (rt != nullptr) {
            if (rt->decoder)
                rt->decoder->quiesce();
            rt->vision.encoder.reset();
            delete rt;
        }
        return SGLANG_MODEL_V2_OK;
    });
}

int32_t qwen_query_runtime_json(DecoderRuntimeHandle* rt, const SglangModelSessionV2* session,
                                const char* topic, SglangByteSinkV2 sink, void* sink_ctx,
                                SglangErrorV1* error) {
    return guard(error, [&] {
        const std::string_view t(topic);
        std::string payload;
        if (t == "backend")
            payload = format_backend_json(*rt);
        else if (t == "devices")
            payload = format_devices_json(*rt);
        else if (t == "tp_ar_counters")
            payload = format_tp_ar_json(*rt);
        else if (t == "prefix_cache_stats")
            payload = session != nullptr
                          ? format_prefix_cache_json(session->batch.prefix_cache_stats())
                          : "{}";
        else if (t == "step_stats")
            payload = session != nullptr ? format_step_stats_json(session->last_step_stats) : "{}";
        else
            return status(error, SGLANG_MODEL_V2_INVALID, "Unknown model query topic");
        return delivery(sink(sink_ctx, bytes(payload)), error);
    });
}

int32_t qwen_encode_media(DecoderRuntimeHandle* rt, const SglangMediaPartV2* parts, size_t count,
                          int (*cancelled)(void*), void* cancel_ctx, SglangModelMediaV2** out,
                          SglangModelMediaViewV2* view_out, SglangErrorV1* error) {
    return guard(error, [&] {
        auto* encoded =
            rt->vision.encode(rt->config.checkpoint, rt->config.device, rt->providers.gpu_runtime,
                              rt->config.model_identity, parts, count, cancelled, cancel_ctx);
        *out = encoded;
        if (view_out != nullptr)
            *view_out = encoded != nullptr ? SglangModelMediaViewV2{
                                                 encoded->metadata.data(),
                                                 encoded->metadata.size(),
                                             }
                                           : SglangModelMediaViewV2{};
        return encoded != nullptr ? SGLANG_MODEL_V2_OK : SGLANG_MODEL_V2_CANCELLED;
    });
}

void qwen_release_media(SglangModelMediaV2* media) noexcept {
    if (media != nullptr) {
        media->items.clear();
        delete media;
    }
}

int32_t qwen_session_create(DecoderRuntimeHandle* rt, SglangModelSessionOptionsV2* opt,
                            SglangModelSessionV2** out, SglangErrorV1* err) {
    return guard(err, [&] {
        if (rt == nullptr || !rt->decoder)
            throw std::logic_error("Model decoder is unavailable");
        const DecoderBatchOptions bopt{
            .cuda_graphs = opt->cuda_graphs != 0,
            .max_lanes = opt->max_lanes,
            .max_num_batched_tokens = opt->max_num_batched_tokens,
            .tp_verification_graphs = opt->tp_verification_graphs != 0,
            .resident_prefix_cache = opt->resident_prefix_cache != 0,
            .prefix_gqa_pages = opt->prefix_gqa_pages,
            .prefix_gdn_slots = opt->prefix_gdn_slots,
            .scheduler_priority = true,
        };
        *out = new SglangModelSessionV2{
            .owner = *rt,
            .batch = DecoderBatch(*rt->decoder, bopt),
            .lanes = opt->max_lanes,
            .resident_prefix_cache = opt->resident_prefix_cache != 0,
            .last_step_stats = DecoderBatchStepStats(),
        };
        return SGLANG_MODEL_V2_OK;
    });
}

void qwen_session_destroy(SglangModelSessionV2* s) noexcept {
    if (s != nullptr) {
        s->lanes = 0;
        delete s;
    }
}

int32_t qwen_session_control(SglangModelSessionV2* s, int32_t op, int64_t* value_inout,
                             SglangErrorV1* err) {
    return guard(err, [&] {
        switch (op) {
        case SGLANG_MODEL_SESS_OP_RESET_PREFIX_CACHE:
            s->batch.reset_prefix_cache();
            return SGLANG_MODEL_V2_OK;
        case SGLANG_MODEL_SESS_OP_RELEASE_RETIRED:
            s->batch.release_retired_allocations();
            return SGLANG_MODEL_V2_OK;
        case SGLANG_MODEL_SESS_OP_DEVICE_BYTES:
            if (value_inout != nullptr)
                *value_inout = static_cast<int64_t>(s->batch.request_device_allocation_bytes());
            return SGLANG_MODEL_V2_OK;
        case SGLANG_MODEL_SESS_OP_AVAILABLE:
            if (value_inout != nullptr)
                *value_inout = static_cast<int64_t>(s->batch.available());
            return SGLANG_MODEL_V2_OK;
        default:
            return status(err, SGLANG_MODEL_V2_INVALID, "Unknown session control operation");
        }
    });
}

int32_t qwen_admit(SglangModelSessionV2* s, QwenRankLane location, const SglangModelRequestV2* req,
                   const SglangModelDepAdmitV2* dep, int32_t* cached, SglangErrorV1* err) {
    (void)location.rank;
    (void)dep;
    return guard(err, [&] {
        if (req->media != nullptr && req->media->owner != s->owner.config.model_identity)
            throw std::invalid_argument("Model media belongs to another instance");
        auto opt = request_options(*req, s->owner.config.model_identity);
        const std::span prompt(req->prompt.data, req->prompt.size);
        std::vector<int> tokens(prompt.begin(), prompt.end());
        if (s->resident_prefix_cache && (tokens.size() != 1 || opt.publish_prefix_checkpoints))
            build_prefix_keys(s->owner, tokens, req->media, opt);
        const int c = req->media != nullptr
                          ? s->batch.admit_multimodal(location.lane, std::move(tokens), opt,
                                                      req->media->items)
                          : s->batch.admit(location.lane, std::move(tokens), opt);
        if (cached != nullptr)
            *cached = c;
        return SGLANG_MODEL_V2_OK;
    });
}

int32_t qwen_cancel(SglangModelSessionV2* s, QwenRankLane location, SglangErrorV1* err) {
    (void)location.rank;
    return guard(err, [&] {
        s->batch.cancel(location.lane);
        return SGLANG_MODEL_V2_OK;
    });
}

int32_t qwen_advance(SglangModelSessionV2* s, uint64_t step_id,
                     const SglangModelAdvancePlanV2* plan, SglangModelStepSinkV2 sink,
                     void* sink_ctx, SglangErrorV1* err) {
    (void)step_id;
    return guard(err, [&] {
        if (plan == nullptr || (plan->lane_count != 0 && plan->lanes == nullptr) ||
            plan->lane_count > static_cast<size_t>(s->lanes))
            throw std::invalid_argument("Invalid model step plan");
        std::array<bool, decoder_batch_max_lanes> selected{};
        std::array<int, decoder_batch_max_lanes> order{};
        size_t ord_n = 0;
        for (size_t i = 0; i < plan->lane_count; ++i) {
            const int slot = plan->lanes[i];
            if (slot < 0 || slot >= s->lanes || selected[slot])
                throw std::invalid_argument("Model step plan contains invalid or duplicate lane");
            selected[slot] = true;
            order[ord_n++] = slot;
        }
        for (int slot = 0; slot < s->lanes; ++slot)
            if (!selected[slot])
                order[ord_n++] = slot;
        const bool want_stats = (plan->flags & SGLANG_MODEL_ADVANCE_COLLECT_STATS) != 0U;
        DecoderBatchStepStats stats{};
        const auto steps = s->batch.advance_chunked(
            selected, std::span<const int>(order.data(), ord_n), want_stats ? &stats : nullptr);
        if (want_stats)
            s->last_step_stats = stats;
        for (int slot = 0; slot < s->lanes; ++slot)
            if (selected[slot] && deliver_step(steps[slot], slot, sink, sink_ctx) != 0)
                return delivery(1, err);
        return SGLANG_MODEL_V2_OK;
    });
}
}
