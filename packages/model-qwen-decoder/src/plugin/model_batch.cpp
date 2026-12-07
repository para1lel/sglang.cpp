#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/checkpoint.h"
#include "sglang/decoder_batch.h"
#include "sglang/decoder_constraint.h"
#include "sglang/decoder_media.h"
#include "sglang/model_qwen_decoder/detail/launch.h"
#include "sglang/parallel/api.h"
#include "sglang/parallel/counters.h"
#include "sglang/qwen_model_handles.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"
#include "sglang/tokenizer/digest.h"
#include "sglang/vision.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <span>
#include <sys/stat.h>
#include <type_traits>

namespace sglang::model_qwen {

namespace {
struct DecodedMedia {
    SglangModelMediaV1 handle{
        [](const SglangModelMediaV1* m) {
            return reinterpret_cast<const DecodedMedia*>(m)->metadata.size();
        },
        [](const SglangModelMediaV1* m, size_t i) -> const SglangModelMediaInfoV1* {
            const auto& e = reinterpret_cast<const DecodedMedia*>(m)->metadata;
            return i < e.size() ? &e[i] : nullptr;
        },
        [](SglangModelMediaV1* m) { delete reinterpret_cast<DecodedMedia*>(m); },
    };
    std::vector<DecoderMedia> items;
    std::vector<std::vector<SglangModelTokensV1>> timestamps;
    std::vector<SglangModelMediaInfoV1> metadata;
};
static_assert(std::is_standard_layout_v<DecodedMedia>);
}

class VisionRuntime {
  public:
    SglangModelMediaV1* encode(const std::filesystem::path& checkpoint, int device,
                               const SglangModelMediaPartV1* parts, size_t count,
                               int (*cancelled)(void*), void* cancellation) {
        if (cancelled != nullptr && cancelled(cancellation) != 0)
            return nullptr;
        const decoder::DeviceScope selected(device);
        std::call_once(loaded,
                       [&] { encoder = std::make_unique<VisionEncoder>(Checkpoint(checkpoint)); });
        const auto storage = std::make_shared<decoder::Allocations>(device);
        auto result = std::make_unique<DecodedMedia>();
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
                item, tokenizer::sha256({reinterpret_cast<const char*>(part.patches), bytes_n})));
            auto& ts = result->timestamps[result->metadata.size()];
            ts.reserve(item.layout.video_timestamp_tokens.size());
            for (const auto& t : item.layout.video_timestamp_tokens)
                ts.push_back({t.data(), t.size()});
            result->metadata.push_back({
                static_cast<int>(item.layout.kind),
                item.layout.temporal_pairs,
                item.layout.patch_height,
                item.layout.patch_width,
                ts.data(),
                ts.size(),
                bytes(item.cache_identity->patches_digest()),
            });
        }
        return &result.release()->handle;
    }

    std::once_flag loaded;
    std::unique_ptr<VisionEncoder> encoder;
};

namespace {

struct Runtime {
    Runtime(DecoderRuntimeSettings settings, Providers bindings, uint64_t startup_ns)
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
            checkpoint_identity = tokenizer::sha256(id);
        });
        return checkpoint_identity;
    }

    DecoderRuntimeSettings config;
    Providers providers;
    uint64_t startup_monotonic_ns;
    std::string_view operator_identity = "sglang.ops.cuda.sm100.numerical.v1";
    std::unique_ptr<Decoder> decoder;
    VisionRuntime vision;
    std::once_flag cache_identified;
    std::string checkpoint_identity;
};
}
}

struct SglangModelBatchSessionV1 {
    sglang::model_qwen::Runtime& owner;
    sglang::DecoderBatch batch;
    int lanes;
};

namespace sglang::model_qwen {
namespace {

template <class Fn> int guard(SglangErrorV1* error, Fn&& fn) noexcept {
    try {
        return std::forward<Fn>(fn)();
    } catch (const DecoderCapacityError& f) {
        return status(error, f.retryable() ? SGLANG_MODEL_RETRY : SGLANG_MODEL_CAPACITY, f.what());
    } catch (const DecoderConstraintError& f) {
        return status(error, SGLANG_MODEL_CONSTRAINT_FAILED, f.what());
    } catch (const DecoderSamplingError& f) {
        return status(error, SGLANG_MODEL_SAMPLING_FAILED, f.what());
    } catch (const std::length_error& f) {
        return status(error, SGLANG_MODEL_LENGTH, f.what());
    } catch (const std::invalid_argument& f) {
        return status(error, SGLANG_MODEL_INVALID, f.what());
    } catch (const std::exception& f) {
        return status(error, SGLANG_MODEL_ERROR, f.what());
    } catch (...) {
        return status(error, SGLANG_MODEL_ERROR, "Unknown model error");
    }
}

DecoderOptions request_options(const SglangModelRequestV1& req, const SglangCapabilityV1& cache) {
    const auto& in = req.options;
    DecoderOptions out;
    out.max_new_tokens = in.max_new_tokens;
    if (in.stop_token_id >= 0)
        out.stop_token_id = in.stop_token_id;
    out.top_logits = in.top_logits;
    out.mtp_steps = in.mtp_steps;
    const std::span stop(in.additional_stop_token_ids.data, in.additional_stop_token_ids.size);
    out.additional_stop_token_ids.insert(stop.begin(), stop.end());
    out.eager = in.eager != 0;
    out.temperature = in.temperature;
    out.top_p = in.top_p;
    out.top_k = in.top_k;
    if (in.has_seed != 0)
        out.seed = in.seed;
    if (in.constraint != nullptr) {
        SglangQwenConstraintV1 c{};
        in.constraint->borrow(in.constraint, &c);
        out.constraint = std::make_shared<const TokenConstraint>(c);
    }
    out.prefix_cache_salt = view(in.prefix_cache_salt);
    out.min_p = in.min_p;
    out.max_num_batched_tokens = in.max_num_batched_tokens;
    out.incremental_kv = in.incremental_kv != 0;
    out.generated_top_logprobs = in.generated_top_logprobs;
    if (in.logit_bias_count != 0) {
        auto biases = std::make_shared<std::vector<DecoderLogitBias>>();
        biases->reserve(in.logit_bias_count);
        for (const auto& e : std::span(in.logit_bias, in.logit_bias_count))
            biases->push_back({e.token_id, e.bias});
        out.logit_bias = std::move(biases);
    }
    out.frequency_penalty = in.frequency_penalty;
    out.presence_penalty = in.presence_penalty;
    out.repetition_penalty = in.repetition_penalty;
    out.min_new_tokens = in.min_new_tokens;
    out.ignore_eos = in.ignore_eos != 0;
    out.score_prompt = in.score_prompt != 0;
    out.prompt_logprob_start = in.prompt_logprob_start;
    if (in.label_token_ids.size != 0) {
        const std::span labels(in.label_token_ids.data, in.label_token_ids.size);
        out.label_token_ids =
            std::make_shared<const std::vector<int>>(labels.begin(), labels.end());
    }
    const auto pub = static_cast<uint32_t>(in.publish_prefix_checkpoints);
    out.publish_prefix_checkpoints = pub != 0;
    out.prompt_retention_end =
        (pub & ~SGLANG_MODEL_PREFIX_RETENTION_MASK) == SGLANG_MODEL_PREFIX_RETENTION_TAG
            ? static_cast<int32_t>(pub & SGLANG_MODEL_PREFIX_RETENTION_MASK)
            : 0;
    if (req.text_stop != nullptr) {
        out.text_stop = [stop = req.text_stop, ctx = req.callback_context](const int* t, int n,
                                                                           bool final) {
            return stop(ctx, {t, static_cast<size_t>(n)}, final);
        };
    }
    if (req.claim_completion != nullptr) {
        out.claim_completion = [claim = req.claim_completion, ctx = req.callback_context] {
            return claim(ctx) != 0;
        };
    }
    out.prefix_cache_keys.reserve(req.cache_key_count);
    for (const auto* key : std::span(req.cache_keys, req.cache_key_count))
        out.prefix_cache_keys.push_back(std::make_shared<decoder::PrefixCacheKeys>(key, cache));
    return out;
}

int32_t finish_code(std::optional<DecoderFinishReason> reason) {
    if (!reason)
        return SGLANG_MODEL_FINISH_NONE;
    static constexpr std::array<int32_t, 5> codes{
        SGLANG_MODEL_FINISH_LENGTH,     SGLANG_MODEL_FINISH_STOP,    SGLANG_MODEL_FINISH_CANCELLED,
        SGLANG_MODEL_FINISH_CONSTRAINT, SGLANG_MODEL_FINISH_ABORTED,
    };
    const auto idx = static_cast<size_t>(*reason);
    if (idx >= codes.size())
        throw std::logic_error("Invalid model finish reason");
    return codes[idx];
}

struct LogprobView {
    std::array<SglangModelLogprobV1, decoder_max_generated_top_logprobs> alts{};
    SglangModelTokenLogprobsV1 value{};

    const SglangModelTokenLogprobsV1* make(const DecoderTokenLogprobs* score) {
        if (score == nullptr)
            return nullptr;
        const auto n = score->alternatives.size();
        if (n > alts.size())
            throw std::logic_error("Invalid model logprob alternative count");
        std::ranges::transform(score->alternatives, alts.begin(), [](const auto& e) {
            return SglangModelLogprobV1{e.token_id, e.value};
        });
        value = {{score->selected.token_id, score->selected.value}, alts.data(), n};
        return &value;
    }
};

int deliver_step(const DecoderBatchStep& step, int slot, SglangModelStepSinkV1 sink, void* output) {
    LogprobView selected;
    std::array<LogprobView, decoder_batch_max_mtp_steps> extra_storage{};
    std::array<const SglangModelTokenLogprobsV1*, decoder_batch_max_mtp_steps> extra{};
    for (int i = 0; i < step.extra_token_count; ++i)
        extra[i] = extra_storage[i].make(step.extra_generated_logprobs[i].get());
    std::vector<LogprobView> prompt_storage;
    std::vector<const SglangModelTokenLogprobsV1*> prompt_views;
    const SglangModelTokenLogprobsV1* empty_prompt = nullptr;
    const SglangModelTokenLogprobsV1* const* prompt_data = nullptr;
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
    const SglangModelStepV1 result{
        .token = step.token.value_or(-1),
        .finish_reason = finish_code(step.finish_reason),
        .decode = static_cast<int32_t>(step.decode),
        .mtp_drafted_tokens = step.mtp_drafted_tokens,
        .mtp_accepted_tokens = step.mtp_accepted_tokens,
        .mtp_replayed_rows = step.mtp_replayed_rows,
        .mtp_boundary = static_cast<int32_t>(step.mtp_boundary),
        .extra_tokens = {step.extra_tokens.data(), static_cast<size_t>(step.extra_token_count)},
        .sampling_failed = static_cast<int32_t>(step.sampling_failed),
        .constraint_failed = static_cast<int32_t>(step.constraint_failed),
        .mtp_verified_rows = step.mtp_verified_rows,
        .generated_logprobs = selected.make(step.generated_logprobs.get()),
        .extra_generated_logprobs = extra.data(),
        .prompt_logprobs = prompt_data,
        .prompt_logprob_count = prompt_views.size(),
        .label_logprobs = label_values,
        .label_logprob_count = labels != nullptr ? labels->size() : 0,
    };
    return sink(output, slot, &result);
}

int backend(void* ctx, SglangModelBackendV1* out, SglangErrorV1* err) {
    const auto& m = *static_cast<Runtime*>(ctx);
    if (!m.decoder)
        return status(err, SGLANG_MODEL_ERROR, "Model decoder is unavailable");
    *out = {
        .device = m.config.device,
        .tp_size = m.config.ranks,
        .dp_size = 1,
        .pp_size = 1,
        .gpu_memory_utilization = m.config.utilization,
        .has_int8_draft_head = static_cast<int32_t>(m.decoder->has_int8_draft_head()),
        .has_certified_vocab = static_cast<int32_t>(m.decoder->has_certified_vocab()),
        .tensor_core_prefill = 1,
        .grouped_target_attention = 1,
        .paired_prefill = 1,
        .paired_prefill_threshold = Decoder::paired_prefill_threshold(),
        .draft_online_attention = 1,
        .draft_wmma_seed_fc = 1,
        .draft_seed_min_prompt_tokens = decoder::wmma_seed_min_prompt_tokens,
        .draft_seed_min_rows = decoder::wmma_seed_min_rows,
        .draft_seed_max_rows = decoder::wmma_seed_max_rows,
        .startup_monotonic_ns = m.startup_monotonic_ns,
    };
    return SGLANG_MODEL_OK;
}

int device_info(void* ctx, int32_t rank, SglangModelDeviceV1* out, SglangErrorV1* err) {
    return guard(err, [&] {
        const auto& m = *static_cast<Runtime*>(ctx);
        const auto ord = m.decoder ? m.decoder->cuda_device_for_rank(rank) : std::nullopt;
        if (!ord)
            throw std::invalid_argument("Invalid model device rank");
        const decoder::CudaExecutionScope exec(m.providers.execution);
        cudaDeviceProp props{};
        decoder::check(cudaGetDeviceProperties(&props, *ord), "Read CUDA device UUID");
        const auto arena = decoder::DeviceArena::current(*ord);
        *out = {
            *ord,
            {},
            arena->capacity(),
            arena->budget_bytes(),
            arena->cache_capacity(),
            arena->available_bytes(),
            arena->cache_available_bytes(),
        };
        std::memcpy(out->uuid, props.uuid.bytes, sizeof(out->uuid));
        return SGLANG_MODEL_OK;
    });
}

int cache_keys(void* ctx, SglangModelTokensV1 prompt, SglangStringV1 salt,
               const SglangModelMediaV1* media, const void* model_instance, int32_t world,
               int32_t rank, const SglangCacheKeysV1** result, SglangErrorV1* err) {
    return guard(err, [&] {
        const auto& m = *static_cast<Runtime*>(ctx);
        if (media != nullptr && model_instance != m.config.model_identity)
            return status(err, SGLANG_MODEL_INVALID, "Model media belongs to another instance");
        if ((world != 1 && world != 2) || rank < 0 || rank >= world)
            throw std::invalid_argument("Invalid model cache rank");
        static const decoder::PrefixCacheLayout tp2_layouts[2] = {
            decoder::tp2_prefix_cache_layout(0),
            decoder::tp2_prefix_cache_layout(1),
        };
        const auto* layout = world == 2 ? &tp2_layouts[rank] : nullptr;
        const std::span tokens(prompt.data, prompt.size);
        const auto* decoded = reinterpret_cast<const DecodedMedia*>(media);
        const decoder::PrefixCacheKeys keys({tokens.begin(), tokens.end()}, view(salt),
                                            decoded != nullptr ? &decoded->items : nullptr, layout,
                                            m.providers.cache);
        decoder::sequence_cache_api(m.providers.cache).retain_keys(keys.handle());
        *result = keys.handle();
        return SGLANG_MODEL_OK;
    });
}

int ar_counters(void* ctx, SglangModelArSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        const auto& m = *static_cast<Runtime*>(ctx);
        const auto stats = m.decoder ? m.decoder->tp_ar_counters() : decoder::TpArCounters{};
        std::array<SglangModelArRankV1, SGLANG_PARALLEL_MAX_RANKS> ranks{};
        for (size_t i = 0; i < stats.per_rank.size(); ++i) {
            const auto& r = stats.per_rank[i];
            ranks[i] = {
                r.ar_calls_total,
                r.ar_mnnvl_oneshot_total,
                r.ar_mnnvl_twoshot_total,
                r.ar_nccl_total,
                r.ar_fallback_disabled_total,
                r.ar_fallback_setup_unavailable_total,
                r.ar_fallback_oversize_total,
                r.ar_fallback_capture_mismatch_total,
                r.ar_fallback_unaligned_total,
                r.ar_fallback_after_error_total,
                r.ar_vendor_failed_total,
                r.ar_bytes_payload_total,
                r.ar_bytes_aggregated_total,
            };
        }
        std::vector<SglangModelArWidthV1> widths;
        widths.reserve(stats.widths.size());
        for (const auto& w : stats.widths)
            widths.push_back({
                w.width,
                w.mnnvl_calls_total.data(),
                w.nccl_calls_total.data(),
                w.bytes_payload_total.data(),
                w.mnnvl_calls_total.size(),
            });
        const SglangModelArV1 res{
            static_cast<int32_t>(stats.mnnvl_built),
            static_cast<int32_t>(stats.mnnvl_active),
            ranks.data(),
            stats.per_rank.size(),
            widths.data(),
            widths.size(),
        };
        return delivery(sink(out, &res), err);
    });
}

int create_session(void* ctx, const SglangModelBatchOptionsV1* opt, SglangModelBatchSessionV1** res,
                   SglangErrorV1* err) {
    return guard(err, [&] {
        auto& m = *static_cast<Runtime*>(ctx);
        if (!m.decoder)
            throw std::logic_error("Model decoder is unavailable");
        const decoder::CudaExecutionScope exec(m.providers.execution);
        std::string sem;
        if (opt->resident_prefix_cache != 0)
            sem = m.cache_identity() + "\n" + std::string(m.operator_identity);
        const decoder::SequenceCacheScope cache(m.providers.cache, sem);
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
        *res = new SglangModelBatchSessionV1{m, DecoderBatch(*m.decoder, bopt), opt->max_lanes};
        return SGLANG_MODEL_OK;
    });
}

int admit(SglangModelBatchSessionV1* s, int32_t slot, const SglangModelRequestV1* req,
          int32_t* cached, SglangErrorV1* err) {
    if ((req->media != nullptr || req->options.constraint != nullptr) &&
        req->model_instance != s->owner.config.model_identity)
        return status(err, SGLANG_MODEL_INVALID, "Model request belongs to another instance");
    return guard(err, [&] {
        const decoder::CudaExecutionScope exec(s->owner.providers.execution);
        const decoder::SequenceCacheScope cache(s->owner.providers.cache);
        const auto opt = request_options(*req, s->owner.providers.cache);
        const std::span prompt(req->prompt.data, req->prompt.size);
        std::vector<int> tokens(prompt.begin(), prompt.end());
        *cached = req->media != nullptr
                      ? s->batch.admit_multimodal(
                            slot, std::move(tokens), opt,
                            reinterpret_cast<const DecodedMedia*>(req->media)->items)
                      : s->batch.admit(slot, std::move(tokens), opt);
        return SGLANG_MODEL_OK;
    });
}

int advance(SglangModelBatchSessionV1* s, uint64_t mask, const int32_t* priority, size_t n,
            SglangModelStepSinkV1 sink, void* out, SglangModelStepStatsV1* stats,
            SglangErrorV1* err) {
    return guard(err, [&] {
        if ((n != 0 && priority == nullptr) || n > static_cast<size_t>(s->lanes))
            throw std::invalid_argument("Invalid model step priority");
        const std::span order(priority, n);
        std::array<bool, decoder_batch_max_lanes> selected{};
        uint64_t seen = 0;
        for (const int slot : order) {
            if (slot < 0 || slot >= s->lanes)
                throw std::invalid_argument("Model step priority contains an invalid slot");
            const auto bit = uint64_t{1} << static_cast<unsigned int>(slot);
            if ((seen & bit) != 0)
                throw std::invalid_argument("Model step priority contains a duplicate slot");
            seen |= bit;
            selected[slot] = (mask & bit) != 0;
        }
        if ((mask & seen) != mask)
            throw std::invalid_argument("Model step priority omits a selected slot");
        const decoder::CudaExecutionScope exec(s->owner.providers.execution);
        const decoder::SequenceCacheScope cache(s->owner.providers.cache);
        DecoderBatchStepStats m{};
        const auto steps =
            s->batch.advance_chunked(selected, order, stats != nullptr ? &m : nullptr);
        if (stats != nullptr) {
            std::copy_n(m.prefill_rows.begin(),
                        std::min(stats->prefill_row_capacity, m.prefill_rows.size()),
                        stats->prefill_rows);
            stats->prefill_workspace_bytes = m.prefill_workspace_bytes;
            stats->graph_slots = m.graph_slots;
            stats->peak_request_bytes = m.peak_request_bytes;
            stats->verification_lanes = m.verification_lanes;
            stats->verification_rows = m.verification_rows;
            stats->sampling_workspace_bytes = m.sampling_workspace_bytes;
            stats->constraint_workspace_bytes = m.constraint_workspace_bytes;
            stats->target_rows = m.target_rows;
            stats->verification_graph_slots = m.verification_graph_slots;
            stats->layerwise_prefill_groups = m.layerwise_prefill_groups;
            stats->layerwise_prefill_rows = m.layerwise_prefill_rows;
        }
        for (int slot = 0; slot < s->lanes; ++slot)
            if (selected[slot] && deliver_step(steps[slot], slot, sink, out) != 0)
                return delivery(1, err);
        return SGLANG_MODEL_OK;
    });
}

int prefix_cache_stats(const SglangModelBatchSessionV1* s, SglangModelCacheStatsV1* out,
                       SglangErrorV1* err) {
    return guard(err, [&] {
        const auto st = s->batch.prefix_cache_stats();
        *out = {
            st.device_bytes,
            st.entries,
            st.pages,
            st.hits,
            st.cached_tokens,
            st.prefill_tokens,
            st.stores,
            st.evictions,
            st.draft_device_bytes,
            st.draft_cached_rows,
            st.draft_prefill_rows,
            st.draft_misses,
            st.gqa_restored_tokens,
            st.gqa_read_only_tokens,
            st.gqa_computed_tokens,
            st.gqa_matched_tokens,
            st.gdn_matched_tokens,
            st.prefill_checkpoints_planned,
            st.prefill_checkpoints_resident,
            st.prefill_checkpoints_published,
            st.prefill_checkpoints_declined,
            st.pending_release_bytes,
            st.failed_release_bytes,
            st.gqa_page_capacity,
            st.gdn_slot_capacity,
            st.draft_pages,
            st.gqa_resident_hits,
            st.gqa_resident_tokens,
            st.gdn_resident_hits,
            st.gdn_resident_tokens,
        };
        return SGLANG_MODEL_OK;
    });
}

constexpr SglangModelBatchV1 kBatchApi{
    .struct_size = sizeof(SglangModelBatchV1),
    .backend = backend,
    .cache_keys = cache_keys,
    .device = device_info,
    .cache_identity =
        [](void* ctx, SglangModelByteSinkV1 sink, void* out, SglangErrorV1* err) {
            return guard(err, [&] {
                return delivery(sink(out, bytes(static_cast<Runtime*>(ctx)->cache_identity())),
                                err);
            });
        },
    .ar_counters = ar_counters,
    .session_create = create_session,
    .session_release =
        [](SglangModelBatchSessionV1* s) {
            if (s != nullptr) {
                const decoder::CudaExecutionScope exec(s->owner.providers.execution);
                s->lanes = 0;
                delete s;
            }
        },
    .admit = admit,
    .cancel =
        [](SglangModelBatchSessionV1* s, int32_t slot, SglangErrorV1* err) {
            return guard(err, [&] {
                const decoder::CudaExecutionScope exec(s->owner.providers.execution);
                s->batch.cancel(slot);
                return SGLANG_MODEL_OK;
            });
        },
    .advance = advance,
    .request_device_allocation_bytes =
        [](const SglangModelBatchSessionV1* s, size_t* out, SglangErrorV1* err) {
            return guard(err, [&] {
                *out = s->batch.request_device_allocation_bytes();
                return SGLANG_MODEL_OK;
            });
        },
    .release_retired_allocations =
        [](SglangModelBatchSessionV1* s, SglangErrorV1* err) {
            return guard(err, [&] {
                const decoder::CudaExecutionScope exec(s->owner.providers.execution);
                s->batch.release_retired_allocations();
                return SGLANG_MODEL_OK;
            });
        },
    .prefix_cache_stats = prefix_cache_stats,
    .reset_prefix_cache =
        [](SglangModelBatchSessionV1* s, SglangErrorV1* err) {
            return guard(err, [&] {
                const decoder::CudaExecutionScope exec(s->owner.providers.execution);
                s->batch.reset_prefix_cache();
                return SGLANG_MODEL_OK;
            });
        },
    .available =
        [](const SglangModelBatchSessionV1* s) { return static_cast<int>(s->batch.available()); },
    .instance_identity = [](const void* instance) -> const void* {
        return static_cast<const Runtime*>(instance)->config.model_identity;
    },
};
}

int create_decoder_runtime(DecoderRuntimeSettings settings, Providers providers,
                           uint64_t startup_ns, SglangCapabilityV1* batch,
                           SglangStringV1* accelerator, SglangErrorV1* error) {
    return guard(error, [&] {
        auto runtime = std::make_unique<Runtime>(std::move(settings), providers, startup_ns);
        auto* loaded = runtime.get();
        *batch = {&kBatchApi, runtime.release()};
        const decoder::CudaExecutionScope execution(loaded->providers.execution);
        const decoder::SequenceCacheScope cache(loaded->providers.cache);
        if (!loaded->config.help) {
            loaded->decoder = std::make_unique<Decoder>(
                loaded->config.checkpoint, loaded->config.device, loaded->config.mtp_steps != 0,
                loaded->config.ranks,
                DecoderMemoryOptions{loaded->config.utilization, loaded->providers.parallel});
            print_tp_receipt(*loaded->decoder);
        }
        *accelerator =
            loaded->decoder ? bytes(loaded->decoder->accelerator_name()) : SglangStringV1{};
        return SGLANG_MODEL_OK;
    });
}

int destroy_decoder_runtime(void* context, SglangErrorV1* error) {
    return guard(error, [&] {
        auto* runtime = static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(runtime->providers.execution);
        if (runtime->decoder)
            runtime->decoder->quiesce();
        runtime->vision.encoder.reset();
        delete runtime;
        return SGLANG_MODEL_OK;
    });
}

int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error) {
    return guard(error, [&] {
        auto& model = *static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(model.providers.execution);
        *out = model.vision.encode(model.config.checkpoint, model.config.device, parts, count,
                                   cancelled, cancellation);
        return *out != nullptr ? SGLANG_MODEL_OK : SGLANG_MODEL_CANCELLED;
    });
}
}
