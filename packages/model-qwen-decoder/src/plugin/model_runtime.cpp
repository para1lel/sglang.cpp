#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/checkpoint.h"
#include "sglang/model_qwen_decoder/detail/launch.h"
#include "sglang/parallel/api.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"
#include "sglang/tokenizer/digest.h"

#include <algorithm>
#include <span>
#include <sys/stat.h>
#include <utility>

namespace sglang::model_qwen {
namespace {

size_t decoded_media_count(const SglangModelMediaV1* media) {
    return reinterpret_cast<const DecodedMedia*>(media)->metadata.size();
}

const SglangModelMediaInfoV1* decoded_media_info(const SglangModelMediaV1* media, size_t index) {
    const auto& entries = reinterpret_cast<const DecodedMedia*>(media)->metadata;
    return index < entries.size() ? &entries[index] : nullptr;
}

void decoded_media_release(SglangModelMediaV1* media) {
    delete reinterpret_cast<DecodedMedia*>(media);
}

DecoderMedia encode_part(const VisionEncoder& encoder, const SglangModelMediaPartV1& part,
                         int device, const std::shared_ptr<decoder::Allocations>& storage) {
    auto layout = media_layout(part);
    const VisionGrid grid{layout.temporal_pairs, layout.patch_height, layout.patch_width};
    static_assert(vision_feature_width == decoder_media_feature_width);
    const auto elements = vision_feature_rows(grid) * decoder_media_feature_width;
    auto* features = storage->allocate<__nv_bfloat16>(elements);
    decoder::Allocations work(device);
    work.open_stream(storage);
    auto* pixels = work.allocate<float>(part.patch_count);
    const auto byte_count = part.patch_count * sizeof(float);
    decoder::copy_cuda_async(pixels, part.patches, byte_count, cudaMemcpyHostToDevice,
                             work.stream(), "Upload visual patches");
    encoder.encode(grid, pixels, part.patch_count, features, elements, work.stream());
    DecoderMedia media{std::move(layout), {storage, features}, elements, {}};
    work.close_stream();
    return media;
}
}

DecodedMedia::DecodedMedia()
    : handle{decoded_media_count, decoded_media_info, decoded_media_release} {
}
VisionRuntime::VisionRuntime() = default;
VisionRuntime::~VisionRuntime() = default;
void VisionRuntime::close() noexcept {
    encoder_.reset();
}

SglangModelMediaV1* VisionRuntime::encode(const std::filesystem::path& checkpoint, int device,
                                          const SglangModelMediaPartV1* parts, size_t count,
                                          int (*cancelled)(void*), void* cancellation) {
    if (cancelled != nullptr && cancelled(cancellation) != 0)
        return nullptr;
    const decoder::DeviceScope selected(device);
    std::call_once(loaded_,
                   [&] { encoder_ = std::make_unique<VisionEncoder>(Checkpoint(checkpoint)); });
    const auto storage = std::make_shared<decoder::Allocations>(device);
    auto result = std::make_unique<DecodedMedia>();
    result->items.reserve(count);
    result->metadata.reserve(count);
    result->timestamps.resize(count);
    for (const auto& part : std::span(parts, count)) {
        if (cancelled != nullptr && cancelled(cancellation) != 0)
            return nullptr;
        auto& item = result->items.emplace_back(encode_part(*encoder_, part, device, storage));
        const auto byte_count = part.patch_count * sizeof(float);
        item.cache_identity.reset(new DecoderMediaCacheIdentity(
            item, tokenizer::sha256({reinterpret_cast<const char*>(part.patches), byte_count})));
        auto& timestamps = result->timestamps[result->metadata.size()];
        timestamps.reserve(item.layout.video_timestamp_tokens.size());
        for (const auto& time : item.layout.video_timestamp_tokens)
            timestamps.push_back({time.data(), time.size()});
        result->metadata.push_back({
            static_cast<int>(item.layout.kind),
            item.layout.temporal_pairs,
            item.layout.patch_height,
            item.layout.patch_width,
            timestamps.data(),
            timestamps.size(),
            bytes(item.cache_identity->patches_digest()),
        });
    }
    return &result.release()->handle;
}

Runtime::Runtime(DecoderRuntimeSettings settings, Providers bindings, uint64_t startup_ns)
    : config(std::move(settings)), providers(bindings), startup_monotonic_ns(startup_ns),
      operator_identity("sglang.ops.cuda.sm100.numerical.v1") {
}

void Runtime::load() {
    const decoder::CudaExecutionScope execution(providers.execution);
    const decoder::SequenceCacheScope cache(providers.cache);
    if (!config.help) {
        decoder = std::make_unique<Decoder>(
            config.checkpoint, config.device, config.mtp_steps != 0, config.ranks,
            DecoderMemoryOptions{config.utilization, providers.parallel});
        print_tp_receipt(*decoder);
    }
}

const std::string& Runtime::cache_identity() {
    std::call_once(cache_identified, [&] {
        std::vector<std::filesystem::path> files{
            config.checkpoint / "config.json",
            config.checkpoint / "model.safetensors.index.json",
        };
        for (const auto& e : std::filesystem::directory_iterator(config.checkpoint)) {
            if (e.path().extension() == ".safetensors")
                files.push_back(e.path());
        }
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

int create_decoder_runtime(DecoderRuntimeSettings settings, Providers providers,
                           uint64_t startup_ns, SglangCapabilityV1* batch,
                           SglangStringV1* accelerator, SglangErrorV1* error) {
    try {
        auto runtime = std::make_unique<Runtime>(std::move(settings), providers, startup_ns);
        auto* loaded = runtime.get();
        *batch = {&batch_api(), runtime.release()};
        loaded->load();
        *accelerator =
            loaded->decoder ? bytes(loaded->decoder->accelerator_name()) : SglangStringV1{};
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int destroy_decoder_runtime(void* context, SglangErrorV1* error) {
    try {
        auto* runtime = static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(runtime->providers.execution);
        if (runtime->decoder)
            runtime->decoder->quiesce();
        runtime->vision.close();
        delete runtime;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return runtime_exception(error);
    }
}

int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error) {
    try {
        auto& model = *static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(model.providers.execution);
        *out = model.vision.encode(model.config.checkpoint, model.config.device, parts, count,
                                   cancelled, cancellation);
        return *out != nullptr ? SGLANG_MODEL_OK : SGLANG_MODEL_CANCELLED;
    } catch (...) {
        return runtime_exception(error);
    }
}

int runtime_exception(SglangErrorV1* error) noexcept {
    try {
        throw;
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
}
