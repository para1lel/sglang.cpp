#include "sglang/abi/kvcache.h"
#include "sglang/kvcache_lmcache/config.h"
#include "sglang/kvcache_lmcache/service.h"
#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
namespace sglang::kvcache_lmcache {
namespace {
struct PluginInstance {
    std::unique_ptr<LmcacheService> service;
};

int32_t set_error(SglangErrorV1* err, int32_t code, std::string_view msg) noexcept {
    if (err != nullptr) {
        const size_t n = std::min(msg.size(), sizeof(err->message) - 1);
        if (n != 0)
            std::memcpy(err->message, msg.data(), n);
        err->message[n] = '\0';
    }
    return code;
}

int32_t from_exception(SglangErrorV1* err) noexcept {
    try {
        throw;
    } catch (const std::invalid_argument& e) {
        return set_error(err, SGLANG_KVCACHE_INVALID, e.what());
    } catch (const std::exception& e) {
        return set_error(err, SGLANG_KVCACHE_ERROR, e.what());
    } catch (...) {
        return set_error(err, SGLANG_KVCACHE_ERROR, "Unknown kvcache-lmcache error");
    }
}

LmcacheService* service_of(void* ctx) noexcept {
    return ctx == nullptr ? nullptr : static_cast<PluginInstance*>(ctx)->service.get();
}

int32_t api_info(void* ctx, SglangKvCacheInfoV1* out) {
    const auto* svc = service_of(ctx);
    if (svc == nullptr || out == nullptr)
        return SGLANG_KVCACHE_INVALID;
    svc->info(out);
    return SGLANG_KVCACHE_OK;
}

int32_t api_ready(void* ctx) {
    const auto* svc = service_of(ctx);
    return (svc != nullptr && svc->ready()) ? 1 : 0;
}

int32_t api_lookup_prefix_hint(void* ctx, const SglangKvKeyV1* keys, uint32_t key_count,
                               uint32_t* matched_pages_out) {
    const auto* svc = service_of(ctx);
    if (svc == nullptr || matched_pages_out == nullptr)
        return SGLANG_KVCACHE_INVALID;
    *matched_pages_out = svc->lookup_prefix_hint(keys, key_count);
    return SGLANG_KVCACHE_OK;
}

int32_t api_store_async(void* ctx, const SglangKvStoreReqV1* req, SglangKvDoneFnV1 on_done,
                        void* user_ctx, SglangErrorV1* error) {
    auto* svc = service_of(ctx);
    if (svc == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Missing kvcache-lmcache instance");
    try {
        std::string err;
        const int32_t rc = svc->store_async(req, on_done, user_ctx, err);
        return rc == SGLANG_KVCACHE_OK ? rc : set_error(error, rc, err);
    } catch (...) {
        return from_exception(error);
    }
}

int32_t api_load_sync(void* ctx, const SglangKvLoadReqV1* req, uint32_t* loaded_pages_out,
                      SglangErrorV1* error) {
    auto* svc = service_of(ctx);
    if (svc == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Missing kvcache-lmcache instance");
    try {
        std::string err;
        const int32_t rc = svc->load_sync(req, loaded_pages_out, err);
        return rc == SGLANG_KVCACHE_OK ? rc : set_error(error, rc, err);
    } catch (...) {
        return from_exception(error);
    }
}

int32_t api_load_async(void* ctx, const SglangKvLoadReqV1* req, SglangKvDoneFnV1 on_done,
                       void* user_ctx, SglangErrorV1* error) {
    auto* svc = service_of(ctx);
    if (svc == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Missing kvcache-lmcache instance");
    try {
        std::string err;
        const int32_t rc = svc->load_async(req, on_done, user_ctx, err);
        return rc == SGLANG_KVCACHE_OK ? rc : set_error(error, rc, err);
    } catch (...) {
        return from_exception(error);
    }
}

int32_t api_drain(void* ctx, uint32_t timeout_ms, SglangErrorV1* error) {
    auto* svc = service_of(ctx);
    if (svc == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Missing kvcache-lmcache instance");
    try {
        std::string err;
        const int32_t rc = svc->drain(timeout_ms, err);
        return rc == SGLANG_KVCACHE_OK ? rc : set_error(error, rc, err);
    } catch (...) {
        return from_exception(error);
    }
}

int32_t api_clear(void* ctx, SglangErrorV1* error) {
    auto* svc = service_of(ctx);
    if (svc == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Missing kvcache-lmcache instance");
    try {
        std::string err;
        const int32_t rc = svc->clear(err);
        return rc == SGLANG_KVCACHE_OK ? rc : set_error(error, rc, err);
    } catch (...) {
        return from_exception(error);
    }
}

int32_t api_query_json(void* ctx, const char* topic, SglangByteSinkV2 sink, void* sink_ctx,
                       SglangErrorV1* error) {
    const auto* svc = service_of(ctx);
    if (svc == nullptr || sink == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Invalid query_json arguments");
    try {
        const std::string body = svc->query_json(topic);
        const int rc = sink(sink_ctx, {body.data(), body.size()});
        return rc == 0 ? SGLANG_KVCACHE_OK
                       : set_error(error, SGLANG_KVCACHE_ERROR, "Byte sink rejected JSON output");
    } catch (...) {
        return from_exception(error);
    }
}

constexpr SglangKvCacheExternalV1 kKvCacheApi{
    sizeof(SglangKvCacheExternalV1),
    api_info,
    api_ready,
    api_lookup_prefix_hint,
    api_store_async,
    api_load_sync,
    api_load_async,
    api_drain,
    api_clear,
    api_query_json,
};

constexpr SglangCapabilitySpecV1 kProvides[]{
    {SGLANG_KVCACHE_EXTERNAL_CAPABILITY, SGLANG_KVCACHE_EXTERNAL_VERSION},
};

int plugin_validate_args(const SglangPluginArgsV1* args, SglangErrorV1* error) {
    try {
        (void)parse_lmcache_config(args);
        return 0;
    } catch (...) {
        return from_exception(error);
    }
}

int plugin_start(const SglangHostV2* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error) {
    (void)host;
    if (instance == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Missing instance output pointer");
    *instance = nullptr;
    try {
        auto cfg = parse_lmcache_config(args);
        auto inst = std::make_unique<PluginInstance>();
        inst->service = std::make_unique<LmcacheService>(std::move(cfg));
        std::string err;
        if (!inst->service->start(err))
            return set_error(error, SGLANG_KVCACHE_ERROR, err);
        *instance = inst.release();
        return 0;
    } catch (...) {
        return from_exception(error);
    }
}

int plugin_activate(void* instance, SglangErrorV1* error) {
    auto* svc = service_of(instance);
    if (svc == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Missing kvcache-lmcache instance");
    svc->activate();
    return 0;
}

int plugin_quiesce(void* instance, SglangErrorV1* error) {
    if (error != nullptr)
        error->message[0] = '\0';
    if (auto* svc = service_of(instance); svc != nullptr)
        svc->quiesce();
    return 0;
}

int plugin_stop(void* instance, SglangErrorV1* error) {
    if (error != nullptr)
        error->message[0] = '\0';
    if (instance != nullptr) {
        auto* inst = static_cast<PluginInstance*>(instance);
        if (inst->service)
            inst->service->stop();
        delete inst;
    }
    return 0;
}

int plugin_ready(void* instance) {
    const auto* svc = service_of(instance);
    if (svc == nullptr)
        return 0;
    SglangKvCacheInfoV1 info{};
    svc->info(&info);
    if (info.enabled == 0)
        return 1;
    return svc->ready() ? 1 : 0;
}

int plugin_get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                          SglangErrorV1* error) {
    if (instance == nullptr || name == nullptr || capability == nullptr)
        return set_error(error, SGLANG_KVCACHE_INVALID, "Invalid get_capability arguments");
    if (std::string_view(name) == SGLANG_KVCACHE_EXTERNAL_CAPABILITY) {
        capability->api = &kKvCacheApi;
        capability->context = instance;
        return 0;
    }
    return set_error(error, SGLANG_KVCACHE_NOT_FOUND, "Unknown capability requested");
}

const SglangPluginV2 kPluginDescriptor{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "kvcache-lmcache",
    "1.0.0",
    SGLANG_PLUGIN_FLAG_NONE,
    nullptr,
    0,
    kProvides,
    1,
    lmcache_plugin_usage(),
    plugin_validate_args,
    plugin_start,
    plugin_activate,
    plugin_quiesce,
    plugin_stop,
    plugin_ready,
    plugin_get_capability,
};
}
}

extern "C" const SglangPluginV2* sglang_plugin_v2() {
    return &sglang::kvcache_lmcache::kPluginDescriptor;
}
