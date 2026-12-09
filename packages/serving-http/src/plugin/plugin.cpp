#include "sglang/abi/engine.h"
#include "sglang/abi/model.h"
#include "sglang/core/plugin_api.h"
#include "sglang/serving_http/endpoints.h"
#include "sglang/serving_http/http_transport.h"
#include "sglang/serving_http/service_control.h"
#include "sglang/serving_http/telemetry.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sglang::serving_http {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kDefaultMaxBody = std::size_t{2} * 1024 * 1024;
constexpr std::size_t kImageMaxBody = std::size_t{16} * 1024 * 1024;
constexpr std::size_t kMaxBodyCeiling = std::size_t{64} * 1024 * 1024;

struct HttpPluginCapV1 {
    uint32_t struct_size = sizeof(HttpPluginCapV1);
};
constexpr HttpPluginCapV1 kHttpCapApi{};

struct PluginOptions {
    int port = 17384;
    std::size_t max_body_bytes = kDefaultMaxBody;
    bool max_body_explicit = false;
    int drain_timeout_s = 30;
    bool enable_response_store = false;
    std::string launch_command;
};

struct PluginInstance {
    Telemetry telemetry;
    ServiceControl svc{telemetry};
    std::unique_ptr<ServingApp> app;
    std::unique_ptr<HttpTransport> transport;
    std::chrono::milliseconds drain_timeout{30000};
};

int set_error(SglangErrorV1* err, const char* msg) noexcept {
    if (err != nullptr) {
        const std::string_view text(msg != nullptr ? msg : "serving-http error");
        const std::size_t n = std::min(text.size(), sizeof(err->message) - 1);
        if (n != 0)
            std::memcpy(err->message, text.data(), n);
        err->message[n] = '\0';
    }
    return 1;
}

template <typename T> bool parse_int_range(std::string_view v, T lo, T hi, T& out) {
    if (v.empty())
        return false;
    T parsed{};
    const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), parsed);
    if (ec != std::errc{} || end != v.data() + v.size() || parsed < lo || parsed > hi)
        return false;
    out = parsed;
    return true;
}

std::string join_launch_command(const SglangPluginArgsV1& args) {
    std::string cmd;
    for (int i = 0; i < args.argc; ++i) {
        if (i > 0)
            cmd.push_back(' ');
        if (args.argv[i] != nullptr)
            cmd.append(args.argv[i]);
    }
    return cmd;
}

void apply_plugin_option(std::string_view key, PluginOptions& out, std::string_view val) {
    if (key == "--port") {
        if (!parse_int_range<int>(val, 1, 65535, out.port))
            throw std::invalid_argument("Expected --port in 1..65535");
    } else if (key == "--max-body-bytes" || key == "--http-max-body-bytes") {
        if (!parse_int_range<std::size_t>(val, 1, kMaxBodyCeiling, out.max_body_bytes))
            throw std::invalid_argument("Expected body limit in 1..67108864");
        out.max_body_explicit = true;
    } else if (!parse_int_range<int>(val, 0, 3600, out.drain_timeout_s)) {
        throw std::invalid_argument("Expected --drain-timeout-s in 0..3600");
    }
}

bool is_value_option(std::string_view key) noexcept {
    return key == "--port" || key == "--max-body-bytes" || key == "--http-max-body-bytes" ||
           key == "--drain-timeout-s";
}

PluginOptions parse_plugin_args(const SglangPluginArgsV1* args, bool record_launch) {
    PluginOptions out;
    if (args == nullptr || args->argv == nullptr || args->argc <= 0)
        return out;
    if (record_launch)
        out.launch_command = join_launch_command(*args);
    for (int i = 1; i < args->argc; ++i) {
        if (args->argv[i] == nullptr)
            continue;
        const std::string_view arg(args->argv[i]);
        const auto eq = arg.find('=');
        const auto key = eq == std::string_view::npos ? arg : arg.substr(0, eq);
        if (key == "--enable-response-store") {
            if (eq != std::string_view::npos)
                throw std::invalid_argument("--enable-response-store takes no value");
            out.enable_response_store = true;
            continue;
        }
        if (!is_value_option(key))
            continue;
        std::string_view val;
        if (eq != std::string_view::npos) {
            val = arg.substr(eq + 1);
        } else if (i + 1 < args->argc && args->argv[i + 1] != nullptr) {
            val = args->argv[++i];
        } else {
            throw std::invalid_argument("Missing value for " + std::string(key));
        }
        apply_plugin_option(key, out, val);
    }
    return out;
}

bool resolve_optional(const SglangHostV2* host, const char* name, SglangCapabilityV1& out) {
    SglangErrorV1 err{};
    const int rc = host->resolve(host->ctx, name, &out, &err);
    if (rc == SGLANG_RESOLVE_FOUND)
        return true;
    if (rc == SGLANG_RESOLVE_NOT_FOUND)
        return false;
    throw std::runtime_error(err.message[0] != '\0' ? err.message
                                                    : "Failed to resolve optional capability");
}

bool model_has_image(const SglangCapabilityV1& cap) {
    const auto* api = static_cast<const SglangModelV2*>(cap.api);
    if (api == nullptr || api->struct_size < sizeof(SglangModelV2) || api->profile == nullptr ||
        cap.context == nullptr)
        return false;
    const auto* prof = api->profile(cap.context);
    return prof != nullptr && (prof->feature_flags & SGLANG_MODEL_FEAT_IMAGE) != 0U;
}

int validate_args_cb(const SglangPluginArgsV1* args, SglangErrorV1* error) noexcept {
    try {
        static_cast<void>(parse_plugin_args(args, false));
        return 0;
    } catch (const std::exception& e) {
        return set_error(error, e.what());
    } catch (...) {
        return set_error(error, "Invalid serving-http arguments");
    }
}

int start_cb(const SglangHostV2* host, const SglangPluginArgsV1* args, void** instance,
             SglangErrorV1* error) noexcept {
    try {
        if (host == nullptr || host->struct_size < sizeof(SglangHostV2) ||
            host->resolve == nullptr || instance == nullptr)
            return set_error(error, "Invalid plugin host");
        static_cast<void>(std::signal(SIGPIPE, SIG_IGN));
        const auto t0 = Clock::now();
        const auto opts = parse_plugin_args(args, true);
        SglangCapabilityV1 model_cap{};
        SglangCapabilityV1 engine_cap{};
        const bool has_model = resolve_optional(host, SGLANG_MODEL_CAPABILITY_V2, model_cap);
        const bool has_engine = resolve_optional(host, SGLANG_ENGINE_CAPABILITY, engine_cap);
        std::size_t max_body = opts.max_body_bytes;
        if (!opts.max_body_explicit && has_model && model_has_image(model_cap))
            max_body = kImageMaxBody;
        auto inst = std::make_unique<PluginInstance>();
        inst->drain_timeout = std::chrono::milliseconds(opts.drain_timeout_s * 1000);
        if (has_model && has_engine) {
            ServingAppOptions app_opts{opts.port, opts.enable_response_store, opts.launch_command};
            inst->app =
                std::make_unique<ServingApp>(std::move(app_opts), model_cap, engine_cap, t0);
        }
        inst->transport = std::make_unique<HttpTransport>(opts.port, max_body, host, inst->svc,
                                                          inst->telemetry, inst->app.get());
        inst->transport->start();
        std::cerr << "Listening on http://127.0.0.1:" << opts.port << '\n';
        *instance = inst.release();
        return 0;
    } catch (const std::exception& e) {
        return set_error(error, e.what());
    } catch (...) {
        return set_error(error, "Failed to start serving-http plugin");
    }
}

int activate_cb(void* instance, SglangErrorV1* error) noexcept {
    try {
        if (instance == nullptr)
            return set_error(error, "Null serving-http instance");
        static_cast<PluginInstance*>(instance)->svc.activate(1);
        return 0;
    } catch (const std::exception& e) {
        return set_error(error, e.what());
    } catch (...) {
        return set_error(error, "Failed to activate serving-http plugin");
    }
}

int quiesce_cb(void* instance, SglangErrorV1* error) noexcept {
    try {
        if (instance == nullptr)
            return 0;
        auto* inst = static_cast<PluginInstance*>(instance);
        inst->svc.begin_shutdown();
        const auto deadline = Clock::now() + inst->drain_timeout;
        inst->svc.wait_idle_for(inst->drain_timeout);
        if (inst->app) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::max(Clock::duration::zero(), deadline - Clock::now()));
            inst->app->quiesce(rem);
        }
        return 0;
    } catch (const std::exception& e) {
        return set_error(error, e.what());
    } catch (...) {
        return set_error(error, "Failed to quiesce serving-http plugin");
    }
}

int stop_cb(void* instance, SglangErrorV1* error) noexcept {
    try {
        if (instance == nullptr)
            return 0;
        auto* inst = static_cast<PluginInstance*>(instance);
        inst->svc.begin_shutdown();
        if (inst->transport)
            inst->transport->stop();
        if (inst->app)
            inst->app->stop();
        delete inst;
        return 0;
    } catch (const std::exception& e) {
        return set_error(error, e.what());
    } catch (...) {
        return set_error(error, "Failed to stop serving-http plugin");
    }
}

int ready_cb(void* instance) noexcept {
    try {
        if (instance == nullptr)
            return 0;
        auto* inst = static_cast<PluginInstance*>(instance);
        return inst->svc.active() && (!inst->app || inst->app->ready()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int get_capability_cb(void* instance, const char* name, SglangCapabilityV1* capability,
                      SglangErrorV1* error) noexcept {
    if (instance == nullptr || name == nullptr || capability == nullptr)
        return set_error(error, "Invalid capability request");
    if (std::string_view(name) == "sglang.serving.http") {
        *capability = {&kHttpCapApi, instance};
        return 0;
    }
    return set_error(error, "Unknown capability");
}

constexpr SglangDepV2 kDeps[] = {
    {SGLANG_ENGINE_CAPABILITY, "^1.0.0", SGLANG_DEP_OPTIONAL},
    {SGLANG_MODEL_CAPABILITY_V2, "^2.0.0", SGLANG_DEP_OPTIONAL},
};

constexpr SglangCapabilitySpecV1 kProvides[] = {
    {"sglang.serving.http", "1.0.0"},
};

constexpr char kUsage[] =
    "serving-http options:\n"
    "  --port N                    Loopback HTTP listen port (1-65535, default 17384)\n"
    "  --max-body-bytes N          Max HTTP request body bytes (alias --http-max-body-bytes)\n"
    "  --drain-timeout-s N         Graceful quiesce drain timeout in seconds (0-3600, default 30)\n"
    "  --enable-response-store     Enable stateful /v1/responses storage\n";

constexpr SglangPluginV2 kPlugin = {
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "serving-http",
    "1.0.0",
    SGLANG_PLUGIN_FLAG_NONE,
    kDeps,
    std::size(kDeps),
    kProvides,
    std::size(kProvides),
    kUsage,
    validate_args_cb,
    start_cb,
    activate_cb,
    quiesce_cb,
    stop_cb,
    ready_cb,
    get_capability_cb,
};

}
}

extern "C" const SglangPluginV2* sglang_plugin_v2() {
    return &sglang::serving_http::kPlugin;
}
