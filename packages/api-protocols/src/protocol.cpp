#include "sglang/model_batch_api.h"
#include "sglang/server/batch_client.h"
#include "sglang/server/completions.h"
#include "sglang/server/decisions.h"
#include "sglang/server/http.h"
#include "sglang/server/native_generate.h"
#include "sglang/server/ollama_discovery.h"
#include "sglang/server/prefix_controls.h"
#include "sglang/server/responses.h"
#include "sglang/server/score.h"
#include "sglang/server/tokenization.h"
#include "sglang/server/vision_completion.h"
#include "sglang/service_control.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <iterator>
#include <utility>

namespace sglang::server {
namespace {

struct Arguments {
    int port = 17384;
    bool enable_response_store = false;
    std::string launch_command = "sglang-server";
};

bool flag_option(std::string_view option) {
    return option == "--trace-batches" || option == "--enable-response-store" ||
           option == "--eager" || option == "--batch-cuda-graphs";
}

bool visible_option(std::string_view option) {
    constexpr std::string_view options[]{
        "--sampling-defaults",
        "--reasoning-parser",
        "--tool-call-parser",
        "--device",
        "--port",
        "--max-active",
        "--max-num-batched-tokens",
        "--prefix-cache-entries",
        "--gpu-memory-utilization",
        "--prefix-gqa-pages",
        "--prefix-gdn-slots",
        "--mtp-steps",
        "--mtp-k",
        "--tp",
        "--dp",
        "--ep",
        "--dep-cache-pages",
        "--dep-max-active",
        "--dep-max-target-rows",
        "--dep-max-waiting",
        "--dep-prefix-rewind",
        "--dep-mtp-steps",
    };
    return std::ranges::find(options, option) != std::end(options);
}

int parse_port(std::string_view value) {
    int port = 0;
    const auto* end = value.data() + value.size();
    const auto* begin = value.data();
    const auto parsed = std::from_chars(begin, end, port);
    if (parsed.ec != std::errc{} || parsed.ptr != end || port < 1 || port > 65535) {
        throw std::invalid_argument("Expected a TCP port in [1, 65535]");
    }
    return port;
}

Arguments parse_arguments(const SglangPluginArgsV1& args, bool record_launch_command) {
    Arguments arguments;
    for (int index = 1; index < args.argc; ++index) {
        const std::string_view option = args.argv[index];
        if (option.starts_with("--service-warm-seconds=")) {
            continue;
        }
        if (option.starts_with("--http-max-body-bytes=")) {
            if (record_launch_command) {
                arguments.launch_command += ' ';
                arguments.launch_command += option;
            }
            continue;
        }
        if (record_launch_command) {
            arguments.launch_command += ' ';
            arguments.launch_command += option;
        }
        if (flag_option(option)) {
            arguments.enable_response_store |= option == "--enable-response-store";
            continue;
        }
        if (++index == args.argc) {
            throw std::invalid_argument("Missing value for " + std::string(option));
        }
        const std::string_view value = args.argv[index];
        const bool visible = visible_option(option);
        if (option == "--port") {
            arguments.port = parse_port(value);
        } else if (!visible && option != "--checkpoint") {
            throw std::invalid_argument("Invalid argument " + std::string(option));
        }
        if (record_launch_command) {
            arguments.launch_command += ' ';
            arguments.launch_command += visible ? value : "'<redacted>'";
        }
    }
    return arguments;
}

class ModelRuntime {
  public:
    explicit ModelRuntime(SglangCapabilityV1 capability)
        : api_(static_cast<const SglangModelBatchV1*>(capability.api)),
          context_(capability.context) {
        if (api_ == nullptr || api_->struct_size < sizeof(*api_) || api_->backend == nullptr ||
            api_->device == nullptr) {
            throw std::invalid_argument("Invalid model batch capability");
        }
    }

    SglangModelBackendV1 backend() const {
        SglangModelBackendV1 result{};
        SglangErrorV1 error{};
        model_status(api_->backend(context_, &result, &error), error);
        return result;
    }

    std::optional<SglangModelDeviceV1> device(int rank) const {
        SglangModelDeviceV1 result{};
        SglangErrorV1 error{};
        const int status = api_->device(context_, rank, &result, &error);
        if (status == SGLANG_MODEL_INVALID) {
            return std::nullopt;
        }
        model_status(status, error);
        return result;
    }

  private:
    const SglangModelBatchV1* api_;
    void* context_;
};

std::string health_json(const SglangSchedulerConfigV1& config) {
    return "{\"max_active\":" + std::to_string(config.max_active) +
           ",\"max_num_batched_tokens\":" + std::to_string(config.max_num_batched_tokens) + "}";
}

void append_parser(std::string& body, bool enabled, std::string_view parser) {
    if (enabled) {
        json::append_quoted(body, parser);
    } else {
        body += "null";
    }
}

std::string model_info_json(const Tokenizer& tokenizer) {
    const auto& profile = tokenizer.profile();
    std::string body = R"({"model_path":)";
    const auto checkpoint = view(profile.checkpoint);
    sglang::json::append_quoted(body, checkpoint);
    body += R"(,"served_model_name":)";
    sglang::json::append_quoted(body, view(profile.served_name));
    body += R"(,"tokenizer_path":)";
    sglang::json::append_quoted(body, checkpoint);
    body += R"(,"is_generation":true,"preferred_sampling_params":null,)";
    body += R"("weight_version":)";
    sglang::json::append_quoted(body, view(profile.weight_version));
    body += R"(,"load_format":)";
    sglang::json::append_quoted(body, view(profile.load_format));
    body += R"(,"reasoning_parser":)";
    append_parser(body, tokenizer.text_chat_reasoning().value_or(profile.reasoning_enabled != 0),
                  view(profile.reasoning_parser));
    body += R"(,"tool_call_parser":)";
    append_parser(body, profile.tool_calls_enabled != 0, view(profile.tool_call_parser));
    body += R"(,"disaggregation_mode":"null","has_image_understanding":)";
    body += (profile.has_image_understanding != 0) ? "true" : "false";
    body += R"(,"has_audio_understanding":)";
    body += (profile.has_audio_understanding != 0) ? "true" : "false";
    body += R"(,"model_type":)";
    sglang::json::append_quoted(body, view(profile.model_type));
    body += R"(,"architectures":[)";
    sglang::json::append_quoted(body, view(profile.architecture));
    body += "]}";
    return body;
}

void append_memory_pools(std::string& body, const ModelRuntime& model, int ranks) {
    body += R"(,"device_memory_pools":[)";
    bool first = true;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto device = model.device(rank);
        if (!device) {
            continue;
        }
        if (!std::exchange(first, false)) {
            body += ',';
        }
        body += R"({"device":)" + std::to_string(device->ordinal);
        body += R"(,"capacity_bytes":)" + std::to_string(device->capacity_bytes);
        body += R"(,"budget_bytes":)" + std::to_string(device->budget_bytes);
        body += R"(,"cache_bytes":)" + std::to_string(device->cache_bytes);
        body += R"(,"available_bytes":)" + std::to_string(device->available_bytes);
        body += R"(,"cache_available_bytes":)" + std::to_string(device->cache_available_bytes);
        body += '}';
    }
    body += ']';
}

std::string draft_seed_fc_json(int mtp_steps, const SglangModelBackendV1& backend) {
    const std::string field = R"(,"mtp_seed_fc":)";
    if (mtp_steps == 0) {
        return field + "null";
    }
    if ((backend.tensor_core_prefill == 0) || (backend.draft_wmma_seed_fc == 0)) {
        return field + R"({"preferred":"simt_bf16_fp32"})";
    }
    return field +
           R"({"preferred":"tma_tcgen05_bf16_fp32","fallback":"wmma_bf16_fp32",)"
           R"("outside_shape_limits":"simt_bf16_fp32",)"
           R"("min_prompt_tokens":)" +
           std::to_string(backend.draft_seed_min_prompt_tokens) + R"(,"min_rows":)" +
           std::to_string(backend.draft_seed_min_rows) + R"(,"max_rows":)" +
           std::to_string(backend.draft_seed_max_rows) + "}";
}

void append_dep_state(std::string& body, const SglangSchedulerDepMetricsV1& dep, bool ready) {
    body += R"(,"ep_size":)" + std::to_string(dep.rank_count);
    body += R"(,"dep_prefix_rewind_rows":)" + std::to_string(dep.rewind_rows);
    body += R"(,"dep_page_tokens":)" + std::to_string(dep.page_tokens);
    body += R"(,"dep_page_bytes":)" + std::to_string(dep.page_bytes);
    body += R"(,"dep_cache_pages_per_rank":)" + std::to_string(dep.page_capacity_per_rank);
    body += R"(,"dep_max_target_rows_per_rank":)" + std::to_string(dep.max_target_rows_per_rank);
    body += R"(,"dep_max_waiting_per_rank":)" + std::to_string(dep.max_waiting_per_rank);
    body += R"(,"internal_states":[)";
    for (int rank = 0; rank < dep.rank_count; ++rank) {
        if (rank != 0) {
            body += ',';
        }
        const auto& values = dep.ranks[rank];
        body += R"({"dp_rank":)" + std::to_string(rank);
        body += R"(,"world_size":)" + std::to_string(dep.rank_count);
        body += R"(,"effective_max_running_requests_per_dp":)" +
                std::to_string(dep.max_active_per_rank);
        body += R"(,"ready":)";
        body += ready ? "true" : "false";
        body += R"(,"num_running_reqs":)" + std::to_string(values.active);
        body += R"(,"num_waiting_reqs":)" + std::to_string(values.waiting);
        body += R"(,"resident_pages":)" + std::to_string(values.resident_pages) + '}';
    }
    body += ']';
}

std::string server_info_json(const Arguments& arguments, double startup_seconds,
                             const BatchService& service, const ModelRuntime& model,
                             const Tokenizer& tokenizer) {
    const auto& profile = tokenizer.profile();
    const auto state = service.runtime_state();
    const auto& config = service.config();
    const auto dep = config.dp_size > 1 ? service.metrics().dep : std::nullopt;
    const auto backend = model.backend();
    const bool draft_enabled = config.mtp_steps != 0;
    std::string body = R"({"frontend":"cpp","version":null,"supports_inline_system":)";
    body += (profile.supports_inline_system != 0) ? "true" : "false";
    body += R"(,"enable_multimodal":)";
    body += (profile.has_image_understanding != 0) ? "true" : "false";
    body += R"(,"host":"127.0.0.1","dp_size":)" + std::to_string(config.dp_size);
    body += R"(,"tp_size":)" + std::to_string(config.tp_size);
    body += R"(,"pp_size":)" + std::to_string(config.pp_size);
    body += R"(,"launch_command":)";
    sglang::json::append_quoted(body, arguments.launch_command);
    body += R"(,"model_path":)";
    sglang::json::append_quoted(body, view(profile.checkpoint));
    body += R"(,"tokenizer_path":)";
    sglang::json::append_quoted(body, view(profile.checkpoint));
    body += R"(,"served_model_name":)";
    sglang::json::append_quoted(body, view(profile.served_name));
    body += R"(,"port":)" + std::to_string(arguments.port);
    body += R"(,"device":)" + std::to_string(backend.device);
    body += R"(,"tensor_parallel":)" + std::to_string(backend.tp_size);
    body += R"(,"gpu_memory_utilization":)" + std::to_string(backend.gpu_memory_utilization);
    body += R"(,"prefix_gqa_pages":)" + std::to_string(config.prefix_gqa_pages);
    body += R"(,"prefix_gdn_slots":)" + std::to_string(config.prefix_gdn_slots);
    body += R"(,"resident_prefix_cache":)";
    body += (config.prefix_cache_enabled != 0) ? "true" : "false";
    append_memory_pools(body, model, dep ? dep->rank_count : backend.tp_size);
    body += R"(,"max_running_requests":)" + std::to_string(config.max_active);
    body += R"(,"max_num_batched_tokens":)" + std::to_string(config.max_num_batched_tokens);
    body += R"(,"mtp_steps":)" + std::to_string(config.mtp_steps);
    body += R"(,"mtp_int8_head":)";
    body += (backend.has_int8_draft_head != 0) ? "true" : "false";
    body += R"(,"mtp_online_gqa":)";
    body += (backend.draft_online_attention != 0) && draft_enabled && config.max_active >= 2
                ? "true"
                : "false";
    body += R"(,"certified_int8_verify_head":)";
    body += (backend.has_certified_vocab != 0) ? "true" : "false";
    body += R"(,"prefix_cache_entries":0)";
    body += R"(,"fp8_prefill":)";
    const bool tc_prefill = backend.tensor_core_prefill != 0;
    sglang::json::append_quoted(body, tc_prefill ? "tensor-core" : "exact");
    body += R"(,"target_gqa":)";
    sglang::json::append_quoted(body, (backend.grouped_target_attention != 0) ? "grouped-split"
                                                                              : "exact");
    body += R"(,"paired_prefill":)";
    const bool paired_prefill = (backend.paired_prefill != 0) && config.max_active >= 2 &&
                                config.max_num_batched_tokens >= backend.paired_prefill_threshold;
    body += paired_prefill ? "true" : "false";
    body += R"(,"sampling_defaults":)";
    body += (profile.use_model_sampling_defaults != 0) ? "\"model\"" : "\"openai\"";
    body += R"(,"reasoning_parser":)";
    append_parser(body, tokenizer.text_chat_reasoning().value_or(profile.reasoning_enabled != 0),
                  view(profile.reasoning_parser));
    body += R"(,"tool_call_parser":)";
    append_parser(body, profile.tool_calls_enabled != 0, view(profile.tool_call_parser));
    body += R"(,"eager":)";
    body += (config.eager != 0) ? "true" : "false";
    body += R"(,"trace_batches":)";
    body += (config.trace_batches != 0) ? "true" : "false";
    body += R"(,"batch_cuda_graphs":)";
    body += (config.eager == 0) ? "true" : "false";
    body += R"(,"startup_time":{"server_e2e":)" + std::to_string(startup_seconds) + '}';
    if (dep) {
        append_dep_state(body, *dep, state.ready);
        return body + '}';
    }
    body += R"(,"internal_states":[{"dp_rank":0,"world_size":1)";
    body += R"(,"effective_max_running_requests_per_dp":)" + std::to_string(config.max_active);
    body += R"(,"ready":)";
    body += state.ready ? "true" : "false";
    body += R"(,"num_running_reqs":)" + std::to_string(state.running_requests);
    body += R"(,"generation_tokens_total":)" + std::to_string(state.generation_tokens);
    return body + "}]" + draft_seed_fc_json(config.mtp_steps, backend) + "}";
}

constexpr char protocol_usage[] =
    "sglang-server options: [--checkpoint PATH] [--device ORDINAL]"
    " [--max-active N] [--mtp-steps N] [--eager] [--tp N]\n"
    "                       [--max-num-batched-tokens N] [--trace-batches]\n"
    "                       [--gpu-memory-utilization FRACTION]\n"
    "                       [--prefix-gqa-pages N] [--prefix-gdn-slots N]\n"
    "                       [--prefix-cache-entries 0]\n"
    "                       [--reasoning-parser qwen3|none]\n"
    "                       [--tool-call-parser qwen3_coder]\n"
    "                       [--enable-response-store]\n"
    "                       [--http-max-body-bytes=N]\n"
    "DeepSeek V4.1 Flash: [--tp 1 --dp 4 --ep 4] [--dep-mtp-steps 0|5]\n"
    "                     [--dep-max-active N] [--dep-max-waiting N]\n"
    "                     [--dep-max-target-rows N] [--dep-cache-pages N]\n"
    "                     [--dep-prefix-rewind N]\n"
    "                     [--reasoning-parser deepseek_v41]\n"
    "                     [--tool-call-parser deepseek_v41]\n"
    "Waiting completions: up to --max-active. Full queue returns HTTP 503.\n"
    "Target rows per step: 32768 by default, range 1-32768.\n"
    "MTP steps: 4 by default, range 0-4. --mtp-k is an alias.\n"
    "Tensor parallel: 1 by default. --tp 2 shards the model across\n"
    "the device and its successor.\n"
    "Eligible greedy output logprobs use the configured MTP depth.\n"
    "Batch graphs: enabled by default for eligible decode steps.\n"
    "Eager decode: disable graph replay.\n"
    "GPU memory fraction defaults to 0.92. Prefix capacities of zero are automatic.\n"
    "Resident GPU prefix reuse is enabled by default.\n"
    "Set --prefix-cache-entries 0 to disable resident prefix reuse.\n";

std::chrono::duration<double>
startup_elapsed(std::uint64_t model_started,
                std::chrono::steady_clock::time_point protocol_started) {
    using Clock = std::chrono::steady_clock;
    const auto start = model_started == 0
                           ? protocol_started
                           : Clock::time_point(std::chrono::nanoseconds(model_started));
    return Clock::now() - start;
}

const SglangServiceControlV1& control_table(SglangCapabilityV1 capability) {
    const auto* api = static_cast<const SglangServiceControlV1*>(capability.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->add_hooks == nullptr ||
        api->remove_hooks == nullptr) {
        throw std::invalid_argument("Invalid service-control capability");
    }
    return *api;
}

struct Providers {
    SglangCapabilityV1 model{};
    SglangCapabilityV1 model_batch{};
    SglangCapabilityV1 scheduler{};
    SglangCapabilityV1 control{};
    SglangCapabilityV1 tokenization{};
    const void* model_instance = nullptr;
};

const void* paired_model_instance(const Providers& providers) {
    const auto* model = static_cast<const SglangModelV1*>(providers.model.api);
    const auto* batch = static_cast<const SglangModelBatchV1*>(providers.model_batch.api);
    constexpr auto size =
        offsetof(SglangModelV1, instance_identity) + sizeof(SglangModelV1::instance_identity);
    if (model == nullptr || model->struct_size < size || model->instance_identity == nullptr ||
        batch == nullptr || batch->struct_size < sizeof(*batch) ||
        batch->instance_identity == nullptr) {
        throw std::invalid_argument("Missing model instance identity capability");
    }
    const auto* instance = model->instance_identity(providers.model.context);
    if (instance == nullptr ||
        instance != batch->instance_identity(providers.model_batch.context)) {
        throw std::invalid_argument("Model and model-batch capabilities must share an instance");
    }
    return instance;
}

class Server {
  public:
    Server(Arguments options, const Providers& providers,
           std::chrono::steady_clock::time_point started)
        : arguments(std::move(options)), tokenizer(providers.model),
          tokenization(providers.tokenization, providers.model_instance), vision(tokenizer.get()),
          service(providers.scheduler, providers.model_instance), model(providers.model_batch),
          control(&control_table(providers.control)), control_context(providers.control.context),
          health(health_json(service.config())), model_info(model_info_json(tokenizer.get())),
          startup(startup_elapsed(model.backend().startup_monotonic_ns, started)),
          native_generate(service, tokenizer), discovery(native_generate, tokenizer.get()),
          response_store(arguments.enable_response_store), connections(make_connections()) {
    }

    std::unique_ptr<ServingConnections> make_connections() {
        auto* media = (tokenizer.get().profile().has_image_understanding != 0) ? &vision : nullptr;
        return std::make_unique<ServingConnections>(
            service, service.config().max_active,
            [this, media](const Socket& connection, int slot, std::string_view body, bool chat) {
                if (chat) {
                    complete_chat(connection, service, slot, tokenizer, body, media);
                } else {
                    complete(connection, service, slot, tokenizer, body);
                }
            },
            health, service.config().prefix_cache_enabled != 0,
            [this](std::string_view body) { return native_generate.prepare(body); },
            [this](const Socket& connection, TokenizationRoute route, std::string_view body) {
                tokenization.serve(connection, route, body);
            },
            model_info,
            [this](const Socket& connection, std::string_view body) {
                native_generate.abort(connection, body);
            },
            [this] {
                return server_info_json(arguments, startup.count(), service, model,
                                        tokenizer.get());
            },
            [this](const Socket& connection, int slot, std::string_view body) {
                serve_score(connection, service, slot, tokenizer.get(), body);
            },
            &discovery,
            [this, media](const Socket& connection, int slot, std::string_view body) {
                complete_messages(connection, service, slot, tokenizer, body, media);
            },
            [this, media](const Socket& connection, int slot, std::string_view body) {
                complete_responses(connection, service, slot, tokenizer, body, response_store,
                                   media);
            },
            &response_store,
            [this](const Socket& connection, int slot, std::string_view body, bool systemone) {
                if (systemone) {
                    serve_systemone(connection, service, slot, tokenizer, body,
                                    view(tokenizer.get().profile().checkpoint), vision);
                } else {
                    serve_decisions(connection, service, slot, tokenizer, body, vision);
                }
            },
            view(tokenizer.get().profile().accelerator), &native_generate, tokenizer.get());
    }

    const Arguments arguments;
    const CompletionTokenizer tokenizer;
    TokenizationClient tokenization;
    VisionCompletion vision;
    BatchService service;
    const ModelRuntime model;
    const SglangServiceControlV1* control;
    void* control_context;
    const std::string health;
    const std::string model_info;
    const std::chrono::duration<double> startup;
    NativeGenerate native_generate;
    const OllamaDiscovery discovery;
    ResponseStore response_store;
    std::unique_ptr<ServingConnections> connections;
    std::uint64_t registration = 0;
};

int validate_headers(void* context, const SglangHttpRequestV1* input) noexcept {
    const auto& server = *static_cast<Server*>(context);
    return validate_http_headers(*server.connections, &server.discovery, *input);
}

void framing_error(void* context, const SglangHttpRequestV1* input, const char* status,
                   const char* message) noexcept {
    const auto& server = *static_cast<Server*>(context);
    write_http_framing_error(*server.connections, &server.discovery, *input, status, message);
}

void dispatch(void* context, const SglangHttpRequestV1* input) noexcept {
    const auto& server = *static_cast<Server*>(context);
    dispatch_http_request(*server.connections, *input);
}

int ready(void* context) noexcept {
    try {
        const auto& server = *static_cast<Server*>(context);
        return static_cast<int>(!server.connections->cancelled().load() && server.service.ready());
    } catch (...) {
        return 0;
    }
}

int reader_capacity(void* context) noexcept {
    return static_cast<Server*>(context)->service.config().max_active + 1;
}

void shutdown(void* context) noexcept {
    try {
        auto& server = *static_cast<Server*>(context);
        server.connections->shutdown();
    } catch (...) {
        std::terminate();
    }
}

void write_plugin_error(SglangErrorV1& error, std::string_view message) noexcept {
    const auto count = std::min(message.size(), sizeof(error.message) - 1);
    std::copy_n(message.begin(), count, error.message);
    error.message[count] = '\0';
}

int validate_args(const SglangPluginArgsV1* args, SglangErrorV1* error) noexcept {
    try {
        static_cast<void>(parse_arguments(*args, false));
        return 0;
    } catch (const std::exception& failure) {
        write_plugin_error(*error, failure.what());
    } catch (...) {
        write_plugin_error(*error, "Unknown protocol argument error");
    }
    return 1;
}

void close(void* context, int shutting_down) noexcept {
    if (shutting_down != 0) {
        shutdown(context);
    }
}

int quiesce(void* context, SglangErrorV1* error) noexcept {
    auto& server = *static_cast<Server*>(context);
    try {
        server.connections->quiesce();
        server.service.quiesce();
        return 0;
    } catch (const std::exception& failure) {
        write_plugin_error(*error, failure.what());
    } catch (...) {
        write_plugin_error(*error, "Unknown protocol quiesce error");
    }
    return 1;
}

constexpr SglangServiceHooksV1 hooks{
    sizeof(SglangServiceHooksV1), nullptr, close, quiesce, nullptr,
};

int cleanup(void* context, SglangErrorV1* error) noexcept {
    const auto* server = static_cast<Server*>(context);
    if (server->registration != 0 &&
        server->control->remove_hooks(server->control_context, server->registration, error) != 0) {
        return 1;
    }
    delete server;
    return 0;
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) noexcept {
    *instance = nullptr;
    try {
        const auto started = std::chrono::steady_clock::now();
        Providers providers{};
        const auto resolve = [&](const char* name, SglangCapabilityV1& result) {
            return host->resolve(host->context, name, &result, error) == 0;
        };
        if (!resolve(SGLANG_MODEL_CAPABILITY, providers.model) ||
            !resolve(SGLANG_MODEL_BATCH_CAPABILITY, providers.model_batch) ||
            !resolve(SGLANG_GENERATION_SCHEDULER_CAPABILITY, providers.scheduler) ||
            !resolve(SGLANG_SERVICE_CONTROL_CAPABILITY, providers.control) ||
            !resolve(SGLANG_API_TOKENIZATION_CAPABILITY, providers.tokenization)) {
            return 1;
        }
        providers.model_instance = paired_model_instance(providers);
        auto candidate = std::make_unique<Server>(parse_arguments(*args, true), providers, started);
        if (host->track_cleanup(host->context, cleanup, candidate.get(), error) != 0) {
            return 1;
        }
        auto* server = candidate.release();
        if (server->control->add_hooks(server->control_context, &hooks, server,
                                       &server->registration, error) != 0) {
            return 1;
        }
        *instance = server;
        return 0;
    } catch (const std::exception& failure) {
        write_plugin_error(*error, failure.what());
    } catch (...) {
        write_plugin_error(*error, "Unknown protocol activation error");
    }
    return 1;
}

int stop(void* instance, SglangErrorV1* error) noexcept {
    if (instance == nullptr) {
        return 0;
    }
    auto& server = *static_cast<Server*>(instance);
    try {
        server.connections->shutdown();
        server.connections->join();
        return 0;
    } catch (const std::exception& failure) {
        write_plugin_error(*error, failure.what());
    } catch (...) {
        write_plugin_error(*error, "Unknown protocol shutdown error");
    }
    return 1;
}

constexpr SglangHttpV1 http{
    sizeof(SglangHttpV1), validate_headers, dispatch, ready,
    reader_capacity,      shutdown,         nullptr,  framing_error,
};

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (std::string_view(name) == SGLANG_HTTP_CAPABILITY) {
        *capability = {&http, instance};
        return 0;
    }
    write_plugin_error(*error, "Unknown protocol capability");
    return 1;
}

constexpr SglangCapabilitySpecV1 capabilities[]{{SGLANG_HTTP_CAPABILITY, SGLANG_HTTP_VERSION}};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_MODEL_CAPABILITY, "^1.0.0"},
    {SGLANG_MODEL_BATCH_CAPABILITY, "^2.0.0"},
    {SGLANG_GENERATION_SCHEDULER_CAPABILITY, "^2.0.0"},
    {SGLANG_SERVICE_CONTROL_CAPABILITY, "^1.0.0"},
    {SGLANG_API_TOKENIZATION_CAPABILITY, "^1.0.0"},
};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,    sizeof(SglangPluginV1), "api-protocols",         "2.0.0", capabilities,
    std::size(capabilities), dependencies,           std::size(dependencies), start,   stop,
    get_capability,          validate_args,          protocol_usage,
};
}
}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::server::plugin;
}
