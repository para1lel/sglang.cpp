#include "sglang/server/prefix_controls.h"

#include "sglang/api_protocols/detail/connection_controls.h"
#include "sglang/server/responses.h"

#include "sglang/json.h"
#include "sglang/server/batch_client.h"
#include "sglang/server/completions.h"
#include "sglang/server/flush_cache.h"
#include "sglang/server/http.h"
#include "sglang/server/loads.h"
#include "sglang/server/native_generate.h"
#include "sglang/server/ollama_discovery.h"
#include "sglang/server/parse_function_call.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <iostream>
#include <list>
#include <mutex>
#include <thread>
#include <utility>

namespace sglang::server {
namespace {

using Clock = std::chrono::steady_clock;
constexpr auto generation_health_timeout = std::chrono::seconds(20);
constexpr auto flush_probe_retry = std::chrono::milliseconds(10);
constexpr auto flush_disconnect_poll = std::chrono::milliseconds(250);

struct Completion {
    Socket connection;
    std::optional<HttpRequest> request;
    QueuedGenerate generate = QueuedGenerate{};
};

struct AuxiliaryRequest {
    Socket connection;
    HttpRequest request;
};

struct HealthCheck {
    Socket connection;
    Clock::time_point started;
};

struct FlushCache {
    Socket connection;
    double timeout;
};

bool chat_route(const HttpRequest& request) {
    return request.route_path() == "/v1/chat/completions";
}

bool completion_route(const HttpRequest& request) {
    return request.method == "POST" &&
           (request.route_path() == "/v1/completions" || chat_route(request));
}

template <typename Handle> void handle_errors(const Socket& connection, const Handle& handle) {
    try {
        handle();
    } catch (const HttpError& error) {
        write_error(connection, error.status, error.what());
    } catch (const CacheResetUnavailable& error) {
        write_error(connection, "503 Service Unavailable", error.what());
    } catch (const DecoderCapacityError& error) {
        const char* status =
            error.retryable() ? "503 Service Unavailable" : "413 Content Too Large";
        write_error(connection, status, error.what());
    } catch (const std::invalid_argument& error) {
        write_error(connection, "400 Bad Request", error.what());
    } catch (const std::exception& error) {
        std::cerr << "Request failed: " << error.what() << '\n';
        write_error(connection, "500 Internal Server Error", "Native request failed");
    }
}

class ConnectionQueue {
  public:
    ConnectionQueue(BatchService& service, int capacity, BatchCompletion complete,
                    std::string_view health, bool prefix_controls, BatchGenerate generate,
                    Tokenization tokenize, std::string_view model_info, NativeAbort abort,
                    ServerInfo server_info, BatchScore score, const OllamaDiscovery* discovery,
                    BatchMessages messages, BatchResponses responses, ResponseStore* response_store,
                    BatchDecisions decisions, std::string_view accelerator,
                    NativeGenerate* session_control, const Tokenizer& model)
        : service_(service), capacity_(capacity), complete_(std::move(complete)),
          generate_(std::move(generate)), tokenize_(std::move(tokenize)), abort_(std::move(abort)),
          health_(health), model_info_(model_info), server_info_(std::move(server_info)),
          score_(std::move(score)), discovery_(discovery), messages_(std::move(messages)),
          responses_(std::move(responses)), response_store_(response_store),
          decisions_(std::move(decisions)), accelerator_(accelerator),
          session_control_(session_control), model_(model), prefix_controls_(prefix_controls) {
    }

    void dispatch(Socket& connection, HttpRequest request);
    void run(int slot);
    void run_auxiliary();
    void run_aborted();
    void run_health();
    void run_flushes();
    void stop();
    void quiesce();
    std::atomic<bool> cancelled{false};

  private:
    struct WorkerLease {
        explicit WorkerLease(ConnectionQueue& owner) : queue(&owner) {
        }
        ConnectionQueue* queue;
        bool active = false;
        void acquire();
        ~WorkerLease();
        WorkerLease(const WorkerLease&) = delete;
        WorkerLease& operator=(const WorkerLease&) = delete;
        WorkerLease(WorkerLease&&) = delete;
        WorkerLease& operator=(WorkerLease&&) = delete;
    };

    struct Lease {
        explicit Lease(ConnectionQueue& owner) : queue(&owner) {
        }
        ConnectionQueue* queue;
        bool active = false;
        ~Lease();
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&&) = delete;
        Lease& operator=(Lease&&) = delete;
    };

    struct Preparation {
        explicit Preparation(ConnectionQueue& owner) : queue(&owner) {
        }
        Preparation(const Preparation&) = delete;
        Preparation& operator=(const Preparation&) = delete;
        Preparation(Preparation&&) = delete;
        Preparation& operator=(Preparation&&) = delete;
        ConnectionQueue* queue;
        bool active = false;
        ~Preparation();
    };

    struct CacheReset {
        explicit CacheReset(ConnectionQueue& owner) : queue(&owner) {
        }
        ConnectionQueue* queue;
        ~CacheReset();
        CacheReset(const CacheReset&) = delete;
        CacheReset& operator=(const CacheReset&) = delete;
        CacheReset(CacheReset&&) = delete;
        CacheReset& operator=(CacheReset&&) = delete;
    };

    void route(Socket& connection, HttpRequest request);
    std::optional<Completion> take(Lease& lease, WorkerLease& worker);
    bool server_info_route(std::string_view path) const {
        return server_info_ && (path == "/server_info" || path == "/get_server_info");
    }
    NativeRoute native_route(RouteTarget target) const;
    bool serve_get_control(const Socket& connection, std::string_view path);
    bool serve_post_control(Socket& connection, const HttpRequest& request);
    void reject_control() const;
    bool route_local(Socket& connection, HttpRequest& request);
    bool validate_generation_route(const Socket& connection, const HttpRequest& request,
                                   const NativeRoute& native);
    bool route_discovery(Socket& connection, HttpRequest& request, const NativeRoute& native);
    void enqueue(Socket& connection, HttpRequest request, bool generate, bool tokenization_errors,
                 QueuedGenerate prepared);
    void enqueue_auxiliary(Socket& connection, HttpRequest request);
    template <typename Work, typename... Args>
    bool enqueue_control(std::list<Work>& pending, std::condition_variable& ready,
                         Socket& connection, Args&&... args);
    template <typename Work>
    std::optional<Work> take_control(std::list<Work>& pending, std::condition_variable& ready,
                                     WorkerLease& worker);
    void serve_control(Socket& connection, const HttpRequest& request);
    void queue_health(Socket& connection, const HttpRequest& request);
    void queue_reset(Socket& connection, const HttpRequest& request);
    bool idle_for_cache_reset();
    void reset_cache(const Socket& connection);
    void queue_flush(Socket& connection, double timeout);
    FlushCacheResult flush_cache(const FlushCache& work);
    void discard_disconnected();

    BatchService& service_;
    const int capacity_;
    const BatchCompletion complete_;
    const BatchGenerate generate_;
    const Tokenization tokenize_;
    const NativeAbort abort_;
    const std::string_view health_;
    const std::string_view model_info_;
    const ServerInfo server_info_;
    const BatchScore score_;
    const OllamaDiscovery* discovery_;
    const BatchMessages messages_;
    const BatchResponses responses_;
    ResponseStore* response_store_;
    const BatchDecisions decisions_;
    const std::string_view accelerator_;
    NativeGenerate* session_control_;
    const Tokenizer& model_;
    const bool prefix_controls_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::condition_variable auxiliary_ready_;
    std::condition_variable abort_ready_;
    std::condition_variable health_ready_;
    std::condition_variable cache_ready_;
    std::condition_variable worker_idle_;
    std::list<Completion> pending_;
    std::list<AuxiliaryRequest> auxiliary_;
    std::list<HealthCheck> health_checks_;
    std::list<FlushCache> flushes_;
    std::optional<Socket> reset_;
    int running_ = 0;
    int workers_active_ = 0;
    bool preparing_ = false;
    bool resetting_ = false;
    bool closing_ = false;
};

void ConnectionQueue::WorkerLease::acquire() {
    ++queue->workers_active_;
    active = true;
}

ConnectionQueue::WorkerLease::~WorkerLease() {
    if (active) {
        const std::scoped_lock lock(queue->mutex_);
        if (--queue->workers_active_ == 0) {
            queue->worker_idle_.notify_all();
        }
    }
}

ConnectionQueue::Lease::~Lease() {
    if (active) {
        const std::scoped_lock lock(queue->mutex_);
        if (--queue->running_ == 0) {
            queue->cache_ready_.notify_one();
        }
    }
}

ConnectionQueue::Preparation::~Preparation() {
    if (active) {
        {
            const std::scoped_lock lock(queue->mutex_);
            queue->preparing_ = false;
        }
        queue->cache_ready_.notify_one();
    }
}

void ConnectionQueue::discard_disconnected() {
    const bool had_pending = !pending_.empty();
    pending_.remove_if([](const auto& job) { return disconnected(job.connection); });
    if (had_pending && pending_.empty()) {
        cache_ready_.notify_one();
    }
}

bool ConnectionQueue::idle_for_cache_reset() {
    discard_disconnected();
    return pending_.empty() && running_ == 0 && !preparing_ && !resetting_;
}

ConnectionQueue::CacheReset::~CacheReset() {
    {
        const std::scoped_lock lock(queue->mutex_);
        queue->resetting_ = false;
    }
    queue->changed_.notify_all();
    queue->cache_ready_.notify_one();
}

void ConnectionQueue::queue_reset(Socket& connection, const HttpRequest& request) {
    require_empty_body(request);
    {
        const std::scoped_lock lock(mutex_);
        if (closing_ || disconnected(connection))
            return;
        if (!idle_for_cache_reset()) {
            throw HttpError("409 Conflict", "Cannot reset prefix cache with active requests");
        }
        reset_.emplace(std::move(connection));
        resetting_ = true;
    }
    changed_.notify_one();
}

void ConnectionQueue::reset_cache(const Socket& connection) {
    const CacheReset reset{*this};
    handle_errors(connection, [&] {
        if (!disconnected(connection)) {
            if (!service_.reset_prefix_cache()) {
                throw HttpError("409 Conflict", "Cannot reset prefix cache with active requests");
            }
            write_json(connection, "200 OK", R"({"success":true})");
        }
    });
}

template <typename Work, typename... Args>
bool ConnectionQueue::enqueue_control(std::list<Work>& pending, std::condition_variable& ready,
                                      Socket& connection, Args&&... args) {
    const std::scoped_lock lock(mutex_);
    if (closing_ || disconnected(connection)) {
        return false;
    }
    pending.remove_if([](const auto& work) { return disconnected(work.connection); });
    if (pending.size() >= static_cast<std::size_t>(capacity_)) {
        return false;
    }
    pending.push_back({std::move(connection), std::forward<Args>(args)...});
    ready.notify_one();
    return true;
}

template <typename Work>
std::optional<Work> ConnectionQueue::take_control(std::list<Work>& pending,
                                                  std::condition_variable& ready,
                                                  WorkerLease& worker) {
    std::unique_lock lock(mutex_);
    ready.wait(lock, [&] { return closing_ || !pending.empty(); });
    if (pending.empty()) {
        return std::nullopt;
    }
    std::optional<Work> work(std::in_place, std::move(pending.front()));
    pending.pop_front();
    worker.acquire();
    return work;
}

void ConnectionQueue::queue_flush(Socket& connection, double timeout) {
    if (!enqueue_control(flushes_, cache_ready_, connection, timeout)) {
        throw HttpError("503 Service Unavailable", "Native cache flush queue is full");
    }
}

FlushCacheResult ConnectionQueue::flush_cache(const FlushCache& work) {
    using Seconds = std::chrono::duration<double>;
    const auto started = Clock::now();
    std::unique_lock lock(mutex_);
    while (!closing_ && !disconnected(work.connection)) {
        const bool idle = idle_for_cache_reset();
        if (idle) {
            resetting_ = true;
            lock.unlock();
            {
                const CacheReset reset{*this};
                if (service_.reset_prefix_cache()) {
                    return FlushCacheResult::flushed;
                }
            }
            lock.lock();
        }
        if (work.timeout == 0.0) {
            return FlushCacheResult::busy;
        }
        const auto remaining = Seconds(work.timeout) - Seconds(Clock::now() - started);
        if (remaining <= Seconds::zero()) {
            return FlushCacheResult::timed_out;
        }
        const auto wait_limit = idle ? flush_probe_retry : flush_disconnect_poll;
        cache_ready_.wait_for(lock, std::min(remaining, Seconds(wait_limit)));
    }
    return FlushCacheResult::busy;
}

void ConnectionQueue::run_flushes() {
    for (;;) {
        WorkerLease worker{*this};
        auto work = take_control(flushes_, cache_ready_, worker);
        if (!work) {
            return;
        }
        handle_errors(work->connection, [&] {
            const auto result = flush_cache(*work);
            if (!disconnected(work->connection)) {
                write_flush_cache(work->connection, result);
            }
        });
    }
}

void ConnectionQueue::serve_control(Socket& connection, const HttpRequest& request) {
    const auto flush = read_flush_cache(connection, request);
    if (flush.matched) {
        if (flush.timeout) {
            queue_flush(connection, *flush.timeout);
        }
        return;
    }
    const auto path = request.route_path();
    if (path == "/health_generate") {
        queue_health(connection, request);
        return;
    }
    if (abort_ && request.method == "POST" && path == "/abort_request") {
        {
            const std::scoped_lock lock(mutex_);
            discard_disconnected();
        }
        abort_(connection, request.body);
        const std::scoped_lock lock(mutex_);
        abort_ready_.notify_one();
        return;
    }
    if (!model_info_.empty() && (path == "/model_info" || path == "/get_model_info")) {
        if (request.method != "GET") {
            write_get_only(connection, request.method == "HEAD");
            return;
        }
        if (!request.body.empty()) {
            throw HttpError("404 Not Found", "Expected an empty model information request");
        }
        write_json(connection, "200 OK", model_info_);
        return;
    }
    if (model_retrieval_route(path)) {
        retrieve_model(connection, request, path.substr(model_prefix.size()), model_);
        return;
    }
    if (request.method == "GET" && request.body.empty() && serve_get_control(connection, path)) {
        return;
    }
    if (prefix_controls_ && request.method == "POST" && serve_post_control(connection, request)) {
        return;
    }
    reject_control();
}

bool ConnectionQueue::serve_get_control(const Socket& connection, std::string_view path) {
    if (path == "/health") {
        write_json(connection, "200 OK", health_);
        return true;
    }
    if (path == "/ready") {
        write_readiness(connection, service_.ready());
        return true;
    }
    if (path == "/v1/models") {
        write_models(connection, model_);
        return true;
    }
    if (path == "/metrics" && (prefix_controls_ || service_.config().dp_size > 1)) {
        int running = 0;
        std::size_t pending = 0;
        {
            const std::scoped_lock lock(mutex_);
            discard_disconnected();
            running = running_;
            pending = pending_.size();
        }
        write_metrics(connection, format_metrics(service_.metrics(),
                                                 {running, pending, capacity_, accelerator_}));
        return true;
    }
    return false;
}

bool ConnectionQueue::serve_post_control(Socket& connection, const HttpRequest& request) {
    const auto path = request.route_path();
    if (path == "/reset_prefix_cache") {
        queue_reset(connection, request);
        return true;
    }
    if (path == "/start_profile") {
        start_profile(connection, service_, request);
        return true;
    }
    if (path == "/stop_profile") {
        stop_profile(connection, service_, request);
        return true;
    }
    return false;
}

void ConnectionQueue::reject_control() const {
    if (prefix_controls_) {
        throw HttpError("404 Not Found", "Unknown native server route");
    }
    std::string routes = "Expected GET /health, /ready, /health_generate, or /v1/models";
    if (!model_info_.empty()) {
        routes += " or /model_info or /get_model_info";
    }
    routes += ", or POST /v1/completions or /v1/chat/completions";
    if (generate_) {
        routes += " or /generate";
    }
    if (abort_) {
        routes += " or /abort_request";
    }
    if (tokenize_) {
        routes += " or /tokenize or /detokenize";
    }
    throw HttpError("404 Not Found", routes.c_str());
}

NativeRoute ConnectionQueue::native_route(RouteTarget target) const {
    return match_native_route(target,
                              {
                                  .responses = static_cast<bool>(responses_),
                                  .session_control = session_control_ != nullptr,
                                  .generate = static_cast<bool>(generate_),
                                  .tokenize = static_cast<bool>(tokenize_),
                                  .messages = static_cast<bool>(messages_),
                                  .decisions = static_cast<bool>(decisions_),
                                  .model_info = !model_info_.empty(),
                                  .prefix_controls = prefix_controls_,
                                  .metrics = prefix_controls_ || service_.config().dp_size > 1,
                                  .abort = static_cast<bool>(abort_),
                                  .score = static_cast<bool>(score_),
                                  .server_info = static_cast<bool>(server_info_),
                              });
}

bool ConnectionQueue::route_discovery(Socket& connection, HttpRequest& request,
                                      const NativeRoute& native) {
    if ((discovery_ != nullptr) && (!native.full || native.after_discovery)) {
        const auto earlier_allow = native.after_discovery ? std::string_view{} : native.allow;
        const auto route =
            discovery_->respond_exact(connection, request, native.full, earlier_allow);
        switch (route) {
        case OllamaDiscovery::Route::responded:
            return true;
        case OllamaDiscovery::Route::chat:
        case OllamaDiscovery::Route::generate: {
            auto prepared = discovery_->prepare_generate(connection, request, route);
            if (prepared.complete)
                enqueue(connection, std::move(request), false, false, std::move(prepared));
            return true;
        }
        case OllamaDiscovery::Route::unmatched:
            break;
        }
    }
    if (native.allow.empty()) {
        if (const std::string_view path = request.path; !path.empty() && path.back() == '/') {
            const auto canonical = path.substr(0, path.find_last_not_of('/') + 1);
            if (!native_route({request.method, matchable_route_path(canonical)}).allow.empty()) {
                write_redirect(connection, request, canonical);
                return true;
            }
        }
        if ((discovery_ != nullptr) && discovery_->respond_unmatched(connection, request))
            return true;
    }
    return false;
}

bool ConnectionQueue::route_local(Socket& connection, HttpRequest& request) {
    const auto path = request.route_path();
    if ((session_control_ != nullptr) && session_control_route(path)) {
        session_control_->serve_session(connection, request);
        return true;
    }
    if (path == loads_route) {
        std::unique_lock lock(mutex_);
        discard_disconnected();
        const LoadSnapshot snapshot{running_, pending_.size(), capacity_, accelerator_};
        lock.unlock();
        const auto dep = service_.config().dp_size > 1 ? service_.metrics().dep : std::nullopt;
        write_loads(connection, request, snapshot, dep ? &*dep : nullptr);
        return true;
    }
    if (path == separate_reasoning_route || path == parse_function_call_route) {
        if (request.method == "POST") {
            enqueue_auxiliary(connection, std::move(request));
        } else {
            write_method_not_allowed(connection, "POST", request.method == "HEAD");
        }
        return true;
    }
    return false;
}

bool ConnectionQueue::validate_generation_route(const Socket& connection,
                                                const HttpRequest& request,
                                                const NativeRoute& native) {
    const auto path = request.route_path();
    const bool score = score_ && path == score_route;
    const bool decisions = decisions_ && (path == decisions_route || path == systemone_route);
    const bool count = tokenize_ && path == anthropic_count_route;
    const bool messages = messages_ && path == anthropic_messages_route;
    const bool responses = responses_ && path == responses_route;
    if (responses_ && !native.allow.empty() && (response_store_ != nullptr) &&
        response_store_->serve_state(connection, request))
        return false;
    if ((count || score || messages || responses || decisions) && request.method != "POST") {
        write_method_not_allowed(connection, "POST", request.method == "HEAD");
        return false;
    }
    if (!request.body_is_application_json && (responses || messages || decisions)) {
        constexpr auto reason = "Unsupported Media Type: Only 'application/json' is allowed";
        if (responses) {
            responses_error(connection, 400, reason);
        } else if (messages) {
            write_anthropic_error(connection, "400 Bad Request", "invalid_request_error",
                                  std::string("header.content-type: ") + reason);
        } else {
            write_tokenization_error(connection, {"400 Bad Request", "Bad Request", reason});
        }
        return false;
    }
    return true;
}

void ConnectionQueue::route(Socket& connection, HttpRequest request) {
    const auto native = native_route({request.method, request.route_path()});
    if (route_discovery(connection, request, native) || route_local(connection, request) ||
        !validate_generation_route(connection, request, native)) {
        return;
    }
    const auto path = request.route_path();
    const bool score = score_ && path == score_route;
    const bool decisions = decisions_ && (path == decisions_route || path == systemone_route);
    const bool messages = messages_ && path == anthropic_messages_route;
    const bool responses = responses_ && path == responses_route;
    if (server_info_route(request.route_path())) {
        if (request.method == "GET") {
            write_json(connection, "200 OK", server_info_());
        } else {
            write_get_only(connection, request.method == "HEAD");
        }
        return;
    }
    const auto native_route = generate_route({request.method, request.route_path()});
    if (generate_ && native_route == GenerateRoute::method_not_allowed) {
        write_method_not_allowed(connection, "POST, PUT", request.method == "HEAD");
        return;
    }
    const bool generate = generate_ && native_route == GenerateRoute::allowed;
    if (tokenize_ &&
        tokenization_route({request.method, request.route_path()}) != TokenizationRoute::none) {
        enqueue_auxiliary(connection, std::move(request));
        return;
    }
    if (!generate && !score && !messages && !responses && !decisions &&
        !completion_route(request)) {
        serve_control(connection, request);
        return;
    }
    enqueue(connection, std::move(request), generate, score || messages || decisions, {});
}

void write_queue_overload(const Socket& connection, bool anthropic) {
    if (anthropic) {
        write_anthropic_error(connection, "503 Service Unavailable", "api_error",
                              "Internal server error");
    } else {
        write_tokenization_error(connection, {
                                                 "503 Service Unavailable",
                                                 "ServiceUnavailableError",
                                                 "Native request queue is full",
                                             });
    }
}

void ConnectionQueue::enqueue(Socket& connection, HttpRequest request, bool generate,
                              bool tokenization_errors, QueuedGenerate prepared) {
    if (!tokenization_errors) {
        service_.rethrow_failure();
    }
    if (prepared.complete) {
        request.body = std::string{};
    }
    Preparation preparation{*this};
    std::unique_lock lock(mutex_);
    if (closing_ || disconnected(connection)) {
        return;
    }
    discard_disconnected();
    const int idle_workers = resetting_ ? 0 : capacity_ - running_;
    const auto available =
        static_cast<std::size_t>(idle_workers) + static_cast<std::size_t>(capacity_);
    if (pending_.size() >= available) {
        lock.unlock();
        if (!tokenization_errors) {
            throw HttpError("503 Service Unavailable", "Native completion queue is full");
        }
        write_queue_overload(connection, request.route_path() == anthropic_messages_route);
        return;
    }
    if (generate) {
        preparation.active = preparing_ = true;
        lock.unlock();
        prepared = generate_(request.body);
        if (prepared.complete) {
            request.body = std::string{};
        }
        lock.lock();
        if (closing_ || disconnected(connection)) {
            return;
        }
    }
    pending_.push_back({std::move(connection), std::move(request), std::move(prepared)});
    if (preparation.active) {
        preparing_ = false;
        preparation.active = false;
    }
    lock.unlock();
    changed_.notify_one();
}

void ConnectionQueue::enqueue_auxiliary(Socket& connection, HttpRequest request) {
    const bool anthropic = request.route_path() == anthropic_count_route;
    if (!enqueue_control(auxiliary_, auxiliary_ready_, connection, std::move(request))) {
        write_queue_overload(connection, anthropic);
    }
}

void ConnectionQueue::dispatch(Socket& connection, HttpRequest request) {
    handle_errors(connection, [&] { route(connection, std::move(request)); });
}

std::optional<Completion> ConnectionQueue::take(Lease& lease, WorkerLease& worker) {
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock,
                      [&] { return closing_ || reset_ || (!resetting_ && !pending_.empty()); });
        if (closing_) {
            return std::nullopt;
        }
        if (reset_) {
            Completion work{std::move(*reset_), std::nullopt};
            reset_.reset();
            worker.acquire();
            return work;
        }
        discard_disconnected();
        if (!pending_.empty()) {
            auto work = std::move(pending_.front());
            pending_.pop_front();
            ++running_;
            lease.active = true;
            worker.acquire();
            return work;
        }
    }
}

void ConnectionQueue::run(int slot) {
    for (;;) {
        WorkerLease worker{*this};
        Lease lease{*this};
        auto work = take(lease, worker);
        if (!work) {
            return;
        }
        if (!work->request) {
            reset_cache(work->connection);
        } else if (!disconnected(work->connection)) {
            const auto& request = *work->request;
            handle_errors(work->connection, [&] {
                const auto path = request.route_path();
                if (work->generate.complete) {
                    const auto generate = std::move(work->generate);
                    generate.complete(work->connection, slot);
                } else if (score_ && path == score_route) {
                    score_(work->connection, slot, request.body);
                } else if (messages_ && path == anthropic_messages_route) {
                    messages_(work->connection, slot, request.body);
                } else if (responses_ && path == responses_route) {
                    responses_(work->connection, slot, request.body);
                } else if (decisions_ && (path == decisions_route || path == systemone_route)) {
                    decisions_(work->connection, slot, request.body, path == systemone_route);
                } else {
                    complete_(work->connection, slot, request.body, chat_route(request));
                }
            });
        }
    }
}

void ConnectionQueue::run_auxiliary() {
    for (;;) {
        WorkerLease worker{*this};
        auto work = take_control(auxiliary_, auxiliary_ready_, worker);
        if (!work) {
            return;
        }
        if (disconnected(work->connection)) {
            continue;
        }
        handle_errors(work->connection, [&] {
            const auto path = work->request.route_path();
            if (path == separate_reasoning_route) {
                separate_reasoning(work->connection, work->request.body, model_);
            } else if (path == parse_function_call_route) {
                parse_function_call(work->connection, work->request.body, model_);
            } else {
                tokenize_(work->connection, tokenization_route({work->request.method, path}),
                          work->request.body);
            }
        });
    }
}

void ConnectionQueue::run_aborted() {
    for (;;) {
        WorkerLease worker{*this};
        std::unique_lock lock(mutex_);
        const auto find_aborted = [&] {
            return std::find_if(pending_.begin(), pending_.end(), [](const auto& item) {
                return item.generate.aborted && item.generate.aborted();
            });
        };
        auto found = pending_.end();
        abort_ready_.wait(lock,
                          [&] { return closing_ || (found = find_aborted()) != pending_.end(); });
        if (closing_) {
            return;
        }
        auto work = std::move(*found);
        pending_.erase(found);
        worker.acquire();
        if (pending_.empty()) {
            cache_ready_.notify_one();
        }
        lock.unlock();
        if (!disconnected(work.connection)) {
            handle_errors(work.connection, [&] {
                const auto generate = std::move(work.generate);
                generate.complete(work.connection, std::nullopt);
            });
        }
    }
}

void ConnectionQueue::queue_health(Socket& connection, const HttpRequest& request) {
    if (request.method != "GET") {
        write_get_only(connection, request.method == "HEAD");
        return;
    }
    if (!request.body.empty()) {
        throw HttpError("404 Not Found", "Expected an empty generation health request");
    }
    const auto started = Clock::now();
    if (!service_.ready() || !enqueue_control(health_checks_, health_ready_, connection, started)) {
        write_generation_health(connection, false);
    }
}

void ConnectionQueue::run_health() {
    for (;;) {
        WorkerLease worker{*this};
        auto work = take_control(health_checks_, health_ready_, worker);
        if (!work) {
            return;
        }
        handle_errors(work->connection, [&] {
            const auto cancelled = [&] { return disconnected(work->connection); };
            const bool healthy = service_.wait_for_generation(
                work->started, work->started + generation_health_timeout, cancelled);
            write_generation_health(work->connection, healthy && service_.ready());
        });
    }
}

void ConnectionQueue::quiesce() {
    std::unique_lock lock(mutex_);
    worker_idle_.wait(lock, [&] { return workers_active_ == 0; });
}

void ConnectionQueue::stop() {
    if (cancelled.exchange(true))
        return;
    {
        const std::scoped_lock lock(mutex_);
        closing_ = true;
        pending_.clear();
        auxiliary_.clear();
        flushes_.clear();
        reset_.reset();
    }
    changed_.notify_all();
    auxiliary_ready_.notify_one();
    abort_ready_.notify_one();
    health_ready_.notify_one();
    cache_ready_.notify_one();
}

}

struct ServingConnections::State {
    ConnectionQueue queue;
    std::vector<std::thread> workers;

    State(BatchService& service, int capacity, const BatchCompletion& complete,
          std::string_view health, bool prefix_controls, const BatchGenerate& generate,
          const Tokenization& tokenize, std::string_view model_info, const NativeAbort& abort,
          const ServerInfo& server_info, const BatchScore& score, const OllamaDiscovery* discovery,
          const BatchMessages& messages, const BatchResponses& responses,
          ResponseStore* response_store, const BatchDecisions& decisions,
          std::string_view accelerator, NativeGenerate* session_control, const Tokenizer& model)
        : queue(service, capacity, complete, health, prefix_controls, generate, tokenize,
                model_info, abort, server_info, score, discovery, messages, responses,
                response_store, decisions, accelerator, session_control, model) {
    }

    ~State() {
        shutdown();
        join();
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    void shutdown() {
        queue.stop();
    }

    void join() {
        for (auto& worker : workers) {
            if (worker.joinable())
                worker.join();
        }
    }

    void start(int capacity, bool abort) {
        const auto start_worker = [&](auto member, auto... args) {
            workers.emplace_back([this, member, args...] {
                try {
                    (queue.*member)(args...);
                } catch (const std::exception& error) {
                    std::cerr << "Serving worker failed: " << error.what() << '\n';
                    shutdown();
                } catch (...) {
                    std::cerr << "Serving worker failed with an unknown exception\n";
                    shutdown();
                }
            });
        };
        workers.reserve(capacity + (abort ? 4 : 3));
        start_worker(&ConnectionQueue::run_health);
        start_worker(&ConnectionQueue::run_flushes);
        start_worker(&ConnectionQueue::run_auxiliary);
        if (abort)
            start_worker(&ConnectionQueue::run_aborted);
        for (int slot = 0; slot < capacity; ++slot)
            start_worker(&ConnectionQueue::run, slot);
    }
};

ServingConnections::ServingConnections(
    BatchService& service, int max_active, const BatchCompletion& complete, std::string_view health,
    bool prefix_controls, const BatchGenerate& generate, const Tokenization& tokenize,
    std::string_view model_info, const NativeAbort& abort, const ServerInfo& server_info,
    const BatchScore& score, const OllamaDiscovery* discovery, const BatchMessages& messages,
    const BatchResponses& responses, ResponseStore* response_store, const BatchDecisions& decisions,
    std::string_view accelerator, NativeGenerate* session_control, const Tokenizer& model) {
    const auto capacity_limit = decoder_batch_max_lanes * service.config().dp_size;
    if (max_active < 1 || max_active > capacity_limit) {
        throw std::invalid_argument("Invalid HTTP completion capacity");
    }
    state_ = std::make_unique<State>(service, max_active, complete, health, prefix_controls,
                                     generate, tokenize, model_info, abort, server_info, score,
                                     discovery, messages, responses, response_store, decisions,
                                     accelerator, session_control, model);
    state_->start(max_active, static_cast<bool>(abort));
}

ServingConnections::~ServingConnections() = default;

void ServingConnections::dispatch(Socket& connection, HttpRequest request) {
    state_->queue.dispatch(connection, std::move(request));
}

void ServingConnections::shutdown() {
    state_->shutdown();
}

void ServingConnections::quiesce() {
    state_->queue.quiesce();
}

void ServingConnections::join() {
    state_->join();
}

const std::atomic<bool>& ServingConnections::cancelled() const {
    return state_->queue.cancelled;
}

}
