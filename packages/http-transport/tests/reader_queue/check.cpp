#include "sglang/http_transport/testing/reader_queue/fixture.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/api_tokenization/detail/tokenization.h"
#include "sglang/http_transport/testing/reader_queue/transport.h"

#include "sglang/server/batch_client.h"
#include "sglang/server/completions.h"
#include "sglang/server/http.h"
#include "sglang/server/native_generate.h"
#include "sglang/server/prefix_controls.h"
#include "sglang/server/tokenization.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <memory>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using namespace sglang::server;
using namespace reader_queue;

std::ptrdiff_t fd_count();
constexpr int large_body_bytes = 48 * 1024;

void wait_readable(const Socket& socket, std::chrono::milliseconds duration) {
    pollfd ready{socket.get(), POLLIN, 0};
    require(poll(&ready, 1, static_cast<int>(duration.count())) == 1,
            "Timed out waiting for HTTP response or peer closure");
}

std::string read_closed(const Socket& socket, std::chrono::milliseconds limit = timeout) {
    std::string response;
    const auto deadline = Clock::now() + limit;
    for (;;) {
        const auto remaining =
            std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
        require(remaining.count() > 0, "HTTP response did not close");
        wait_readable(socket, remaining);
        char buffer[4096];
        const auto count = recv(socket.get(), buffer, sizeof(buffer), 0);
        if (count == 0 || (count < 0 && errno == ECONNRESET)) {
            return response;
        }
        require(count > 0, "Cannot read HTTP response");
        response.append(buffer, static_cast<std::size_t>(count));
    }
}

void require_status(const std::string& response, std::string_view status) {
    const auto prefix = "HTTP/1.1 " + std::string(status) + ' ';
    if (response.compare(0, prefix.size(), prefix) != 0) {
        throw std::runtime_error("Expected " + std::string(status) + ", received: " + response);
    }
}

void write_request(const Socket& socket, std::string_view bytes) {
    while (!bytes.empty()) {
        const auto sent = send(socket.get(), bytes.data(), bytes.size(), MSG_NOSIGNAL);
        require(sent > 0, "Cannot send HTTP request");
        bytes.remove_prefix(static_cast<std::size_t>(sent));
    }
}

std::string request(std::string_view method, std::string_view path,
                    std::string_view body = std::string_view{}) {
    return std::string(method) + ' ' + std::string(path) +
           " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + std::string(body);
}

enum class RequestId : std::size_t {
    terminal,
    reset_waiter,
    nondraining,
    buffered_idle_first,
    buffered_idle_second,
    first,
    second,
    survivor,
    contender_text,
    contender_chat,
    replacement,
    overflow,
    buffered_first,
    buffered_second,
    buffered_overflow_first,
    buffered_overflow_second,
    auxiliary_text,
    auxiliary_chat,
    prepare_text,
    prepare_peer,
    prepare_waiter,
    last_first,
    last_second,
    abandoned,
    request_count,
};

using enum RequestId;

bool is_chat(RequestId id) {
    return id == survivor || id == contender_chat || id == auxiliary_chat || id == prepare_waiter;
}

bool buffered(RequestId id) {
    return id == buffered_idle_first || id == buffered_idle_second ||
           (id >= buffered_first && id <= buffered_overflow_second);
}

std::string completion_body(RequestId id) {
    const auto token = std::to_string(static_cast<int>(id) + 101);
    if (is_chat(id)) {
        return R"({"model":"Qwen3.8-27B-FP8","max_tokens":1,)"
               R"("messages":[{"role":"user","content":")" +
               token + R"("}]})";
    }
    auto body = R"({"model":"benchmark","max_tokens":1,"prompt":[)" + token + "]}";
    if (buffered(id)) {
        body.resize(large_body_bytes, ' ');
    }
    return body;
}

std::string response_body(RequestId id) {
    return R"({"request":)" + std::to_string(static_cast<int>(id) + 101) + '}';
}

struct HttpStatus {
    std::string_view code;
};

class Server {
  public:
    Server(BatchService& service, SglangCapabilityV1 model, bool cache, int reader_capacity)
        : cache_(cache), tokenizer_(model), native_(service, tokenizer_),
          transport_(reader_capacity), worker_([&, this] { serve(service); }) {
    }

    ~Server() {
        if (worker_.joinable()) {
            if (!returned()) {
                stop();
            }
            fixture().gates.release_all();
            worker_.join();
        }
    }

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    Server(Server&&) = delete;
    Server& operator=(Server&&) = delete;

    Socket submit(std::string_view message, bool reset_on_close = false,
                  bool small_window = false) const {
        auto client = transport_.connect(reset_on_close, small_window);
        write_request(client, message);
        return client;
    }

    Socket completion(RequestId id, bool rst = false) const {
        return submit(request("POST", is_chat(id) ? "/v1/chat/completions" : "/v1/completions",
                              completion_body(id)),
                      rst, id == nondraining);
    }

    std::string control(std::string_view path, HttpStatus status = HttpStatus{"200"}) const {
        const auto response = read_closed(submit(request("GET", path)));
        require_status(response, status.code);
        return response;
    }

    Socket reset_request() const {
        return submit(request("POST", "/reset_prefix_cache", "{}"));
    }

    unsigned listen_backlog() const {
        return transport_.listen_backlog();
    }

    void wait_ready() {
        const auto deadline = Clock::now() + timeout;
        for (;;) {
            if (!transport_.listening()) {
                if (returned() || Clock::now() >= deadline) {
                    break;
                }
                std::this_thread::yield();
                continue;
            }
            const auto response = read_closed(submit(request("GET", "/ready")));
            if (response.find(R"({"ready":true})") != std::string::npos)
                return;
            std::this_thread::yield();
            if (returned() || Clock::now() >= deadline) {
                break;
            }
        }
        if (returned())
            join();
        throw std::runtime_error("Reader queue host never became ready");
    }

    void stop() {
        transport_.stop();
    }

    static constexpr std::string_view gated_tokenization = R"({"tokens": []})";
    static constexpr std::string_view shutdown_tokenization = R"({ "tokens":[] })";

    Socket generate(bool gated, bool rst = false) const {
        return submit(request("POST", "/generate", gated ? generate_body_ : plain_generate), rst);
    }

    Socket abort_waiting() const {
        return submit(request("POST", "/abort_request", R"({"rid":"waiting"})"));
    }

    Gate& preparing() {
        return preparing_;
    }
    Gate& cpu_handler() {
        return cpu_handler_;
    }
    Gate& cpu_shutdown() {
        return cpu_shutdown_;
    }

    void wait_queue(int running, int waiting) const {
        if (!cache_) {
            control("/health");
            return;
        }
        const auto expected_running =
            "vllm:num_requests_running{engine=\"0\"} " + std::to_string(running) + '\n';
        const auto expected_waiting =
            "vllm:num_requests_waiting{engine=\"0\"} " + std::to_string(waiting) + '\n';
        const auto deadline = Clock::now() + timeout;
        for (;;) {
            const auto metrics = control("/metrics");
            if (metrics.find(expected_running) != std::string::npos &&
                metrics.find(expected_waiting) != std::string::npos) {
                return;
            }
            std::this_thread::yield();
            if (Clock::now() >= deadline) {
                break;
            }
        }
        throw std::runtime_error("Queue metrics did not reach the expected state");
    }

    void check_controls(std::string_view reset_status) const {
        require(control("/health").find(R"({"max_active":2})") != std::string::npos,
                "Health lost the server capacity");
        require(control("/ready").find(R"({"ready":true})") != std::string::npos,
                "A busy worker was reported unready");
        control("/metrics", {cache_ ? "200" : "404"});
        require_status(read_closed(reset_request()), cache_ ? reset_status : "404");
    }

    Gate& gate(RequestId id) {
        return completed_[static_cast<std::size_t>(id)];
    }
    bool returned() const {
        return returned_;
    }

    void join() {
        worker_.join();
        if (failure_) {
            std::rethrow_exception(failure_);
        }
    }

  private:
    void serve(BatchService& service) {
        try {
            ServingConnections queue(
                service, capacity,
                [&](const Socket& socket, int slot, std::string_view body, bool chat) {
                    complete(socket, slot, body, chat);
                },
                R"({"max_active":2})", cache_,
                [&](std::string_view body) {
                    auto prepared = native_.prepare(body);
                    if (body == generate_body_) {
                        fixture().gates.enter(preparing_);
                    }
                    auto cancelled = prepared.aborted;
                    prepared.complete = [cancelled = std::move(cancelled)](
                                            const Socket& socket, std::optional<int> slot) {
                        require(!slot && cancelled(), "Waiting abort used a completion slot");
                        write_json(socket, "200 OK", R"({"aborted":true})");
                    };
                    return prepared;
                },
                [&](const Socket& socket, TokenizationRoute route, std::string_view body) {
                    if (body == gated_tokenization) {
                        fixture().gates.enter(cpu_handler_);
                    } else if (body == shutdown_tokenization) {
                        fixture().gates.enter(cpu_shutdown_);
                    }
                    const TokenizationClient tokenization(tokenizer_api, &tokenizer_.get());
                    tokenization.serve(socket, route, body);
                },
                {},
                [&](const Socket& socket, std::string_view body) { native_.abort(socket, body); },
                {}, {}, nullptr, {}, {}, nullptr, {}, {}, nullptr, tokenizer_.get());
            transport_.serve(queue, service);
        } catch (...) {
            failure_ = std::current_exception();
        }
        returned_ = true;
    }

    void complete(const Socket& socket, int slot, std::string_view body, bool chat) {
        require(slot >= 0 && slot < capacity, "Completion received a foreign slot");
        for (std::size_t index = 0; index < completed_.size(); ++index) {
            const auto id = static_cast<RequestId>(index);
            if (is_chat(id) != chat || body != completion_body(id)) {
                continue;
            }
            fixture().gates.enter(gate(id), slot);
            if (id == nondraining) {
                const int bytes = 4096;
                require(setsockopt(socket.get(), SOL_SOCKET, SO_SNDBUF, &bytes, sizeof(bytes)) == 0,
                        "Cannot set a small server send buffer");
                const auto large =
                    R"({"text":")" + std::string(std::size_t{512} * 1024, 'x') + R"("})";
                fixture().gates.record(gate(id), write_json(socket, "200 OK", large));
            } else {
                fixture().gates.record(gate(id), write_json(socket, "200 OK", response_body(id)));
            }
            return;
        }
        throw std::logic_error("Completion received the wrong request or route");
    }

    const bool cache_;
    static constexpr std::string_view plain_generate = R"({"input_ids":[101],"rid":"waiting"})";
    const std::string generate_body_ =
        std::string(plain_generate) + std::string(large_body_bytes - plain_generate.size(), ' ');
    const CompletionTokenizer tokenizer_;
    NativeGenerate native_;
    Gate preparing_;
    Gate cpu_handler_;
    Gate cpu_shutdown_;
    const ReaderQueueTransport transport_;
    std::array<Gate, static_cast<std::size_t>(request_count)> completed_{};
    std::exception_ptr failure_;
    std::atomic<bool> returned_{false};
    std::thread worker_;
};

void require_completion(const Socket& client, RequestId id) {
    const auto response = read_closed(client);
    require_status(response, "200");
    const auto body = "\r\n\r\n" + response_body(id);
    require(response.size() >= body.size() &&
                response.compare(response.size() - body.size(), body.size(), body) == 0,
            "Completion response reached the wrong client");
}

struct ExpectedResponse {
    std::string_view status;
    std::string_view body;
};

void require_flush(const Socket& client, ExpectedResponse expected) {
    const auto response = read_closed(client);
    require_status(response, expected.status);
    const auto headers = response.find("\r\n\r\n");
    require(headers != std::string::npos && response.substr(headers + 4) == expected.body,
            "Incorrect flush result");
}

void check_flush_queue(Server& server) {
    const auto active = server.completion(terminal);
    fixture().gates.wait_entered(server.gate(terminal));
    const auto initial_resets = fixture().cache_resets.load();
    const auto started = Clock::now();
    const auto first = server.submit(request("POST", "/flush_cache?timeout=.45"));
    server.control("/health");
    const auto second = server.submit(request("GET", "/flush_cache?timeout=.25"));
    require_status(read_closed(server.reset_request()), "409");
    pollfd pending[] = {{first.get(), POLLIN, 0}, {second.get(), POLLIN, 0}};
    constexpr std::string_view expired = "Timed out waiting for idle state.";
    constexpr int timeout_ms = std::chrono::milliseconds(timeout).count();
    require(poll(pending, 2, timeout_ms) > 0 &&
                (static_cast<unsigned>(pending[0].revents) & unsigned{POLLIN}) != 0,
            "A flush bypassed the busy FIFO head or the head did not expire");
    require_flush(first, {"400", expired});
    require(Clock::now() - started >= 450ms, "First flush expired early");
    const auto third = server.submit(request("GET", "/flush_cache"));
    pollfd following_second[] = {{second.get(), POLLIN, 0}, {third.get(), POLLIN, 0}};
    require(poll(following_second, 2, timeout_ms) > 0 &&
                (static_cast<unsigned>(following_second[0].revents) & unsigned{POLLIN}) != 0,
            "The zero-timeout flush bypassed the second waiter or the waiter did not expire");
    require_flush(second, {"400", expired});
    require(Clock::now() - started >= 700ms, "Second timeout overlapped the first budget");
    require_flush(third, {"400", "Flush cache failed.\n"});
    require(fixture().cache_resets == initial_resets, "A busy flush reached the cache");
    {
        const auto forever = server.submit(request("GET", "/flush_cache?timeout=inf"), true);
        server.control("/health");
        const auto cancelled = server.submit(request("GET", "/flush_cache?timeout=inf"), true);
        server.control("/health");
        const auto immediate = server.submit(request("GET", "/flush_cache"));
        const auto overflow = server.submit(request("GET", "/flush_cache"));
        pollfd deferred[] = {{immediate.get(), POLLIN, 0}, {overflow.get(), POLLIN, 0}};
        require(poll(deferred, 2, timeout_ms) > 0, "Flush queue did not reject overload");
        require_status(read_closed(deferred[0].revents != 0 ? immediate : overflow), "503");
    }
    const auto after_disconnect = server.submit(request("GET", "/flush_cache"));
    require_flush(after_disconnect, {"400", "Flush cache failed.\n"});
    require(fixture().cache_resets == initial_resets, "A cancelled flush reached the cache");
    const auto waiting = server.submit(request("GET", "/flush_cache?timeout=60"));
    server.control("/health");
    const auto following = server.submit(request("POST", "/flush_cache"));
    server.control("/ready");
    pollfd deferred[] = {{waiting.get(), POLLIN, 0}, {following.get(), POLLIN, 0}};
    require(poll(deferred, 2, 50) == 0, "A deferred flush completed before idle");
    fixture().gates.release(server.gate(terminal));
    require_completion(active, terminal);
    constexpr std::string_view flushed =
        "Cache flushed.\nPlease check backend logs for more "
        "details. (When there are running or waiting requests, the operation will not be "
        "performed.)\n";
    require_flush(waiting, {"200", flushed});
    require_flush(following, {"200", flushed});
    require(fixture().cache_resets == initial_resets + 2,
            "Deferred flushes did not each reset the cache");
    require_status(read_closed(server.reset_request()), "200");
    require(fixture().cache_resets == initial_resets + 3, "Legacy reset did not reach the cache");
}

constexpr std::string_view incomplete_header = "GET /ready HTTP/1.1\r\nHost: localhost\r\n";
constexpr std::string_view incomplete_body =
    "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
    "Content-Type: application/json\r\nContent-Length: 32\r\n\r\n{";

void check_readers(const Server& server) {
    const auto oldest = server.submit(incomplete_header);
    const auto middle = server.submit(incomplete_body);
    server.control("/health");
    server.control("/ready");
    const auto recent = server.submit(incomplete_header);
    const auto newest = server.submit(incomplete_body);
    require(read_closed(oldest).empty(), "Oldest incomplete request survived ingress overflow");
    write_request(recent, "\r\n");
    require_status(read_closed(recent), "200");
    server.check_controls("200");
}

void check_listen_backlog(const Server& server, int readers) {
    require(server.listen_backlog() == static_cast<unsigned>(readers),
            "TCP listener did not reserve the configured reader capacity");
    auto& state = fixture();
    state.buffered_burst = &state.idle_burst;
    const auto probe = request("GET", "/ready");
    std::vector<Socket> clients;
    clients.reserve(static_cast<std::size_t>(readers - 1));
    clients.push_back(server.submit(probe));
    state.gates.wait_entered(state.idle_burst.accept);
    for (int i = 1; i < readers - 1; ++i) {
        clients.push_back(server.submit(probe));
    }
    state.gates.release(state.idle_burst.accept);
    for (const auto& client : clients) {
        require_status(read_closed(client), "200");
    }
}

void check_read_limits(const Server& server) {
    constexpr std::size_t header_limit = 8192;
    constexpr std::size_t body_limit = std::size_t{2} * 1024 * 1024;
    require(server.listen_backlog() == 16, "Unexpected TCP listener backlog limit");
    auto header = std::string(incomplete_header) + "X-Pad: ";
    header.resize(header_limit - 4, 'a');
    require_status(read_closed(server.submit(header + "\r\n\r\n")), "200");
    require_status(read_closed(server.submit(header + "a\r\n\r\n")), "431");
    const auto too_large = std::string(incomplete_header) +
                           "Content-Length: " + std::to_string(body_limit + 1) + "\r\n\r\n";
    require_status(read_closed(server.submit(too_large)), "413");
    const auto unknown = server.submit(request("POST", "/chat", std::string(body_limit, ' ')));
    require_status(read_closed(unknown), "404");

    const auto initial_descriptors = fd_count();
    std::vector<Socket> clients;
    clients.reserve(10);
    for (int i = 0; i < 10; ++i) {
        clients.push_back(server.submit(incomplete_body, true));
    }
    server.control("/health");
    require(fd_count() <=
                initial_descriptors + static_cast<std::ptrdiff_t>(clients.size()) + capacity + 1,
            "The reader exceeded its accepted descriptor bound");
}

void check_read_deadline(const Server& server) {
    const auto start = Clock::now();
    const auto header = server.submit(incomplete_header);
    const auto body = server.submit(incomplete_body);
    server.control("/health");
    pollfd ready[] = {{header.get(), POLLIN, 0}, {body.get(), POLLIN, 0}};
    require(poll(ready, 2, 3000) == 0, "Incomplete request closed before its deadline");
    write_request(header, "X-Still-Uploading: 1\r\n");
    write_request(body, "\"key\":");
    server.control("/ready");
    const auto deadline = start + 7s;
    for (const auto* client : {&header, &body}) {
        const auto remaining =
            std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
        require(remaining.count() > 0 && read_closed(*client, remaining).empty(),
                "Progress extended the original incomplete request deadline");
    }
}

void check_buffered_readers(Server& server) {
    fixture().buffered_burst = &fixture().idle_burst;
    const auto first_client = server.completion(buffered_idle_first);
    fixture().gates.wait_entered(fixture().idle_burst.accept);
    const auto second_client = server.completion(buffered_idle_second);
    const auto first_stall = server.submit(incomplete_header);
    const auto second_stall = server.submit(incomplete_body);
    fixture().gates.release(fixture().idle_burst.accept);
    server.control("/health");
    require(fixture().idle_burst.preloaded == 2,
            "Complete requests were not already buffered on accept");

    int first_slot = -1;
    try {
        first_slot = fixture().gates.wait_entered(server.gate(buffered_idle_first));
    } catch (const std::runtime_error&) {
        char byte = '\0';
        const auto count = recv(first_client.get(), &byte, 1, MSG_PEEK | MSG_DONTWAIT);
        require(count != 0 && (count >= 0 || errno != ECONNRESET),
                "A fully buffered completion closed before reaching its handler");
        throw;
    }
    require(fixture().gates.wait_entered(server.gate(buffered_idle_second)) != first_slot,
            "Two buffered completions did not claim separate idle slots");
    fixture().gates.release(server.gate(buffered_idle_first));
    fixture().gates.release(server.gate(buffered_idle_second));
    require_completion(first_client, buffered_idle_first);
    require_completion(second_client, buffered_idle_second);
    server.wait_queue(0, 0);
}

void check_write_lease(Server& server, bool cached) {
    const auto body = completion_body(terminal);
    const auto message = request("POST", "/v1/completions", body);
    const auto client = server.submit(std::string_view(message).substr(0, message.size() - 2));
    server.check_controls("200");
    write_request(client, std::string_view(body).substr(body.size() - 2));
    fixture().gates.wait_entered(server.gate(terminal));
    server.wait_queue(1, 0);
    server.check_controls("409");
    fixture().gates.release(server.gate(terminal));
    require_completion(client, terminal);
    server.wait_queue(0, 0);
    if (cached) {
        fixture().delay_reset = true;
        const auto reset = server.reset_request();
        fixture().gates.wait_entered(fixture().reset_ack);
        const auto waiter = server.completion(reset_waiter);
        server.wait_queue(0, 1);
        server.control("/health");
        server.control("/ready");
        require_status(read_closed(server.reset_request()), "409");
        fixture().gates.release(fixture().reset_ack);
        require_status(read_closed(reset), "200");
        fixture().gates.wait_entered(server.gate(reset_waiter));
        fixture().gates.release(server.gate(reset_waiter));
        require_completion(waiter, reset_waiter);
        server.wait_queue(0, 0);
        require_status(read_closed(server.reset_request()), "200");
    }
    {
        const auto stalled = server.completion(nondraining, true);
        fixture().gates.wait_entered(server.gate(nondraining));
        fixture().gates.release(server.gate(nondraining));
        wait_readable(stalled, timeout);
        server.check_controls("409");
        require(!fixture().gates.finished(server.gate(nondraining)),
                "Nondraining socket did not block its write");
    }
    fixture().gates.expect_write(server.gate(nondraining), false);
    server.wait_queue(0, 0);
    server.check_controls("200");
}

void check_queue(Server& server) {
    const auto active_first = server.completion(first);
    const auto first_slot = fixture().gates.wait_entered(server.gate(first));
    const auto active_second = server.completion(second);
    require(fixture().gates.wait_entered(server.gate(second)) != first_slot,
            "Active requests shared a slot");
    const auto first_queued = server.completion(survivor);
    server.wait_queue(2, 1);
    {
        const auto plain = server.completion(contender_text, true);
        const auto chat = server.completion(contender_chat, true);
        pollfd ready[] = {{plain.get(), POLLIN, 0}, {chat.get(), POLLIN, 0}};
        require(poll(ready, 2, std::chrono::milliseconds(timeout).count()) == 1,
                "Expected one rejection for the last pending position");
        require_status(read_closed(ready[0].revents != 0 ? plain : chat), "503");
        server.check_controls("409");
    }
    const auto last_queued = server.completion(replacement);
    const auto rejected = server.completion(overflow);
    require_status(read_closed(rejected), "503");
    server.wait_queue(2, 2);

    fixture().gates.release(server.gate(first));
    require_completion(active_first, first);
    require(fixture().gates.wait_entered(server.gate(survivor)) == first_slot,
            "FIFO survivor lost the freed slot");
    fixture().gates.release(server.gate(survivor));
    require_completion(first_queued, survivor);
    require(fixture().gates.wait_entered(server.gate(replacement)) == first_slot,
            "Replacement lost the freed slot");

    fixture().buffered_burst = &fixture().saturated_burst;
    const auto large_first = server.completion(buffered_first);
    fixture().gates.wait_entered(fixture().saturated_burst.accept);
    const auto large_second = server.completion(buffered_second);
    const auto large_extra_first = server.completion(buffered_overflow_first);
    const auto large_extra_second = server.completion(buffered_overflow_second);
    fixture().gates.release(fixture().saturated_burst.accept);
    require_status(read_closed(large_extra_first), "503");
    require_status(read_closed(large_extra_second), "503");
    require(fixture().saturated_burst.preloaded == 4,
            "Complete requests were not already buffered on accept");
    server.wait_queue(2, 2);

    fixture().gates.release(server.gate(replacement));
    require_completion(last_queued, replacement);
    require(fixture().gates.wait_entered(server.gate(buffered_first)) == first_slot,
            "First buffered completion lost its FIFO position");
    fixture().gates.release(server.gate(buffered_first));
    require_completion(large_first, buffered_first);
    require(fixture().gates.wait_entered(server.gate(buffered_second)) == first_slot,
            "Second buffered completion lost its FIFO position");
    fixture().gates.release(server.gate(buffered_second));
    require_completion(large_second, buffered_second);
    fixture().gates.release(server.gate(second));
    require_completion(active_second, second);
    server.wait_queue(0, 0);
}

void check_auxiliary_queue(Server& server) {
    const auto tokenize = server.submit(request("POST", "/detokenize", Server::gated_tokenization));
    fixture().gates.wait_entered(server.cpu_handler());
    const auto text = server.completion(auxiliary_text);
    const int text_slot = fixture().gates.wait_entered(server.gate(auxiliary_text));
    const auto chat = server.completion(auxiliary_chat);
    require(fixture().gates.wait_entered(server.gate(auxiliary_chat)) != text_slot,
            "A CPU tokenizer occupied a completion slot");
    std::optional<Socket> parser;
    {
        const auto abandoned = server.submit(request("POST", "/parse_function_call", "{}"), true);
        parser.emplace(
            server.submit(request("POST", "/separate_reasoning",
                                  R"({"reasoning_parser":"qwen3","text":"<think>r</think>x"})")));
        require(shutdown(parser->get(), SHUT_WR) == 0, "Cannot half-close the parser request");
        server.wait_queue(2, 0);
        pollfd waiting{parser->get(), POLLIN, 0};
        require(poll(&waiting, 1, 0) == 0, "A CPU parser bypassed the auxiliary FIFO");
        const auto full =
            read_closed(server.submit(request("POST", "/v1/messages/count_tokens", "{}")));
        require_status(full, "503");
        require(full.find(R"("type":"api_error")") != std::string::npos,
                "Auxiliary overload returned the wrong error envelope");
    }
    const auto tool_parser =
        server.submit(request("POST", "/parse_function_call",
                              R"({"tool_call_parser":"qwen3_coder","text":"unchanged"})"));
    server.control("/health");
    fixture().gates.release(server.cpu_handler());
    require_flush(tokenize, {"200", R"({"text":""})"});
    require_flush(*parser, {"200", R"({"reasoning_text":"r","text":"x"})"});
    require_status(read_closed(tool_parser), "200");
    fixture().gates.release(server.gate(auxiliary_text));
    fixture().gates.release(server.gate(auxiliary_chat));
    require_completion(text, auxiliary_text);
    require_completion(chat, auxiliary_chat);
    server.wait_queue(0, 0);

    std::optional<Socket> following;
    {
        const auto body = R"({"reasoning_parser":"qwen3","return_blocks":true,"text":")" +
                          std::string((2 * 1024 * 1024) - 128, 'x') + R"("})";
        const auto blocked =
            server.submit(request("POST", "/separate_reasoning", body), true, true);
        wait_readable(blocked, timeout);
        server.control("/health");
        following.emplace(server.submit(request("POST", "/detokenize", R"({"tokens":[]})")));
        server.control("/ready");
        pollfd pending{following->get(), POLLIN, 0};
        require(poll(&pending, 1, 0) == 0,
                "The large parser response did not stall its CPU worker");
    }
    require_flush(*following, {"200", R"({"text":""})"});
}

void check_generate_preparation(Server& server) {
    const auto text = server.completion(prepare_text);
    const int text_slot = fixture().gates.wait_entered(server.gate(prepare_text));
    const auto peer = server.completion(prepare_peer);
    fixture().gates.wait_entered(server.gate(prepare_peer));
    const auto waiter = server.completion(prepare_waiter);
    server.wait_queue(2, 1);
    {
        const auto cancelled = server.generate(true, true);
        fixture().gates.wait_entered(server.preparing());
        fixture().gates.release(server.gate(prepare_text));
        require_completion(text, prepare_text);
        require(fixture().gates.wait_entered(server.gate(prepare_waiter)) == text_slot,
                "A ready chat request could not take its freed slot during native preparation");
    }
    fixture().gates.release(server.preparing());
    server.wait_queue(2, 0);
    const auto waiting = server.generate(false);
    require_flush(server.abort_waiting(), {"200", ""});
    require_flush(waiting, {"200", R"({"aborted":true})"});
    server.wait_queue(2, 0);
    fixture().gates.release(server.gate(prepare_waiter));
    fixture().gates.release(server.gate(prepare_peer));
    require_completion(waiter, prepare_waiter);
    require_completion(peer, prepare_peer);
    server.wait_queue(0, 0);
}

void check_shutdown(Server& server, bool reader_failure) {
    const auto active_first = server.completion(last_first);
    fixture().gates.wait_entered(server.gate(last_first));
    const auto active_second = server.completion(last_second);
    fixture().gates.wait_entered(server.gate(last_second));
    const auto queued = server.completion(abandoned);
    server.wait_queue(2, 1);
    const auto active_cpu =
        server.submit(request("POST", "/detokenize", Server::shutdown_tokenization));
    fixture().gates.wait_entered(server.cpu_shutdown());
    const auto queued_cpu = server.submit(request("POST", "/separate_reasoning", "{}"));
    const auto partial = server.submit(incomplete_body);
    server.control("/health");
    if (reader_failure) {
        fixture().fail_accept = true;
        static_cast<void>(server.submit({}));
    } else {
        server.stop();
    }
    require(read_closed(queued).empty(), "Shutdown delivered a queued response");
    require(read_closed(queued_cpu).empty(), "Shutdown delivered a queued CPU response");
    require(read_closed(partial).empty(), "Shutdown did not close the incomplete request");
    require(!server.returned(), "Serving returned while completion gates were held");
    fixture().gates.release(server.gate(last_first));
    fixture().gates.release(server.gate(last_second));
    fixture().gates.release(server.cpu_shutdown());
    require(read_closed(active_cpu).empty(), "Active CPU request did not close during shutdown");
    require(read_closed(active_first).empty() && read_closed(active_second).empty(),
            "Active completions did not close during shutdown");
    bool accept_error = false;
    try {
        server.join();
    } catch (const std::runtime_error& error) {
        const auto expected = "Accept connection: " + std::generic_category().message(EMFILE);
        if (!reader_failure || error.what() != expected) {
            throw;
        }
        accept_error = true;
    }
    require(accept_error == reader_failure, "Reader failure did not reach the caller");
}

std::ptrdiff_t fd_count() {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                         std::filesystem::directory_iterator{});
}

}

extern "C" {
[[gnu::visibility("default")]] void reader_queue_listening(int descriptor);
[[gnu::visibility("default")]] void* reader_queue_before_accept(int* failure);
[[gnu::visibility("default")]] void reader_queue_after_accept(int descriptor, void* state);
}

void reader_queue_listening(int descriptor) {
    fixture().listener = descriptor;
}

void* reader_queue_before_accept(int* failure) {
    if (fixture().fail_accept.exchange(false)) {
        *failure = EMFILE;
        return nullptr;
    }
    auto* const burst = fixture().buffered_burst.load();
    if (burst != nullptr && !burst->started) {
        burst->started = true;
        fixture().gates.enter(burst->accept);
    }
    return burst;
}

void reader_queue_after_accept(int descriptor, void* state) {
    auto& burst = *static_cast<BufferedBurst*>(state);
    static const auto request_size =
        request("POST", "/v1/completions", completion_body(buffered_idle_first)).size();
    std::array<char, large_body_bytes + 1024> pending{};
    require(request_size < pending.size(), "Buffered request exceeds the receive probe");
    const auto available =
        recv(descriptor, pending.data(), request_size + 1, MSG_PEEK | MSG_DONTWAIT);
    if (available == static_cast<ssize_t>(request_size)) {
        ++burst.preloaded;
    }
    if (--burst.remaining == 0) {
        fixture().buffered_burst = nullptr;
    }
}

int main(int argc, const char* const* argv) {
    const char* phase = "configuration";
    try {
        require(argc == 2, "Expected a reader queue test mode");
        const std::string_view mode = argv[1];
        const bool reader_failure = mode == "--reader-failure";
        const bool broken_worker = mode == "--worker-failure";
        const bool flush = mode == "--flush";
        const bool cached = mode == "--cache-on" || reader_failure || flush;
        const bool backlog = mode == "--listen-backlog";
        require(cached || broken_worker || backlog || mode == "--cache-off",
                "Unknown transport test mode");
        const auto descriptors = fd_count();
        const auto model_state = sglang::model_qwen::create_model({});
        const auto& model_api = sglang::model_qwen::model_api();
        const SglangCapabilityV1 model{&model_api, model_state.get()};
        BatchService service(scheduler_capability(), model_api.instance_identity(model.context));
        const Tokenizer tokenizer(model);
        for (const int invalid : {0, sglang::decoder_batch_max_lanes + 1}) {
            bool rejected = false;
            try {
                const ServingConnections queue(service, invalid, {}, "{}", cached, {}, {}, {}, {},
                                               {}, {}, nullptr, {}, {}, nullptr, {}, {}, nullptr,
                                               tokenizer);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "Invalid listener capacity was accepted");
        }
        {
            constexpr int c64_readers = 65;
            Server server(service, model, cached, backlog ? c64_readers : capacity + 1);
            server.wait_ready();
            if (backlog) {
                phase = "configured TCP backlog";
                check_listen_backlog(server, c64_readers);
                server.stop();
                server.join();
            } else if (flush) {
                phase = "ordered cache flush";
                server.control("/server_info/", {"404"});
                server.control("/get_server_info/", {"404"});
                check_flush_queue(server);
                server.stop();
                server.join();
            } else if (broken_worker) {
                phase = "worker failure";
                fixture().worker_failed = true;
                server.control("/health");
                require(server.control("/ready", {"503"}).find("worker_failed") !=
                            std::string::npos,
                        "Unavailable worker omitted the readiness reason");
                require_status(read_closed(server.completion(terminal)), "500");
                require_flush(server.submit(request("POST", "/detokenize", R"({"tokens":[]})")),
                              {"200", R"({"text":""})"});
                server.stop();
                server.join();
            } else {
                phase = "incomplete requests";
                check_readers(server);
                if (mode == "--cache-on") {
                    phase = "incomplete request deadline";
                    check_read_deadline(server);
                    phase = "request and descriptor limits";
                    check_read_limits(server);
                    phase = "independent auxiliary queue";
                    check_auxiliary_queue(server);
                    phase = "native generation preparation and abort";
                    check_generate_preparation(server);
                }
                phase = "buffered completions with idle slots";
                check_buffered_readers(server);
                phase = "response lease";
                check_write_lease(server, cached);
                phase = "completion queue";
                check_queue(server);
                phase = "shutdown";
                check_shutdown(server, reader_failure);
            }
        }
        phase = "descriptor count";
        require(fd_count() == descriptors, "Transport leaked file descriptors");
        std::cout << "HTTP reader queue passed " << mode << '\n';
    } catch (const std::exception& error) {
        std::cerr << "HTTP reader queue failed during " << phase << ": " << error.what() << '\n';
        return 1;
    }
}
