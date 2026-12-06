#pragma once
#include "sglang/http_transport.h"
#include "sglang/json.h"
#include "sglang/server/batch_client.h"
#include "sglang/server/chat_media.h"
#include "sglang/server/json_options.h"
#include "sglang/server/model_client.h"
#include "sglang/server/text_stop.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <deque>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace sglang::server {
using Str = std::string;
using Sv = std::string_view;
using Sz = std::size_t;
using U64 = std::uint64_t;
using I64 = std::int64_t;
using Inv = std::invalid_argument;
using Run = std::runtime_error;
template <class T> using Vec = std::vector<T>;
template <class T> using Opt = std::optional<T>;
using Val = json::Value;
using Obj = json::OrderedObject;
using JObj = json::Object;
using Arr = json::Array;
using ScoreRow = std::shared_ptr<const DecoderTokenLogprobs>;
struct NativeGenerate;
struct ResponseStore;
struct ResponsesRequest;
struct ResponsesOutput;
struct ServingConnections;
inline constexpr auto kNo = std::nullopt;
inline constexpr Sv kOk = "200 OK", kBad = "400 Bad Request", kUnp = "422 Unprocessable Entity",
                    kNf = "404 Not Found", kConf = "409 Conflict",
                    kUnavail = "503 Service Unavailable", kErr = "500 Internal Server Error";
struct RawJson {
    Sv text;
};
struct SkipVal {};
using JVal = std::variant<SkipVal, std::nullptr_t, bool, int, unsigned, I64, Sz, double,
                          const char*, Sv, Str, RawJson>;
Str qstr(Sv s);
bool has_w(Sv list, Sv w);
JVal j_if(bool c, JVal v);
Str j_kv(std::initializer_list<JVal> kv);
Obj oo(std::initializer_list<Val> kv);
Str join_raw(const Vec<Str>& items);
[[noreturn]] void bad(Sv m);
[[noreturn]] void fail(Sv s, const char* m);
void req(bool ok, Sv m);
void chk(bool ok, Sv m);
void chk(bool ok, Sv s, const char* m);
Val pjson(Sv body, const char* msg, const json::ParseOptions& opt = json::ordered);
const Val& fo(const Obj& o, Sv k);
const Arr* as_arr(const Val* v);
const JObj* as_obj(const Val* v);
const Obj* as_oobj(const Val* v);
bool has(const Val* v);
bool is_t(const Val* v);
Sv as_sv(const Val* v, Sv def = "");
Sv need_sv(const Val& v, const char* m);
bool need_bool(const Val& v, const char* m);
U64 need_u64(const Val& v, const char* m);
const Arr& need_arr(const Val& v, const char* m);
const JObj& need_obj(const Val& v, const char* m);
struct RouteTarget {
    Sv method, path;
};
enum class TokenizationRoute { none, anthropic_count, tokenize, detokenize };
struct ProtocolError {
    Sv status, type, message;
};
struct Socket {
    int fd_ = -1;
    SglangHttpReceiptV1 receipt_{};
    const std::atomic<bool>* stop_ = nullptr;
    mutable int status_ = 0;
    mutable bool failed_ = false;
    Socket(int fd, SglangHttpReceiptV1 r, const std::atomic<bool>& s);
    ~Socket();
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    Socket(Socket&& o) noexcept;
    Socket& operator=(Socket&&) = delete;
    void record_response(int s, bool f) const;
};
struct HttpRequest {
    Str method, path, body, host, query;
    Opt<bool> body_is_json;
    bool body_is_application_json = false;
    Sv route_path() const;
};
struct HttpError : Run {
    Sv status;
    HttpError(Sv s, const Str& m);
};
Str random_request_id(Sv pfx);
Str decode_url(Sv s, bool plus = false);
Sv matchable_route_path(Sv p);
TokenizationRoute tokenization_route(RouteTarget t);
bool disconnected(const Socket& s);
bool wjson(const Socket& s, Sv st, Sv body, bool head = false);
bool wraw(const Socket& s, Sv st, Sv body, Sv ct = "text/plain; charset=utf-8");
bool werr(const Socket& s, Sv st, Sv m);
bool wmna(const Socket& s, Sv allow, bool head = false);
bool wred(const Socket& s, const HttpRequest& r, Sv target);
bool wtok(const Socket& s, ProtocolError e);
Str ant_err(Sv ty, Sv m);
bool want(const Socket& s, Sv st, Sv ty, Sv m);
bool wgh(const Socket& s, bool ok);
struct EventStream {
    enum class Format { sse, ndjson };
    const Socket* conn_;
    Format fmt_;
    Opt<std::chrono::steady_clock::time_point> last_;
    bool ended_ = false;
    explicit EventStream(const Socket& c, Format f = Format::sse);
    ~EventStream();
    EventStream(const EventStream&) = delete;
    EventStream& operator=(const EventStream&) = delete;
    EventStream(EventStream&&) = delete;
    EventStream& operator=(EventStream&&) = delete;
    bool start();
    bool poll();
    bool write(Sv payload, Opt<Sv> ev = std::nullopt);
    bool end();
};
struct CompletionTokenizer {
    Tokenizer tokenizer_;
    ChatTemplate chat_template_;
    mutable std::once_flag sampling_loaded_;
    mutable std::unique_ptr<DecoderOptions> sampling_defaults_;
    explicit CompletionTokenizer(SglangCapabilityV1 m);
    const Tokenizer& get() const noexcept;
    const ChatTemplate& chat_template() const noexcept;
    ChatParsers chat_parsers() const noexcept;
    const DecoderOptions& chat_sampling_defaults() const;
};
enum class ChatProtocol { completions, translated };
struct TextRequest {
    Vec<int> prompt;
    DecoderOptions options;
    bool chat = false, stream = false, include_usage = false, return_token_ids = false,
         anthropic = false, skip_special_tokens = true, no_stop_trim = false,
         replayable_reasoning = false;
    Sz choices = 1;
    int data_parallel_rank = -1;
    Opt<Str> echo;
    Vec<Str> stop_text;
    Opt<MediaPrompt> media;
    ModelConstraint model_constraint;
    ChatOutputOptions chat_output;
    const ResponsesRequest* responses = nullptr;
};
struct TextCompletionRequest {
    TextRequest request;
    Vec<BatchPrompt> batch;
    Vec<Str> batch_echoes;
};
struct GenerateInput {
    JObj fields;
    bool stream = false, text = false, batch = false;
    Sz count = 1, samples = 1;
    int data_parallel_rank = -1;
    Sz item_count() const;
    bool indexed() const;
};
struct QueuedGenerate {
    std::function<void(const Socket&, Opt<int>)> complete;
    std::function<bool()> aborted;
};
enum class OllamaRoute { unmatched, responded, generate, chat };
enum class CompletionErrorFormat { openai, native_generate };
Opt<int> logprob_width(const Val* v);
TextCompletionRequest parse_text_request(const JObj& o, const CompletionTokenizer& tok);
Vec<BatchPrompt> parse_generate_prompts(const GenerateInput& in, const CompletionTokenizer& tok,
                                        const Vec<int>* history = nullptr);
void set_cache_salt(const JObj& o, DecoderOptions& opt);
TextRequest parse_chat_request(const Obj& chat, const CompletionTokenizer& tok, bool media_enabled,
                               ChatProtocol proto = ChatProtocol::completions);
TextRequest parse_chat_request(Sv body, const CompletionTokenizer& tok, bool media = false);
ModelMedia vision_encode(const Tokenizer& m, const MediaPrompt& pr, const DecoderCallbacks& cb);
DecoderResult vision_generate(const Tokenizer& m, const BatchService& svc, int slot,
                              const MediaPrompt& pr, const Vec<int>& exp, const DecoderOptions& opt,
                              const DecoderCallbacks& cb, const ModelConstraint& con, int dp = -1);
void append_ids(Str& out, const int* ids, Sz n);
void append_score(Str& out, float v);
void completion_failure(EventStream& st, const std::exception& err,
                        CompletionErrorFormat fmt = CompletionErrorFormat::openai);
void check_generated_scores(const DecoderResult& res);
const ScoreRow& generated_score(const DecoderResult& res, Sz i);
Vec<std::pair<Str, float>> distinct_score_alternatives(const Tokenizer& tok,
                                                       const DecoderTokenLogprobs& row,
                                                       Str (*disp)(const Tokenizer&, int));
const char* completion_reason(const DecoderOptions& opt, const DecoderResult& res,
                              bool matched_stop, bool budget_len = false, bool constrained = false);
void complete_text(const Socket& c, const TextRequest& r, const CompletionTokenizer& tok,
                   const BatchService& svc, int slot);
void complete(const Socket& c, const BatchService& svc, int slot, const CompletionTokenizer& tok,
              Sv body);
void complete_chat(const Socket& c, const BatchService& svc, int slot,
                   const CompletionTokenizer& tok, Sv body);
void complete_messages(const Socket& c, const BatchService& svc, int slot,
                       const CompletionTokenizer& tok, Sv body);
void serve_score(const Socket& c, const BatchService& svc, int slot, const Tokenizer& tok, Sv body);
void serve_decisions(const Socket& c, const BatchService& svc, int slot,
                     const CompletionTokenizer& tok, Sv body);
void serve_systemone(const Socket& c, const BatchService& svc, int slot,
                     const CompletionTokenizer& tok, Sv body, Sv model);
void parse_function_call(const Socket& c, Sv body, const Tokenizer& tok);
void separate_reasoning(const Socket& c, Sv body, const Tokenizer& tok);
int parse_data_parallel_rank(const JObj& o);
const Arr* generate_parameter_list(const Val* v, Sz n, bool str);
std::shared_ptr<NativeGenerate> make_native_generate(const BatchService& svc,
                                                     const CompletionTokenizer& tok);
QueuedGenerate ng_prepare(NativeGenerate& ng, Sv body);
void ng_abort(NativeGenerate& ng, const Socket& c, Sv body);
void ng_session(NativeGenerate& ng, const Socket& c, const HttpRequest& rq);
bool ollama_overrides_count(const NativeGenerate& d, Sv p);
QueuedGenerate ollama_prepare(NativeGenerate& d, const Socket& c, const HttpRequest& r,
                              OllamaRoute route);
OllamaRoute ollama_respond_exact(const NativeGenerate& d, const Socket& c, const HttpRequest& r,
                                 bool later_full, Sv earlier_allow);
bool ollama_respond_unmatched(const NativeGenerate& d, const Socket& c, const HttpRequest& r);
void responses_error(const Socket& c, unsigned code, Sv msg, const char* param = nullptr);
std::shared_ptr<ResponseStore> make_response_store(bool enabled);
Sv responses_method(Sv path);
bool serve_responses_state(ResponseStore& st, const Socket& c, const HttpRequest& rq);
void complete_responses(const Socket& c, const BatchService& svc, int slot,
                        const CompletionTokenizer& tok, Sv body, ResponseStore& store);
std::shared_ptr<ResponsesOutput> make_responses_output(const Socket& c, EventStream& s,
                                                       const ResponsesRequest& rq,
                                                       const TextRequest& t);
bool ro_background(const ResponsesOutput& o);
bool ro_cancelled(const ResponsesOutput& o);
bool ro_start(ResponsesOutput& o);
bool ro_queue(ResponsesOutput& o);
bool ro_accept(ResponsesOutput& o, const ChatOutputEvent& d);
void ro_token(ResponsesOutput& o, Sv p);
void ro_finish(ResponsesOutput& o, const char* reason, Sz tokens, const DecoderResult& res,
               const Tokenizer& tok);
void ro_fail(ResponsesOutput& o);
struct ServingConfig {
    const BatchService* service = nullptr;
    const CompletionTokenizer* tok = nullptr;
    NativeGenerate* ng = nullptr;
    ResponseStore* response_store = nullptr;
    int max_active = 0;
    bool prefix_controls = false;
    Str health, model_info, accelerator;
    std::function<void(const Socket&, TokenizationRoute, Sv)> tokenize;
    std::function<Str()> server_info;
};
std::shared_ptr<ServingConnections> make_serving_connections(ServingConfig cfg);
const std::atomic<bool>& serving_cancelled(const ServingConnections& sc);
void serving_shutdown(ServingConnections& sc);
void serving_quiesce(ServingConnections& sc);
void serving_join(ServingConnections& sc);
void serving_dispatch(ServingConnections& sc, Socket& c, HttpRequest req);
}
