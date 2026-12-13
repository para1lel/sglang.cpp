#pragma once
#include "sglang/json.h"
#include "sglang/serving_http/chat_media.h"
#include "sglang/serving_http/engine_client.h"
#include "sglang/serving_http/http_transport.h"
#include "sglang/serving_http/model_client.h"
#include "sglang/serving_http/text_stop.h"
#include "sglang/serving_http/tokenization.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <variant>

namespace sglang::serving_http {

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
using Bsvc = BatchService;
using Dopt = DecoderOptions;
using Dres = DecoderResult;
using ScoreRow = std::shared_ptr<const DecoderTokenLogprobs>;
struct CompletionTokenizer;
struct HttpRequest;
struct NativeGenerate;
struct ResponseStore;
struct ResponsesRequest;
struct ResponsesOutput;
struct ServingConnections;
using Tok = CompletionTokenizer;
using Req = HttpRequest;
using NGen = NativeGenerate;
using RSt = ResponseStore;
using RReq = ResponsesRequest;
using ROut = ResponsesOutput;
using SvcC = ServingConnections;

inline constexpr auto kNo = std::nullopt;
inline constexpr Sv kOk = "200 OK";
inline constexpr Sv kBad = "400 Bad Request";
inline constexpr Sv kUnp = "422 Unprocessable Entity";
inline constexpr Sv kNf = "404 Not Found";
inline constexpr Sv kConf = "409 Conflict";
inline constexpr Sv kUnavail = "503 Service Unavailable";
inline constexpr Sv kErr = "500 Internal Server Error";

struct R {
    Sv text;
};
struct SkipVal {};
using JVal = std::variant<SkipVal, std::nullptr_t, bool, int, unsigned, I64, Sz, double,
                          const char*, Sv, Str, R>;

Str qstr(Sv s);
bool has_w(Sv list, Sv w);
int snum(Sv s);
Sv trim_ws(Sv s);
Str utc_iso(bool ms = false, Opt<I64> sec = kNo);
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
bool has(const Val* v);
Sv need_sv(const Val& v, const char* m);
U64 need_u64(const Val& v, const char* m);
const Arr& need_arr(const Val& v, const char* m);
const JObj& need_obj(const Val& v, const char* m);

struct ProtocolError {
    Sv status;
    Sv type;
    Sv message;
};

struct Socket {
    enum class Wire { idle, streaming, complete, reusable, failed };
    int fd_ = -1;
    std::shared_ptr<HttpReceipt> receipt_;
    const std::atomic<bool>* stop_ = nullptr;
    mutable int status_ = 0;
    mutable bool failed_ = false;
    mutable Wire wire_ = Wire::idle;
    Socket(int fd, std::shared_ptr<HttpReceipt> r, const std::atomic<bool>& s);
    ~Socket();
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    Socket(Socket&& o) noexcept;
    Socket& operator=(Socket&&) = delete;
    int dp_rank() const noexcept;
    void check_dp_rank(const Val* pin) const;
    void record_response(int s, bool f) const;
};

struct HttpRequest {
    Str method;
    Str path;
    Str body;
    Str host;
    Str query;
    Opt<bool> body_is_json;
    bool body_is_application_json = false;
    Sv route_path() const;
};

struct HttpError : Run {
    Sv status;
    HttpError(Sv s, const Str& m);
};

Str random_request_id(Sv pfx);
Sv matchable_route_path(Sv p);
TokenizationRoute tokenization_route(Sv p, bool post);
bool disconnected(const Socket& s);
bool wjson(const Socket& s, Sv st, Sv body, bool head = false);
bool wraw(const Socket& s, Sv st, Sv body, Sv ct = "text/plain; charset=utf-8");
bool werr(const Socket& s, Sv st, Sv m);
bool wmna(const Socket& s, Sv allow, bool head = false);
bool wred(const Socket& s, const Req& r, Sv target);
bool wtok(const Socket& s, ProtocolError e);
Str ant_err(Sv ty, Sv m);
bool want(const Socket& s, Sv st, Sv ty, Sv m);

struct EventStream {
    enum class Format { sse, ndjson };
    struct Event {
        Sv payload;
        Opt<Sv> name = kNo;
    };
    const Socket* conn_;
    explicit EventStream(const Socket& c, Format f = Format::sse);
    ~EventStream();
    EventStream(const EventStream&) = delete;
    EventStream& operator=(const EventStream&) = delete;
    EventStream(EventStream&&) = delete;
    EventStream& operator=(EventStream&&) = delete;
    bool started() const;
    bool start();
    bool poll();
    bool write(Sv payload, Opt<Sv> ev = kNo);
    bool begin_batch();
    bool flush();
    void cancel_batch() noexcept;
    bool wave(int op);
    bool end();
    bool end_error(std::initializer_list<Event> events);

  private:
    enum class Batch { ready, pending, discarded };
    bool fail_wire() const;
    bool open();
    bool send(Sv data);
    void append(Sv payload, Opt<Sv> ev);
    bool finish_wire();
    Format fmt_;
    Opt<std::chrono::steady_clock::time_point> last_;
    Batch batch_ = Batch::ready;
    Str buf_;
};
std::function<bool(int)> wave_batch(EventStream& st, bool enabled = true);

struct CompletionTokenizer {
    Tokenizer tokenizer_;
    ChatTemplate chat_template_;
    mutable std::once_flag sampling_loaded_;
    mutable std::unique_ptr<DecoderOptions> sampling_defaults_;
    explicit CompletionTokenizer(SglangCapabilityV1 m);
    const Tokenizer& get() const noexcept;
    const ChatTemplate& chat_template() const noexcept;
    ChatParsers chat_parsers() const noexcept;
    const Dopt& chat_sampling_defaults() const;
};

struct TextRequest {
    Vec<int> prompt;
    Dopt options;
    bool chat = false;
    bool stream = false;
    bool include_usage = false;
    bool return_token_ids = false;
    bool anthropic = false;
    bool skip_special_tokens = true;
    bool no_stop_trim = false;
    bool replayable_reasoning = false;
    Sz choices = 1;
    Opt<Str> echo;
    Vec<Str> stop_text;
    Opt<MediaPrompt> media;
    ModelConstraint model_constraint;
    ChatOutputOptions chat_output;
    const RReq* responses = nullptr;
};

struct TextCompletionRequest {
    TextRequest request;
    Vec<BatchPrompt> batch;
    Vec<Str> batch_echoes;
};

struct GenerateInput {
    JObj fields;
    bool stream = false;
    bool text = false;
    bool batch = false;
    Sz count = 1;
    Sz samples = 1;
    bool indexed() const;
};

struct QueuedGenerate {
    std::function<void(const Socket&, Opt<int>)> complete;
    std::function<bool()> aborted;
};

Opt<int> logprob_width(const Val* v);
TextCompletionRequest parse_text_request(const JObj& o, const Tok& tok);
Vec<BatchPrompt> parse_generate_prompts(const GenerateInput& in, const Tok& tok,
                                        const Vec<int>* hist = nullptr);
void set_cache_salt(const JObj& o, Dopt& opt);
TextRequest parse_chat_request(const Obj& chat, const Tok& tok, bool media_enabled,
                               bool translated = false);
TextRequest parse_chat_request(const Socket& c, Sv body, const Tok& tok, bool anthropic);
ModelMedia vision_encode(const Tokenizer& m, const MediaPrompt& pr, const DecoderCallbacks& cb);
Dres vision_generate(const Tokenizer& m, Bsvc& svc, int slot, const MediaPrompt& pr,
                     const Vec<int>& exp, const Dopt& opt, const DecoderCallbacks& cb,
                     const ModelConstraint& con, int dp);
void append_ids(Str& out, const int* ids, Sz n);
void append_score(Str& out, float v);
void completion_failure(EventStream& st, const std::exception& err, bool nat = false);
void check_generated_scores(const Dres& res);
const ScoreRow& generated_score(const Dres& res, Sz i);
Vec<std::pair<Str, float>> distinct_score_alternatives(const Tokenizer& tok,
                                                       const DecoderTokenLogprobs& row,
                                                       Str (*disp)(const Tokenizer&, int));
const char* completion_reason(const Dopt& opt, const Dres& res, bool matched_stop,
                              bool budget_len = false, bool constrained = false);
void complete_text(const Socket& c, const TextRequest& r, const Tok& tok, Bsvc& svc, int slot);
void complete_api(const Socket& c, Bsvc& svc, int slot, const Tok& tok, Sv body, int mode);
void serve_score(const Socket& c, Bsvc& svc, int slot, const Tokenizer& tok, Sv body);
void serve_decisions(const Socket& c, Bsvc& svc, int slot, const Tok& tok, Sv body,
                     Opt<Sv> s1 = kNo);
void serve_parse(const Socket& c, Sv body, const Tokenizer& tok, bool fn);
GenerateInput parse_generate_input(const Socket& c, Sv body, const Tokenizer& m);
std::shared_ptr<NGen> make_native_generate(Bsvc& svc, const Tok& tok);
QueuedGenerate ng_prepare(NGen& ng, const Socket& conn, Sv body);
void ng_abort(NGen& ng, const Socket& c, Sv body);
void ng_session(NGen& ng, const Socket& c, const Req& rq);
bool ollama_overrides_count(const NGen& d, Sv p);
int ollama_route(NGen& d, const Socket& c, const Req& r, bool later_full, Sv earlier_allow,
                 Opt<QueuedGenerate>& out);
bool ollama_respond_unmatched(const NGen& d, const Socket& c, const Req& r);
void responses_error(const Socket& c, unsigned code, Sv msg, const char* param = nullptr);
std::shared_ptr<RSt> make_response_store(bool enabled);
Sv responses_method(Sv path);
bool serve_responses_state(RSt& st, const Socket& c, const Req& rq);
void complete_responses(const Socket& c, Bsvc& svc, int slot, const Tok& tok, Sv body, RSt& store);
std::shared_ptr<ROut> make_responses_output(const Socket& c, EventStream& s, const RReq& rq,
                                            const TextRequest& t);
bool ro_ctl(ROut& o, int op);
void ro_wave(ROut& o, int op);
bool ro_accept(ROut& o, const ChatOutputEvent& d);
void ro_token(ROut& o, Sv p);
void ro_finish(ROut& o, const char* reason, Sz tokens, const Dres& res, const Tokenizer& tok);

struct ServingConfig {
    Bsvc* service = nullptr;
    const Tok* tok = nullptr;
    NGen* ng = nullptr;
    RSt* response_store = nullptr;
    int max_active = 0;
    bool prefix_controls = false;
    Str health;
    Str model_info;
    Str accelerator;
    std::function<void(const Socket&, TokenizationRoute, Sv)> tokenize;
    std::function<Str()> server_info;
};

std::shared_ptr<SvcC> make_serving_connections(ServingConfig cfg);
const std::atomic<bool>& serving_cancelled(const SvcC& sc);
void serving_ctl(SvcC& sc, bool join_all);
void serving_ctl_wait(SvcC& sc, std::chrono::milliseconds timeout);
void serving_dispatch(SvcC& sc, Socket& c, Req req);

struct ServingAppOptions {
    int port = 17384;
    bool enable_response_store = false;
    Str launch_command;
};

class ServingApp final : public HttpApp {
  public:
    struct State;
    ServingApp(ServingAppOptions opts, SglangCapabilityV1 model_cap, SglangCapabilityV1 engine_cap,
               std::chrono::steady_clock::time_point started_at);
    ~ServingApp() override;
    ServingApp(const ServingApp&) = delete;
    ServingApp& operator=(const ServingApp&) = delete;
    ServingApp(ServingApp&&) = delete;
    ServingApp& operator=(ServingApp&&) = delete;
    int dp_size() const noexcept;
    bool ready() const noexcept override;
    std::string_view health_json() const noexcept override;
    void handle(const HttpRequestView& request) override;
    void quiesce(std::chrono::milliseconds timeout);
    void stop() noexcept;

  private:
    std::unique_ptr<State> state_;
};

}
