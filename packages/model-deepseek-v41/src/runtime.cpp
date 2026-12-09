#include "sglang/model_deepseek_v41/runtime.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/json.h"
#include "sglang/qwen_model_handles.h"
#include "sglang/server/deepseek_v41_protocol.h"
#include "sglang/sha256.h"
#include <openssl/evp.h>
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
struct SglangModelBatchSessionV1 {
    sglang::deepseek_v41::Runtime* runtime;
    sglang::deepseek_v41::Session session;
};
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using i32 = int32_t;
using Sess = SglangModelBatchSessionV1;
using Err = SglangErrorV1;
using Str = SglangStringV1;
using TokSink = SglangModelTokenSinkV1;
using ByteSink = SglangModelByteSinkV1;
using Req = SglangModelRequestV1;
using Media = SglangModelMediaV1;
using Cons = SglangModelConstraintV1;
constexpr int kOk = SGLANG_MODEL_OK, kInv = SGLANG_MODEL_INVALID, kErr = SGLANG_MODEL_ERROR;
auto& rt_of(void* p) noexcept {
    return *static_cast<Runtime*>(p);
}
const auto& crt_of(const void* p) noexcept {
    return *static_cast<const Runtime*>(p);
}
Str bytes(std::string_view v) noexcept {
    return {v.data(), v.size()};
}
std::string_view view(Str v) noexcept {
    return v.size == 0 ? std::string_view{} : std::string_view(v.data, v.size);
}
int set_err(Err* e, int r, std::string_view m) noexcept {
    if (e != nullptr) {
        const sz n = std::min(m.size(), sizeof(e->message) - 1);
        if (n != 0)
            std::memcpy(e->message, m.data(), n);
        e->message[n] = '\0';
    }
    return r;
}
int deliver(int r, Err* e) noexcept {
    return r == 0 ? kOk : set_err(e, kErr, "DeepSeek output consumer failed");
}
template <class F> int guarded(Err* err, F&& fn) noexcept {
    try {
        return std::forward<F>(fn)();
    } catch (...) {
        return exception_status(err);
    }
}
template <class F> int guard_ok(Err* err, F&& fn) noexcept {
    return guarded(err, [&] { return std::forward<F>(fn)(), kOk; });
}
struct NativeConstraint {
    Cons handle{};
    std::shared_ptr<const DeepSeekConstraint> value;
};
static_assert(std::is_standard_layout_v<NativeConstraint>);
struct NativeMedia {
    Media handle{};
    const Runtime* instance = nullptr;
    std::vector<std::shared_ptr<const ImageInput>> images;
};
static_assert(std::is_standard_layout_v<NativeMedia>);
const NativeMedia& native_media(const Media* h) {
    return *reinterpret_cast<const NativeMedia*>(h);
}
void release_media(Media* h) {
    delete reinterpret_cast<NativeMedia*>(h);
}
const NativeMedia* checked_media(const void* instance, const Media* h) {
    if (h == nullptr)
        return nullptr;
    if (h->release != release_media || native_media(h).instance != instance)
        throw std::invalid_argument("DeepSeek image receipt belongs to another model");
    return &native_media(h);
}
std::shared_ptr<const ImageInput> prepare_image(const SglangModelMediaPartV1& p) {
    constexpr int max_ext = image_max_span_tokens * image_downsample_ratio;
    constexpr sz patch_elems = sz{3} * image_patch_edge * image_patch_edge;
    if (p.kind != SGLANG_MODEL_IMAGE || p.temporal_pairs != 1 || p.video_timestamp_count != 0 ||
        p.patch_height <= 0 || p.patch_height > max_ext || p.patch_width <= 0 ||
        p.patch_width > max_ext)
        throw std::invalid_argument("Invalid DeepSeek image part geometry");
    const auto rows = image_span_tokens(p.patch_height, p.patch_width);
    const auto elems = static_cast<sz>(p.patch_height) * p.patch_width * patch_elems;
    if (rows == 0 || rows > image_max_span_tokens || p.patches == nullptr || p.patch_count != elems)
        throw std::invalid_argument("Invalid DeepSeek image span or patch count");
    const std::span patches(p.patches, p.patch_count);
    if (!std::ranges::all_of(patches, [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("DeepSeek normalized image patches must be finite");
    auto img = std::make_shared<ImageInput>();
    img->grid = {p.patch_height, p.patch_width}, img->rows = static_cast<i32>(rows);
    img->patches.assign(patches.begin(), patches.end());
    const std::array dims{img->grid.height, img->grid.width, 1};
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),
                                                                      &EVP_MD_CTX_free);
    unsigned int len = 0;
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(ctx.get(), dims.data(), sizeof(dims)) != 1 ||
        EVP_DigestUpdate(ctx.get(), img->patches.data(), img->patches.size() * 4) != 1 ||
        EVP_DigestFinal_ex(ctx.get(), img->digest.data(), &len) != 1 || len != img->digest.size())
        throw std::runtime_error("Cannot compute DeepSeek image digest");
    img->digest_text = format_sha256(std::bit_cast<Sha256Digest>(img->digest));
    img->info = {
        SGLANG_MODEL_IMAGE, 1, p.patch_height, p.patch_width, nullptr, 0, bytes(img->digest_text),
    };
    return img;
}
template <typename Visit>
int visit_images(const NativeMedia& media, std::span<const i32> tokens, Visit visit) {
    if (tokens.size() > max_positions)
        throw std::invalid_argument("DeepSeek image prompt exceeds the model context");
    auto cur = tokens.begin();
    for (const auto& img : media.images) {
        cur = std::find(cur, tokens.end(), image_token_id);
        if (tokens.end() - cur < img->rows ||
            !std::all_of(cur, cur + img->rows, [](i32 t) { return t == image_token_id; }))
            throw std::invalid_argument("DeepSeek image receipt does not match expanded prompt");
        if (const int r = visit(img, static_cast<i32>(cur - tokens.begin())); r != kOk)
            return r;
        cur += img->rows;
    }
    if (std::find(cur, tokens.end(), image_token_id) != tokens.end())
        throw std::invalid_argument("DeepSeek expanded prompt contains an unbound image span");
    return kOk;
}
int encode_media(void* inst, const SglangModelMediaPartV1* parts, sz count, int (*cancel)(void*),
                 void* ctx, Media** out, Err* err) {
    if (out == nullptr)
        return set_err(err, kInv, "Missing DeepSeek image receipt output");
    if (*out = nullptr; count == 0)
        return kOk;
    if (inst == nullptr || parts == nullptr || count > max_positions / 4)
        return set_err(err, kInv, "Invalid DeepSeek image parts");
    return guarded(err, [&] {
        auto media = std::make_unique<NativeMedia>();
        media->handle = {
            [](const Media* h) { return native_media(h).images.size(); },
            [](const Media* h, sz i) -> const SglangModelMediaInfoV1* {
                const auto& imgs = native_media(h).images;
                return i < imgs.size() ? &imgs[i]->info : nullptr;
            },
            release_media,
        };
        media->instance = static_cast<Runtime*>(inst), media->images.reserve(count);
        sz rows = 0;
        for (const auto& part : std::span(parts, count)) {
            if (cancel != nullptr && cancel(ctx) != 0)
                return set_err(err, SGLANG_MODEL_CANCELLED, "DeepSeek image input cancelled");
            auto img = prepare_image(part);
            rows += img->rows;
            if (rows > max_positions)
                throw std::invalid_argument("DeepSeek images exceed the model context");
            media->images.push_back(std::move(img));
        }
        if (cancel != nullptr && cancel(ctx) != 0)
            return set_err(err, SGLANG_MODEL_CANCELLED, "DeepSeek image input cancelled");
        return *out = &media.release()->handle, kOk;
    });
}
int media_spans(void* inst, const Media* h, SglangModelTokensV1 tokens,
                SglangModelDepMediaSpanSinkV1 sink, void* ctx, Err* err) {
    return guarded(err, [&] {
        const auto* media = checked_media(static_cast<Runtime*>(inst), h);
        if (media == nullptr)
            return kOk;
        if (sink == nullptr || tokens.data == nullptr || tokens.size == 0)
            throw std::invalid_argument("Missing DeepSeek expanded image prompt or span sink");
        return visit_images(*media, {tokens.data, tokens.size}, [&](const auto& img, i32 off) {
            SglangModelDepMediaSpanV1 span{.offset = off, .length = img->rows, .digest = {}};
            return std::ranges::copy(img->digest, span.digest), sink(ctx, &span);
        });
    });
}
template <class T> T numeric(std::string_view text) {
    T r{};
    const auto p = std::from_chars(text.data(), text.data() + text.size(), r);
    if (p.ec != std::errc{} || p.ptr != text.data() + text.size())
        throw std::invalid_argument("Invalid DeepSeek numeric option: " + std::string(text));
    return r;
}
constexpr std::string_view kKeys[]{
    "--checkpoint",
    "--device",
    "--tp",
    "--dp",
    "--ep",
    "--mtp-steps",
    "--mtp-k",
    "--dep-mtp-steps",
    "--gpu-memory-utilization",
    "--sampling-defaults",
    "--reasoning-parser",
    "--tool-call-parser",
};
void apply_setting(std::string_view k, Settings& s, std::string_view v) {
    const auto chk = [](bool ok, const char* m) {
        if (!ok)
            throw std::invalid_argument(m);
    };
    if (k == "--checkpoint")
        chk(!v.empty(), "Empty DeepSeek checkpoint path"), s.checkpoint = v;
    else if (k == "--device")
        chk((s.device = numeric<int>(v)) >= 0, "Expected a nonnegative CUDA device ordinal");
    else if (k == "--tp" || k == "--dp" || k == "--ep")
        chk(numeric<int>(v) == (k == "--tp" ? 1 : dep_ranks),
            "DeepSeek-V4.1-Flash requires TP1, DP4 and EP4");
    else if (k == "--mtp-steps" || k == "--mtp-k" || k == "--dep-mtp-steps")
        s.draft_steps = numeric<int>(v),
        chk(s.draft_steps == 0 || s.draft_steps == 5, "DeepSeek DSpark steps must be 0 or 5");
    else if (k == "--gpu-memory-utilization")
        s.utilization = numeric<double>(v),
        chk(s.utilization > 0 && s.utilization <= 1 && std::isfinite(s.utilization),
            "Expected --gpu-memory-utilization in (0, 1]");
    else if (k == "--sampling-defaults")
        chk(v == "model" || v == "openai", "Expected --sampling-defaults model or openai"),
            s.model_sampling = v == "model";
    else if (v != "deepseek_v41")
        throw std::invalid_argument("Expected deepseek_v41 for " + std::string(k));
}
Settings read_settings(const SglangPluginArgsV1& args) {
    Settings s;
    for (int i = 1; i < args.argc; ++i) {
        const std::string_view k(args.argv[i]);
        if (!std::ranges::contains(kKeys, k))
            continue;
        if (++i == args.argc)
            throw std::invalid_argument("Missing value for " + std::string(k));
        apply_setting(k, s, args.argv[i]);
    }
    return s;
}
const SglangGpuRuntimeV2& gpu_api(SglangCapabilityV1 cap) {
    const auto* api = static_cast<const SglangGpuRuntimeV2*>(cap.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->arena == nullptr ||
        api->comm == nullptr || api->comm->struct_size < sizeof(*api->comm) ||
        api->comm->place == nullptr || api->comm->create == nullptr ||
        api->comm->destroy == nullptr || api->comm->dep_exchange == nullptr ||
        api->control == nullptr)
        throw std::invalid_argument("Incompatible DeepSeek GPU runtime capability");
    return *api;
}
std::array<int, dep_ranks> placement(const SglangGpuCommV2& comm, void* ctx, int primary) {
    std::array<int, dep_ranks> devs{};
    Err err{};
    if (comm.place(ctx, SGLANG_GPU_COMM_DEP, primary, dep_ranks, devs.data(), &err) != 0)
        throw std::runtime_error(err.message);
    return enable_mega_moe_peers(devs), devs;
}
std::string read_gen_defaults(const std::filesystem::path& checkpoint) {
    const auto path = checkpoint / "generation_config.json";
    if (!std::filesystem::exists(path))
        return "{}";
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
const SglangTokenizerV2& tokenizer_api(SglangCapabilityV1 tok) {
    const auto* api = static_cast<const SglangTokenizerV2*>(tok.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->open == nullptr ||
        api->close == nullptr || api->encode == nullptr || api->decode_piece == nullptr ||
        api->vocab_size == nullptr || api->constraint_compile == nullptr ||
        api->constraint_mask == nullptr || api->constraint_advance == nullptr ||
        api->constraint_release == nullptr || api->preprocess_media == nullptr)
        throw std::invalid_argument("Incompatible DeepSeek tokenizer capability");
    return *api;
}
std::unique_ptr<SglangTokenizerHandleV2, void (*)(SglangTokenizerHandleV2*)>
open_tokenizer(const SglangTokenizerV2& api, void* ctx, const std::filesystem::path& path) {
    SglangTokenizerHandleV2* h = nullptr;
    Err err{};
    const auto& native = path.native();
    if (api.open(ctx, bytes(native), SGLANG_TOKENIZER_PROFILE_DEEPSEEK_V41, &h, &err) !=
            SGLANG_TOKENIZER_OK ||
        h == nullptr)
        throw std::runtime_error(err.message[0] != '\0' ? err.message
                                                        : "Cannot open DeepSeek tokenizer");
    return {h, api.close};
}
struct TokenBridge {
    TokSink sink = nullptr;
    void* out = nullptr;
    int last_rc = 0;
    int emit(SglangTokenSpanV2 toks) {
        return last_rc = sink(out, {toks.data, toks.size});
    }
};
int forward_tokens(void* ctx, SglangTokenSpanV2 toks) {
    return static_cast<TokenBridge*>(ctx)->emit(toks);
}
struct MediaBridge {
    SglangModelPreparedMediaSinkV1 sink = nullptr;
    void* out = nullptr;
    int last_rc = 0;
    int emit(const SglangMediaPartV2* part) {
        const SglangModelMediaPartV1 out_part{
            part->kind, part->temporal_pairs, part->patch_height, part->patch_width, nullptr,
            0,          part->patches,        part->patch_count,
        };
        return last_rc = sink(out, &out_part);
    }
};
int forward_media(void* ctx, const SglangMediaPartV2* part) {
    return static_cast<MediaBridge*>(ctx)->emit(part);
}
int map_tok_rc(i32 rc, Err* err) noexcept {
    if (rc == SGLANG_TOKENIZER_OK)
        return kOk;
    if (rc == SGLANG_TOKENIZER_CANCELLED)
        return deliver(1, err);
    if (rc == SGLANG_TOKENIZER_LENGTH)
        return SGLANG_MODEL_LENGTH;
    if (rc == SGLANG_TOKENIZER_INVALID)
        return kInv;
    return kErr;
}
int rt_prepare_rgb(void* p, const SglangModelRgbV1* in, SglangModelPreparedMediaSinkV1 sink,
                   void* out, Err* err) {
    if (in == nullptr)
        return set_err(err, kInv, "Expected a bounded RGB8 image for DeepSeek-V4.1");
    return guarded(err, [&] {
        const auto& rt = crt_of(p);
        const SglangMediaRgbV2 rgb{
            in->kind,        in->height,
            in->width,       in->pixels,
            in->pixel_bytes, in->source_frame_count,
            in->source_fps,  {in->source_indices.data, in->source_indices.size},
        };
        MediaBridge bridge{sink, out};
        return map_tok_rc(
            rt.tok_api.preprocess_media(rt.tok_handle.get(), &rgb, forward_media, &bridge, err),
            err);
    });
}
int rt_compile(void* p, i32 kind, Str src, Cons** out, Err* err) {
    return guarded(err, [&] {
        const auto& rt = crt_of(p);
        i32 k = SGLANG_CONSTRAINT_EBNF;
        if (kind == SGLANG_MODEL_EBNF)
            k = SGLANG_CONSTRAINT_EBNF;
        else if (kind == SGLANG_MODEL_REGEX)
            k = SGLANG_CONSTRAINT_REGEX;
        else if (kind == SGLANG_MODEL_JSON_SCHEMA)
            k = SGLANG_CONSTRAINT_JSON_SCHEMA;
        else
            throw std::invalid_argument("Invalid DeepSeek output constraint kind");
        SglangConstraintHandleV2* h = nullptr;
        SglangConstraintInfoV2 info{};
        const i32 rc = rt.tok_api.constraint_compile(rt.tok_handle.get(), k, src, &h, &info, err);
        if (rc != SGLANG_TOKENIZER_OK)
            return map_tok_rc(rc, err);
        auto c = std::make_shared<const DeepSeekConstraint>(&rt.tok_api, h, info);
        *out = &(new NativeConstraint{{}, std::move(c)})->handle;
        return kOk;
    });
}
int device_info(void* ctx, i32 rank, SglangModelDeviceV1* out, Err* err) {
    return guard_ok(err, [&] {
        if (rank < 0 || rank >= dep_ranks)
            throw std::invalid_argument("Invalid DeepSeek model device rank");
        auto& rt = rt_of(ctx);
        const std::scoped_lock lock(rt.session_mutex);
        const int ord = rt.devices[rank];
        const DeviceGuard g(ord);
        cudaDeviceProp props{};
        check_cuda(cudaGetDeviceProperties(&props, ord));
        sz fb = 0;
        sz cap = 0;
        check_cuda(cudaMemGetInfo(&fb, &cap));
        const sz budget = memory_budget(cap, rt.settings.utilization);
        sz cache = 0;
        sz avail = budget - std::min(cap - fb, budget);
        for (const auto* s : rt.sessions)
            cache += sz{SGLANG_MODEL_DEP_PAGE_BYTES} * static_cast<sz>(s->page_capacity()),
                avail += s->workspace_available(rank);
        *out = {ord, {}, cap, budget, cache, avail, 0};
        std::memcpy(out->uuid, props.uuid.bytes, sizeof(out->uuid));
    });
}
int create_planned(void* ctx, SglangModelDepOptionsV1* opt, Sess** out, Err* err) {
    *out = nullptr;
    return guard_ok(err, [&] {
        auto& rt = rt_of(ctx);
        const std::scoped_lock lock(rt.session_mutex);
        auto s = std::make_unique<Sess>(&rt, Session(rt, *opt));
        rt.sessions.push_back(&s->session);
        opt->page_capacity = s->session.page_capacity(), *out = s.release();
    });
}
int rt_encode(void* p, Str s, sz l, i32 sp, TokSink k, void* o, Err* e) {
    return guarded(e, [&] {
        const auto& rt = crt_of(p);
        TokenBridge bridge{k, o};
        const uint32_t flags = sp != 0 ? SGLANG_TOKENIZE_SPLIT_SPECIAL : SGLANG_TOKENIZE_NONE;
        return map_tok_rc(rt.tok_api.encode(rt.tok_handle.get(), flags, s, l, nullptr, 0,
                                            forward_tokens, &bridge, e),
                          e);
    });
}
int rt_admit_rank(Sess* s, i32 r, i32 l, const Req* q, i32 h, i32 rp, Err* e) {
    return guard_ok(e, [&] { s->session.admit(r, l, *q, h, rp); });
}
int rt_cancel_rank(Sess* s, i32 r, i32 l, Err* e) {
    return guard_ok(e, [&] { s->session.cancel(r, l); });
}
int rt_admit_media_rank(Sess* s, i32 r, i32 l, const Req* q, i32 h, i32 rp,
                        const SglangModelDepMediaReplayV1* m, Err* e) {
    return guard_ok(e, [&] { s->session.admit(r, l, *q, h, rp, m); });
}
SglangModelV1 make_serving_api() noexcept {
    SglangModelV1 t{};
    t.struct_size = sizeof(SglangModelV1),
    t.profile = [](void* p) -> const SglangModelProfileV1* { return &rt_of(p).profile; },
    t.generation_config =
        [](void* p, ByteSink s, void* o, Err* e) {
            return guarded(e,
                           [&] { return deliver(s(o, bytes(rt_of(p).generation_defaults)), e); });
        },
    t.encode = rt_encode,
    t.piece =
        [](void* p, i32 tk, i32 sk, Str* o, Err* e) {
            return guarded(e, [&] {
                const auto& rt = crt_of(p);
                return map_tok_rc(rt.tok_api.decode_piece(rt.tok_handle.get(), tk, sk, o, e), e);
            });
        },
    t.matching_pieces =
        [](void* p, Str in, TokSink s, void* o, Err* e) {
            return guarded(e, [&] {
                const auto& rt = crt_of(p);
                TokenBridge bridge{s, o};
                return map_tok_rc(rt.tok_api.encode(rt.tok_handle.get(),
                                                    SGLANG_TOKENIZE_MATCHING_PIECES, in,
                                                    std::numeric_limits<sz>::max(), nullptr, 0,
                                                    forward_tokens, &bridge, e),
                                  e);
            });
        },
    t.normalize_chat = normalize_chat, t.is_chat_template_option = is_chat_template_option,
    t.select_chat_tools = select_chat_tools, t.render_chat = render_chat,
    t.prepare_output = prepare_output, t.parser_create = parser_create, t.parser_push = parser_push,
    t.parser_finish = parser_finish, t.parser_calls = parser_calls,
    t.parser_release = parser_release, t.separate_reasoning = separate_reasoning,
    t.parse_tool_calls = parse_tool_calls, t.compile_constraint = rt_compile,
    t.constraint_minimum_tokens =
        [](const Cons* c) { return static_cast<i32>(native_constraint(c)->minimum_tokens()); },
    t.constraint_budget_error =
        [](const Cons* c) { return bytes(native_constraint(c)->budget_error()); },
    t.constraint_release = [](Cons* c) { delete reinterpret_cast<NativeConstraint*>(c); },
    t.prepare_rgb = rt_prepare_rgb, t.expand_media = expand_media, t.encode_media = encode_media,
    t.media_count = [](const Media* m) { return m != nullptr ? m->count(m) : sz{}; },
    t.media_info = [](const Media* m, sz i) { return m != nullptr ? m->info(m, i) : nullptr; },
    t.media_release =
        [](Media* m) {
            if (m != nullptr)
                m->release(m);
        },
    t.instance_identity = [](const void* p) noexcept { return p; },
    t.text_chat_reasoning = text_chat_reasoning,
    t.render_chat_with_retention = render_chat_with_retention,
    t.render_chat_with_literals = render_chat_with_literals,
    t.encode_excluding = [](void* p, Str txt, sz lim, const SglangModelLiteralV1* lit, sz cnt,
                            TokSink sink, void* out, Err* err) {
        return guarded(err, [&] {
            const auto& rt = crt_of(p);
            std::vector<SglangTokenLiteralV2> ranges;
            ranges.reserve(cnt);
            for (const auto& r : std::span(lit, cnt))
                ranges.push_back({r.begin, r.end});
            TokenBridge bridge{sink, out};
            return map_tok_rc(rt.tok_api.encode(rt.tok_handle.get(), SGLANG_TOKENIZE_NONE, txt, lim,
                                                ranges.data(), ranges.size(), forward_tokens,
                                                &bridge, err),
                              err);
        });
    };
    return t;
}
SglangModelDepBatchV1 make_batch_api() noexcept {
    SglangModelDepBatchV1 t{};
    auto& b = t.base;
    b.struct_size = sizeof(SglangModelDepBatchV1), b.device = device_info,
    b.backend =
        [](void* ctx, SglangModelBackendV1* out, Err* err) {
            const auto& rt = rt_of(ctx);
            *out = {}, out->device = rt.devices.front(), out->tp_size = 1, out->dp_size = dep_ranks,
            out->pp_size = 1, out->gpu_memory_utilization = rt.settings.utilization,
            out->tensor_core_prefill = 1, out->grouped_target_attention = 1,
            out->startup_monotonic_ns = rt.startup;
            return set_err(err, kOk, {});
        },
    b.cache_identity =
        [](void* c, ByteSink s, void* o, Err* e) {
            return deliver(s(o, bytes(rt_of(c).checkpoint.identity())), e);
        },
    b.session_release =
        [](Sess* s) {
            if (s == nullptr)
                return;
            const std::scoped_lock lock(s->runtime->session_mutex);
            std::erase(s->runtime->sessions, &s->session), delete s;
        },
    b.request_device_allocation_bytes =
        [](const Sess* s, sz* o, Err* e) {
            return *o = s->session.device_bytes(), set_err(e, kOk, {});
        },
    b.release_retired_allocations =
        [](Sess* s, Err* e) { return guard_ok(e, [&] { s->session.quiesce(); }); },
    b.available = [](const Sess* s) { return static_cast<int>(s->session.available()); },
    b.instance_identity = [](const void* p) noexcept { return p; },
    t.session_create_dep =
        [](void* ctx, const SglangModelDepOptionsV1* opt, Sess** out, Err* err) {
            if (opt->page_capacity <= 0)
                return *out = nullptr, set_err(err, kInv, "Expected a positive DEP page count");
            auto planned = *opt;
            return create_planned(ctx, &planned, out, err);
        },
    t.admit_rank = rt_admit_rank, t.cancel_rank = rt_cancel_rank,
    t.advance_wave =
        [](Sess* s, uint64_t id, const SglangModelDepRankPlanV1* pl, sz cnt,
           SglangModelDepStepSinkV1 sk, void* o, Err* e) {
            return guarded(e, [&] { return s->session.advance(id, {pl, cnt}, sk, o, e); });
        },
    t.capabilities = SGLANG_MODEL_DEP_DECODE_GRAPHS, t.media_spans = media_spans,
    t.session_create_dep_planned = create_planned, t.admit_media_rank = rt_admit_media_rank;
    return t;
}
constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_GPU_RUNTIME_CAPABILITY, "^1.0.0"},
    {SGLANG_TOKENIZER_CAPABILITY, "^1.0.0"},
};
constexpr char usage[] = "DeepSeek-V4.1-Flash: [--checkpoint PATH] [--device ORDINAL]"
                         " [--tp 1] [--dp 4] [--ep 4] [--dep-mtp-steps 0|5]\n";
int plugin_create(const SglangHostV1* host, const SglangPluginArgsV1* args, void** out, Err* err) {
    *out = nullptr;
    return guarded(err, [&] {
        const auto t = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
        auto settings = read_settings(*args);
        std::array<SglangCapabilityV1, 2> caps{};
        for (sz i = 0; i < caps.size(); ++i)
            if (host->resolve(host->context, dependencies[i].name, &caps[i], err) !=
                SGLANG_RESOLVE_FOUND)
                return kErr;
        *out = new Runtime(std::move(settings), {caps[0], caps[1]}, static_cast<uint64_t>(t));
        return kOk;
    });
}
int plugin_destroy(void* p, Err* e) {
    return delete static_cast<Runtime*>(p), set_err(e, kOk, {});
}
int plugin_query(void* p, const char* name, SglangCapabilityV1* out, Err* err) {
    static const SglangModelV1 serving = make_serving_api();
    static const SglangModelDepBatchV1 batch = make_batch_api();
    const std::string_view key(name);
    if (key == SGLANG_MODEL_CAPABILITY)
        *out = {&serving, p};
    else if (key == SGLANG_MODEL_BATCH_CAPABILITY)
        *out = {&batch.base, p};
    else
        return set_err(err, kInv, "Unknown DeepSeek model capability");
    return kOk;
}
int plugin_validate(const SglangPluginArgsV1* a, Err* e) {
    return guard_ok(e, [&] { static_cast<void>(read_settings(*a)); });
}
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-deepseek-v41",
    "1.1.0",
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    &plugin_create,
    &plugin_destroy,
    &plugin_query,
    &plugin_validate,
    usage,
};
}
std::vector<RequestImage> request_images(const void* inst, const Media* h,
                                         std::span<const i32> tokens) {
    std::vector<RequestImage> images;
    if (const auto* media = checked_media(inst, h); media != nullptr) {
        images.reserve(media->images.size());
        visit_images(*media, tokens, [&](const auto& img, i32 off) {
            return images.push_back({img, off, {}}), kOk;
        });
    }
    return images;
}
DeepSeekConstraint::DeepSeekConstraint(const SglangTokenizerV2* api,
                                       SglangConstraintHandleV2* handle,
                                       SglangConstraintInfoV2 info)
    : api_(api), handle_(handle), info_(info),
      budget_error_(info.budget_error.data != nullptr
                        ? std::string(info.budget_error.data, info.budget_error.size)
                        : std::string{}) {
}
DeepSeekConstraint::~DeepSeekConstraint() {
    if (api_ != nullptr && handle_ != nullptr)
        api_->constraint_release(handle_);
}
int DeepSeekConstraint::minimum_tokens() const {
    return info_.minimum_tokens;
}
const char* DeepSeekConstraint::budget_error() const {
    return budget_error_.c_str();
}
void DeepSeekConstraint::candidates(i32 state, int remaining, std::vector<i32>& out) const {
    out.clear();
    const auto sink = [](void* ctx, const SglangConstraintNodeV2* node) -> int {
        auto& dst = *static_cast<std::vector<i32>*>(ctx);
        dst.assign(node->allowed_tokens, node->allowed_tokens + node->allowed_count);
        return 0;
    };
    Err err{};
    if (api_->constraint_mask(handle_, state, remaining, 0, sink, &out, &err) !=
        SGLANG_TOKENIZER_OK)
        throw std::logic_error(err.message[0] != '\0' ? err.message
                                                      : "Failed to evaluate DeepSeek constraint");
}
bool DeepSeekConstraint::commit(i32& state, i32 token, int remaining) const {
    i32 next_state = -1;
    i32 finished = 0;
    Err err{};
    if (api_->constraint_advance(handle_, state, token, remaining, &next_state, &finished, &err) !=
        SGLANG_TOKENIZER_OK)
        throw std::logic_error(
            err.message[0] != '\0' ? err.message : "Selected token violates the output constraint");
    state = next_state;
    return finished != 0;
}
std::shared_ptr<const DeepSeekConstraint> native_constraint(const Cons* h) noexcept {
    return reinterpret_cast<const NativeConstraint*>(h)->value;
}
sz memory_budget(sz capacity, double utilization) noexcept {
    return static_cast<sz>(static_cast<double>(capacity) * utilization);
}
Runtime::Runtime(Settings cfg, RuntimeCapabilities caps, uint64_t startup_time)
    : settings(std::move(cfg)), gpu(gpu_api(caps.gpu_runtime)),
      gpu_context(caps.gpu_runtime.context), gpu_runtime(caps.gpu_runtime),
      tok_api(tokenizer_api(caps.tokenizer)),
      tok_handle(
          open_tokenizer(tok_api, caps.tokenizer.context, settings.checkpoint / "tokenizer.json")),
      devices(placement(*gpu.comm, gpu_context, settings.device)),
      checkpoint(settings.checkpoint, devices, settings.draft_steps != 0, gpu_runtime,
                 settings.utilization),
      checkpoint_path(settings.checkpoint.native()),
      generation_defaults(read_gen_defaults(settings.checkpoint)), startup(startup_time) {
    profile = {}, profile.checkpoint = bytes(checkpoint_path),
    profile.served_name = bytes("DeepSeek-V4.1-Flash"), profile.model_type = bytes("deepseek_v41"),
    profile.architecture = bytes("DeepseekV41ForCausalLM"),
    profile.reasoning_parser = bytes("deepseek_v41"),
    profile.tool_call_parser = bytes("deepseek_v41"), profile.load_format = bytes("safetensors"),
    profile.weight_version = bytes(checkpoint.identity()), profile.accelerator = bytes("cuda"),
    profile.vocab_size = vocabulary, profile.base_vocab_size = vocabulary,
    profile.context_limit = max_positions, profile.eos_tokens = {&eos_id, 1},
    profile.vision_start = -1, profile.vision_end = -1, profile.image_pad = image_token_id,
    profile.video_pad = -1, profile.has_image_understanding = 1, profile.supports_inline_system = 1,
    profile.reasoning_enabled = 1, profile.tool_calls_enabled = 1,
    profile.use_model_sampling_defaults = static_cast<i32>(settings.model_sampling);
}
Runtime::~Runtime() = default;
TokenizerBinding Runtime::tokenizer() const noexcept {
    return {&tok_api, tok_handle.get()};
}
int exception_status(Err* error) noexcept {
    try {
        throw;
    } catch (const std::invalid_argument& f) {
        return set_err(error, kInv, f.what());
    } catch (const std::exception& f) {
        return set_err(error, kErr, f.what());
    } catch (...) {
        return set_err(error, kErr, "Unknown DeepSeek model failure");
    }
}
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::deepseek_v41::plugin;
}
