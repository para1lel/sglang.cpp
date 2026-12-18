#include "sglang/model_deepseek_v41/runtime.h"
#include "sglang/json.h"
#include "sglang/model_deepseek_v41/detail/engram_host.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include "sglang/model_deepseek_v41/detail/target_cleanup.h"
#include "sglang/model_deepseek_v41/protocol.h"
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
#include <sstream>
#include <stdexcept>
#include <utility>
struct SglangModelSessionV2 {
    sglang::deepseek_v41::Runtime* runtime;
    sglang::deepseek_v41::Session session;
    SglangModelSessionV2* next = nullptr;
};
struct SglangModelMediaV2 {
    uint64_t magic = UINT64_C(0x44535634314D4544);
    const sglang::deepseek_v41::Runtime* instance = nullptr;
    std::vector<std::shared_ptr<const sglang::deepseek_v41::ImageInput>> images;
    std::vector<SglangModelMediaInfoV2> infos;
};
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using i32 = int32_t;
using Sess = SglangModelSessionV2;
using Err = SglangErrorV1;
using Str = SglangStringV1;
using Req = SglangModelRequestV2;
using Media = SglangModelMediaV2;
using Cons = SglangConstraintHandleV2;
constexpr int32_t kOk = SGLANG_MODEL_V2_OK, kInv = SGLANG_MODEL_V2_INVALID,
                  kErr = SGLANG_MODEL_V2_ERROR;
constexpr uint64_t kConstraintMagic = UINT64_C(0x4453563431434E53);
constexpr uint64_t kMediaMagic = UINT64_C(0x44535634314D4544);
auto& rt_of(void* p) noexcept {
    return *static_cast<Runtime*>(p);
}
const auto& crt_of(const void* p) noexcept {
    return *static_cast<const Runtime*>(p);
}
Str bytes(std::string_view v) noexcept {
    return {v.data(), v.size()};
}
int32_t set_err(Err* e, int32_t r, std::string_view m) noexcept {
    if (e != nullptr) {
        const sz n = std::min(m.size(), sizeof(e->message) - 1);
        if (n != 0)
            std::memcpy(e->message, m.data(), n);
        e->message[n] = '\0';
    }
    return r;
}
int32_t deliver(int r, Err* e) noexcept {
    return r == 0 ? kOk : set_err(e, kErr, "DeepSeek output consumer failed");
}
template <class F> int32_t guarded(Err* err, F&& fn) noexcept {
    try {
        return std::forward<F>(fn)();
    } catch (...) {
        return exception_status(err);
    }
}
template <class F> int32_t guard_ok(Err* err, F&& fn) noexcept {
    return guarded(err, [&] { return std::forward<F>(fn)(), kOk; });
}
struct NativeConstraint {
    uint64_t magic = kConstraintMagic;
    const Runtime* instance = nullptr;
    std::shared_ptr<const DeepSeekConstraint> value;
};
const Media* checked_media(const void* instance, const Media* h) {
    if (h == nullptr)
        return nullptr;
    if (h->magic != kMediaMagic || h->instance != instance)
        throw std::invalid_argument("DeepSeek image receipt belongs to another model");
    return h;
}
std::shared_ptr<const ImageInput> prepare_image(const SglangMediaPartV2& p) {
    constexpr int max_ext = image_max_span_tokens * image_downsample_ratio;
    constexpr sz patch_elems = sz{3} * image_patch_edge * image_patch_edge;
    if (p.kind != SGLANG_MEDIA_KIND_IMAGE || p.temporal_pairs != 1 ||
        p.video_timestamp_count != 0 || p.patch_height <= 0 || p.patch_height > max_ext ||
        p.patch_width <= 0 || p.patch_width > max_ext)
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
        SGLANG_MEDIA_KIND_IMAGE, 1, p.patch_height, p.patch_width, nullptr, 0,
        bytes(img->digest_text),
    };
    return img;
}
template <typename Visit>
int visit_images(const Media& media, std::span<const i32> tokens, Visit visit) {
    if (tokens.size() > max_positions)
        throw std::invalid_argument("DeepSeek image prompt exceeds the model context");
    auto cur = tokens.begin();
    for (const auto& img : media.images) {
        cur = std::find(cur, tokens.end(), image_token_id);
        if (tokens.end() - cur < img->rows ||
            !std::all_of(cur, cur + img->rows, [](i32 t) { return t == image_token_id; }))
            throw std::invalid_argument("DeepSeek image receipt does not match expanded prompt");
        if (const int r = visit(img, static_cast<i32>(cur - tokens.begin())); r != 0)
            return r;
        cur += img->rows;
    }
    if (std::find(cur, tokens.end(), image_token_id) != tokens.end())
        throw std::invalid_argument("DeepSeek expanded prompt contains an unbound image span");
    return 0;
}
int32_t rt_media_encode(void* inst, const SglangMediaPartV2* parts, sz count, int (*cancel)(void*),
                        void* ctx, Media** out, SglangModelMediaViewV2* view_out, Err* err) {
    if (out == nullptr)
        return set_err(err, kInv, "Missing DeepSeek image receipt output");
    *out = nullptr;
    if (view_out != nullptr)
        *view_out = {};
    if (count == 0)
        return kOk;
    if (inst == nullptr || parts == nullptr || count > max_positions / 4)
        return set_err(err, kInv, "Invalid DeepSeek image parts");
    return guarded(err, [&] {
        auto media = std::make_unique<Media>();
        media->instance = static_cast<Runtime*>(inst);
        media->images.reserve(count);
        media->infos.reserve(count);
        sz rows = 0;
        for (const auto& part : std::span(parts, count)) {
            if (cancel != nullptr && cancel(ctx) != 0)
                return set_err(err, SGLANG_MODEL_V2_CANCELLED, "DeepSeek image input cancelled");
            auto img = prepare_image(part);
            rows += img->rows;
            if (rows > max_positions)
                throw std::invalid_argument("DeepSeek images exceed the model context");
            media->infos.push_back(img->info);
            media->images.push_back(std::move(img));
        }
        if (cancel != nullptr && cancel(ctx) != 0)
            return set_err(err, SGLANG_MODEL_V2_CANCELLED, "DeepSeek image input cancelled");
        if (view_out != nullptr)
            *view_out = {media->infos.data(), media->infos.size()};
        *out = media.release();
        return kOk;
    });
}
void rt_media_release(Media* m) {
    if (m != nullptr) {
        m->images.clear();
        delete m;
    }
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
    else if (k == "--tp")
        s.tp_size = numeric<int>(v);
    else if (k == "--dp")
        s.dp_size = numeric<int>(v);
    else if (k == "--ep")
        s.ep_size = numeric<int>(v);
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
bool engram_host_offload_value(std::string_view value) {
    if (value == "true" || value == "1" || value == "on")
        return true;
    if (value == "false" || value == "0" || value == "off")
        return false;
    throw std::invalid_argument("Expected --engram-host-offload=true|false|1|0|on|off");
}
Settings read_settings(const SglangPluginArgsV1& args) {
    Settings s;
    for (int i = 1; i < args.argc; ++i) {
        const std::string_view arg(args.argv[i]);
        const auto eq = arg.find('=');
        const auto k = arg.substr(0, eq);
        const bool positive = k == "--engram-host-offload";
        if (positive || k == "--no-engram-host-offload") {
            const bool attached = eq != std::string_view::npos;
            if (!attached &&
                (i + 1 == args.argc || std::string_view(args.argv[i + 1]).starts_with("--"))) {
                s.engram_host_offload = positive;
                continue;
            }
            if (!positive)
                throw std::invalid_argument("--no-engram-host-offload takes no value");
            s.engram_host_offload =
                engram_host_offload_value(attached ? arg.substr(eq + 1) : args.argv[++i]);
            continue;
        }
        if (!std::ranges::contains(kKeys, k))
            continue;
        std::string_view val;
        if (eq != std::string_view::npos) {
            val = arg.substr(eq + 1);
        } else {
            if (++i == args.argc)
                throw std::invalid_argument("Missing value for " + std::string(k));
            val = args.argv[i];
        }
        apply_setting(k, s, val);
    }
    const bool tp2 = s.tp_size == 2 && s.dp_size == 1 && s.ep_size == 1;
    const bool tep2 = s.tp_size == 2 && s.dp_size == 1 && s.ep_size == 2;
    const bool tp4 = s.tp_size == 4 && s.dp_size == 1 && s.ep_size == 1;
    const bool tep4 = s.tp_size == 4 && s.dp_size == 1 && s.ep_size == 4;
    const bool dep4 = s.tp_size == 1 && s.dp_size == 4 && s.ep_size == 4;
    const bool dep8 = s.tp_size == 1 && s.dp_size == 8 && s.ep_size == 8;
    if (!tp2 && !tep2 && !tp4 && !tep4 && !dep4 && !dep8)
        throw std::invalid_argument(
            "DeepSeek-V4.1-Flash requires (tp=2,dp=1,ep=1), (tp=2,dp=1,ep=2), "
            "(tp=4,dp=1,ep=1), (tp=4,dp=1,ep=4), (tp=1,dp=4,ep=4), or (tp=1,dp=8,ep=8)");
    return s;
}
const SglangGpuRuntimeV2& gpu_api(SglangCapabilityV1 cap) {
    const auto* api = static_cast<const SglangGpuRuntimeV2*>(cap.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->arena == nullptr ||
        api->comm == nullptr || api->comm->struct_size < sizeof(*api->comm) ||
        api->comm->place == nullptr || api->comm->create == nullptr ||
        api->comm->destroy == nullptr || api->comm->allreduce_bf16 == nullptr ||
        api->comm->allgather == nullptr || api->comm->dep_exchange == nullptr ||
        api->control == nullptr)
        throw std::invalid_argument("Incompatible DeepSeek GPU runtime capability");
    return *api;
}
std::vector<int> placement(const SglangGpuCommV2& comm, void* ctx, const Settings& cfg) {
    static_assert(max_ranks == SGLANG_MODEL_DEP_RANKS_V2);
    const int32_t world = cfg.tp_size * cfg.dp_size;
    std::vector<int> devs(static_cast<sz>(world));
    Err err{};
    const int32_t kind = cfg.tp_size > 1 ? SGLANG_GPU_COMM_TP : SGLANG_GPU_COMM_DEP;
    if (comm.place(ctx, kind, cfg.device, world, devs.data(), &err) != 0)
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
struct MediaBridge {
    SglangModelMediaPrepSinkV2 sink = nullptr;
    void* out = nullptr;
    int emit(const SglangMediaPartV2* part) {
        return sink(out, part, {}, nullptr);
    }
};
int forward_media(void* ctx, const SglangMediaPartV2* part) {
    return static_cast<MediaBridge*>(ctx)->emit(part);
}
int32_t map_tok_rc(i32 rc, Err* err) noexcept {
    if (rc == SGLANG_TOKENIZER_OK)
        return kOk;
    if (rc == SGLANG_TOKENIZER_CANCELLED)
        return deliver(1, err);
    if (rc == SGLANG_TOKENIZER_LENGTH)
        return SGLANG_MODEL_V2_LENGTH;
    if (rc == SGLANG_TOKENIZER_INVALID)
        return kInv;
    return kErr;
}
int32_t rt_media_prepare(void* inst, i32 op, const SglangModelMediaPrepV2* req,
                         SglangModelMediaPrepSinkV2 sink, void* ctx, Err* err) {
    if (req == nullptr || sink == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek media prepare request");
    if (op == SGLANG_MODEL_MEDIA_OP_PREPARE_RGB) {
        if (req->rgb == nullptr)
            return set_err(err, kInv, "Expected a bounded RGB8 image for DeepSeek-V4.1");
        return guarded(err, [&] {
            const auto& rt = crt_of(inst);
            MediaBridge bridge{sink, ctx};
            return map_tok_rc(rt.tok_api.preprocess_media(rt.tok_handle.get(), req->rgb,
                                                          forward_media, &bridge, err),
                              err);
        });
    }
    if (op == SGLANG_MODEL_MEDIA_OP_EXPAND)
        return expand_media(inst, req->tokens, req->parts, req->part_count, sink, ctx, err);
    if (op == SGLANG_MODEL_MEDIA_OP_DEP_SPANS) {
        return guarded(err, [&] {
            const auto* media = checked_media(static_cast<Runtime*>(inst), req->media);
            if (media == nullptr)
                return kOk;
            if (req->tokens.data == nullptr || req->tokens.size == 0)
                throw std::invalid_argument("Missing DeepSeek expanded image prompt");
            return deliver(visit_images(*media, {req->tokens.data, req->tokens.size},
                                        [&](const auto& img, i32 off) {
                                            SglangModelDepMediaSpanV2 span{off, img->rows, {}};
                                            std::ranges::copy(img->digest, span.digest);
                                            return sink(ctx, nullptr, {}, &span);
                                        }),
                           err);
        });
    }
    return set_err(err, kInv, "Invalid DeepSeek media prepare operation");
}
int32_t rt_compile_constraint(void* p, const SglangModelChatOpV2& req, SglangModelChatResultV2* out,
                              Err* err) {
    if (out == nullptr)
        return set_err(err, kInv, "Missing DeepSeek constraint compile result");
    *out = {};
    return guarded(err, [&] {
        const auto& rt = crt_of(p);
        if (req.mode != SGLANG_CONSTRAINT_EBNF && req.mode != SGLANG_CONSTRAINT_REGEX &&
            req.mode != SGLANG_CONSTRAINT_JSON_SCHEMA)
            throw std::invalid_argument("Invalid DeepSeek output constraint kind");
        SglangConstraintHandleV2* h = nullptr;
        SglangConstraintInfoV2 info{};
        const i32 rc = rt.tok_api.constraint_compile(rt.tok_handle.get(), req.mode, req.primary, &h,
                                                     &info, err);
        if (rc != SGLANG_TOKENIZER_OK)
            return map_tok_rc(rc, err);
        auto c = std::make_shared<const DeepSeekConstraint>(&rt.tok_api, h, info);
        auto* nc = new NativeConstraint{kConstraintMagic, &rt, std::move(c)};
        out->constraint = reinterpret_cast<Cons*>(nc);
        out->constraint_info = nc->value->info();
        return kOk;
    });
}
int32_t rt_chat_op(void* ctx, i32 op, const SglangModelChatOpV2* req, SglangModelChatSinkV2 sink,
                   void* sink_ctx, SglangModelChatResultV2* out, Err* err) {
    if (req == nullptr)
        return set_err(err, kInv, "Missing DeepSeek chat operation request");
    switch (op) {
    case SGLANG_MODEL_CHAT_OP_NORMALIZE:
        return normalize_chat(ctx, req->primary, sink, sink_ctx, err);
    case SGLANG_MODEL_CHAT_OP_IS_TEMPLATE_OPTION:
        if (out == nullptr)
            return set_err(err, kInv, "Missing DeepSeek template option result");
        *out = {};
        out->flag = is_chat_template_option(ctx, req->primary);
        return kOk;
    case SGLANG_MODEL_CHAT_OP_SELECT_TOOLS:
        return select_chat_tools(ctx, req->primary, sink, sink_ctx, out, err);
    case SGLANG_MODEL_CHAT_OP_RENDER:
        return render_chat(ctx, req, sink, sink_ctx, out, err);
    case SGLANG_MODEL_CHAT_OP_PREPARE_OUTPUT:
        return prepare_output(ctx, req, sink, sink_ctx, out, err);
    case SGLANG_MODEL_CHAT_OP_SEPARATE_REASONING:
        return separate_reasoning(ctx, req->primary, req->secondary, sink, sink_ctx, err);
    case SGLANG_MODEL_CHAT_OP_PARSE_TOOL_CALLS:
        return parse_tool_calls(ctx, req, sink, sink_ctx, err);
    case SGLANG_MODEL_CHAT_OP_COMPILE_CONSTRAINT:
        return rt_compile_constraint(ctx, *req, out, err);
    default:
        return set_err(err, kInv, "Unknown DeepSeek chat operation");
    }
}
void rt_constraint_release(void* ctx, Cons* h) {
    if (ctx != nullptr)
        static_cast<void>(rt_of(ctx));
    delete reinterpret_cast<NativeConstraint*>(h);
}
void append_kv_str(std::string& out, bool& first, const char* k, std::string_view v) {
    if (!first)
        out += ',';
    first = false;
    json::append_quoted(out, k);
    out += ':';
    json::append_quoted(out, v);
}
std::string format_profile_json(const Runtime& rt) {
    std::string out = "{";
    bool first = true;
    append_kv_str(out, first, "checkpoint", rt.checkpoint_path);
    append_kv_str(out, first, "served_name", "DeepSeek-V4.1-Flash");
    append_kv_str(out, first, "model_type", "deepseek_v41");
    append_kv_str(out, first, "architecture", "DeepseekV41ForCausalLM");
    append_kv_str(out, first, "reasoning_parser", "deepseek_v41");
    append_kv_str(out, first, "tool_call_parser", "deepseek_v41");
    append_kv_str(out, first, "load_format", "safetensors");
    append_kv_str(out, first, "weight_version", rt.checkpoint.identity());
    append_kv_str(out, first, "accelerator", "cuda");
    out += '}';
    return out;
}
std::string format_backend_json(const Runtime& rt) {
    std::ostringstream o;
    const auto offload = rt.checkpoint.engram_offload();
    std::string quoted;
    json::append_quoted(quoted, rt.checkpoint.identity());
    o << R"({"device":)" << rt.devices.front() << R"(,"tp_size":)" << rt.settings.tp_size
      << R"(,"dp_size":)" << rt.settings.dp_size << R"(,"ep_size":)" << rt.settings.ep_size
      << R"(,"pp_size":1,"gpu_memory_utilization":)" << rt.settings.utilization
      << R"(,"has_int8_draft_head":false,"has_certified_vocab":false)"
      << R"(,"tensor_core_prefill":true,"grouped_target_attention":true)"
      << R"(,"paired_prefill":false,"paired_prefill_threshold":0)"
      << R"(,"draft_online_attention":false,"draft_wmma_seed_fc":false)"
      << R"(,"draft_seed_min_prompt_tokens":0,"draft_seed_min_rows":0)"
      << R"(,"draft_seed_max_rows":0,"startup_monotonic_ns":)" << rt.startup
      << R"(,"cache_identity":)" << quoted;
    quoted.clear();
    json::append_quoted(quoted, offload.backing);
    o << std::boolalpha << R"(,"engram_offload":{"enabled":)" << offload.enabled << R"(,"backing":)"
      << quoted << R"(,"numa_node":)" << offload.numa_node << R"(,"numa_copies":)"
      << offload.numa_copies << R"(,"numa_nodes":[)";
    for (int i = 0; i < offload.numa_copies; ++i)
        o << (i != 0 ? "," : "") << offload.numa_nodes[i];
    o << R"(],"host_bytes":)" << offload.host_bytes << R"(,"huge_pages":)" << offload.huge_pages;
    quoted.clear();
    json::append_quoted(quoted, offload.huge_page_evidence);
    o << R"(,"huge_page_evidence":)" << quoted << R"(,"vmm_alignment_bytes":)"
      << offload.vmm_alignment_bytes << R"(,"prefetch_overlap":)" << offload.enabled
      << R"(,"background_ctas":)" << (offload.enabled ? engram_background_ctas : 0) << "}}";
    return o.str();
}
std::string format_devices_json(Runtime& rt) {
    const std::scoped_lock lock(rt.session_mutex);
    std::ostringstream o;
    o << '[';
    for (sz r = 0; r < rt.devices.size(); ++r) {
        const int ord = rt.devices[r];
        const DeviceGuard g(ord);
        sz fb = 0;
        sz cap = 0;
        check_cuda(cudaMemGetInfo(&fb, &cap));
        const sz budget = memory_budget(cap, rt.settings.utilization);
        sz cache = 0;
        sz avail = budget - std::min(cap - fb, budget);
        for (const auto* s : rt.sessions)
            cache += sz{SGLANG_MODEL_DEP_PAGE_BYTES_V2} * static_cast<sz>(s->page_capacity()),
                avail += s->workspace_available(r);
        if (r != 0)
            o << ',';
        o << R"({"device":)" << ord << R"(,"capacity_bytes":)" << cap << R"(,"budget_bytes":)"
          << budget << R"(,"cache_bytes":)" << cache << R"(,"available_bytes":)" << avail
          << R"(,"cache_available_bytes":0})";
    }
    o << ']';
    return o.str();
}
int32_t rt_query_json(void* ctx, const Sess* session, const char* topic, SglangByteSinkV2 sink,
                      void* sink_ctx, Err* err) {
    if (ctx == nullptr || topic == nullptr || sink == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek query_json arguments");
    return guarded(err, [&] {
        const std::string_view t(topic);
        if (t == "profile")
            return deliver(sink(sink_ctx, bytes(format_profile_json(crt_of(ctx)))), err);
        if (t == "generation_config")
            return deliver(sink(sink_ctx, bytes(crt_of(ctx).generation_defaults)), err);
        if (t == "backend")
            return deliver(sink(sink_ctx, bytes(format_backend_json(crt_of(ctx)))), err);
        if (t == "devices")
            return deliver(sink(sink_ctx, bytes(format_devices_json(rt_of(ctx)))), err);
        if (t == "tp_ar_counters") {
            auto& rt = rt_of(ctx);
            if (rt.settings.tp_size > 1) {
                SglangGpuCommGroupV2* grp =
                    session != nullptr ? session->session.comm_group() : nullptr;
                if (grp == nullptr) {
                    const std::scoped_lock lock(rt.session_mutex);
                    if (!rt.sessions.empty())
                        grp = rt.sessions.front()->comm_group();
                }
                if (grp != nullptr) {
                    std::string raw;
                    const auto collect = +[](void* c, Str data) noexcept -> int {
                        try {
                            static_cast<std::string*>(c)->append(data.data, data.size);
                            return 0;
                        } catch (...) {
                            return -1;
                        }
                    };
                    if (rt.gpu.control(rt.gpu_context, grp, SGLANG_GPU_CTRL_COUNTERS_JSON, nullptr,
                                       0, collect, &raw, nullptr, err) != 0)
                        return kErr;
                    if (!raw.empty() && raw.front() == '{')
                        raw.insert(1, R"("present":true,)");
                    return deliver(sink(sink_ctx, bytes(raw)), err);
                }
            }
            return deliver(sink(sink_ctx, bytes(R"({"present":false})")), err);
        }
        if (t == "prefix_cache_stats" || t == "step_stats")
            return deliver(sink(sink_ctx, bytes("{}")), err);
        return set_err(err, kInv, "Unknown DeepSeek query_json topic");
    });
}
int32_t rt_tokenize(void* p, Str text, sz max_tokens, uint32_t flags,
                    const SglangTokenLiteralV2* literals, sz literal_count, SglangTokenSinkV2 sink,
                    void* sink_ctx, Err* err) {
    return guarded(err, [&] {
        const auto& rt = crt_of(p);
        const sz lim = max_tokens == 0 && (flags & SGLANG_TOKENIZE_MATCHING_PIECES) != 0U
                           ? std::numeric_limits<sz>::max()
                           : max_tokens;
        return map_tok_rc(rt.tok_api.encode(rt.tok_handle.get(), flags, text, lim, literals,
                                            literal_count, sink, sink_ctx, err),
                          err);
    });
}
int32_t rt_detokenize_piece(void* p, i32 tk, i32 sk, Str* out, Err* err) {
    return guarded(err, [&] {
        const auto& rt = crt_of(p);
        return map_tok_rc(rt.tok_api.decode_piece(rt.tok_handle.get(), tk, sk, out, err), err);
    });
}
bool release_session(Sess* s) noexcept {
    try {
        s->session.quiesce();
    } catch (...) {
        return false;
    }
    delete s;
    return true;
}
void drain_retired(Runtime& rt) {
    auto** link = &rt.retired_sessions;
    while (auto* s = *link) {
        auto* next = s->next;
        if (release_session(s))
            *link = next;
        else
            link = &s->next;
    }
    if (!detail::drain_retired_targets() || rt.retired_sessions != nullptr)
        throw std::runtime_error("DeepSeek session or target cleanup failed");
}
int32_t rt_session_create(void* ctx, SglangModelSessionOptionsV2* opt, Sess** out, Err* err) {
    if (ctx == nullptr || opt == nullptr || out == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek session_create arguments");
    *out = nullptr;
    return guard_ok(err, [&] {
        auto& rt = rt_of(ctx);
        const std::scoped_lock lock(rt.session_mutex);
        drain_retired(rt);
        auto s = std::make_unique<Sess>(&rt, Session(rt, *opt));
        rt.sessions.push_back(&s->session);
        opt->dep_page_capacity = s->session.page_capacity();
        *out = s.release();
    });
}
void rt_session_destroy(Sess* s) {
    if (s == nullptr)
        return;
    auto& rt = *s->runtime;
    const std::scoped_lock lock(rt.session_mutex);
    std::erase(rt.sessions, &s->session);
    if (!release_session(s)) {
        s->next = rt.retired_sessions;
        rt.retired_sessions = s;
    }
}
int32_t rt_session_control(Sess* s, i32 op, int64_t* value_inout, Err* err) {
    if (s == nullptr)
        return set_err(err, kInv, "Missing DeepSeek session");
    if (op == SGLANG_MODEL_SESS_OP_RESET_PREFIX_CACHE)
        return set_err(err, kOk, {});
    if (op == SGLANG_MODEL_SESS_OP_RELEASE_RETIRED)
        return guard_ok(err, [&] { s->session.quiesce(); });
    if (op == SGLANG_MODEL_SESS_OP_DEVICE_BYTES) {
        if (value_inout == nullptr)
            return set_err(err, kInv, "Missing DeepSeek device bytes output");
        *value_inout = static_cast<int64_t>(s->session.device_bytes());
        return set_err(err, kOk, {});
    }
    if (op == SGLANG_MODEL_SESS_OP_AVAILABLE) {
        if (value_inout == nullptr)
            return set_err(err, kInv, "Missing DeepSeek availability output");
        *value_inout = s->session.available() ? 1 : 0;
        return set_err(err, kOk, {});
    }
    return set_err(err, kInv, "Unknown DeepSeek session control operation");
}
int32_t rt_admit(Sess* s, i32 rank, i32 lane, const Req* req, const SglangModelDepAdmitV2* dep,
                 i32* cached_out, Err* err) {
    if (s == nullptr || req == nullptr || dep == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek admit arguments");
    return guard_ok(err, [&] {
        s->session.admit(rank, lane, *req, *dep);
        if (cached_out != nullptr)
            *cached_out = dep->hit;
    });
}
int32_t rt_cancel(Sess* s, i32 rank, i32 lane, Err* err) {
    if (s == nullptr)
        return set_err(err, kInv, "Missing DeepSeek session");
    return guard_ok(err, [&] { s->session.cancel(rank, lane); });
}
int32_t rt_advance(Sess* s, uint64_t step_id, const SglangModelAdvancePlanV2* plan,
                   SglangModelStepSinkV2 sink, void* sink_ctx, Err* err) {
    if (s == nullptr || plan == nullptr || sink == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek advance arguments");
    return guarded(err, [&] {
        return s->session.advance(step_id, {plan->dep_ranks, plan->dep_rank_count}, sink, sink_ctx,
                                  err);
    });
}
const SglangModelScalarProfileV2* rt_profile(void* p) {
    return &rt_of(p).profile;
}
int32_t rt_kv_staging_acquire(Sess* s, i32 rank, uint32_t page_count, SglangModelKvStagingV2* out,
                              Err* err) {
    if (s == nullptr || out == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek KV staging acquire arguments");
    return s->session.kv_staging_acquire({rank, page_count}, out, err);
}
void rt_kv_staging_release(Sess* s, uint64_t handle) {
    if (s != nullptr)
        s->session.kv_staging_release(handle);
}
int32_t rt_kv_pages_export_async(Sess* s, i32 rank, const uint32_t* page_ids, uint32_t page_count,
                                 uint64_t staging_handle, Err* err) {
    if (s == nullptr || page_ids == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek KV export arguments");
    return s->session.kv_pages_export_async({rank, page_ids, page_count, staging_handle}, err);
}
int32_t rt_kv_pages_import_async(Sess* s, i32 rank, const uint32_t* page_ids, uint32_t page_count,
                                 uint64_t staging_handle, Err* err) {
    if (s == nullptr || page_ids == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek KV import arguments");
    return s->session.kv_pages_import_async({rank, page_ids, page_count, staging_handle}, err);
}
int32_t rt_kv_transfer_wait(Sess* s, uint64_t staging_handle, int64_t timeout_ns, i32* ready_out,
                            Err* err) {
    if (s == nullptr || ready_out == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek KV transfer wait arguments");
    return s->session.kv_transfer_wait({staging_handle, timeout_ns}, ready_out, err);
}
constexpr SglangModelV2 kModelApi{
    sizeof(SglangModelV2),
    rt_profile,
    rt_query_json,
    rt_tokenize,
    rt_detokenize_piece,
    rt_chat_op,
    rt_constraint_release,
    parser_create,
    parser_push,
    parser_release,
    rt_media_prepare,
    rt_media_encode,
    rt_media_release,
    rt_session_create,
    rt_session_destroy,
    rt_session_control,
    rt_admit,
    rt_cancel,
    rt_advance,
    rt_kv_staging_acquire,
    rt_kv_staging_release,
    rt_kv_pages_export_async,
    rt_kv_pages_import_async,
    rt_kv_transfer_wait,
};
constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY_V2, SGLANG_MODEL_VERSION_V2},
};
constexpr SglangDepV2 dependencies[]{
    {SGLANG_GPU_RUNTIME_CAPABILITY, "^1.0.0", SGLANG_DEP_REQUIRED},
    {SGLANG_OPS_DEEPSEEK_V41_CAPABILITY, "^1.0.0", SGLANG_DEP_REQUIRED},
    {SGLANG_TOKENIZER_CAPABILITY, "^1.0.0", SGLANG_DEP_REQUIRED},
};
struct OpsBindGuard {
    const SglangHostV2& host;
    bool active = true;
    explicit OpsBindGuard(const SglangHostV2& h) : host(h) {
    }
    ~OpsBindGuard() {
        if (!active)
            return;
        const bool drained = detail::drain_retired_targets();
        if (detail::retry_engram_host_releases() && drained)
            unbind_ops_deepseek_v41();
        else if (host.report_fatal != nullptr)
            host.report_fatal(host.ctx, "DeepSeek resource cleanup failed during startup unwind");
    }
    OpsBindGuard(const OpsBindGuard&) = delete;
    OpsBindGuard& operator=(const OpsBindGuard&) = delete;
    OpsBindGuard(OpsBindGuard&&) = delete;
    OpsBindGuard& operator=(OpsBindGuard&&) = delete;
};
constexpr char usage[] = "DeepSeek-V4.1-Flash: [--checkpoint PATH] [--device ORDINAL]"
                         " [--tp 1|2|4] [--dp 1|4|8] [--ep 1|2|4|8] [--dep-mtp-steps 0|5]"
                         " [--engram-host-offload [BOOL] | --engram-host-offload=BOOL"
                         " | --no-engram-host-offload]"
                         " (BOOL: true|false|1|0|on|off, default on)\n";
int plugin_start(const SglangHostV2* host, const SglangPluginArgsV1* args, void** out, Err* err) {
    if (host == nullptr || args == nullptr || out == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek plugin start arguments");
    *out = nullptr;
    return guarded(err, [&] {
        const auto t = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
        auto settings = read_settings(*args);
        std::array<SglangCapabilityV1, 3> caps{};
        for (sz i = 0; i < caps.size(); ++i)
            if (host->resolve(host->ctx, dependencies[i].name, &caps[i], err) !=
                SGLANG_RESOLVE_FOUND)
                return kErr;
        bind_ops_deepseek_v41(static_cast<const SglangOpsDeepSeekV41V1*>(caps[1].api));
        OpsBindGuard ops_guard{*host};
        *out = new Runtime(std::move(settings), {caps[0], caps[2]}, static_cast<uint64_t>(t));
        ops_guard.active = false;
        return kOk;
    });
}
int plugin_activate(void* p, Err* e) {
    if (p == nullptr)
        return set_err(e, kInv, "Missing DeepSeek runtime");
    rt_of(p).active = true;
    return set_err(e, kOk, {});
}
int plugin_quiesce(void* p, Err* e) {
    if (p == nullptr)
        return set_err(e, kOk, {});
    return guard_ok(e, [&] {
        auto& rt = rt_of(p);
        rt.active = false;
        const std::scoped_lock lock(rt.session_mutex);
        drain_retired(rt);
        for (auto* s : rt.sessions)
            s->quiesce();
    });
}
int plugin_stop(void* p, Err* e) {
    const auto rc = guard_ok(e, [&] {
        if (p == nullptr)
            return;
        auto& rt = rt_of(p);
        const std::scoped_lock lock(rt.session_mutex);
        drain_retired(rt);
        if (!rt.sessions.empty())
            throw std::runtime_error("DeepSeek sessions still in use at stop");
    });
    if (rc == kOk)
        delete static_cast<Runtime*>(p);
    const bool released = detail::retry_engram_host_releases();
    if (rc != kOk)
        return rc;
    if (!released)
        return set_err(e, kErr, "DeepSeek Engram host table cleanup failed");
    unbind_ops_deepseek_v41();
    return set_err(e, kOk, {});
}
int plugin_ready(void* p) {
    return p != nullptr && rt_of(p).active ? 1 : 0;
}
int plugin_get_capability(void* p, const char* name, SglangCapabilityV1* out, Err* err) {
    if (p == nullptr || name == nullptr || out == nullptr)
        return set_err(err, kInv, "Invalid DeepSeek capability request");
    if (std::string_view(name) != SGLANG_MODEL_CAPABILITY_V2)
        return set_err(err, kInv, "Unknown DeepSeek model capability");
    *out = {&kModelApi, p};
    return kOk;
}
int plugin_validate(const SglangPluginArgsV1* a, Err* e) {
    return guard_ok(e, [&] {
        if (a != nullptr)
            static_cast<void>(read_settings(*a));
    });
}
constexpr SglangPluginV2 plugin{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "model-deepseek-v41",
    SGLANG_MODEL_VERSION_V2,
    SGLANG_PLUGIN_FLAG_PIN_CUDA,
    dependencies,
    std::size(dependencies),
    capabilities,
    std::size(capabilities),
    usage,
    &plugin_validate,
    &plugin_start,
    &plugin_activate,
    &plugin_quiesce,
    &plugin_stop,
    &plugin_ready,
    &plugin_get_capability,
};
}
std::vector<RequestImage> request_images(const void* inst, const Media* h,
                                         std::span<const i32> tokens) {
    std::vector<RequestImage> images;
    if (const auto* media = checked_media(inst, h); media != nullptr) {
        images.reserve(media->images.size());
        visit_images(*media, tokens,
                     [&](const auto& img, i32 off) { return images.push_back({img, off, {}}), 0; });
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
SglangConstraintInfoV2 DeepSeekConstraint::info() const noexcept {
    auto out = info_;
    out.budget_error = bytes(budget_error_);
    return out;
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
std::shared_ptr<const DeepSeekConstraint> native_constraint(const void* inst, const Cons* h) {
    if (h == nullptr)
        return nullptr;
    const auto* nc = reinterpret_cast<const NativeConstraint*>(h);
    if (nc->magic != kConstraintMagic || nc->instance != inst)
        throw std::invalid_argument("DeepSeek constraint belongs to another model");
    return nc->value;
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
      devices(placement(*gpu.comm, gpu_context, settings)),
      checkpoint(settings.checkpoint, devices, settings.draft_steps != 0, gpu_runtime,
                 settings.utilization, {settings.tp_size, settings.dp_size, settings.ep_size},
                 settings.engram_host_offload),
      checkpoint_path(settings.checkpoint.native()),
      generation_defaults(read_gen_defaults(settings.checkpoint)), startup(startup_time) {
    profile = {};
    profile.model_kind = SGLANG_MODEL_KIND_DEP4;
    profile.vocab_size = vocabulary;
    profile.base_vocab_size = vocabulary;
    profile.context_limit = max_positions;
    profile.eos_tokens = {&eos_id, 1};
    profile.vision_start = -1;
    profile.vision_end = -1;
    profile.image_pad = image_token_id;
    profile.video_pad = -1;
    profile.feature_flags = SGLANG_MODEL_FEAT_IMAGE | SGLANG_MODEL_FEAT_INLINE_SYSTEM |
                            SGLANG_MODEL_FEAT_REASONING | SGLANG_MODEL_FEAT_TOOL_CALLS |
                            SGLANG_MODEL_FEAT_TEXT_CHAT_REASONING |
                            SGLANG_MODEL_FEAT_DECODE_GRAPHS |
                            (settings.model_sampling ? SGLANG_MODEL_FEAT_MODEL_SAMPLING : 0);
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
extern "C" const SglangPluginV2* sglang_plugin_v2() {
    return &sglang::deepseek_v41::plugin;
}
