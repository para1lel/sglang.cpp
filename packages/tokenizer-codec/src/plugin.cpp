#include "sglang/abi/tokenizer.h"

#include "sglang/json.h"
#include "sglang/tokenizer_codec/constraint.h"
#include "sglang/tokenizer_codec/media_preprocess.h"
#include "sglang/tokenizer_codec/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

struct SglangTokenizerHandleV2 {
    std::unique_ptr<sglang::tokenizer_codec::Tokenizer> tokenizer;
};

struct SglangConstraintHandleV2 {
    std::shared_ptr<const sglang::tokenizer_codec::TokenConstraint> constraint;
};

namespace sglang::tokenizer_codec {
namespace {

constexpr json::ParseOptions kPythonJson{
    .ordered = true,
    .last_key_wins = true,
    .wide_integers = true,
    .float_range = json::FloatRange::allow_underflow_and_overflow,
};

struct PluginInstance {
    bool active = false;
    std::atomic_uint64_t opened{0};
};

std::string_view view(SglangStringV1 s) noexcept {
    return s.size == 0 ? std::string_view{} : std::string_view(s.data, s.size);
}

SglangStringV1 bytes(std::string_view s) noexcept {
    return {s.data(), s.size()};
}

int32_t set_error(SglangErrorV1* err, int32_t code, std::string_view msg) noexcept {
    if (err != nullptr) {
        const auto n = std::min(msg.size(), sizeof(err->message) - 1);
        if (n != 0)
            std::memcpy(err->message, msg.data(), n);
        err->message[n] = '\0';
    }
    return code;
}

int32_t from_exception(SglangErrorV1* err) noexcept {
    try {
        throw;
    } catch (const std::length_error& e) {
        return set_error(err, SGLANG_TOKENIZER_LENGTH, e.what());
    } catch (const std::invalid_argument& e) {
        return set_error(err, SGLANG_TOKENIZER_INVALID, e.what());
    } catch (const json::ParseError& e) {
        return set_error(err, SGLANG_TOKENIZER_INVALID, e.what());
    } catch (const std::exception& e) {
        return set_error(err, SGLANG_TOKENIZER_ERROR, e.what());
    } catch (...) {
        return set_error(err, SGLANG_TOKENIZER_ERROR, "Unknown tokenizer error");
    }
}

template <typename Fn> int32_t guard(SglangErrorV1* err, Fn&& fn) noexcept {
    try {
        return std::forward<Fn>(fn)();
    } catch (...) {
        return from_exception(err);
    }
}

int32_t delivered(int rc, SglangErrorV1* err) noexcept {
    return rc == 0 ? SGLANG_TOKENIZER_OK
                   : set_error(err, SGLANG_TOKENIZER_CANCELLED, "Tokenizer output rejected");
}

SglangTokenSpanV2 token_span(const std::vector<TokenId>& ids) noexcept {
    static_assert(std::is_same_v<std::make_signed_t<TokenId>, int32_t>);
    return {reinterpret_cast<const int32_t*>(ids.data()), ids.size()};
}

int32_t api_open(void* ctx, SglangStringV1 path, int32_t profile, SglangTokenizerHandleV2** out,
                 SglangErrorV1* err) {
    if (out == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Missing tokenizer handle output");
    *out = nullptr;
    if (ctx != nullptr)
        static_cast<PluginInstance*>(ctx)->opened.fetch_add(1, std::memory_order_relaxed);
    return guard(err, [&] {
        TokenizerProfile prof = TokenizerProfile::qwen;
        if (profile == SGLANG_TOKENIZER_PROFILE_DEEPSEEK_V41)
            prof = TokenizerProfile::deepseek_v41;
        else if (profile != SGLANG_TOKENIZER_PROFILE_DEFAULT &&
                 profile != SGLANG_TOKENIZER_PROFILE_QWEN)
            throw std::invalid_argument("Unknown tokenizer profile");
        auto h = std::make_unique<SglangTokenizerHandleV2>();
        h->tokenizer = std::make_unique<Tokenizer>(std::filesystem::path(view(path)), prof);
        *out = h.release();
        return SGLANG_TOKENIZER_OK;
    });
}

void api_close(SglangTokenizerHandleV2* handle) {
    if (handle != nullptr) {
        handle->tokenizer.reset();
        delete handle;
    }
}

int32_t api_encode(SglangTokenizerHandleV2* handle, uint32_t flags, SglangStringV1 text,
                   size_t max_tokens, const SglangTokenLiteralV2* literals, size_t literal_count,
                   SglangTokenSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    if (handle == nullptr || sink == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Invalid tokenizer encode arguments");
    return guard(err, [&] {
        const auto& tok = *handle->tokenizer;
        if ((flags & SGLANG_TOKENIZE_MATCHING_PIECES) != 0U) {
            std::vector<TokenId> ids;
            tok.matching_pieces(view(text), ids);
            return delivered(sink(sink_ctx, token_span(ids)), err);
        }
        if (literal_count != 0) {
            if (literals == nullptr)
                throw std::invalid_argument("Missing token literal ranges");
            std::vector<std::pair<std::size_t, std::size_t>> ranges;
            ranges.reserve(literal_count);
            for (const auto& r : std::span(literals, literal_count))
                ranges.emplace_back(r.begin, r.end);
            const auto ids = tok.encode_excluding(view(text), max_tokens, ranges);
            return delivered(sink(sink_ctx, token_span(ids)), err);
        }
        const bool split_sp = (flags & SGLANG_TOKENIZE_SPLIT_SPECIAL) != 0U;
        const auto ids = tok.encode(view(text), max_tokens, split_sp);
        return delivered(sink(sink_ctx, token_span(ids)), err);
    });
}

int32_t api_decode_piece(const SglangTokenizerHandleV2* handle, int32_t token_id,
                         int32_t skip_special, SglangStringV1* out, SglangErrorV1* err) {
    if (handle == nullptr || out == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Invalid tokenizer decode_piece arguments");
    return guard(err, [&] {
        *out = token_id < 0 ? SglangStringV1{nullptr, 0}
                            : bytes(handle->tokenizer->piece(static_cast<TokenId>(token_id),
                                                             skip_special != 0));
        return SGLANG_TOKENIZER_OK;
    });
}

int32_t api_vocab_size(const SglangTokenizerHandleV2* handle) {
    return handle == nullptr ? 0 : static_cast<int32_t>(handle->tokenizer->vocab_size());
}

int32_t api_constraint_compile(SglangTokenizerHandleV2* handle, int32_t kind, SglangStringV1 spec,
                               SglangConstraintHandleV2** out, SglangConstraintInfoV2* info,
                               SglangErrorV1* err) {
    if (handle == nullptr || out == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Invalid constraint compile arguments");
    *out = nullptr;
    return guard(err, [&] {
        const auto& tok = *handle->tokenizer;
        std::shared_ptr<const TokenConstraint> c;
        if (kind == SGLANG_CONSTRAINT_EBNF)
            c = TokenConstraint::compile(tok, view(spec));
        else if (kind == SGLANG_CONSTRAINT_REGEX)
            c = TokenConstraint::compile_regex(tok, view(spec));
        else if (kind == SGLANG_CONSTRAINT_JSON_SCHEMA)
            c = TokenConstraint::compile_json_schema(tok, json::parse(view(spec), kPythonJson));
        else if (kind == SGLANG_CONSTRAINT_QWEN_TOOLS)
            c = TokenConstraint::compile_qwen_tools(tok, view(spec));
        else
            throw std::invalid_argument("Invalid model constraint kind");
        if (info != nullptr) {
            *info = {
                c->minimum_tokens(),
                static_cast<int32_t>(c->is_triggered()),
                static_cast<int32_t>(c->uses_wide_mask()),
                static_cast<int32_t>(c->is_regex()),
                bytes(c->budget_error()),
            };
        }
        *out = new SglangConstraintHandleV2{std::move(c)};
        return SGLANG_TOKENIZER_OK;
    });
}

int32_t api_constraint_mask(const SglangConstraintHandleV2* constraint, int32_t state,
                            int32_t remaining, int32_t force_mask, SglangConstraintMaskSinkV2 sink,
                            void* sink_ctx, SglangErrorV1* err) {
    if (constraint == nullptr || sink == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Invalid constraint mask arguments");
    return guard(err, [&] {
        const auto res = constraint->constraint->candidates({state, remaining, force_mask != 0});
        const SglangConstraintNodeV2 node{
            res.mask.empty() ? nullptr : res.mask.data(),
            res.mask.size(),
            res.ids.data(),
            res.ids.size(),
            static_cast<int32_t>(res.allow_eos),
        };
        return delivered(sink(sink_ctx, &node), err);
    });
}

int32_t api_constraint_advance(const SglangConstraintHandleV2* constraint, int32_t state,
                               int32_t token_id, int32_t remaining, int32_t* next_state,
                               int32_t* finished, SglangErrorV1* err) {
    if (constraint == nullptr || next_state == nullptr || finished == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Invalid constraint advance arguments");
    return guard(err, [&] {
        const auto res = constraint->constraint->advance({state, token_id, remaining});
        *next_state = res.next_state;
        *finished = static_cast<int32_t>(res.finished);
        return SGLANG_TOKENIZER_OK;
    });
}

void api_constraint_release(SglangConstraintHandleV2* constraint) {
    if (constraint != nullptr) {
        constraint->constraint.reset();
        delete constraint;
    }
}

int32_t preprocess_deepseek(const SglangMediaRgbV2* in, SglangPreparedMediaSinkV2 sink,
                            void* sink_ctx, SglangErrorV1* err) {
    if (in->kind != SGLANG_MEDIA_KIND_IMAGE || in->source_frame_count != 0 || in->source_fps != 0 ||
        in->source_indices.size != 0)
        throw std::invalid_argument("Expected a bounded RGB8 image for DeepSeek-V4.1");
    const auto res =
        preprocess_deepseek_image({in->pixels, in->pixel_bytes, in->height, in->width, 1});
    const SglangMediaPartV2 part{
        SGLANG_MEDIA_KIND_IMAGE,
        1,
        res.patch_height,
        res.patch_width,
        nullptr,
        0,
        res.pixels.data(),
        res.pixels.size(),
    };
    return delivered(sink(sink_ctx, &part), err);
}

int32_t preprocess_qwen(const Tokenizer& tok, const SglangMediaRgbV2* in,
                        SglangPreparedMediaSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    DecodedRgb rgb{in->pixels, in->pixel_bytes, in->height, in->width, 1};
    MediaPatches patches;
    if (in->kind == SGLANG_MEDIA_KIND_IMAGE) {
        patches = preprocess_image(rgb);
    } else {
        if (in->kind != SGLANG_MEDIA_KIND_VIDEO ||
            in->source_indices.size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Invalid model media source");
        const std::span idx(in->source_indices.data, in->source_indices.size);
        rgb.frame_count = static_cast<int>(idx.size());
        patches = preprocess_video(
            rgb, {in->source_frame_count, in->source_fps, {idx.begin(), idx.end()}},
            VideoPreprocess::Checkpoint);
    }
    std::vector<std::vector<TokenId>> timestamps;
    std::vector<SglangTokenSpanV2> times;
    timestamps.reserve(patches.timestamps_seconds.size());
    times.reserve(patches.timestamps_seconds.size());
    for (const double sec : patches.timestamps_seconds) {
        char buf[128];
        const auto r = std::to_chars(buf, buf + sizeof(buf), sec, std::chars_format::fixed, 1);
        if (r.ec != std::errc{})
            throw std::invalid_argument("Invalid media timestamp");
        std::string s(1, '<');
        s.append(buf, r.ptr);
        s += " seconds>";
        timestamps.push_back(tok.encode(s));
        times.push_back(token_span(timestamps.back()));
    }
    const SglangMediaPartV2 part{
        in->kind,     patches.grid_thw[0], patches.grid_thw[1],   patches.grid_thw[2],
        times.data(), times.size(),        patches.pixels.data(), patches.pixels.size(),
    };
    return delivered(sink(sink_ctx, &part), err);
}

int32_t api_preprocess_media(SglangTokenizerHandleV2* handle, const SglangMediaRgbV2* input,
                             SglangPreparedMediaSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    if (handle == nullptr || input == nullptr || sink == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Invalid media preprocessing arguments");
    return guard(err, [&] {
        const auto& tok = *handle->tokenizer;
        return tok.profile() == TokenizerProfile::deepseek_v41
                   ? preprocess_deepseek(input, sink, sink_ctx, err)
                   : preprocess_qwen(tok, input, sink, sink_ctx, err);
    });
}

constexpr SglangTokenizerV2 kTokenizerApi{
    sizeof(SglangTokenizerV2),
    api_open,
    api_close,
    api_encode,
    api_decode_piece,
    api_vocab_size,
    api_constraint_compile,
    api_constraint_mask,
    api_constraint_advance,
    api_constraint_release,
    api_preprocess_media,
};

int plugin_validate([[maybe_unused]] const SglangPluginArgsV1* args, SglangErrorV1* err) {
    return set_error(err, 0, {});
}

int plugin_start([[maybe_unused]] const SglangHostV2* host,
                 [[maybe_unused]] const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* err) {
    if (instance == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Missing plugin instance output");
    return guard(err, [&] {
        *instance = new PluginInstance{};
        return 0;
    });
}

int plugin_activate(void* instance, SglangErrorV1* err) {
    if (instance == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Missing plugin instance");
    static_cast<PluginInstance*>(instance)->active = true;
    return 0;
}

int plugin_quiesce(void* instance, SglangErrorV1* err) {
    if (instance == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Missing plugin instance");
    static_cast<PluginInstance*>(instance)->active = false;
    return 0;
}

int plugin_stop(void* instance, SglangErrorV1* err) {
    delete static_cast<PluginInstance*>(instance);
    return set_error(err, 0, {});
}

int plugin_ready(void* instance) {
    return instance != nullptr && static_cast<PluginInstance*>(instance)->active ? 1 : 0;
}

int plugin_get_capability(void* instance, const char* name, SglangCapabilityV1* out,
                          SglangErrorV1* err) {
    if (instance == nullptr || name == nullptr || out == nullptr)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Invalid capability request");
    if (std::strcmp(name, SGLANG_TOKENIZER_CAPABILITY) != 0)
        return set_error(err, SGLANG_TOKENIZER_INVALID, "Unknown tokenizer capability");
    *out = {&kTokenizerApi, instance};
    return 0;
}

constexpr SglangCapabilitySpecV1 kProvides[]{
    {SGLANG_TOKENIZER_CAPABILITY, SGLANG_TOKENIZER_VERSION},
};

constexpr SglangPluginV2 kPlugin{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "tokenizer-codec",
    "1.0.0",
    SGLANG_PLUGIN_FLAG_NONE,
    nullptr,
    0,
    kProvides,
    std::size(kProvides),
    nullptr,
    plugin_validate,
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
    return &sglang::tokenizer_codec::kPlugin;
}
