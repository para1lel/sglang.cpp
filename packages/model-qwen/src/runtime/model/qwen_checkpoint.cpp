#include "sglang/runtime/model/qwen_checkpoint.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {

using Path = std::filesystem::path;

[[noreturn]] void invalid(const Path& path, const std::string& reason) {
    throw std::runtime_error(path.string() + ": " + reason);
}

const json::Object& require_object(const json::Object& parent, const char* name, const Path& path) {
    const auto* value = json::get(parent, name);
    const auto* object = value != nullptr ? value->object() : nullptr;
    if (object == nullptr)
        invalid(path, std::string("expected a JSON object at ") + name);
    return *object;
}

bool matches_config(const json::Value& a, const json::Value& e) {
    if (const auto* ea = e.array()) {
        const auto* aa = a.array();
        return aa != nullptr &&
               std::equal(aa->begin(), aa->end(), ea->begin(), ea->end(), matches_config);
    }
    if (const auto s = e.string())
        return a.string() == s;
    if (const auto b = e.boolean())
        return a.boolean() == b;
    const auto n = e.number();
    return n && a.number() == n;
}

void check_fields(const json::Object& actual,
                  std::initializer_list<std::pair<const char*, json::Value>> expected,
                  const Path& path, const std::string& prefix, const char* model = "text") {
    for (const auto& [name, val] : expected) {
        const auto* v = json::get(actual, name);
        if (v == nullptr || !matches_config(*v, val))
            invalid(path, prefix + name + " differs from the pinned " + model + " model");
    }
}
}

const QwenTextModel& validate_qwen_text_config(const json::Object& config, const Path& path) {
    const auto& m = qwen_text_model;
    check_fields(config,
                 {
                     {"architectures", json::Array{std::string(QwenTextModel::architecture)}},
                     {"model_type", std::string(QwenTextModel::model_type)},
                     {"tie_word_embeddings", false},
                 },
                 path, "");
    const auto& text = require_object(config, "text_config", path);
    json::Array layers;
    layers.reserve(m.layer_count);
    for (int i = 0; i < m.layer_count; ++i)
        layers.emplace_back(m.is_full_attention(i) ? "full_attention" : "linear_attention");
    check_fields(text,
                 {
                     {"model_type", std::string(QwenTextModel::text_model_type)},
                     {"dtype", "bfloat16"},
                     {"hidden_act", "silu"},
                     {"hidden_size", m.hidden_size},
                     {"intermediate_size", m.intermediate_size},
                     {"vocab_size", m.vocab_size},
                     {"tie_word_embeddings", false},
                     {"num_hidden_layers", m.layer_count},
                     {"full_attention_interval", m.full_attention_interval},
                     {"layer_types", std::move(layers)},
                     {"rms_norm_eps", 1e-6},
                     {"num_attention_heads", QwenTextModel::query_heads},
                     {"num_key_value_heads", QwenTextModel::kv_heads},
                     {"head_dim", QwenTextModel::attention_head_dim},
                     {"attention_bias", false},
                     {"attention_dropout", 0.0},
                     {"attn_output_gate", true},
                     {"linear_conv_kernel_dim", QwenTextModel::gdn_conv_kernel_dim},
                     {"linear_key_head_dim", QwenTextModel::gdn_head_dim},
                     {"linear_value_head_dim", QwenTextModel::gdn_head_dim},
                     {"linear_num_key_heads", QwenTextModel::gdn_key_heads},
                     {"linear_num_value_heads", QwenTextModel::gdn_value_heads},
                     {"output_gate_type", "swish"},
                     {"mamba_ssm_dtype", "float32"},
                     {"max_position_embeddings", QwenTextModel::max_position_embeddings},
                     {"partial_rotary_factor", 0.25},
                 },
                 path, "text_config.");
    check_fields(require_object(text, "rope_parameters", path),
                 {
                     {"rope_type", "default"},
                     {"rope_theta", 10000000},
                     {"partial_rotary_factor", 0.25},
                     {"mrope_interleaved", true},
                     {"mrope_section", json::Array{11, 11, 10}},
                 },
                 path, "text_config.rope_parameters.");
    check_fields(require_object(config, "quantization_config", path),
                 {
                     {"quant_method", "fp8"},
                     {"fmt", "e4m3"},
                     {"activation_scheme", "dynamic"},
                     {
                         "weight_block_size",
                         json::Array{
                             QwenTextModel::fp8_weight_block_size,
                             QwenTextModel::fp8_weight_block_size,
                         },
                     },
                 },
                 path, "quantization_config.");
    return m;
}

void validate_qwen_vision_config(const json::Object& config, const Path& path,
                                 const QwenTextModel& m) {
    check_fields(require_object(config, "vision_config", path),
                 {
                     {"model_type", std::string(QwenTextModel::model_type)},
                     {"depth", 27},
                     {"hidden_size", 1152},
                     {"intermediate_size", 4304},
                     {"out_hidden_size", m.hidden_size},
                     {"num_heads", 16},
                     {"num_position_embeddings", 2304},
                     {"in_channels", 3},
                     {"patch_size", 16},
                     {"temporal_patch_size", 2},
                     {"spatial_merge_size", 2},
                     {"hidden_act", "gelu_pytorch_tanh"},
                     {"deepstack_visual_indexes", json::Array{}},
                 },
                 path, "vision_config.", "vision");
}
}
