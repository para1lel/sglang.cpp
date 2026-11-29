#include "sglang/model_qwen_decoder/detail/runtime/model/qwen_layer_weights.h"

#include "sglang/decoder_internal.h"

#include "sglang/decoder_prefill.h"
#include "sglang/runtime/model/qwen_weight_shard.h"
#include "sglang/runtime/model/qwen_weight_upload.h"
#include "sglang/text/mtp/tc_vocab.h"

#include <string>
#include <utility>

namespace sglang {
namespace {

using namespace decoder;

WeightSlice rank_slice(const WeightSharding& shard, int extent) {
    const int count = extent / shard.world_size;
    return {shard.rank * count, count};
}

GdnLayer load_gdn(QwenWeightUpload& weights, const WeightSharding& shard,
                  const std::string& prefix) {
    const auto qk = rank_slice(shard, text_gdn_qk_width);
    const auto z = rank_slice(shard, text_gdn_value_width);
    const auto heads = rank_slice(shard, text_gdn_value_heads);
    const std::initializer_list<WeightSlice> qkv{
        qk,
        {text_gdn_qk_width + qk.first, qk.count},
        {(2 * text_gdn_qk_width) + z.first, z.count},
    };
    GdnLayer layer{};
    weights.packed_fp8(prefix, hidden_size,
                       {
                           {"in_proj_qkv", text_gdn_qkv_width, qkv, &layer.qkv},
                           {"in_proj_z", text_gdn_value_width, {z}, &layer.z},
                       });
    layer.b = weights.bf16_matrix_rows(prefix + "in_proj_b.weight", text_gdn_value_heads,
                                       hidden_size, heads.first, heads.count);
    layer.a = weights.bf16_matrix_rows(prefix + "in_proj_a.weight", text_gdn_value_heads,
                                       hidden_size, heads.first, heads.count);
    layer.recurrent = {
        weights.bf16_packed_rows(prefix + "conv1d.weight",
                                 {text_gdn_qkv_width, 1, text_gdn_history_taps + 1}, qkv),
        weights.bf16_packed_rows(prefix + "A_log", {text_gdn_value_heads}, {heads}),
        weights.bf16_packed_rows(prefix + "dt_bias", {text_gdn_value_heads}, {heads}),
        weights.bf16(prefix + "norm.weight", {text_gdn_head_dim}),
    };
    layer.output =
        weights.fp8_matrix_columns(prefix + "out_proj", hidden_size, text_gdn_value_width, z);
    return layer;
}

void load_layer(QwenWeightUpload& weights, const QwenTextModel& model, const WeightSharding& shard,
                Layer& layer, int index, const std::string& root) {
    const auto prefix = root + "layers." + std::to_string(index) + ".";
    layer.input_norm = weights.bf16(prefix + "input_layernorm.weight", {hidden_size});
    layer.attention_norm = weights.bf16(prefix + "post_attention_layernorm.weight", {hidden_size});
    if (model.is_full_attention(index)) {
        layer.gqa = load_qwen_gqa(weights, shard, prefix + "self_attn.");
    } else {
        layer.gdn = load_gdn(weights, shard, prefix + "linear_attn.");
    }
    std::tie(layer.mlp_gate, layer.mlp_up, layer.mlp_down) = load_qwen_mlp(weights, shard, prefix);
}

}

GqaLayer decoder::load_qwen_gqa(QwenWeightUpload& weights, const WeightSharding& shard,
                                const std::string& prefix) {
    const auto q_gate = rank_slice(shard, text_gqa_q_gate_width);
    const auto kv = rank_slice(shard, text_gqa_kv_width);
    GqaLayer layer{};
    weights.packed_fp8(prefix, hidden_size,
                       {
                           {"q_proj", text_gqa_q_gate_width, {q_gate}, &layer.q_gate},
                           {"k_proj", text_gqa_kv_width, {kv}, &layer.key},
                           {"v_proj", text_gqa_kv_width, {kv}, &layer.value},
                       });
    layer.query_norm = weights.bf16(prefix + "q_norm.weight", {mxfp8_head_dim});
    layer.key_norm = weights.bf16(prefix + "k_norm.weight", {mxfp8_head_dim});
    layer.output = weights.fp8_matrix_columns(prefix + "o_proj", hidden_size, text_gqa_q_width,
                                              rank_slice(shard, text_gqa_q_width));
    return layer;
}

std::tuple<Fp8Weight, Fp8Weight, Fp8Weight> decoder::load_qwen_mlp(QwenWeightUpload& weights,
                                                                   const WeightSharding& shard,
                                                                   const std::string& prefix) {
    const auto ffn = rank_slice(shard, intermediate_size);
    Fp8Weight gate;
    Fp8Weight up;
    weights.packed_fp8(prefix, hidden_size,
                       {
                           {"mlp.gate_proj", intermediate_size, {ffn}, &gate},
                           {"mlp.up_proj", intermediate_size, {ffn}, &up},
                       });
    return {
        gate, up,
        weights.fp8_matrix_columns(prefix + "mlp.down_proj", hidden_size, intermediate_size, ffn)};
}

Decoder::Model::Model(const std::filesystem::path& directory, int cuda_device,
                      const decoder::WeightSharding& sharding)
    : device(cuda_device), memory(std::make_shared<QwenAllocations>(cuda_device)) {
    sharding.validate();
    DeviceScope selected_device(device);
    auto selected_backend = read_cuda_backend_device(device);
    backend = selected_backend.policy;
    accelerator_name = std::move(selected_backend.name);
    execution =
        DecoderExecutionPolicy::for_backend(backend, {batch_prefill_tile_rows, prefill_chunk_rows});
    auto& checkpoint = memory->transfers().checkpoint;
    checkpoint = std::make_unique<Checkpoint>(directory);
    const auto& model = checkpoint->text_model();
    memory->open_stream();
    QwenWeightUpload weights(*checkpoint, *memory, memory->stream());
    const std::string root = "model.language_model.";
    const auto model_vocab = static_cast<std::uint64_t>(model.vocab_size);
    const auto model_hidden = static_cast<std::uint64_t>(model.hidden_size);
    embedding = weights.bf16(root + "embed_tokens.weight", {model_vocab, model_hidden});
    final_norm = weights.bf16(root + "norm.weight", {model_hidden});
    if (sharding.primary_rank()) {
        lm_head = weights.bf16_matrix("lm_head.weight", model.vocab_size, model.hidden_size);
    }
    for (int index = 0; index < model.layer_count; ++index) {
        load_layer(weights, model, sharding, layers[index], index, root);
    }
    memory->close_stream();
    selected_device.restore();
}

}
