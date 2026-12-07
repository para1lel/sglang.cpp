#pragma once

#include "sglang/checkpoint.h"
#include "sglang/ops/sm100/text_records.h"
#include "sglang/ops/text_types.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/model/qwen_text_model.h"
#include "sglang/text_attention.h"
#include "sglang/text_ops.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <tuple>

namespace sglang::decoder {

inline constexpr int hidden_size = qwen_text_model.hidden_size;
inline constexpr int intermediate_size = qwen_text_model.intermediate_size;
inline constexpr int vocab_size = qwen_text_model.vocab_size;
inline constexpr int layer_count = qwen_text_model.layer_count;
inline constexpr int full_attention_layers = layer_count / qwen_text_model.full_attention_interval;
inline constexpr int gdn_layers = layer_count - full_attention_layers;
inline constexpr std::size_t gdn_history_elements =
    static_cast<std::size_t>(text_gdn_qkv_width) * text_gdn_history_taps;
inline constexpr std::size_t gdn_state_elements =
    static_cast<std::size_t>(text_gdn_value_heads) * text_gdn_head_dim * text_gdn_head_dim;
inline constexpr std::size_t gdn_local_history_elements = gdn_history_elements / 2;
inline constexpr std::size_t gdn_local_state_elements = gdn_state_elements / 2;

struct Bf16Weight {
    const Bf16* values = nullptr;
    int rows = 0;
    int columns = 0;
};

struct GdnLayer {
    Fp8Weight qkv;
    Fp8Weight z;
    Bf16Weight b;
    Bf16Weight a;
    TextGdnWeights recurrent{};
    Fp8Weight output;
};

struct GqaLayer {
    Fp8Weight q_gate;
    Fp8Weight key;
    Fp8Weight value;
    const Bf16* query_norm = nullptr;
    const Bf16* key_norm = nullptr;
    Fp8Weight output;
};

struct Layer {
    const Bf16* input_norm = nullptr;
    const Bf16* attention_norm = nullptr;
    Fp8Weight mlp_gate;
    Fp8Weight mlp_up;
    Fp8Weight mlp_down;
    GdnLayer gdn;
    GqaLayer gqa;
};

struct LayerResidual {
    const Bf16* branch;
    Bf16* residual;
};

struct WeightSharding {
    int rank = 0;
    int world_size = 1;

    void validate() const;
    bool single_rank() const;
    bool primary_rank() const;
    int local_q_width() const;
    int local_query_heads() const;
    int local_kv_heads() const;
    int local_intermediate_size() const;
    int local_q_gate_width() const;
    int local_gqa_kv_width() const;
};

struct WeightSlice {
    int first;
    int count;
};

struct Fp8RowPack {
    std::string_view stem;
    int full_rows;
    std::initializer_list<WeightSlice> slices;
    Fp8Weight* weight;
};

class QwenWeightUpload {
  public:
    QwenWeightUpload(const Checkpoint& checkpoint, Allocations& memory, cudaStream_t stream);

    const Bf16* bf16(const std::string& name, std::initializer_list<std::uint64_t> shape);
    Bf16Weight bf16_matrix(const std::string& name, int rows, int cols);
    Bf16Weight bf16_matrix_rows(const std::string& name, int full_rows, int cols, int first_row,
                                int row_count);
    const Bf16* bf16_packed_rows(const std::string& name,
                                 std::initializer_list<std::uint64_t> shape,
                                 std::initializer_list<WeightSlice> slices);
    Fp8Weight fp8_matrix_columns(std::string stem, int rows, int full_cols, WeightSlice slice);
    void packed_fp8(const std::string& prefix, int cols, std::initializer_list<Fp8RowPack> packs);

  private:
    enum class Axis { rows, columns };

    Fp8Weight upload_fp8(std::string& name, int rows, int cols, WeightSlice s, Axis axis,
                         std::uint8_t* vals = nullptr, Bf16* scales = nullptr);
    const std::uint8_t* upload(const std::string& name, TensorDtype dtype,
                               std::initializer_list<std::uint64_t> shape, WeightSlice s,
                               Axis axis = Axis::rows, std::uint8_t* dst = nullptr);

    const Checkpoint* checkpoint_;
    Allocations* memory_;
    cudaStream_t stream_;
};

GqaLayer load_qwen_gqa(QwenWeightUpload& weights, const WeightSharding& shard,
                       const std::string& prefix);
std::tuple<Fp8Weight, Fp8Weight, Fp8Weight>
load_qwen_mlp(QwenWeightUpload& weights, const WeightSharding& shard, const std::string& prefix);
}
