#include "sglang/decoder_internal.h"
#include "sglang/runtime/model/qwen_layers.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace sglang::decoder {
namespace {

std::uint64_t u64(int n) {
    return static_cast<std::uint64_t>(n);
}

WeightSlice rank_slice(const WeightSharding& sh, int extent) {
    const int n = extent / sh.world_size;
    return {sh.rank * n, n};
}

void check_fp8_slice(WeightSlice s, const std::string& label) {
    if (s.first % text_fp8_group_size != 0 || s.count % text_fp8_group_size != 0)
        throw std::invalid_argument(label + " must align to " +
                                    std::to_string(text_fp8_group_size));
}

GdnLayer load_gdn(QwenWeightUpload& w, const WeightSharding& sh, const std::string& p) {
    const auto qk = rank_slice(sh, text_gdn_qk_width);
    const auto z = rank_slice(sh, text_gdn_value_width);
    const auto h = rank_slice(sh, text_gdn_value_heads);
    const std::initializer_list<WeightSlice> qkv{
        qk,
        {text_gdn_qk_width + qk.first, qk.count},
        {(2 * text_gdn_qk_width) + z.first, z.count},
    };
    GdnLayer l{};
    w.packed_fp8(p, hidden_size,
                 {
                     {"in_proj_qkv", text_gdn_qkv_width, qkv, &l.qkv},
                     {"in_proj_z", text_gdn_value_width, {z}, &l.z},
                 });
    l.b = w.bf16_matrix_rows(p + "in_proj_b.weight", text_gdn_value_heads, hidden_size, h.first,
                             h.count);
    l.a = w.bf16_matrix_rows(p + "in_proj_a.weight", text_gdn_value_heads, hidden_size, h.first,
                             h.count);
    l.recurrent = {
        w.bf16_packed_rows(p + "conv1d.weight", {text_gdn_qkv_width, 1, text_gdn_history_taps + 1},
                           qkv),
        w.bf16_packed_rows(p + "A_log", {text_gdn_value_heads}, {h}),
        w.bf16_packed_rows(p + "dt_bias", {text_gdn_value_heads}, {h}),
        w.bf16(p + "norm.weight", {text_gdn_head_dim}),
    };
    l.output = w.fp8_matrix_columns(p + "out_proj", hidden_size, text_gdn_value_width, z);
    return l;
}
}

void WeightSharding::validate() const {
    if (world_size != 1 && world_size != 2)
        throw std::invalid_argument("Weight sharding supports world sizes 1 and 2");
    if (rank < 0 || rank >= world_size)
        throw std::invalid_argument("Weight sharding rank outside its world");
    if (QwenTextModel::query_heads % world_size != 0 || QwenTextModel::kv_heads % world_size != 0 ||
        QwenTextModel::gdn_key_heads % world_size != 0 ||
        QwenTextModel::gdn_value_heads % world_size != 0 ||
        qwen_text_model.intermediate_size % world_size != 0)
        throw std::invalid_argument("Weight sharding leaves a remainder on a parallel axis");
    if (local_q_gate_width() % text_fp8_group_size != 0 ||
        local_gqa_kv_width() % text_fp8_group_size != 0 ||
        (text_gdn_qkv_width / world_size) % text_fp8_group_size != 0 ||
        (text_gdn_value_width / world_size) % text_fp8_group_size != 0 ||
        local_intermediate_size() % text_fp8_group_size != 0)
        throw std::invalid_argument("Weight sharding is not aligned to FP8 scale blocks");
}

bool WeightSharding::single_rank() const {
    return world_size == 1;
}
bool WeightSharding::primary_rank() const {
    return rank == 0;
}
int WeightSharding::local_query_heads() const {
    return QwenTextModel::query_heads / world_size;
}
int WeightSharding::local_kv_heads() const {
    return QwenTextModel::kv_heads / world_size;
}
int WeightSharding::local_q_width() const {
    return local_query_heads() * mxfp8_head_dim;
}
int WeightSharding::local_q_gate_width() const {
    return 2 * local_q_width();
}
int WeightSharding::local_gqa_kv_width() const {
    return local_kv_heads() * mxfp8_head_dim;
}
int WeightSharding::local_intermediate_size() const {
    return intermediate_size / world_size;
}

QwenWeightUpload::QwenWeightUpload(const Checkpoint& checkpoint, Allocations& memory,
                                   cudaStream_t stream)
    : checkpoint_(&checkpoint), memory_(&memory), stream_(stream) {
}

const Bf16* QwenWeightUpload::bf16(const std::string& name,
                                   std::initializer_list<std::uint64_t> shape) {
    return reinterpret_cast<const Bf16*>(
        upload(name, TensorDtype::BF16, shape, {0, static_cast<int>(*shape.begin())}));
}

Bf16Weight QwenWeightUpload::bf16_matrix(const std::string& name, int rows, int cols) {
    return bf16_matrix_rows(name, rows, cols, 0, rows);
}

Bf16Weight QwenWeightUpload::bf16_matrix_rows(const std::string& name, int full_rows, int cols,
                                              int first_row, int row_count) {
    return {
        reinterpret_cast<const Bf16*>(
            upload(name, TensorDtype::BF16, {u64(full_rows), u64(cols)}, {first_row, row_count})),
        row_count,
        cols,
    };
}

const Bf16* QwenWeightUpload::bf16_packed_rows(const std::string& name,
                                               std::initializer_list<std::uint64_t> shape,
                                               std::initializer_list<WeightSlice> slices) {
    std::uint64_t row_elems = 1;
    for (const auto* d = shape.begin() + 1; d != shape.end(); ++d)
        row_elems *= *d;
    std::size_t rows = 0;
    for (const auto& s : slices) {
        if (s.count < 0)
            throw std::invalid_argument("negative row slice of " + name);
        rows += static_cast<std::size_t>(s.count);
    }
    auto* dst = memory_->allocate<Bf16>(rows * row_elems);
    auto* cur = dst;
    for (const auto& s : slices) {
        upload(name, TensorDtype::BF16, shape, s, Axis::rows, reinterpret_cast<std::uint8_t*>(cur));
        cur += static_cast<std::size_t>(s.count) * row_elems;
    }
    return dst;
}

Fp8Weight QwenWeightUpload::fp8_matrix_columns(std::string stem, int rows, int full_cols,
                                               WeightSlice slice) {
    check_fp8_slice(slice, "FP8 column slice of " + stem);
    return upload_fp8(stem, rows, full_cols, slice, Axis::columns);
}

void QwenWeightUpload::packed_fp8(const std::string& prefix, int cols,
                                  std::initializer_list<Fp8RowPack> packs) {
    if (cols % text_fp8_group_size != 0)
        throw std::invalid_argument("FP8 bank width misaligned");
    int total_rows = 0;
    for (const auto& p : packs) {
        p.weight->rows = 0;
        for (const auto& s : p.slices) {
            check_fp8_slice(s, "FP8 row slice of " + prefix + std::string(p.stem));
            p.weight->rows += s.count;
        }
        total_rows += p.weight->rows;
    }
    const int scols = text_fp8_group_count(cols);
    auto* vals = memory_->allocate<std::uint8_t>(static_cast<std::size_t>(total_rows) * cols);
    auto* scales =
        memory_->allocate<Bf16>(static_cast<std::size_t>(text_fp8_group_count(total_rows)) * scols);
    std::string name;
    for (const auto& p : packs) {
        *p.weight = {vals, scales, p.weight->rows, cols};
        name.assign(prefix).append(p.stem);
        for (const auto& s : p.slices) {
            upload_fp8(name, p.full_rows, cols, s, Axis::rows, vals, scales);
            vals += static_cast<std::size_t>(s.count) * cols;
            scales += static_cast<std::size_t>(s.count / text_fp8_group_size) * scols;
        }
    }
}

Fp8Weight QwenWeightUpload::upload_fp8(std::string& name, int rows, int cols, WeightSlice s,
                                       Axis axis, std::uint8_t* vals, Bf16* scales) {
    const auto base = name.size();
    const auto* dv =
        upload(name.append(".weight"), TensorDtype::F8_E4M3, {u64(rows), u64(cols)}, s, axis, vals);
    name.resize(base);
    const auto* ds = reinterpret_cast<const Bf16*>(
        upload(name.append(".weight_scale_inv"), TensorDtype::BF16,
               {u64(text_fp8_group_count(rows)), u64(text_fp8_group_count(cols))},
               {s.first / text_fp8_group_size, s.count / text_fp8_group_size}, axis,
               reinterpret_cast<std::uint8_t*>(scales)));
    name.resize(base);
    return {dv, ds, axis == Axis::rows ? s.count : rows, axis == Axis::columns ? s.count : cols};
}

const std::uint8_t* QwenWeightUpload::upload(const std::string& name, TensorDtype dtype,
                                             std::initializer_list<std::uint64_t> shape,
                                             WeightSlice s, Axis axis, std::uint8_t* dst) {
    const auto& t = checkpoint_->tensor(name, dtype, shape);
    const auto rows = *shape.begin();
    const bool cols = axis == Axis::columns;
    const auto full = cols ? *(shape.begin() + 1) : rows;
    if (s.first < 0 || s.count < 0 || static_cast<std::uint64_t>(s.first) + s.count > full)
        throw std::invalid_argument((cols ? "column slice outside " : "row slice outside ") + name);
    const bool whole = static_cast<std::uint64_t>(s.count) == full;
    const bool strided = cols && rows != 0 && !whole;
    const auto pitch = strided ? t.size_bytes / rows : t.size_bytes;
    const auto unit = whole ? 0 : pitch / full;
    const auto width = whole ? t.size_bytes : unit * s.count;
    const auto* src = t.data + (unit * s.first);
    const auto bytes = strided ? width * rows : width;
    if (dst == nullptr)
        dst = memory_->allocate<std::uint8_t>(bytes);
    if (strided)
        check(
            cudaMemcpy2DAsync(dst, width, src, pitch, width, rows, cudaMemcpyHostToDevice, stream_),
            name.c_str());
    else
        copy_cuda_async(dst, src, bytes, cudaMemcpyHostToDevice, stream_, name.c_str());
    return dst;
}

GqaLayer load_qwen_gqa(QwenWeightUpload& w, const WeightSharding& sh, const std::string& p) {
    const auto qg = rank_slice(sh, text_gqa_q_gate_width);
    const auto kv = rank_slice(sh, text_gqa_kv_width);
    GqaLayer l{};
    w.packed_fp8(p, hidden_size,
                 {
                     {"q_proj", text_gqa_q_gate_width, {qg}, &l.q_gate},
                     {"k_proj", text_gqa_kv_width, {kv}, &l.key},
                     {"v_proj", text_gqa_kv_width, {kv}, &l.value},
                 });
    l.query_norm = w.bf16(p + "q_norm.weight", {mxfp8_head_dim});
    l.key_norm = w.bf16(p + "k_norm.weight", {mxfp8_head_dim});
    l.output = w.fp8_matrix_columns(p + "o_proj", hidden_size, text_gqa_q_width,
                                    rank_slice(sh, text_gqa_q_width));
    return l;
}

std::tuple<Fp8Weight, Fp8Weight, Fp8Weight>
load_qwen_mlp(QwenWeightUpload& w, const WeightSharding& sh, const std::string& p) {
    const auto ffn = rank_slice(sh, intermediate_size);
    Fp8Weight gate;
    Fp8Weight up;
    w.packed_fp8(p, hidden_size,
                 {
                     {"mlp.gate_proj", intermediate_size, {ffn}, &gate},
                     {"mlp.up_proj", intermediate_size, {ffn}, &up},
                 });
    return {gate, up,
            w.fp8_matrix_columns(p + "mlp.down_proj", hidden_size, intermediate_size, ffn)};
}
}

namespace sglang {

Decoder::Model::Model(const std::filesystem::path& directory, int cuda_device,
                      const decoder::WeightSharding& sharding)
    : device(cuda_device), memory(std::make_shared<decoder::QwenAllocations>(cuda_device)) {
    using namespace decoder;
    sharding.validate();
    DeviceScope dev(device);
    accelerator_name = require_sm100_device_name(device);
    auto& ckpt = memory->transfers().checkpoint;
    ckpt = std::make_unique<Checkpoint>(directory);
    const auto& m = ckpt->text_model();
    memory->open_stream();
    QwenWeightUpload w(*ckpt, *memory, memory->stream());
    const std::string root = "model.language_model.";
    embedding = w.bf16(root + "embed_tokens.weight", {u64(m.vocab_size), u64(m.hidden_size)});
    final_norm = w.bf16(root + "norm.weight", {u64(m.hidden_size)});
    if (sharding.primary_rank())
        lm_head = w.bf16_matrix("lm_head.weight", m.vocab_size, m.hidden_size);
    for (int i = 0; i < m.layer_count; ++i) {
        const auto p = root + "layers." + std::to_string(i) + ".";
        auto& l = layers[i];
        l.input_norm = w.bf16(p + "input_layernorm.weight", {hidden_size});
        l.attention_norm = w.bf16(p + "post_attention_layernorm.weight", {hidden_size});
        if (m.is_full_attention(i))
            l.gqa = load_qwen_gqa(w, sharding, p + "self_attn.");
        else
            l.gdn = load_gdn(w, sharding, p + "linear_attn.");
        std::tie(l.mlp_gate, l.mlp_up, l.mlp_down) = load_qwen_mlp(w, sharding, p);
    }
    memory->close_stream();
    dev.restore();
}
}
