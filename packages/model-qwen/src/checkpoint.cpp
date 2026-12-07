#include "sglang/checkpoint.h"

#include "sglang/json.h"
#include "sglang/model_qwen/detail/checkpoint_file.h"
#include "sglang/runtime/model/qwen_text_model.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <list>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sglang::decoder {

bool QwenTextModel::is_full_attention(int layer_index) const {
    return (layer_index + 1) % full_attention_interval == 0;
}

int QwenTextModel::full_attention_layers() const {
    return layer_count / full_attention_interval;
}

int QwenTextModel::gdn_layers() const {
    return layer_count - full_attention_layers();
}

QwenTextModel::LayerMapping QwenTextModel::layer_mapping(int layer_index) const {
    const int full_before = layer_index / full_attention_interval;
    const bool full = is_full_attention(layer_index);
    return {full, full ? full_before : layer_index - full_before};
}
}

namespace sglang {
namespace {

using Path = std::filesystem::path;
using TensorNames = std::set<std::string, std::less<>>;
using TensorMap = std::map<std::string, HostTensorView, std::less<>>;

constexpr std::size_t kMaxMeta = std::size_t{8} << 20;
constexpr std::size_t kMaxMap = std::numeric_limits<std::ptrdiff_t>::max();
constexpr std::size_t kPrefix = 8;
constexpr std::string_view kVisionPrefix = "model.visual.";
constexpr int kVisionTensorCount = 333;

[[noreturn]] void bad(const Path& p, const std::string& msg) {
    throw std::runtime_error(p.string() + ": " + msg);
}
[[noreturn]] void syserr(const Path& p, const char* op) {
    throw std::system_error(errno, std::generic_category(), op + (" " + p.string()));
}

const json::Object& require_object(const json::Object& parent, const char* name, const Path& path) {
    const auto* value = json::get(parent, name);
    const auto* object = value != nullptr ? value->object() : nullptr;
    if (object == nullptr)
        bad(path, std::string("expected a JSON object at ") + name);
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
            bad(path, prefix + name + " differs from the pinned " + model + " model");
    }
}

const decoder::QwenTextModel& validate_text_config(const json::Object& config, const Path& path) {
    using M = decoder::QwenTextModel;
    const auto& m = decoder::qwen_text_model;
    check_fields(config,
                 {
                     {"architectures", json::Array{std::string(M::architecture)}},
                     {"model_type", std::string(M::model_type)},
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
                     {"model_type", std::string(M::text_model_type)},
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
                     {"num_attention_heads", M::query_heads},
                     {"num_key_value_heads", M::kv_heads},
                     {"head_dim", M::attention_head_dim},
                     {"attention_bias", false},
                     {"attention_dropout", 0.0},
                     {"attn_output_gate", true},
                     {"linear_conv_kernel_dim", M::gdn_conv_kernel_dim},
                     {"linear_key_head_dim", M::gdn_head_dim},
                     {"linear_value_head_dim", M::gdn_head_dim},
                     {"linear_num_key_heads", M::gdn_key_heads},
                     {"linear_num_value_heads", M::gdn_value_heads},
                     {"output_gate_type", "swish"},
                     {"mamba_ssm_dtype", "float32"},
                     {"max_position_embeddings", M::max_position_embeddings},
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
    check_fields(
        require_object(config, "quantization_config", path),
        {
            {"quant_method", "fp8"},
            {"fmt", "e4m3"},
            {"activation_scheme", "dynamic"},
            {"weight_block_size", json::Array{M::fp8_weight_block_size, M::fp8_weight_block_size}},
        },
        path, "quantization_config.");
    return m;
}

class Mapping {
  public:
    explicit Mapping(const Path& p, std::size_t limit = kMaxMap) {
        const int fd =
            sglang_qwen_open_checkpoint_file(p.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0)
            syserr(p, "open");
        struct stat st{};
        if (fstat(fd, &st) < 0) {
            close(fd);
            syserr(p, "fstat");
        }
        if (!S_ISREG(st.st_mode) || st.st_size <= 0 ||
            static_cast<std::uint64_t>(st.st_size) > limit) {
            close(fd);
            bad(p, "invalid checkpoint file type or size");
        }
        size = static_cast<std::size_t>(st.st_size);
        addr_ = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (addr_ == MAP_FAILED)
            syserr(p, "mmap");
    }
    ~Mapping() {
        munmap(addr_, size);
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    Mapping(Mapping&&) = delete;
    Mapping& operator=(Mapping&&) = delete;
    const std::byte* data() const {
        return static_cast<const std::byte*>(addr_);
    }
    std::size_t size;

  private:
    void* addr_;
};

json::Object parse_obj(const Path& p, const std::byte* data, std::size_t n) {
    try {
        auto v = json::parse({reinterpret_cast<const char*>(data), n},
                             {.float_range = json::FloatRange::allow_underflow_and_overflow});
        if (auto* o = v.object())
            return std::move(*o);
    } catch (const json::ParseError& e) {
        bad(p, e.what());
    }
    bad(p, "expected a JSON object");
}

json::Object read_json(const Path& p) {
    const Mapping f(p, kMaxMeta);
    return parse_obj(p, f.data(), f.size);
}

auto read_index(const Path& p) {
    const auto idx = read_json(p);
    const auto& ws = require_object(idx, "weight_map", p);
    if (ws.empty())
        bad(p, "empty weight_map");
    std::map<std::string, TensorNames> shards;
    constexpr std::string_view kExt = ".safetensors";
    constexpr std::string_view kChars =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-";
    for (const auto& [name, val] : ws) {
        const auto s = val.string();
        if (name.empty() || name.find('\0') != std::string::npos || name == "__metadata__" || !s ||
            s->size() <= kExt.size() || !s->ends_with(kExt) ||
            s->find_first_not_of(kChars) != std::string_view::npos)
            bad(p, "invalid weight_map entry for " + name);
        shards[std::string(*s)].insert(name);
    }
    return shards;
}

std::vector<std::uint64_t> parse_shape(const Path& p, const std::string& name,
                                       const json::Object& spec) {
    const auto* sf = json::get(spec, "shape");
    const auto* dims = sf != nullptr ? sf->array() : nullptr;
    if (dims == nullptr)
        bad(p, "missing or invalid shape for " + name);
    std::vector<std::uint64_t> shape;
    shape.reserve(dims->size());
    for (const auto& e : *dims) {
        const auto d = e.unsigned_integer();
        if (!d)
            bad(p, "invalid dimension for " + name);
        shape.push_back(*d);
    }
    return shape;
}

std::pair<std::uint64_t, std::uint64_t> parse_tensor_entry(const Path& p, const std::string& name,
                                                           const json::Value& val,
                                                           const std::byte* payload,
                                                           std::size_t psz, TensorMap& tensors) {
    const auto* spec = val.object();
    if (spec == nullptr)
        bad(p, "invalid tensor metadata for " + name);
    const auto dt = json::get_string(*spec, "dtype");
    const bool fp8 = dt == "F8_E4M3";
    if (!fp8 && dt != "BF16")
        bad(p, "unsupported dtype for " + name);
    auto shape = parse_shape(p, name, *spec);
    const auto* of = json::get(*spec, "data_offsets");
    const auto* offs = of != nullptr ? of->array() : nullptr;
    if (offs == nullptr || offs->size() != 2)
        bad(p, "invalid data_offsets for " + name);
    const auto b = (*offs)[0].unsigned_integer();
    const auto e = (*offs)[1].unsigned_integer();
    if (!b || !e || *e < *b || *e > psz)
        bad(p, "data_offsets out of bounds for " + name);
    const std::uint64_t avail = *e - *b;
    std::uint64_t need = 0;
    if (std::find(shape.begin(), shape.end(), 0) == shape.end()) {
        need = fp8 ? 1 : 2;
        for (const auto d : shape) {
            if (d > avail / need)
                bad(p, "shape and dtype exceed the byte range for " + name);
            need *= d;
        }
    }
    if (need != avail)
        bad(p, "shape and dtype do not match the byte range for " + name);
    const HostTensorView view{
        fp8 ? TensorDtype::F8_E4M3 : TensorDtype::BF16,
        std::move(shape),
        payload + *b,
        static_cast<std::size_t>(avail),
    };
    if (!tensors.emplace(name, view).second)
        bad(p, "duplicate tensor name: " + name);
    return {*b, *e};
}

void load_shard(const Path& p, const Mapping& f, TensorNames& missing, TensorMap& tensors) {
    if (f.size <= kPrefix)
        bad(p, "missing safetensors header");
    std::uint64_t hsz = 0;
    for (std::size_t i = 0; i < kPrefix; ++i)
        hsz |= std::to_integer<std::uint64_t>(f.data()[i]) << (8 * i);
    if (hsz == 0 || hsz > kMaxMeta || hsz > f.size - kPrefix || f.data()[kPrefix] != std::byte{'{'})
        bad(p, "invalid safetensors header size or prefix");
    const std::size_t off = kPrefix + static_cast<std::size_t>(hsz);
    const std::size_t psz = f.size - off;
    const auto hdr = parse_obj(p, f.data() + kPrefix, static_cast<std::size_t>(hsz));
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    ranges.reserve(missing.size());
    for (const auto& [name, val] : hdr) {
        if (name == "__metadata__") {
            const auto* m = val.object();
            if (m == nullptr || std::any_of(m->begin(), m->end(),
                                            [](const auto& kv) { return !kv.second.string(); }))
                bad(p, "invalid __metadata__ object");
            continue;
        }
        const auto exp = missing.find(name);
        if (exp == missing.end())
            bad(p, "tensor is not indexed to this shard: " + name);
        ranges.push_back(parse_tensor_entry(p, *exp, val, f.data() + off, psz, tensors));
        missing.erase(exp);
    }
    if (!missing.empty())
        bad(p, "indexed tensor missing from shard: " + *missing.begin());
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t cur = 0;
    for (const auto& [b, e] : ranges) {
        if (b != cur)
            bad(p, "tensor byte ranges overlap or leave a gap");
        cur = e;
    }
    if (cur != psz)
        bad(p, "tensor byte ranges do not reach the end of the payload");
}
}

struct Checkpoint::Storage {
    explicit Storage(const decoder::QwenTextModel& m) : model(&m) {
    }
    const decoder::QwenTextModel* model;
    Path config;
    std::list<Mapping> shards;
    TensorMap tensors;
};

Checkpoint::Checkpoint(const std::filesystem::path& dir) {
    const auto cfg = dir / "config.json";
    const auto& model = validate_text_config(read_json(cfg), cfg);
    auto idx = read_index(dir / "model.safetensors.index.json");
    auto s = std::make_unique<Storage>(model);
    s->config = std::filesystem::absolute(cfg);
    for (auto& [shard, missing] : idx) {
        const auto p = dir / shard;
        load_shard(p, s->shards.emplace_back(p), missing, s->tensors);
    }
    storage_ = std::move(s);
}

Checkpoint::~Checkpoint() = default;

const decoder::QwenTextModel& Checkpoint::text_model() const {
    return *storage_->model;
}

const HostTensorView& Checkpoint::tensor(std::string_view name) const {
    const auto it = storage_->tensors.find(name);
    if (it == storage_->tensors.end())
        throw std::runtime_error("missing checkpoint tensor: " + std::string(name));
    return it->second;
}

const HostTensorView& Checkpoint::tensor(std::string_view name, TensorDtype dtype,
                                         std::initializer_list<std::uint64_t> shape) const {
    const auto& v = tensor(name);
    if (v.dtype != dtype || !std::equal(shape.begin(), shape.end(), v.shape.begin(), v.shape.end()))
        throw std::runtime_error("unexpected checkpoint tensor dtype or shape: " +
                                 std::string(name));
    return v;
}

void Checkpoint::validate_vision() const {
    const auto& p = storage_->config;
    check_fields(require_object(read_json(p), "vision_config", p),
                 {
                     {"model_type", std::string(decoder::QwenTextModel::model_type)},
                     {"depth", 27},
                     {"hidden_size", 1152},
                     {"intermediate_size", 4304},
                     {"out_hidden_size", text_model().hidden_size},
                     {"num_heads", 16},
                     {"num_position_embeddings", 2304},
                     {"in_channels", 3},
                     {"patch_size", 16},
                     {"temporal_patch_size", 2},
                     {"spatial_merge_size", 2},
                     {"hidden_act", "gelu_pytorch_tanh"},
                     {"deepstack_visual_indexes", json::Array{}},
                 },
                 p, "vision_config.", "vision");
    int n = 0;
    for (auto it = storage_->tensors.lower_bound(kVisionPrefix);
         it != storage_->tensors.end() && std::string_view(it->first).starts_with(kVisionPrefix);
         ++it)
        ++n;
    if (n != kVisionTensorCount)
        bad(p, "expected 333 indexed vision tensors");
}
}
