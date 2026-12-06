#include "sglang/model_deepseek_v41/core.h"
#include "sglang/json.h"
#include <openssl/evp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
class MappedFile {
  public:
    explicit MappedFile(const std::filesystem::path& path) {
        auto* const f = std::fopen(path.c_str(), "rbe");
        if (f == nullptr)
            throw std::runtime_error("Cannot open checkpoint file: " + path.string());
        struct stat st{};
        const bool ok = fstat(fileno(f), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
        size_ = ok ? static_cast<size_t>(st.st_size) : 0;
        void* const p =
            ok ? mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fileno(f), 0) : MAP_FAILED;
        static_cast<void>(std::fclose(f));
        if (p == MAP_FAILED)
            throw std::runtime_error("Cannot map checkpoint file: " + path.string());
        data_ = static_cast<char*>(p);
    }
    ~MappedFile() {
        static_cast<void>(munmap(data_, size_));
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&&) = delete;
    MappedFile& operator=(MappedFile&&) = delete;
    std::string_view bytes() const noexcept {
        return {data_, size_};
    }

  private:
    char* data_;
    size_t size_;
};
class Digest {
  public:
    Digest() : state_(EVP_MD_CTX_new(), &EVP_MD_CTX_free) {
        if (!state_ || EVP_DigestInit_ex(state_.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("Initialize checkpoint identity");
    }
    void add(std::string_view v) {
        if (EVP_DigestUpdate(state_.get(), v.data(), v.size()) != 1)
            throw std::runtime_error("Update checkpoint identity");
    }
    std::string finish() {
        std::array<unsigned char, 32> d{};
        unsigned int n = 0;
        if (EVP_DigestFinal_ex(state_.get(), d.data(), &n) != 1 || n != d.size())
            throw std::runtime_error("Finalize checkpoint identity");
        constexpr std::string_view hex = "0123456789abcdef";
        std::string out(2 * d.size(), '\0');
        for (size_t i = 0; i < d.size(); ++i) {
            out[2 * i] = hex[d[i] >> 4];
            out[(2 * i) + 1] = hex[d[i] & 15];
        }
        return out;
    }

  private:
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> state_;
};
const json::Object& obj(const json::Value& v) {
    if (const auto* r = v.object())
        return *r;
    throw std::invalid_argument("Expected object in checkpoint metadata");
}
size_t num(const json::Value& v) {
    if (const auto u = v.unsigned_integer())
        return *u;
    if (const auto s = v.signed_integer(); s && *s >= 0)
        return static_cast<size_t>(*s);
    throw std::invalid_argument("Invalid checkpoint metadata integer");
}
void validate_config(std::string_view raw) {
    const auto cfg = json::parse(raw);
    const auto& r = obj(cfg);
    const auto& t = obj(r.at("text_config"));
    const auto& v = obj(r.at("vision_config"));
    if (json::get_string(r, "model_type") != "deepseek_v41" ||
        num(t.at("hidden_size")) != hidden_width || num(t.at("vocab_size")) != vocabulary ||
        num(t.at("num_hidden_layers")) != target_layers ||
        num(t.at("max_position_embeddings")) != max_positions ||
        num(t.at("n_routed_experts")) != 384 || num(t.at("dspark_n_routed_experts")) != 128 ||
        num(t.at("num_nextn_predict_layers")) != 3 || num(r.at("eos_token_id")) != 1 ||
        num(v.at("hidden_size")) != vision::model_width ||
        num(v.at("num_hidden_layers")) != vision::layers ||
        num(v.at("num_attention_heads")) != vision::heads ||
        num(v.at("intermediate_size")) != vision::mlp_width ||
        num(v.at("patch_size")) != vision::patch_edge ||
        num(v.at("downsample_ratio")) != vision::merge_edge ||
        num(v.at("max_image_tokens")) != vision::max_image_rows)
        throw std::invalid_argument("Incompatible DeepSeek-V4.1-Flash checkpoint config");
}
bool is_vision(std::string_view n) {
    return n.starts_with("vision.") || n.starts_with("aligner.") || n == "image_start" ||
           n == "image_newline" || n == "image_end";
}
using Shards = std::map<std::string, std::vector<std::string>, std::less<>>;
Shards read_index(std::string_view raw, bool load_draft, bool vision_only) {
    const auto idx = json::parse(raw);
    Shards shards;
    for (const auto& [n, s] : obj(obj(idx).at("weight_map"))) {
        if (vision_only && !is_vision(n))
            continue;
        const auto f = s.string().value_or("");
        if (!f.starts_with("model-") || !f.ends_with(".safetensors") ||
            f.find('/') != std::basic_string_view<char, std::char_traits<char>>::npos)
            throw std::invalid_argument("Invalid shard name in checkpoint index");
        auto& keys = shards[std::string(f)];
        if (n == "embed.weight" || n == "norm.weight" || n == "head.weight" ||
            n.starts_with("layers.") || (load_draft && n.starts_with("mtp.")) || is_vision(n))
            keys.push_back(n);
    }
    if (shards.empty())
        throw std::invalid_argument("Empty DeepSeek checkpoint index");
    return shards;
}
struct Tensor {
    std::string_view dtype, data;
    int32_t rows, cols;
};
Tensor read_tensor(const json::Object& hdr, const std::string& name, std::string_view payload) {
    const auto& rec = obj(hdr.at(name));
    const auto* sh = rec.at("shape").array();
    const auto* b = rec.at("data_offsets").array();
    const auto dt = json::get_string(rec, "dtype").value_or("");
    if (sh == nullptr || sh->empty() || sh->size() > 2 || b == nullptr || b->size() != 2)
        throw std::invalid_argument("Invalid checkpoint tensor metadata: " + name);
    const size_t rows = num(sh->front());
    const size_t cols = sh->size() == 2 ? num(sh->back()) : 1;
    const size_t lo = num(b->front());
    const size_t hi = num(b->back());
    size_t el = 1;
    if (dt == "F32")
        el = 4;
    else if (dt == "BF16")
        el = 2;
    if (rows == 0 || cols == 0 || rows > INT32_MAX || cols > INT32_MAX || lo > hi ||
        hi > payload.size() || rows > (hi - lo) / el / cols || rows * cols * el != hi - lo)
        throw std::invalid_argument("Invalid checkpoint tensor bounds: " + name);
    return {
        dt,
        payload.substr(lo, hi - lo),
        static_cast<int32_t>(rows),
        static_cast<int32_t>(cols),
    };
}
int expert_index(std::string_view name) {
    constexpr std::string_view k = ".ffn.experts.";
    const auto at = name.find(k);
    if (at == std::string_view::npos)
        return -1;
    const auto s = name.substr(at + k.size());
    const int lim = name.starts_with("mtp.") ? 128 : 384;
    int id = -1;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), id);
    if (ec != std::errc{} || end == s.data() + s.size() || *end != '.' || id < 0 || id >= lim)
        throw std::invalid_argument("Invalid checkpoint expert: " + std::string(name));
    return id;
}
struct PackedExpertCopy {
    std::string_view layer;
    int local_expert, local_experts;
    ExpertProjection projection;
};
std::optional<PackedExpertCopy> packed_expert(std::string_view name, int expert, int local) {
    if ((!name.starts_with("layers.") && !name.starts_with("mtp.")) || !name.ends_with(".weight"))
        return {};
    const auto at = name.find(".ffn.");
    if (at == std::string_view::npos ||
        (expert < 0 && !name.substr(at).starts_with(".ffn.shared_experts.")))
        return {};
    ExpertProjection proj = ExpertProjection::gate;
    if (name.ends_with(".w3.weight"))
        proj = ExpertProjection::up;
    else if (name.ends_with(".w2.weight"))
        proj = ExpertProjection::down;
    else if (!name.ends_with(".w1.weight"))
        throw std::invalid_argument("Invalid packed expert: " + std::string(name));
    return PackedExpertCopy{name.substr(0, at), expert < 0 ? -1 : expert % local, local, proj};
}
WeightFormat weight_format(std::string_view dt, const std::string& name) {
    if (dt == "BF16")
        return WeightFormat::bf16;
    if (dt == "F32")
        return WeightFormat::fp32;
    if (dt == "F8_E4M3")
        return WeightFormat::mxfp8;
    if (dt == "I8")
        return WeightFormat::mxfp4;
    throw std::invalid_argument("Unsupported checkpoint dtype: " + name);
}
struct Copy {
    std::string_view name, data, scales;
    size_t offset, scale_offset;
    int32_t rows, cols;
    WeightFormat format;
    std::optional<PackedExpertCopy> packed;
};
struct ShardTransfer {
    struct Transfer {
        std::vector<Copy> tensors;
        size_t bytes = 0;
    };
    std::array<Transfer, dep_ranks> ranks;
    std::vector<std::unique_ptr<char[]>> output_weights;
};
size_t alloc_off(size_t& total, size_t bytes) {
    if (bytes == 0)
        return 0;
    const size_t off = (total + 255) & ~size_t{255};
    total = off + bytes;
    return off;
}
std::string_view slice_rows(Tensor t, size_t lo, size_t hi) {
    const size_t stride = t.data.size() / static_cast<size_t>(t.rows);
    return t.data.substr(lo * stride, (hi - lo) * stride);
}
template <size_t B> void transpose_tiles(std::string_view in, char* out) {
    constexpr size_t g = 8;
    constexpr size_t gt = 16;
    constexpr size_t rb = g * gt * B;
    for (size_t r = 0; r < in.size(); r += rb)
        for (size_t t = 0; t < g * gt; ++t)
            std::memcpy(out + r + (t * B), in.data() + r + ((((t % g) * gt) + (t / g)) * B), B);
}
struct PlannedPayload {
    Tensor weight;
    Tensor scales;
    std::string_view data;
    std::string_view scale_data;
};
Tensor read_quant_scales(const json::Object& hdr, const std::string& name, std::string_view payload,
                         const Tensor& w, WeightFormat fmt) {
    if (fmt != WeightFormat::mxfp4 && fmt != WeightFormat::mxfp8)
        return {};
    if (!name.ends_with(".weight"))
        throw std::invalid_argument("Invalid quantized tensor name: " + name);
    const Tensor sc = read_tensor(hdr, name.substr(0, name.size() - 7) + ".scale", payload);
    const int cols = fmt == WeightFormat::mxfp4 ? w.cols * 2 : w.cols;
    const int rows = fmt == WeightFormat::mxfp4 || name.ends_with(".engram.embed.weight")
                         ? w.rows
                         : (w.rows + 31) / 32;
    if (sc.dtype != "U8" || sc.rows != rows || sc.cols != (cols + 31) / 32)
        throw std::invalid_argument("Invalid quantized tensor scales: " + name);
    return sc;
}
void validate_packed_expert(const std::string& name, const Tensor& w, int ex, WeightFormat fmt,
                            int cols, const std::optional<PackedExpertCopy>& pk) {
    if (!pk)
        return;
    const bool dn = pk->projection == ExpertProjection::down;
    const auto expected_fmt = ex < 0 ? WeightFormat::mxfp8 : WeightFormat::mxfp4;
    const int expected_rows = dn ? hidden_width : 2304;
    const int expected_cols = dn ? 2304 : hidden_width;
    if (fmt != expected_fmt || w.rows != expected_rows || cols != expected_cols)
        throw std::invalid_argument("Invalid DeepSeek expert tensor: " + name);
}
void append_rank_plans(ShardTransfer& xfer, const std::string& name, const PlannedPayload& p,
                       int owner, WeightFormat fmt, int cols,
                       const std::optional<PackedExpertCopy>& pk, int rank_count) {
    const bool eng = name.ends_with(".engram.embed.weight");
    for (int r = 0; r < rank_count; ++r) {
        if (owner >= 0 && owner != r)
            continue;
        size_t lo = 0;
        auto hi = static_cast<size_t>(p.weight.rows);
        if (eng) {
            lo = size_t{static_cast<uint32_t>(p.weight.rows)} * r / dep_ranks;
            hi = size_t{static_cast<uint32_t>(p.weight.rows)} * (r + 1) / dep_ranks;
        }
        auto& plan = xfer.ranks[r];
        const auto d = eng ? slice_rows(p.weight, lo, hi) : p.data;
        const auto s = eng ? slice_rows(p.scales, lo, hi) : p.scale_data;
        const size_t off = pk ? 0 : alloc_off(plan.bytes, d.size());
        const size_t soff = pk ? 0 : alloc_off(plan.bytes, s.size());
        plan.tensors.emplace_back(name, d, s, off, soff, static_cast<int32_t>(hi - lo), cols, fmt,
                                  pk);
    }
}
void plan_tensor(ShardTransfer& xfer, const json::Object& hdr, const std::string& name,
                 std::string_view payload, int rank_count) {
    if (name.ends_with(".scale") && hdr.contains(name.substr(0, name.size() - 6) + ".weight"))
        return;
    const Tensor w = read_tensor(hdr, name, payload);
    const auto fmt = weight_format(w.dtype, name);
    const Tensor sc = read_quant_scales(hdr, name, payload, w, fmt);
    PlannedPayload planned{w, sc, w.data, sc.data};
    if (name.starts_with("layers.") && name.ends_with(".attn.wo_a.weight")) {
        if (fmt != WeightFormat::mxfp8 || w.rows != 8192 || w.cols != 4096)
            throw std::invalid_argument("Invalid fused WO-A tensor: " + name);
        auto buf =
            std::make_unique_for_overwrite<char[]>(planned.data.size() + planned.scale_data.size());
        auto* ps = buf.get() + planned.data.size();
        transpose_tiles<32>(planned.data, buf.get());
        transpose_tiles<1>(planned.scale_data, ps);
        planned.data = {buf.get(), planned.data.size()};
        planned.scale_data = {ps, planned.scale_data.size()};
        xfer.output_weights.push_back(std::move(buf));
    }
    const int ex = expert_index(name);
    const int exs = (name.starts_with("mtp.") ? 128 : 384) / dep_ranks;
    const auto pk = packed_expert(name, ex, exs);
    const int owner = ex < 0 ? -1 : ex / exs;
    const int cols = fmt == WeightFormat::mxfp4 ? w.cols * 2 : w.cols;
    validate_packed_expert(name, w, ex, fmt, cols, pk);
    append_rank_plans(xfer, name, planned, owner, fmt, cols, pk, rank_count);
}
template <typename Storage, typename Map>
void upload_rank_plan(Storage& st, Map& tensors, DeviceBuffer& staging,
                      const ShardTransfer::Transfer& plan) {
    if (plan.tensors.empty())
        return;
    const DeviceGuard guard(st.device);
    auto* base = plan.bytes != 0
                     ? static_cast<uint8_t*>(st.slabs.emplace_back(st.device, plan.bytes).data())
                     : nullptr;
    for (const auto& c : plan.tensors) {
        if (c.packed) {
            const auto [bank, ins] = st.packed.try_emplace(std::string(c.packed->layer), st.device,
                                                           c.packed->local_experts);
            if (ins)
                st.bytes += bank->second.bytes();
            bank->second.upload(staging, c.packed->local_expert, c.packed->projection, c.data,
                                c.scales);
            continue;
        }
        auto* t = base + c.offset;
        auto* s = c.scales.empty() ? nullptr : base + c.scale_offset;
        check_cuda(cudaMemcpy(t, c.data.data(), c.data.size(), cudaMemcpyHostToDevice));
        if (s != nullptr)
            check_cuda(cudaMemcpy(s, c.scales.data(), c.scales.size(), cudaMemcpyHostToDevice));
        tensors.emplace(c.name, Matrix{t, s, c.rows, c.cols, c.format});
    }
    st.bytes += plan.bytes;
}
std::pair<std::string_view, std::string_view> split_shard(std::string_view f) {
    if (f.size() < 8)
        throw std::invalid_argument("Truncated checkpoint shard");
    uint64_t len = 0;
    for (unsigned int i = 0; i < 8; ++i)
        len |= uint64_t{static_cast<uint8_t>(f[i])} << (i * 8);
    if (len == 0 || len > f.size() - 8 || len > 100000000)
        throw std::invalid_argument("Invalid checkpoint shard header length");
    return {f.substr(0, 8 + len), f.substr(8 + len)};
}
}
class WeightStorage {
  public:
    int device = -1;
    size_t bytes = 0;
    std::vector<DeviceBuffer> slabs;
    std::map<std::string, MegaMoeWeights, std::less<>> packed;
};
RankWeights::RankWeights() : storage_(std::make_unique<WeightStorage>()) {
}
RankWeights::~RankWeights() = default;
RankWeights::RankWeights(RankWeights&&) noexcept = default;
RankWeights& RankWeights::operator=(RankWeights&&) noexcept = default;
const Matrix& RankWeights::at(std::string_view name) const {
    if (const auto it = tensors_.find(name); it != tensors_.end())
        return it->second;
    throw std::out_of_range("Missing checkpoint tensor: " + std::string(name));
}
const MegaMoeWeights* RankWeights::packed_ffn(std::string_view layer) const noexcept {
    const auto it = storage_->packed.find(layer);
    return it == storage_->packed.end() ? nullptr : &it->second;
}
size_t RankWeights::bytes() const noexcept {
    return storage_->bytes;
}
int RankWeights::device() const noexcept {
    return storage_->device;
}
Checkpoint::Checkpoint(const std::filesystem::path& directory,
                       const std::array<int, dep_ranks>& devices, bool load_draft,
                       SglangCapabilityV1 execution, double utilization)
    : Checkpoint(directory, devices, load_draft, false, execution, utilization) {
}
RankWeights Checkpoint::load_vision(const std::filesystem::path& directory, int device,
                                    SglangCapabilityV1 execution, double utilization) {
    Checkpoint cp(directory, {device}, false, true, execution, utilization);
    return std::move(cp.ranks_.front());
}
Checkpoint::Checkpoint(const std::filesystem::path& directory,
                       const std::array<int, dep_ranks>& devices, bool load_draft, bool vision_only,
                       SglangCapabilityV1 execution, double utilization) {
    const MappedFile cfg(directory / "config.json");
    const MappedFile idx(directory / "model.safetensors.index.json");
    validate_config(cfg.bytes());
    const auto shards = read_index(idx.bytes(), load_draft, vision_only);
    const int rank_count = vision_only ? 1 : dep_ranks;
    const DevicePools pools(execution, std::span(devices).first(rank_count), utilization);
    const DevicePoolScope scope(pools);
    std::array<DeviceBuffer, dep_ranks> staging;
    Digest digest;
    for (int r = 0; r < rank_count; ++r)
        ranks_[r].storage_->device = devices[r];
    for (const auto& [name, keys] : shards) {
        const MappedFile file(directory / name);
        const auto [raw, payload] = split_shard(file.bytes());
        digest.add(name);
        digest.add({"\0", 1});
        digest.add(raw);
        if (keys.empty())
            continue;
        const auto data = json::parse(raw.substr(8));
        const auto& hdr = obj(data);
        ShardTransfer xfer;
        for (const auto& key : keys)
            plan_tensor(xfer, hdr, key, payload, rank_count);
        for (int r = 0; r < rank_count; ++r)
            upload_rank_plan(*ranks_[r].storage_, ranks_[r].tensors_, staging[r], xfer.ranks[r]);
    }
    identity_ = digest.finish();
}
const RankWeights& Checkpoint::rank(size_t rank) const {
    return ranks_.at(rank);
}
const std::string& Checkpoint::identity() const noexcept {
    return identity_;
}
}
