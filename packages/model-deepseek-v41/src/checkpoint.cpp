#include "sglang/model_deepseek_v41/checkpoint.h"

#include "sglang/json.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/model_deepseek_v41/ffn/megamoe.h"

#include <openssl/evp.h>

#include <cstdio>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sglang::deepseek_v41 {
namespace {

class MappedFile {
  public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&&) = delete;
    MappedFile& operator=(MappedFile&&) = delete;
    std::string_view bytes() const noexcept;

  private:
    char* data_;
    size_t size_;
};

MappedFile::MappedFile(const std::filesystem::path& path) {
    auto* const file = std::fopen(path.c_str(), "rbe");
    if (file == nullptr)
        throw std::runtime_error("Cannot open checkpoint file: " + path.string());
    const int fd = fileno(file);
    struct stat info{};
    const bool valid = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0;
    size_ = valid ? static_cast<size_t>(info.st_size) : 0;
    void* const data = valid ? mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    static_cast<void>(std::fclose(file));
    if (data == MAP_FAILED)
        throw std::runtime_error("Cannot map checkpoint file: " + path.string());
    data_ = static_cast<char*>(data);
}

MappedFile::~MappedFile() {
    static_cast<void>(munmap(data_, size_));
}

std::string_view MappedFile::bytes() const noexcept {
    return {data_, size_};
}

class Digest {
  public:
    Digest();
    void add(std::string_view value);
    std::string finish();

  private:
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> state_;
};

Digest::Digest() : state_(EVP_MD_CTX_new(), &EVP_MD_CTX_free) {
    if (!state_ || EVP_DigestInit_ex(state_.get(), EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("Initialize checkpoint identity");
}

void Digest::add(std::string_view value) {
    if (EVP_DigestUpdate(state_.get(), value.data(), value.size()) != 1)
        throw std::runtime_error("Update checkpoint identity");
}

std::string Digest::finish() {
    std::array<unsigned char, 32> digest{};
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(state_.get(), digest.data(), &length) != 1 || length != digest.size())
        throw std::runtime_error("Finalize checkpoint identity");
    constexpr std::string_view hex = "0123456789abcdef";
    std::string result;
    result.reserve(2 * digest.size());
    for (const auto byte : digest) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 15]);
    }
    return result;
}

const json::Object& object(const json::Value& value) {
    if (const auto* result = value.object())
        return *result;
    throw std::invalid_argument("Expected object in DeepSeek checkpoint metadata");
}

size_t number(const json::Value& value) {
    if (const auto result = value.unsigned_integer())
        return *result;
    if (const auto result = value.signed_integer(); result && *result >= 0)
        return static_cast<size_t>(*result);
    throw std::invalid_argument("Invalid DeepSeek checkpoint metadata integer");
}

void validate_config(std::string_view bytes) {
    const auto config = json::parse(bytes);
    const auto& root = object(config);
    const auto& text = object(root.at("text_config"));
    if (json::get_string(root, "model_type") != "deepseek_v41" ||
        number(text.at("hidden_size")) != hidden_width ||
        number(text.at("vocab_size")) != vocabulary ||
        number(text.at("num_hidden_layers")) != target_layers ||
        number(text.at("max_position_embeddings")) != max_positions ||
        number(text.at("n_routed_experts")) != 384 ||
        number(text.at("dspark_n_routed_experts")) != 128 ||
        number(text.at("num_nextn_predict_layers")) != 3 || number(root.at("eos_token_id")) != 1)
        throw std::invalid_argument("Incompatible DeepSeek-V4.1-Flash checkpoint configuration");
}

bool use_tensor(std::string_view name, bool draft) {
    return (name == "embed.weight" || name == "norm.weight" || name == "head.weight" ||
            name.starts_with("layers.") || (draft && name.starts_with("mtp."))) &&
           !name.ends_with(".bias_vl");
}

using Shards = std::map<std::string, std::vector<std::string>, std::less<>>;

Shards read_index(std::string_view bytes, bool load_draft) {
    const auto index = json::parse(bytes);
    Shards shards;
    for (const auto& [name, shard] : object(object(index).at("weight_map"))) {
        const auto file = shard.string().value_or("");
        if (!file.starts_with("model-") || !file.ends_with(".safetensors") ||
            file.find('/') != std::string_view::npos)
            throw std::invalid_argument("Invalid shard name in DeepSeek checkpoint index");
        auto& keys = shards[std::string(file)];
        if (use_tensor(name, load_draft))
            keys.push_back(name);
    }
    if (shards.empty())
        throw std::invalid_argument("Empty DeepSeek checkpoint index");
    return shards;
}

struct Tensor {
    std::string_view dtype;
    std::string_view data;
    int32_t rows;
    int32_t cols;
};

Tensor read_tensor(const json::Object& header, const std::string& name, std::string_view payload) {
    const auto& record = object(header.at(name));
    const auto* shape = record.at("shape").array();
    const auto* bounds = record.at("data_offsets").array();
    const auto dtype = json::get_string(record, "dtype").value_or("");
    if (shape == nullptr || shape->empty() || shape->size() > 2 || bounds == nullptr ||
        bounds->size() != 2)
        throw std::invalid_argument("Invalid checkpoint tensor metadata: " + name);
    const size_t rows = number(shape->front());
    const size_t cols = shape->size() == 2 ? number(shape->back()) : 1;
    const size_t begin = number(bounds->front());
    const size_t end = number(bounds->back());
    size_t element = 1;
    if (dtype == "F32")
        element = 4;
    else if (dtype == "BF16")
        element = 2;
    if (rows == 0 || cols == 0 || rows > INT32_MAX || cols > INT32_MAX || begin > end ||
        end > payload.size() || rows > (end - begin) / element / cols ||
        rows * cols * element != end - begin)
        throw std::invalid_argument("Invalid checkpoint tensor bounds: " + name);
    return {
        dtype,
        payload.substr(begin, end - begin),
        static_cast<int32_t>(rows),
        static_cast<int32_t>(cols),
    };
}

bool engram_table(std::string_view name) {
    return name.ends_with(".engram.embed.weight");
}

struct ExpertTensor {
    std::string_view layer;
    int owner = -1;
    int index = -1;
    int count = 0;
    ExpertProjection projection = ExpertProjection::gate;
};

ExpertTensor expert_tensor(std::string_view name) {
    constexpr std::string_view routed = ".ffn.experts.";
    constexpr std::string_view shared = ".ffn.shared_experts.";
    const auto at = name.find(routed);
    const int count = (name.starts_with("mtp.") ? 128 : 384) / dep_ranks;
    int id = -1;
    std::string_view suffix;
    if (at != std::string_view::npos) {
        const auto after = name.substr(at + routed.size());
        const auto [end, error] = std::from_chars(after.data(), after.data() + after.size(), id);
        if (error != std::errc{} || end == after.data() + after.size() || *end != '.' || id < 0 ||
            id >= count * dep_ranks)
            throw std::invalid_argument("Invalid checkpoint expert: " + std::string(name));
        suffix = after.substr(static_cast<size_t>(end - after.data()) + 1);
    } else if (const auto shared_at = name.find(shared); shared_at != std::string_view::npos) {
        suffix = name.substr(shared_at + shared.size());
    } else {
        return {};
    }
    const int owner = id < 0 ? -1 : id / count;
    const auto layer = name.substr(0, name.find(".ffn.") + 4);
    if (suffix == "w1.weight")
        return {layer, owner, id % count, count, ExpertProjection::gate};
    if (suffix == "w3.weight")
        return {layer, owner, id % count, count, ExpertProjection::up};
    if (suffix == "w2.weight")
        return {layer, owner, id % count, count, ExpertProjection::down};
    return {{}, owner};
}

WeightFormat weight_format(std::string_view dtype, const std::string& name) {
    if (dtype == "BF16")
        return WeightFormat::bf16;
    if (dtype == "F32")
        return WeightFormat::fp32;
    if (dtype == "F8_E4M3")
        return WeightFormat::mxfp8;
    if (dtype == "I8")
        return WeightFormat::mxfp4;
    throw std::invalid_argument("Unsupported checkpoint tensor dtype: " + name);
}

struct Copy {
    std::string_view name;
    std::string_view data;
    std::string_view scales;
    size_t offset;
    size_t scale_offset;
    int32_t rows;
    int32_t cols;
    WeightFormat format;
    ExpertTensor expert;
};

struct Transfer {
    std::vector<Copy> tensors;
    size_t bytes = 0;
};

struct ShardTransfer {
    std::array<Transfer, dep_ranks> ranks;
    std::vector<std::vector<float>> mixer_weights;
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    std::vector<std::unique_ptr<char[]>> output_weights;
#endif
};

float round_tf32(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    return std::bit_cast<float>((bits + 0x1000U) & 0xffffe000U);
}

void sum_mixer_streams(std::span<float> weights) {
    constexpr auto width = static_cast<size_t>(hidden_width);
    constexpr size_t stride = hc_streams * width;
    for (size_t row = 0; row < hc_coefficients; ++row) {
        const auto values = weights.subspan(row * stride, stride);
        for (size_t column = 0; column < width; ++column) {
            const float first = values[column] + values[width + column];
            const float third = first + values[(2 * width) + column];
            values[column] = third + values[(3 * width) + column];
        }
        std::fill(values.begin() + hidden_width, values.end(), 0.0F);
    }
}

std::string_view prepare_mixer(ShardTransfer& transfer, const std::string& name, Tensor tensor) {
    if (!name.starts_with("layers.") ||
        (!name.ends_with(".hc_attn_fn") && !name.ends_with(".hc_ffn_fn")))
        return tensor.data;
    if (name == "layers.1.hc_attn_fn" || name == "layers.14.hc_attn_fn")
        return tensor.data;
    constexpr size_t entries = static_cast<size_t>(hc_coefficients) * hc_streams * hidden_width;
    if (tensor.dtype != "F32" || tensor.rows != hc_coefficients ||
        tensor.cols != hc_streams * hidden_width)
        throw std::invalid_argument("Invalid checkpoint mHC mixer: " + name);
    auto& weights = transfer.mixer_weights.emplace_back(entries);
    std::memcpy(weights.data(), tensor.data.data(), tensor.data.size());
    if (name == "layers.0.hc_attn_fn")
        sum_mixer_streams(weights);
    else
        std::transform(weights.begin(), weights.end(), weights.begin(), round_tf32);
    return {reinterpret_cast<const char*>(weights.data()), tensor.data.size()};
}

size_t allocate_offset(size_t& total, size_t bytes) {
    if (bytes == 0)
        return 0;
    const size_t offset = (total + 255) & ~size_t{255};
    total = offset + bytes;
    return offset;
}

std::string_view slice_rows(Tensor tensor, size_t begin, size_t end) {
    const size_t stride = tensor.data.size() / static_cast<size_t>(tensor.rows);
    return tensor.data.substr(begin * stride, (end - begin) * stride);
}

Tensor read_scales(const json::Object& header, const std::string& name, std::string_view payload,
                   Tensor weight, WeightFormat format) {
    if (format != WeightFormat::mxfp4 && format != WeightFormat::mxfp8)
        return {};
    if (!name.ends_with(".weight"))
        throw std::invalid_argument("Invalid quantized checkpoint tensor name: " + name);
    const auto scale_name = name.substr(0, name.size() - 7) + ".scale";
    const Tensor scales = read_tensor(header, scale_name, payload);
    const int cols = format == WeightFormat::mxfp4 ? weight.cols * 2 : weight.cols;
    const int rows =
        format == WeightFormat::mxfp4 || engram_table(name) ? weight.rows : (weight.rows + 31) / 32;
    if (scales.dtype != "F8_E8M0" || scales.rows != rows || scales.cols != (cols + 31) / 32)
        throw std::invalid_argument("Invalid quantized checkpoint tensor scales: " + name);
    return scales;
}

#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
template <size_t tile_bytes> void transpose_output_tiles(std::string_view input, char* output) {
    constexpr size_t groups = 8;
    constexpr size_t group_tiles = 16;
    constexpr size_t row_bytes = groups * group_tiles * tile_bytes;
    for (size_t row = 0; row < input.size(); row += row_bytes) {
        for (size_t tile = 0; tile < groups * group_tiles; ++tile) {
            const size_t source = (tile % groups) * group_tiles + tile / groups;
            std::memcpy(output + row + tile * tile_bytes, input.data() + row + source * tile_bytes,
                        tile_bytes);
        }
    }
}

std::pair<std::string_view, std::string_view>
reorder_output_tiles(ShardTransfer& transfer, const std::string& name, Tensor weight,
                     WeightFormat format, std::string_view data, std::string_view scales) {
    if (!name.starts_with("layers.") || !name.ends_with(".attn.wo_a.weight"))
        return {data, scales};

    constexpr int32_t rows = 8192;
    constexpr int32_t columns = 4096;
    if (format != WeightFormat::mxfp8 || weight.rows != rows || weight.cols != columns)
        throw std::invalid_argument("Invalid fused target WO-A tensor: " + name);

    auto buffer = std::make_unique_for_overwrite<char[]>(data.size() + scales.size());
    auto* packed_scales = buffer.get() + data.size();
    transpose_output_tiles<32>(data, buffer.get());
    transpose_output_tiles<1>(scales, packed_scales);
    transfer.output_weights.push_back(std::move(buffer));
    return {{transfer.output_weights.back().get(), data.size()}, {packed_scales, scales.size()}};
}
#endif

void plan_tensor(ShardTransfer& transfer, const json::Object& header, const std::string& name,
                 std::string_view payload, bool native_ffn) {
    if (name.ends_with(".scale") && header.contains(name.substr(0, name.size() - 6) + ".weight"))
        return;
    const Tensor weight = read_tensor(header, name, payload);
    const auto format = weight_format(weight.dtype, name);
    const Tensor scale = read_scales(header, name, payload, weight, format);
    const auto prepared = prepare_mixer(transfer, name, weight);
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    const auto [prepared_data, prepared_scales] =
        reorder_output_tiles(transfer, name, weight, format, prepared, scale.data);
#else
    const auto prepared_data = prepared;
    const auto prepared_scales = scale.data;
#endif
    const auto expert = expert_tensor(name);
    const bool packed = native_ffn && !expert.layer.empty();
    const int cols = format == WeightFormat::mxfp4 ? weight.cols * 2 : weight.cols;
    for (int rank = 0; rank < dep_ranks; ++rank) {
        if (expert.owner >= 0 && expert.owner != rank)
            continue;
        size_t begin = 0;
        size_t end = weight.rows;
        auto data = prepared_data;
        auto scales = prepared_scales;
        if (engram_table(name)) {
            begin = size_t{static_cast<uint32_t>(weight.rows)} * rank / dep_ranks;
            end = size_t{static_cast<uint32_t>(weight.rows)} * (rank + 1) / dep_ranks;
            data = slice_rows(weight, begin, end);
            scales = slice_rows(scale, begin, end);
        }
        auto& plan = transfer.ranks[rank];
        const size_t offset = packed ? 0 : allocate_offset(plan.bytes, data.size());
        const size_t scale_offset = packed ? 0 : allocate_offset(plan.bytes, scales.size());
        plan.tensors.emplace_back(name, data, scales, offset, scale_offset,
                                  static_cast<int32_t>(end - begin), cols, format,
                                  packed ? expert : ExpertTensor{});
    }
}

std::pair<std::string_view, std::string_view> split_shard(std::string_view file) {
    if (file.size() < 8)
        throw std::invalid_argument("Truncated checkpoint shard");
    uint64_t length = 0;
    for (unsigned int i = 0; i < 8; ++i)
        length |= uint64_t{static_cast<uint8_t>(file[i])} << (i * 8);
    if (length == 0 || length > file.size() - 8 || length > 100000000)
        throw std::invalid_argument("Invalid checkpoint shard header length");
    return {file.substr(0, 8 + length), file.substr(8 + length)};
}

}

class WeightStorage {
  public:
    int device = -1;
    size_t bytes = 0;
    std::vector<DeviceBuffer> slabs;
    std::map<std::string, std::unique_ptr<MegaMoeWeights>, std::less<>> mega;
};

namespace {

void pack_expert(WeightStorage& storage, MegaMoeGroup& group, DeviceBuffer& staging,
                 const Copy& copy) {
    const auto& expert = copy.expert;
    const bool down = expert.projection == ExpertProjection::down;
    const auto format = expert.index < 0 ? WeightFormat::mxfp8 : WeightFormat::mxfp4;
    if (copy.format != format || copy.rows != (down ? hidden_width : 2304) ||
        copy.cols != (down ? 2304 : hidden_width))
        throw std::invalid_argument("Invalid DeepSeek expert tensor " + std::string(copy.name));
    auto bank = storage.mega.lower_bound(expert.layer);
    if (bank == storage.mega.end() || bank->first != expert.layer) {
        auto weights = std::make_unique<MegaMoeWeights>(storage.device, expert.count, group);
        storage.bytes += weights->bytes();
        bank = storage.mega.emplace_hint(bank, expert.layer, std::move(weights));
    }
    bank->second->upload(staging, expert.index, expert.projection, copy.data, copy.scales);
}

}

RankWeights::RankWeights() : storage_(std::make_unique<WeightStorage>()) {
}

RankWeights::~RankWeights() = default;
RankWeights::RankWeights(RankWeights&&) noexcept = default;
RankWeights& RankWeights::operator=(RankWeights&&) noexcept = default;

const Matrix& RankWeights::at(std::string_view name) const {
    if (const auto found = tensors_.find(name); found != tensors_.end())
        return found->second;
    throw std::out_of_range("Missing checkpoint tensor: " + std::string(name));
}

const MegaMoeWeights* RankWeights::mega_weights(std::string_view prefix) const noexcept {
    const auto entry = storage_->mega.find(prefix);
    return entry == storage_->mega.end() ? nullptr : entry->second.get();
}

size_t RankWeights::bytes() const noexcept {
    return storage_->bytes;
}

int RankWeights::device() const noexcept {
    return storage_->device;
}

Checkpoint::Checkpoint(const std::filesystem::path& directory,
                       const std::array<int, dep_ranks>& devices, bool load_draft,
                       bool enable_native_ffn) {
    const MappedFile config(directory / "config.json");
    const MappedFile index(directory / "model.safetensors.index.json");
    validate_config(config.bytes());
    const auto shards = read_index(index.bytes(), load_draft);
    if (enable_native_ffn && enable_megamoe(devices))
        mega_group_ = std::make_shared<MegaMoeGroup>(devices);
    std::array<DeviceBuffer, dep_ranks> staging;
    Digest digest;
    for (size_t rank = 0; rank < ranks_.size(); ++rank)
        ranks_[rank].storage_->device = devices[rank];
    for (const auto& [name, keys] : shards) {
        const MappedFile file(directory / name);
        const auto [raw, payload] = split_shard(file.bytes());
        digest.add(name);
        digest.add({"\0", 1});
        digest.add(raw);
        if (keys.empty())
            continue;
        const auto data = json::parse(raw.substr(8));
        const auto& header = object(data);
        ShardTransfer transfer;
        for (const auto& key : keys)
            plan_tensor(transfer, header, key, payload, mega_group_ != nullptr);
        for (size_t rank = 0; rank < ranks_.size(); ++rank) {
            auto& weights = ranks_[rank];
            auto& storage = *weights.storage_;
            const auto& plan = transfer.ranks[rank];
            if (plan.tensors.empty())
                continue;
            const DeviceGuard guard(storage.device);
            auto* base = plan.bytes == 0
                             ? nullptr
                             : static_cast<uint8_t*>(
                                   storage.slabs.emplace_back(storage.device, plan.bytes).data());
            for (const auto& copy : plan.tensors) {
                if (!copy.expert.layer.empty()) {
                    pack_expert(storage, *mega_group_, staging[rank], copy);
                    weights.tensors_.emplace(
                        copy.name, Matrix{nullptr, nullptr, copy.rows, copy.cols, copy.format});
                    continue;
                }
                auto* tensor = base + copy.offset;
                auto* scale = copy.scales.empty() ? nullptr : base + copy.scale_offset;
                check_cuda(
                    cudaMemcpy(tensor, copy.data.data(), copy.data.size(), cudaMemcpyHostToDevice),
                    "Load checkpoint tensor");
                if (scale != nullptr)
                    check_cuda(cudaMemcpy(scale, copy.scales.data(), copy.scales.size(),
                                          cudaMemcpyHostToDevice),
                               "Load checkpoint scales");
                weights.tensors_.emplace(copy.name,
                                         Matrix{tensor, scale, copy.rows, copy.cols, copy.format});
            }
            storage.bytes += plan.bytes;
        }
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
