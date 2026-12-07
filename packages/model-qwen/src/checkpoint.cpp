#include "sglang/checkpoint.h"

#include "sglang/json.h"
#include "sglang/model_qwen/detail/checkpoint_file.h"
#include "sglang/runtime/model/qwen_checkpoint.h"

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

namespace sglang {
namespace {

using Path = std::filesystem::path;
using TensorNames = std::set<std::string, std::less<>>;
using TensorMap = std::map<std::string, HostTensorView, std::less<>>;

constexpr std::size_t kMaxMeta = std::size_t{8} << 20;
constexpr std::size_t kMaxMap = std::numeric_limits<std::ptrdiff_t>::max();
constexpr std::size_t kPrefix = 8;

[[noreturn]] void bad(const Path& p, const std::string& msg) {
    throw std::runtime_error(p.string() + ": " + msg);
}
[[noreturn]] void syserr(const Path& p, const char* op) {
    throw std::system_error(errno, std::generic_category(), op + (" " + p.string()));
}

class Mapping {
  public:
    explicit Mapping(const Path& p, std::size_t limit = kMaxMap) {
        int const fd =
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
    const auto* wm = json::get(idx, "weight_map");
    const auto* ws = wm != nullptr ? wm->object() : nullptr;
    if (ws == nullptr || ws->empty())
        bad(p, ws == nullptr ? "expected a JSON object at weight_map" : "empty weight_map");
    std::map<std::string, TensorNames> shards;
    constexpr std::string_view kExt = ".safetensors";
    constexpr std::string_view kChars =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-";
    for (const auto& [name, val] : *ws) {
        const auto s = val.string();
        if (name.empty() || name.find('\0') != std::string::npos || name == "__metadata__" || !s ||
            s->size() <= kExt.size() || !s->ends_with(kExt) ||
            s->find_first_not_of(kChars) != std::string_view::npos) {
            bad(p, "invalid weight_map entry for " + name);
        }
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
    const auto& model = decoder::validate_qwen_text_config(read_json(cfg), cfg);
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
    decoder::validate_qwen_vision_config(read_json(p), p, text_model());
    constexpr auto pre = decoder::qwen_vision_tensor_prefix;
    int n = 0;
    for (auto it = storage_->tensors.lower_bound(pre);
         it != storage_->tensors.end() && std::string_view(it->first).starts_with(pre); ++it) {
        ++n;
    }
    if (n != decoder::qwen_vision_tensor_count)
        bad(p, "expected 333 indexed vision tensors");
}
}
