#include "sglang/core/plugin_runtime.h"
#include "sglang/json.h"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <utility>
namespace sglang::core {
namespace {
namespace fs = std::filesystem;
using Str = std::string;
using Sv = std::string_view;
using Ver = std::tuple<int, int, int>;
bool parse_u(Sv s, int& v) {
    int x = 0;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), x);
    if (s.empty() || ec != std::errc{} || p != s.data() + s.size() || x < 0)
        return false;
    return v = x, true;
}
std::optional<Ver> parse_sv(Sv s) {
    const auto a = s.find('.');
    const auto b = a == Sv::npos ? Sv::npos : s.find('.', a + 1);
    int mj = 0;
    int mn = 0;
    int pt = 0;
    if (a == Sv::npos || b == Sv::npos || !parse_u(s.substr(0, a), mj) ||
        !parse_u(s.substr(a + 1, b - a - 1), mn) || !parse_u(s.substr(b + 1), pt))
        return std::nullopt;
    return Ver{mj, mn, pt};
}
bool match_comp(const Ver& v, Sv c) {
    if (c.empty() || c == "*")
        return true;
    std::size_t op = 0;
    if (c.starts_with(">=") || c.starts_with("<="))
        op = 2;
    else if (Sv("^~><=").contains(c[0]))
        op = 1;
    const auto b = parse_sv(c.substr(op));
    if (!b)
        return false;
    if (op == 0 || c.starts_with('='))
        return v == *b;
    if (c.starts_with(">="))
        return v >= *b;
    if (c.starts_with("<="))
        return v <= *b;
    if (c.starts_with('>'))
        return v > *b;
    if (c.starts_with('<'))
        return v < *b;
    const auto [mj, mn, pt] = *b;
    if (c[0] == '~')
        return v >= *b && v < Ver{mj, mn + 1, 0};
    if (mj > 0)
        return v >= *b && v < Ver{mj + 1, 0, 0};
    if (mn > 0)
        return v >= *b && v < Ver{0, mn + 1, 0};
    return v >= *b && v < Ver{0, 0, pt + 1};
}
bool match_range(Sv ver, const char* range_c) {
    const Sv range(range_c);
    const auto v = parse_sv(ver);
    if (!v)
        return false;
    for (std::size_t i = 0; i < range.size();) {
        while (i < range.size() && (range[i] == ' ' || range[i] == ','))
            ++i;
        const auto s = i;
        while (i < range.size() && range[i] != ' ' && range[i] != ',')
            ++i;
        if (i > s && !match_comp(*v, range.substr(s, i - s)))
            return false;
    }
    return true;
}
void set_err(SglangErrorV1* e, Sv msg) {
    if (e == nullptr)
        return;
    const auto n = std::min(msg.size(), sizeof(e->message) - 1);
    std::memcpy(e->message, msg.data(), n), e->message[n] = '\0';
}
Str err_str(const SglangErrorV1& e, const char* fb) {
    return e.message[0] != '\0' ? Str(e.message) : Str(fb);
}
struct DlClose {
    void operator()(void* h) const noexcept {
        if (h != nullptr)
            dlclose(h);
    }
};
using DlHandle = std::unique_ptr<void, DlClose>;
struct ManifestEntry {
    fs::path path;
    std::vector<Str> args;
};
std::vector<ManifestEntry> load_manifest(const Str& path) {
    const std::ifstream f(path);
    if (!f)
        throw std::runtime_error("Unable to open plugin manifest: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    const auto root = json::parse(ss.str());
    const auto* obj = root.object();
    const auto* pv = obj != nullptr ? json::get(*obj, "plugins") : nullptr;
    const auto* arr = pv != nullptr ? pv->array() : nullptr;
    if (arr == nullptr)
        throw std::runtime_error("Plugin manifest must contain a plugins array");
    const auto base = fs::path(path).parent_path();
    std::vector<ManifestEntry> out;
    for (const auto& it : *arr) {
        const auto* po = it.object();
        const auto ps = po != nullptr ? json::get_string(*po, "path") : std::nullopt;
        if (!ps || ps->empty())
            throw std::runtime_error("Manifest plugin entry missing path");
        ManifestEntry e{fs::path(*ps), {}};
        if (e.path.is_relative())
            e.path = base / e.path;
        if (const auto* av = json::get(*po, "args")) {
            const auto* aa = av->array();
            if (aa == nullptr)
                throw std::runtime_error("Manifest plugin args must be an array");
            for (const auto& a : *aa) {
                const auto as = a.string();
                if (!as)
                    throw std::runtime_error("Manifest plugin arg must be a string");
                e.args.emplace_back(*as);
            }
        }
        out.push_back(std::move(e));
    }
    return out;
}
struct Plugin {
    DlHandle lib;
    const SglangPluginV1* desc = nullptr;
    std::vector<Str> args;
    void* instance = nullptr;
    bool started = false;
    std::vector<std::pair<SglangCleanupV1, void*>> cleanups;
};
Plugin open_plugin(const ManifestEntry& e) {
    DlHandle h(dlopen(e.path.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!h) {
        const char* de = dlerror();
        throw std::runtime_error("dlopen failed for " + e.path.string() + ": " +
                                 (de != nullptr ? de : "unknown"));
    }
    auto entry = reinterpret_cast<SglangPluginEntryV1>(dlsym(h.get(), "sglang_plugin_v1"));
    const auto* d = entry != nullptr ? entry() : nullptr;
    if (d == nullptr || d->abi_version != SGLANG_PLUGIN_ABI_V1 ||
        d->struct_size < sizeof(SglangPluginV1) || d->name == nullptr || d->version == nullptr ||
        d->start == nullptr || d->stop == nullptr || d->get_capability == nullptr)
        throw std::runtime_error("Invalid plugin descriptor: " + e.path.string());
    return {std::move(h), d, e.args, nullptr, false, {}};
}
struct Builtin {
    Str version;
    SglangCapabilityV1 cap{};
};
using ProvMap = std::unordered_map<Str, std::pair<std::size_t, Str>>;
ProvMap collect_providers(const std::vector<Plugin>& ps,
                          const std::unordered_map<Str, Builtin>& builtins) {
    ProvMap prov;
    for (std::size_t i = 0; i < ps.size(); ++i)
        for (std::size_t c = 0; c < ps[i].desc->capability_count; ++c) {
            const auto& cs = ps[i].desc->capabilities[c];
            if (cs.name == nullptr || cs.version == nullptr)
                throw std::runtime_error("Invalid capability spec in " + Str(ps[i].desc->name));
            if (builtins.contains(cs.name) ||
                !prov.emplace(cs.name, std::pair{i, cs.version}).second)
                throw std::runtime_error("Duplicate capability: " + Str(cs.name));
        }
    return prov;
}
void add_dep_edges(const std::vector<Plugin>& ps, const std::unordered_map<Str, Builtin>& builtins,
                   const ProvMap& prov, std::vector<std::vector<std::size_t>>& adj,
                   std::vector<std::size_t>& indeg) {
    for (std::size_t i = 0; i < ps.size(); ++i)
        for (std::size_t d = 0; d < ps[i].desc->dependency_count; ++d) {
            const auto& dep = ps[i].desc->dependencies[d];
            if (dep.name == nullptr || dep.version_range == nullptr)
                throw std::runtime_error("Invalid dependency in " + Str(ps[i].desc->name));
            if (const auto bi = builtins.find(dep.name); bi != builtins.end()) {
                if (!match_range(bi->second.version, dep.version_range))
                    throw std::runtime_error("Builtin version mismatch for " + Str(dep.name));
                continue;
            }
            const auto pi = prov.find(dep.name);
            if (pi == prov.end() || !match_range(pi->second.second, dep.version_range))
                throw std::runtime_error("Unsatisfied dependency " + Str(dep.name) + " for " +
                                         ps[i].desc->name);
            if (pi->second.first != i)
                adj[pi->second.first].push_back(i), ++indeg[i];
        }
}
std::vector<std::size_t> topo_sort(const std::vector<Plugin>& ps,
                                   const std::unordered_map<Str, Builtin>& builtins) {
    const auto prov = collect_providers(ps, builtins);
    std::vector<std::vector<std::size_t>> adj(ps.size());
    std::vector<std::size_t> indeg(ps.size(), 0);
    add_dep_edges(ps, builtins, prov, adj, indeg);
    std::vector<std::size_t> ord;
    for (std::size_t i = 0; i < ps.size(); ++i)
        if (indeg[i] == 0)
            ord.push_back(i);
    for (std::size_t qi = 0; qi < ord.size(); ++qi)
        for (const auto nxt : adj[ord[qi]])
            if (--indeg[nxt] == 0)
                ord.push_back(nxt);
    if (ord.size() != ps.size())
        throw std::runtime_error("Cyclic plugin dependency graph");
    return ord;
}
}
struct PluginRuntime::Impl {
    std::unordered_map<Str, Builtin> builtins;
    std::unordered_map<Str, SglangCapabilityV1> caps;
    std::vector<Plugin> plugins;
    std::vector<std::size_t> order;
    Plugin* cur = nullptr;
    int fail_fd = -1;
    mutable std::mutex fmu;
    std::optional<Str> fail_msg;
    Impl() : fail_fd(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {
        if (fail_fd < 0)
            throw std::runtime_error("eventfd creation failed");
    }
    ~Impl() {
        stop();
        if (fail_fd >= 0)
            close(fail_fd);
    }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;
    void report_fatal(const char* msg) noexcept {
        {
            const std::scoped_lock lk(fmu);
            if (!fail_msg)
                fail_msg = msg != nullptr && msg[0] != '\0' ? Str(msg) : Str("Fatal plugin error");
        }
        constexpr std::uint64_t kOne = 1;
        const auto ignored = write(fail_fd, &kOne, sizeof(kOne));
        (void)ignored;
    }
    static int host_resolve(void* ctx, const char* name, SglangCapabilityV1* out,
                            SglangErrorV1* err) {
        if (ctx == nullptr || name == nullptr || out == nullptr)
            return set_err(err, "Invalid resolve arguments"), SGLANG_RESOLVE_ERROR;
        const auto& m = static_cast<Impl*>(ctx)->caps;
        const auto it = m.find(name);
        if (it == m.end())
            return SGLANG_RESOLVE_NOT_FOUND;
        *out = it->second;
        return SGLANG_RESOLVE_FOUND;
    }
    static int host_track(void* ctx, SglangCleanupV1 fn, void* cctx, SglangErrorV1* err) {
        const auto* s = static_cast<const Impl*>(ctx);
        if (s == nullptr || fn == nullptr || s->cur == nullptr)
            return set_err(err, "Invalid track_cleanup call"), -1;
        return s->cur->cleanups.emplace_back(fn, cctx), 0;
    }
    static void host_fatal(void* ctx, const char* msg) {
        if (ctx != nullptr)
            static_cast<Impl*>(ctx)->report_fatal(msg);
    }
    SglangHostV1 host() noexcept {
        return {
            SGLANG_PLUGIN_ABI_V1, sizeof(SglangHostV1), this,
            &host_resolve,        &host_track,          &host_fatal,
        };
    }
    void stop() {
        for (const auto idx : std::views::reverse(order)) {
            auto& p = plugins[idx];
            if (!p.started)
                continue;
            SglangErrorV1 err{};
            if (p.desc->stop(p.instance, &err) != 0)
                std::cerr << "Plugin stop error (" << p.desc->name
                          << "): " << err_str(err, "stop failed") << "\n";
            for (const auto& [fn, cctx] : std::views::reverse(p.cleanups)) {
                SglangErrorV1 cerr{};
                if (fn(cctx, &cerr) != 0)
                    std::cerr << "Plugin cleanup error (" << p.desc->name
                              << "): " << err_str(cerr, "cleanup failed") << "\n";
            }
            p.cleanups.clear(), p.instance = nullptr, p.started = false;
        }
        caps.clear();
        for (const auto& [k, b] : builtins)
            caps.emplace(k, b.cap);
        order.clear(), plugins.clear();
    }
};
PluginRuntime::PluginRuntime() : impl_(std::make_unique<Impl>()) {
}
PluginRuntime::~PluginRuntime() = default;
void PluginRuntime::add_builtin(Str capability, Str version, SglangCapabilityV1 cap) {
    impl_->builtins[capability] = {std::move(version), cap};
    impl_->caps[std::move(capability)] = cap;
}
void PluginRuntime::load(const Str& manifest_path, const std::vector<Str>& args) {
    impl_->stop();
    for (const auto& e : load_manifest(manifest_path))
        impl_->plugins.push_back(open_plugin(e));
    impl_->order = topo_sort(impl_->plugins, impl_->builtins);
    std::vector<const char*> av;
    const auto mk_args = [&](const Plugin& p) {
        av.clear(), av.push_back("sglang-server");
        for (const auto& s : p.args)
            av.push_back(s.c_str());
        for (const auto& s : args)
            av.push_back(s.c_str());
        return SglangPluginArgsV1{static_cast<int>(av.size()), av.data()};
    };
    for (const auto idx : impl_->order)
        if (const auto& p = impl_->plugins[idx]; p.desc->validate_args != nullptr) {
            const auto pa = mk_args(p);
            SglangErrorV1 err{};
            if (p.desc->validate_args(&pa, &err) != 0)
                throw std::runtime_error(err_str(err, "Invalid plugin arguments"));
        }
    const auto h = impl_->host();
    try {
        for (const auto idx : impl_->order) {
            auto& p = impl_->plugins[idx];
            const auto pa = mk_args(p);
            SglangErrorV1 err{};
            impl_->cur = &p;
            const int rc = p.desc->start(&h, &pa, &p.instance, &err);
            impl_->cur = nullptr;
            if (rc != 0)
                throw std::runtime_error("Plugin " + Str(p.desc->name) + ": " +
                                         err_str(err, "start failed"));
            p.started = true;
            for (std::size_t c = 0; c < p.desc->capability_count; ++c) {
                const char* cname = p.desc->capabilities[c].name;
                SglangCapabilityV1 cap{};
                SglangErrorV1 gerr{};
                if (p.desc->get_capability(p.instance, cname, &cap, &gerr) != 0)
                    throw std::runtime_error("Plugin " + Str(p.desc->name) + " capability " +
                                             cname + ": " + err_str(gerr, "get_capability failed"));
                impl_->caps.emplace(cname, cap);
            }
        }
    } catch (...) {
        impl_->stop();
        throw;
    }
}
std::optional<SglangCapabilityV1> PluginRuntime::resolve(Sv capability) const {
    const auto it = impl_->caps.find(Str(capability));
    return it == impl_->caps.end() ? std::nullopt : std::optional{it->second};
}
std::vector<LoadedPlugin> PluginRuntime::plugins() const {
    std::vector<LoadedPlugin> out;
    out.reserve(impl_->order.size());
    for (const auto idx : impl_->order)
        out.push_back({impl_->plugins[idx].desc->name, impl_->plugins[idx].desc->version});
    return out;
}
int PluginRuntime::failure_fd() const noexcept {
    return impl_->fail_fd;
}
void PluginRuntime::report_fatal(const char* message) noexcept {
    impl_->report_fatal(message);
}
std::optional<Str> PluginRuntime::failure_message() const {
    const std::scoped_lock lk(impl_->fmu);
    return impl_->fail_msg;
}
void PluginRuntime::stop() {
    impl_->stop();
}
Str PluginRuntime::default_manifest_path() {
    std::error_code ec;
    const auto exe = fs::read_symlink("/proc/self/exe", ec);
    return (!ec && !exe.empty() ? exe.parent_path() / "runtime.json" : fs::path("runtime.json"))
        .string();
}
void PluginRuntime::print_plugin_usage(const Str& manifest_path) {
    try {
        for (const auto& e : load_manifest(manifest_path))
            if (const auto p = open_plugin(e); p.desc->usage != nullptr && p.desc->usage[0] != '\0')
                std::cout << p.desc->usage;
    } catch (const std::exception& e) {
        std::cerr << "Usage probe skipped: " << e.what() << "\n";
    }
}
}
