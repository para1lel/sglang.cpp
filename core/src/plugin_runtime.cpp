#include "sglang/core/detail/runtime_internal.h"
#include "sglang/json.h"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <tuple>
#include <unistd.h>
#include <unordered_set>
#include <utility>
namespace sglang::core::detail {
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
void populate_v2(Plugin& out, const SglangPluginV2* d, const fs::path& path) {
    if (d == nullptr || d->abi_version != SGLANG_PLUGIN_ABI_V2 ||
        d->struct_size < sizeof(SglangPluginV2) || d->name == nullptr || d->version == nullptr ||
        d->start == nullptr || d->stop == nullptr || d->get_capability == nullptr)
        throw std::runtime_error("Invalid V2 plugin descriptor: " + path.string());
    out.abi = SGLANG_PLUGIN_ABI_V2, out.v2 = d, out.name = d->name, out.version = d->version,
    out.flags = d->flags, out.usage = d->usage;
    for (std::size_t i = 0; i < d->provide_count; ++i) {
        if (d->provides == nullptr || d->provides[i].name == nullptr ||
            d->provides[i].version == nullptr)
            throw std::runtime_error("Invalid capability spec in " + out.name);
        out.provides.push_back({d->provides[i].name, d->provides[i].version});
    }
    for (std::size_t i = 0; i < d->dep_count; ++i) {
        if (d->deps == nullptr || d->deps[i].name == nullptr || d->deps[i].version_range == nullptr)
            throw std::runtime_error("Invalid dependency in " + out.name);
        out.deps.push_back({
            d->deps[i].name,
            d->deps[i].version_range,
            (d->deps[i].flags & SGLANG_DEP_OPTIONAL) != 0U,
        });
    }
}
void populate_v1(Plugin& out, const SglangPluginV1* d, const fs::path& path) {
    if (d == nullptr || d->abi_version != SGLANG_PLUGIN_ABI_V1 ||
        d->struct_size < sizeof(SglangPluginV1) || d->name == nullptr || d->version == nullptr ||
        d->start == nullptr || d->stop == nullptr || d->get_capability == nullptr)
        throw std::runtime_error("Invalid plugin descriptor: " + path.string());
    out.abi = SGLANG_PLUGIN_ABI_V1, out.v1 = d, out.name = d->name, out.version = d->version,
    out.usage = d->usage;
    for (std::size_t i = 0; i < d->capability_count; ++i) {
        if (d->capabilities == nullptr || d->capabilities[i].name == nullptr ||
            d->capabilities[i].version == nullptr)
            throw std::runtime_error("Invalid capability spec in " + out.name);
        out.provides.push_back({d->capabilities[i].name, d->capabilities[i].version});
    }
    for (std::size_t i = 0; i < d->dependency_count; ++i) {
        if (d->dependencies == nullptr || d->dependencies[i].name == nullptr ||
            d->dependencies[i].version_range == nullptr)
            throw std::runtime_error("Invalid dependency in " + out.name);
        out.deps.push_back({d->dependencies[i].name, d->dependencies[i].version_range, false});
    }
}
ManifestEntry parse_manifest_entry(const json::Value& item, const fs::path& base) {
    const auto* po = item.object();
    const auto ps = po != nullptr ? json::get_string(*po, "path") : std::nullopt;
    if (!ps || ps->empty())
        throw std::runtime_error("Manifest plugin entry missing path");
    ManifestEntry e{fs::path(*ps), {}, false};
    if (e.path.is_relative())
        e.path = base / e.path;
    if (const auto opt = json::get_boolean(*po, "optional"))
        e.optional = *opt;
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
    return e;
}
using ProvMap = std::unordered_map<Str, std::pair<std::size_t, Str>>;
ProvMap collect_providers(const std::vector<Plugin>& ps,
                          const std::unordered_map<Str, Builtin>& builtins) {
    ProvMap prov;
    std::set<Str> names;
    for (std::size_t i = 0; i < ps.size(); ++i) {
        if (!names.insert(ps[i].name).second)
            throw std::runtime_error("Duplicate plugin name: " + ps[i].name);
        for (const auto& cs : ps[i].provides) {
            if (builtins.contains(cs.name) ||
                !prov.emplace(cs.name, std::pair{i, cs.version}).second)
                throw std::runtime_error("Duplicate capability: " + cs.name);
        }
    }
    return prov;
}
void add_dep_edges(const std::vector<Plugin>& ps, const std::unordered_map<Str, Builtin>& builtins,
                   const ProvMap& prov, std::vector<std::vector<std::size_t>>& adj,
                   std::vector<std::size_t>& indeg) {
    for (std::size_t i = 0; i < ps.size(); ++i)
        for (const auto& dep : ps[i].deps) {
            if (const auto bi = builtins.find(dep.name); bi != builtins.end()) {
                if (!match_semver_range(bi->second.version, dep.range.c_str()))
                    throw std::runtime_error("Builtin version mismatch for " + dep.name);
                continue;
            }
            const auto pi = prov.find(dep.name);
            if (pi == prov.end()) {
                if (dep.optional)
                    continue;
                throw std::runtime_error("Unsatisfied dependency " + dep.name + " for " +
                                         ps[i].name);
            }
            if (!match_semver_range(pi->second.second, dep.range.c_str()))
                throw std::runtime_error("Version mismatch for dependency " + dep.name + " in " +
                                         ps[i].name);
            if (pi->second.first != i)
                adj[pi->second.first].push_back(i), ++indeg[i];
        }
}
void add_teardown_edges(const std::vector<Plugin>& plugins, const ResolvedMap& resolved_edges,
                        const std::unordered_map<Str, std::size_t>& cap_to_idx,
                        std::vector<std::vector<std::size_t>>& adj,
                        std::vector<std::size_t>& indeg) {
    for (std::size_t i = 0; i < plugins.size(); ++i) {
        std::unordered_set<std::size_t> providers;
        for (const auto& dep : plugins[i].deps)
            if (const auto it = cap_to_idx.find(dep.name); it != cap_to_idx.end())
                providers.insert(it->second);
        if (const auto rit = resolved_edges.find(plugins[i].name); rit != resolved_edges.end())
            for (const auto& cap : rit->second)
                if (const auto it = cap_to_idx.find(cap); it != cap_to_idx.end())
                    providers.insert(it->second);
        for (const auto prov : providers)
            if (prov != i)
                adj[prov].push_back(i), ++indeg[i];
    }
}
}
OpLockGuard::OpLockGuard(PluginRuntime::Impl& impl) : impl_(&impl), lock_(impl.op_mu) {
    impl_->op_owner.store(std::this_thread::get_id());
}
OpLockGuard::~OpLockGuard() {
    impl_->op_owner.store(std::thread::id{});
}
void DlClose::operator()(void* handle) const noexcept {
    if (handle != nullptr)
        dlclose(handle);
}
void set_err(SglangErrorV1* error, Sv message) noexcept {
    if (error == nullptr)
        return;
    const auto n = std::min(message.size(), sizeof(error->message) - 1);
    if (n > 0)
        std::memcpy(error->message, message.data(), n);
    error->message[n] = '\0';
}
Str err_str(const SglangErrorV1& error, const char* fallback) {
    return error.message[0] != '\0' ? Str(error.message) : Str(fallback);
}
bool match_semver_range(Sv version, const char* range) {
    const Sv rs(range);
    const auto v = parse_sv(version);
    if (!v)
        return false;
    for (std::size_t i = 0; i < rs.size();) {
        while (i < rs.size() && (rs[i] == ' ' || rs[i] == ','))
            ++i;
        const auto s = i;
        while (i < rs.size() && rs[i] != ' ' && rs[i] != ',')
            ++i;
        if (i > s && !match_comp(*v, rs.substr(s, i - s)))
            return false;
    }
    return true;
}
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
    out.reserve(arr->size());
    for (const auto& it : *arr)
        out.push_back(parse_manifest_entry(it, base));
    return out;
}
Plugin open_plugin(const ManifestEntry& entry) {
    const auto digest = sha256_file_hex(entry.path);
    const auto canon = canonical_plugin_path(entry.path);
    DlHandle h(dlopen(entry.path.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!h) {
        const char* de = dlerror();
        throw std::runtime_error("dlopen failed for " + entry.path.string() + ": " +
                                 (de != nullptr ? de : "unknown"));
    }
    Plugin out;
    out.lib = std::move(h), out.manifest_path = entry.path, out.canonical_path = canon,
    out.sha256 = digest, out.args = entry.args;
    if (auto e2 = reinterpret_cast<SglangPluginEntryV2>(dlsym(out.lib.get(), "sglang_plugin_v2"));
        e2 != nullptr) {
        populate_v2(out, e2(), entry.path);
        if ((out.flags & SGLANG_PLUGIN_FLAG_PIN_CUDA) != 0U)
            pin_cuda_runtime_libs();
        return out;
    }
    auto e1 = reinterpret_cast<SglangPluginEntryV1>(dlsym(out.lib.get(), "sglang_plugin_v1"));
    populate_v1(out, e1 != nullptr ? e1() : nullptr, entry.path);
    return out;
}
SglangPluginArgsV1 make_plugin_args(const Plugin& plugin,
                                    const std::vector<std::string>& global_args,
                                    std::vector<const char*>& storage) {
    storage.clear(), storage.push_back("sglang-server");
    for (const auto& s : plugin.args)
        storage.push_back(s.c_str());
    for (const auto& s : global_args)
        storage.push_back(s.c_str());
    return SglangPluginArgsV1{static_cast<int>(storage.size()), storage.data()};
}
std::vector<std::size_t> topo_sort(const std::vector<Plugin>& plugins,
                                   const std::unordered_map<Str, Builtin>& builtins) {
    const auto prov = collect_providers(plugins, builtins);
    std::vector<std::vector<std::size_t>> adj(plugins.size());
    std::vector<std::size_t> indeg(plugins.size(), 0);
    add_dep_edges(plugins, builtins, prov, adj, indeg);
    std::vector<std::size_t> ord;
    for (std::size_t i = 0; i < plugins.size(); ++i)
        if (indeg[i] == 0)
            ord.push_back(i);
    for (std::size_t qi = 0; qi < ord.size(); ++qi)
        for (const auto nxt : adj[ord[qi]])
            if (--indeg[nxt] == 0)
                ord.push_back(nxt);
    if (ord.size() != plugins.size())
        throw std::runtime_error("Cyclic plugin dependency graph");
    return ord;
}
std::vector<std::size_t> reverse_teardown_order(const std::vector<Plugin>& plugins,
                                                const std::vector<std::size_t>& base_order,
                                                const ResolvedMap& resolved_edges) {
    std::unordered_map<Str, std::size_t> cap_to_idx;
    for (std::size_t i = 0; i < plugins.size(); ++i)
        for (const auto& cs : plugins[i].provides)
            cap_to_idx.emplace(cs.name, i);
    std::vector<std::vector<std::size_t>> adj(plugins.size());
    std::vector<std::size_t> indeg(plugins.size(), 0);
    add_teardown_edges(plugins, resolved_edges, cap_to_idx, adj, indeg);
    std::vector<std::size_t> ord;
    ord.reserve(plugins.size());
    for (const auto idx : base_order)
        if (idx < plugins.size() && indeg[idx] == 0)
            ord.push_back(idx);
    for (std::size_t qi = 0; qi < ord.size(); ++qi)
        for (const auto nxt : adj[ord[qi]])
            if (--indeg[nxt] == 0)
                ord.push_back(nxt);
    if (ord.size() != plugins.size()) {
        std::vector<std::size_t> fallback(base_order.rbegin(), base_order.rend());
        return fallback;
    }
    return {ord.rbegin(), ord.rend()};
}
const char* state_name(std::int32_t state) noexcept {
    switch (state) {
    case SGLANG_HOST_STATE_STARTING:
        return "starting";
    case SGLANG_HOST_STATE_ACTIVE:
        return "active";
    case SGLANG_HOST_STATE_RELOADING:
        return "reloading";
    case SGLANG_HOST_STATE_DRAINING:
        return "draining";
    case SGLANG_HOST_STATE_STOPPING:
        return "stopping";
    default:
        return "unknown";
    }
}
}
namespace sglang::core {
namespace {
int host_resolve_cb(void* ctx, const char* name, SglangCapabilityV1* out, SglangErrorV1* err) {
    if (ctx == nullptr || name == nullptr || out == nullptr)
        return detail::set_err(err, "Invalid resolve arguments"), SGLANG_RESOLVE_ERROR;
    const auto& binding = *static_cast<detail::HostBinding*>(ctx);
    auto* impl = binding.impl;
    if (impl == nullptr)
        return detail::set_err(err, "Invalid host binding"), SGLANG_RESOLVE_ERROR;
    const std::scoped_lock lk(impl->cap_mu);
    const auto it = impl->caps.find(name);
    if (it == impl->caps.end())
        return SGLANG_RESOLVE_NOT_FOUND;
    impl->resolved_edges[binding.plugin_name].insert(name);
    *out = it->second;
    return SGLANG_RESOLVE_FOUND;
}
int host_track_cb(void* ctx, SglangCleanupV1 fn, void* cctx, SglangErrorV1* err) {
    if (ctx == nullptr || fn == nullptr)
        return detail::set_err(err, "Invalid track_cleanup call"), -1;
    auto& binding = *static_cast<detail::HostBinding*>(ctx);
    const std::scoped_lock lk(binding.cleanups_mu);
    return binding.cleanups.emplace_back(fn, cctx), 0;
}
void host_fatal_cb(void* ctx, const char* msg) {
    if (ctx == nullptr)
        return;
    if (auto* impl = static_cast<detail::HostBinding*>(ctx)->impl; impl != nullptr)
        impl->report_fatal(msg);
}
int host_control_cb(void* ctx, const char* op, SglangStringV1 payload, SglangByteSinkV2 sink,
                    void* sink_ctx, SglangErrorV1* err) {
    if (ctx == nullptr || op == nullptr)
        return detail::set_err(err, "Invalid control arguments"), SGLANG_CONTROL_INVALID;
    const auto& binding = *static_cast<detail::HostBinding*>(ctx);
    auto* impl = binding.impl;
    if (impl == nullptr)
        return detail::set_err(err, "Invalid host binding"), SGLANG_CONTROL_INVALID;
    if (impl->op_owner.load() == std::this_thread::get_id())
        return detail::set_err(err, "Re-entrant control call rejected"), SGLANG_CONTROL_BUSY;
    const std::string_view pv =
        payload.data != nullptr ? std::string_view(payload.data, payload.size) : std::string_view{};
    ControlResult result;
    const int rc = impl->control_dispatch({op, pv}, result, binding.plugin_name);
    if (rc != SGLANG_CONTROL_OK)
        return detail::set_err(err, result.error), rc;
    if (sink != nullptr && sink(sink_ctx, {result.response.data(), result.response.size()}) != 0)
        return detail::set_err(err, "Control response sink failed"), SGLANG_CONTROL_ERROR;
    return SGLANG_CONTROL_OK;
}
std::int32_t host_state_cb(void* ctx) {
    if (ctx == nullptr)
        return SGLANG_HOST_STATE_STOPPING;
    const auto* impl = static_cast<detail::HostBinding*>(ctx)->impl;
    return impl != nullptr ? impl->host_state.load() : SGLANG_HOST_STATE_STOPPING;
}
}
PluginRuntime::Impl::Impl()
    : fail_fd(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)),
      ctrl_fd(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {
    if (fail_fd < 0 || ctrl_fd < 0) {
        if (fail_fd >= 0)
            close(fail_fd);
        if (ctrl_fd >= 0)
            close(ctrl_fd);
        throw std::runtime_error("eventfd creation failed");
    }
}
PluginRuntime::Impl::~Impl() {
    const detail::OpLockGuard lk(*this);
    stop_all_locked();
    if (fail_fd >= 0)
        close(fail_fd);
    if (ctrl_fd >= 0)
        close(ctrl_fd);
}
void PluginRuntime::Impl::report_fatal(const char* message) noexcept {
    {
        const std::scoped_lock lk(fmu);
        if (!fail_msg)
            fail_msg = message != nullptr && message[0] != '\0' ? std::string(message)
                                                                : std::string("Fatal plugin error");
    }
    constexpr std::uint64_t kOne = 1;
    const auto ignored = write(fail_fd, &kOne, sizeof(kOne));
    (void)ignored;
}
void PluginRuntime::Impl::enqueue_control(std::string op, std::string payload) {
    {
        const std::scoped_lock lk(ctrl_mu);
        ctrl_queue.push_back({std::move(op), std::move(payload)});
    }
    constexpr std::uint64_t kOne = 1;
    const auto ignored = write(ctrl_fd, &kOne, sizeof(kOne));
    (void)ignored;
}
void PluginRuntime::Impl::drain_control_queue() {
    std::uint64_t count = 0;
    while (read(ctrl_fd, &count, sizeof(count)) > 0) {
    }
    for (;;) {
        detail::QueuedControl item;
        {
            const std::scoped_lock lk(ctrl_mu);
            if (ctrl_queue.empty())
                break;
            item = std::move(ctrl_queue.front());
            ctrl_queue.pop_front();
        }
        ControlResult res;
        if (control_dispatch({item.op, item.payload}, res, {}) != SGLANG_CONTROL_OK)
            std::cerr << "Async control error (" << item.op << "): " << res.error << "\n";
    }
}
std::shared_ptr<detail::HostBinding>
PluginRuntime::Impl::make_binding(const std::string& plugin_name) {
    auto b = std::make_shared<detail::HostBinding>();
    b->impl = this;
    b->plugin_name = plugin_name;
    b->v1 = {
        SGLANG_PLUGIN_ABI_V1, sizeof(SglangHostV1), b.get(),
        &host_resolve_cb,     &host_track_cb,       &host_fatal_cb,
    };
    b->v2 = {
        SGLANG_PLUGIN_ABI_V2, sizeof(SglangHostV2), b.get(),        &host_resolve_cb,
        &host_fatal_cb,       &host_control_cb,     &host_state_cb,
    };
    return b;
}
detail::ResolvedMap PluginRuntime::Impl::snapshot_resolved_edges() const {
    const std::scoped_lock lk(cap_mu);
    return resolved_edges;
}
void PluginRuntime::Impl::rebuild_cap_maps() {
    const std::scoped_lock lk(cap_mu);
    caps.clear(), cap_owner.clear(), cap_version.clear(), resolved_edges.clear();
    for (const auto& [k, b] : builtins)
        caps.emplace(k, b.cap), cap_version.emplace(k, b.version);
}
void PluginRuntime::Impl::start_plugin_locked(detail::Plugin& plugin) {
    std::vector<const char*> av;
    const auto pa = detail::make_plugin_args(plugin, global_args, av);
    plugin.binding = make_binding(plugin.name);
    SglangErrorV1 err{};
    const int rc = plugin.abi == SGLANG_PLUGIN_ABI_V2
                       ? plugin.v2->start(&plugin.binding->v2, &pa, &plugin.instance, &err)
                       : plugin.v1->start(&plugin.binding->v1, &pa, &plugin.instance, &err);
    if (rc != 0) {
        plugin.binding.reset();
        const std::scoped_lock lk(cap_mu);
        resolved_edges.erase(plugin.name);
        throw std::runtime_error("Plugin " + plugin.name + ": " +
                                 detail::err_str(err, "start failed"));
    }
    plugin.started = true, plugin.quiesced = false;
    try {
        for (const auto& cs : plugin.provides) {
            SglangCapabilityV1 cap{};
            SglangErrorV1 gerr{};
            const int grc =
                plugin.abi == SGLANG_PLUGIN_ABI_V2
                    ? plugin.v2->get_capability(plugin.instance, cs.name.c_str(), &cap, &gerr)
                    : plugin.v1->get_capability(plugin.instance, cs.name.c_str(), &cap, &gerr);
            if (grc != 0)
                throw std::runtime_error("Plugin " + plugin.name + " capability " + cs.name + ": " +
                                         detail::err_str(gerr, "get_capability failed"));
            const std::scoped_lock lk(cap_mu);
            caps.insert_or_assign(cs.name, cap);
            cap_owner.insert_or_assign(cs.name, plugin.name);
            cap_version.insert_or_assign(cs.name, cs.version);
        }
    } catch (...) {
        stop_plugin_locked(plugin);
        throw;
    }
}
void PluginRuntime::Impl::activate_plugin_locked(detail::Plugin& plugin) {
    if (!plugin.started || plugin.activated)
        return;
    if (plugin.abi == SGLANG_PLUGIN_ABI_V2 && plugin.v2->activate != nullptr) {
        SglangErrorV1 err{};
        if (plugin.v2->activate(plugin.instance, &err) != 0)
            throw std::runtime_error("Plugin " + plugin.name + ": " +
                                     detail::err_str(err, "activate failed"));
    }
    plugin.activated = true;
}
void PluginRuntime::Impl::quiesce_plugin_locked(detail::Plugin& plugin) {
    if (!plugin.started || plugin.quiesced)
        return;
    if (plugin.abi == SGLANG_PLUGIN_ABI_V2 && plugin.v2->quiesce != nullptr) {
        SglangErrorV1 err{};
        if (plugin.v2->quiesce(plugin.instance, &err) != 0)
            std::cerr << "Plugin quiesce error (" << plugin.name
                      << "): " << detail::err_str(err, "quiesce failed") << "\n";
    }
    plugin.quiesced = true, plugin.activated = false;
}
void PluginRuntime::Impl::stop_plugin_locked(detail::Plugin& plugin) {
    if (!plugin.started)
        return;
    {
        const std::scoped_lock lk(cap_mu);
        for (const auto& cs : plugin.provides)
            caps.erase(cs.name), cap_owner.erase(cs.name), cap_version.erase(cs.name);
        resolved_edges.erase(plugin.name);
    }
    SglangErrorV1 err{};
    const int rc = plugin.abi == SGLANG_PLUGIN_ABI_V2 ? plugin.v2->stop(plugin.instance, &err)
                                                      : plugin.v1->stop(plugin.instance, &err);
    if (rc != 0) {
        const auto msg =
            "Plugin stop error (" + plugin.name + "): " + detail::err_str(err, "stop failed");
        std::cerr << msg << "\n";
        plugin.skip_dlclose = true;
        report_fatal(msg.c_str());
    }
    if (plugin.binding) {
        std::vector<std::pair<SglangCleanupV1, void*>> cleanups;
        {
            const std::scoped_lock lk(plugin.binding->cleanups_mu);
            cleanups.swap(plugin.binding->cleanups);
        }
        for (const auto& [fn, cctx] : std::views::reverse(cleanups)) {
            SglangErrorV1 cerr{};
            if (fn(cctx, &cerr) != 0)
                std::cerr << "Plugin cleanup error (" << plugin.name
                          << "): " << detail::err_str(cerr, "cleanup failed") << "\n";
        }
        plugin.binding.reset();
    }
    plugin.instance = nullptr, plugin.started = false, plugin.activated = false;
}
void PluginRuntime::Impl::close_plugin_handle(detail::Plugin& plugin) noexcept {
    if (!plugin.lib)
        return;
    if (plugin.skip_dlclose || ((plugin.flags & SGLANG_PLUGIN_FLAG_NO_DLCLOSE) != 0U)) {
        const void* const leaked = plugin.lib.release();
        (void)leaked;
        return;
    }
    plugin.lib.reset();
}
void PluginRuntime::Impl::stop_all_locked() {
    host_state.store(SGLANG_HOST_STATE_STOPPING);
    const auto rev = detail::reverse_teardown_order(plugins, order, snapshot_resolved_edges());
    for (const auto idx : rev)
        quiesce_plugin_locked(plugins[idx]);
    for (const auto idx : rev)
        stop_plugin_locked(plugins[idx]);
    detail::pin_cuda_runtime_libs();
    for (const auto idx : rev)
        close_plugin_handle(plugins[idx]);
    for (auto& p : std::views::reverse(plugins))
        close_plugin_handle(p);
    rebuild_cap_maps();
    order.clear(), plugins.clear();
}
PluginRuntime::PluginRuntime() : impl_(std::make_unique<Impl>()) {
}
PluginRuntime::~PluginRuntime() = default;
void PluginRuntime::add_builtin(std::string capability, std::string version,
                                SglangCapabilityV1 cap) {
    const detail::OpLockGuard lk(*impl_);
    const std::scoped_lock clk(impl_->cap_mu);
    impl_->builtins[capability] = {version, cap};
    impl_->caps[capability] = cap;
    impl_->cap_version[std::move(capability)] = std::move(version);
}
void PluginRuntime::load(const std::string& manifest_path, const std::vector<std::string>& args) {
    const detail::OpLockGuard lk(*impl_);
    impl_->stop_all_locked();
    impl_->host_state.store(SGLANG_HOST_STATE_STARTING);
    impl_->manifest_path = manifest_path, impl_->global_args = args;
    try {
        for (const auto& e : detail::load_manifest(manifest_path)) {
            if (e.optional && !std::filesystem::exists(e.path))
                continue;
            impl_->plugins.push_back(detail::open_plugin(e));
        }
        impl_->order = detail::topo_sort(impl_->plugins, impl_->builtins);
        std::vector<const char*> av;
        for (const auto idx : impl_->order) {
            const auto& p = impl_->plugins[idx];
            const auto validate =
                p.abi == SGLANG_PLUGIN_ABI_V2 ? p.v2->validate_args : p.v1->validate_args;
            if (validate == nullptr)
                continue;
            const auto pa = detail::make_plugin_args(p, impl_->global_args, av);
            SglangErrorV1 err{};
            if (validate(&pa, &err) != 0)
                throw std::runtime_error(detail::err_str(err, "Invalid plugin arguments"));
        }
        for (const auto idx : impl_->order)
            impl_->start_plugin_locked(impl_->plugins[idx]);
        for (const auto idx : impl_->order)
            PluginRuntime::Impl::activate_plugin_locked(impl_->plugins[idx]);
        ++impl_->current_epoch;
        impl_->host_state.store(SGLANG_HOST_STATE_ACTIVE);
    } catch (...) {
        impl_->stop_all_locked();
        throw;
    }
}
void PluginRuntime::activate() {
    const detail::OpLockGuard lk(*impl_);
    for (const auto idx : impl_->order)
        PluginRuntime::Impl::activate_plugin_locked(impl_->plugins[idx]);
    impl_->host_state.store(SGLANG_HOST_STATE_ACTIVE);
}
void PluginRuntime::quiesce() {
    const detail::OpLockGuard lk(*impl_);
    impl_->host_state.store(SGLANG_HOST_STATE_DRAINING);
    const auto rev = detail::reverse_teardown_order(impl_->plugins, impl_->order,
                                                    impl_->snapshot_resolved_edges());
    for (const auto idx : rev)
        PluginRuntime::Impl::quiesce_plugin_locked(impl_->plugins[idx]);
}
std::optional<SglangCapabilityV1> PluginRuntime::resolve(std::string_view capability) const {
    const std::scoped_lock lk(impl_->cap_mu);
    const auto it = impl_->caps.find(std::string(capability));
    return it == impl_->caps.end() ? std::nullopt : std::optional{it->second};
}
std::vector<LoadedPlugin> PluginRuntime::plugins() const {
    const detail::OpLockGuard lk(*impl_);
    std::vector<LoadedPlugin> out;
    out.reserve(impl_->order.size());
    for (const auto idx : impl_->order)
        out.push_back(
            {impl_->plugins[idx].name, impl_->plugins[idx].version, impl_->plugins[idx].abi});
    return out;
}
std::uint64_t PluginRuntime::epoch() const noexcept {
    const detail::OpLockGuard lk(*impl_);
    return impl_->current_epoch;
}
std::int32_t PluginRuntime::state() const noexcept {
    return impl_->host_state.load();
}
bool PluginRuntime::ready() const noexcept {
    if (impl_->host_state.load() != SGLANG_HOST_STATE_ACTIVE)
        return false;
    const detail::OpLockGuard lk(*impl_);
    return std::ranges::all_of(impl_->order, [&](std::size_t idx) {
        const auto& p = impl_->plugins[idx];
        return p.started && (p.abi != SGLANG_PLUGIN_ABI_V2 || p.v2->ready == nullptr ||
                             p.v2->ready(p.instance) != 0);
    });
}
int PluginRuntime::control_fd() const noexcept {
    return impl_->ctrl_fd;
}
void PluginRuntime::drain_control_queue() {
    impl_->drain_control_queue();
}
int PluginRuntime::failure_fd() const noexcept {
    return impl_->fail_fd;
}
void PluginRuntime::report_fatal(const char* message) noexcept {
    impl_->report_fatal(message);
}
std::optional<std::string> PluginRuntime::failure_message() const {
    const std::scoped_lock lk(impl_->fmu);
    return impl_->fail_msg;
}
void PluginRuntime::stop() {
    const detail::OpLockGuard lk(*impl_);
    impl_->stop_all_locked();
}
std::string PluginRuntime::default_manifest_path() {
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    return (!ec && !exe.empty() ? exe.parent_path() / "runtime.json"
                                : std::filesystem::path("runtime.json"))
        .string();
}
void PluginRuntime::print_plugin_usage(const std::string& manifest_path) {
    try {
        for (const auto& e : detail::load_manifest(manifest_path)) {
            if (e.optional && !std::filesystem::exists(e.path))
                continue;
            auto p = detail::open_plugin(e);
            if (p.usage != nullptr && p.usage[0] != '\0')
                std::cout << p.usage;
            detail::pin_cuda_runtime_libs();
            PluginRuntime::Impl::close_plugin_handle(p);
        }
    } catch (const std::exception& e) {
        std::cerr << "Usage probe skipped: " << e.what() << "\n";
    }
}
}
