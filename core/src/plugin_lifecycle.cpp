#include "sglang/core/detail/runtime_internal.h"
#include "sglang/json.h"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <ranges>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
namespace sglang::core::detail {
namespace {
void validate_plugin_args(const Plugin& p, const std::vector<std::string>& global_args) {
    if (p.v2->validate_args == nullptr)
        return;
    std::vector<const char*> av;
    const auto pa = make_plugin_args(p, global_args, av);
    SglangErrorV1 err{};
    if (p.v2->validate_args(&pa, &err) != 0)
        throw std::runtime_error(err_str(err, "Invalid plugin arguments"));
}
bool consumer_uses_caps(const Plugin& consumer, const std::vector<CapSpec>& provider_caps,
                        const ResolvedMap& resolved_edges) {
    const auto rit = resolved_edges.find(consumer.name);
    for (const auto& cap : provider_caps) {
        if (rit != resolved_edges.end() && rit->second.contains(cap.name))
            return true;
        for (const auto& dep : consumer.deps)
            if (dep.name == cap.name)
                return true;
    }
    return false;
}
std::unordered_set<std::size_t> collect_dependents(const std::vector<Plugin>& plugins,
                                                   std::size_t root,
                                                   const ResolvedMap& resolved_edges) {
    std::unordered_set<std::size_t> closure{root};
    bool grew = true;
    while (grew) {
        grew = false;
        for (std::size_t i = 0; i < plugins.size(); ++i) {
            if (closure.contains(i))
                continue;
            for (const auto dep_idx : closure)
                if (consumer_uses_caps(plugins[i], plugins[dep_idx].provides, resolved_edges)) {
                    closure.insert(i), grew = true;
                    break;
                }
        }
    }
    return closure;
}
struct CandidatePlan {
    ManifestEntry entry;
    std::string canonical_path;
    std::string sha256;
    std::optional<std::size_t> matched_old;
    std::optional<std::size_t> reopen_old;
    std::optional<Plugin> opened;
    bool needs_reopen = false;
};
class PlanCleanupGuard {
  public:
    explicit PlanCleanupGuard(std::vector<CandidatePlan>& plans) : plans_(&plans) {
    }
    ~PlanCleanupGuard() {
        if (plans_ == nullptr)
            return;
        pin_cuda_runtime_libs();
        for (auto& cp : std::views::reverse(*plans_))
            if (cp.opened.has_value())
                PluginRuntime::Impl::close_plugin_handle(*cp.opened);
    }
    PlanCleanupGuard(const PlanCleanupGuard&) = delete;
    PlanCleanupGuard& operator=(const PlanCleanupGuard&) = delete;
    PlanCleanupGuard(PlanCleanupGuard&&) = delete;
    PlanCleanupGuard& operator=(PlanCleanupGuard&&) = delete;
    void disarm() noexcept {
        plans_ = nullptr;
    }

  private:
    std::vector<CandidatePlan>* plans_;
};
const Plugin& plan_plugin(const CandidatePlan& cp, const std::vector<Plugin>& old_plugins) {
    if (cp.opened.has_value())
        return *cp.opened;
    if (cp.matched_old.has_value())
        return old_plugins[*cp.matched_old];
    if (cp.reopen_old.has_value())
        return old_plugins[*cp.reopen_old];
    throw std::logic_error("Invalid candidate plan");
}
using PlanProvMap = std::unordered_map<std::string, std::pair<std::size_t, std::string>>;
PlanProvMap collect_plan_providers(const std::vector<CandidatePlan>& plans,
                                   const std::vector<Plugin>& old_plugins) {
    PlanProvMap prov;
    std::set<std::string> names;
    for (std::size_t i = 0; i < plans.size(); ++i) {
        const auto& p = plan_plugin(plans[i], old_plugins);
        if (!names.insert(p.name).second)
            throw std::runtime_error("Duplicate plugin name: " + p.name);
        for (const auto& cs : p.provides)
            if (!prov.emplace(cs.name, std::pair{i, cs.version}).second)
                throw std::runtime_error("Duplicate capability: " + cs.name);
    }
    return prov;
}
void add_plan_edges(const std::vector<CandidatePlan>& plans, const std::vector<Plugin>& old_plugins,
                    const PlanProvMap& prov, std::vector<std::vector<std::size_t>>& adj,
                    std::vector<std::size_t>& indeg) {
    for (std::size_t i = 0; i < plans.size(); ++i) {
        const auto& p = plan_plugin(plans[i], old_plugins);
        for (const auto& dep : p.deps) {
            const auto pi = prov.find(dep.name);
            if (pi == prov.end()) {
                if (dep.optional)
                    continue;
                throw std::runtime_error("Unsatisfied dependency " + dep.name + " for " + p.name);
            }
            if (!match_semver_range(pi->second.second, dep.range.c_str()))
                throw std::runtime_error("Version mismatch for dependency " + dep.name + " in " +
                                         p.name);
            if (pi->second.first != i)
                adj[pi->second.first].push_back(i), ++indeg[i];
        }
    }
}
std::vector<std::size_t> topo_sort_plans(const std::vector<CandidatePlan>& plans,
                                         const std::vector<Plugin>& old_plugins) {
    const auto prov = collect_plan_providers(plans, old_plugins);
    std::vector<std::vector<std::size_t>> adj(plans.size());
    std::vector<std::size_t> indeg(plans.size(), 0);
    add_plan_edges(plans, old_plugins, prov, adj, indeg);
    std::vector<std::size_t> ord;
    for (std::size_t i = 0; i < plans.size(); ++i)
        if (indeg[i] == 0)
            ord.push_back(i);
    for (std::size_t qi = 0; qi < ord.size(); ++qi)
        for (const auto nxt : adj[ord[qi]])
            if (--indeg[nxt] == 0)
                ord.push_back(nxt);
    if (ord.size() != plans.size())
        throw std::runtime_error("Cyclic plugin dependency graph");
    return ord;
}
bool old_plugin_dirty(const Plugin& op, const std::unordered_map<std::string, bool>& cap_dirty,
                      const ResolvedMap& resolved_edges) {
    for (const auto& dep : op.deps)
        if (const auto it = cap_dirty.find(dep.name); it != cap_dirty.end() && it->second)
            return true;
    const auto rit = resolved_edges.find(op.name);
    if (rit == resolved_edges.end())
        return false;
    return std::ranges::any_of(rit->second, [&](const std::string& rc) {
        const auto it = cap_dirty.find(rc);
        return it == cap_dirty.end() || it->second;
    });
}
void propagate_dirty(std::vector<CandidatePlan>& plans, const std::vector<std::size_t>& ord,
                     const std::vector<Plugin>& old_plugins, const ResolvedMap& resolved_edges) {
    std::unordered_map<std::string, bool> cap_dirty;
    for (const auto idx : ord) {
        auto& cp = plans[idx];
        bool dirty = !cp.matched_old.has_value();
        if (!dirty &&
            old_plugin_dirty(old_plugins[cp.matched_old.value()], cap_dirty, resolved_edges)) {
            dirty = true;
            cp.reopen_old = cp.matched_old;
            cp.matched_old.reset();
            cp.needs_reopen = true;
        }
        for (const auto& cs : plan_plugin(cp, old_plugins).provides)
            cap_dirty[cs.name] = dirty;
    }
}
std::vector<CandidatePlan> build_reload_plans(const std::string& target_manifest,
                                              const std::vector<Plugin>& old_plugins) {
    std::vector<CandidatePlan> plans;
    PlanCleanupGuard guard(plans);
    for (const auto& e : load_manifest(target_manifest)) {
        if (e.optional && !std::filesystem::exists(e.path))
            continue;
        CandidatePlan cp{
            e,
            canonical_plugin_path(e.path),
            sha256_file_hex(e.path),
            std::nullopt,
            std::nullopt,
            std::nullopt,
            false,
        };
        for (std::size_t i = 0; i < old_plugins.size(); ++i) {
            if (old_plugins[i].canonical_path != cp.canonical_path)
                continue;
            if (old_plugins[i].sha256 == cp.sha256 && old_plugins[i].args == cp.entry.args)
                cp.matched_old = i;
            else
                cp.reopen_old = i, cp.needs_reopen = true;
            break;
        }
        if (!cp.matched_old.has_value() && !cp.needs_reopen)
            cp.opened = open_plugin(cp.entry);
        plans.push_back(std::move(cp));
    }
    guard.disarm();
    return plans;
}
std::vector<std::string> parse_string_array(const json::Object& obj, std::string_view key) {
    std::vector<std::string> out;
    const auto* v = json::get(obj, key);
    if (v == nullptr)
        return out;
    const auto* arr = v->array();
    if (arr == nullptr)
        throw std::invalid_argument("Expected array for " + std::string(key));
    for (const auto& item : *arr) {
        const auto s = item.string();
        if (!s)
            throw std::invalid_argument("Expected string element in " + std::string(key));
        out.emplace_back(*s);
    }
    return out;
}
void teardown_subset(PluginRuntime::Impl& impl, std::vector<Plugin>& list,
                     const std::vector<std::size_t>& reverse_indices) {
    for (const auto idx : reverse_indices)
        PluginRuntime::Impl::quiesce_plugin_locked(list[idx]);
    for (const auto idx : reverse_indices)
        impl.stop_plugin_locked(list[idx]);
    pin_cuda_runtime_libs();
    for (const auto idx : reverse_indices)
        PluginRuntime::Impl::close_plugin_handle(list[idx]);
}
void close_candidate_plans_reverse(std::vector<CandidatePlan>& plans,
                                   const std::vector<std::size_t>& ord) noexcept {
    pin_cuda_runtime_libs();
    for (const auto idx : std::views::reverse(ord)) {
        if (idx >= plans.size())
            continue;
        if (auto& opened = plans[idx].opened; opened.has_value())
            PluginRuntime::Impl::close_plugin_handle(*opened);
    }
    for (auto& cp : std::views::reverse(plans))
        if (auto& opened = cp.opened; opened.has_value())
            PluginRuntime::Impl::close_plugin_handle(*opened);
}
void rollback_reload(PluginRuntime::Impl& impl, const std::vector<CandidatePlan>& plans,
                     std::vector<Plugin>& next_plugins, const std::vector<std::size_t>& target_ord,
                     const std::vector<ManifestEntry>& rollback_specs) {
    std::vector<std::size_t> rev_new;
    for (const auto idx : std::views::reverse(target_ord))
        if (idx < next_plugins.size() && !plans[idx].matched_old.has_value() &&
            next_plugins[idx].started)
            rev_new.push_back(idx);
    teardown_subset(impl, next_plugins, rev_new);
    pin_cuda_runtime_libs();
    for (const auto idx : std::views::reverse(target_ord))
        if (idx < next_plugins.size() && !plans[idx].matched_old.has_value())
            PluginRuntime::Impl::close_plugin_handle(next_plugins[idx]);
    std::vector<Plugin> restored;
    for (std::size_t i = 0; i < plans.size(); ++i)
        if (plans[i].matched_old.has_value() && i < next_plugins.size() && next_plugins[i].started)
            restored.push_back(std::move(next_plugins[i]));
    std::vector<Plugin> staged;
    for (const auto& spec : rollback_specs) {
        try {
            staged.push_back(open_plugin(spec));
        } catch (const std::exception& rb_err) {
            std::cerr << "Reload rollback open error: " << rb_err.what() << "\n";
        }
    }
    std::vector<std::size_t> rb_started;
    for (auto& p : staged) {
        try {
            impl.start_plugin_locked(p);
            rb_started.push_back(restored.size());
            restored.push_back(std::move(p));
        } catch (const std::exception& rb_err) {
            std::cerr << "Reload rollback start error: " << rb_err.what() << "\n";
            pin_cuda_runtime_libs();
            PluginRuntime::Impl::close_plugin_handle(p);
        }
    }
    for (const auto idx : rb_started) {
        try {
            PluginRuntime::Impl::activate_plugin_locked(restored[idx]);
        } catch (const std::exception& rb_err) {
            std::cerr << "Reload rollback activate error: " << rb_err.what() << "\n";
        }
    }
    impl.plugins = std::move(restored);
    try {
        impl.order = topo_sort(impl.plugins);
    } catch (...) {
        impl.order.clear();
        for (std::size_t i = 0; i < impl.plugins.size(); ++i)
            impl.order.push_back(i);
    }
    impl.host_state.store(SGLANG_HOST_STATE_ACTIVE);
    impl.refresh_status_snapshot_locked();
}
bool payload_wants_async(std::string_view payload) {
    if (payload.empty())
        return false;
    const auto root = json::parse(payload);
    const auto* obj = root.object();
    return obj != nullptr && json::get_boolean(*obj, "async").value_or(false);
}
std::string strip_async_payload(const ControlRequest& request) {
    if (request.payload.empty())
        return {};
    const auto root = json::parse(request.payload);
    const auto* obj = root.object();
    if (obj == nullptr)
        return {};
    std::string out = "{";
    bool first = true;
    const auto put_str = [&](std::string_view k, std::string_view v) {
        if (!first)
            out += ',';
        first = false;
        json::append_quoted(out, k), out += ':', json::append_quoted(out, v);
    };
    if (request.op == "reload") {
        if (const auto mp = json::get_string(*obj, "manifest"))
            put_str("manifest", *mp);
    } else if (request.op == "unplug") {
        if (const auto nm = json::get_string(*obj, "name"))
            put_str("name", *nm);
        if (const auto cas = json::get_boolean(*obj, "cascade")) {
            if (!first)
                out += ',';
            out += R"("cascade":)", out += (*cas ? "true" : "false");
        }
    }
    return out += '}', out;
}
int run_reload_control(PluginRuntime::Impl& impl, std::string_view payload, ControlResult& result,
                       std::string_view caller_name) {
    std::string path;
    if (!payload.empty()) {
        const auto root = json::parse(payload);
        if (const auto* obj = root.object())
            if (const auto mp = json::get_string(*obj, "manifest"))
                path = std::string(*mp);
    }
    impl.reload_locked(path, caller_name);
    return result.response = format_status_json(impl), SGLANG_CONTROL_OK;
}
int run_plug_control(PluginRuntime::Impl& impl, std::string_view payload, ControlResult& result) {
    const auto root = json::parse(payload);
    const auto* obj = root.object();
    const auto mp = obj != nullptr ? json::get_string(*obj, "path") : std::nullopt;
    if (!mp || mp->empty())
        return result.error = "Missing plugin path", SGLANG_CONTROL_INVALID;
    impl.plug_locked(std::string(*mp), parse_string_array(*obj, "args"));
    return result.response = format_status_json(impl), SGLANG_CONTROL_OK;
}
int run_unplug_control(PluginRuntime::Impl& impl, std::string_view payload, ControlResult& result,
                       std::string_view caller_name) {
    const auto root = json::parse(payload);
    const auto* obj = root.object();
    const auto nm = obj != nullptr ? json::get_string(*obj, "name") : std::nullopt;
    if (!nm || nm->empty())
        return result.error = "Missing plugin name", SGLANG_CONTROL_INVALID;
    impl.unplug_locked(*nm, json::get_boolean(*obj, "cascade").value_or(false), caller_name);
    return result.response = format_status_json(impl), SGLANG_CONTROL_OK;
}
int run_control_op(PluginRuntime::Impl& impl, const ControlRequest& request, ControlResult& result,
                   std::string_view caller_name) {
    if (request.op == "reload")
        return run_reload_control(impl, request.payload, result, caller_name);
    if (request.op == "plug")
        return run_plug_control(impl, request.payload, result);
    if (request.op == "unplug")
        return run_unplug_control(impl, request.payload, result, caller_name);
    return result.error = "Unknown control operation: " + std::string(request.op),
           SGLANG_CONTROL_INVALID;
}
void preflight_reload_plans(std::vector<CandidatePlan>& plans, std::vector<std::size_t>& target_ord,
                            const PluginRuntime::Impl& impl, const ResolvedMap& resolved) {
    try {
        target_ord = topo_sort_plans(plans, impl.plugins);
        propagate_dirty(plans, target_ord, impl.plugins, resolved);
        for (const auto idx : target_ord) {
            if (const auto& opened = plans[idx].opened; opened.has_value())
                validate_plugin_args(*opened, impl.global_args);
            else if (const auto ro = plans[idx].reopen_old;
                     plans[idx].needs_reopen && ro.has_value())
                validate_plugin_args(impl.plugins[*ro], impl.global_args);
        }
    } catch (...) {
        close_candidate_plans_reverse(plans, target_ord);
        throw;
    }
}
void assemble_next_plugins(std::vector<CandidatePlan>& plans, std::vector<Plugin>& old_plugins,
                           std::vector<Plugin>& next_plugins) {
    for (std::size_t i = 0; i < plans.size(); ++i) {
        if (auto& opened = plans[i].opened; opened.has_value())
            next_plugins[i] = std::move(*opened);
        else if (const auto old_idx = plans[i].matched_old; old_idx.has_value())
            next_plugins[i] = std::move(old_plugins[*old_idx]);
    }
    for (std::size_t i = 0; i < plans.size(); ++i)
        if (plans[i].needs_reopen)
            next_plugins[i] = open_plugin(plans[i].entry);
}
void check_caller_not_dirty(const std::vector<Plugin>& plugins,
                            const std::unordered_set<std::size_t>& kept_old,
                            std::string_view caller_name, std::vector<CandidatePlan>& plans,
                            const std::vector<std::size_t>& target_ord) {
    if (caller_name.empty())
        return;
    for (std::size_t i = 0; i < plugins.size(); ++i)
        if (!kept_old.contains(i) && plugins[i].name == caller_name) {
            close_candidate_plans_reverse(plans, target_ord);
            throw PluginBusyError("Cannot synchronously reload calling plugin; use async");
        }
}
std::string format_plugins_json(const PluginRuntime::Impl& impl) {
    std::ostringstream o;
    o << '[';
    for (std::size_t i = 0; i < impl.order.size(); ++i) {
        const auto& p = impl.plugins[impl.order[i]];
        if (i != 0)
            o << ',';
        std::string quoted;
        o << R"({"name":)";
        quoted.clear(), json::append_quoted(quoted, p.name), o << quoted;
        o << R"(,"version":)";
        quoted.clear(), json::append_quoted(quoted, p.version), o << quoted;
        o << R"(,"abi":)" << p.abi << R"(,"path":)";
        quoted.clear(), json::append_quoted(quoted, p.canonical_path), o << quoted;
        o << R"(,"capabilities":[)";
        for (std::size_t c = 0; c < p.provides.size(); ++c) {
            if (c != 0)
                o << ',';
            quoted.clear(), json::append_quoted(quoted, p.provides[c].name), o << quoted;
        }
        o << "]}";
    }
    o << ']';
    return o.str();
}
}
std::string format_status_json(const PluginRuntime::Impl& impl) {
    std::ostringstream o;
    o << R"({"state":")" << state_name(impl.host_state.load()) << R"(","epoch":)"
      << impl.current_epoch << R"(,"plugins":)" << format_plugins_json(impl) << '}';
    return o.str();
}
}
namespace sglang::core {
void PluginRuntime::Impl::refresh_status_snapshot_locked() {
    auto plugins_json = detail::format_plugins_json(*this);
    const auto ep = current_epoch;
    const std::scoped_lock lk(status_mu);
    status_plugins_json = std::move(plugins_json);
    status_epoch = ep;
}
std::string PluginRuntime::Impl::read_status_snapshot() const {
    std::string plugins_json;
    std::uint64_t ep = 0;
    {
        const std::scoped_lock lk(status_mu);
        plugins_json = status_plugins_json;
        ep = status_epoch;
    }
    std::ostringstream o;
    o << R"({"state":")" << detail::state_name(host_state.load()) << R"(","epoch":)" << ep
      << R"(,"plugins":)" << plugins_json << '}';
    return o.str();
}
void PluginRuntime::Impl::plug_locked(const std::string& path,
                                      const std::vector<std::string>& args) {
    auto p = detail::open_plugin(detail::ManifestEntry{std::filesystem::path(path), args, false});
    try {
        for (const auto& existing : plugins)
            if (existing.name == p.name)
                throw std::runtime_error("Duplicate plugin name: " + p.name);
        {
            const std::scoped_lock clk(cap_mu);
            for (const auto& cs : p.provides)
                if (caps.contains(cs.name))
                    throw std::runtime_error("Duplicate capability: " + cs.name);
            for (const auto& dep : p.deps) {
                const auto it = cap_version.find(dep.name);
                if (it == cap_version.end()) {
                    if (dep.optional)
                        continue;
                    throw std::runtime_error("Unsatisfied dependency " + dep.name + " for " +
                                             p.name);
                }
                if (!detail::match_semver_range(it->second, dep.range.c_str()))
                    throw std::runtime_error("Version mismatch for dependency " + dep.name +
                                             " in " + p.name);
            }
        }
        detail::validate_plugin_args(p, global_args);
    } catch (...) {
        detail::pin_cuda_runtime_libs();
        close_plugin_handle(p);
        throw;
    }
    plugins.push_back(std::move(p));
    const auto idx = plugins.size() - 1;
    try {
        start_plugin_locked(plugins[idx]);
        activate_plugin_locked(plugins[idx]);
        order.push_back(idx);
        ++current_epoch;
        host_state.store(SGLANG_HOST_STATE_ACTIVE);
        refresh_status_snapshot_locked();
    } catch (...) {
        detail::teardown_subset(*this, plugins, {idx});
        plugins.pop_back();
        throw;
    }
}
void PluginRuntime::Impl::unplug_locked(std::string_view name, bool cascade,
                                        std::string_view caller_name) {
    std::optional<std::size_t> target;
    for (std::size_t i = 0; i < plugins.size(); ++i)
        if (plugins[i].name == name)
            target = i;
    if (!target.has_value())
        throw PluginNotFoundError("Unknown plugin: " + std::string(name));
    const auto resolved = snapshot_resolved_edges();
    const auto closure = detail::collect_dependents(plugins, target.value(), resolved);
    if (closure.size() > 1 && !cascade)
        throw PluginBusyError("Plugin " + std::string(name) + " has active dependents");
    if (!caller_name.empty()) {
        for (const auto idx : closure)
            if (plugins[idx].name == caller_name)
                throw PluginBusyError("Cannot synchronously unload calling plugin; use async");
    }
    const auto prev_state = host_state.exchange(SGLANG_HOST_STATE_DRAINING);
    const auto full_rev = detail::reverse_teardown_order(plugins, order, resolved);
    std::vector<std::size_t> rev_drop;
    for (const auto idx : full_rev)
        if (closure.contains(idx))
            rev_drop.push_back(idx);
    detail::teardown_subset(*this, plugins, rev_drop);
    std::vector<detail::Plugin> kept;
    std::unordered_map<std::size_t, std::size_t> remap;
    for (std::size_t i = 0; i < plugins.size(); ++i)
        if (!closure.contains(i))
            remap[i] = kept.size(), kept.push_back(std::move(plugins[i]));
    std::vector<std::size_t> new_order;
    for (const auto idx : order)
        if (const auto it = remap.find(idx); it != remap.end())
            new_order.push_back(it->second);
    plugins = std::move(kept), order = std::move(new_order), ++current_epoch;
    host_state.store(prev_state == SGLANG_HOST_STATE_STOPPING ? SGLANG_HOST_STATE_STOPPING
                                                              : SGLANG_HOST_STATE_ACTIVE);
    refresh_status_snapshot_locked();
}
void PluginRuntime::Impl::reload_locked(const std::string& path, std::string_view caller_name) {
    const std::string target_manifest = path.empty() ? manifest_path : path;
    if (target_manifest.empty())
        throw std::runtime_error("No plugin manifest configured for reload");
    auto plans = detail::build_reload_plans(target_manifest, plugins);
    std::vector<std::size_t> target_ord;
    const auto resolved = snapshot_resolved_edges();
    detail::preflight_reload_plans(plans, target_ord, *this, resolved);
    std::unordered_set<std::size_t> kept_old;
    for (const auto& cp : plans)
        if (cp.matched_old.has_value())
            kept_old.insert(*cp.matched_old);
    detail::check_caller_not_dirty(plugins, kept_old, caller_name, plans, target_ord);
    const auto full_rev = detail::reverse_teardown_order(plugins, order, resolved);
    std::vector<std::size_t> old_dirty_rev;
    std::vector<detail::ManifestEntry> rollback_specs;
    for (const auto idx : order)
        if (!kept_old.contains(idx))
            rollback_specs.push_back({plugins[idx].manifest_path, plugins[idx].args, false});
    for (const auto idx : full_rev)
        if (!kept_old.contains(idx))
            old_dirty_rev.push_back(idx);
    host_state.store(SGLANG_HOST_STATE_RELOADING);
    detail::teardown_subset(*this, plugins, old_dirty_rev);
    std::vector<detail::Plugin> next_plugins(plans.size());
    try {
        detail::assemble_next_plugins(plans, plugins, next_plugins);
        target_ord = detail::topo_sort(next_plugins);
        for (const auto idx : target_ord)
            if (!next_plugins[idx].started)
                detail::validate_plugin_args(next_plugins[idx], global_args);
        for (const auto idx : target_ord)
            if (!next_plugins[idx].started)
                start_plugin_locked(next_plugins[idx]);
        for (const auto idx : target_ord)
            activate_plugin_locked(next_plugins[idx]);
        plugins = std::move(next_plugins), order = target_ord, manifest_path = target_manifest;
        ++current_epoch;
        host_state.store(SGLANG_HOST_STATE_ACTIVE);
        refresh_status_snapshot_locked();
    } catch (...) {
        detail::rollback_reload(*this, plans, next_plugins, target_ord, rollback_specs);
        throw;
    }
}
int PluginRuntime::Impl::control_dispatch(const ControlRequest& request, ControlResult& result,
                                          std::string_view caller_name) {
    try {
        if (request.op == "status" || request.op == "runtime")
            return result.response = read_status_snapshot(), SGLANG_CONTROL_OK;
        if ((request.op == "reload" || request.op == "unplug") &&
            detail::payload_wants_async(request.payload)) {
            enqueue_control(std::string(request.op), detail::strip_async_payload(request));
            return result.response = R"({"queued":true})", SGLANG_CONTROL_OK;
        }
        if (!caller_name.empty()) {
            const detail::OpLockGuard lk(*this, std::try_to_lock);
            if (!lk.owns_lock())
                throw PluginBusyError("Runtime operation in progress");
            return detail::run_control_op(*this, request, result, caller_name);
        }
        const detail::OpLockGuard lk(*this);
        return detail::run_control_op(*this, request, result, caller_name);
    } catch (const PluginBusyError& e) {
        return result.error = e.what(), SGLANG_CONTROL_BUSY;
    } catch (const PluginNotFoundError& e) {
        return result.error = e.what(), SGLANG_CONTROL_NOT_FOUND;
    } catch (const std::invalid_argument& e) {
        return result.error = e.what(), SGLANG_CONTROL_INVALID;
    } catch (const std::exception& e) {
        return result.error = e.what(), SGLANG_CONTROL_ERROR;
    }
}
void PluginRuntime::plug(const std::string& path) {
    plug(path, {});
}
void PluginRuntime::plug(const std::string& path, const std::vector<std::string>& args) {
    const detail::OpLockGuard lk(*impl_);
    impl_->plug_locked(path, args);
}
void PluginRuntime::unplug(std::string_view name, bool cascade) {
    const detail::OpLockGuard lk(*impl_);
    impl_->unplug_locked(name, cascade, {});
}
void PluginRuntime::reload_manifest() {
    reload_manifest({});
}
void PluginRuntime::reload_manifest(const std::string& manifest_path) {
    const detail::OpLockGuard lk(*impl_);
    impl_->reload_locked(manifest_path, {});
}
std::string PluginRuntime::status_json() const {
    return impl_->read_status_snapshot();
}
int PluginRuntime::control(const ControlRequest& request, ControlResult& result) {
    return impl_->control_dispatch(request, result, {});
}
}
