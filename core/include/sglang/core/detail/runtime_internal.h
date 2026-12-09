#pragma once
#include "sglang/core/plugin_runtime.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
namespace sglang::core::detail {
struct DlClose {
    void operator()(void* handle) const noexcept;
};
using DlHandle = std::unique_ptr<void, DlClose>;
struct ManifestEntry {
    std::filesystem::path path;
    std::vector<std::string> args;
    bool optional = false;
};
struct Builtin {
    std::string version;
    SglangCapabilityV1 cap{};
};
struct DepSpec {
    std::string name;
    std::string range;
    bool optional = false;
};
struct CapSpec {
    std::string name;
    std::string version;
};
struct HostBinding {
    PluginRuntime::Impl* impl = nullptr;
    std::string plugin_name;
    std::mutex cleanups_mu;
    std::vector<std::pair<SglangCleanupV1, void*>> cleanups;
    SglangHostV1 v1{};
    SglangHostV2 v2{};
};
struct QueuedControl {
    std::string op;
    std::string payload;
};
struct Plugin {
    DlHandle lib;
    std::uint32_t abi = SGLANG_PLUGIN_ABI_V1;
    const SglangPluginV1* v1 = nullptr;
    const SglangPluginV2* v2 = nullptr;
    std::string name;
    std::string version;
    std::uint32_t flags = SGLANG_PLUGIN_FLAG_NONE;
    const char* usage = nullptr;
    std::filesystem::path manifest_path;
    std::string canonical_path;
    std::string sha256;
    std::vector<std::string> args;
    std::vector<CapSpec> provides;
    std::vector<DepSpec> deps;
    std::shared_ptr<HostBinding> binding;
    void* instance = nullptr;
    bool started = false;
    bool activated = false;
    bool quiesced = false;
    bool skip_dlclose = false;
};
using ResolvedMap = std::unordered_map<std::string, std::set<std::string>>;
class OpLockGuard {
  public:
    explicit OpLockGuard(PluginRuntime::Impl& impl);
    ~OpLockGuard();
    OpLockGuard(const OpLockGuard&) = delete;
    OpLockGuard& operator=(const OpLockGuard&) = delete;
    OpLockGuard(OpLockGuard&&) = delete;
    OpLockGuard& operator=(OpLockGuard&&) = delete;

  private:
    PluginRuntime::Impl* impl_;
    std::unique_lock<std::mutex> lock_;
};
void set_err(SglangErrorV1* error, std::string_view message) noexcept;
std::string err_str(const SglangErrorV1& error, const char* fallback);
bool match_semver_range(std::string_view version, const char* range);
std::string sha256_file_hex(const std::filesystem::path& path);
std::string canonical_plugin_path(const std::filesystem::path& path);
void pin_cuda_runtime_libs() noexcept;
std::vector<ManifestEntry> load_manifest(const std::string& path);
Plugin open_plugin(const ManifestEntry& entry);
SglangPluginArgsV1 make_plugin_args(const Plugin& plugin,
                                    const std::vector<std::string>& global_args,
                                    std::vector<const char*>& storage);
std::vector<std::size_t> topo_sort(const std::vector<Plugin>& plugins,
                                   const std::unordered_map<std::string, Builtin>& builtins);
std::vector<std::size_t> reverse_teardown_order(const std::vector<Plugin>& plugins,
                                                const std::vector<std::size_t>& base_order,
                                                const ResolvedMap& resolved_edges);
const char* state_name(std::int32_t state) noexcept;
std::string format_status_json(const PluginRuntime::Impl& impl);
}
namespace sglang::core {
struct PluginRuntime::Impl {
    mutable std::mutex op_mu;
    std::atomic<std::thread::id> op_owner;
    mutable std::mutex cap_mu;
    std::unordered_map<std::string, detail::Builtin> builtins;
    std::unordered_map<std::string, SglangCapabilityV1> caps;
    std::unordered_map<std::string, std::string> cap_owner;
    std::unordered_map<std::string, std::string> cap_version;
    detail::ResolvedMap resolved_edges;
    std::vector<detail::Plugin> plugins;
    std::vector<std::size_t> order;
    std::string manifest_path;
    std::vector<std::string> global_args;
    std::atomic<std::int32_t> host_state{SGLANG_HOST_STATE_STARTING};
    std::uint64_t current_epoch = 0;
    int fail_fd = -1;
    int ctrl_fd = -1;
    mutable std::mutex fmu;
    std::optional<std::string> fail_msg;
    std::mutex ctrl_mu;
    std::deque<detail::QueuedControl> ctrl_queue;
    Impl();
    ~Impl();
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;
    void report_fatal(const char* message) noexcept;
    void enqueue_control(std::string op, std::string payload);
    void drain_control_queue();
    std::shared_ptr<detail::HostBinding> make_binding(const std::string& plugin_name);
    detail::ResolvedMap snapshot_resolved_edges() const;
    void rebuild_cap_maps();
    void start_plugin_locked(detail::Plugin& plugin);
    static void activate_plugin_locked(detail::Plugin& plugin);
    static void quiesce_plugin_locked(detail::Plugin& plugin);
    void stop_plugin_locked(detail::Plugin& plugin);
    static void close_plugin_handle(detail::Plugin& plugin) noexcept;
    void stop_all_locked();
    void plug_locked(const std::string& path, const std::vector<std::string>& args);
    void unplug_locked(std::string_view name, bool cascade, std::string_view caller_name);
    void reload_locked(const std::string& path, std::string_view caller_name);
    int control_dispatch(const ControlRequest& request, ControlResult& result,
                         std::string_view caller_name);
};
}
