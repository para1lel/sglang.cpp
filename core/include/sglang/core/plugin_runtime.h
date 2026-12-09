#pragma once
#include "sglang/core/plugin_api.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace sglang::core {
struct LoadedPlugin {
    std::string name;
    std::string version;
    std::uint32_t abi_version = SGLANG_PLUGIN_ABI_V1;
};
struct ControlRequest {
    std::string_view op;
    std::string_view payload;
};
struct ControlResult {
    std::string response;
    std::string error;
};
class PluginBusyError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};
class PluginNotFoundError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};
class PluginRuntime {
  public:
    struct Impl;
    PluginRuntime();
    ~PluginRuntime();
    PluginRuntime(const PluginRuntime&) = delete;
    PluginRuntime& operator=(const PluginRuntime&) = delete;
    PluginRuntime(PluginRuntime&&) = delete;
    PluginRuntime& operator=(PluginRuntime&&) = delete;
    void add_builtin(std::string capability, std::string version, SglangCapabilityV1 cap);
    void load(const std::string& manifest_path, const std::vector<std::string>& args);
    void activate();
    void quiesce();
    void plug(const std::string& path);
    void plug(const std::string& path, const std::vector<std::string>& args);
    void unplug(std::string_view name, bool cascade = false);
    void reload_manifest();
    void reload_manifest(const std::string& manifest_path);
    std::optional<SglangCapabilityV1> resolve(std::string_view capability) const;
    std::vector<LoadedPlugin> plugins() const;
    std::uint64_t epoch() const noexcept;
    std::int32_t state() const noexcept;
    bool ready() const noexcept;
    std::string status_json() const;
    int control(const ControlRequest& request, ControlResult& result);
    int control_fd() const noexcept;
    void drain_control_queue();
    int failure_fd() const noexcept;
    void report_fatal(const char* message) noexcept;
    std::optional<std::string> failure_message() const;
    void stop();
    static std::string default_manifest_path();
    static void print_plugin_usage(const std::string& manifest_path);

  private:
    std::unique_ptr<Impl> impl_;
};
int run_server(int argc, const char* const* argv);
int run_dynamic_host(int argc, const char* const* argv);
}
