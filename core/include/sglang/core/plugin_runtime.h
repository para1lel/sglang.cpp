#pragma once
#include "sglang/core/plugin_api.h"
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
namespace sglang::core {
struct LoadedPlugin {
    std::string name;
    std::string version;
};
class PluginRuntime {
  public:
    PluginRuntime();
    ~PluginRuntime();
    PluginRuntime(const PluginRuntime&) = delete;
    PluginRuntime& operator=(const PluginRuntime&) = delete;
    PluginRuntime(PluginRuntime&&) = delete;
    PluginRuntime& operator=(PluginRuntime&&) = delete;
    void add_builtin(std::string capability, std::string version, SglangCapabilityV1 cap);
    void load(const std::string& manifest_path, const std::vector<std::string>& args);
    std::optional<SglangCapabilityV1> resolve(std::string_view capability) const;
    std::vector<LoadedPlugin> plugins() const;
    int failure_fd() const noexcept;
    void report_fatal(const char* message) noexcept;
    std::optional<std::string> failure_message() const;
    void stop();
    static std::string default_manifest_path();
    static void print_plugin_usage(const std::string& manifest_path);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
int run_server(int argc, const char* const* argv);
}
