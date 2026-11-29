#pragma once

#include "sglang/core/plugin_api.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sglang::core {

struct PluginSelection {
    PluginSelection();
    PluginSelection(std::string path, std::string name, std::string version,
                    std::optional<std::vector<std::string>> args = std::nullopt);

    std::string path;
    std::string name;
    std::string version;
    std::optional<std::vector<std::string>> args;
};

struct RuntimeUpdate {
    bool applied;
    std::string error;
};

namespace detail {
class RuntimeImpl;
}

class PluginRuntime {
  public:
    PluginRuntime();
    ~PluginRuntime();
    PluginRuntime(const PluginRuntime&) = delete;
    PluginRuntime& operator=(const PluginRuntime&) = delete;
    PluginRuntime(PluginRuntime&&) = delete;
    PluginRuntime& operator=(PluginRuntime&&) = delete;

    RuntimeUpdate apply(std::vector<PluginSelection> plugins, std::vector<std::string> args,
                        std::string_view coordinator = "");
    std::optional<SglangCapabilityV1> resolve(std::string_view name,
                                              std::string_view version_range = "*") const;
    int notification_fd() const noexcept;
    std::optional<std::string> fatal_error() const;
    RuntimeUpdate shutdown();

  private:
    std::unique_ptr<detail::RuntimeImpl> implementation_;
};

}
