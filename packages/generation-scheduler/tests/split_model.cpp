#include "sglang/core/plugin_runtime.h"

#include <array>
#include <iostream>
#include <span>
#include <utility>

namespace {

struct PackageIdentity {
    const char* name;
    const char* version;
};

constexpr std::array<PackageIdentity, 6> packages{
    {
        {"scheduler-test-model", "1.0.0"},
        {"scheduler-test-model-batch", "1.0.0"},
        {"generation-scheduler", "2.0.0"},
        {"sequence-cache", "2.0.0"},
        {"service-control", "1.0.0"},
        {"telemetry", "1.0.0"},
    },
};

int reject_split_model(std::span<char* const> libraries) {
    std::vector<sglang::core::PluginSelection> plugins;
    plugins.reserve(packages.size());
    for (std::size_t index = 0; index < packages.size(); ++index) {
        const auto& [name, version] = packages[index];
        plugins.emplace_back(libraries[index], name, version);
    }
    sglang::core::PluginRuntime runtime;
    const auto result =
        runtime.apply(std::move(plugins), {"generation-scheduler-split-model-check"});
    if (result.applied ||
        !result.error.contains("Model and model batch capabilities must share one instance")) {
        std::cerr << "Unexpected result for split model composition: " << result.error << '\n';
        return 1;
    }
    return 0;
}

}

int main(int argc, char** argv) {
    if (!std::cmp_equal(argc, packages.size() + 1U)) {
        std::cerr << "Expected paths to two model fixtures and four runtime DSOs\n";
        return 1;
    }
    return reject_split_model(std::span(argv + 1, packages.size()));
}
