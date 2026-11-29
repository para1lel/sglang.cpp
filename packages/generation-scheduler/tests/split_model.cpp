#include "sglang/core/plugin_runtime.h"

#include <array>
#include <iostream>
#include <span>
#include <utility>

namespace {

constexpr std::array package_names{
    "scheduler-test-model", "scheduler-test-model-batch",
    "generation-scheduler", "sequence-cache",
    "service-control",      "telemetry",
};

int reject_split_model(std::span<char* const> libraries) {
    std::vector<sglang::core::PluginSelection> plugins;
    plugins.reserve(package_names.size());
    for (std::size_t index = 0; index < package_names.size(); ++index) {
        plugins.emplace_back(libraries[index], package_names[index], "1.0.0");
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
    if (!std::cmp_equal(argc, package_names.size() + 1U)) {
        std::cerr << "Expected paths to two model fixtures and four runtime DSOs\n";
        return 1;
    }
    return reject_split_model(std::span(argv + 1, package_names.size()));
}
