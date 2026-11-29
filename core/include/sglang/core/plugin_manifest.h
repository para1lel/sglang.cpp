#pragma once

#include "sglang/core/plugin_runtime.h"

#include <filesystem>

namespace sglang::core {

struct PluginManifest {
    std::vector<PluginSelection> plugins;
    std::string coordinator;
};

std::filesystem::path adjacent_manifest();
PluginManifest read_manifest(const std::filesystem::path& manifest);

}
