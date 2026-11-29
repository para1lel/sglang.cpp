#include "sglang/core/plugin_manifest.h"

#include "sglang/json.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace sglang::core {

std::filesystem::path adjacent_manifest() {
    const auto executable = std::filesystem::read_symlink("/proc/self/exe");
    const auto directory = executable.parent_path();
    const auto named = directory / (executable.filename().string() + ".runtime.json");
    return std::filesystem::exists(named) ? named : directory / "runtime.json";
}

PluginManifest read_manifest(const std::filesystem::path& manifest) {
    std::ifstream file(manifest);
    if (!file)
        throw std::runtime_error("Cannot open plugin manifest " + manifest.string());
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    const auto document = json::parse(text);
    const auto* object = document.object();
    const auto* entry = object != nullptr ? json::get(*object, "plugins") : nullptr;
    const auto* plugins = entry != nullptr ? entry->array() : nullptr;
    const auto* coordinator = object != nullptr ? json::get(*object, "coordinator") : nullptr;
    if (plugins == nullptr || object->size() != (coordinator == nullptr ? 1 : 2))
        throw std::invalid_argument("Expected manifest plugins and optional coordinator");

    PluginManifest selected;
    if (coordinator != nullptr) {
        const auto name = json::get_string(*object, "coordinator");
        if (!name || name->empty() || name->find('\0') != std::string_view::npos)
            throw std::invalid_argument("Expected a nonempty coordinator package name");
        selected.coordinator = *name;
    }
    selected.plugins.reserve(plugins->size());
    for (const auto& value : *plugins) {
        const auto* fields = value.object();
        if (fields == nullptr || fields->size() != 3)
            throw std::invalid_argument("Expected plugin path, name and version");
        const auto path = json::get_string(*fields, "path");
        const auto name = json::get_string(*fields, "name");
        const auto version = json::get_string(*fields, "version");
        if (!path || path->empty() || path->find('\0') != std::string_view::npos || !name ||
            name->empty() || !version || version->empty()) {
            throw std::invalid_argument("Expected nonempty plugin path, name and version strings");
        }
        const auto library = manifest.parent_path() / std::filesystem::path(*path);
        selected.plugins.push_back({library.string(), std::string(*name), std::string(*version)});
    }
    return selected;
}

}
