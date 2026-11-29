#include "sglang/core/plugin_manifest.h"
#include "sglang/model_api.h"

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

struct Launch {
    std::filesystem::path manifest;
    std::vector<const char*> arguments;
};

Launch read_launch(int argc, const char* const* argv) {
    Launch launch;
    launch.arguments.push_back(argv[0]);
    for (int index = 1; index < argc; ++index) {
        const std::string_view option(argv[index]);
        if (option != "--plugin-manifest") {
            launch.arguments.push_back(argv[index]);
            continue;
        }
        if (++index == argc || !launch.manifest.empty()) {
            throw std::invalid_argument("Specify one path for --plugin-manifest");
        }
        launch.manifest = argv[index];
    }
    if (launch.manifest.empty()) {
        launch.manifest = sglang::core::adjacent_manifest();
    }
    return launch;
}

void generate(const Launch& launch) {
    auto manifest = sglang::core::read_manifest(launch.manifest);
    sglang::core::PluginRuntime runtime;
    const auto applied = runtime.apply(std::move(manifest.plugins),
                                       {launch.arguments.front(), "--help"}, manifest.coordinator);
    if (!applied.applied) {
        throw std::runtime_error(applied.error);
    }
    const auto model = runtime.resolve(SGLANG_MODEL_CAPABILITY, "^1.0.0");
    if (!model) {
        throw std::runtime_error("Deployment does not provide model generation");
    }
    const auto* api = static_cast<const SglangModelV1*>(model->api);
    constexpr auto size =
        offsetof(SglangModelV1, run_generate) + sizeof(SglangModelV1::run_generate);
    if (api == nullptr || api->struct_size < size || api->run_generate == nullptr) {
        throw std::runtime_error("Deployment does not provide model generation");
    }
    const SglangPluginArgsV1 args{
        static_cast<int>(launch.arguments.size()),
        launch.arguments.data(),
    };
    SglangErrorV1 error{};
    const int result = api->run_generate(model->context, &args, &error);
    const auto stopped = runtime.shutdown();
    if (result != SGLANG_MODEL_OK) {
        throw std::runtime_error(error.message);
    }
    if (!stopped.applied) {
        throw std::runtime_error(stopped.error);
    }
}

}

int main(int argc, const char* const* argv) {
    try {
        generate(read_launch(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sglang-generate: " << error.what() << '\n';
        return 1;
    }
}
