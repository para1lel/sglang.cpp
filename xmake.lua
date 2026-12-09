set_xmakever("3.1.2")
set_project("sglang.cpp")
set_languages("cxx23")
set_policy("build.ccache", false)
add_rules("mode.release")

option("qwen")
    set_default(true)
    set_showmenu(true)
    set_description("Build the CUDA inference composition")
option_end()

option("deepseek-v41")
    set_default(false)
    set_showmenu(true)
    set_description("Build the native DeepSeek-V4.1-Flash DEP4 serving composition")
option_end()

option("nccl-prefix")
    set_showmenu(true)
    set_description("Include and library prefix for a standalone NCCL installation")
option_end()

option("cutlass-prefix")
    set_showmenu(true)
    set_description("Standalone CUTLASS header SDK prefix for the DeepSeek build")
option_end()

includes("packages/*/options.lua")

local qwen = has_config("qwen")
local deepseek = has_config("deepseek-v41")

local cc = os.getenv("CC")
local cxx = os.getenv("CXX")
local prefix = os.getenv("CONDA_PREFIX")
local cuda = deepseek and (get_config("cuda") or "/usr/local/cuda") or prefix
if deepseek then
    cuda = path.absolute(cuda)
    if not os.isfile(path.join(cuda, "bin/nvcc")) then
        raise("Pass --cuda with a standalone CUDA toolkit")
    end
    local cutlass = get_config("cutlass-prefix")
    if cutlass and (not os.isfile(path.join(cutlass, "include/cutlass/cutlass.h")) or
                    not os.isfile(path.join(cutlass, "include/cute/tensor.hpp"))) then
        raise("CUTLASS prefix must contain include/cutlass and include/cute")
    end
    set_config("cuda", cuda, {force = true})
end
if cc and cxx then
    toolchain("host-compiler")
        set_kind("standalone")
        set_toolset("cc", "gcc@" .. cc)
        set_toolset("cxx", "gxx@" .. cxx)
        set_toolset("ld", "gxx@" .. cxx)
        set_toolset("sh", "gxx@" .. cxx)
        if cuda then
            local nvcc = path.join(cuda, "bin/nvcc")
            set_toolset("cu", nvcc)
            set_toolset("culd", nvcc)
            set_toolset("cu-ccbin", "gxx@" .. cxx)
        end
    toolchain_end()

    set_toolchains("host-compiler")
end

target("sglang_json")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("core/include", {public = true})
    add_files("core/src/json.cpp", "core/src/sha256.cpp", "core/src/utf8.cpp")
target_end()

includes("core")

local static_packages = {"telemetry", "service-control", "http-transport"}
local plugin_packages = {}
if qwen and deepseek then
    raise("--deepseek-v41=y requires --qwen=n")
end
if qwen or deepseek then
    includes("core/cuda_rules.lua")
    includes("core/cutlass.lua")
    table.join2(static_packages, {"sequence-cache", "generation-scheduler", "api-tokenization",
                                  "api-protocols"})
end
if qwen then
    if not prefix then
        raise("CUDA inference requires the managed Pixi environment. Configure --qwen=n for CPU.")
    end
    set_config("cuda", prefix, {force = true})
    includes("tools/xmake.lua")
    includes("packages/ops-qwen-attention", "packages/ops-qwen",
             "packages/model-qwen-vision", "packages/model-qwen-sampling",
             "packages/model-qwen-decoder")
    table.join2(plugin_packages, {"tokenizer-codec", "execution-cuda", "parallel-runtime",
                                  "model-qwen"})
elseif deepseek then
    includes("packages/model-qwen")
    table.join2(plugin_packages, {"tokenizer-codec", "execution-cuda", "parallel-runtime",
                                  "ops-deepseek-v41", "model-deepseek-v41"})
end

for _, package in ipairs(static_packages) do
    includes(path.join("packages", package))
end
local plugins = {}
for _, package in ipairs(plugin_packages) do
    includes(path.join("packages", package))
    table.insert(plugins, "sglang-" .. package)
end

target("sglang-server")
    set_kind("binary")
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_runtime",
             (qwen or deepseek) and "sglang-api-protocols" or "sglang-http-transport")
    if #plugins > 0 then
        add_deps(plugins, {inherit = false})
    end
    add_rules("sglang.composition")
    set_values("sglang.composition.manifest", "runtime.json")
    add_files("core/src/main.cpp")
target_end()
