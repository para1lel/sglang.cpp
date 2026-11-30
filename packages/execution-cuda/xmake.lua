local prefix = os.getenv("CONDA_PREFIX")
if not prefix then
    raise("CUDA execution requires the CUDA Pixi environment.")
end
local toolkit = path.join(prefix, "targets/x86_64-linux")

local function add_execution_sources()
    add_cugencodes("sm_100")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique",
                {force = true})
    add_includedirs(path.join(os.projectdir(), "core/include"), "include",
                    path.join(toolkit, "include"),
                    path.join(os.projectdir(), "packages/sequence-cache/include"))
    add_linkdirs(path.join(toolkit, "lib"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {public = true})
    add_syslinks("cudart", {public = true})
    add_files("src/cuda_execution.cpp", "src/arena.cpp", "src/arena_api.cpp",
              "src/arena_stream.cpp", "src/row_copy.cu")
end

target("sglang_cuda_support")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs(path.join(os.projectdir(), "core/include"), "include",
                    path.join(toolkit, "include"), {public = true})
    add_includedirs(path.join(os.projectdir(), "packages/sequence-cache/include"))
    add_linkdirs(path.join(toolkit, "lib"), {public = true})
    add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
    add_files("src/cuda_error.cpp", "src/cuda_resources.cpp", "src/device_arena.cpp",
              "src/retired_request_blocks.cpp")
target_end()

target("sglang-execution-cuda")
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "execution-cuda")
    set_targetdir("$(builddir)/packages/execution-cuda")
    add_rules("sglang.plugin")
    add_execution_sources()
    add_headerfiles("include/(sglang/execution/cuda_api.h)")
target_end()

target("sglang_execution_cuda_test_fixture")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    set_values("cuda.rdc", false)
    add_defines("sglang_plugin_v1=sglang_cuda_execution_test_plugin_v1")
    add_includedirs("include", {public = true})
    add_execution_sources()
target_end()
