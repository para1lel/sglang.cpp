local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local core_headers = path.join(os.projectdir(), "core/include")

local function cuda_archive()
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    set_values("cuda.rdc", false)
    set_values("cuda.build.devlink", false)
    add_cugencodes("sm_100")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_includedirs("include", core_headers, path.join(toolkit, "include"), {public = true})
    add_linkdirs(path.join(toolkit, "lib"), {public = true})
    add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
end

target("sglang_qwen_cuda_client")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_json")
    add_includedirs("include", core_headers, path.join(toolkit, "include"), "../model-qwen/include",
                    {public = true})
    add_includedirs("../sequence-cache/include")
    add_linkdirs(path.join(toolkit, "lib"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
    add_files("src/runtime/backend/gpu_client.cpp", "src/runtime/backend/tensor_parallel.cpp")
target_end()

target("sglang_decoder")
    cuda_archive()
    add_deps("sglang_checkpoint", "sglang_model_qwen_options",
             "sglang_model_qwen_text", "sglang_qwen_cuda_client", "sglang_ops_qwen_kernels",
             "sglang_ops_qwen_attention_kernels", "sglang_qwen_sampling", "sglang_vision",
             "sglang_sequence_cache_client", "sglang_sequence_cache_qwen")
    add_includedirs("../model-qwen/include", "../sequence-cache/include",
                    "../ops-qwen/include", "../ops-qwen-attention/include",
                    "../model-qwen-sampling/include", "../model-qwen-vision/include",
                    {public = true})
    add_files("src/decoder*.cpp", "src/plugin/*.cpp", "src/runtime/execution/*.cpp",
              "src/runtime/model/*.cpp", "src/text/*.cpp",
              "apps/launch.cpp")
target_end()
