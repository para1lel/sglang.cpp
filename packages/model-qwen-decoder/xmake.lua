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

target("sglang_decoder")
    cuda_archive()
    add_deps("sglang_checkpoint", "sglang_tokenizer", "sglang_model_qwen_options",
             "sglang_model_qwen_text", "sglang_cuda_support", "sglang_ops_sm100_client",
             "sglang_sequence_cache_client", "sglang_sequence_cache_qwen", "sglang_parallel_client")
    add_includedirs("../model-qwen/include", "../execution-cuda/include",
                    "../sequence-cache/include", "../parallel-runtime/include",
                    "../ops-sm100/include", "../model-qwen-sampling/include", {public = true})
    add_files("src/decoder*.cpp", "src/media/decoder_media.cpp",
              "src/runtime/backend/*.cpp", "src/runtime/execution/*.cpp",
              "src/runtime/model/*.cpp", "src/sampling_client.cpp",
              "src/text/*.cpp", "src/text/gqa/verify_batch.cpp")
target_end()

target("sglang-model-qwen-decoder")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "model-qwen-decoder")
    set_targetdir("$(builddir)/packages/model-qwen-decoder")
    add_rules("sglang.plugin")
    add_deps("sglang_decoder")
    add_deps("sglang-model-qwen-vision", "sglang-model-qwen-sampling", "sglang-execution-cuda",
             "sglang-parallel-runtime", "sglang-sequence-cache", "sglang-ops-sm100",
             {inherit = false})
    add_includedirs("src/plugin", "apps", "../model-qwen-vision/include")
    add_files("src/plugin/*.cpp", "apps/launch.cpp", "apps/generate_model.cpp")
    add_headerfiles("include/(sglang/qwen_decoder_api.h)")
    add_headerfiles("../model-qwen/include/(sglang/model_api.h)",
                    "../model-qwen/include/(sglang/model_batch_api.h)")
target_end()

target("sglang_model_qwen_cuda_fixture")
    cuda_archive()
    set_default(false)
    add_deps("sglang_cuda_support")
    add_files("tests/fixtures/cuda_execution_fixture.cpp")
target_end()

target("sglang_model_qwen_execution_fixture")
    cuda_archive()
    set_default(false)
    add_deps("sglang_model_qwen_cuda_fixture", "sglang_decoder")
    add_includedirs("../ops-sm100-attention/include", "../service-control/include",
                    "../telemetry/include")
    add_files("tests/fixtures/model_execution_fixture.cpp")
    add_syslinks("dl", {public = true})
target_end()

includes("checks.lua")
