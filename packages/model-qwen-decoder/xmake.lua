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
             "sglang_model_qwen_text", "sglang_cuda_support", "sglang_ops_sm100_kernels",
             "sglang_ops_sm100_attention_kernels", "sglang_qwen_sampling", "sglang_vision",
             "sglang_sequence_cache_client", "sglang_sequence_cache_qwen", "sglang_parallel_client")
    add_includedirs("../model-qwen/include", "../execution-cuda/include",
                    "../sequence-cache/include", "../parallel-runtime/include",
                    "../ops-sm100/include", "../ops-sm100-attention/include",
                    "../model-qwen-sampling/include", "../model-qwen-vision/include",
                    {public = true})
    add_files("src/decoder*.cpp", "src/media/decoder_media.cpp",
              "src/plugin/*.cpp", "src/runtime/backend/*.cpp", "src/runtime/execution/*.cpp",
              "src/runtime/model/*.cpp", "src/text/*.cpp", "src/text/gqa/verify_batch.cpp",
              "apps/launch.cpp")
target_end()
