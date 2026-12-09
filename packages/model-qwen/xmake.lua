local prefix = not has_config("deepseek-v41") and os.getenv("CONDA_PREFIX")
local core_headers = path.join(os.projectdir(), "core/include")

target("sglang_model_qwen_options")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("include", core_headers, {public = true})
    add_files("src/runtime/execution/decoder_options.cpp")
target_end()

if not has_config("qwen") then
    return
end

local toolkit = path.join(prefix, "targets/x86_64-linux")

target("sglang-model-qwen")
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "model-qwen")
    set_targetdir("$(builddir)/packages/model-qwen")
    add_rules("sglang.plugin")
    add_cflags("-fPIC", {force = true})
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_model_qwen_options", "sglang_json")
    add_deps("sglang-tokenizer-codec", "sglang-runtime-cuda", "sglang-ops-qwen", {inherit = false})
    add_includedirs("include", core_headers, "../ops-qwen/include")
    add_sysincludedirs(path.join(toolkit, "include"), path.join(prefix, "include"))
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"),
                 path.join(prefix, "lib"))
    add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
    add_links("crypto")
    add_syslinks("cudart", "cuda", "pthread")
    add_files("src/checkpoint.cpp", "src/checkpoint_file.c", "src/decoder.cpp",
              "src/decoder_batch.cpp", "src/decoder_batch_step.cpp", "src/decoder_mtp.cpp",
              "src/decoder_prefill.cpp", "src/decoder_verify.cpp", "src/media/*.cpp",
              "src/ops/*.cpp", "src/plugin/*.cpp", "src/runtime/backend/*.cpp",
              "src/runtime/cache/*.cpp",
              "src/runtime/execution/*.cpp|decoder_options.cpp",
              "src/runtime/model/*.cpp", "src/text/*.cpp", "src/vision/encoder.cpp",
              "apps/launch.cpp", "apps/server/qwen/*.cpp")
    add_headerfiles("include/(sglang/model_api.h)", "include/(sglang/model_batch_api.h)")
target_end()
