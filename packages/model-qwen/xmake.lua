local prefix = os.getenv("CONDA_PREFIX")
local toolkit = prefix and path.join(prefix, "targets/x86_64-linux")
local core_headers = path.join(os.projectdir(), "core/include")

local function model_archive()
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("include", core_headers, {public = true})
end

target("sglang_model_qwen_options")
    model_archive()
    add_files("src/runtime/execution/decoder_options.cpp")
target_end()

target("sglang_tokenizer")
    model_archive()
    add_deps("sglang_json")
    if prefix then
        add_sysincludedirs(path.join(prefix, "include"))
        add_linkdirs(path.join(prefix, "lib"), {public = true})
        add_rpathdirs(path.join(prefix, "lib"), {interface = true})
    end
    add_links("icuuc", "icudata", "crypto", {public = true})
    add_files("src/tokenizer/*.cpp")
target_end()

target("sglang_checkpoint")
    model_archive()
    add_cflags("-fPIC", {force = true})
    add_deps("sglang_json")
    add_files("src/checkpoint.cpp", "src/checkpoint_file.c",
              "src/runtime/model/qwen_checkpoint.cpp", "src/runtime/model/qwen_text_model.cpp")
target_end()

target("sglang_media_preprocess")
    model_archive()
    add_cxxflags("-ffp-contract=off")
    add_files("src/media_preprocess.cpp", "src/media_resize.cpp")
target_end()

target("sglang_model_qwen_text")
    model_archive()
    add_deps("sglang_model_qwen_options", "sglang_tokenizer", "sglang_media_preprocess")
    add_includedirs("src/plugin", "../ops-sm100/include")
    add_files("src/plugin/model_state.cpp", "src/plugin/model_text.cpp",
              "src/plugin/model_output.cpp", "src/plugin/model_media.cpp",
              "src/media/multimodal_prompt.cpp", "src/media/decoder_media_identity.cpp",
              "apps/server/qwen/*.cpp")
target_end()

if has_config("text-tokenizer-check") then
    target("text-tokenizer-check")
        set_kind("binary")
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_tokenizer")
        add_files("tests/text/tokenizer_test.cpp")
    target_end()
end

if has_config("media-preprocess-check") then
    target("media-preprocess-check")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_media_preprocess")
        add_files("tests/media/preprocess_check.cpp")
    target_end()
end

includes("checks.lua")

if not has_config("qwen") then
    return
end

local function config_cuda()
    set_values("cuda.rdc", false)
    set_values("cuda.build.devlink", false)
    add_cugencodes("sm_100")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_includedirs(path.join(toolkit, "include"), {public = true})
    add_linkdirs(path.join(toolkit, "lib"), {public = true})
    add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
end

local function model_own_cuda()
    config_cuda()
    add_includedirs("../execution-cuda/include", "../sequence-cache/include",
                    "../parallel-runtime/include", "../ops-sm100/include", {public = true})
end

target("sglang_cuda_support")
    model_archive()
    model_own_cuda()
    add_files("src/runtime/backend/cuda_error.cpp", "src/runtime/backend/device_arena.cpp")
target_end()

target("sglang_vision")
    model_archive()
    model_own_cuda()
    add_deps("sglang_checkpoint", "sglang_cuda_support", "sglang_ops_sm100_client")
    add_files("src/vision/*.cu")
target_end()

target("sglang_decoder")
    model_archive()
    model_own_cuda()
    add_deps("sglang_checkpoint", "sglang_tokenizer", "sglang_model_qwen_options",
             "sglang_model_qwen_text", "sglang_cuda_support", "sglang_ops_sm100_client",
             "sglang_sequence_cache_client", "sglang_sequence_cache_qwen", "sglang_parallel_client")
    add_files("src/decoder*.cpp", "src/decoder*.cu", "src/media/decoder_media.cpp",
              "src/runtime/backend/cuda_backend_policy.cpp",
              "src/runtime/backend/cuda_resources.cpp",
              "src/runtime/backend/retired_request_blocks.cpp",
              "src/runtime/cache/*.cpp",
              "src/runtime/execution/*.cpp|decoder_options.cpp",
              "src/runtime/model/*.cpp|qwen_checkpoint.cpp|qwen_text_model.cpp",
              "src/text/*.cpp", "src/text/*.cu", "src/text/gqa/verify_batch.cpp")
target_end()

target("sglang-model-qwen")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "model-qwen")
    set_targetdir("$(builddir)/packages/model-qwen")
    add_rules("sglang.plugin")
    add_deps("sglang_decoder", "sglang_vision", "sglang_model_qwen_text")
    add_includedirs("src/plugin", "apps")
    add_files("src/plugin/model_runtime.cpp", "src/plugin/model_settings.cpp",
              "src/plugin/model_vision.cpp", "src/plugin/model_batch.cpp",
              "src/plugin/model_batch_request.cpp", "src/plugin/model_batch_step.cpp",
              "src/plugin/model_batch_info.cpp", "apps/launch.cpp", "apps/generate_model.cpp")
    add_headerfiles("include/(sglang/model_api.h)", "include/(sglang/model_batch_api.h)")
target_end()

target("sglang-generate")
    set_kind("binary")
    set_targetdir("$(builddir)/bin")
    add_rules("sglang.composition")
    add_deps("sglang_runtime")
    add_deps("sglang-model-qwen", "sglang-ops-sm100", "sglang-execution-cuda",
             "sglang-parallel-runtime", "sglang-sequence-cache", "sglang-service-control",
             "sglang-telemetry", {inherit = false})
    add_includedirs("include")
    add_files("apps/sglang-generate.cpp")
target_end()
