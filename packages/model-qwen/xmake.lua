local prefix = not has_config("deepseek-v41") and os.getenv("CONDA_PREFIX")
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

target("sglang_model_qwen_media_identity")
    model_archive()
    add_includedirs("../ops-sm100/include")
    add_files("src/media/decoder_media_identity.cpp")
target_end()

target("sglang_model_qwen_text")
    model_archive()
    add_deps("sglang_model_qwen_options", "sglang_tokenizer", "sglang_media_preprocess")
    add_includedirs("../ops-sm100/include")
    add_files("src/plugin/model_state.cpp", "src/plugin/model_text.cpp",
              "src/plugin/model_output.cpp", "src/plugin/model_media.cpp",
              "src/media/multimodal_prompt.cpp", "apps/server/qwen/*.cpp")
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


target("sglang-model-qwen")
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "model-qwen")
    set_targetdir("$(builddir)/packages/model-qwen")
    add_rules("sglang.plugin")
    add_deps("sglang_model_qwen_text")
    add_includedirs("../model-qwen-decoder/include", "../ops-sm100/include")
    add_files("src/plugin/model_runtime.cpp", "src/plugin/model_settings.cpp")
    add_headerfiles("include/(sglang/model_api.h)", "include/(sglang/model_batch_api.h)")
target_end()

target("sglang-generate")
    set_kind("binary")
    set_targetdir("$(builddir)/bin")
    add_rules("sglang.composition")
    add_deps("sglang_runtime")
    add_deps("sglang-model-qwen", "sglang-model-qwen-decoder", "sglang-model-qwen-vision",
             "sglang-model-qwen-sampling", "sglang-ops-sm100", "sglang-ops-sm100-attention",
             "sglang-execution-cuda", "sglang-parallel-runtime", "sglang-sequence-cache",
             "sglang-service-control", "sglang-telemetry", {inherit = false})
    add_includedirs("include")
    add_files("apps/sglang-generate.cpp")
target_end()
