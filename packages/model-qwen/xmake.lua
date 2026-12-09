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

target("sglang_checkpoint")
    model_archive()
    add_cflags("-fPIC", {force = true})
    add_deps("sglang_json")
    add_files("src/checkpoint.cpp", "src/checkpoint_file.c")
target_end()

target("sglang_model_qwen_media_identity")
    model_archive()
    add_includedirs("../ops-qwen/include")
    add_files("src/media/decoder_media_identity.cpp")
target_end()

target("sglang_model_qwen_text")
    model_archive()
    add_deps("sglang_model_qwen_options", "sglang_json")
    add_includedirs("../ops-qwen/include")
    add_files("src/plugin/constraint_client.cpp", "src/plugin/model_state.cpp",
              "apps/server/qwen/*.cpp")
target_end()

if not has_config("qwen") then
    return
end

target("sglang-model-qwen")
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "model-qwen")
    set_targetdir("$(builddir)/packages/model-qwen")
    add_rules("sglang.plugin")
    add_deps("sglang_model_qwen_text", "sglang_decoder")
    add_deps("sglang-tokenizer-codec", "sglang-execution-cuda", "sglang-parallel-runtime",
             "sglang-sequence-cache", {inherit = false})
    add_includedirs("../model-qwen-decoder/include", "../ops-qwen/include",
                    "../model-qwen-vision/include", "../execution-cuda/include",
                    "../parallel-runtime/include", "../sequence-cache/include")
    add_files("src/plugin/model_runtime.cpp")
    add_headerfiles("include/(sglang/model_api.h)", "include/(sglang/model_batch_api.h)")
target_end()
