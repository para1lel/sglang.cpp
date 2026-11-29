local root = os.projectdir()

target("reader-queue-plugin")
    set_kind("shared")
    set_default(false)
    set_filename("libreader-queue.so.1.0.0")
    set_targetdir("$(builddir)/bin")
    add_includedirs(path.join(root, "core/include"))
    add_files("plugin.cpp")
target_end()

target("reader-queue-transport")
    set_kind("shared")
    set_default(false)
    set_filename("libsglang-http-transport.so.1.0.0")
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_json")
    add_includedirs("../../include", path.join(root, "packages/service-control/include"),
                    path.join(root, "packages/telemetry/include"))
    add_syslinks("pthread")
    add_shflags("-Wl,--wrap=bind,--wrap=listen,--wrap=accept4", {force = true})
    add_files("transport_hooks.cpp", "../../src/http.cpp", "../../src/http_control.cpp")
target_end()

target("reader-queue")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_runtime")
    add_deps("reader-queue-plugin", "reader-queue-transport", "sglang-service-control",
             "sglang-telemetry", {inherit = false})
    add_includedirs("../../include", path.join(root, "packages/model-qwen/src/plugin"),
                    path.join(root, "packages/api-protocols/include"),
                    path.join(root, "packages/api-tokenization/include"),
                    path.join(root, "packages/api-tokenization/src"),
                    path.join(root, "packages/generation-scheduler/include"),
                    path.join(root, "packages/model-qwen/include"),
                    path.join(root, "packages/model-qwen-decoder/include"),
                    path.join(root, "packages/ops-sm100/include"),
                    path.join(root, "packages/parallel-runtime/include"))
    add_cxxflags("-ffunction-sections", "-fdata-sections", {force = true})
    add_ldflags("-Wl,--gc-sections", "-Wl,--export-dynamic-symbol=sglang_reader_queue_plugin",
                "-Wl,--export-dynamic-symbol=reader_queue_*", {force = true})
    local prefix = os.getenv("CONDA_PREFIX")
    if prefix then
        add_sysincludedirs(path.join(prefix, "include"))
        add_linkdirs(path.join(prefix, "lib"))
        add_rpathdirs(path.join(prefix, "lib"))
    end
    add_syslinks("icuuc", "icudata", "crypto")
    add_files("check.cpp", "fixture.cpp", "transport.cpp")
    local protocols = "../../../api-protocols/src/"
    add_files(protocols .. "prefix_controls.cpp", protocols .. "flush_cache.cpp",
              protocols .. "http.cpp", protocols .. "loads.cpp",
              protocols .. "completions.cpp", protocols .. "ollama_discovery.cpp",
              protocols .. "parse_function_call.cpp", protocols .. "native_sessions.cpp",
              protocols .. "responses*.cpp", protocols .. "native_generate.cpp",
              protocols .. "ollama_generate.cpp", protocols .. "text_request.cpp",
              protocols .. "text_completion.cpp",
              "../../../api-tokenization/src/tokenization.cpp",
              "../../../api-tokenization/src/detokenize.cpp",
              protocols .. "tokenization_validation.cpp", protocols .. "anthropic_count.cpp",
              protocols .. "detail/*.cpp")
    local scheduler = "../../../generation-scheduler/src/"
    add_files(scheduler .. "batch_abi.cpp", scheduler .. "batch_client.cpp",
              scheduler .. "batch_client_control.cpp", scheduler .. "batch_output.cpp",
              scheduler .. "batch_request.cpp", scheduler .. "batch_text_stop.cpp",
              scheduler .. "scheduler_metrics.cpp")
    local model = "../../../model-qwen/"
    add_files(model .. "src/plugin/model_state.cpp", model .. "src/plugin/model_text.cpp",
              model .. "src/plugin/model_output.cpp", model .. "src/plugin/model_media.cpp",
              model .. "apps/server/qwen/*.cpp",
              model .. "src/runtime/execution/decoder_options.cpp",
              model .. "src/media_preprocess.cpp", model .. "src/media_resize.cpp",
              model .. "src/media/multimodal_prompt.cpp", model .. "src/tokenizer/*.cpp")
target_end()
