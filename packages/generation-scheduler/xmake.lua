target("sglang_scheduler_order")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fvisibility=hidden", "-fno-gnu-unique", {force = true})
    add_includedirs("include", "../model-qwen/include", "../model-qwen-decoder/include",
                    "../../core/include", {public = true})
    add_files("src/batch_admission_order.cpp")
target_end()

target("sglang_scheduler_client")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fvisibility=hidden", "-fno-gnu-unique", {force = true})
    add_deps("sglang_model_qwen_options")
    add_includedirs("include", "../model-qwen/include", "../model-qwen-decoder/include",
                    "../parallel-runtime/include", "../../core/include", {public = true})
    add_includedirs("../api-protocols/include")
    add_files("src/batch_abi.cpp", "src/batch_client.cpp", "src/batch_client_control.cpp",
              "src/batch_output.cpp", "src/batch_request.cpp", "src/batch_text_stop.cpp",
              "src/scheduler_metrics.cpp")
target_end()

target("sglang-generation-scheduler")
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "generation-scheduler")
    set_targetdir("$(builddir)/packages/generation-scheduler")
    add_rules("sglang.plugin")
    add_deps("sglang_scheduler_order", "sglang_sequence_cache_client", "sglang_model_qwen_options")
    add_headerfiles("include/(sglang/generation_scheduler_api.h)")
    add_defines("SGLANG_GENERATION_SCHEDULER_PROVIDER")
    add_deps("sglang-sequence-cache", "sglang-service-control", {inherit = false})
    add_includedirs("include", "../model-qwen/include", "../model-qwen-decoder/include",
                    "../parallel-runtime/include", "../sequence-cache/include",
                    "../service-control/include", "../ops-sm100/include", "../../core/include")
    add_files("src/batch_abi.cpp", "src/batch_executor.cpp",
              "src/batch_output.cpp", "src/batch_request.cpp",
              "src/batch_service.cpp", "src/batch_service_cache.cpp", "src/batch_state.cpp",
              "src/batch_trace.cpp", "src/dep_output.cpp", "src/dep_routing.cpp",
              "src/dep_service.cpp", "src/dep_wave.cpp", "src/model_executor.cpp",
              "src/scheduler_config.cpp",
              "src/scheduler_metrics.cpp", "src/scheduler_output.cpp", "src/scheduler_plugin.cpp",
              "src/scheduler_request.cpp", "src/scheduler_service.cpp")
    add_syslinks("pthread")
    if has_config("chat-cpu-clock") then
        add_deps("sglang-chat-clock")
        add_includedirs("../api-protocols/include")
        add_files("../api-protocols/tests/chat/clock_wrap.cpp")
        add_shflags("-Wl,--wrap=_ZNSt6chrono3_V212steady_clock3nowEv", {force = true})
        add_rpathdirs("$ORIGIN", "$ORIGIN/../api-protocols")
    end
target_end()

target("generation-scheduler-check")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_scheduler_order")
    add_files("tests/admission_order.cpp")
target_end()

target("sglang-scheduler-test-model")
    set_kind("shared")
    set_default(false)
    set_version("1.0.0")
    set_targetdir("$(builddir)/tests/generation-scheduler")
    add_rules("sglang.plugin")
    add_includedirs("../model-qwen/include", "../sequence-cache/include")
    add_files("tests/fixtures/split_model.c")
target_end()

target("sglang-scheduler-test-model-batch")
    set_kind("shared")
    set_default(false)
    set_version("1.0.0")
    set_targetdir("$(builddir)/tests/generation-scheduler")
    add_rules("sglang.plugin")
    add_includedirs("../model-qwen/include", "../sequence-cache/include")
    add_defines("SGLANG_TEST_BATCH_PROVIDER")
    add_files("tests/fixtures/split_model.c")
target_end()

target("generation-scheduler-split-model-check")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_runtime")
    local libraries = {"sglang-scheduler-test-model", "sglang-scheduler-test-model-batch",
                       "sglang-generation-scheduler", "sglang-sequence-cache",
                       "sglang-service-control", "sglang-telemetry"}
    add_deps(libraries, {inherit = false})
    add_files("tests/split_model.cpp")
    on_run(function (target)
        local arguments = {}
        for _, library in ipairs(libraries) do
            table.insert(arguments, path.absolute(target:dep(library):targetfile()))
        end
        os.vrunv(target:targetfile(), arguments)
    end)
target_end()

target("sglang-scheduler-test-dep4-model")
    set_kind("shared")
    set_default(false)
    set_version("1.0.0")
    set_targetdir("$(builddir)/tests/generation-scheduler")
    add_rules("sglang.plugin")
    add_includedirs("include", "../model-qwen/include", "../../core/include")
    add_defines("SGLANG_TEST_DEP4_PROVIDER")
    add_files("tests/dep4/scheduler.cpp")
    add_syslinks("pthread")
target_end()

target("generation-scheduler-dep4-check")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_runtime")
    local libraries = {"sglang-scheduler-test-dep4-model", "sglang-generation-scheduler",
                       "sglang-sequence-cache", "sglang-service-control", "sglang-telemetry"}
    add_deps(libraries, {inherit = false})
    add_includedirs("include", "../model-qwen/include")
    add_files("tests/dep4/scheduler.cpp")
    on_run(function (target)
        local arguments = {}
        for _, library in ipairs(libraries) do
            table.insert(arguments, path.absolute(target:dep(library):targetfile()))
        end
        os.vrunv(target:targetfile(), arguments)
    end)
target_end()
