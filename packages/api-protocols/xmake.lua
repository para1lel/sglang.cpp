local prefix = not has_config("deepseek-v41") and os.getenv("CONDA_PREFIX")

local function add_media_codecs()
    local codecs = get_config("media-codec-prefix")
    if codecs and #codecs > 0 then
        add_defines("SGLANG_MEDIA_CODECS")
        add_files("src/media_png.cpp", "src/media_mp4.cpp")
        add_sysincludedirs(path.join(codecs, "include"))
        add_linkdirs(path.join(codecs, "lib"))
        add_rpathdirs(path.join(codecs, "lib"))
        add_links("png16", "avformat", "avcodec", "swscale", "avutil")
    end
end

if has_config("chat-cpu-clock") then
    target("sglang-chat-clock")
        set_kind("shared")
        set_default(false)
        set_targetdir("$(builddir)/packages/api-protocols")
        add_includedirs("include")
        add_files("tests/chat/clock.cpp")
    target_end()

    target("sglang-chat-model-fixture")
        set_kind("shared")
        set_default(false)
        set_version("1.0.0")
        set_values("sglang.plugin.name", "chat-model-fixture")
        set_targetdir("$(builddir)/packages/api-protocols")
        add_rules("sglang.plugin")
        add_deps("sglang_model_qwen_text", "sglang-chat-clock", "sglang_deepseek_v41_protocol")
        add_includedirs("include", "../model-qwen/include",
                        "../model-qwen-decoder/include", "../parallel-runtime/include",
                        "../sequence-cache/include")
        if prefix then
            add_sysincludedirs(path.join(prefix, "targets/x86_64-linux/include"))
        end
        add_rpathdirs("$ORIGIN")
        add_files("tests/chat/plugin.cpp", "tests/chat/batch.cpp", "tests/chat/decoder.cpp")
    target_end()

    target("deepseek-v41-api-check")
        set_kind("phony")
        set_default(false)
        add_deps("sglang-server")
        on_run(function (target)
            local root = os.projectdir()
            local server = target:dep("sglang-server")
            local host = os.getenv("SGLANG_HOST_ROOT") or "/data1/shared/dongwu.chen"
            local checkpoint = os.getenv("SGLANG_DEEPSEEK_V41_CHECKPOINT") or
                               path.join(host, "DeepSeek-V4.1-Flash")
            local script = path.join(root, "packages/api-tokenization/tests",
                                     "test_deepseek_v41_api.py")
            local binary = path.absolute(server:targetfile(), root)
            os.vrunv("python3", {"-B", script, "--binary", binary, "--checkpoint", checkpoint})
        end)
    target_end()

    target("score-check")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_model_qwen_text", "sglang_json")
        add_includedirs("include", "../model-qwen/include",
                        "../generation-scheduler/include", "../model-qwen-decoder/include",
                        "../parallel-runtime/include")
        if prefix then
            add_sysincludedirs(path.join(prefix, "targets/x86_64-linux/include"))
        end
        add_files("tests/decoder/score_check.cpp", "src/score.cpp", "src/detail/model_client.cpp",
                  "../model-qwen-decoder/src/text/label_logprobs.cpp")
    target_end()
end

target("sglang_protocol_model_client")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_json")
    add_includedirs("include", "../model-qwen/include", {public = true})
    add_files("src/anthropic_count.cpp", "src/tokenization_validation.cpp",
              "src/detail/model_client.cpp", "src/detail/chat_model.cpp",
              "src/detail/wire_json.cpp")
target_end()

target("sglang-api-protocols")
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "api-protocols")
    set_targetdir("$(builddir)/packages/api-protocols")
    add_rules("sglang.plugin")
    add_deps("sglang_protocol_model_client", "sglang_scheduler_client")
    add_includedirs("include", "../http-transport/include", "../service-control/include",
                    "../api-tokenization/include", "../generation-scheduler/include",
                    "../model-qwen-decoder/include", "../parallel-runtime/include")
    add_headerfiles("../http-transport/include/(sglang/http_transport.h)")
    add_files("src/*.cpp|media_png.cpp|media_mp4.cpp|" ..
              "anthropic_count.cpp|tokenization_validation.cpp",
              "src/detail/*.cpp|model_client.cpp|chat_model.cpp|wire_json.cpp")
    add_links("crypto", "icuuc")
    add_syslinks("pthread")
    if prefix then
        add_sysincludedirs(path.join(prefix, "include"))
        add_linkdirs(path.join(prefix, "lib"))
        add_rpathdirs(path.join(prefix, "lib"))
    end
    if has_config("chat-cpu-clock") then
        add_deps("sglang-chat-clock")
        add_files("tests/chat/clock_wrap.cpp")
        add_shflags("-Wl,--wrap=_ZNSt6chrono3_V212steady_clock3nowEv", {force = true})
        add_rpathdirs("$ORIGIN")
    end
    add_media_codecs()
target_end()
