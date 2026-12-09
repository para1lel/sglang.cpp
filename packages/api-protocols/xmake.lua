local prefix = not has_config("deepseek-v41") and os.getenv("CONDA_PREFIX")

target("sglang_protocol_model_client")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_json")
    add_includedirs("include", "../model-qwen/include", {public = true})
    add_files("src/anthropic_count.cpp", "src/detail/model_client.cpp")
target_end()

target("sglang_protocol_chat_media")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_protocol_model_client", "sglang_media_codecs")
    add_files("src/chat_media.cpp")
    add_links("crypto", {public = true})
target_end()

target("sglang-api-protocols")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_protocol_chat_media", "sglang-generation-scheduler", "sglang-api-tokenization",
             "sglang-http-transport", "sglang-sequence-cache", "sglang-service-control",
             "sglang-telemetry", "sglang_runtime")
    add_includedirs("include", "../http-transport/include", "../service-control/include",
                    "../telemetry/include", "../sequence-cache/include",
                    "../api-tokenization/include", "../generation-scheduler/include",
                    "../model-qwen/include", "../model-qwen-decoder/include",
                    "../parallel-runtime/include", {public = true})
    add_files("src/*.cpp|chat_media.cpp|anthropic_count.cpp")
    add_links("crypto", "icuuc", {public = true})
    add_syslinks("pthread", {public = true})
    if prefix then
        add_sysincludedirs(path.join(prefix, "include"))
        add_linkdirs(path.join(prefix, "lib"), {public = true})
        add_rpathdirs(path.join(prefix, "lib"), {public = true})
    end
target_end()
