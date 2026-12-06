local prefix = not has_config("deepseek-v41") and os.getenv("CONDA_PREFIX")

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
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "api-protocols")
    set_targetdir("$(builddir)/packages/api-protocols")
    add_rules("sglang.plugin")
    add_deps("sglang_protocol_chat_media", "sglang_scheduler_client")
    add_includedirs("include", "../http-transport/include", "../service-control/include",
                    "../api-tokenization/include", "../generation-scheduler/include",
                    "../model-qwen-decoder/include", "../parallel-runtime/include")
    add_headerfiles("../http-transport/include/(sglang/http_transport.h)")
    add_files("src/*.cpp|chat_media.cpp|anthropic_count.cpp|tokenization_validation.cpp",
              "src/detail/*.cpp|model_client.cpp|chat_model.cpp|wire_json.cpp")
    add_links("crypto", "icuuc")
    add_syslinks("pthread")
    if prefix then
        add_sysincludedirs(path.join(prefix, "include"))
        add_linkdirs(path.join(prefix, "lib"))
        add_rpathdirs(path.join(prefix, "lib"))
    end
target_end()
