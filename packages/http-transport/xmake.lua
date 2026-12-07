target("sglang-http-transport")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_runtime", "sglang-service-control", "sglang-telemetry")
    add_syslinks("pthread", {public = true})
    add_includedirs("include", "../service-control/include", "../telemetry/include",
                    {public = true})
    if has_config("deepseek-v41") then
        add_defines("SGLANG_HTTP_DEEPSEEK_V41")
    elseif not has_config("qwen") then
        add_defines("SGLANG_HTTP_STANDALONE")
    end
    add_files("src/http.cpp")
target_end()
