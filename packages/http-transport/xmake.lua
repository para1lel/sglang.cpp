target("sglang-http-transport")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "http-transport")
    set_default(false)
    set_targetdir("$(builddir)/packages/http-transport")
    add_rules("sglang.plugin")
    add_deps("sglang_json")
    add_syslinks("pthread")
    add_includedirs("include", "../service-control/include", "../telemetry/include")
    add_headerfiles("include/(sglang/http_transport.h)")
    if has_config("deepseek-v41") then
        add_defines("SGLANG_HTTP_DEEPSEEK_V41")
    end
    add_files("src/http.cpp", "src/http_control.cpp")
target_end()

target("transport-abi-check")
    set_kind("binary")
    set_default(false)
    set_languages("c17")
    set_targetdir("$(builddir)/bin")
    add_includedirs("include", "../../core/include")
    add_files("tests/abi.c")
target_end()

target("http-transport-check-host")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/tests/http-transport")
    add_deps("sglang_runtime")
    add_deps("sglang-telemetry", "sglang-service-control", "sglang-http-transport",
             {inherit = false})
    add_rules("sglang.composition")
    set_values("sglang.composition.manifest", "runtime.json")
    set_values("sglang.composition.coordinator", "service-control")
    add_files("../../core/src/main.cpp")
target_end()

target("plugin-lifecycle-check")
    set_kind("phony")
    set_default(false)
    add_deps("http-transport-check-host")
    on_run(function (target)
        local root = os.projectdir()
        local host = target:dep("http-transport-check-host")
        os.vrunv("python3", {path.join(root, "packages/http-transport/tests/plugin_lifecycle.py"),
                             "--server", path.absolute(host:targetfile(), root),
                             "--include-dir", path.join(root, "core/include"),
                             "--base-manifest", path.absolute(path.join(host:targetdir(),
                                                                        "runtime.json"), root)})
    end)
target_end()

if os.isfile(path.join(os.scriptdir(), "tests/reader_queue/xmake.lua")) then
    includes("tests/reader_queue/xmake.lua")
end
