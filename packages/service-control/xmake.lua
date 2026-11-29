local function service_provider(target_name, version)
    target(target_name)
        set_kind("shared")
        set_version(version)
        set_default(false)
        set_values("sglang.plugin.name", "service-control")
        set_targetdir("$(builddir)/packages/service-control")
        add_rules("sglang.plugin")
        add_deps("sglang-telemetry", {inherit = false})
        add_defines('SGLANG_SERVICE_CONTROL_PACKAGE_VERSION="' .. version .. '"')
        add_includedirs("include", "../telemetry/include")
        add_headerfiles("include/(sglang/service_control.h)")
        add_files("src/service_control.cpp")
    target_end()
end

service_provider("sglang-service-control", "1.0.0")
service_provider("sglang-service-control-update", "1.0.1")

target("sglang-service-control-fixture")
    set_kind("shared")
    set_version("1.0.0")
    set_default(false)
    set_targetdir("$(builddir)/packages/service-control")
    add_rules("sglang.plugin")
    add_includedirs("include")
    add_files("tests/fixture.cpp")
    add_syslinks("pthread")
target_end()

target("service-control-check")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_runtime")
    add_deps("sglang-telemetry", "sglang-service-control", "sglang-service-control-update",
             "sglang-service-control-fixture", {inherit = false})
    add_includedirs("include", "../telemetry/include")
    add_files("tests/lifecycle.cpp")
    on_run(function (target)
        local arguments = {}
        local plugins = {"sglang-telemetry", "sglang-service-control",
                         "sglang-service-control-update", "sglang-service-control-fixture"}
        for _, name in ipairs(plugins) do
            local filename = target:dep(name):targetfile()
            table.insert(arguments, path.absolute(filename, os.projectdir()))
        end
        os.vrunv(path.absolute(target:targetfile(), os.projectdir()), arguments)
    end)
target_end()
