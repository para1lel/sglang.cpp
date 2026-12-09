rule("sglang.plugin")
    on_load(function (target)
        local filename = "lib" .. target:name() .. ".so." .. target:version()
        local exports = path.absolute(path.join(target:autogendir(), "plugin.exports"),
                                      os.projectdir())
        target:set("filename", filename)
        target:add("includedirs", path.join(os.projectdir(), "core/include"))
        target:add("headerfiles", path.join(os.projectdir(),
                                            "core/include/(sglang/core/plugin_api.h)"))
        target:add("cxxflags", "-fno-gnu-unique", {force = true})
        target:add("shflags", "-Wl,-soname," .. filename, "-Wl,--no-undefined",
                   "-Wl,--version-script=" .. exports, {force = true})
        target:data_set("linkdepfiles", {exports})
        target:data_set("sglang.plugin.exports", exports)
    end)
    before_build(function (target)
        local exports = target:data("sglang.plugin.exports")
        local contents = "{ global: sglang_plugin_v1; local: *; };\n"
        if not os.isfile(exports) or io.readfile(exports) ~= contents then
            os.mkdir(path.directory(exports))
            io.writefile(exports, contents)
        end
    end)
    on_install(function (target)
        import("install_artifacts", {rootdir = path.join(os.projectdir(), "core")})
        install_artifacts.package(target)
    end)
rule_end()
rule("sglang.plugin.v2")
    on_load(function (target)
        local filename = "lib" .. target:name() .. ".so." .. target:version()
        local exports = path.absolute(path.join(target:autogendir(), "plugin_v2.exports"),
                                      os.projectdir())
        target:set("filename", filename)
        target:add("includedirs", path.join(os.projectdir(), "core/include"))
        target:add("headerfiles",
                   path.join(os.projectdir(), "core/include/(sglang/core/plugin_api.h)"),
                   path.join(os.projectdir(), "core/include/(sglang/abi/*.h)"))
        target:add("cxxflags", "-fno-gnu-unique", {force = true})
        target:add("shflags", "-Wl,-soname," .. filename, "-Wl,--no-undefined",
                   "-Wl,--version-script=" .. exports, {force = true})
        target:data_set("linkdepfiles", {exports})
        target:data_set("sglang.plugin.v2.exports", exports)
    end)
    before_build(function (target)
        local exports = target:data("sglang.plugin.v2.exports")
        local contents = "{ global: sglang_plugin_v2; local: *; };\n"
        if not os.isfile(exports) or io.readfile(exports) ~= contents then
            os.mkdir(path.directory(exports))
            io.writefile(exports, contents)
        end
    end)
    on_install(function (target)
        import("install_artifacts", {rootdir = path.join(os.projectdir(), "core")})
        install_artifacts.package(target)
    end)
rule_end()
target("sglang_runtime")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_json")
    add_includedirs("include", {public = true})
    add_headerfiles("include/(sglang/core/plugin_api.h)", "include/(sglang/abi/*.h)")
    add_syslinks("dl", "pthread", {public = true})
    add_files("src/plugin_sha256.cpp", "src/plugin_runtime.cpp", "src/plugin_lifecycle.cpp",
              "src/host_runner.cpp")
    on_install(function (target)
        import("install_artifacts", {rootdir = path.join(os.projectdir(), "core")})
        install_artifacts.package(target)
    end)
target_end()
rule("sglang.composition")
    after_build(function (target)
        import("core.base.json")
        local directory = target:targetdir()
        local plugins = {}
        for _, dependency in ipairs(target:orderdeps()) do
            local name = dependency:values("sglang.plugin.name")
            if name then
                table.insert(plugins, {name = name, version = dependency:version(),
                                       path = path.relative(dependency:targetfile(), directory)})
            end
        end
        table.sort(plugins, function (left, right) return left.name < right.name end)
        local manifest = json.encode({plugins = plugins})
        local filename = target:values("sglang.composition.manifest")
                         or path.filename(target:targetfile()) .. ".runtime.json"
        io.writefile(path.join(directory, filename), manifest .. "\n")
    end)
    on_install(function (target)
        import("install_artifacts", {rootdir = path.join(os.projectdir(), "core")})
        install_artifacts.composition(target)
    end)
rule_end()
