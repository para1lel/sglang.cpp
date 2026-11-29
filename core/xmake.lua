rule("sglang.plugin")
    on_load(function (target)
        local filename = "lib" .. target:name() .. ".so." .. target:version()
        local exports = path.absolute(path.join(target:autogendir(), "plugin.exports"),
                                      os.projectdir())
        target:set("filename", filename)
        target:add("includedirs", path.join(os.projectdir(), "core/include"))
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
rule_end()

target("sglang_runtime")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_deps("sglang_json")
    add_includedirs("include", {public = true})
    add_syslinks("dl", "pthread", {public = true})
    add_files("src/plugin_*.cpp", "src/semver.cpp")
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
        local coordinator = target:values("sglang.composition.coordinator")
        local manifest = json.encode({coordinator = coordinator, plugins = plugins})
        local filename = target:values("sglang.composition.manifest")
                         or path.filename(target:targetfile()) .. ".runtime.json"
        io.writefile(path.join(directory, filename), manifest .. "\n")
    end)
    on_install(function (target)
        local bindir = target:bindir()
        os.mkdir(bindir)
        os.cp(target:targetfile(), bindir)
        for _, dependency in ipairs(target:orderdeps()) do
            local name = dependency:values("sglang.plugin.name")
            if name then
                local relative = path.relative(dependency:targetdir(), target:targetdir())
                local directory = path.join(bindir, relative)
                os.mkdir(directory)
                os.cp(dependency:targetfile(), directory)
            end
        end
        local filename = target:values("sglang.composition.manifest")
                         or path.filename(target:targetfile()) .. ".runtime.json"
        os.cp(path.join(target:targetdir(), filename), bindir)
    end)
rule_end()

