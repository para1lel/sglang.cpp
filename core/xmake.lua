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
