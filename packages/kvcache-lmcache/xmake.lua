local core_headers = path.join(os.projectdir(), "core/include")

target("sglang-kvcache-lmcache")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "kvcache-lmcache")
    set_values("sglang.plugin.version", "1.0.0")
    set_targetdir("$(builddir)/packages/kvcache-lmcache")
    add_rules("sglang.plugin.v2")
    add_deps("sglang_json")
    add_includedirs("include", core_headers)
    add_syslinks("rt", "dl", "pthread")
    add_files(
        "src/config.cpp",
        "src/protocol.cpp",
        "src/supervisor.cpp",
        "src/service.cpp",
        "src/plugin.cpp"
    )
    add_installfiles("tools/sglang_lmcache_v059.py", "tools/sglang_lmcache_disk.py",
                     {prefixdir = "packages/kvcache-lmcache"})
    after_build(function (target)
        local sources = target:installfiles(target:targetdir())
        for _, source in ipairs(sources) do
            os.cp(source, path.join(target:targetdir(), path.filename(source)))
        end
    end)
target_end()
