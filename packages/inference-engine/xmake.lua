local core_headers = path.join(os.projectdir(), "core/include")

target("sglang-inference-engine")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "inference-engine")
    set_targetdir("$(builddir)/packages/inference-engine")
    add_rules("sglang.plugin")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_json")
    add_includedirs("include", core_headers)
    add_syslinks("pthread")
    add_files("src/dep_page_cache.cpp", "src/dep_lmcache.cpp", "src/dep_state.cpp",
              "src/dep_overlap.cpp", "src/model_adapter.cpp", "src/batch_engine.cpp",
              "src/dep_engine.cpp", "src/engine_service.cpp", "src/plugin.cpp")
target_end()
