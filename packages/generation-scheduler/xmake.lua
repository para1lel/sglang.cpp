target("sglang-generation-scheduler")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_model_qwen_options")
    add_includedirs("include", "../model-qwen/include", "../ops-qwen/include", "../../core/include",
                    {public = true})
    add_includedirs("../api-protocols/include")
    add_files("src/batch_model.cpp", "src/batch_service.cpp", "src/dep_page_cache.cpp",
              "src/dep_service.cpp", "src/client.cpp")
    add_syslinks("pthread", {public = true})
target_end()
