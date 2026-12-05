local project = os.projectdir()
local prefix = not has_config("deepseek-v41") and os.getenv("CONDA_PREFIX")

local function cache_crypto()
    if prefix then
        add_sysincludedirs(path.join(prefix, "include"))
        add_linkdirs(path.join(prefix, "lib"), {public = true})
        add_rpathdirs(path.join(prefix, "lib"), {public = true})
    end
    add_links("crypto", {public = true})
    add_syslinks("pthread", {public = true})
end

local function cache_provider()
    add_includedirs("include", path.join(project, "core/include"), {public = true})
    add_files("src/*.cpp")
    cache_crypto()
end

local function cache_client()
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("include", path.join(project, "core/include"), {public = true})
    add_files("src/client/binding.cpp", "src/client/keys.cpp", "src/client/dep_page_cache.cpp")
end

target("sglang-sequence-cache")
    set_kind("shared")
    set_version("2.0.0")
    set_values("sglang.plugin.name", "sequence-cache")
    set_targetdir("$(builddir)/packages/sequence-cache")
    add_rules("sglang.plugin")
    if has_config("qwen") then
        add_defines("SGLANG_SEQUENCE_CACHE_CUDA")
    end
    add_headerfiles("include/(sglang/sequence_cache_api.h)")
    cache_provider()
target_end()

target("sglang_sequence_cache_builtin")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_defines("SGLANG_SEQUENCE_CACHE_BUILTIN")
    cache_provider()
target_end()

target("sglang_sequence_cache_client")
    cache_client()
    add_defines("SGLANG_SEQUENCE_CACHE_RESOLVED_ONLY")
target_end()

target("sglang_sequence_cache_client_fixture")
    cache_client()
    add_deps("sglang_sequence_cache_builtin")
target_end()

target("sglang_sequence_cache_qwen")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_model_qwen_media_identity")
    add_includedirs("include", "../model-qwen/include", path.join(project, "core/include"),
                    {public = true})
    add_includedirs("../ops-sm100/include")
    add_files("src/client/prefix_cache_layout.cpp", "src/client/prefix_payload.cpp")
    if has_config("qwen") then
        add_deps("sglang_cuda_support", "sglang_sequence_cache_client")
        add_includedirs("../execution-cuda/include")
        add_sysincludedirs(path.join(prefix, "targets/x86_64-linux/include"))
        add_files("src/client/kv_residency_policy.cpp", "src/client/prefix_residency.cpp",
                  "src/client/prefix_snapshot.cpp")
    end
    cache_crypto()
target_end()

target("sequence-cache-residency-check")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang-sequence-cache", {inherit = false})
    add_includedirs("include", path.join(project, "core/include"))
    add_files("tests/prefix/residency_plugin.cpp")
    add_syslinks("dl")
target_end()

if has_config("qwen") then
    target("cache-identity-check")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_decoder", "sglang_tokenizer")
        add_includedirs("../model-qwen-decoder/include")
        add_files("tests/prefix/cache_identity_test.cpp")
    target_end()
end
