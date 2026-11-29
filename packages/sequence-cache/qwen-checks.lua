if not has_config("lmcache-state-check") then
    return
end

local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local scheduler = "../generation-scheduler"
local wrap_prefix_append = "-Wl,--wrap=_ZN6sglang15mxfp8_kv_appendENS_12Mxfp8KvCache" ..
                           "ENS_14Mxfp8PageTableEiiPK13__nv_bfloat16S4_P11CUstream_st" ..
                           "NS_11GqaGeometryE"
local checks = {
    {name = "lmcache-state", source = "tests/prefix/lmcache_state.cpp",
        scheduler_sources = {path.join(scheduler, "src/batch_cache.cpp"),
                             path.join(scheduler, "src/batch_restore_join.cpp")},
        deps = {"sglang_ops_sm100_test_provider", "sglang_execution_cuda_test_fixture"},
        wraps = {wrap_prefix_append, "-Wl,--wrap=cudaMemcpyAsync", "-Wl,--wrap=cudaFree",
                 "-Wl,--wrap=cudaMalloc", "-Wl,--wrap=cudaEventRecord"}},
    {name = "lmcache-graph", source = "tests/prefix/lmcache_graph.cpp",
        scheduler_sources = {path.join(scheduler, "src/batch_request.cpp")}},
    {name = "lmcache-release", source = "tests/prefix/lmcache_release.cpp",
        deps = {"sglang_execution_cuda_test_fixture"},
        wraps = {"-Wl,--wrap=cudaEventRecord", "-Wl,--wrap=cudaEventQuery", "-Wl,--wrap=cudaFree",
                 "-Wl,--wrap=cudaIpcGetMemHandle"}},
}

for _, check in ipairs(checks) do
    target(check.name)
        set_kind("binary")
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_model_qwen_execution_fixture")
        add_includedirs("tests/include", "../execution-cuda/tests", "../service-control/include",
                        "../telemetry/include", "../model-qwen-decoder/include",
                        "../model-qwen-sampling/include", "../parallel-runtime/include")
        add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
        add_files(check.source, "tests/prefix/prefix_fixture.cpp")
        if check.scheduler_sources then
            add_includedirs("../generation-scheduler/include", "../generation-scheduler/src")
            add_files(check.scheduler_sources)
            add_cxxflags("-ffunction-sections", "-fdata-sections")
            add_ldflags("-Wl,--gc-sections", {force = true})
        end
        if check.deps then
            add_deps(check.deps)
        end
        if check.wraps then
            add_ldflags(check.wraps, {force = true})
        end
    target_end()
end

target("cache-identity-check")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_decoder", "sglang_tokenizer")
    add_includedirs("../model-qwen-decoder/include")
    add_files("tests/prefix/cache_identity_test.cpp")
target_end()
