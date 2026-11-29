if has_config("chat-output-chunks") then
    target("chat-output-chunks")
        set_kind("binary")
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_model_qwen_text")
        add_includedirs("src/plugin")
        add_files("tests/text/chat_output_chunks.cpp")
    target_end()
end

if not has_config("qwen") then
    return
end

local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local wrap_launch = "-Wl,--wrap=cudaLaunchKernel"
local wrap_prefix_append = "-Wl,--wrap=_ZN6sglang15mxfp8_kv_appendENS_12Mxfp8KvCache" ..
                          "ENS_14Mxfp8PageTableEiiPK13__nv_bfloat16S4_P11CUstream_st" ..
                          "NS_11GqaGeometryE"
local checks = {
    {name = "sampling-check", cuda_fixture = true, sources = {"tests/text/sampling_check.cpp"}},
    {name = "constraint-check", sources = {"tests/text/constraint_check.cpp"},
        wraps = {"-Wl,--wrap=_ZN6sglang7decoder25gather_constrained_logits" ..
                 "EPK13__nv_bfloat16PKiPS1_iP11CUstream_st"}},
    {name = "generated-logprobs-check", sources = {"tests/text/generated_logprobs_check.cpp"}},
    {name = "gdn-routes", option = "gdn-check", operators = true, prefix_fixture = true,
        sources = {"tests/decoder/gdn_routes.cpp"}, wraps = {wrap_launch}},
    {name = "long-decode-routes", option = "long-decode-check", operators = true,
        prefix_fixture = true, sources = {"tests/decoder/long_decode_routes.cpp"},
        wraps = {wrap_launch,
                 "-Wl,--wrap=_ZN6sglang7decoder15RequestProgress6selectERNS0_7RequestERNS0_" ..
                 "9WorkspaceERKNS_14DecoderOptionsERKNS0_19ConstraintWorkspaceEPKNS0_" ..
                 "18SamplingParametersEPvP11CUstream_stPKNS0_23AdjustedLogitsWorkspaceE"}},
    {name = "long-decode-check", raw = true, cuda_fixture = true, cuda = true,
        sources = {"tests/decoder/long_decode_check.cu"}, wraps = {wrap_launch}},
    {name = "decode-bandwidth-check", raw = true, cuda_fixture = true,
        sources = {"tests/decoder/decode_bandwidth_check.cpp"}, wraps = {wrap_launch}},
    {name = "fp8-prefill-tiling-check", raw = true, checkpoint = true, cuda_fixture = true,
        sources = {"tests/text/fp8_prefill_tiling_check.cpp"},
        wraps = {wrap_launch, "-Wl,--wrap=cudaFuncGetAttributes"}},
    {name = "tp2-verification-row-copy-check", cuda_fixture = true,
        sources = {"tests/decoder/tp2/verification_row_copy_check.cpp"}},
    {name = "grouped-head-routes", operators = true, execution = true,
        sources = {"tests/decoder/grouped_head_routes.cpp"},
        wraps = {wrap_launch, "-Wl,--wrap=cudaStreamBeginCapture",
                 "-Wl,--wrap=cudaStreamEndCapture", "-Wl,--wrap=cudaGraphInstantiateWithFlags",
                 "-Wl,--wrap=cudaGraphLaunch",
                 "-Wl,--wrap=cudaMemcpyAsync",
                 "-Wl,--wrap=_ZN6sglang7decoder13sample_logitsEPK13__nv_bfloat16iPi" ..
                 "NS0_18SamplingParametersEiPvP11CUstream_st"}},
    {name = "batch-graph-lanes",
        sources = {"tests/batch/batch_graph_lanes.cpp", "tests/batch/graph_oom.cpp"},
        wraps = {"-Wl,--wrap=_ZN6sglang7decoder11DeviceArena8allocateEm",
                 "-Wl,--wrap=_ZN6sglang7decoder11DeviceArena7releaseEPv"}},
    {name = "lmcache-state", option = "lmcache-state-check", scheduler = true,
        operators = true, execution = true, prefix_fixture = true,
        sources = {"tests/prefix/lmcache_state.cpp", "../generation-scheduler/src/batch_cache.cpp",
                   "../generation-scheduler/src/batch_restore_join.cpp"},
        wraps = {wrap_prefix_append, "-Wl,--wrap=cudaMemcpyAsync", "-Wl,--wrap=cudaFree",
                 "-Wl,--wrap=cudaMalloc", "-Wl,--wrap=cudaEventRecord"}},
    {name = "lmcache-graph", option = "lmcache-state-check", scheduler = true,
        prefix_fixture = true,
        sources = {"tests/prefix/lmcache_graph.cpp",
                   "../generation-scheduler/src/batch_request.cpp"}},
    {name = "lmcache-release", option = "lmcache-state-check", execution = true,
        prefix_fixture = true, sources = {"tests/prefix/lmcache_release.cpp"},
        wraps = {"-Wl,--wrap=cudaEventRecord", "-Wl,--wrap=cudaEventQuery", "-Wl,--wrap=cudaFree",
                 "-Wl,--wrap=cudaIpcGetMemHandle"}},
}

for _, check in ipairs(checks) do
    if has_config(check.option or check.name) then
        target(check.name)
            set_kind("binary")
            set_targetdir("$(builddir)/bin")
            add_includedirs("include", "../execution-cuda/tests")
            add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
            if check.raw then
                add_includedirs("../execution-cuda/include", "../../core/include")
                add_deps("sglang_ops_sm100_kernels")
                if not check.checkpoint then
                    add_defines("sglang=sglang_sm100_kernels")
                end
            else
                add_includedirs("../service-control/include", "../telemetry/include")
                add_deps("sglang_decoder")
                add_files("tests/fixtures/cuda_execution_fixture.cpp",
                          "tests/fixtures/model_execution_fixture.cpp")
            end
            if check.checkpoint then
                add_deps("sglang_checkpoint", "sglang_tokenizer")
            end
            if check.scheduler then
                add_includedirs("../generation-scheduler/include", "../generation-scheduler/src")
                add_cxxflags("-ffunction-sections", "-fdata-sections")
                add_ldflags("-Wl,--gc-sections", {force = true})
            end
            if check.operators then
                add_deps("sglang_ops_sm100_test_provider")
            end
            if check.execution then
                add_deps("sglang_execution_cuda_test_fixture")
            end
            if check.cuda_fixture then
                add_includedirs("../ops-sm100/tests")
                add_deps("sglang_ops_sm100_test_fixture")
            end
            if check.prefix_fixture then
                add_files("tests/prefix/prefix_fixture.cpp")
            end
            if check.cuda then
                set_values("cuda.rdc", false)
                set_values("cuda.build.devlink", false)
                add_cugencodes("sm_100")
                add_cuflags("--dependency-target-name=", {force = true})
            end
            if check.wraps then
                add_ldflags(check.wraps, {force = true})
            end
            add_syslinks("dl")
            add_files(check.sources)
        target_end()
    end
end

if has_config("decoder-batch-plan-check") then
    target("decoder-batch-plan-check")
        set_kind("binary")
        set_targetdir("$(builddir)/bin")
        add_includedirs("include", "../../core/include")
        add_files("tests/decoder/decoder_batch_plan_check.cpp", "src/text/decoder_batch_plan.cpp")
    target_end()
end
