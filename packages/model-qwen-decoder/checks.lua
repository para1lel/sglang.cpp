local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local core_headers = path.join(os.projectdir(), "core/include")
local wrap_launch = "-Wl,--wrap=cudaLaunchKernel"
local checks = {
    {name = "gdn-routes", option = "gdn-check", operators = true, prefix_fixture = true,
        sources = {"tests/decoder/gdn_routes.cpp"}, wraps = {wrap_launch}},
    {name = "long-decode-routes", option = "long-decode-check", operators = true,
        prefix_fixture = true, sources = {"tests/decoder/long_decode_routes.cpp"},
        wraps = {wrap_launch,
                 "-Wl,--wrap=_ZN6sglang7decoder15RequestProgress6selectERNS0_7RequestERNS0_" ..
                 "9WorkspaceERKNS_14DecoderOptionsERKNS0_19ConstraintWorkspaceEPK" ..
                 "30SglangQwenSamplingParametersV1EPvP11CUstream_st" ..
                 "PKNS0_23AdjustedLogitsWorkspaceE"}},
    {name = "fp8-prefill-tiling-check", raw = true, cuda_fixture = true,
        sources = {"tests/text/fp8_prefill_tiling_check.cpp"},
        wraps = {wrap_launch, "-Wl,--wrap=cudaFuncGetAttributes"}},
    {name = "tp2-verification-row-copy-check", cuda_fixture = true,
        sources = {"tests/decoder/tp2/verification_row_copy_check.cpp"}},
    {name = "grouped-head-routes", operators = true, execution = true,
        sources = {"tests/decoder/grouped_head_routes.cpp"},
        wraps = {wrap_launch, "-Wl,--wrap=cudaStreamBeginCapture",
                 "-Wl,--wrap=cudaStreamEndCapture", "-Wl,--wrap=cudaGraphInstantiateWithFlags",
                 "-Wl,--wrap=cudaGraphLaunch", "-Wl,--wrap=cudaMemcpyAsync",
                 "-Wl,--wrap=_ZN6sglang7decoder13sample_logitsEPK13__nv_bfloat16iPi" ..
                 "30SglangQwenSamplingParametersV1EiPvP11CUstream_st"}},
    {name = "batch-graph-lanes",
        sources = {"tests/batch/batch_graph_lanes.cpp", "tests/batch/graph_oom.cpp"},
        wraps = {"-Wl,--wrap=_ZN6sglang7decoder11DeviceArena8allocateEm",
                 "-Wl,--wrap=_ZN6sglang7decoder11DeviceArena7releaseEPv"}},
}

for _, check in ipairs(checks) do
    if has_config(check.option or check.name) then
        target(check.name)
            set_kind("binary")
            set_targetdir("$(builddir)/bin")
            add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
            if check.raw then
                add_includedirs("../execution-cuda/include", core_headers)
                add_deps("sglang_ops_sm100_kernels", "sglang_checkpoint", "sglang_tokenizer")
            else
                add_deps("sglang_model_qwen_execution_fixture")
            end
            if check.operators then
                add_deps("sglang_ops_sm100_test_provider")
            end
            if check.execution then
                add_deps("sglang_execution_cuda_test_fixture")
                add_includedirs("../execution-cuda/tests")
            end
            if check.cuda_fixture then
                add_deps("sglang_ops_sm100_test_fixture")
                add_includedirs("../ops-sm100/tests")
            end
            if check.prefix_fixture then
                add_includedirs("../sequence-cache/tests/include")
                add_files("../sequence-cache/tests/prefix/prefix_fixture.cpp")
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
        add_includedirs("include", core_headers, "../model-qwen/include")
        add_files("tests/decoder/decoder_batch_plan_check.cpp", "src/text/decoder_batch_plan.cpp")
    target_end()
end
