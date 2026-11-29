local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local core_headers = path.join(os.projectdir(), "core/include")

target("sglang-model-qwen-sampling")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "model-qwen-sampling")
    set_targetdir("$(builddir)/packages/model-qwen-sampling")
    add_rules("sglang.plugin")
    set_values("cuda.rdc", false)
    set_values("cuda.build.devlink", false)
    add_cugencodes("sm_100")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_includedirs("include", core_headers, path.join(toolkit, "include"),
                    "../model-qwen/include", "../ops-sm100/include")
    add_linkdirs(path.join(toolkit, "lib"))
    add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
    add_syslinks("cudart", "cuda")
    add_files("src/*.cpp", "src/*.cu")
    add_headerfiles("include/(sglang/qwen_sampling_api.h)",
                    "../model-qwen/include/(sglang/qwen_logit_records.h)")
    add_headerfiles("../ops-sm100/include/(sglang/ops/sm100/text_records.h)",
                    "../ops-sm100/include/(sglang/ops/sm100/types.h)")
target_end()

local checks = {
    {name = "sampling-check", source = "tests/text/sampling_check.cpp", cuda_fixture = true},
    {name = "constraint-check", source = "tests/text/constraint_check.cpp",
     wrap = "-Wl,--wrap=_ZN6sglang7decoder25gather_constrained_logits" ..
            "EPK13__nv_bfloat16PKiPS1_iP11CUstream_st"},
    {name = "generated-logprobs-check", source = "tests/text/generated_logprobs_check.cpp"},
}

for _, check in ipairs(checks) do
    if has_config(check.name) then
        target(check.name)
            set_kind("binary")
            set_targetdir("$(builddir)/bin")
            add_includedirs("../model-qwen-decoder/include")
            add_deps("sglang_model_qwen_execution_fixture")
            add_deps("sglang-model-qwen-sampling", {inherit = false})
            add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
            add_files(check.source)
            if check.name == "generated-logprobs-check" then
                add_includedirs("../sequence-cache/tests/include", "../sequence-cache/include")
                add_files("../sequence-cache/tests/prefix/prefix_fixture.cpp")
            end
            if check.cuda_fixture then
                add_deps("sglang_ops_sm100_test_fixture")
                add_includedirs("../ops-sm100/tests")
            end
            if check.wrap then
                add_ldflags(check.wrap, {force = true})
            end
        target_end()
    end
end
