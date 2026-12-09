local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local project = os.projectdir()
local core = path.join(project, "core/include")
local pkg = path.join(project, "packages/ops-qwen")
local gqa_device_sources = {
    "src/text/gqa/device_geometry.cu",
    "src/text/gqa/decode_layout.cu",
    "src/text/gqa/prefill_common.cu",
}

local function add_cuda_device_lto(arch, sources)
    add_rules("sglang.cuda.device-lto")
    set_values("sglang.cuda.lto_arch", arch)
    local flags = {"-rdc=true", "-gencode=arch=compute_" .. arch .. ",code=lto_" .. arch}
    for _, source in ipairs(sources) do
        add_files(source, {force = {cuflags = flags}})
    end
end

target("ops_qwen_sm100a_obj")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/packages/ops-qwen/internal")
    set_values("cuda.rdc", false)
    add_cugencodes("sm_100a")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("include", core, path.join(toolkit, "include"), "../model-qwen/include")
    add_packages("sglang-cutlass-headers")
    set_values("sglang.cuda.lto_shared_sources", path.join(pkg, "src/text/text_cuda_primitives.cu"))
    set_values("sglang.cuda.lto_shared_flags", "-DSGLANG_TEXT_DEVICE_ONLY")
    add_files("src/text/decode_proj_host.cu")
    add_files("src/text/prefill_down_sm100.cu", {cuflags = "--expt-relaxed-constexpr"})
    add_cuda_device_lto("100a", table.join(gqa_device_sources, {
        "src/prefill_fp8_sm100.cu",
        "src/text/decode_proj_sm100.cu",
        "src/text/decode_proj_fp8.cu",
        "src/text/decode_proj_bf16.cu",
        "src/text/draft_depth.cu",
        "src/text/draft_seed_fc_sm100.cu",
        "src/text/prefill_gdn_gates_sm100.cu",
        "src/text/tc_vocab.cu",
        "src/text/gqa_decode_long.cu",
        "src/text/gqa_decode_split.cu",
        "src/text/mxfp8_gqa_prefill_tmem.cu",
        "src/text/gqa/tmem_ops.cu",
        "src/text/gqa/tmem_staged.cu",
        "src/text/gqa/tmem_staged_kernels.cu",
    }))
target_end()

target("sglang-ops-qwen")
    set_kind("shared")
    set_version("1.0.0")
    set_targetdir("$(builddir)/packages/ops-qwen")
    set_values("sglang.plugin.name", "ops-qwen")
    set_values("sglang.plugin.version", "1.0.0")
    add_rules("sglang.plugin.v2")
    set_values("cuda.rdc", false)
    set_values("cuda.build.devlink", false)
    add_cugencodes("sm_100")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("include", core, path.join(toolkit, "include"), "../model-qwen/include")
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"))
    add_rpathdirs(path.join(toolkit, "lib"))
    add_syslinks("cudart", "cuda")
    add_deps("ops_qwen_sm100a_obj")
    local shared_sources = {}
    for _, file in ipairs(gqa_device_sources) do
        table.insert(shared_sources, path.join(pkg, file))
    end
    set_values("sglang.cuda.lto_shared_sources", table.unpack(shared_sources))
    set_values("sglang.cuda.lto_shared_flags", "-DSGLANG_GQA_DEVICE_ONLY")
    add_files("src/cuda_status.cpp", "src/plugin.cpp", "src/vision/attention.cu",
              "src/text/gdn_chunk.cu", "src/text/gdn_replay_ssm.cu", "src/text/row_copy.cu",
              "src/sampling/decoder_adjusted_sampling.cu", "src/sampling/sampling_core.cu")
    add_cuda_device_lto("100", {
        "src/text_normalization.cu",
        "src/text_ops.cu",
        "src/text/fp8_projection.cu",
        "src/text/gdn_prefill.cu",
        "src/text/rms_quantize.cu",
        "src/text/text_cuda_primitives.cu",
        "src/mxfp8_gqa.cu",
        "src/mxfp8_gqa_prefill.cu",
        "src/text/gqa/draft_attention.cu",
        "src/text/gqa/ordered_prefill.cu",
    })
target_end()
