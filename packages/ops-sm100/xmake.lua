local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local project = os.projectdir()
local embedding_implementation = get_config("ops-sm100-embedding") or "scalar"

local function add_cuda_device_lto(arch, sources)
    add_rules("sglang.cuda.device-lto")
    set_values("sglang.cuda.lto_arch", arch)
    local flags = {"-rdc=true", "-gencode=arch=compute_" .. arch .. ",code=lto_" .. arch}
    for _, source in ipairs(sources) do
        add_files(source, {force = {cuflags = flags}})
    end
end

local function cuda_headers()
    add_includedirs("include", path.join(toolkit, "include"), "../sequence-cache/include",
                    {public = true})
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
end

local function cuda_kernels(arch)
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    set_values("cuda.rdc", false)
    add_cugencodes("sm_" .. arch)
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    cuda_headers()
end

target("sglang_ops_sm100_cuda_support")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    cuda_headers()
    add_files("src/cuda_status.cpp", "src/text/text_cuda_host.cpp")
target_end()

target("sglang_ops_sm100_arch")
    cuda_kernels("100a")
    set_values("sglang.cuda.lto_shared_sources", path.join(project,
               "packages/ops-sm100/src/text/text_cuda_primitives.cu"))
    set_values("sglang.cuda.lto_shared_flags", "-DSGLANG_TEXT_DEVICE_ONLY")
    add_files("src/text/decode_proj_host.cu")
    add_packages("sglang-cutlass-headers")
    add_files("src/text/prefill_down_sm100.cu", {cuflags = "--expt-relaxed-constexpr"})
    add_cuda_device_lto("100a", {
        "src/prefill_fp8_sm100.cu",
        "src/text/decode_proj_sm100.cu",
        "src/text/decode_proj_fp8.cu",
        "src/text/decode_proj_bf16.cu",
        "src/text/draft_depth.cu",
        "src/text/draft_seed_fc_sm100.cu",
        "src/text/prefill_gdn_gates_sm100.cu",
        "src/text/tc_vocab.cu",
    })
target_end()

target("sglang_ops_sm100_kernels")
    cuda_kernels("100")
    add_deps("sglang_ops_sm100_arch", "sglang_ops_sm100_cuda_support")
    add_files("src/embedding.cu", "src/vision/ops.cu", "src/vision/attention.cu")
    add_files("src/text/bf16_head_projection.cu", "src/text/text_dimensions.cpp",
              "src/text/target_fp8.cu")
    add_files("src/text/gdn_chunk.cu", "src/text/gdn_replay_ssm.cu")
    add_cuda_device_lto("100", {
        "src/text_attention_gdn.cu",
        "src/text_normalization.cu",
        "src/text_decode_bandwidth.cu",
        "src/text_ops.cu",
        "src/text/fp8_projection.cu",
        "src/text/fp8_projection_rows.cu",
        "src/text/gdn_prefill.cu",
        "src/text/rms_quantize.cu",
        "src/text/text_cuda_primitives.cu",
    })
target_end()
