local root = os.projectdir()
local toolkit = path.join(os.getenv("CONDA_PREFIX"), "targets/x86_64-linux")
local operator_dir = path.join(root, "packages/ops-sm100")
local core_headers = path.join(root, "core/include")
local attention_version = get_config("ops-sm100-attention-version") or "1.0.0"
local gqa_device_sources = {
    "src/text/gqa/device_geometry.cu",
    "src/text/gqa/decode_layout.cu",
    "src/text/gqa/prefill_common.cu",
}

local function attention_kernels(arch)
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    set_values("cuda.rdc", false)
    add_defines("sglang=sglang_sm100_kernels")
    add_cugencodes("sm_" .. arch)
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("include", "../ops-sm100/include", path.join(toolkit, "include"),
                    "../sequence-cache/include", {public = true})
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
end

local function add_cuda_device_lto(arch, sources)
    add_rules("sglang.cuda.device-lto")
    set_values("sglang.cuda.lto_arch", arch)
    local flags = {"-rdc=true", "-gencode=arch=compute_" .. arch .. ",code=lto_" .. arch}
    for _, source in ipairs(sources) do
        add_files(source, {force = {cuflags = flags}})
    end
end

target("sglang_ops_sm100_attention_arch")
    attention_kernels("100a")
    add_packages("sglang-cutlass-headers")
    add_files("src/text/gqa/geometry.cpp")
    add_cuda_device_lto("100a", table.join(gqa_device_sources, {
        "src/text/gqa_decode_long.cu",
        "src/text/gqa_decode_split.cu",
        "src/text/mxfp8_gqa_prefill_tmem.cu",
        "src/text/gqa/tmem_ops.cu",
        "src/text/gqa/tmem_staged.cu",
        "src/text/gqa/tmem_staged_kernels.cu",
    }))
target_end()

target("sglang_ops_sm100_attention_kernels")
    attention_kernels("100")
    add_deps("sglang_ops_sm100_attention_arch", "sglang_ops_sm100_cuda_support")
    local package_dir = path.join(root, "packages/ops-sm100-attention")
    local shared_sources = {path.join(operator_dir, "src/text/text_cuda_primitives.cu")}
    for _, file in ipairs(gqa_device_sources) do
        table.insert(shared_sources, path.join(package_dir, file))
    end
    set_values("sglang.cuda.lto_shared_sources", table.unpack(shared_sources))
    set_values("sglang.cuda.lto_shared_flags", "-DSGLANG_GQA_DEVICE_ONLY",
               "-DSGLANG_TEXT_DEVICE_ONLY")
    add_cuda_device_lto("100", {
        "src/mxfp8_gqa.cu",
        "src/mxfp8_gqa_prefill.cu",
        "src/text_attention_gqa.cu",
        "src/text/gqa/draft_attention.cu",
        "src/text/gqa/kv_append.cu",
        "src/text/gqa/ordered_prefill.cu",
        "src/text/gqa/paged_decode.cu",
        "src/text/gqa/target_split.cu",
    })
target_end()

local function add_provider_sources()
    add_includedirs(core_headers)
    add_defines("sglang=sglang_sm100_kernels")
    add_defines("SGLANG_OPS_SM100_ATTENTION_VERSION_TEXT=\"" .. attention_version .. "\"")
    add_deps("sglang_ops_sm100_attention_kernels")
    add_files("src/plugin.cpp", "src/api/*.cpp")
end

target("sglang-ops-sm100-attention")
    set_kind("shared")
    set_version(attention_version)
    set_values("sglang.plugin.name", "ops-sm100-attention")
    set_targetdir("$(builddir)/packages/ops-sm100-attention")
    add_rules("sglang.plugin")
    add_provider_sources()
    add_headerfiles("include/(sglang/ops/sm100_attention.h)")
    add_headerfiles("../ops-sm100/include/(sglang/ops/sm100.h)",
                    "../ops-sm100/include/(sglang/ops/sm100/*.h)")
target_end()

target("sglang_ops_sm100_attention_test_provider")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_defines("SGLANG_OPS_SM100_ATTENTION_TEST_PROVIDER")
    add_provider_sources()
target_end()

local checks = {
    {name = "mxfp8-gqa-check", cuda = true, base_ops = true,
        sources = {"tests/mxfp8_gqa_check.cu", "tests/mxfp8_gqa_prefill_check.cu",
                   "tests/mxfp8_gqa_flash_check.cu", "tests/mxfp8_gqa_short_prefill_check.cu"}},
    {name = "gqa-split-fp64-check", option = "long-decode-check",
        sources = {"tests/decoder/gqa_split_fp64_check.cpp"}},
    {name = "long-decode-check", cuda = true, wrap = true,
        sources = {"tests/decoder/long_decode_check.cu"}},
    {name = "tp2-local-attention-check", base_ops = true,
        sources = {"tests/decoder/tp2/local_attention_check.cpp"}},
}

for _, check in ipairs(checks) do
    if has_config(check.option or check.name) then
        target(check.name)
            set_kind("binary")
            set_targetdir("$(builddir)/bin")
            add_deps("sglang_ops_sm100_attention_kernels", "sglang_ops_sm100_test_fixture")
            add_includedirs("../ops-sm100/tests")
            if check.base_ops then
                add_deps("sglang_ops_sm100_kernels")
            end
            add_defines("sglang=sglang_sm100_kernels")
            if check.cuda then
                add_syslinks("cudart")
                set_values("cuda.rdc", false)
                set_values("cuda.build.devlink", false)
                add_cugencodes("sm_100")
                add_cuflags("--dependency-target-name=", {force = true})
            end
            if check.wrap then
                add_syslinks("dl")
                add_ldflags("-Wl,--wrap=cudaLaunchKernel", {force = true})
            end
            add_files(check.sources)
        target_end()
    end
end
