local toolkit = path.join(get_config("cuda"), "targets/x86_64-linux")
local cutlass = get_config("cutlass-prefix")

target("sglang_ops_deepseek_v41_kernels")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_includedirs("include", {public = true})
    add_sysincludedirs(path.join(toolkit, "include"), path.join(toolkit, "include/cccl"),
                       {public = true})
    if cutlass then
        add_sysincludedirs(path.join(cutlass, "include"))
    else
        add_packages("sglang-cutlass-headers")
    end
    add_packages("sglang-deepgemm-index-headers")
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
    set_values("cuda.rdc", false)
    add_rules("sglang.cuda.device-lto")
    set_values("sglang.cuda.lto_arch", "100a")
    add_cuflags("--expt-relaxed-constexpr", "--dependency-target-name=",
                "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    local sm100 = "-gencode=arch=compute_100a,code=sm_100a"
    add_files("src/**.cu|mega_prefill.cu|mega_prefill/intrinsics.cu|retained_sparse/*.cu",
              {force = {cuflags = sm100}})
    local lto = {"-rdc=true", "-gencode=arch=compute_100a,code=lto_100a"}
    add_files("src/mega_prefill.cu", "src/mega_prefill/intrinsics.cu",
              {force = {cuflags = table.join({sm100}, lto)}})
    add_files("src/retained_sparse/*.cu", {force = {cuflags = lto}})
target_end()

target("sglang-ops-deepseek-v41")
    set_kind("shared")
    set_version("2.1.0")
    set_values("sglang.plugin.name", "ops-deepseek-v41")
    set_targetdir("$(builddir)/packages/ops-deepseek-v41")
    add_rules("sglang.plugin")
    add_deps("sglang_ops_deepseek_v41_kernels")
    add_files("src/*.cpp")
    add_headerfiles("include/(sglang/ops/*.h)")
    add_installfiles("licenses/DeepGEMM.LICENSE",
                     {prefixdir = "share/licenses/sglang-ops-deepseek-v41"})
    add_installfiles("LICENSE.CUTLASS", {prefixdir = "share/licenses/sglang-ops-deepseek-v41"})
    add_installfiles("LICENSE.FlashMLA", {prefixdir = "share/licenses/sglang-ops-deepseek-v41"})
target_end()

if os.isfile(path.join(os.scriptdir(), "tests/operator_oracle.cpp")) then
    target("deepseek-v41-ops-oracle")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_ops_deepseek_v41_kernels")
        add_files("tests/operator_oracle.cpp")
    target_end()
end

target("deepseek-v41-native-attention-oracle")
    set_kind("binary")
    set_default(false)
    set_targetdir("$(builddir)/bin")
    add_deps("sglang_ops_deepseek_v41_kernels")
    add_cugencodes("sm_100a")
    set_values("cuda.rdc", false)
    add_files("tests/native_attention_oracle.cu")
target_end()
