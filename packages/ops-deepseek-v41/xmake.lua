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
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
    set_values("cuda.rdc", false)
    add_cuflags("--expt-relaxed-constexpr", "--dependency-target-name=",
                "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_files("src/**.cu", {force = {cuflags = "-gencode=arch=compute_100a,code=sm_100a"}})
target_end()

target("sglang-ops-deepseek-v41")
    set_kind("shared")
    set_version("3.0.0")
    set_values("sglang.plugin.name", "ops-deepseek-v41")
    set_targetdir("$(builddir)/packages/ops-deepseek-v41")
    add_rules("sglang.plugin")
    add_includedirs("include")
    add_files("src/plugin.cpp")
    add_headerfiles("include/(sglang/ops/*.h)")
    add_installfiles("LICENSE.CUTLASS", {prefixdir = "share/licenses/sglang-ops-deepseek-v41"})
    add_installfiles("LICENSE.FlashMLA", {prefixdir = "share/licenses/sglang-ops-deepseek-v41"})
target_end()
