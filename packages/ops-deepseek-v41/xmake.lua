local toolkit = path.join(os.getenv("CONDA_PREFIX"), "targets/x86_64-linux")

target("sglang_ops_deepseek_v41")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_includedirs("include", path.join(toolkit, "include"), {public = true})
    add_headerfiles("include/(sglang/ops/deepseek_v41.h)")
    add_linkdirs(path.join(toolkit, "lib"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", {public = true})
    add_cugencodes("sm_100a")
    set_values("cuda.rdc", false)
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_files("src/*.cu")
    add_files("src/linear_accel/warp_projection.cu")
    add_files("src/linear_accel/packed_projection.cu")
target_end()

if has_config("deepseek-v41") and has_config("deepseek_v41_fused_attention") then
    target("sglang_ops_deepseek_v41_flashmla_archive")
        set_kind("phony")
        set_default(false)
        set_targetdir("$(builddir)/external/flashmla")
        set_values("flashmla.source", os.scriptdir())
        on_build(function (target)
            import("core.project.depend")

            local override = os.getenv("SGLANG_FLASHMLA_BUILD_DIR")
            if override and override ~= "" then
                os.vrunv("sha256sum", {"--check", "SHA256SUMS"}, {curdir = override})
                return
            end
            local source = target:values("flashmla.source")
            local directory = path.absolute(target:targetdir())
            local archive = path.join(directory, "libsglang_flashmla_attention.a")
            local script = path.join(source, "flashmla/build.sh")
            local public = path.join(source, "include/sglang/ops")
            local nvcc = path.join(os.getenv("CONDA_PREFIX"), "bin/nvcc")
            depend.on_changed(function ()
                os.vrunv("bash", {script, directory}, {envs = {NVCC = nvcc}})
            end, {dependfile = target:dependfile(archive), lastmtime = os.mtime(archive),
                  files = {script, path.join(source, "flashmla/flashmla_attention.cu"),
                           path.join(public, "deepseek_v41.h"),
                           path.join(public, "deepseek_v41_flashmla.h"), nvcc}})
        end)
    target_end()

    target("sglang_ops_deepseek_v41_flashmla")
        set_kind("headeronly")
        add_deps("sglang_ops_deepseek_v41_flashmla_archive", {inherit = false})
        add_includedirs("include", path.join(toolkit, "include"), {interface = true})
        add_headerfiles("include/(sglang/ops/deepseek_v41_flashmla.h)")
        add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"),
                     {interface = true})
        add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
        add_links("sglang_flashmla_attention", {interface = true})
        add_syslinks("cuda", "cudart", {interface = true})
        after_load(function (target)
            local build = os.getenv("SGLANG_FLASHMLA_BUILD_DIR")
            if build and build ~= "" then
                assert(path.is_absolute(build), "SGLANG_FLASHMLA_BUILD_DIR must be absolute")
                assert(os.isfile(path.join(build, "libsglang_flashmla_attention.a")),
                       "Build FlashMLA using packages/ops-deepseek-v41/flashmla/build.sh")
            else
                build = path.absolute(target:dep("sglang_ops_deepseek_v41_flashmla_archive")
                                      :targetdir())
            end
            target:add("linkdirs", build, {interface = true})
        end)
    target_end()
end

if os.isfile(path.join(os.scriptdir(), "tests/operator_oracle.cpp")) then
    target("deepseek-v41-ops-oracle")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_ops_deepseek_v41")
        add_files("tests/operator_oracle.cpp")
    target_end()
end
