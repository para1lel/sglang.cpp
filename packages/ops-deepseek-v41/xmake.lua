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

local flashmla_sources = {"flashmla/build.sh", "flashmla/flashmla_attention.cu",
                          "include/sglang/ops/deepseek_v41.h",
                          "include/sglang/ops/deepseek_v41_flashmla.h"}

if has_config("deepseek-v41") and has_config("deepseek_v41_fused_attention") then
    target("sglang_ops_deepseek_v41_flashmla_archive")
        set_kind("phony")
        set_default(false)
        set_targetdir("$(builddir)/external/flashmla")
        set_values("flashmla.source", os.scriptdir())
        set_values("flashmla.sources", table.unpack(flashmla_sources))
        on_build(function (target)
            import("core.project.depend")

            local source = target:values("flashmla.source")
            local inputs = target:values("flashmla.sources")
            local legacy = os.getenv("SGLANG_FLASHMLA_BUILD_DIR")
            assert(not legacy or legacy == "", "Unset SGLANG_FLASHMLA_BUILD_DIR and use " ..
                   "SGLANG_FLASHMLA_ARCHIVE and SGLANG_FLASHMLA_CUTLASS_ARCHIVE for pinned sources")
            local directory = path.absolute(target:targetdir())
            local archive = path.join(directory, "libsglang_flashmla_attention.a")
            local nvcc = path.join(os.getenv("CONDA_PREFIX"), "bin/nvcc")
            local offline = {os.getenv("SGLANG_FLASHMLA_ARCHIVE") or "",
                             os.getenv("SGLANG_FLASHMLA_CUTLASS_ARCHIVE") or ""}
            local files = {nvcc}
            local fingerprints = table.copy(offline)
            for _, input in ipairs(inputs) do
                table.insert(files, path.join(source, input))
                table.insert(fingerprints, hash.sha256(files[#files]))
            end
            for _, archive_source in ipairs(offline) do
                if archive_source ~= "" then
                    table.insert(files, archive_source)
                    table.insert(fingerprints, hash.sha256(archive_source))
                end
            end
            for _, receipt in ipairs({archive, path.join(directory, "source.sha256"),
                                        path.join(directory, "vendor.sha256"),
                                        path.join(directory, "SHA256SUMS"),
                                        path.join(directory, "nvcc-version.txt")}) do
                table.insert(files, receipt)
            end
            depend.on_changed(function ()
                os.vrunv("bash", {path.join(source, inputs[1]), directory}, {envs = {NVCC = nvcc}})
            end, {dependfile = target:dependfile(archive),
                  files = files, values = fingerprints})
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
            local build = path.absolute(target:dep("sglang_ops_deepseek_v41_flashmla_archive")
                                        :targetdir())
            target:add("linkdirs", build, {interface = true})
            target:data_set("flashmla.archive", path.join(build, "libsglang_flashmla_attention.a"))
        end)
    target_end()
end

if has_config("deepseek-v41") and has_config("deepseek_v41_paged_index") then
    target("sglang_ops_deepseek_v41_paged_index_archive")
        set_kind("phony")
        set_default(false)
        set_targetdir("$(builddir)/external/paged-index")
        set_values("paged_index.source", os.scriptdir())
        on_build(function (target)
            import("core.project.depend")
            local source = target:values("paged_index.source")
            local directory = path.absolute(target:targetdir())
            local archive = path.join(directory, "libsglang_paged_index.a")
            local script = path.join(source, "paged_index/build.sh")
            local nvcc = path.join(os.getenv("CONDA_PREFIX"), "bin/nvcc")
            local files = {nvcc, script, path.join(source, "paged_index/shared-page-table.patch"),
                           path.join(source, "paged_index/deepselect-const-asm.patch"),
                           path.join(source, "paged_index/index_adapter.cu"),
                           path.join(source, "paged_index/vendor_launch.cu"),
                           path.join(source, "paged_index/deepselect_launch.cu"),
                           path.join(source, "include/sglang/ops/deepseek_v41.h"),
                           path.join(source, "include/sglang/ops/detail/paged_index_launch.h"),
                           path.join(source, "include/sglang/ops/deepseek_v41_paged_index.h")}
            for _, file in ipairs({"DeepGEMM", "DeepSelect", "CUTLASS"}) do
                table.insert(files, path.join(source, "paged_index/licenses", file .. "-LICENSE"))
            end
            for _, name in ipairs({"SGLANG_DEEPGEMM_ARCHIVE", "SGLANG_DEEPSELECT_ARCHIVE",
                                   "SGLANG_DEEPGEMM_CUTLASS_ARCHIVE"}) do
                local override = os.getenv(name)
                if override and override ~= "" then
                    table.insert(files, override)
                end
            end
            local fingerprints = {}
            for _, file in ipairs(files) do
                table.insert(fingerprints, hash.sha256(file))
            end
            depend.on_changed(function ()
                os.vrunv("bash", {script, directory}, {envs = {NVCC = nvcc}})
            end, {dependfile = target:dependfile(archive), lastmtime = os.mtime(archive),
                  files = files, values = fingerprints})
        end)
    target_end()

    target("sglang_ops_deepseek_v41_paged_index")
        set_kind("headeronly")
        add_deps("sglang_ops_deepseek_v41_paged_index_archive", {inherit = false})
        add_includedirs("include", path.join(toolkit, "include"), {interface = true})
        add_headerfiles("include/(sglang/ops/deepseek_v41_paged_index.h)")
        add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {interface = true})
        add_links("sglang_paged_index", {interface = true})
        add_syslinks("cuda", "cudart", {interface = true})
        after_load(function (target)
            local archive = target:dep("sglang_ops_deepseek_v41_paged_index_archive")
            local directory = path.absolute(archive:targetdir())
            target:add("linkdirs", directory, {interface = true})
            target:data_set("paged_index.archive", path.join(directory, "libsglang_paged_index.a"))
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
