local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local project = os.projectdir()
local attention_dir = path.join(project, "packages/ops-sm100-attention")
local core_headers = path.join(os.projectdir(), "core/include")
local cache_headers = path.join(os.projectdir(), "packages/sequence-cache/include")
local operator_version = get_config("ops-sm100-version") or "1.0.0"
local embedding_implementation = get_config("ops-sm100-embedding") or "scalar"

package("sglang-cutlass-headers")
    set_kind("library", {headeronly = true})
    local archive = os.getenv("SGLANG_CUTLASS_ARCHIVE")
    if archive and archive ~= "" then
        set_urls("file://" .. archive)
    else
        set_urls("https://codeload.github.com/NVIDIA/cutlass/tar.gz/" ..
                 "f8acf1aa78f96ff2f1ba7662fe495e5535c461bf")
    end
    add_versions("4.9.0dev", "773d01d7a901646dd9efff90c6bff183399e7330eefb03684ef0c7a984cb42f2")
    on_install(function (package)
        os.cp("include/*", package:installdir("include"))
        os.cp("tools/util/include/cutlass/util", package:installdir("include/cutlass"))
        os.cp("LICENSE.txt", package:installdir())
    end)
package_end()

add_requires("sglang-cutlass-headers 4.9.0dev", {system = false})

rule("sglang.cuda.device-lto")
    on_load(function (target)
        local shared_sources = target:values("sglang.cuda.lto_shared_sources")
        if shared_sources == nil then
            return
        end
        local arch = target:values("sglang.cuda.lto_arch")
        local flags = table.join({"-rdc=true", "-gencode=arch=compute_" .. arch .. ",code=lto_" ..
                                  arch}, table.wrap(target:values("sglang.cuda.lto_shared_flags")))
        local directory = path.absolute(path.join(target:autogendir(), "cuda-link"),
                                        os.projectdir())
        os.mkdir(directory)
        for _, source in ipairs(table.wrap(shared_sources)) do
            local alias = path.join(directory, target:name() .. "_" .. path.filename(source))
            if os.islink(alias) and os.readlink(alias) ~= source then
                os.rm(alias)
            end
            if not os.islink(alias) then
                os.ln(source, alias)
            end
            target:add("files", alias, {force = {cuflags = flags}})
        end
    end)
    before_link(function (target, opt)
        import("core.base.option")
        import("core.project.depend")
        import("core.tool.linker")
        import("utils.progress")

        local objects = {}
        for _, batch in pairs(target:sourcebatches()) do
            if batch.sourcekind == "cu" then
                table.join2(objects, batch.objectfiles)
            end
        end
        local stem = target:basename() .. "_gpucode.cu"
        local output = target:objectfile(path.join("rules", "cuda", "devlink", stem))
        table.insert(target:objectfiles(), output)

        local arch = target:values("sglang.cuda.lto_arch")
        local link = linker.load("gpucode", "cu", {target = target})
        local flags = {"-m64", "-dlink", "-dlto", "-Xcompiler=-fPIC",
                       "-ccbin=" .. target:tool("cu-ccbin"),
                       "-gencode=arch=compute_" .. arch .. ",code=sm_" .. arch}
        local dryrun = option.get("dry-run")
        depend.on_changed(function ()
            progress.show(opt.progress, "${color.build.target}devlinking.$(mode) %s",
                          path.filename(output))
            if option.get("verbose") then
                print(link:linkcmd(objects, output, {linkflags = flags, rawargs = true}))
            end
            if not dryrun then
                assert(link:link(objects, output, {linkflags = flags}))
            end
        end, {dependfile = target:dependfile(output), lastmtime = os.mtime(output),
              changed = target:is_rebuilt(), values = {link:program(), flags},
              files = objects, dryrun = dryrun})
    end)
rule_end()

local function add_cuda_device_lto(arch, sources)
    add_rules("sglang.cuda.device-lto")
    set_values("sglang.cuda.lto_arch", arch)
    local flags = {"-rdc=true", "-gencode=arch=compute_" .. arch .. ",code=lto_" .. arch}
    for _, source in ipairs(sources) do
        add_files(source, {force = {cuflags = flags}})
    end
end

local function cuda_headers()
    add_includedirs("include", path.join(toolkit, "include"), cache_headers, {public = true})
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {interface = true})
    add_syslinks("cudart", "cuda", {public = true})
end

local function cuda_kernels(arch)
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    set_values("cuda.rdc", false)
    add_defines("sglang=sglang_sm100_kernels")
    add_cugencodes("sm_" .. arch)
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    cuda_headers()
end

target("sglang_ops_sm100_cuda_support")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_defines("sglang=sglang_sm100_kernels")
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
    add_defines("SGLANG_OPS_SM100_PAIRED_EMBEDDING=" ..
                (embedding_implementation == "paired" and "1" or "0"))
    add_files("src/embedding.cu", "src/vision/ops.cu", "src/vision/attention.cu")
    add_files("src/text/text_dimensions.cpp")
    add_files("src/text/draft_seed_fc.cu", "src/text/bf16_head_projection.cu",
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

local function add_provider_sources()
    add_includedirs(core_headers, "../ops-sm100-attention/include")
    add_defines("sglang=sglang_sm100_kernels")
    add_defines("SGLANG_OPS_SM100_VERSION_TEXT=\"" .. operator_version .. "\"")
    add_defines("SGLANG_OPS_SM100_IMPLEMENTATION=\"embedding." .. embedding_implementation .. "\"")
    add_files("src/plugin.cpp", "src/vision/api.cpp", "src/api/*.cpp")
end

target("sglang-ops-sm100")
    set_kind("shared")
    set_version(operator_version)
    set_values("sglang.plugin.name", "ops-sm100")
    set_targetdir("$(builddir)/packages/ops-sm100")
    add_rules("sglang.plugin")
    add_deps("sglang-ops-sm100-attention", {inherit = false})
    add_deps("sglang_ops_sm100_kernels")
    add_provider_sources()
    add_headerfiles("include/(sglang/ops/sm100.h)", "include/(sglang/ops/sm100/*.h)")
target_end()

target("sglang_ops_sm100_test_provider")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_deps("sglang_ops_sm100_kernels")
    add_defines("SGLANG_OPS_SM100_TEST_PROVIDER")
    add_provider_sources()
target_end()

target("sglang_ops_sm100_client")
    set_kind("static")
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs(core_headers, "include", path.join(toolkit, "include"), cache_headers,
                    {public = true})
    add_includedirs("../ops-sm100-attention/include")
    set_values("cuda.rdc", false)
    add_cugencodes("sm_100")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_files("src/client/*.cpp")
    add_files(path.join(attention_dir, "src/text/gqa/device_geometry.cu"),
              path.join(attention_dir, "src/text/gqa/decode_layout.cu"),
              {force = {cuflags = {"-DSGLANG_GQA_HOST_ONLY"}}})
target_end()

target("sglang_ops_sm100_test_fixture")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_includedirs("include", path.join(toolkit, "include"), {public = true})
    add_files("tests/cuda_fixture.cpp")
target_end()

local checks = {
    {name = "gdn-check", cuda = true, wrap = true, sources = {"tests/decoder/gdn_check.cu"},
        defines = {"SGLANG_TEST_GDN_TILED", "SGLANG_TEST_GDN_CHUNK"}},
    {name = "tensor-core-check", sources = {"tests/prefill/tensor_core_check.cpp"}},
    {name = "decode-fp8-alias-check", wrap = true,
        sources = {"tests/decoder/decode_fp8_alias_check.cpp"}},
    {name = "decode-bandwidth-check", wrap = true,
        sources = {"tests/decoder/decode_bandwidth_check.cpp"}},
    {name = "ops-sm100-embedding-check", plugin = true, sources = {"tests/embedding_check.cpp"}},
}

for _, check in ipairs(checks) do
    local config = check.option or check.name
    if has_config(config) then
        target(check.name)
            set_kind("binary")
            set_targetdir("$(builddir)/bin")
            add_deps("sglang_ops_sm100_test_fixture")
            if check.plugin then
                add_deps("sglang-ops-sm100", "sglang-ops-sm100-attention", {inherit = false})
                add_deps("sglang_runtime")
                cuda_headers()
            else
                add_deps("sglang_ops_sm100_kernels")
                add_defines("sglang=sglang_sm100_kernels")
            end
            if check.cuda then
                set_values("cuda.rdc", false)
                set_values("cuda.build.devlink", false)
                add_cugencodes("sm_100")
                add_cuflags("--dependency-target-name=", {force = true})
            end
            if check.defines then
                add_defines(check.defines)
            end
            if check.wrap then
                add_ldflags("-Wl,--wrap=cudaLaunchKernel", {force = true})
            end
            add_files(check.sources)
        target_end()
    end
end
