local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")
local project = os.projectdir()
local ops = path.join(project, "packages/ops-sm100")
local nccl = os.dirs(path.join(prefix, "lib/python*/site-packages/nvidia/nccl"))[1]
if not nccl then
    raise("Tensor parallelism requires the NCCL wheel in the CUDA Pixi environment.")
end

local function add_parallel_sources()
    add_deps("sglang_parallel_mnnvl_cuda")
    add_includedirs(path.join(project, "core/include"), "include", path.join(toolkit, "include"),
                    path.join(nccl, "include"), path.join(project, "packages/ops-sm100/include"),
                    path.join(project, "packages/execution-cuda/include"),
                    path.join(project, "packages/service-control/include"))
    add_linkdirs(path.join(toolkit, "lib"), path.join(nccl, "lib"), {public = true})
    add_linkdirs(path.join(toolkit, "lib/stubs"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), path.join(nccl, "lib"), {public = true})
    add_links(":libnccl.so.2", {public = true})
    add_syslinks("cudart", "cuda", {public = true})
    add_files("src/plugin.cpp", "src/rank_group.cpp", "src/mnnvl_workspace.cpp",
              "src/cuda_error.cpp", "src/dep_group.cpp")
end

target("sglang_parallel_mnnvl_cuda")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_includedirs(path.join(project, "core/include"), "include", path.join(toolkit, "include"),
                    path.join(project, "packages/ops-sm100/include"),
                    path.join(project, "packages/execution-cuda/include"))
    add_rules("sglang.cuda.device-lto")
    set_values("cuda.rdc", false)
    set_values("sglang.cuda.lto_arch", "100a")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_cuflags("--dependency-target-name=", "--expt-relaxed-constexpr",
                "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    local flags = {"-rdc=true", "-gencode=arch=compute_100a,code=lto_100a"}
    add_files("src/mnnvl_ar.cu", {force = {cuflags = flags}})
    on_load(function (target)
        local directory = path.absolute(path.join(target:autogendir(), "cuda-link"), project)
        os.mkdir(directory)
        local device_flags = table.join(flags, {"-DSGLANG_TEXT_DEVICE_ONLY"})
        for _, file in ipairs({"rms_quantize.cu", "text_cuda_primitives.cu"}) do
            local source = path.join(ops, "src/text", file)
            local alias = path.join(directory, target:name() .. "_" .. file)
            if os.islink(alias) and os.readlink(alias) ~= source then
                os.rm(alias)
            end
            if not os.islink(alias) then
                os.ln(source, alias)
            end
            target:add("files", alias, {force = {cuflags = device_flags}})
        end
    end)
target_end()

target("sglang-parallel-runtime")
    set_kind("shared")
    set_version("2.0.0")
    set_targetdir("$(builddir)/packages/parallel-runtime")
    set_values("sglang.plugin.name", "parallel-runtime")
    add_rules("sglang.plugin")
    add_parallel_sources()
    add_headerfiles("include/(sglang/parallel/api.h)", "include/(sglang/parallel/dep_api.h)")
    add_installfiles("src/mnnvl_ar.LICENSE", {prefixdir = "share/licenses/sglang-parallel-runtime"})
target_end()

target("sglang_parallel_client")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs(path.join(project, "core/include"), path.join(toolkit, "include"), "include",
                    {public = true})
    add_files("src/client.cpp")
target_end()

target("sglang_parallel_runtime_test_fixture")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_defines("sglang_plugin_v1=sglang_parallel_runtime_test_plugin_v1")
    add_includedirs("include", {public = true})
    add_parallel_sources()
target_end()

if has_config("tp2-collective-check") then
    target("tp2-collective-check")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_parallel_client")
        add_deps("sglang-parallel-runtime", "sglang-service-control", "sglang-execution-cuda",
                 "sglang-telemetry", {inherit = false})
        add_includedirs(path.join(toolkit, "include"),
                        path.join(project, "packages/execution-cuda/include"),
                        path.join(project, "packages/service-control/include"),
                        path.join(project, "packages/telemetry/include"))
        add_linkdirs(path.join(toolkit, "lib"))
        add_rpathdirs(path.join(toolkit, "lib"))
        add_syslinks("cudart", "dl")
        add_files("tests/decoder/tp2/collective_check.cpp")
    target_end()

    target("tp2-prefill-peer-parity")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_includedirs(path.join(project, "core/include"),
                        path.join(project, "packages/ops-sm100/include"),
                        path.join(project, "packages/ops-sm100-attention/include"),
                        path.join(toolkit, "include"), path.join(nccl, "include"))
        add_linkdirs(path.join(toolkit, "lib"), path.join(nccl, "lib"))
        add_rpathdirs(path.join(toolkit, "lib"), path.join(nccl, "lib"))
        add_links(":libnccl.so.2")
        add_syslinks("cudart", "dl")
        add_files("tests/decoder/tp2/prefill_peer_parity.cpp")
    target_end()
end

if has_config("dep4-transport-check") then
    local plugins = {"sglang-execution-cuda", "sglang-service-control", "sglang-telemetry",
                     "sglang-parallel-runtime"}
    target("dep4-transport-check")
        set_kind("binary")
        set_default(false)
        set_targetdir("$(builddir)/bin")
        add_deps("sglang_runtime")
        add_deps(plugins, {inherit = false})
        add_includedirs("include", path.join(toolkit, "include"))
        add_linkdirs(path.join(toolkit, "lib"))
        add_rpathdirs(path.join(toolkit, "lib"))
        add_syslinks("cudart")
        add_files("tests/dep4/transport.cpp")
        on_run(function (target)
            import("core.base.option")

            local arguments = {}
            for _, name in ipairs(plugins) do
                table.insert(arguments, path.absolute(target:dep(name):targetfile()))
            end
            table.join2(arguments, table.wrap(option.get("arguments")))
            os.vrunv(path.absolute(target:targetfile()), arguments)
        end)
    target_end()
end
