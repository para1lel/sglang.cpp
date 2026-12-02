local toolkit = path.join(get_config("cuda"), "targets/x86_64-linux")
local project = os.projectdir()
local ops = path.join(project, "packages/ops-sm100")
local nccl = get_config("nccl-prefix")
local nccl_library = ":libnccl.so.2"
if has_config("qwen") then
    local prefix = os.getenv("CONDA_PREFIX")
    nccl = nccl or os.dirs(path.join(prefix, "lib/python*/site-packages/nvidia/nccl"))[1]
    if not nccl then
        raise("Tensor parallelism requires NCCL in the CUDA Pixi environment.")
    end
end
local nccl_libdir
if nccl then
    nccl = path.absolute(nccl)
    if not os.isfile(path.join(nccl, "include/nccl.h")) then
        raise("NCCL prefix is missing include/nccl.h")
    end
    for _, directory in ipairs({"lib", "lib64"}) do
        for _, library in ipairs({"libnccl.so.2", "libnccl.so"}) do
            if not nccl_libdir and os.isfile(path.join(nccl, directory, library)) then
                nccl_libdir = path.join(nccl, directory)
                nccl_library = ":" .. library
            end
        end
    end
    if not nccl_libdir then
        raise("NCCL prefix is missing a shared library in lib or lib64")
    end
end

local function add_nccl()
    if nccl then
        add_sysincludedirs(path.join(nccl, "include"))
        add_linkdirs(nccl_libdir, {public = true})
        add_rpathdirs(nccl_libdir, {public = true})
    end
    add_links(nccl_library, {public = true})
end

local function add_parallel_sources()
    add_deps("sglang_parallel_mnnvl_cuda")
    add_includedirs(path.join(project, "core/include"), "include", path.join(toolkit, "include"),
                    path.join(project, "packages/ops-sm100/include"),
                    path.join(project, "packages/execution-cuda/include"),
                    path.join(project, "packages/service-control/include"))
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {public = true})
    add_rpathdirs(path.join(toolkit, "lib"), {public = true})
    add_nccl()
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
                        path.join(toolkit, "include"))
        add_linkdirs(path.join(toolkit, "lib"))
        add_rpathdirs(path.join(toolkit, "lib"))
        add_nccl()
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
