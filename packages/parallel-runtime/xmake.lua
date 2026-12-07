local tk, proj = path.join(get_config("cuda"), "targets/x86_64-linux"), os.projectdir()
local core, tki = path.join(proj, "core/include"), path.join(tk, "include")
local nccl, nccl_lib, nccl_dir = get_config("nccl-prefix"), ":libnccl.so.2", nil
local pub, pic = {public = true}, {force = true}
if has_config("qwen") then
    local d = os.dirs(path.join(os.getenv("CONDA_PREFIX"), "lib/python*/site-packages/nvidia/nccl"))
    nccl = nccl or d[1]
    if not nccl then raise("Tensor parallelism requires NCCL in the CUDA Pixi environment.") end
end
if nccl then
    nccl = path.absolute(nccl)
    if not os.isfile(path.join(nccl, "include/nccl.h")) then raise("NCCL missing nccl.h") end
    for _, d in ipairs({"lib", "lib64"}) do
        for _, l in ipairs({"libnccl.so.2", "libnccl.so"}) do
            if not nccl_dir and os.isfile(path.join(nccl, d, l)) then
                nccl_dir, nccl_lib = path.join(nccl, d), ":" .. l
            end
        end
    end
    if not nccl_dir then raise("NCCL prefix is missing a shared library in lib or lib64") end
end
target("sglang_parallel_mnnvl_cuda")
    set_kind("static"); set_default(false); set_targetdir("$(builddir)/lib")
    add_includedirs(core, "include", tki, "../ops-sm100/include", "../execution-cuda/include")
    if nccl then add_sysincludedirs(path.join(nccl, "include")) end
    add_rules("sglang.cuda.device-lto")
    set_values("cuda.rdc", false); set_values("sglang.cuda.lto_arch", "100a")
    add_cxxflags("-fPIC", "-fno-gnu-unique", pic)
    add_cuflags("--dependency-target-name=", "--expt-relaxed-constexpr",
        "-Xcompiler=-fPIC,-fno-gnu-unique", pic)
    local f = {"-rdc=true", "-gencode=arch=compute_100a,code=lto_100a"}
    add_files("src/mnnvl_ar.cu", {force = {cuflags = f}})
    on_load(function(t)
        local dir = path.absolute(path.join(t:autogendir(), "cuda-link"), proj)
        os.mkdir(dir)
        local df = table.join(f, {"-DSGLANG_TEXT_DEVICE_ONLY"})
        for _, fn in ipairs({"rms_quantize.cu", "text_cuda_primitives.cu"}) do
            local src = path.join(proj, "packages/ops-sm100/src/text", fn)
            local dst = path.join(dir, t:name() .. "_" .. fn)
            if os.islink(dst) and os.readlink(dst) ~= src then os.rm(dst) end
            if not os.islink(dst) then os.ln(src, dst) end
            t:add("files", dst, {force = {cuflags = df}})
        end
    end)
target_end()
target("sglang-parallel-runtime")
    set_kind("shared"); set_version("2.0.0"); set_targetdir("$(builddir)/packages/parallel-runtime")
    set_values("sglang.plugin.name", "parallel-runtime"); add_rules("sglang.plugin")
    add_deps("sglang_parallel_mnnvl_cuda")
    add_includedirs(core, "include", tki, "../ops-sm100/include", "../execution-cuda/include",
        "../service-control/include")
    add_linkdirs(path.join(tk, "lib"), path.join(tk, "lib/stubs"), pub)
    add_rpathdirs(path.join(tk, "lib"), pub)
    if nccl then
        add_sysincludedirs(path.join(nccl, "include"))
        add_linkdirs(nccl_dir, pub); add_rpathdirs(nccl_dir, pub)
    end
    add_links(nccl_lib, pub); add_syslinks("cudart", "cuda", pub)
    add_files("src/rank_group.cpp", "src/mnnvl_workspace.cpp", "src/dep_group.cpp")
    add_headerfiles("include/(sglang/parallel/api.h)", "include/(sglang/parallel/dep_api.h)")
    add_installfiles("src/mnnvl_ar.LICENSE", {prefixdir = "share/licenses/sglang-parallel-runtime"})
target_end()
target("sglang_parallel_client")
    set_kind("static"); set_default(false); set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", pic)
    add_includedirs(core, tki, "include", pub)
    add_files("src/client.cpp")
target_end()
