local tk = path.join(get_config("cuda"), "targets/x86_64-linux")
local proj = os.projectdir()
local core = path.join(proj, "core/include")
local tki = path.join(tk, "include")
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
target("sglang-runtime-cuda")
    set_kind("shared")
    set_version("1.0.0")
    set_targetdir("$(builddir)/packages/runtime-cuda")
    set_values("sglang.plugin.name", "runtime-cuda")
    set_values("sglang.plugin.version", "1.0.0")
    add_rules("sglang.plugin.v2")
    set_values("cuda.rdc", false)
    set_values("cuda.build.devlink", false)
    add_cugencodes("sm_100a")
    add_cxxflags("-fPIC", "-fno-gnu-unique", pic)
    add_cuflags("--dependency-target-name=", "--expt-relaxed-constexpr",
                "-Xcompiler=-fPIC,-fno-gnu-unique", pic)
    add_includedirs(core, "include", tki)
    add_linkdirs(path.join(tk, "lib"), path.join(tk, "lib/stubs"), pub)
    add_rpathdirs(path.join(tk, "lib"), pub)
    if nccl then
        add_sysincludedirs(path.join(nccl, "include"))
        add_linkdirs(nccl_dir, pub)
        add_rpathdirs(nccl_dir, pub)
    end
    add_links(nccl_lib, pub)
    add_syslinks("cudart", "cuda", pub)
    add_files("src/arena.cpp", "src/mnnvl_workspace.cpp", "src/mnnvl_ar.cu",
              "src/dep_group.cpp", "src/runtime_plugin.cpp")
    add_installfiles("src/mnnvl_ar.LICENSE", {prefixdir = "share/licenses/sglang-runtime-cuda"})
target_end()
