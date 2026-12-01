local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")

target("sglang-model-deepseek-v41")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "model-deepseek-v41")
    set_targetdir("$(builddir)/packages/model-deepseek-v41")
    add_rules("sglang.plugin")
    set_values("cuda.rdc", false)
    add_deps("sglang_json", "sglang_tokenizer", "sglang_ops_deepseek_v41",
             "sglang_deepseek_v41_protocol")
    add_includedirs("include", "../generation-scheduler/include", "../model-qwen/include",
                    "../parallel-runtime/include", "../sequence-cache/include",
                    "../ops-deepseek-v41/include", "../api-tokenization/include")
    add_sysincludedirs(path.join(prefix, "include"), path.join(toolkit, "include"))
    add_linkdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
    add_rpathdirs(path.join(prefix, "lib"), path.join(toolkit, "lib"))
    add_cugencodes("sm_100a")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique",
                {force = true})
    add_syslinks("cudart", "cublas")
    add_links("icuuc", "icudata", "crypto")
    add_files("src/*.cpp", "src/attention/*.cpp",
              "src/engram/*.cpp", "src/engram/*.cu", "src/ffn/*.cpp", "src/ffn/*.cu",
              "src/dspark/*.cpp", "src/dspark/*.cu")
    add_headerfiles("../model-qwen/include/(sglang/model_api.h)",
                    "../model-qwen/include/(sglang/model_batch_api.h)")
target_end()

target("deepseek-v41-production-oracle")
    set_kind("phony")
    set_default(false)
    on_run(function ()
        import("core.base.option")
        local script = path.join(os.projectdir(),
                                 "packages/model-deepseek-v41/tests/production_oracle.py")
        os.vrunv("python3", table.join({"-IB", script}, option.get("arguments") or {}))
    end)
target_end()
