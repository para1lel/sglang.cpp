local toolkit = path.join(get_config("cuda"), "targets/x86_64-linux")
local cutlass = get_config("cutlass-prefix")

target("sglang_deepseek_v41_kernels")
    set_kind("static")
    set_languages("cxx20")
    set_targetdir("$(builddir)/lib")
    if cutlass then
        add_sysincludedirs(path.join(cutlass, "include"))
    else
        add_packages("sglang-cutlass-headers")
    end
    add_packages("sglang-deepgemm-index-headers")
    add_includedirs("include", "../parallel-runtime/include", "../ops-deepseek-v41/include",
                    "../execution-cuda/include", "../../core/include")
    add_sysincludedirs(path.join(toolkit, "include"), path.join(toolkit, "include/cccl"))
    set_values("cuda.rdc", false)
    add_cugencodes("sm_100a")
    add_cuflags("--expt-relaxed-constexpr", "--dependency-target-name=",
                "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_files("src/ffn/*.cu|forward.cu", "src/mhc_prenorm*.cu", "src/attention/*.cu")
    add_files("src/dspark/wide_head.cu")
    add_files("src/vision/*.cu")
target_end()

target("sglang-model-deepseek-v41")
    set_kind("shared")
    set_version("1.1.0")
    set_values("sglang.plugin.name", "model-deepseek-v41")
    set_targetdir("$(builddir)/packages/model-deepseek-v41")
    add_rules("sglang.plugin")
    set_values("cuda.rdc", false)
    add_deps("sglang_json", "sglang_tokenizer", "sglang_deepseek_v41_protocol",
             "sglang_deepseek_v41_kernels")
    add_deps("sglang-ops-deepseek-v41", "sglang-execution-cuda", {inherit = false})
    add_includedirs("include", "../generation-scheduler/include", "../model-qwen/include",
                    "../parallel-runtime/include", "../sequence-cache/include",
                    "../ops-deepseek-v41/include", "../execution-cuda/include",
                    "../api-tokenization/include")
    add_sysincludedirs(path.join(toolkit, "include"))
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"))
    add_rpathdirs(path.join(toolkit, "lib"))
    add_cugencodes("sm_100a")
    add_cuflags("--dependency-target-name=", "-Xcompiler=-fPIC,-fno-gnu-unique",
                {force = true})
    add_syslinks("cudart", "cuda")
    add_links("icuuc", "icudata", "crypto")
    add_files("src/*.cpp", "src/score.cu", "src/attention/*.cpp",
              "src/ordinary_sampling.cu",
              "src/engram/*.cpp", "src/engram/*.cu", "src/ffn/*.cpp", "src/ffn/forward.cu",
              "src/dspark/*.cpp", "src/dspark/*.cu|wide_head.cu")
    add_files("src/vision/*.cpp")
    add_headerfiles("../model-qwen/include/(sglang/model_api.h)",
                    "../model-qwen/include/(sglang/model_batch_api.h)")
    add_installfiles("licenses/*.LICENSE", {prefixdir = "share/licenses/sglang-model-deepseek-v41"})
target_end()
