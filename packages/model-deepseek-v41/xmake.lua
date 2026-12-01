local prefix = os.getenv("CONDA_PREFIX")
local toolkit = path.join(prefix, "targets/x86_64-linux")

package("sglang-deepgemm-headers")
    set_kind("library", {headeronly = true})
    local archive = os.getenv("SGLANG_DEEPGEMM_ARCHIVE")
    if archive and archive ~= "" then
        set_urls("file://" .. archive)
    else
        set_urls("https://codeload.github.com/deepseek-ai/DeepGEMM/tar.gz/" ..
                 "44cba7d28066182852005c59052f035ebc18e211")
    end
    add_versions("2.8.1", "1e2c9444d40e6f65f83ebeccdb9763a64825605c2e57ee0e115ac0cb87b2728a")
    on_install(function (package)
        os.cp("deep_gemm/include/*", package:installdir("include"))
    end)
package_end()

package("sglang-deepgemm-cutlass-headers")
    set_kind("library", {headeronly = true})
    local archive = os.getenv("SGLANG_DEEPGEMM_CUTLASS_ARCHIVE")
    if archive and archive ~= "" then
        set_urls("file://" .. archive)
    else
        set_urls("https://codeload.github.com/NVIDIA/cutlass/tar.gz/" ..
                 "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8")
    end
    add_versions("4.2.1", "2e5890306557bd87136e1d6914e4ee42536050b9116433848175520fd15991f2")
    on_install(function (package)
        os.cp("include/*", package:installdir("include"))
    end)
package_end()

add_requires("sglang-deepgemm-headers 2.8.1", "sglang-deepgemm-cutlass-headers 4.2.1",
             {system = false})

target("sglang_deepseek_v41_megamoe")
    set_kind("static")
    set_languages("cxx20")
    set_targetdir("$(builddir)/lib")
    add_deps("sglang_ops_deepseek_v41")
    add_packages("sglang-deepgemm-headers", "sglang-deepgemm-cutlass-headers")
    add_includedirs("include", "../parallel-runtime/include", "../../core/include")
    add_sysincludedirs(path.join(prefix, "include"), path.join(toolkit, "include"),
                       path.join(toolkit, "include/cccl"))
    add_linkdirs(path.join(toolkit, "lib"), path.join(toolkit, "lib/stubs"), {interface = true})
    add_syslinks("cuda", {interface = true})
    set_values("cuda.rdc", false)
    add_cugencodes("sm_100a")
    add_cuflags("--expt-relaxed-constexpr", "--dependency-target-name=",
                "-Xcompiler=-fPIC,-fno-gnu-unique", {force = true})
    add_files("src/ffn/megamoe.cu", "src/initial_mhc.cu")
target_end()

target("sglang-model-deepseek-v41")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "model-deepseek-v41")
    set_targetdir("$(builddir)/packages/model-deepseek-v41")
    add_rules("sglang.plugin")
    set_values("cuda.rdc", false)
    add_deps("sglang_json", "sglang_tokenizer", "sglang_ops_deepseek_v41",
             "sglang_deepseek_v41_protocol", "sglang_deepseek_v41_megamoe")
    if has_config("deepseek_v41_fused_attention") then
        add_deps("sglang_ops_deepseek_v41_flashmla")
        add_defines("SGLANG_DEEPSEEK_V41_FUSED_ATTENTION=1")
        add_installfiles("../ops-deepseek-v41/flashmla/licenses/*.LICENSE",
                         {prefixdir = "share/licenses/sglang-model-deepseek-v41"})
    end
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
    add_files("src/*.cpp", "src/score.cu", "src/attention/*.cpp",
              "src/engram/*.cpp", "src/engram/*.cu", "src/ffn/*.cpp", "src/ffn/forward.cu",
              "src/dspark/*.cpp", "src/dspark/*.cu")
    add_headerfiles("../model-qwen/include/(sglang/model_api.h)",
                    "../model-qwen/include/(sglang/model_batch_api.h)")
    add_installfiles("licenses/*.LICENSE", {prefixdir = "share/licenses/sglang-model-deepseek-v41"})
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
