local companion_sha = "71c84126b8108bff4c061f26fbdb1bc11c3cdd81a8e3b2ccaf11740644f9479d"

package("sglang-deepgemm-index-headers")
    set_kind("library", {headeronly = true})
    add_configs("companion", {type = "string", default = companion_sha})
    local version = "44cba7d28066182852005c59052f035ebc18e211"
    local filename = "deepgemm-" .. version .. ".tar.gz"
    local archive = os.getenv("SGLANG_DEEPGEMM_ARCHIVE")
    if archive and archive ~= "" then
        set_urls("file://" .. archive, {filename = filename})
    else
        set_urls("https://codeload.github.com/deepseek-ai/DeepGEMM/tar.gz/" .. version,
                 {filename = filename})
    end
    add_versions("44cba7d28066182852005c59052f035ebc18e211",
                 "1e2c9444d40e6f65f83ebeccdb9763a64825605c2e57ee0e115ac0cb87b2728a")
    on_install(function (package)
        local include = package:installdir("include")
        os.cp("deep_gemm/include/deep_gemm", include)
        os.cp("LICENSE", package:installdir())
        os.vrunv("python3", {path.join(os.projectdir(), "core/deepgemm-index.py"), include})
    end)
    on_test(function (package)
        local recipe = path.join(os.projectdir(), "core/deepgemm-index.py")
        os.vrunv("python3", {recipe, package:installdir("include"), package:config("companion")})
    end)
package_end()

add_requires("sglang-deepgemm-index-headers 44cba7d28066182852005c59052f035ebc18e211",
             {system = false, configs = {companion = companion_sha}})
