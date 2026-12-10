package("sglang-cutlass-headers")
    set_kind("library", {headeronly = true})
    local archive = os.getenv("SGLANG_CUTLASS_ARCHIVE")
    if archive and archive ~= "" then
        set_urls("file://" .. archive, {filename = "cutlass-4.9.0.tar.gz"})
    else
        set_urls("https://codeload.github.com/NVIDIA/cutlass/tar.gz/" ..
                 "0383f97e16189dd5872503395e2f9be7dcf26c3f", {filename = "cutlass-4.9.0.tar.gz"})
    end
    add_versions("4.9.0", "d8aae2b68038c3d5b125c0ffbf7fbe5588b1576f36590c855b748395ef848c29")
    on_install(function (package)
        os.cp("include/*", package:installdir("include"))
        os.cp("tools/util/include/cutlass/util", package:installdir("include/cutlass"))
        os.cp("LICENSE.txt", package:installdir())
    end)
package_end()

if not (has_config("deepseek-v41") and get_config("cutlass-prefix")) then
    add_requires("sglang-cutlass-headers 4.9.0", {system = false})
end
