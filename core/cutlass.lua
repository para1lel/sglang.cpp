package("sglang-cutlass-headers")
    set_kind("library", {headeronly = true})
    local archive = os.getenv("SGLANG_CUTLASS_ARCHIVE")
    if archive and archive ~= "" then
        set_urls("file://" .. archive, {filename = "cutlass-4.9.0dev.tar.gz"})
    else
        set_urls("https://codeload.github.com/NVIDIA/cutlass/tar.gz/" ..
                 "f8acf1aa78f96ff2f1ba7662fe495e5535c461bf", {filename = "cutlass-4.9.0dev.tar.gz"})
    end
    add_versions("4.9.0dev", "773d01d7a901646dd9efff90c6bff183399e7330eefb03684ef0c7a984cb42f2")
    on_install(function (package)
        os.cp("include/*", package:installdir("include"))
        os.cp("tools/util/include/cutlass/util", package:installdir("include/cutlass"))
        os.cp("LICENSE.txt", package:installdir())
    end)
package_end()

if not (has_config("deepseek-v41") and get_config("cutlass-prefix")) then
    add_requires("sglang-cutlass-headers 4.9.0dev", {system = false})
end
