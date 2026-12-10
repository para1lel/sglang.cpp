local function add_codec_prefix(codecs)
    add_sysincludedirs(path.join(codecs, "include"))
    add_linkdirs(path.join(codecs, "lib"))
    add_rpathdirs(path.join(codecs, "lib"))
end

local function add_image_codec_prefixes()
    local codecs = get_config("image-codec-prefix")
    if codecs and #codecs > 0 then
        add_codec_prefix(codecs)
        return
    end
    local host = os.getenv("SGLANG_HOST_ROOT") or "/data1/shared/dongwu.chen"
    local default = os.getenv("CONDA_PREFIX") or path.join(host, ".pixi/envs/default")
    local cache = os.getenv("PIXI_CACHE_DIR") or path.join(host, "cache/pixi")
    local png = path.join(cache, "pkgs", "libpng-1.6.59-h922cc85_0")
    local jpeg = path.join(cache, "pkgs", "libjpeg-turbo-3.2.1-h7cc23a3_0")
    if os.isfile(path.join(default, "include/png.h")) and
       os.isfile(path.join(default, "include/jpeglib.h")) then
        add_codec_prefix(default)
    elseif not (os.isfile("/usr/include/png.h") and os.isfile("/usr/include/jpeglib.h")) and
           os.isfile(path.join(png, "include/png.h")) and
           os.isfile(path.join(jpeg, "include/jpeglib.h")) then
        add_codec_prefix(png)
        add_codec_prefix(jpeg)
    end
end

local function find_icu_prefix()
    if not has_config("deepseek-v41") then
        local conda = os.getenv("CONDA_PREFIX")
        if conda and #conda > 0 and os.isfile(path.join(conda, "include/unicode/uchar.h")) then
            return conda
        end
    end
    if os.isfile("/usr/include/unicode/uchar.h") then
        return nil
    end
    local host = os.getenv("SGLANG_HOST_ROOT") or "/data1/shared/dongwu.chen"
    local fallback = path.join(host, ".pixi/envs/default")
    if os.isfile(path.join(fallback, "include/unicode/uchar.h")) then
        return fallback
    end
    return nil
end

target("sglang-serving-http")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "serving-http")
    set_values("sglang.plugin.version", "1.0.0")
    set_targetdir("$(builddir)/packages/serving-http")
    add_rules("sglang.plugin")
    add_deps("sglang_json")
    add_includedirs("include", path.join(os.projectdir(), "core/include"))
    add_files("src/telemetry/*.cpp", "src/http/*.cpp", "src/protocols/*.cpp",
              "src/plugin/*.cpp", "src/media/display.cpp")
    local icu_prefix = find_icu_prefix()
    if icu_prefix then
        add_codec_prefix(icu_prefix)
    end
    add_links("icuuc")
    add_syslinks("pthread")
    local codecs = get_config("media-codec-prefix")
    if codecs and #codecs > 0 then
        add_defines("SGLANG_VIDEO_MP4")
        add_files("src/media/mp4.cpp")
        add_codec_prefix(codecs)
        add_links("avformat", "avcodec", "swscale", "avutil")
    end
    if has_config("deepseek-v41") then
        add_image_codec_prefixes()
        add_defines("SGLANG_IMAGE_JPEG")
        add_files("src/media/jpeg.cpp")
        add_links("jpeg")
    end
    if has_config("deepseek-v41") or (codecs and #codecs > 0) then
        add_defines("SGLANG_IMAGE_PNG")
        add_files("src/media/png.cpp")
        add_links("png16")
    end
target_end()
