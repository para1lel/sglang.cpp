local function add_codec_prefix(codecs)
    add_sysincludedirs(path.join(codecs, "include"))
    add_linkdirs(path.join(codecs, "lib"), {public = true})
    add_rpathdirs(path.join(codecs, "lib"), {interface = true})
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

target("sglang_media_codecs")
    set_kind("static")
    set_default(false)
    set_targetdir("$(builddir)/lib")
    add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
    add_includedirs("include", {public = true})
    add_files("src/media/display.cpp")
    local codecs = get_config("media-codec-prefix")
    if codecs and #codecs > 0 then
        add_defines("SGLANG_VIDEO_MP4", {public = true})
        add_files("src/media/mp4.cpp")
        add_codec_prefix(codecs)
        add_links("avformat", "avcodec", "swscale", "avutil", {public = true})
    end
    if has_config("deepseek-v41") then
        add_image_codec_prefixes()
        add_defines("SGLANG_IMAGE_JPEG", {public = true})
        add_files("src/media/jpeg.cpp")
        add_links("jpeg", {public = true})
    end
    if has_config("deepseek-v41") or (codecs and #codecs > 0) then
        add_defines("SGLANG_IMAGE_PNG", {public = true})
        add_files("src/media/png.cpp")
        add_links("png16", {public = true})
    end
target_end()

if has_config("deepseek-v41") or has_config("chat-cpu-clock") then
    target("sglang_deepseek_v41_protocol")
        set_kind("static")
        set_default(false)
        set_targetdir("$(builddir)/lib")
        add_cxxflags("-fPIC", "-fno-gnu-unique", {force = true})
        add_deps("sglang_protocol_model_client")
        add_deps("sglang_media_preprocess")
        add_cxxflags("-ffp-contract=off")
        add_includedirs("include", {public = true})
        add_files("src/deepseek_v41/*.cpp")
    target_end()
end

target("sglang-api-tokenization")
    set_kind("shared")
    set_version("1.0.0")
    set_values("sglang.plugin.name", "api-tokenization")
    set_targetdir("$(builddir)/packages/api-tokenization")
    add_rules("sglang.plugin")
    add_deps("sglang_protocol_chat_media")
    add_includedirs("include", "../api-protocols/include", "../model-qwen/include")
    add_headerfiles("include/(sglang/api_tokenization.h)")
    add_files("src/*.cpp")
target_end()
