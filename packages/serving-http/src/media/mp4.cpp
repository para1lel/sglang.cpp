#include "sglang/serving_http/media_codec.h"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/common.h>
#include <libavutil/mathematics.h>
#include <libswscale/swscale.h>
}
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <span>
#include <stdexcept>

namespace sglang::serving_http {
namespace {

using IA = std::invalid_argument;
constexpr int kMaxSourceFrames = 256;
constexpr int kMaxPackets = 4096;
constexpr std::size_t kMaxRgbBytes = std::size_t{16} * 1024 * 1024;
constexpr int kIoBuf = 4096;
constexpr unsigned kMp4vTag = MKTAG('m', 'p', '4', 'v');

constexpr auto chk = [](bool ok, const char* m) {
    if (!ok)
        throw IA(m);
};
constexpr auto valid_dims = [](int h, int w) {
    return h >= min_media_dimension && h <= max_media_dimension && w >= min_media_dimension &&
           w <= max_media_dimension;
};

struct Mp4Reader {
    std::span<const std::uint8_t> bytes;
    std::int64_t offset = 0;
};

int read_bytes(void* opaque, std::uint8_t* dst, int size) {
    auto& src = *static_cast<Mp4Reader*>(opaque);
    const auto n =
        std::min<std::int64_t>(size, static_cast<std::int64_t>(src.bytes.size()) - src.offset);
    if (n <= 0)
        return AVERROR_EOF;
    std::memcpy(dst, src.bytes.data() + src.offset, n);
    src.offset += n;
    return static_cast<int>(n);
}

struct SeekOp {
    std::int64_t off = 0;
    int whence = 0;
};

std::int64_t do_seek_bytes(Mp4Reader& src, SeekOp op) {
    const auto len = static_cast<std::int64_t>(src.bytes.size());
    const auto mode = static_cast<unsigned>(op.whence) & ~static_cast<unsigned>(AVSEEK_FORCE);
    if (mode == AVSEEK_SIZE)
        return len;
    std::int64_t base = 0;
    if (mode == SEEK_CUR)
        base = src.offset;
    else if (mode == SEEK_END)
        base = len;
    else if (mode != SEEK_SET)
        return AVERROR(EINVAL);
    if (op.off < -base || op.off > len - base)
        return AVERROR(EINVAL);
    return src.offset = base + op.off;
}

std::int64_t seek_bytes(void* opaque, std::int64_t off, int whence) {
    return do_seek_bytes(*static_cast<Mp4Reader*>(opaque), {off, whence});
}

int alloc_frame(AVCodecContext* c, AVFrame* f, int flags) {
    return valid_dims(f->height, f->width) && f->height == c->height && f->width == c->width
               ? avcodec_default_get_buffer2(c, f, flags)
               : AVERROR_INVALIDDATA;
}

struct Mp4Decoder {
    Mp4Reader source;
    AVIOContext* io = nullptr;
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    SwsContext* colors = nullptr;
    bool opened = false;
    explicit Mp4Decoder(const std::vector<std::uint8_t>& bytes) : source{bytes} {
    }
    Mp4Decoder(const Mp4Decoder&) = delete;
    Mp4Decoder& operator=(const Mp4Decoder&) = delete;
    Mp4Decoder(Mp4Decoder&&) = delete;
    Mp4Decoder& operator=(Mp4Decoder&&) = delete;
    ~Mp4Decoder() {
        sws_freeContext(colors);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        if (opened)
            avformat_close_input(&format);
        else
            avformat_free_context(format);
        if (io != nullptr) {
            av_freep(static_cast<void*>(&io->buffer));
            avio_context_free(&io);
        }
    }
    void open() {
        const auto* demuxer = av_find_input_format("mov");
        const auto* impl = avcodec_find_decoder(AV_CODEC_ID_MPEG4);
        if ((demuxer == nullptr) || (impl == nullptr))
            throw std::runtime_error("FFmpeg requires the MOV demuxer and MPEG-4 Part 2 decoder");
        auto* buf = static_cast<unsigned char*>(av_malloc(kIoBuf));
        if (buf == nullptr)
            throw std::bad_alloc();
        io = avio_alloc_context(buf, kIoBuf, 0, &source, read_bytes, nullptr, seek_bytes);
        if (io == nullptr) {
            av_free(buf);
            throw std::bad_alloc();
        }
        format = avformat_alloc_context();
        codec = avcodec_alloc_context3(impl);
        packet = av_packet_alloc();
        frame = av_frame_alloc();
        if ((format == nullptr) || (codec == nullptr) || (packet == nullptr) || (frame == nullptr))
            throw std::bad_alloc();
        format->pb = io;
        format->flags =
            static_cast<int>(static_cast<unsigned>(format->flags) | AVFMT_FLAG_CUSTOM_IO);
        format->io_open = [](auto*, auto**, const char*, int, auto**) -> int {
            return AVERROR(EPERM);
        };
        format->max_streams = 8;
        chk(avformat_open_input(&format, nullptr, demuxer, nullptr) >= 0, "Invalid MP4 container");
        opened = true;
    }
    void open_codec(const AVCodecParameters& params) const {
        chk(avcodec_parameters_to_context(codec, &params) >= 0, "Invalid MPEG-4 video parameters");
        codec->thread_count = 1;
        codec->max_pixels = std::int64_t{max_media_dimension} * max_media_dimension;
        codec->get_buffer2 = alloc_frame;
        codec->err_recognition = AV_EF_EXPLODE;
        chk(avcodec_open2(codec, nullptr, nullptr) >= 0, "Cannot decode MPEG-4 Part 2 video");
    }
    void copy_rgb(DecodedMedia& decoded, std::size_t idx, std::size_t fb) {
        const auto pix = static_cast<AVPixelFormat>(frame->format);
        chk(pix == AV_PIX_FMT_YUV420P || pix == AV_PIX_FMT_YUVJ420P,
            "Expected 8-bit YUV420 MPEG-4 Part 2 video");
        colors = sws_getCachedContext(colors, frame->width, frame->height, pix, frame->width,
                                      frame->height, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr,
                                      nullptr, nullptr);
        if (colors == nullptr)
            throw std::runtime_error("Cannot initialize video RGB conversion");
        const std::array<std::uint8_t*, 4> dst{decoded.rgb.data() + (idx * fb)};
        const std::array<int, 4> stride{frame->width * 3};
        chk(sws_scale(colors, frame->data, frame->linesize, 0, frame->height, dst.data(),
                      stride.data()) == frame->height,
            "Cannot convert MPEG-4 frame to RGB8");
    }
};

const AVStream& video_stream(const AVFormatContext& fmt) {
    const AVStream* vid = nullptr;
    for (unsigned i = 0; i < fmt.nb_streams; ++i) {
        const auto* st = fmt.streams[i];
        if (st->codecpar->codec_type != AVMEDIA_TYPE_VIDEO)
            continue;
        const auto& c = *st->codecpar;
        chk((vid == nullptr) && c.codec_id == AV_CODEC_ID_MPEG4 && c.codec_tag == kMp4vTag &&
                (av_packet_side_data_get(c.coded_side_data, c.nb_coded_side_data,
                                         AV_PKT_DATA_DISPLAYMATRIX) == nullptr),
            "Expected one unrotated MPEG-4 Part 2 video track");
        vid = st;
    }
    chk((vid != nullptr) && vid->nb_frames >= 2 && vid->nb_frames <= kMaxSourceFrames &&
            vid->time_base.num > 0 && vid->time_base.den > 0,
        "MP4 needs 2 to 256 source frames and a valid time base");
    return *vid;
}

struct FrameSelection {
    const AVStream* stream = nullptr;
    DecodedMedia decoded;
    std::size_t frame_bytes = 0;
    int received = 0;
    std::size_t selected = 0;
    std::int64_t first_pts = AV_NOPTS_VALUE;
    void receive(Mp4Decoder& dec) {
        while (true) {
            const int st = avcodec_receive_frame(dec.codec, dec.frame);
            if (st == AVERROR(EAGAIN) || st == AVERROR_EOF)
                return;
            const auto& f = *dec.frame;
            chk(st >= 0 && received != decoded.video.source_frame_count &&
                    f.best_effort_timestamp != AV_NOPTS_VALUE &&
                    (static_cast<unsigned>(f.flags) & AV_FRAME_FLAG_CORRUPT) == 0,
                "Invalid or inconsistent MPEG-4 video frame");
            if (received == 0) {
                first_pts = f.best_effort_timestamp;
                chk(valid_dims(f.height, f.width), "MP4 dimensions must be in [16, 1024]");
                frame_bytes = std::size_t{3} * f.height * f.width;
                const auto nf = decoded.video.frame_indices.size();
                chk(frame_bytes <= kMaxRgbBytes / nf,
                    "MP4 exceeds the 16 MiB selected RGB8 budget");
                decoded.height = f.height;
                decoded.width = f.width;
                decoded.rgb.resize((nf * frame_bytes) + AV_INPUT_BUFFER_PADDING_SIZE);
            } else {
                chk(f.height == decoded.height && f.width == decoded.width,
                    "MPEG-4 frame dimensions changed during decode");
            }
            chk(av_sat_sub64(f.best_effort_timestamp, first_pts) ==
                    av_rescale_q(received, av_inv_q(stream->avg_frame_rate), stream->time_base),
                "MP4 requires constant-rate presentation timestamps");
            if (selected < decoded.video.frame_indices.size() &&
                received == decoded.video.frame_indices[selected])
                dec.copy_rgb(decoded, selected++, frame_bytes);
            ++received;
            av_frame_unref(dec.frame);
        }
    }
};

}

DecodedMedia decode_mp4(const std::vector<std::uint8_t>& bytes, int selected_frames) {
    chk(bytes.size() >= 16 && std::memcmp(bytes.data() + 4, "ftyp", 4) == 0 &&
            selected_frames >= 2 && selected_frames <= max_selected_frames,
        "Invalid MP4 data URL or selected frame count");
    Mp4Decoder dec(bytes);
    dec.open();
    const auto& st = video_stream(*dec.format);
    const auto fps = av_q2d(st.avg_frame_rate);
    chk(std::isfinite(fps) && fps >= 0.001 && fps <= 1000,
        "MP4 needs a source rate in [0.001, 1000] frames per second");
    const int src_f = static_cast<int>(st.nb_frames);
    const int nf = std::min(selected_frames, src_f);
    FrameSelection sel(&st, {0, 0, {}, {src_f, fps, {}}});
    for (int i = 0; i < nf; ++i)
        sel.decoded.video.frame_indices.push_back(i * (src_f - 1) / (nf - 1));
    dec.open_codec(*st.codecpar);
    for (int n = 0; n < kMaxPackets; ++n) {
        const int r = av_read_frame(dec.format, dec.packet);
        if (r == AVERROR_EOF) {
            if (avcodec_send_packet(dec.codec, nullptr) >= 0) {
                sel.receive(dec);
                if (sel.received == src_f &&
                    sel.selected == sel.decoded.video.frame_indices.size()) {
                    sel.decoded.rgb.resize(nf * sel.frame_bytes);
                    return std::move(sel.decoded);
                }
            }
            break;
        }
        if (r < 0)
            break;
        if (dec.packet->stream_index == st.index) {
            if (avcodec_send_packet(dec.codec, dec.packet) < 0)
                break;
            sel.receive(dec);
        }
        av_packet_unref(dec.packet);
    }
    throw IA("MP4 frame count, packet budget or video data is invalid");
}

}
