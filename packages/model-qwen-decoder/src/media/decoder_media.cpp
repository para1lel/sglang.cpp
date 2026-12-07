#include "sglang/decoder_media_internal.h"
#include "sglang/decoder_prefill.h"

#include <algorithm>

namespace sglang::decoder {
namespace {

auto first_span(const MultimodalPrompt& p, int pos) {
    return std::lower_bound(
        p.spans.begin(), p.spans.end(), pos,
        [](const DecoderMediaSpan& s, int t) { return s.token_begin + s.rows <= t; });
}

const Bf16* feature_at(const MultimodalInput& in, const DecoderMediaSpan& s, int pos) {
    return in.features[s.media_index].get() +
           (static_cast<std::size_t>(s.feature_begin + pos - s.token_begin) * hidden_size);
}
}

const Bf16* MediaPrefill::feature(int pos) const {
    const auto s = first_span(input->prompt, pos);
    return (s == input->prompt.spans.end() || pos < s->token_begin) ? nullptr
                                                                    : feature_at(*input, *s, pos);
}

void MediaPrefill::substitute(Bf16* emb, int pos, int rows, cudaStream_t stream) const {
    const auto& p = input->prompt;
    const int end = pos + rows;
    for (auto s = first_span(p, pos); s != p.spans.end() && s->token_begin < end; ++s) {
        const int start = std::max(pos, s->token_begin);
        const int count = std::min(end, s->token_begin + s->rows) - start;
        check(cudaMemcpyAsync(emb + (static_cast<std::size_t>(start - pos) * hidden_size),
                              feature_at(*input, *s, start),
                              static_cast<std::size_t>(count) * hidden_size * sizeof(Bf16),
                              cudaMemcpyDeviceToDevice, stream),
              "Substitute visual embeddings");
    }
}

MediaPrefill upload_media_positions(Request& req, const MultimodalInput& in, cudaStream_t stream) {
    const auto& pos = in.prompt.positions;
    auto* dev = req.memory.allocate<MropePosition>(pos.size());
    copy_cuda_async(dev, pos.data(), pos.size() * sizeof(MropePosition), cudaMemcpyHostToDevice,
                    stream, "Upload multimodal rotary positions");
    return {&in, dev};
}

std::shared_ptr<MultimodalInput> prepare_input(const std::vector<int>& template_ids,
                                               const std::vector<DecoderMedia>& media,
                                               std::shared_ptr<const Allocations> model) {
    auto in = std::make_shared<MultimodalInput>();
    in->model = std::move(model);
    std::vector<DecoderMediaLayout> layouts;
    layouts.reserve(media.size());
    in->features.reserve(media.size());
    for (const auto& item : media) {
        const auto rows = decoder_media_feature_rows(item.layout);
        const auto addr = reinterpret_cast<std::uintptr_t>(item.features.get());
        if (addr == 0 || item.features.use_count() == 0 || addr % alignof(Bf16) != 0 ||
            item.feature_elements != static_cast<std::size_t>(rows) * hidden_size)
            throw std::invalid_argument("Visual features must match the grid and model width");
        layouts.push_back(item.layout);
        in->features.push_back(std::static_pointer_cast<const Bf16>(item.features));
    }
    in->prompt = prepare_multimodal_prompt(template_ids, layouts);
    return in;
}

void validate_feature_device(const MultimodalInput& in, int device) {
    for (const auto& f : in.features) {
        cudaPointerAttributes attr{};
        check(cudaPointerGetAttributes(&attr, f.get()), "Inspect visual features");
        if (attr.type != cudaMemoryTypeDevice || attr.device != device)
            throw std::invalid_argument("Visual features must reside on the decoder CUDA device");
    }
}
}
