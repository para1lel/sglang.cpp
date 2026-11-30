# Standalone vision encoder

The `model-qwen-vision` package encodes preprocessed images and videos on a B200. For standalone C++ tests, link `sglang_vision` and include `sglang/vision.h`.
The encoder produces BF16 features for the pinned Qwen3.8-27B-FP8 checkpoint.
Use [CPU media preprocessing](../../model-qwen/docs/media-preprocessing.md) to prepare decoded RGB8 input.
Pass features to the [multimodal decoder](../../model-qwen-decoder/docs/multimodal-decoder.md) for native generation. For requests carrying media bytes, use the [chat endpoint](../../api-protocols/docs/chat-serving.md#image-and-video-inputs).
[Standalone C++ API](../include/sglang/vision.h#L29)<!-- prefix: "class Vision" -->

## Runtime path

The decoder uses `sglang.model.qwen-vision` version `1.0.0` for media encoding. Include `model-qwen-vision` version `2.0.0` with the decoder, CUDA execution, and SM100 operators in an explicit CUDA manifest. The vision provider owns each encoder and its weights. The caller supplies the device spans and stream and destroys the encoder before the provider stops. [Vision function table](../include/sglang/qwen_vision_api.h#L35-L44)<!-- prefix: "struct Sglan" --> · [Provider dependencies](../src/plugin.cpp#L139-L143)<!-- prefix: "constexpr Sg" -->

## Load the encoder

Select the CUDA device before construction.
Create a `sglang::Checkpoint` from the local [pinned checkpoint](../../model-qwen/docs/research/checkpoint.md).
Pass it to `sglang::VisionEncoder`.
The constructor validates the vision configuration and requires exactly 333 indexed `model.visual.*` tensors.
It checks the names, BF16 dtype, and shapes of the required tensors.
The pinned configuration has an empty DeepStack index list and produces zero DeepStack feature levels.
The constructor copies 921,460,192 bytes of weights to the current device and waits for the upload.
The encoder owns those weights. The caller can release the host checkpoint after construction.
[Configuration validation](../../model-qwen/src/checkpoint.cpp#L365)<!-- prefix: "void Checkpo" --> · [Weight validation](../src/vision/weights.cu#L60)<!-- prefix: "const Bf16* " -->

## Encode patches

Use the preprocessor's raw `grid_thw` as `{T, H, W}` in `VisionGrid`.
`T` counts temporal pairs. `H` and `W` count patches before spatial merging.
Keep source frame indices and timestamps with the caller's metadata.
The grid requires `T >= 1`, positive even `H` and `W`, `H * W <= 4096`, and `T * H * W <= 16384`.
Call `vision_feature_rows(grid)` to validate those limits and get `T * H * W / 4`.
The CPU preprocessor has its own storage limits. Check the encoder grid before allocating device buffers.
[Grid validation](../src/vision/encoder.cu#L66)<!-- prefix: "Grid checked" -->

Upload the contiguous `MediaPatches::pixels` buffer as finite FP32 values.
Keep the [preprocessor's patch order](../../model-qwen/docs/media-preprocessing.md#patch-layout-and-timestamps).
The input has `T * H * W` rows of 1,536 values. Allocate one output row of 5,120 BF16 values per spatial block.
Use aligned, disjoint device buffers with the exact element counts.
The caller guarantees that both allocations cover the full spans.

```cpp
const sglang::VisionGrid grid{media.grid_thw[0], media.grid_thw[1], media.grid_thw[2]};
const auto feature_elements = sglang::vision_feature_rows(grid) * sglang::vision_feature_width;
encoder.encode(grid, device_patches, media.pixels.size(), device_features, feature_elements, stream);
```

Use a stream on the encoder's device outside CUDA graph capture.
Order the patch upload before `encode` on that stream.
Each call owns its scratch buffers and synchronizes the stream before a successful return.
Keep both device buffers and the encoder live through the call.
An unsupported grid, device, stream, or span fails validation. Allocation and CUDA failures also throw.
Discard the output if the call throws.
[Stream and span checks](../src/vision/encoder.cu#L99)<!-- prefix: "void validat" --> · [Encode and completion](../src/vision/encoder.cu#L273)<!-- prefix: "void VisionE" -->

The forward path projects patches, adds learned positions, and runs 27 transformer blocks with split-half height and width RoPE.
Attention is bidirectional within each temporal pair.
The spatial merger maps each consecutive group of four patches into one feature row.
Output rows follow temporal pair and then spatial block order.
[Forward path](../src/vision/encoder.cu#L204)<!-- prefix: "void forward" -->

## Build and verify

Use the C++23 compiler and CUDA toolkit in the project's default Pixi environment.
Run this command from the repository root with `GPU_UUID` set to your reserved B200.

```bash
host=/data1/shared/dongwu.chen
checkpoint=/data0/shared/Qwen3.8-27B-FP8
"$host/bin/pixi" run --manifest-path "$host/pixi.toml" --environment default --as-is \
    bash -c '
        set -e
        "$1" f -P . -o build/vision -p linux -a x86_64 -m release --vision-encoder-check=y
        "$1" build -P . vision-encoder-check
        CUDA_VISIBLE_DEVICES="$2" "$1" run -P . vision-encoder-check "$3"
    ' bash "$host/bin/xmake" "${GPU_UUID:?Set the reserved B200 UUID}" "$checkpoint"
```

The static library uses native SM100 CUDA kernels. The check binds CUDA execution and SM100 operators and covers encoder lifetime, separate streams, concurrent requests and temporal isolation. [Check target](../xmake.lua#L35)<!-- prefix: "target(\"visi" -->
The library accepts a checkpoint from `sglang_checkpoint`, which links `sglang_json`.
[Checkpoint target](../../model-qwen/xmake.lua#L29)<!-- prefix: "target(\"sgla" --> · [Encoder lifetime fixture](../tests/vision/encoder_lifetime.cpp#L240-L254)<!-- prefix: "int main(int" -->

On a reserved B200, feed the same pinned FP32 patch fixtures to the public API and the independent reference.
Use FP64 affine, LayerNorm, and attention reductions with BF16 activation boundaries in the reference.
Check the output shape and finiteness. Compare raw BF16 output and record any difference by fixture.
For a video with two temporal pairs, change the second pair and confirm the first pair's features stay identical.
Test the accepted grid limits and confirm that invalid grids, spans, and checkpoint schemas fail.
Keep input and output digests and reference settings with the result.
