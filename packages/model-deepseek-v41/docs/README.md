# DeepSeek-V4.1-Flash serving

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Model | Owns text and vision weights. One runtime exports `sglang.model` and `sglang.model.batch`. | [Checkpoint](../../../docs/research/deepseek-v41-model.md#checkpoint-and-memory) |
| Composition | Resolves CUDA and DEP providers. Protocol and scheduler own HTTP and rank admission. | [Plugins](../../../docs/plugins.md#responsibilities-and-sources-of-truth) |

## Build and install

Build with Xmake, C++, CUDA, NCCL, ICU, OpenSSL, libpng and libjpeg-turbo. B200 targets `sm_100a`. CUTLASS supplies CuTe. Paged indexing and MegaMoE share pinned DeepGEMM. Python 3 generates the scorer header. [Wrapper](../../../tools/build.sh#L65-L114)<!-- prefix: "if [[ \"$deep" -->, [Generator](../../../core/deepgemm-index.lua#L17-L26)<!-- prefix: "on_install(f" -->, [Targets](../../ops-deepseek-v41/xmake.lua#L4-L28)<!-- prefix: "target(\"sgla" -->

Xmake verifies archive SHA-256. Use `--cutlass-prefix` for pinned headers, `--nccl-prefix` for custom NCCL and `SGLANG_XMAKE` for Xmake. `--image-codec-prefix` needs `include/png.h`, `include/jpeglib.h`, `lib/libpng16.so` and `lib/libjpeg.so`. Keep runtime libraries available. [CUTLASS pin](../../../core/cutlass.lua#L1-L15)<!-- prefix: "package(\"sgl" -->, [DeepGEMM pin](../../../core/deepgemm-index.lua#L6-L15)<!-- prefix: "local versio" -->, [NCCL](../../parallel-runtime/xmake.lua#L4-L38)<!-- prefix: "local nccl =" -->, [Codecs](../../api-tokenization/xmake.lua#L7-L54)<!-- prefix: "local functi" -->

```bash
build_dir="$PWD/build/deepseek-v41-native"
install_prefix="$build_dir/install"
export SGLANG_CUTLASS_ARCHIVE=/absolute/path/to/cutlass-4.9.0dev.tar.gz
export SGLANG_DEEPGEMM_ARCHIVE=/absolute/path/to/deepgemm-44cba7d28066182852005c59052f035ebc18e211.tar.gz
bash tools/build.sh --deepseek-v41 --offline --cuda /usr/local/cuda-13.4 \
    --build-dir "$build_dir" --install-dir "$install_prefix"
"$install_prefix/bin/sglang-server" --help
```

Keep `runtime.json` beside the server. The operator loads separately. Notices install under `share/licenses/sglang-model-deepseek-v41`. [Model notices](../xmake.lua#L55)<!-- prefix: "add_installf" -->, [DeepGEMM license](../../../docs/plugins.md#paged-index-scoring), [Manifest selection](../../../docs/plugins.md#load-drain-and-update)

## Runtime path

Start Release at TP1/DP4/EP4. Defaults: five DSpark steps, 24 active, 64 waiters and 32,768 target rows per rank, 64 HTTP requests. `--dep-prefix-rewind` defaults to 140. `--dep-mtp-steps 0` loads target only. [DEP4 launch](../../../docs/deepseek-v41-agentx.md#start-the-native-arm), [Admission](../../generation-scheduler/docs/batch-admission.md#deepseek-dep4-admission), [Options](../src/runtime.cpp#L71)<!-- prefix: "void apply(S" -->

### Cache planning

CUDA owns checkpoint, cache and workspace. KV/index uses 890 bytes/token (227,840 per 256-token page). Auto `--dep-cache-pages 0` uses the lowest rank budget and recaptures as needed. Positive values require exact capacity. `--gpu-memory-utilization` defaults to 0.92 with 2 GiB headroom. Inspect `/server_info.dep_cache_pages_per_rank` and `phase=cache-plan`. Images reserve 85,831,680 bytes/rank across 32 slots. [Page layout](../../sequence-cache/include/sglang/dep_page_cache.h#L15-L19)<!-- prefix: "inline const" -->, [Planning](../src/session.cpp#L243-L341)<!-- prefix: "void Session" -->, [Headroom](../src/session.cpp#L31-L34)<!-- prefix: "size_t alloc" -->, [Workspace](../src/target.cpp#L881-L887)<!-- prefix: "size_t Targe" -->, [Effective capacity](../../api-protocols/src/protocol.cpp#L235-L237)<!-- prefix: "body += R\"(," -->

### Graphs and target execution

Target, draft and verifier graphs default on. Nonempty decode-only waves replay. Storage changes recapture. Eager and graphs share window cache and scratch. Experts use live rows. [Scheduler](../../generation-scheduler/src/scheduler_service.cpp#L32-L41)<!-- prefix: "const auto& " -->, [Capture](../src/session.cpp#L343-L378)<!-- prefix: "void Session" -->, [Eligibility](../src/session.cpp#L845-L857)<!-- prefix: "bool pure_de" -->, [Recapture](../src/target.cpp#L913-L917)<!-- prefix: "const bool r" -->, [Dispatch](../src/target.cpp#L786-L797)<!-- prefix: "ffn[i] = {" -->

Retained H64 on B200 global-cache layers needs 256-token pages and six verification rows/lane. Choose the first fitting bucket. W6/12 require exact fill and ≥58 window and ratio-two rows/lane. W48/64/72/96 allow padding with visible ratio-two history. `--eager`, mixed waves and capture/storage constraints use eager retained. Other decode uses packed attention. Missing callbacks, zero workspace and launch failures error. [Selection](../src/target.cpp#L331-L349)<!-- prefix: "const Decode" -->, [Eligibility](../src/attention/state.cpp#L436-L457)<!-- prefix: "bool TargetA" -->, [Execution](../src/target.cpp#L769-L785)<!-- prefix: "const bool r" -->, [Capture](../src/decode_graph.cpp#L31-L65)<!-- prefix: "bool DecodeG" -->, [Provider](../src/operator_client.cpp#L324-L336)<!-- prefix: "size_t Opera" -->, [Workspace](../src/attention/state.cpp#L389-L407)<!-- prefix: "void TargetA" -->

Retained CUDA derives from MIT-licensed FlashMLA `b18ed7442d7da2fdc38eac11436e28acc04cb1e6`. Xmake installs [LICENSE.FlashMLA](../../ops-deepseek-v41/LICENSE.FlashMLA) under `share/licenses/sglang-ops-deepseek-v41`. [Query and output](../../ops-deepseek-v41/src/retained_sparse/query_output.cu#L295)<!-- prefix: "__device__ v" --> · [Cache](../../ops-deepseek-v41/src/retained_sparse/cache.cu#L377)<!-- prefix: "__device__ v" --> · [Accumulation](../../ops-deepseek-v41/src/retained_sparse/accumulate.cu#L558)<!-- prefix: "__device__ v" --> · [Kernel launch](../../ops-deepseek-v41/src/retained_sparse/kernel.cu#L163)<!-- prefix: "cudaError_t " --> · [Notice installation](../../ops-deepseek-v41/xmake.lua#L45)<!-- prefix: "add_installf" -->

MegaMoE requires four B200s (CC 10.0, 148 SMs) with all-pair peer access/native atomics. Other supported topologies use NCCL DEP. Query, peer enablement and initialization failures stop startup. Routed MXFP4 and shared MXFP8 use ≤1,920-row local chunks. Eligible eager skewed tails borrow peer scratch when launch count falls, returning outputs to owner rows. NCCL counts target/draft descriptors and optional maps per rank. Routed TMA needs maps and ≥13 jobs. Unsupported maps use stock kernels. Other encoding errors report layer/index. [Topology](../src/ffn/megamoe_topology.cpp#L5-L40)<!-- prefix: "TargetFfn se" -->, [Weights](../src/ffn/weights.cpp#L66-L98)<!-- prefix: "const int lo" -->, [Chunks](../src/ffn/megamoe.cu#L606-L632)<!-- prefix: "void MegaMoe" -->, [Tail](../src/ffn/megamoe_slices.cpp#L7-L32)<!-- prefix: "MegaExpertTa" -->, [TMA](../src/ffn/forward.cu#L450-L465)<!-- prefix: "const auto* " -->, [Encoding](../src/ffn/weights.cpp#L32-L47)<!-- prefix: "void upload_" -->, [Target](../src/target.cpp#L667-L679)<!-- prefix: "size_t RankS" -->, [Draft](../src/dspark/model.cpp#L845-L853)<!-- prefix: "size_t Draft" -->

[Router](target-router.md)

From 768 target rows on any rank, eligible fixed-commit prefill with >128 fresh rows compacts after layer-20 cache construction. Replay and last 128 fresh rows retain causal coordinates and phase. Decode, images (including cached), prompt/label scores, top logits and generated top logprobs keep all rows. [Eligibility](../src/session.cpp#L44-L48)<!-- prefix: "bool allows_" -->, [Wave gate](../src/session.cpp#L867-L871)<!-- prefix: "const bool a" -->, [Layer 20](../src/target.cpp#L411-L442)<!-- prefix: "void RankSta" -->, [Retained spans](../src/attention/plan.cpp#L301-L339)<!-- prefix: "void Attenti" -->

H64 uses 128 window and ≤512 selected global rows. Banked/compact prefill needs ≥4,096 fresh rows/lane excluding replay. Ratio 1 requires one lane, multi-lane ratio 2 shared capacity. The 64 MiB/rank BF16 bank covers the last row’s visible global rows plus first-to-last window span. Ratio-2 overflow tries the scratch tail within provider limits at a nonzero 256-byte-aligned offset beyond live scratch. [Bank selection](../src/attention/plan.cpp#L93-L128)<!-- prefix: "void Attenti" -->, [Paged scoring](../../../docs/plugins.md#paged-index-scoring)

Compact requires dense overflow, provider, existing bank and nonzero 80-row workspace fitting tile scratch. Padded decode bypasses it. Only selected ratio-1 runs carry into retained upper layers. Tiles deduplicate formatted KV records and preserve global then causal window indices, including repeats. [Workspace gate](../src/attention/plan.cpp#L242-L263)<!-- prefix: "if (!padded_" -->, [Retained routing](../src/attention/plan.cpp#L130-L148)<!-- prefix: "void Attenti" -->, [Gather](../../ops-deepseek-v41/src/wide_sparse_prefill.cu#L677-L719)<!-- prefix: "__global__ v" -->

Compact requires `1/sqrt(512)` and uses prepared Q. The ordinary fast bank reads row-major Q and writes packed scales directly with 32-byte-aligned Q, otherwise preparing Q. [Scale guard](../../ops-deepseek-v41/src/wide_sparse_prefill.cu#L913-L924)<!-- prefix: "cudaError_t " -->, [Direct Q](../../ops-deepseek-v41/src/wide_sparse_prefill.cu#L894-L903)<!-- prefix: "constexpr ui" -->

Dense ratio 2 uses fused attention when its scratch fits. Unbanked wide spans, including replay, use the wide path. Packed decode preserves softmax origin. Window-only prefill with ≤64 visible positions uses one packed block. [Dispatch](../src/attention/forward.cpp#L330-L402)<!-- prefix: "const auto& " -->, [Compact launch](../src/attention/forward.cpp#L404-L424)<!-- prefix: "void TargetA" -->, [Softmax](../../ops-deepseek-v41/src/sparse_attention.cu#L671-L690)<!-- prefix: "__device__ v" -->

Target reorders MXFP8 `wo_a`. DSpark keeps checkpoint order. Full Q/KV tiles cap at 1,024 from 4,096 rows, otherwise 256. Prepared B200 output banks hold 1,024 from W1,024. Wide GEMM covers W512–W1,024 and prepacked Q-B W192–W256 below 4,096. Packed `wo_a`, split `wo_b` and prepared B200 persistent `wo_b` cover W1–W16, W1–W32 and W33–W128. Q-A/KV shares packing at uncompacted W≤32 or padded decode W48–W96. Small Q/KV needs plans <17. Map encoding failures raise errors. Missing encoders allow compatible projection. [Order](../src/checkpoint.cpp#L365-L426)<!-- prefix: "reorder_outp" -->, [Output banks](../src/attention/state.cpp#L262-L271)<!-- prefix: "int32_t Targ" -->, [Wide guard](../src/attention/wide_projection.cu#L202-L211)<!-- prefix: "WideAttentio" -->, [Q-B](../src/attention/forward.cpp#L236-L249)<!-- prefix: "if (batch.pr" -->, [WO-B](../src/attention/wide_projection.cu#L258-L279)<!-- prefix: "bool WideAtt" -->, [Q/KV](../src/attention/forward.cpp#L194-L218)<!-- prefix: "cudaError_t " -->, [Joined guard](../src/attention/forward.cpp#L510-L518)<!-- prefix: "const bool r" -->, [Packed](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L879-L941)<!-- prefix: "cudaError_t " -->

Shifted mHC serves FFN and post-layer-0 attention without Engram. Engram delays coefficients. Layer 0 projects directly before RMSNorm. Blackwell W48/64/72 clusters fuse shifted projection and normalization, plus attention post before FFN. Other compact widths use BF16 pairs through W336, then split-K TF32. Engram projects ≤256 rows and keeps ≥17-row split tails. The compressor pools BF16 inputs with FP32 values and gates. [mHC order](../src/target.cpp#L444-L485)<!-- prefix: "void RankSta" -->, [mHC dispatch](../src/mhc_prenorm.cu#L536-L571)<!-- prefix: "bool TargetM" -->, [Engram](../src/engram/engram.cpp#L211-L232)<!-- prefix: "cudaError_t " -->, [Compressor](../src/attention/cache.cpp#L82-L116)<!-- prefix: "void TargetA" -->

### DSpark

Use the smallest fitting bucket. Conditional attention/vocabulary use live widths. Underfilled compute without conditional capture runs eagerly. Sampling, verification and uncaptured exchange use live counts. Verifier tiles normalization at ≤16 lanes, preserving FP64 reduction order. Batch 1–7-row commits. Longer commits reuse KV scratch for packed MXFP8. Batched W27–W51 context commits join three key projections in existing BF16 scratch. Lanes write separate rings. [Buckets](../src/dspark/model.cpp#L666-L704)<!-- prefix: "const DraftG" -->, [Verifier](../src/dspark/device_verifier.cu#L386-L405)<!-- prefix: "cudaError_t " -->, [Commits](../src/dspark/model.cpp#L265-L363)<!-- prefix: "void DraftMo" -->, [Joined keys](../src/dspark/model.cpp#L323-L336)<!-- prefix: "const bool j" -->

At W8+, eligible `wo_a` reuses 64 MiB/rank and query scratch. Smaller batches use grouped CUDA. MXFP8 W5 joins Q-A/KV and specializes Q-B. Packed QKV W8–W127 joins Q-A/KV in attended scratch at W10–W30/W50–W95. MXFP8 `wo_b` (5,120 × 8,192) packs W5/W40/W80. W45–W75 vectorizes staging/reads with 16-byte-aligned scratch, preserving BF16 accumulation order. BF16 head writes FP32 via aligned W40–W80 two-SM tiles, single-lane warp reduction or pipelined projection. Eager/graph sampling at one or two lanes applies tiled Markov bias before five draws. [Projections](../src/dspark/model.cpp#L469-L529)<!-- prefix: "check_cuda(d" -->, [QKV](../src/dspark/attention_project.cu#L413-L470)<!-- prefix: "cudaError_t " -->, [WO-B](../../ops-deepseek-v41/src/linear_accel/warp_projection.cu#L313-L335)<!-- prefix: "cudaError_t " -->, [Vocabulary head](../src/dspark/wide_head.cu#L32-L55)<!-- prefix: "void draft_p" -->, [Markov](../src/dspark/markov.cu#L244-L262)<!-- prefix: "cudaError_t " -->, [Eager](../src/dspark/model.cpp#L566-L581)<!-- prefix: "void DraftMo" -->, [Capture](../src/dspark/markov.cu#L456-L475)<!-- prefix: "cudaError_t " -->

## Constraints and failure behavior

Use the local [checkpoint](../../../docs/deepseek-v41-agentx.md#frozen-inputs) and compatible B200s on one host. `deepseek_v41` parses reasoning and non-strict function tools (`auto`/`none`). Wait for [`/ready`](../../http-transport/docs/http-server.md#readiness). Inspect `/server_info` and [`/v1/loads`](../../generation-scheduler/docs/serving/loads.md).

### Inline image chat

`POST /v1/chat/completions` accepts ordered user `image_url` parts with canonical base64 data URLs for `image/jpeg`, `image/jpg`, `image/png` and `application/x-sglang-rgb8`. RGB8 requires `width` and `height`. `detail` values `auto`, `low`, `high` preprocess identically. External URLs, video and non-user images are rejected. [Parser](../../api-protocols/src/chat_media.cpp#L251-L304)<!-- prefix: "MediaPart pa" -->, [Probe](../../../docs/deepseek-v41-agentx.md#check-inline-image-chat)

Rendered prompt and output share 1,048,576 tokens. `usage.prompt_tokens` includes `h × (w + 1) + 2` grid tokens (≤1,024 per image). Source sides are 1–16,384 pixels, with ≤16,777,216 pixels/image. JPEG/PNG base64 payloads and default JSON bodies allow 16 MiB each. Decoded RGB8 and prepared patches each allow 192 MiB/request. [Limits](../../api-tokenization/include/sglang/api_protocols/detail/deepseek_v41_media.h#L10-L16)<!-- prefix: "inline const" -->, [Context](../../api-protocols/src/text_request.cpp#L929-L941)<!-- prefix: "if (media) {" -->, [HTTP body](../../http-transport/src/http_control.cpp#L25-L31)<!-- prefix: "constexpr st" -->

Ranks load vision weights. The owner encodes on first use and validates cache salt, tokens, image order and SHA-256 of grids and normalized patches. The pre-image checkpoint restores the window. Later hits reuse pages with ordinary replay. Last-image substitutions allow reuse through its start. Misses prefill from zero. Inspect `cached_tokens` and rank counters. Above 1,024 patch rows, vision reverses key tiles and uses pinned vLLM FA4-style normalization. Shorter grids use the original kernel. [Encoding](../src/target.cpp#L355-L378)<!-- prefix: "void RankSta" -->, [Digests](../src/media.cpp#L55-L68)<!-- prefix: "void hash_im" -->, [Matching](../../sequence-cache/src/client/dep_page_cache.cpp#L96-L162)<!-- prefix: "DepMediaRoot" -->, [Restore](../src/session.cpp#L411-L413)<!-- prefix: "if (media->r" -->, [Vision attention](../src/vision/attention.cu#L300-L308)<!-- prefix: "void attend(" -->

## Verification

Compact host checks used `c994242297e2d39ef0fd13439dc16e4a86df39ad` plus nine files. Cold 32,768 rows kept both ratios dedicated. At 4,096 fresh rows ratio 1 switched at end 61,314, carrying into 128 retained rows. Mixed ratio 2 used shared at 92,767, compact at 581,000. Decode, 4,095 fresh rows and missing provider skipped compact. Workspace 6,054,848 bytes at 80 rows. Wrong scales failed before dispatch. Overlay, route and scale SHA-256: `ceed0562904e71081e69f1fd27846c65880c36435e6c5bf5c5abf23e11948c78`, `0e18475c9947be252ae5c88778a5f5b7dee763f19ff30545e0332beebaf6fb5f`, `a4fadcafc8ce7ff5f979bd0d8e27f78aa72ab2f08be56adeab674410a0ab4862`.

Compact matched pinned packed values and scales, WO-A and its scales in eager and poisoned replay. Cold and warm 65,536-token serving matched eight IDs and common top-20 scores per arm. `evidence.json` SHA-256 `661cc8a9a572aa2c2e77c10e499af73c9ea1e37eb15ef0fdc62e672245e2a1a5`. [Runbook](../../../docs/deepseek-v41-agentx.md#measured-native-context-generation-and-prefix-reuse)

Canonical expert serving matched 11 short cases and eight greedy steps each at cold/warm 65K, including top-20. Independent audit matched 3,377,561,600 BF16 words across 20 layers. SHA-256 `serving-independent.json` `5365e9edfdf0aa82582960348be4ebc8c13162bf95956c1d4f3832a70e381184`, `parity-independent.json` `6d1ba2843fcb363ccf28bab1ed86f072ed51798f8ba6bfd392e57b0917acae34`.

Verifier matched W6/W72 cold/warm. `signed-verifier-gate.json` SHA-256 `bc24adaa1dd6689c720749716045c42ac081b17c283d3367a9945ab239c09896`. Adaptive index matched W6/W72/W96 held-history IDs, scores and K5 counters. `live-comparison.json` SHA-256 `4ca120a36ef06c58b40e2bbfaa0d5654e148962cf91a76a09b23c64578714b39`.

Joined context matched 4,866,048 ring bytes/rank, 3,072 IDs and 1,286 K5 rounds at W29/30/28/31. `result.json` SHA-256 `c656c9e0d7051abd4c473203c277cc4a919eadd4269442e9f850e9d04850acb0`.

Cold DEP4 image probes matched pinned B04 selected tokens. Peak shared-alternative logprob errors fell from 3.24957 to 2.49992 nats (corn JPEG) and 3.39897 to 2.09773 (asymmetric PNG). The top-20 gate remains open. Receipt `artifacts/deepseek-v41-takeover-vision-attention/public-b04-fa4-02/comparison.json`, SHA-256 `64d2f7c67ec82b2fdf46d64540c1a0b73ec00313421e9cf0bc08424b1d572d82`.

B200 captured W5 medians: bitwise QKV 686.163→423.798 µs, three `wo_b` projections 1,746.158→185.544 µs. Isolated routed projections `de5ff9ccffbe43fc9e682c0da4b36bc2269cb877`→`b1ef1845427d95fc0c87646df1d19d50c4723622` matched the oracle and 3,511,808 BF16 values across 14 eager/replay cases (3.936–4.464×). SHA-256 `final-qualification.log` `fd109ed7e88ecc7e5c4aa82cc92ff3fd93b8bdd0fe4db6e79e51f173fdb49023`, `final-paired-summary.tsv` `18a03343ab0949eb25eb9a5be34d35ef53744ecc9bc92a0b393aa0ae9c7ff75b`.

Eight B200 W48/W96 tapes replayed at 26.9–29.0 µs median. Eager/replay matched pinned FlashMLA packed values, scales and log-sum-exp bitwise. `replay.json` SHA-256 `6e3d754aea297428cc09e7259bd2da073d3c02bb7967b1c88e76aa4e21b32ea0`.

Installed text used CUDA 13.4.92, GCC 15.3, Xmake 3.1.2 and NCCL 2.29.2. Startup rejected a missing operator provider. [Fixtures](../tests/production_fixtures.json#L3-L15)<!-- prefix: "\"checkpoint\"" -->, [Target](../xmake.lua#L58-L67)<!-- prefix: "target(\"deep" -->

```bash
python3 -IB packages/model-deepseek-v41/tests/production_oracle.py fixtures
XMAKE_CONFIGDIR="$build_dir/config" XMAKE_GLOBALDIR="$build_dir/global" \
    xmake build -P . generation-scheduler-dep4-check
XMAKE_CONFIGDIR="$build_dir/config" XMAKE_GLOBALDIR="$build_dir/global" \
    xmake run -P . generation-scheduler-dep4-check
```
