# DeepSeek-V4.1-Flash serving

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Model | Owns text and vision weights. One runtime exports `sglang.model` and `sglang.model.batch`. | [Checkpoint](../../../docs/research/deepseek-v41-model.md#checkpoint-and-memory) |
| Composition | Resolves CUDA and DEP providers. Protocol and scheduler own HTTP and rank admission. | [Plugins](../../../docs/plugins.md#responsibilities-and-sources-of-truth) |

## Build and install

Build with Xmake, native C++, standalone CUDA, NCCL, ICU, OpenSSL, libpng and the libjpeg-turbo SDK. B200 targets `sm_100a`. CUTLASS includes CuTe. Paged indexing and MegaMoE share pinned DeepGEMM. Python 3 generates the scorer header. [Wrapper](../../../tools/build.sh#L65-L114)<!-- prefix: "if [[ \"$deep" --> · [Generator](../../../core/deepgemm-index.lua#L17-L26)<!-- prefix: "on_install(f" --> · [Targets](../../ops-deepseek-v41/xmake.lua#L4-L28)<!-- prefix: "target(\"sgla" -->

Xmake checks archive SHA-256. Point `--cutlass-prefix` at extracted pinned headers and `--nccl-prefix` at custom NCCL. Set `SGLANG_XMAKE` to select Xmake. `--image-codec-prefix` needs `include/png.h`, `include/jpeglib.h`, `lib/libpng16.so` and `lib/libjpeg.so`. Keep linked libraries available at runtime. [CUTLASS pin](../../../core/cutlass.lua#L1-L15)<!-- prefix: "package(\"sgl" --> · [DeepGEMM pin](../../../core/deepgemm-index.lua#L6-L15)<!-- prefix: "local versio" --> · [NCCL](../../parallel-runtime/xmake.lua#L4-L38)<!-- prefix: "local nccl =" --> · [Codecs](../../api-tokenization/xmake.lua#L7-L54)<!-- prefix: "local functi" -->

```bash
build_dir="$PWD/build/deepseek-v41-native"
install_prefix="$build_dir/install"
export SGLANG_CUTLASS_ARCHIVE=/absolute/path/to/cutlass-4.9.0dev.tar.gz
export SGLANG_DEEPGEMM_ARCHIVE=/absolute/path/to/deepgemm-44cba7d28066182852005c59052f035ebc18e211.tar.gz
bash tools/build.sh --deepseek-v41 --offline --cuda /usr/local/cuda-13.4 \
    --build-dir "$build_dir" --install-dir "$install_prefix"
"$install_prefix/bin/sglang-server" --help
```

Keep generated `runtime.json` beside the installed server for default manifest selection. The operator loads separately. Notices install under `share/licenses/sglang-model-deepseek-v41`. [Model notices](../xmake.lua#L55)<!-- prefix: "add_installf" --> · [DeepGEMM license](../../../docs/plugins.md#paged-index-scoring) · [Manifest selection](../../../docs/plugins.md#load-drain-and-update)

## Runtime path

Start the installed Release at TP1/DP4/EP4. Defaults are five DSpark steps, 24 active requests, 64 waiters and 32,768 target rows per rank. `--dep-prefix-rewind` controls sliding-window replay and defaults to 140 tokens. The HTTP active limit is 64. Set `--dep-mtp-steps 0` to load only the target. [DEP4 launch](../../../docs/deepseek-v41-agentx.md#start-the-native-arm) · [Admission](../../generation-scheduler/docs/batch-admission.md#deepseek-dep4-admission) · [Options](../src/runtime.cpp#L71)<!-- prefix: "void apply(S" -->

### Cache planning

Global KV and index pages use 890 bytes/token, or 227,840 bytes per 256-token page. The CUDA execution provider owns checkpoint, cache and workspace storage. Startup commits request workspace under `--gpu-memory-utilization` (default 0.92) with 2 GiB driver headroom. `--dep-cache-pages 0` sizes all ranks to the lowest budget and recaptures if needed. Positive values require exact capacity. `/server_info.dep_cache_pages_per_rank` and `phase=cache-plan` report capacity and rank budgets. Image checkpoints reserve 85,831,680 bytes per rank across 32 slots. [Page layout](../../sequence-cache/include/sglang/dep_page_cache.h#L15-L19)<!-- prefix: "inline const" --> · [Planning](../src/session.cpp#L243-L341)<!-- prefix: "void Session" --> · [Headroom](../src/session.cpp#L31-L34)<!-- prefix: "size_t alloc" --> · [Workspace](../src/target.cpp#L879-L885)<!-- prefix: "size_t Targe" --> · [Effective capacity](../../api-protocols/src/protocol.cpp#L235-L237)<!-- prefix: "body += R\"(," -->

### Graphs and target execution

Target, draft and verifier graphs default on. Nonempty decode-only waves replay. Storage changes trigger recapture. Both modes share window cache and scratch. Experts use live rows. [Scheduler](../../generation-scheduler/src/scheduler_service.cpp#L32-L41)<!-- prefix: "const auto& " --> · [Capture](../src/session.cpp#L343-L378)<!-- prefix: "void Session" --> · [Eligibility](../src/session.cpp#L845-L857)<!-- prefix: "bool pure_de" --> · [Recapture](../src/target.cpp#L911-L915)<!-- prefix: "const bool r" --> · [Dispatch](../src/target.cpp#L786-L795)<!-- prefix: "ffn[i] = {" -->

B200 global-cache layers use retained H64 with 256-token pages if every active rank lane verifies six rows. The first fitting bucket governs. Widths 6/12 need exact fill, ≥58 visible window rows and ≥58 ratio-two rows per lane. Widths 48/64/72/96 allow padding with visible ratio-two history. Retained runs eagerly with `--eager`, in mixed waves, or when capture or storage prevents replay. Packed attention serves other decode, including prefix replay. Missing callbacks, zero workspace and launch failures raise errors. [Selection](../src/target.cpp#L331-L349)<!-- prefix: "const Decode" --> · [Eligibility](../src/attention/state.cpp#L436-L457)<!-- prefix: "bool TargetA" --> · [Execution](../src/target.cpp#L769-L785)<!-- prefix: "const bool r" --> · [Capture](../src/decode_graph.cpp#L31-L65)<!-- prefix: "bool DecodeG" --> · [Provider](../src/operator_client.cpp#L308-L320)<!-- prefix: "size_t Opera" --> · [Workspace](../src/attention/state.cpp#L389-L407)<!-- prefix: "void TargetA" -->

Retained CUDA derives from MIT-licensed FlashMLA `b18ed7442d7da2fdc38eac11436e28acc04cb1e6`. Xmake installs [LICENSE.FlashMLA](../../ops-deepseek-v41/LICENSE.FlashMLA) under `share/licenses/sglang-ops-deepseek-v41`. [Query and output](../../ops-deepseek-v41/src/retained_sparse/query_output.cu#L295)<!-- prefix: "__device__ v" --> · [Cache](../../ops-deepseek-v41/src/retained_sparse/cache.cu#L377)<!-- prefix: "__device__ v" --> · [Accumulation](../../ops-deepseek-v41/src/retained_sparse/accumulate.cu#L558)<!-- prefix: "__device__ v" --> · [Kernel launch](../../ops-deepseek-v41/src/retained_sparse/kernel.cu#L163)<!-- prefix: "cudaError_t " --> · [Notice installation](../../ops-deepseek-v41/xmake.lua#L45)<!-- prefix: "add_installf" -->

MegaMoE needs four B200s (CC 10.0, 148 SMs each), with peer access and native atomics for all ordered pairs. Other supported topologies use NCCL DEP. Query, peer enablement and initialization errors fail startup. MegaMoE packs routed MXFP4 and shared MXFP8. All ranks launch nonempty chunks of ≤1,920 local rows. NCCL keeps target and draft expert descriptors and optional maps, counting allocated bytes per rank. Routed TMA needs maps and ≥13 jobs. Unsupported maps use stock kernels. Other encoding errors report layer and index. [Topology](../src/ffn/megamoe_topology.cpp#L5-L40)<!-- prefix: "TargetFfn se" --> · [Weights](../src/ffn/weights.cpp#L66-L98)<!-- prefix: "const int lo" --> · [Chunks](../src/ffn/megamoe.cu#L497-L538)<!-- prefix: "void MegaMoe" --> · [TMA](../src/ffn/forward.cu#L450-L465)<!-- prefix: "const auto* " --> · [Encoding](../src/ffn/weights.cpp#L32-L47)<!-- prefix: "void upload_" --> · [Target](../src/target.cpp#L667-L679)<!-- prefix: "size_t RankS" --> · [Draft](../src/dspark/model.cpp#L834-L842)<!-- prefix: "size_t Draft" -->

[Router](target-router.md)

With ≥768 target rows on any rank, eligible prefill lanes with fixed commit boundaries and >128 fresh rows compact after building layer 20's cache. Replay rows and the last 128 fresh rows keep their causal coordinates and phase. Decode, image (including cached), prompt/label scores, top logits and generated top logprobs retain all rows. Other lanes can still compact. [Eligibility](../src/session.cpp#L44-L48)<!-- prefix: "bool allows_" --> · [Wave gate](../src/session.cpp#L867-L871)<!-- prefix: "const bool a" --> · [Layer 20](../src/target.cpp#L411-L442)<!-- prefix: "void RankSta" --> · [Retained spans](../src/attention/plan.cpp#L272-L310)<!-- prefix: "void Attenti" -->

H64 reads a 128-position window and ≤512 selected global rows. [Paged scoring](../../../docs/plugins.md#paged-index-scoring) is optional. Eligible B200 prefill lanes with ≥4,096 fresh rows reuse one 64 MiB/rank BF16 bank or disjoint scratch in row order. Ratio-two prefill uses fused attention when scratch fits. Sole lanes tile ≤1,024 rows, mixed waves ≤256. Banked serves other eligible runs. Wide handles eager global prefill, including replay. Packed preserves decode softmax origin and uses one block for window-only prefill with ≤64 visible positions. [Bank guard](../src/attention/plan.cpp#L93-L126)<!-- prefix: "void Attenti" --> · [Scratch sizing](../src/attention/state.cpp#L242-L260)<!-- prefix: "TargetAttent" --> · [Dispatch](../src/attention/forward.cpp#L329-L389)<!-- prefix: "const auto& " --> · [Softmax](../../ops-deepseek-v41/src/sparse_attention.cu#L671-L690)<!-- prefix: "__device__ v" -->

Target reorders MXFP8 `wo_a`. DSpark keeps checkpoint order. Uncompacted Q/KV tiles ≤1,024 rows at ≥4,096, otherwise ≤256. Prepared B200 output banks hold 1,024 rows from W1,024. Wide GEMMs cover 512–1,024 rows. Prepacked Q-B covers 192–256 below 4,096. Packed `wo_a` covers W1–W16, split `wo_b` W1–W32, and persistent packed `wo_b` W33–W128 on prepared B200. Q-A/KV shares packing for uncompacted widths ≤32 or padded decode W48–W96. Small Q/KV requires plans <17. Selected packed MXFP8 surfaces map failures. Unavailable encoders allow compatible projection. [Order](../src/checkpoint.cpp#L365-L426)<!-- prefix: "reorder_outp" --> · [Output banks](../src/attention/state.cpp#L262-L271)<!-- prefix: "int32_t Targ" --> · [Wide guard](../src/attention/wide_projection.cu#L202-L211)<!-- prefix: "WideAttentio" --> · [Q-B](../src/attention/forward.cpp#L235-L248)<!-- prefix: "if (batch.pr" --> · [WO-B](../src/attention/wide_projection.cu#L258-L279)<!-- prefix: "bool WideAtt" --> · [Q/KV](../src/attention/forward.cpp#L193-L217)<!-- prefix: "cudaError_t " --> · [Joined guard](../src/attention/forward.cpp#L494-L502)<!-- prefix: "const bool r" --> · [Packed](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L879-L941)<!-- prefix: "cudaError_t " -->

Shifted mHC serves FFN and post-layer-0 attention without Engram. Engram attention uses delayed coefficients. Layer 0 uses direct projection then RMSNorm. At 48, 64, and 72 rows, Blackwell clusters fuse shifted projection and normalization, plus attention post before FFN. Other compact widths use BF16 pairs through 336 rows, then split-K TF32. Engram projects ≤256 rows per batch and preserves a ≥17-row split tail. The compressor uses FP32 pair pooling values and gates from BF16 inputs. [mHC order](../src/target.cpp#L444-L485)<!-- prefix: "void RankSta" --> · [mHC dispatch](../src/mhc_prenorm.cu#L536-L571)<!-- prefix: "bool TargetM" --> · [Engram](../src/engram/engram.cpp#L211-L232)<!-- prefix: "cudaError_t " --> · [Compressor](../src/attention/cache.cpp#L82-L116)<!-- prefix: "void TargetA" -->

### DSpark

Use the smallest fitting bucket. Conditional attention and vocabulary use live widths. Underfilled compute runs eagerly without conditional capture. Sampling, verification and uncaptured expert exchange use live counts. Batch 1–7-row commits across lanes. Longer commits project separately. At ≥8 total rows, packed MXFP8 main projection reuses KV scratch. Each lane writes its ring. [Buckets](../src/dspark/model.cpp#L655-L693)<!-- prefix: "const DraftG" --> · [Verification](../src/dspark/model.cpp#L717-L731)<!-- prefix: "void DraftMo" --> · [Commits](../src/dspark/model.cpp#L265-L352)<!-- prefix: "void DraftMo" -->

Eligible `wo_a` at W8+ reuses 64 MiB/rank and query scratch. Smaller batches use grouped CUDA. MXFP8 W5 joins Q-A/KV and specializes Q-B. Checkpoint MXFP8 QKV packs W8–W127. W10–W30 and W50–W95 join Q-A/KV in attended scratch. MXFP8 `wo_b` (5,120 × 8,192) packs W5/W40/W80 in query scratch and preserves BF16 projection order at W45–W75. The BF16 head writes FP32. Aligned W40–W80 uses two-SM B200 tiles without extra workspace. One lane uses warp reduction. Other widths use pipelined projection. One- and two-lane eager and captured sampling use the model’s tiled Markov bias before five successive draws. [Projections](../src/dspark/model.cpp#L458-L518)<!-- prefix: "check_cuda(d" --> · [QKV](../src/dspark/attention_project.cu#L413-L470)<!-- prefix: "cudaError_t " --> · [Vocabulary head](../src/dspark/wide_head.cu#L32-L55)<!-- prefix: "void draft_p" --> · [Markov](../src/dspark/markov.cu#L244-L262)<!-- prefix: "cudaError_t " --> · [Eager](../src/dspark/model.cpp#L555-L570)<!-- prefix: "void DraftMo" --> · [Capture](../src/dspark/markov.cu#L456-L475)<!-- prefix: "cudaError_t " -->

## Constraints and failure behavior

Use the local [checkpoint](../../../docs/deepseek-v41-agentx.md#frozen-inputs) and compatible B200s on one host. Reasoning and tool parsers are `deepseek_v41`. Chat supports non-strict function tools with `auto` and `none`. Wait for [`/ready`](../../http-transport/docs/http-server.md#readiness). Inspect `/server_info` and [`/v1/loads`](../../generation-scheduler/docs/serving/loads.md) for effective settings and rank load.

### Inline image chat

`POST /v1/chat/completions` accepts ordered user `image_url` parts with canonical base64 data URLs for `image/jpeg`, `image/jpg`, `image/png` and `application/x-sglang-rgb8`. RGB8 requires `width` and `height`. `detail` accepts `auto`, `low` or `high` with identical preprocessing. External URLs, video and non-user images are rejected. [Parser](../../api-protocols/src/chat_media.cpp#L251-L304)<!-- prefix: "MediaPart pa" --> · [Probe](../../../docs/deepseek-v41-agentx.md#check-inline-image-chat)

Rendered prompt and output share 1,048,576 tokens. `usage.prompt_tokens` includes each image's `h × (w + 1) + 2` grid tokens for start, rows with separators and end, at most 1,024 per image. Source sides are 1–16,384 pixels, with ≤16,777,216 pixels per image. The limit is 16 MiB per JPEG/PNG base64 payload and 16 MiB for the default JSON body. Decoded RGB8 and prepared patches each allow 192 MiB per request. [Limits](../../api-tokenization/include/sglang/api_protocols/detail/deepseek_v41_media.h#L10-L16)<!-- prefix: "inline const" --> · [Context](../../api-protocols/src/text_request.cpp#L929-L941)<!-- prefix: "if (media) {" --> · [HTTP body](../../http-transport/src/http_control.cpp#L25-L31)<!-- prefix: "constexpr st" -->

Each rank loads vision weights. The owning rank encodes images on first use and validates cache salt, tokens, image order and SHA-256 of grids and normalized patches. The checkpoint before the first image restores the window. Later hits retain pages with ordinary replay. Last-image substitutions can reuse matches at or before its start. Prefill starts at zero when there is no match. Observe terminal `cached_tokens` and rank counters. Above 1,024 patch rows, vision attention reverses key tile order and uses pinned vLLM FA4-style normalization. Shorter grids use the original kernel. [Encoding](../src/target.cpp#L355-L378)<!-- prefix: "void RankSta" --> · [Digests](../src/media.cpp#L55-L68)<!-- prefix: "void hash_im" --> · [Matching](../../sequence-cache/src/client/dep_page_cache.cpp#L96-L162)<!-- prefix: "DepMediaRoot" --> · [Restore](../src/session.cpp#L411-L413)<!-- prefix: "if (media->r" --> · [Vision attention](../src/vision/attention.cu#L300-L308)<!-- prefix: "void attend(" -->

## Verification

Cold DEP4 image probes matched pinned B04 selected tokens. Peak shared-alternative logprob errors fell from 3.24957 to 2.49992 nats (corn JPEG) and 3.39897 to 2.09773 (asymmetric PNG). The top-20 gate remains open. Receipt `artifacts/deepseek-v41-takeover-vision-attention/public-b04-fa4-02/comparison.json`, SHA-256 `64d2f7c67ec82b2fdf46d64540c1a0b73ec00313421e9cf0bc08424b1d572d82`.

Captured B200 DSpark medians fell from 686.163 to 423.798 µs for W5 QKV with bitwise equality, and from 1,746.158 to 185.544 µs for three W5 `wo_b` projections. Whole-cycle and C64 require matched measurements. Isolated routed projections `de5ff9ccffbe43fc9e682c0da4b36bc2269cb877`→`b1ef1845427d95fc0c87646df1d19d50c4723622` matched 3,511,808 BF16 values across 14 eager/replay cases, at 3.936–4.464× speedup. Oracle passed. SHA-256 `final-qualification.log` `fd109ed7e88ecc7e5c4aa82cc92ff3fd93b8bdd0fe4db6e79e51f173fdb49023`, `final-paired-summary.tsv` `18a03343ab0949eb25eb9a5be34d35ef53744ecc9bc92a0b393aa0ae9c7ff75b`.

Eight earlier B200 W48/W96 tapes recorded 26.9–29.0 µs replay medians. Eager and replay matched pinned FlashMLA packed values, scales and log-sum-exp bitwise. Receipt `artifacts/deepseek-v41-takeover-retained-sparse/retained-4ebbaf29-l3ibYT/final-qualification/direct-replay-4lubp5zj/replay.json`, SHA-256 `6e3d754aea297428cc09e7259bd2da073d3c02bb7967b1c88e76aa4e21b32ea0`.

The installed text build used CUDA 13.4.92, GCC 15.3, Xmake 3.1.2 and NCCL 2.29.2. Startup rejected a missing operator provider. [Fixtures](../tests/production_fixtures.json#L3-L15)<!-- prefix: "\"checkpoint\"" --> · [Target](../xmake.lua#L58-L67)<!-- prefix: "target(\"deep" -->

```bash
python3 -IB packages/model-deepseek-v41/tests/production_oracle.py fixtures
XMAKE_CONFIGDIR="$build_dir/config" XMAKE_GLOBALDIR="$build_dir/global" \
    xmake build -P . generation-scheduler-dep4-check
XMAKE_CONFIGDIR="$build_dir/config" XMAKE_GLOBALDIR="$build_dir/global" \
    xmake run -P . generation-scheduler-dep4-check
```

Use the [AgentX runbook](../../../docs/deepseek-v41-agentx.md) to reproduce the native and reference procedures and identify the measured build for each result.
