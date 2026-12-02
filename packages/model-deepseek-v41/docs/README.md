# DeepSeek-V4.1-Flash serving

## Responsibilities and sources of truth

`model-deepseek-v41` owns the text checkpoint and exports `sglang.model` and `sglang.model.batch` from one runtime instance. It resolves the native CUDA operator and DEP transport capabilities at startup. The protocol and scheduler packages own HTTP requests and rank admission. [Plugin composition](../../../docs/plugins.md#responsibilities-and-sources-of-truth) · [Checkpoint and layouts](../../../docs/research/deepseek-v41-model.md#checkpoint-and-memory)

## Build and install

Build from the checkout root with Xmake and a native C++ toolchain. Install standalone CUDA and the NCCL, ICU, and OpenSSL development files. The model and operator plugins compile their CUDA kernels for B200 (`sm_100a`) with pinned CUTLASS and CuTe C++ headers. The production build and installed server have no Python dependency. [Build wrapper](../../../tools/build.sh#L61-L99)<!-- prefix: "if [[ \"$deep" --> · [Operator CUDA target](../../ops-deepseek-v41/xmake.lua#L4-L23)<!-- prefix: "target(\"sgla" --> · [Model targets](../xmake.lua#L4-L50)<!-- prefix: "target(\"sgla" -->

Choose a fresh build directory and a separate install destination. For an offline build, set `SGLANG_CUTLASS_ARCHIVE` to the pinned 4.9.0dev source archive. Xmake verifies its SHA-256. You can instead pass `--cutlass-prefix` with the extracted pinned headers. Use `--nccl-prefix` if NCCL's header and libraries live outside the system paths. Set `SGLANG_XMAKE` to use an explicit Xmake executable. [CUTLASS pin](../../../core/cutlass.lua#L1-L15)<!-- prefix: "package(\"sgl" --> · [NCCL selection](../../parallel-runtime/xmake.lua#L4-L38)<!-- prefix: "local nccl =" -->

```bash
build_dir="$PWD/build/deepseek-v41-native"
install_prefix="$build_dir/install"
export SGLANG_CUTLASS_ARCHIVE=/absolute/path/to/cutlass-4.9.0dev.tar.gz
bash tools/build.sh --deepseek-v41 --offline --cuda /usr/local/cuda-13.4 \
    --build-dir "$build_dir" --install-dir "$install_prefix"
"$install_prefix/bin/sglang-server" --help
```

The wrapper prints the installed server and `runtime.json` paths. Keep the generated manifest beside the server. It loads the operator plugin separately from the model. The install places retained model notices under `share/licenses/sglang-model-deepseek-v41`. [Manifest composition](../../../docs/plugins.md#responsibilities-and-sources-of-truth) · [Model notices](../xmake.lua#L50)<!-- prefix: "add_installf" -->

## Runtime path

Use the built or installed executable in the [host launch and streaming request](../../../README.md#build-and-serve-deepseek-v41-flash). The launcher uses the adjacent manifest when `--plugin-manifest` is omitted. [Manifest selection](../../../docs/plugins.md#load-drain-and-update)

The deployment uses tensor parallelism 1, data parallelism 4, and expert parallelism 4. DSpark defaults to five draft steps. Set `--dep-mtp-steps 0` to load the target alone. Each rank defaults to 24 active requests, 64 waiters, 32,768 target rows per step, and a prefix rewind of up to 140 tokens. The HTTP service has a separate 64-request active limit. [Supported model arguments](../src/runtime.cpp#L69)<!-- prefix: "void apply(S" --> · [Scheduler and replay limits](../../generation-scheduler/docs/batch-admission.md#deepseek-dep4-admission)

The DEP scheduler enables graph replay by default when the model advertises support. Use `--eager` to disable replay. The model prepares rank-local target, draft and verifier graphs during session startup. A nonempty wave can use these graphs only if every live lane is decoding. Prefill and mixed waves use eager execution. Target expert dispatch uses the live row counts and stays outside the captured segments. [Scheduler policy](../../generation-scheduler/src/scheduler_service.cpp#L32-L40)<!-- prefix: "const auto& " --> · [Startup capture](../src/session.cpp#L182-L215)<!-- prefix: "void Session" --> · [Wave eligibility](../src/session.cpp#L624-L637)<!-- prefix: "bool pure_de" --> · [Live expert dispatch](../src/target.cpp#L642-L647)<!-- prefix: "ffn[i] = {" -->

DSpark batches the shared context projection when a rank commits records of one to seven rows. It projects records of eight or more rows separately. With multiple short records, each draft layer projects the KV for the batch after a shared quantization step. Each layer stores the projected KV in the record's lane-specific sliding-window ring. [Record grouping](../src/dspark/model.cpp#L327-L350)<!-- prefix: "void DraftMo" --> · [Projection and ring writes](../src/dspark/model.cpp#L352-L406)<!-- prefix: "void DraftMo" -->

DSpark uses the checkpoint's MXFP8 `wo_a.weight` order. For eligible batches of 8–127 rows, its grouped projection writes a BF16 intermediate for `wo_b` using the compact CUDA kernel. Other batches use the general grouped projection. [Draft output projection](../src/dspark/model.cpp#L539-L544)<!-- prefix: "check_cuda(o" --> · [Compact projection guard](../../ops-deepseek-v41/src/linear.cu#L843-L846)<!-- prefix: "if (compact_" --> · [BF16 dispatch](../../ops-deepseek-v41/src/linear.cu#L913-L917)<!-- prefix: "cudaError_t " -->

The draft vocabulary head uses a tiled BF16-to-FP32 projection for eligible batches of 33–120 rows. Proposals apply the Markov bias from the previous token before sampling each step. The bias uses four-row tiles for three or more lanes in that step. [Vocabulary projection](../src/dspark/head.cu#L111-L135)<!-- prefix: "cudaError_t " --> · [Proposal order](../src/dspark/model.cpp#L573-L588)<!-- prefix: "void DraftMo" --> · [Markov dispatch](../src/dspark/markov.cu#L282-L303)<!-- prefix: "cudaError_t " -->

The target's direct mHC projection computes coefficient dot products and residual-square partials in the same kernel. A separate reduction normalizes the coefficients. Initial attention uses the direct projection followed by RMS normalization. [Direct projection](../src/mhc_prenorm.cu#L91-L120)<!-- prefix: "if (square_r" --> · [Coefficient reduction and initial attention](../src/mhc_prenorm.cu#L513-L535)<!-- prefix: "void TargetM" -->

For up to 336 rows, the compact shifted mHC path computes current coefficients from the residual. It normalizes the input formed with the previous coefficients. Projection uses high and low BF16 parts of TF32 weights with FP32 accumulation. This path applies to target FFN and to attention after layer 0 on layers without Engram. Larger batches and attention on Engram layers after layer 0 use the delayed path. [Row limit](../src/mhc_prenorm.cu#L234-L242)<!-- prefix: "constexpr in" --> · [Projection precision](../src/mhc_prenorm.cu#L248-L264)<!-- prefix: "__device__ u" --> · [Shifted dispatch](../src/mhc_prenorm.cu#L544-L557)<!-- prefix: "void TargetM" --> · [Target sublayer order](../src/target.cpp#L340-L370)<!-- prefix: "void RankSta" -->

Native H64 target attention processes prefill, prefix replay, and decode in attention tiles of up to 256 rows. It reads a 128-position sliding window and up to 512 selected global KV rows where the layer uses global attention. The native MXFP4 selector scores the eligible global rows with bounded workspace. The sparse attention kernel writes packed MXFP8 activations directly for the first output projection. [Attention phases](../src/session.cpp#L303-L313)<!-- prefix: "wave.attenti" --> · [Tile size and owner layers](../include/sglang/model_deepseek_v41/detail/attention/state.h#L20-L26)<!-- prefix: "inline const" --> · [Index plan](../src/attention/forward.cpp#L101-L126)<!-- prefix: "const IndexP" --> · [Bounded selection](../../ops-deepseek-v41/src/index.cu#L604)<!-- prefix: "cudaError_t " --> · [Packed attention](../../ops-deepseek-v41/src/sparse_attention.cu#L855-L898)<!-- prefix: "cudaError_t " -->

Each packed query span carries its lane's prefill or decode phase. Within a mixed wave, a global-attention decode row carries its softmax origin across splits before accumulating values. Prefill and prefix replay rows use the split reduction. Sliding-window-only attention uses the same reduction for both phases. [Query span ABI](../../ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L69-L79)<!-- prefix: "struct Sglan" --> · [Lane phase](../src/attention/plan.cpp#L286-L307)<!-- prefix: "void Attenti" --> · [Row dispatch](../../ops-deepseek-v41/src/sparse_attention.cu#L620-L632)<!-- prefix: "template <bo" --> · [Softmax origin](../../ops-deepseek-v41/src/sparse_attention.cu#L634-L653)<!-- prefix: "__device__ v" -->

The loader reorders the target layers' MXFP8 `wo_a.weight` tiles and scales before uploading them for the packed attention output. It retains the temporary host buffers through the shard upload. DSpark uses the checkpoint order. [WO-A tile order](../src/checkpoint.cpp#L312-L328)<!-- prefix: "reorder_outp" --> · [Upload planning](../src/checkpoint.cpp#L330-L360)<!-- prefix: "void plan_te" -->

Target attention batches the two output projections over up to 1,024 rows when the rank processes at least 4,096 rows in the layer. Smaller layers use batches of up to 256 rows. The projections run when the output batch fills or the layer ends. [Output batch size](../src/attention/state.cpp#L165-L169)<!-- prefix: "int32_t atte" --> · [Packed output path](../src/attention/forward.cpp#L196-L254)<!-- prefix: "void TargetA" -->

Eligible packed MXFP8 `wo_a` batches of 1–16 rows use eight- or 16-row tiles. Eligible `wo_b` batches of 1–32 rows split the input dimension into two halves. The kernel adds the FP32 partial sums before converting to BF16. [WO-A dispatch](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L542-L547)<!-- prefix: "const bool o" --> · [WO-B dispatch](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L523-L534)<!-- prefix: "constexpr in" --> · [FP32 reduction and BF16 store](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L207-L238)<!-- prefix: "__device__ v" -->

The query-rank and sliding-window KV projections use tiles of up to 1,024 rows for uncompacted plans with at least 4,096 rows. Smaller plans and compacted upper layers use up to 256 rows per tile. Attention still uses tiles of at most 256 rows. [Projection limits](../include/sglang/model_deepseek_v41/detail/attention/state.h#L20-L23)<!-- prefix: "inline const" --> · [Query projection](../src/attention/forward.cpp#L306-L340)<!-- prefix: "const auto p" --> · [Window KV projection](../src/attention/cache.cpp#L7-L37)<!-- prefix: "void TargetA" -->

The wide MXFP8 projections require compute capability 10.0, 148 SMs and at least 4,096 rank rows. Eligible batches of 512–1,024 rows can use wide kernels for query A and B, sliding-window KV, and both output projections. The model prepares a separate weight-scale layout for these kernels. [Device and row guard](../src/attention/wide_projection.cu#L199-L208)<!-- prefix: "WideAttentio" --> · [Batch limits](../include/sglang/model_deepseek_v41/detail/attention/wide_projection.h#L10-L12)<!-- prefix: "inline const" --> · [Scale layout](../src/attention/wide_projection.cu#L210-L233)<!-- prefix: "void WideAtt" --> · [Prefill projection guard](../src/attention/forward.cpp#L172-L180)<!-- prefix: "void TargetA" -->

For a target rank plan with fewer than 17 rows, eligible MXFP8 query and sliding-window KV projections use packed kernels. They use an eight-row kernel for 1–8 rows and a 16-row kernel for 9–16 rows. Projection tiles smaller than 17 rows in larger rank plans use the general linear path. [Rank plan guard](../src/attention/forward.cpp#L156-L170)<!-- prefix: "cudaError_t " --> · [Packed kernel selection](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L557-L570)<!-- prefix: "extern std::" -->

Eligible MXFP8 query A and sliding-window KV projections share input quantization. The batch must be uncompacted, have up to 32 rows, and write sliding-window KV. Batches below 17 rows also require a rank plan below 17 rows. Unsupported weight layouts use separate projections. [Model eligibility](../src/attention/forward.cpp#L290-L297)<!-- prefix: "const bool w" --> · [Shared quantization](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L479-L512)<!-- prefix: "std::optiona" -->

Engram projects gathered rows in batches of up to 256. It adjusts a batch to leave at least 17 rows for a final batch when a split would produce a shorter tail. A standalone batch of 1–8 or 9–16 rows can use the shared packed kernels. Unsupported weight layouts use the general linear path. [Engram projection batches](../src/engram/engram.cpp#L190-L211)<!-- prefix: "cudaError_t " --> · [Packed kernel selection](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L557-L570)<!-- prefix: "extern std::" --> · [Projection fallback](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L577-L593)<!-- prefix: "cudaError_t " -->

The cache compressor projects fresh BF16 values and gates to FP32 with native CUDA kernels. It uses these values in pair pooling and the compressed latent. [Fresh projection](../src/attention/cache.cpp#L54-L64)<!-- prefix: "void TargetA" --> · [Pooling](../src/attention/cache.cpp#L66-L86)<!-- prefix: "void TargetA" -->

The expert path processes synchronized chunks of up to 1,920 rows per rank. DEP sends routed rows to the owning ranks and returns expert outputs through native NCCL. The CUDA operator projects packed MXFP8 activations with checkpoint expert weights. Each rank computes its shared expert and combines returned routed outputs. [Chunk dispatch](../src/ffn/forward.cu#L515-L552)<!-- prefix: "void forward" --> · [DEP exchange](../src/ffn/forward.cu#L496-L512)<!-- prefix: "void forward" --> · [Expert projections](../src/ffn/forward.cu#L444-L482)<!-- prefix: "void compute" -->

The routed MXFP4 kernel stages up to two 128-element K tiles asynchronously for eligible input and weight layouts. It issues the matrix multiplies in K order and stores BF16 results. Other supported layouts use synchronous staging. [Staging and accumulation](../../ops-deepseek-v41/src/linear_accel/routed_projection.cu#L181-L224)<!-- prefix: "template <bo" --> · [Layout guard](../../ops-deepseek-v41/src/linear_accel/routed_projection.cu#L231-L251)<!-- prefix: "__device__ b" -->

The persistent cache packs global KV and index data at 890 bytes per token. Each 256-token page uses 227,840 bytes. The default 12 GiB budget holds 56,552 pages on each rank. Sliding-window rings, current chunks, and staging use separate device memory. The per-rank memory logs report those allocations alongside the persistent cache and device totals. [Packed page layout](../../sequence-cache/include/sglang/dep_page_cache.h#L15-L19)<!-- prefix: "inline const" --> · [Memory diagnostics](../src/session.cpp#L44-L61)<!-- prefix: "void report_" -->

A target wave can retain fewer prefill rows in its upper layers when any DEP rank has at least 768 target rows before compaction. An eligible prefill lane must have a fixed commit boundary and more than 128 fresh rows. The model builds layer 20's cache from the full input. It then keeps any replay rows and the last 128 fresh rows for the rest of layer 20 and the later layers. Decode lanes and requests for prompt scores, label scores, top logits, or generated top logprobs keep all their rows. [Wave gate](../src/session.cpp#L645-L650)<!-- prefix: "const bool a" --> · [Score and logit guard](../src/session.cpp#L26-L30)<!-- prefix: "bool allows_" --> · [Layer 20 cache and compaction](../src/target.cpp#L319-L338)<!-- prefix: "void RankSta" --> · [Layer order](../src/target.cpp#L358-L365)<!-- prefix: "void RankSta" -->

The scheduler's configurable `--dep-prefix-rewind` controls sliding-window prefix replay and defaults to 140 tokens. A compacted lane keeps its replay span and fresh tail in their original causal coordinates. The retained query spans preserve each row's attention phase. [Lane retention guard](../src/attention/plan.cpp#L35-L49)<!-- prefix: "int32_t uppe" --> · [Retained span mapping](../src/attention/plan.cpp#L192-L230)<!-- prefix: "void Attenti" --> · [Mixed-wave oracle](../tests/upper_prefill_oracle.cpp#L123-L126)<!-- prefix: "require(lowe" --> · [Prefix replay limit](../../generation-scheduler/docs/batch-admission.md#deepseek-dep4-admission)

## Constraints and failure behavior

Use a local DeepSeek-V4.1-Flash checkpoint and compatible B200 devices in one host. The parser names for reasoning and tool calls are `deepseek_v41`. The maximum configured context is 1,048,576 tokens. Chat accepts text and supports non-strict function tools with `auto` and `none` choices. [Checkpoint identity](../../../docs/deepseek-v41-agentx.md#frozen-inputs)

Check the startup diagnostic if the manifest, checkpoint, or visible GPU group is rejected. Wait for `/ready` before sending requests. Use `/server_info` to inspect the effective settings and `/v1/loads` for rank load. [HTTP readiness](../../http-transport/docs/http-server.md#readiness) · [DEP4 readiness settings](../../../docs/deepseek-v41-agentx.md#start-the-native-arm) · [Rank load](../../generation-scheduler/docs/serving/loads.md)

## Verification

The native build and install were checked with CUDA 13.4.92, GCC 15.3, Xmake 3.1.2, and NCCL 2.29.2. The installed server printed `--help` with the generated manifest. Startup rejected a manifest without the required `sglang.ops.cuda.deepseek.v41` provider.

An isolated B200 replay compared the routed projections with native revision `b1ef1845427d95fc0c87646df1d19d50c4723622` across 14 checkpoint cases. All 3,511,808 BF16 values matched bitwise in eager execution and again under CUDA Graph replay. Across cases, the baseline-to-candidate ratio of summed gate, up, and down CUDA-event medians was 3.936–4.464×. The measurement covers projections with captured activations and routes. The operator oracle also passed. `final-qualification.log` has SHA-256 `fd109ed7e88ecc7e5c4aa82cc92ff3fd93b8bdd0fe4db6e79e51f173fdb49023`. The per-case `final-paired-summary.tsv` has SHA-256 `18a03343ab0949eb25eb9a5be34d35ef53744ecc9bc92a0b393aa0ae9c7ff75b`.

The optional CPU checks use the build configuration created by the wrapper. The fixture identity test reads the pinned token IDs and official checkpoint digests. The scheduler test covers rank-local admission. Python is used by the fixture identity test. [Fixture inputs](../tests/production_fixtures.json#L3-L15)<!-- prefix: "\"checkpoint\"" --> · [Fixture target](../xmake.lua#L53-L62)<!-- prefix: "target(\"deep" -->

```bash
python3 -IB packages/model-deepseek-v41/tests/production_oracle.py fixtures
XMAKE_CONFIGDIR="$build_dir/config" XMAKE_GLOBALDIR="$build_dir/global" \
    xmake build -P . generation-scheduler-dep4-check
XMAKE_CONFIGDIR="$build_dir/config" XMAKE_GLOBALDIR="$build_dir/global" \
    xmake run -P . generation-scheduler-dep4-check
```

Use the [AgentX runbook](../../../docs/deepseek-v41-agentx.md) to reproduce the native and reference procedures and identify the measured build for each result.
