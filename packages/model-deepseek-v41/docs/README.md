# DeepSeek-V4.1-Flash serving

## Responsibilities and sources of truth

`model-deepseek-v41` loads the text checkpoint and exports `sglang.model` and `sglang.model.batch` from one runtime instance. It links the DeepSeek CUDA operators and uses `sglang.parallel.dep` for placement and exchange. The shared protocol and scheduler packages own HTTP requests and rank admission. [Plugin composition](../../../docs/plugins.md#responsibilities-and-sources-of-truth) · [Checkpoint and layouts](../../../docs/research/deepseek-v41-model.md#checkpoint-and-memory)

## Build and install

Follow the [project-host setup](../../../README.md#build-on-the-project-host) to define `host` and install XMake. From the checkout root, use a dedicated Release build directory.

```bash
host bash -c 'xmake f -P . -y -p linux -a x86_64 -m release -o build/deepseek-v41 \
    --qwen=n --deepseek-v41=y --cuda="$CONDA_PREFIX"'
host xmake build -P . -y sglang-server
```

The managed build compiles the pinned FlashMLA H64, DeepGEMM MegaMoE, and shifted mHC kernels for B200 (`sm_100a`). FlashMLA and MegaMoE use different CUTLASS revisions. [FlashMLA build and digests](../../ops-deepseek-v41/flashmla/build.sh#L8-L13)<!-- prefix: "flash_rev=b1" --> · [MegaMoE source pins](../xmake.lua#L6-L28)<!-- prefix: "local archiv" --> · [MegaMoE build flags](../xmake.lua#L48-L52)<!-- prefix: "set_values(\"" -->

The command above keeps `--deepseek_v41_paged_index` at its default `n` and uses the portable index. The [native AgentX build](../../../docs/deepseek-v41-agentx.md#start-the-native-arm) sets `--deepseek_v41_paged_index=y` with fused FlashMLA. That build compiles the paged index for `sm_100a` from pinned DeepGEMM, DeepSelect, and CUTLASS sources. [Paged index option](../../../xmake.lua#L25-L28)<!-- prefix: "option(\"deep" --> · [Paged source revisions and hashes](../../ops-deepseek-v41/paged_index/build.sh#L8-L13)<!-- prefix: "gemm_rev=44c" -->

The shifted mHC build uses `uv` from the managed environment to create a Python 3.12 virtual environment. It installs the hash-pinned CuTe DSL dependencies and checks the three pinned vLLM source inputs. On a clean machine, the build needs access to the wheels, Python 3.12, and the vLLM sources. The native server loads the compiled CUDA images without Python, PyTorch, or runtime kernel compilation. [Image build](../xmake.lua#L62-L144)<!-- prefix: "target(\"sgla" --> · [Wheel lock](../shifted_mhc/requirements.txt#L1-L8)<!-- prefix: "nvidia-cutla" --> · [vLLM source pins](../shifted_mhc/build.py#L14-L21)<!-- prefix: "REVISION = \"" -->

The shifted mHC receipt records the vLLM source and CUDA image digests, the selected `uv`, `c++`, and Python executable digests, and the generated object digest. If the receipt goes missing, the build regenerates it with the object. [Executable and image digests](../shifted_mhc/build.py#L101-L126)<!-- prefix: "def identify" --> · [Receipt regeneration and object digest](../xmake.lua#L106-L133)<!-- prefix: "for _, filen" -->

To use local vendor sources, set the variables below before configure and build. Use absolute paths and the pinned file contents.

| Environment variable | Pinned source input |
| --- | --- |
| `SGLANG_FLASHMLA_ARCHIVE` | FlashMLA source tarball |
| `SGLANG_FLASHMLA_CUTLASS_ARCHIVE` | CUTLASS source tarball for FlashMLA |
| `SGLANG_DEEPGEMM_ARCHIVE` | Pinned DeepGEMM source |
| `SGLANG_DEEPGEMM_CUTLASS_ARCHIVE` | CUTLASS for DeepGEMM |
| `SGLANG_DEEPSELECT_ARCHIVE` | DeepSelect source tarball for the paged index |
| `SGLANG_VLLM_SHIFTED_MHC_DIR` | Directory containing `LICENSE`, `cvt.py`, and `mhc_boundary.py` from the pinned vLLM revision |

The vLLM directory replaces the GitHub source fetch. Keep Python 3.12 and the pinned wheels available to `uv` for a build without network access. [Local vLLM sources](../shifted_mhc/build.py#L24-L41)<!-- prefix: "def load_sou" -->

For an offline FlashMLA build, use a fresh build directory. Set `SGLANG_FLASHMLA_ARCHIVE` and `SGLANG_FLASHMLA_CUTLASS_ARCHIVE` to the pinned source tarballs. Unset `SGLANG_FLASHMLA_BUILD_DIR`. The build rejects that prebuilt archive setting and verifies the source tarball digests. [Source archive verification](../../ops-deepseek-v41/flashmla/build.sh#L26-L53)<!-- prefix: "fetch() {" --> · [Prebuilt archive rejection](../../ops-deepseek-v41/xmake.lua#L35-L37)<!-- prefix: "local legacy" -->

The build compiles the tracked adapter with the pinned sources for `sm_100a`. XMake tracks `nvcc` and hashes the adapter, both public headers, the build script, and supplied source tarballs. A change to a tracked input rebuilds the FlashMLA archive. The model plugin relinks when the archive changes. [Adapter compile](../../ops-deepseek-v41/flashmla/build.sh#L54-L75)<!-- prefix: "flags=(-genc" --> · [Build dependencies](../../ops-deepseek-v41/xmake.lua#L19-L64)<!-- prefix: "local flashm" --> · [Model link dependency](../xmake.lua#L161-L164)<!-- prefix: "local flashm" -->

In `build/deepseek-v41/external/flashmla/`, `source.sha256` records the adapter, headers, and build script. `vendor.sha256` records both source archives and each compiled FlashMLA translation unit. `nvcc-version.txt` records the CUDA compiler version. `SHA256SUMS` covers the compiled archive, both digest manifests, the compiler version file, and the licenses. [Source receipts](../../ops-deepseek-v41/flashmla/build.sh#L64-L73)<!-- prefix: "sources=(fla" --> · [Output checksums](../../ops-deepseek-v41/flashmla/build.sh#L82-L92)<!-- prefix: "ar rcsD libs" -->

For an offline paged-index build, supply `SGLANG_DEEPGEMM_ARCHIVE`, `SGLANG_DEEPGEMM_CUTLASS_ARCHIVE`, and `SGLANG_DEEPSELECT_ARCHIVE`. The build verifies all three archives and their licenses. Keep `source.sha256` and `SHA256SUMS` from `build/deepseek-v41/external/paged-index/`. They identify the adapter sources and the compiled archive. [Archives and licenses](../../ops-deepseek-v41/paged_index/build.sh#L47-L56)<!-- prefix: "fetch deepge" --> · [Archive output path](../../ops-deepseek-v41/xmake.lua#L87-L91)<!-- prefix: "if has_confi" --> · [Archive receipts](../../ops-deepseek-v41/paged_index/build.sh#L82-L86)<!-- prefix: "(cd \"$ops_di" -->

Set `install_prefix` to a writable installation directory and run the installed launcher's help.

```bash
host xmake install -P . -o "$install_prefix" sglang-server
host "$install_prefix/bin/sglang-server" --help
```

The install puts the vendor licenses in `share/licenses/sglang-model-deepseek-v41`. It includes `vLLM.LICENSE` and `shifted_mhc.json`. The paged build also installs `DeepGEMM-LICENSE`, `DeepSelect-LICENSE`, and `CUTLASS-LICENSE`. The launcher reads the `runtime.json` beside it and lists the DeepSeek options. [FlashMLA and CUTLASS licenses](../xmake.lua#L170-L175)<!-- prefix: "if has_confi" --> · [Paged index licenses](../xmake.lua#L176-L181)<!-- prefix: "if has_confi" --> · [MegaMoE and shifted mHC install](../xmake.lua#L199-L203)<!-- prefix: "add_installf" -->

## Runtime path

Use the built or installed executable in the [host launch and streaming request](../../../README.md#build-and-serve-deepseek-v41-flash). The launcher uses the adjacent manifest when `--plugin-manifest` is omitted. [Manifest selection](../../../docs/plugins.md#load-drain-and-update)

The deployment uses tensor parallelism 1, data parallelism 4, and expert parallelism 4. DSpark defaults to five draft steps. Set `--dep-mtp-steps 0` to load the target alone. The DEP scheduler runs eagerly without CUDA graph capture. Each rank defaults to 24 active requests, 64 waiters, 32,768 target rows per step, and a prefix rewind of up to 140 tokens. The HTTP service has a separate 64-request active limit. [Supported model arguments](../src/runtime.cpp#L69)<!-- prefix: "void apply(S" --> · [Eager scheduler setup](../../generation-scheduler/src/scheduler_service.cpp#L31)<!-- prefix: "config_.eage" --> · [Scheduler and replay limits](../../generation-scheduler/docs/batch-admission.md#deepseek-dep4-admission)

DSpark batches the shared context projection when a rank commits records of one to seven rows. It projects records of eight or more rows separately. With multiple short records, each draft layer projects the KV for the batch after a shared quantization step. Each layer stores the projected KV in the record's lane-specific sliding-window ring. [Record grouping](../src/dspark/model.cpp#L296-L319)<!-- prefix: "void DraftMo" --> · [Projection and ring writes](../src/dspark/model.cpp#L321-L365)<!-- prefix: "void DraftMo" -->

DSpark uses the checkpoint's MXFP8 `wo_a.weight` order. For eligible wave sizes of 8–127 rows, its grouped projection writes a compact BF16 intermediate for `wo_b`. Other wave sizes use the general grouped projection dispatch. [Draft output projection](../src/dspark/model.cpp#L493-L496)<!-- prefix: "check_cuda(g" --> · [Compact projection guard](../../ops-deepseek-v41/src/linear.cu#L879-L882)<!-- prefix: "if (compact_" --> · [BF16 dispatch](../../ops-deepseek-v41/src/linear.cu#L937-L941)<!-- prefix: "cudaError_t " -->

The draft vocabulary head uses a tiled BF16-to-FP32 projection for eligible batches of 33–120 rows. Proposals apply the Markov bias from the previous token before sampling each step. The bias uses four-row tiles for three or more lanes in that step. [Vocabulary projection](../src/dspark/head.cu#L111-L135)<!-- prefix: "cudaError_t " --> · [Proposal order](../src/dspark/model.cpp#L509-L536)<!-- prefix: "void DraftMo" --> · [Markov dispatch](../src/dspark/markov.cu#L230-L250)<!-- prefix: "cudaError_t " -->

The default B200 path uses FlashMLA H64 target attention with packed projections. Scheduler phases select prefill, including prefix replay, or decode. The model processes one phase at a time within attention tiles of at most 256 rows. Attention reads a 128-position sliding window plus up to 512 global KV rows selected by the native index in layers with global attention. Configure with `--deepseek_v41_fused_attention=n` to use native unfused attention. [Build option](../../../xmake.lua#L20-L22)<!-- prefix: "set_default(" --> · [Attention phases](../src/session.cpp#L252-L262)<!-- prefix: "wave.attenti" --> · [Attention tiles](../include/sglang/model_deepseek_v41/detail/attention/state.h#L19-L31)<!-- prefix: "inline const" --> · [Fused dispatch](../src/attention/forward.cpp#L336-L365)<!-- prefix: "auto range =" -->

The paged build selects sparse KV rows through the paged index for eligible target-attention tiles. Other tiles use the portable selector. [Tile selection](../src/attention/forward.cpp#L57-L70)<!-- prefix: "IndexScoreTi" --> · [Index dispatch](../src/attention/forward.cpp#L178-L186)<!-- prefix: "#ifdef SGLAN" -->

In fused prefill, a rank can gather sparse KV pages when its plan has at least 128 rows and a single prefill range. The plan limits visible compressed rows per lane and the capacity of deduplicated physical pages to 131,072 slots each. It chooses gathering when the BF16 bank and attention scratch fit below the ordinary fused workspace size. Each KV owner unpacks the shared pages once per wave. Each participating layer gathers its own sliding-window rows. Decode, window-only layers, and ineligible prefill use the ordinary fused dispatch. [Gather eligibility and memory bound](../src/attention/plan.cpp#L221-L266)<!-- prefix: "void TargetA" --> · [Owner and layer gathers](../src/attention/forward.cpp#L298-L312)<!-- prefix: "void TargetA" --> · [Sparse dispatch](../src/attention/forward.cpp#L350-L365)<!-- prefix: "if (attentio" -->

For fused target attention, the checkpoint loader reorders the MXFP8 `wo_a.weight` tiles and their scales before copying them to the GPU. This matches the packed attention output order. The loader keeps the reordered buffers only through the shard upload. Unfused target attention and DSpark use the checkpoint order. [WO-A tile order](../src/checkpoint.cpp#L338-L354)<!-- prefix: "reorder_outp" --> · [Upload planning](../src/checkpoint.cpp#L357-L395)<!-- prefix: "void plan_te" -->

Fused attention batches the two output projections over up to 1,024 rows when the rank processes at least 4,096 rows in the layer. Smaller layers use batches of up to 256 rows. The projections run when the output batch fills or the layer ends. [Output batch size](../src/attention/state.cpp#L177-L181)<!-- prefix: "int32_t atte" --> · [Output projections](../src/attention/forward.cpp#L370-L384)<!-- prefix: "const auto o" -->

For fused target attention, eligible packed MXFP8 `wo_a` batches of 1–16 rows use an eight-stage pipeline with eight- or 16-row tiles. Eligible `wo_b` batches of 1–32 rows split the input dimension into two halves. The kernel sums the FP32 partial accumulations before converting the result to BF16. [WO-A dispatch](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L542-L547)<!-- prefix: "const bool o" --> · [WO-B dispatch](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L523-L534)<!-- prefix: "constexpr in" --> · [FP32 reduction and BF16 store](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L207-L238)<!-- prefix: "__device__ v" -->

The query-rank and sliding-window KV projections use tiles of up to 1,024 rows for uncompacted plans with at least 4,096 rows. Smaller plans and compacted upper layers use up to 256 rows per projection tile. Attention still runs in tiles of at most 256 rows. [Projection limits](../include/sglang/model_deepseek_v41/detail/attention/state.h#L27-L28)<!-- prefix: "inline const" --> · [Query projection](../src/attention/forward.cpp#L441-L502)<!-- prefix: "const auto p" --> · [Window KV projection](../src/attention/cache.cpp#L17-L47)<!-- prefix: "void TargetA" -->

The fused build enables wide MXFP8 projections on devices with compute capability 10.0 and 148 SMs. The rank needs at least 4,096 rows. Eligible batches of 512–1,024 rows use wide kernels for query A and B, sliding-window KV, and both output projections. Smaller batches use the ordinary projection paths. The model prepares a separate weight-scale layout for the wide kernels. [Build selection](../xmake.lua#L53-L56)<!-- prefix: "add_files(\"s" --> · [Device and row guard](../src/attention/wide_projection.cu#L199-L210)<!-- prefix: "WideAttentio" --> · [Batch limits](../include/sglang/model_deepseek_v41/detail/attention/wide_projection.h#L10-L12)<!-- prefix: "inline const" --> · [Scale layout](../src/attention/wide_projection.cu#L212-L235)<!-- prefix: "void WideAtt" --> · [Prefill projection guard](../src/attention/forward.cpp#L232-L240)<!-- prefix: "void TargetA" -->

For a target rank plan with fewer than 17 rows, eligible MXFP8 query and sliding-window KV projections use packed kernels. They use an eight-row kernel for 1–8 rows and a 16-row kernel for 9–16 rows. Projection tiles smaller than 17 rows in larger rank plans use the general linear path. [Rank plan guard](../src/attention/forward.cpp#L216-L230)<!-- prefix: "cudaError_t " --> · [Packed kernel selection](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L557-L570)<!-- prefix: "extern std::" -->

When target attention writes the sliding-window KV for an uncompacted batch of up to 32 rows, eligible MXFP8 query A and window KV projections share one input quantization. Batches below 17 rows also require a rank plan below 17 rows. The paired kernel selects an eight-, 16-, or 32-row tile. Unsupported layouts use separate projections. [Row limit](../../ops-deepseek-v41/include/sglang/ops/deepseek_v41.h#L107)<!-- prefix: "inline const" --> · [Model eligibility](../src/attention/forward.cpp#L427-L437)<!-- prefix: "const bool w" --> · [Shared quantization](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L479-L512)<!-- prefix: "std::optiona" --> · [Operator fallback](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L603-L628)<!-- prefix: "cudaError_t " -->

Engram projects gathered rows in batches of up to 256. It adjusts the preceding batch to leave at least 17 rows for a final batch when a split would produce a shorter tail. A standalone batch of 1–8 or 9–16 rows can use the shared eight-row or 16-row MXFP8 kernel. Unsupported weight layouts use the general linear path. [Engram projection batches](../src/engram/engram.cpp#L189-L210)<!-- prefix: "cudaError_t " --> · [Packed kernel selection](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L557-L570)<!-- prefix: "extern std::" --> · [Projection fallback](../../ops-deepseek-v41/src/linear_accel/packed_projection.cu#L577-L593)<!-- prefix: "cudaError_t " -->

The target cache compressor uses cuBLAS for BF16 value and gate projections on fresh ranges of 1–32 or 512–32,768 rows. Both use BF16 inputs and FP32 accumulation and output. Other ranges or weight formats use the general projection path. [Row limits](../src/attention/cache.cpp#L12-L14)<!-- prefix: "constexpr in" --> · [Fresh projection](../src/attention/cache.cpp#L62-L88)<!-- prefix: "void TargetA" --> · [Value and gate calls](../src/attention/cache.cpp#L91-L96)<!-- prefix: "void TargetA" -->

The runtime selects DeepGEMM MegaMoE when all four devices have compute capability 10.0 and 148 SMs, and every directed pair supports native peer atomics. It loads the experts into one packed weight bank and processes the expert work in synchronized chunks of up to 1,920 rows per rank. All four ranks participate, including ranks with an empty chunk. If the topology fails the check, the runtime uses eager NCCL dispatch with the checkpoint expert layout. [Device and peer checks](../src/ffn/megamoe.cu#L424-L442)<!-- prefix: "bool enable_" --> · [Checkpoint selection](../src/checkpoint.cpp#L472-L473)<!-- prefix: "if (enable_n" --> · [Chunk dispatch](../src/ffn/megamoe.cu#L589-L613)<!-- prefix: "for (int sta" --> · [Eager dispatch](../src/ffn/forward.cu#L393-L410)<!-- prefix: "if (ranks.fr" -->

MegaMoE uses a 128-row expert kernel block for target chunks when the largest rank has exactly 1,920 rows in the chunk. Smaller target chunks and draft chunks select 16- or 32-row blocks using the routed-row estimate. [Block sizes](../src/ffn/megamoe.cu#L22-L36)<!-- prefix: "constexpr in" --> · [Block selection](../src/ffn/megamoe.cu#L589-L604)<!-- prefix: "for (int sta" -->

The persistent cache packs global KV and index data at 890 bytes per token. Each 256-token page uses 227,840 bytes. The default 12 GiB budget holds 56,552 pages on each rank. Sliding-window rings, current chunks, and staging use separate device memory. The per-rank memory logs report those allocations alongside the persistent cache and device totals. [Packed page layout](../../sequence-cache/include/sglang/dep_page_cache.h#L15-L19)<!-- prefix: "inline const" --> · [Memory diagnostics](../src/session.cpp#L43-L59)<!-- prefix: "void report_" -->

A target wave can retain fewer prefill rows in its upper layers when any DEP rank has at least 768 target rows before compaction. An eligible prefill lane must have a fixed commit boundary and more than 128 fresh rows. The model builds layer 20's cache from the full input. It then keeps any replay rows and the last 128 fresh rows for the rest of layer 20 and the later layers. Decode lanes and requests for prompt scores, label scores, top logits, or generated top logprobs keep all their rows. [Wave gate](../src/session.cpp#L542-L547)<!-- prefix: "const bool a" --> · [Score and logit guard](../src/session.cpp#L25-L29)<!-- prefix: "bool allows_" --> · [Layer 20 cache and compaction](../src/target.cpp#L281-L298)<!-- prefix: "void RankSta" --> · [Layer order](../src/target.cpp#L610-L613)<!-- prefix: "if (index ==" -->

The scheduler's configurable `--dep-prefix-rewind` controls sliding-window prefix replay and defaults to 140 tokens. A compacted lane keeps its replay span and fresh tail in their original causal coordinates. [Lane retention guard](../src/attention/plan.cpp#L36-L49)<!-- prefix: "bool upper_p" --> · [Retained span mapping](../src/attention/plan.cpp#L168-L209)<!-- prefix: "void Attenti" --> · [Prefix replay limit](../../generation-scheduler/docs/batch-admission.md#deepseek-dep4-admission)

## Constraints and failure behavior

Use a local DeepSeek-V4.1-Flash checkpoint and compatible B200 devices in one host. The parser names for reasoning and tool calls are `deepseek_v41`. The maximum configured context is 1,048,576 tokens. Chat accepts text and supports non-strict function tools with `auto` and `none` choices. [Checkpoint identity](../../../docs/deepseek-v41-agentx.md#frozen-inputs)

Check the startup diagnostic if the manifest, checkpoint, or visible GPU group is rejected. Wait for `/ready` before sending requests. Use `/server_info` to inspect the effective settings and `/v1/loads` for rank load. [HTTP readiness](../../http-transport/docs/http-server.md#readiness) · [DEP4 readiness settings](../../../docs/deepseek-v41-agentx.md#start-the-native-arm) · [Rank load](../../generation-scheduler/docs/serving/loads.md)

## Verification

Use the configured project-host environment and local official checkpoint. The CPU identity check reads the checked-in token IDs and checkpoint digests. The CPU scheduler fixture exercises rank-local admission. [Fixture inputs](../tests/production_fixtures.json#L3-L15)<!-- prefix: "\"checkpoint\"" -->

```bash
host xmake run -P . deepseek-v41-production-oracle fixtures
host xmake build -P . generation-scheduler-dep4-check
host xmake run -P . generation-scheduler-dep4-check
```

The managed build and install checks cover the launcher, its adjacent manifest, and the vendor license files. The CPU checks cover checkpoint identity and rank scheduling. B200 attention checks exercise prefill and decode at 2 and 34 rows and sparse attention with up to 512 selected global rows. Native four-GPU serving qualification is pending. The [AgentX runbook](../../../docs/deepseek-v41-agentx.md) specifies the matched reference and native performance procedures.
