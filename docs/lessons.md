# Development lessons

Record verified failures from [session review](../.agents/skills/main-mode/references/session-review.md#dispatch-the-batch-review). Capture a reusable mistake as soon as checks establish its cause and consequence. Keep shared lessons here and package-specific lessons with their owners. Merge recurrences under the same identifier. Keep exact inputs, commands, and results in the review record.

- [API protocols](../packages/api-protocols/docs/lessons.md)
- [HTTP transport](../packages/http-transport/docs/lessons.md)
- [Qwen model](../packages/model-qwen/docs/lessons.md)
- [SM100 operators](../packages/ops-sm100/docs/lessons.md)
- [Sequence cache](../packages/sequence-cache/docs/lessons.md)

## L001 · Header placement

Local includes hid nine project headers outside `include/sglang/`. The original placement gate missed unchanged files. The declarations gate checks indexed project headers at every path, including `.ipp` and `.tpp` files. [Original placement regression](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/lessons.md#l001--header-placement) · [Current rules](../AGENTS.md#integrating-changes)

## L003 · Patch and anchor provenance

A composed patch left stale and blank code anchors after source and layout changes. Record base, ordered patch digests, and resulting tree. Compare the composed tree before qualification and recheck incoming anchors after overlapping source edits. [Frozen review](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/lessons.md#l003--patch-and-anchor-provenance)

## L011 · Saved benchmark counts concealed mismatched controls

Saved counts and medians hid differences in device, inputs, and draft policy. An altered receipt could also claim a different route. Bind results to the physical GPU UUIDs, executable and dependency hashes, observed arguments, resolved policy, actual dispatch, and scored request cohort. Use route checks before interpreting missing activity. [Execution identity](../.agents/skills/coding-mode/references/execution-identity.md) · [AgentX evidence](../packages/model-qwen/docs/agentx-256k.md#scoring-and-evidence)

## L013 · Shared HTTP cache fixture changes missed public runners

A shared HTTP fixture changed `server_policy` from an entry count to a Boolean. The batch lifecycle runner still passed the former entry count `4`. The Boolean identity check rejected that value before the first request. Later assertions also used the former per-step store events. [Lifecycle call at the reviewed revision](https://github.com/para1lel/sglang.cpp/blob/7e349bb224fbb5715a2c5ff937d513d860fe6d01/tests/batch/checkpoint_lifecycle.py#L246)<!-- prefix: "http.server_" --> · [Review finding](https://github.com/para1lel/sglang.cpp/pull/1#discussion_r4694496532)

When a shared fixture changes, trace its imports and calls across test directories. Exercise each affected public entry point in its documented cache mode. Compare recovered continuation IDs with cold output when a runner depends on prefix reuse. [Cache verification](../packages/sequence-cache/docs/prefix-cache.md#verification)

## L017 · Golden generation missed held-out score failures

The C15 DeepSeek composition passed the pinned vLLM golden comparison and the 34-row work check. It failed all four held-out cases. The arithmetic case matched all 24 generated token IDs. Its logprob errors exceeded tolerance at 18 steps. Independent changes had corrected global cache packing and Engram gate reductions. [Cache packing correction](https://github.com/para1lel/sglang.cpp/commit/268581c639c737a5a9acf55a4c2ab7f008b220cb) · [Engram reduction correction](https://github.com/para1lel/sglang.cpp/commit/8a72b8ac4baafb446029db33d9f0f60aa302d014)

A later compressor test matched 9.55 million FP32 words from earlier native runs. Two distinct payloads also matched between graph replay and eager execution of the same kernel. Those checks established native regression and graph stability. Pinned vLLM numerical equivalence remained untested at that projection boundary.

In a held-out prefill, byte 196 of the first layer 8 compressed KV record changed from 73 to 74. Substituting that byte alone reproduced 342–1,033 downstream attention-code changes per affected row.

When a kernel replacement can change quantization bins or routing decisions, pin independent expected values at the affected tensor or route boundary. Check shapes on both sides of a changed dispatch threshold. Keep held-out cases separate from tuning inputs. Teacher-force identical token histories for model-level numerical comparisons. [DeepSeek numerical acceptance](deepseek-v41-agentx.md#numerical-acceptance)

Capture identical operator inputs and compare against independent high-precision math or the matching public upstream operator. Use its established metric and applicable tolerance. Record input and output digests, revisions, dtype, shape, layout and tolerance. Check the first quantized consumer when rounding changes a stored code. Keep exact replay checks for equivalent arithmetic. Continue to performance checks after the operator and fixed-history checks pass.

The W488 B200 attention check used the slower native stock path as its numerical oracle. The installed vLLM FlashMLA reference exposed why that oracle was wrong. On the same captured operands, stock differed by one FP8 code, zero scales and 1,576 output-projection BF16 values. Fused differed by zero at all three boundaries. Exact agreement with the slow path would reject the improvement even though it matched the installed reference on this case. The receipt is `artifacts/deepseek-v41-takeover-mla-native/w488-stock-shadow/arithmetic/exact-installed-01/receipt.json`, SHA-256 `e2050a9fb26ef8200fb95f2219ac8443926ee8a4f318762dd483cde5d4b0a0bd`.

The tracked target-only fixture uses its pinned checkpoint and vLLM revision with four cold inputs. It reads 24 greedy IDs and the top 20 raw logprobs per step. This fixture requires at least 12 shared tokens per step, peak error at most 0.5 nats and mean absolute error at most 0.25 nats. Set both URL variables to running servers and the launch variables to their JSON receipts. Set `evidence` to a new output directory. Launch the reference without speculation and pass `--logprobs-mode raw_logprobs`, `--enable-prefix-caching`, and `--enable-prompt-tokens-details`. Use `--dep-mtp-steps 0` on native. [Frozen token IDs and tolerances](https://github.com/para1lel/sglang.cpp/blob/f499ae2ae3812a86c96bc2a302a8de9334134caf/packages/model-deepseek-v41/tests/production_fixtures.json#L20-L34)<!-- prefix: "\"tolerances\"" --> · [Native score tap](https://github.com/para1lel/sglang.cpp/blob/f499ae2ae3812a86c96bc2a302a8de9334134caf/packages/model-deepseek-v41/tests/production_oracle.py#L145-L172)<!-- prefix: "def native_r" --> · [Launch checks](https://github.com/para1lel/sglang.cpp/blob/f499ae2ae3812a86c96bc2a302a8de9334134caf/packages/model-deepseek-v41/tests/production_oracle.py#L376-L398)<!-- prefix: "def load_lau" -->

```bash
mkdir "$evidence"
oracle=packages/model-deepseek-v41/tests/production_oracle.py
python3 -IB "$oracle" reference --url "$reference_url" --launch "$reference_launch" \
    --namespace lesson-017 --out "$evidence/reference.json"
python3 -IB "$oracle" target --url "$native_url" --launch "$native_launch" \
    --namespace lesson-017 --reference "$evidence/reference.json" --out "$evidence/target.json"
```

The historical C15 failure used a live server with five draft steps and source receipt SHA-256 `d600b9ae821e56fba2c56aa942997bd228930228e873360394f66b88318f3d31`. The review record preserves its launch and the raw comparisons.

## L018 · Eager decode tuning preceded graph qualification

DeepSeek DEP4 used `--eager` for correctness checks and debugging. End-to-end decode tuning continued before fixed-size graph buckets were qualified. The reference used `FULL_AND_PIECEWISE`, and the Qwen server already had decode and verifier graph paths. [Historical native launch](https://github.com/para1lel/sglang.cpp/blob/919a51ea04b4322b6762952c8caa6838f8eac11f/benchmarks/agentx/serve-deepseek-v41.sh#L89)<!-- prefix: "--dep-prefix" --> · [Reference graph policy](https://github.com/para1lel/sglang.cpp/blob/919a51ea04b4322b6762952c8caa6838f8eac11f/benchmarks/agentx/serve-deepseek-v41.sh#L146)<!-- prefix: "local graph=" --> · [Qwen graph checks](https://github.com/para1lel/sglang.cpp/blob/919a51ea04b4322b6762952c8caa6838f8eac11f/packages/generation-scheduler/docs/batch-graphs.md#capture-and-replay-diagnostics)

At the start of decode performance work, inspect both execution modes. Keep an eager correctness baseline. To evaluate graphs, start with a small set of capture shapes at initialization. Pad to the smallest fitting shape. Use stable addresses and update live request metadata before replay. Keep inactive rows cheap. Only live rows may update request KV, advance RNG state, or dispatch expert-parallel work. Keep an eager path for each phase that can decline replay.

Compare short runs of the same binary with graphs enabled and with `--eager`, using matched inputs and live row counts. Exclude graph capture and warmup from replay timing. Check for `cudaGraphLaunch` and record launch counts, live rows, padded rows, and padding cost by phase. Give cross-engine performance claims their own matched serving measurements. [AgentX scoring and evidence](deepseek-v41-agentx.md#score-and-retain-evidence)

## L019 · Native serving hid build and link dependencies

DeepSeek served requests in C++ but still ran Python and CuTe DSL during the shifted mHC build. Its accelerated attention built external operator sources, and the model plugin linked cuBLAS directly. Checking the server process alone missed those dependencies. [Shifted mHC build](https://github.com/para1lel/sglang.cpp/blob/6a818a004e53b19184c396e61e5721e1de6b3a39/packages/model-deepseek-v41/xmake.lua#L113-L122)<!-- prefix: "os.vrunv(uv," --> · [External attention target](https://github.com/para1lel/sglang.cpp/blob/6a818a004e53b19184c396e61e5721e1de6b3a39/packages/ops-deepseek-v41/xmake.lua#L23-L31)<!-- prefix: "if has_confi" --> · [cuBLAS link](https://github.com/para1lel/sglang.cpp/blob/6a818a004e53b19184c396e61e5721e1de6b3a39/packages/model-deepseek-v41/xmake.lua#L191)<!-- prefix: "add_syslinks" -->

Check configure, build, link, install, and runtime dependencies before qualifying a native model. Follow the Qwen plugin and native CUDA operator build patterns. Compile maintained C++ and CUDA source with the pinned CUTLASS and CuTe C++ headers where needed. Keep required license notices with derived code. Check the dependency graph and installed libraries from a clean, independent build. Run serving qualification against that install and keep vLLM in the external reference environment. [Qwen model plugin](https://github.com/para1lel/sglang.cpp/blob/6a818a004e53b19184c396e61e5721e1de6b3a39/packages/model-qwen/xmake.lua#L84-L94)<!-- prefix: "target(\"sgla" --> · [Native CUDA build](https://github.com/para1lel/sglang.cpp/blob/6a818a004e53b19184c396e61e5721e1de6b3a39/packages/ops-sm100/xmake.lua#L67-L76)<!-- prefix: "cuda_kernels" -->

## L020 · A profiler session held GPU leases after timeout

A warm Nsight Systems run timed out during startup. Its standalone session inherited all eight GPU ordinal and UUID lease descriptors, so serving requalification stopped at lease acquisition. All four GPUs showed zero allocated memory and utilization.

Keep the active workload's leases in its parent process. Close unneeded lease descriptors when starting profiler subprocesses. After a timeout, match the surviving process and named session to the original run. Then shut down only that session. Here, `nsys shutdown --session=profile-1965097 --kill=none` exited successfully and the owning process disappeared.

Before declaring release, record successful nonblocking reacquisition of every ordinal and UUID lease. Record device occupancy as a separate check. All eight leases were reacquired, and all four GPUs showed 0 MiB and 0% utilization.

The requalification refusal receipt has SHA-256 `fa6e7d84d71fbe6a40c36faa8b8d629f3e43e2398e43f277e7384af39df3b434`. The owner cleanup receipt has SHA-256 `5dd24140d838cd2068e338de157e6173f37212433a14e3b1fb4886549ecd4cf1`.

## L021 · Row pitch limited operator alignment

DeepSeek V4.1 vision patch projection uses 588 BF16 values per row, a 1,176-byte pitch. A 16-byte-aligned base leaves every other row only 8-byte aligned. The frozen projection uses four-element alignment for both operands. A physical pitch of 592 BF16 elements (1,184 bytes) is a candidate for 16-byte alignment. Its benefit remains unmeasured. [Patch width](https://github.com/para1lel/sglang.cpp/blob/0dd84130c28f69c626181b3b127258e4a6d00ee0/packages/model-deepseek-v41/include/sglang/model_deepseek_v41/detail/vision/kernels.h#L12-L13)<!-- prefix: "inline const" --> · [GEMM strides and dispatch](https://github.com/para1lel/sglang.cpp/blob/0dd84130c28f69c626181b3b127258e4a6d00ee0/packages/model-deepseek-v41/src/vision/projection.cu#L30-L53)<!-- prefix: "const typena" -->

Choose producer layout, base offsets and physical row pitch to meet the alignment of the fastest suitable operator. When the producer cannot emit that layout, prepack reusable operands once. Preserve logical dimensions and the serialized format. Zero-fill padding the computation reads and mask padded rows. Compare end-to-end work with identical inputs. Include layout preparation, transfers and peak memory in the comparison.

## L022 · Width guards hid slower operators

DeepSeek DSpark W60 WO-B used generic projection. Target W64/W72 buckets missed retained attention. On wave 5885, W60 WO-B took 788.152 µs. The 38.592 µs kernel was shared FFN down. Reusing padded W96 reduced median cycle time 9.6–11.8% in four geometry-matched comparisons. [WO-B dispatch](https://github.com/para1lel/sglang.cpp/blob/ab9eeec9539823dc81b1f8ff67f271aa6559f124/packages/model-deepseek-v41/src/dspark/model.cpp#L548-L563)<!-- prefix: "if (rows == " --> · [Retained widths](https://github.com/para1lel/sglang.cpp/blob/ab9eeec9539823dc81b1f8ff67f271aa6559f124/packages/ops-deepseek-v41/src/retained_sparse/retained_decode.cu#L53-L55)<!-- prefix: "bool support" -->

Trace the producer, consumer and CUDA stream. Compare full legal inputs and padded graph reuse before adding widths. Remove confirmed slow fallthroughs at dispatch. Keep faster narrow variants and required numerical and feature behavior.
