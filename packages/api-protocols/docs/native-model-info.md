# Native model and server information

## Responsibilities and sources of truth

HTTP handles [model discovery](#model-discovery) and [server information](#server-information) outside the completion queue. The [startup writer](../src/protocol.cpp#L149)<!-- prefix: "std::string " --> supplies metadata, and the [scheduler snapshot](../../generation-scheduler/src/batch_service.cpp#L807)<!-- prefix: "BatchRuntime" --> supplies live state under its mutex. [Implementation map](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#responsibilities-and-sources-of-truth)

## Runtime path

### Model information

Both model-info aliases bypass the queue and return HTTP 200 with identical startup JSON after decoder construction, regardless of prefix reuse.

| Field | Native value |
| --- | --- |
| `model_path`, `tokenizer_path` | The directory supplied to `--checkpoint`. The [tokenizer](native-tokenization.md) loads `tokenizer.json` from this directory on demand. |
| `served_model_name` | `Qwen3.8-27B-FP8`, also the ID in [model discovery](#model-discovery). |
| `is_generation`, `has_image_understanding`, `has_audio_understanding` | JSON booleans `true`, `true`, and `false`, respectively. See [chat image input](chat-serving.md). |
| `preferred_sampling_params` | JSON `null`. [Chat sampling defaults](chat-serving.md#sampling-defaults-and-output-budget) still apply. |
| `weight_version`, `load_format` | Strings `"default"` and `"safetensors"`. |
| `reasoning_parser`, `tool_call_parser` | Chat Completions defaults to `"qwen3"` for reasoning and JSON `null` for tools. `--reasoning-parser none` reports `null`. `--tool-call-parser qwen3_coder` reports `"qwen3_coder"`. |
| `disaggregation_mode` | String `"null"`. The native server runs prefill and decode together. |
| `model_type`, `architectures` | `"qwen3_5"` and `["Qwen3_5ForConditionalGeneration"]`. |

Anthropic Messages and OpenAI Responses require explicit `--reasoning-parser qwen3` to enable their reasoning parser. See [Chat Completions reasoning](chat-serving.md#qwen-reasoning-and-tool-calls) for request-level controls.

### Model discovery

`GET /v1/models` returns 200 with `object: "list"` and one card in `data`. `GET /v1/models/Qwen3.8-27B-FP8` returns the card. Its `id` and `root` are that model ID. Other fields are `object: "model"`, `owned_by: "sglang"`, `parent: null`, integer Unix seconds in `created`, and `max_model_len: 262144`. See [resident admission](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission) and the [token-ID alias](text-serving.md#token-id-streaming-alias).

### Server information

Both `GET /server_info` and deprecated `GET /get_server_info` return startup settings and a live scheduler snapshot. Like [model discovery](#model-discovery), they bypass the completion queue regardless of prefix reuse. [Reader dispatch](../src/prefix_controls.cpp#L627)<!-- prefix: "write_json(c" -->

| Top-level field | JSON type and meaning |
| --- | --- |
| `frontend`, `version`, `supports_inline_system` | `"cpp"`, `null`, and `false`. A system turn must be first. |
| `host`, `port`, `device` | `"127.0.0.1"`, TCP port, and process-visible CUDA ordinal. |
| `dp_size`, `tp_size`, `pp_size` | Integers reported by the batch executor. The single-device executor sets each to `1`. [Topology](../../generation-scheduler/tests/fixtures/single_device_batch_executor.cpp#L119)<!-- prefix: "BatchTopolog" --> |
| `model_path`, `tokenizer_path`, `served_model_name` | Strings. Both paths expose the effective checkpoint directory. The served ID is `"Qwen3.8-27B-FP8"`. |
| `launch_command` | String starting with `sglang-server`. It records explicit options in input order, including repeats. |
| `max_running_requests`, `max_num_batched_tokens` | Lane limit and aggregate target tokens per step. Defaults are 8 and 32,768. |
| `mtp_steps`, `prefix_cache_entries` | Integer [server draft depth](../../model-qwen/docs/mtp.md#runtime-path), default 4, and the former slot-count field, always 0. |
| `lmcache_enabled`, `lmcache_available` | Booleans for [socket opt-in and daemon readiness](../../sequence-cache/docs/prefix-cache.md#lmcache-daemon). Both default to `false`. |
| `gpu_memory_utilization`, `prefix_gqa_pages`, `prefix_gdn_slots` | Configured values. Defaults are `0.88`, `0`, and `0`. Zero selects [automatic sizing](../../sequence-cache/docs/prefix-cache.md#runtime-path) for the two cache limits. Read effective capacity from `sglang_cpp:prefix_gqa_page_capacity` and `sglang_cpp:prefix_gdn_slot_capacity` at `/metrics`. [Pool configuration](../src/protocol.cpp#L244)<!-- prefix: "body += R\"(," --> · [Capacity metrics](../src/loads.cpp#L271-L272)<!-- prefix: "emit(\"sglang" --> |
| `resident_prefix_cache`, `device_memory_pools` | GPU prefix reuse, enabled by default, and one memory object per rank. Each object contains process-visible `device`, total arena `budget_bytes`, general `capacity_bytes` and `available_bytes`, and `cache_bytes` and `cache_available_bytes`. [Rank fields](../src/protocol.cpp#L181)<!-- prefix: "for (int ran" --> · [Memory pools](../../sequence-cache/docs/serving/request-memory.md) |
| `enable_multimodal` | Boolean. `true` for [image and video inputs](chat-serving.md#image-and-video-inputs); the vision encoder loads on first use. [Capability field](../src/protocol.cpp#L227)<!-- prefix: "body += R\"(," --> |
| `mtp_online_gqa` | Boolean. True on B200 with positive server draft depth and capacity for at least two lanes. Each scored draft wave checks its lanes. [Metadata check](../src/protocol.cpp#L254)<!-- prefix: "body += R\"(," --> |
| `mtp_int8_head` | Boolean indicating availability of the [INT8 draft head](#int8-draft-head). |
| `certified_int8_verify_head` | Boolean indicating availability of the [certified Tensor Core head](#certified-tensor-core-target-head). |
| `fp8_prefill` | String `"tensor-core"` on B200 or `"exact"` otherwise. This reports backend policy; individual grants still apply shape and resource guards. [Backend selection](../src/protocol.cpp#L266)<!-- prefix: "const bool t" --> |
| `target_gqa` | String `"grouped-split"` on B200, or `"exact"` otherwise. Per-row shape and numerical guards still apply. [Backend selection](../src/protocol.cpp#L269)<!-- prefix: "sglang::json" --> |
| `paired_prefill` | Boolean configuration gate for eligible Tensor Core [projection groups](../../execution-cuda/docs/native-prefill-workspace.md#projection-pairs-for-mtp). Individual grants and rank workspace availability determine dispatch. [Metadata check](../src/protocol.cpp#L272)<!-- prefix: "const bool p" --> |
| `mtp_seed_fc` | Null at K0, otherwise the configured [draft seed FC policy](../../model-qwen/docs/mtp.md#runtime-path). This field is exclusive to the server information routes. [Metadata builder](../src/protocol.cpp#L217)<!-- prefix: "std::string " --> |
| `sampling_defaults` | String `"model"` or `"openai"`, according to the serving configuration. |
| `reasoning_parser`, `tool_call_parser` | The same [Chat Completions parser settings](#model-information) reported by the model-information routes. |
| `eager`, `trace_batches`, `batch_cuda_graphs` | Booleans for eager execution, tracing, and [ordinary decode graph policy](../../generation-scheduler/docs/batch-graphs.md). `batch_cuda_graphs` defaults to `true` on TP1 and TP2 and is `false` with `--eager`. It reports configuration. Actual replay depends on each step’s eligibility. [Policy field](../src/protocol.cpp#L236)<!-- prefix: "body += R\"(," --> |
| `startup_time` | Object with one numeric field, `server_e2e`. It reports elapsed monotonic seconds for this activation, including option parsing and service initialization. |
| `internal_states` | Array with one object for the native scheduler rank. |

On B200 with Tensor Core prefill and positive depth, this policy object reports `preferred: "tma_tcgen05_bf16_fp32"`, `fallback: "wmma_bf16_fp32"`, `outside_shape_limits: "simt_bf16_fp32"`, and limits of `min_prompt_tokens: 4096`, `min_rows: 64`, and `max_rows: 128`. Other positive-depth configurations report `preferred: "simt_bf16_fp32"`. See [launch eligibility](../../model-qwen/docs/mtp.md#runtime-path). [Policy attachment](../src/protocol.cpp#L295)<!-- prefix: "return body " -->

| Field in `internal_states[0]` | JSON type and meaning |
| --- | --- |
| `dp_rank`, `world_size` | Integers `0` and `1`. |
| `effective_max_running_requests_per_dp` | Integer lane capacity for this rank, equal to `max_running_requests`. |
| `ready` | Boolean. It becomes `false` on permanent decoder worker failure, using the same flag as `/ready`. |
| `num_running_reqs` | Integer count of admitted user generation items still in scheduler slots. It excludes waiting HTTP work and internal health jobs. |
| `generation_tokens_total` | Cumulative integer count of published user output IDs, including additional MTP IDs. It advances at scheduler publication, independently of socket delivery and prefix reuse. Health generation contributes zero. |

The command records switches and validated numeric or enumerated operands. Every `--checkpoint` value, including superseded values, becomes `'<redacted>'`. Public path fields identify the selected checkpoint. Environment, executable paths, and HTTP inputs supply no command text. Startup time measures from the model package's recorded startup, or from protocol activation if the model supplies no timestamp, through initialization of the protocol health and model information. [Argument recording](../src/protocol.cpp#L67)<!-- prefix: "Arguments pa" --> · [Model startup](../../model-qwen/src/plugin/model_runtime.cpp#L19)<!-- prefix: "const auto n" --> · [Startup measurement](../src/protocol.cpp#L322-L330)<!-- prefix: "std::chrono:" -->

Native omits upstream Python settings, `kv_events`, `last_gen_throughput`, and `memory_usage`. [Pinned Python routes](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/http_server.py#L888)<!-- prefix: "@app.get(\"/g" --> · [Resolved fields](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/server_utils.py#L206)<!-- prefix: "def build_se" --> · [Scheduler measurements](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/managers/scheduler_components/internal_state.py#L75)<!-- prefix: "state[\"last_" -->

### INT8 draft head

The B200 INT8 head scores unconstrained draft rows. K0 skips drafting and constrained draft rows use BF16. Invalid INT8 scores retry in BF16, with lowest ID winning ties. A lane stops drafting if no finite winner remains. See [draft dispatch](../../model-qwen/docs/mtp.md#runtime-path) and [INT8 layouts, eligibility and fallback](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#int8-draft-head).

For 8–16 unconstrained proposal rows on B200 TP2, when both ranks have INT8 heads, each rank can project its 124,160-token vocabulary shard once per wave. The projection reuses packed activation scratch and preserves INT8 accumulation and BF16 rounding. Four-row winner selection, cross-rank tie order and BF16 retry still follow that projection. Narrow or constrained waves and ranks without usable scratch or tensor-map preparation retain the existing projection path. TP1 keeps its existing scorer. [Rank and wave eligibility](../../model-qwen-decoder/src/text/draft_projection.cpp#L574)<!-- prefix: "const bool w" --> · [Scratch and preparation](../../model-qwen-decoder/src/text/draft_projection.cpp#L519)<!-- prefix: "if (wide && " --> · [Rank-local projection](../../ops-sm100/src/text/draft_depth.cu#L326)<!-- prefix: "cudaError_t " --> · [Winner merge](../../model-qwen-decoder/src/text/draft_projection.cpp#L613)<!-- prefix: "int MtpDraft" -->

On DraftParallel’s isolated B200 build from `f1490862`, both checkpoint shards matched all 13,657,600 active BF16 operator outputs. A sampled 16-lane K4 native run near 68,000 restored tokens matched 247 lane records per arm, including proposals and emitted IDs. In the two baseline arms, full-width step medians were 24.37 and 24.28 ms. In the candidate arms they were 23.06 and 23.08 ms. A separate cross-process LMCache restart used 16 greedy K4 lanes with 1,792 prompt tokens and matched 512 emitted IDs with full prompt hits in every lane. Per rank it restored 60,555,264 B of target GQA, 153,985,024 B of GDN and 3,782,592 B of draft KV. Its cache caps were test settings. See `artifacts/generalization/DraftParallel/draft-onepass.abPBBzUI/physical-results.txt` and `artifacts/generalization/DraftParallel/draft-onepass.abPBBzUI/restart.yqniH8Kq/proof/result.sha256`.

### Grouped draft projections

Complete draft depths can share normalization and projection. Sparse depths and clean declines use ordinary four-lane packets. See the [wide-round gate](../../model-qwen/docs/mtp.md#target-round), [TP2 repair](../../generation-scheduler/docs/batch-graphs.md#eight-row-tp2-draft-repair) and [projection and repair implementation](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#grouped-draft-projections).

### Certified Tensor Core target head

The B200 certified head uses INT8 bounds and BF16 refinement to preserve target IDs, BF16 scores and lowest-ID ties. It supports eager unscored greedy MTP singletons and eligible verification packets, including M20 score retention and eager unscored M40. A complete TP2 group of sixteen eligible K4 lanes shares one M80 projection and certifies each half with the M40 kernels. K0, sampling, constraints, raw logits and scored singletons use BF16. Two-row graphs retain their graph head. See [target dispatch](../../model-qwen/docs/mtp.md#target-round) and [eligibility, memory, fallback and exactness checks](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#certified-tensor-core-target-head).

The general certificate retains the token with the greatest finite BF16 lower bound in each row. The existing BF16 refinement dot product scores that token and raises the threshold to the larger of the lower bound and the exact score. Tokens whose upper bound equals the threshold still qualify, preserving lowest-ID ties. A zero count or more than 16,384 candidates still triggers a full BF16 scan. Seed selection reuses the refinement partial buffer and removes the separate lower-bound buffer. The specialized ten-row route keeps its existing seed selection. The sampled verifier still uses the BF16 scoring path. [Finite lower bounds](../../ops-sm100/src/text/tc_vocab.cu#L189)<!-- prefix: "__global__ v" --> · [Exact seed score](../../ops-sm100/src/text/tc_vocab.cu#L209)<!-- prefix: "__global__ v" --> · [Inclusive candidate filter](../../ops-sm100/src/text/tc_vocab.cu#L112)<!-- prefix: "token < voca" --> · [BF16 refinement](../../ops-sm100/src/text/tc_vocab.cu#L235)<!-- prefix: "__global__ v" --> · [Scratch reuse](../../model-qwen-decoder/src/text/tc_vocab.cpp#L323)<!-- prefix: "void certify" -->

The pre-gate physical check used Qwen3.8-27B-FP8 on two B200s, sixteen prompts of 1,792 tokens, greedy K4 and 32 generated tokens per request. Each arm emitted the same 1,536 IDs across the cold prime and two fully cached waves, with matching usage and finish reasons. Across four measured warm waves per version with diagnostics disabled, wave wall time was 688.5–709.9 ms before the change and 570.0–608.2 ms after it. A separate diagnostic pair observed 681 full BF16 scans across 1,185 verifier rows before the change and 29 across 1,167 rows after it. Refinement kernel activity fell from 229.0 to 15.8 ms across those diagnostic waves. The TP1 eight-lane graph control matched 89 lane records. Direct BF16 checks covered sparse ties, an overflowing all-zero row, NaN, infinity and out-of-domain rows on M5, M20 and the existing ten-row route.

### Draft attention

Visibility includes the current token. KV-only repair skips attention. Eligible B200 scored draft rows use split online attention from 2,048 through 262,144 visible tokens. A geometry mismatch rejects the batch even after partial submission. Invalid combines replay affected heads in FP64. See [grouped draft reads](../../ops-sm100-attention/docs/singleton-gqa-decode.md#grouped-long-draft-reads) and [scalar thresholds, packet eligibility and scratch layout](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#draft-attention).

### Migrate old launch commands

| Earlier launch setting | Current launch |
| --- | --- |
| `--fp8-prefill exact`, `tensor-core`, `tensor-core-mtp`, or `tensor-core-mtp-target` | Remove the option from both executables. Hardware and tile eligibility select the prefill kernels. |
| `--mtp-int8-head` | Remove the option from `sglang-server`. The server reports INT8 draft head availability. |
| `SGLANG_EXPERIMENTAL_TARGET_SPLIT_GQA`, `SGLANG_EXPERIMENTAL_BULK_PREFILL`, `SGLANG_EXPERIMENTAL_VERIFY_SHARED_INT8_VOCAB` | Unset these variables. Target split attention, paired projections, and the certified vocabulary head use automatic dispatch. |
| `SGLANG_PREFILL_ATTN`, `SGLANG_EXPERIMENTAL_TMEM_PREFILL`, `SGLANG_SERIAL_PREFILL_ROWS` | Unset these variables. Prefill selects tiles and kernels from the request and device. |
| `--mtp-online-gqa` | Remove the retired switch. Eligible B200 draft waves select online attention automatically. |

`--mtp-steps 0` still selects target-only generation. `--eager` still disables
server graph replay. Record the effective configuration from `/server_info`.
Reproduce archived timings with the measured revision, command, and environment.

## Constraints and failure behavior

### Model-info targets

Both routes accept empty GETs, ignore the query, and follow [shared redirects](http-server.md#request-targets-and-redirects). A GET with a body or an unknown path returns 404. Unsupported methods return 405 with `Allow: GET` and `{"detail":"Method Not Allowed"}`. HEAD omits the body. The reader rejects malformed HTTP first. Use [readiness](http-server.md#health-and-readiness) for the decoder and [tokenization](native-tokenization.md) for tokenizer access. [Method response](../src/http.cpp#L394)<!-- prefix: "void write_m" --> · [Request line](../../http-transport/src/http.cpp#L223)<!-- prefix: "Request pars" -->

### Discovery targets and errors

The list ignores the query and returns 404 on a non-GET or nonempty body. Retrieval ignores query and framed body. The case-sensitive ID is the decoded suffix, including any trailing slash. An interior line feed prevents matching. Empty or unknown IDs return 404 with `error.message: "The model '<id>' does not exist"`, `type: "invalid_request_error"`, `param: "model"`, and `code: "model_not_found"`. Unsupported retrieval methods follow the [model-info 405 rule](#model-info-targets). [Path decoding](../../http-transport/src/http.cpp#L193)<!-- prefix: "std::string " --> · [ID lookup and errors](../src/detail/connection_controls.cpp#L98)<!-- prefix: "void retriev" --> · [Method response](../src/http.cpp#L394)<!-- prefix: "void write_m" -->

### Server-info targets

Both aliases ignore queries and framed GET bodies, return 200 even with `ready: false`, and redirect trailing slashes to the corresponding alias. Unknown paths return 404. Apply the [same 405/HEAD rule](#model-info-targets). Invalid framing fails before the handler. [Query split](../../http-transport/src/http.cpp#L237)<!-- prefix: "const auto s" --> · [Method reply](../src/http.cpp#L394)<!-- prefix: "void write_m" --> · [Worker flag](../../generation-scheduler/src/batch_service.cpp#L725)<!-- prefix: "bool BatchSe" -->

## Verification

### Model information and discovery

Run against the native server on the default loopback port.

```bash
base=http://127.0.0.1:17384
curl --fail-with-body -i "$base/model_info"
curl --fail-with-body -i "$base/get_model_info"
curl -i -X POST "$base/model_info"
curl --fail-with-body -i "$base/v1/models"
curl --fail-with-body -i "$base/v1/models/%51wen3.8-27B-FP8?test=1"
curl -i "$base/v1/models/unknown"
curl -I "$base/v1/models/Qwen3.8-27B-FP8"
```

Require the two model-info GETs to return identical HTTP 200 objects and POST to return HTTP 405 with `Allow: GET`. Compare the discovery list's only card with the encoded retrieval result, allowing different `created` values. Check the unknown ID returns HTTP 404 with `model_not_found` and HEAD returns HTTP 405 with `Allow: GET` and no body.

### Server information at idle and under load

Start a fresh release server on a reserved B200 with no other clients. The duplicate checkpoint and launch canaries exercise redaction and effective option resolution.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" INFO_TEST=env-canary \
    host ./build/bin/sglang-server --checkpoint /superseded-canary \
    --checkpoint /data0/shared/Qwen3.8-27B-FP8 --device 0 --port 17384 \
    --max-active 2 --max-num-batched-tokens 4096 --mtp-k 0 --prefix-cache-entries 0 \
    --batch-cuda-graphs --eager --sampling-defaults openai
```

Run the [copyable idle and load probes](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/native-model-info.md#server-information-at-idle-and-under-load) with Bash, `curl`, and `jq`. At idle require alias equality, effective options and paths, exactly two redacted checkpoint flags, no canaries, positive startup time, and zero running requests and tokens. Verify both aliases ignore a GET body, query, and auth header. Require the specified 405/HEAD, redirect, and 404 behavior. `/health_generate` must leave counters unchanged.

Run both concurrent 96-token requests. Require overlap and a nondecreasing token count across aliases, with a sample strictly between 0 and 192. Final state is ready, idle, and exactly 192 tokens. If overlap goes unobserved, use longer requests and adjust the total. After accounting changes, repeat with prefix reuse and MTP output, omitting `--eager` for reuse.

[Full verification appendix](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/native-model-info.md#verification)
