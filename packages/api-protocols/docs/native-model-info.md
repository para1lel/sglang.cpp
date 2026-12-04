# Native model and server information

## Responsibilities and sources of truth

The reader serves discovery and information outside the completion queue. The [startup writer](../src/protocol.cpp#L149)<!-- prefix: "std::string " --> supplies metadata, and the [scheduler snapshot](../../generation-scheduler/src/batch_service.cpp#L719)<!-- prefix: "BatchRuntime" --> supplies live state. [Implementation map](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#responsibilities-and-sources-of-truth)

## Runtime path

### Model information

`GET /model_info` and `GET /get_model_info` return identical startup JSON after decoder construction, regardless of prefix reuse.

| Field | Native value |
| --- | --- |
| `model_path`, `tokenizer_path` | Effective `--checkpoint` directory. The [tokenizer](native-tokenization.md) loads on demand. |
| `served_model_name` | `Qwen3.8-27B-FP8`. |
| `is_generation`, `has_image_understanding`, `has_audio_understanding` | `true`, `true`, `false`. [Media input](chat-serving.md) |
| `preferred_sampling_params` | JSON `null`. [Chat defaults](chat-serving.md#sampling-defaults-and-output-budget) |
| `weight_version`, `load_format` | `"default"`, `"safetensors"`. |
| `reasoning_parser`, `tool_call_parser` | Chat defaults `"qwen3"` and JSON `null`. `--reasoning-parser none` reports `null`. `--tool-call-parser qwen3_coder` reports `"qwen3_coder"`. |
| `disaggregation_mode` | String `"null"` for colocated prefill/decode. |
| `model_type`, `architectures` | `"qwen3_5"`, `["Qwen3_5ForConditionalGeneration"]`. |

Anthropic Messages and OpenAI Responses require explicit `--reasoning-parser qwen3`. [Chat Completions reasoning](chat-serving.md#qwen-reasoning-and-tool-calls)

### Model discovery

`GET /v1/models` returns `object: "list"` with one `data` card. `GET /v1/models/Qwen3.8-27B-FP8` returns that card. Fields are `id` and `root` (the served ID), `object: "model"`, `owned_by: "sglang"`, `parent: null`, integer Unix seconds `created`, and `max_model_len: 262144`. [resident admission](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission) · [token-ID alias](text-serving.md#token-id-streaming-alias)

### Server information

`GET /server_info` and deprecated `GET /get_server_info` expose startup settings and live scheduler state, regardless of prefix reuse. [Reader dispatch](../src/prefix_controls.cpp#L630)<!-- prefix: "write_json(c" -->

| Top-level field | JSON type and meaning |
| --- | --- |
| `frontend`, `version`, `supports_inline_system` | `"cpp"`, `null`, `false` (system first). |
| `host`, `port`, `device` | `"127.0.0.1"`, TCP port, process-visible CUDA ordinal. |
| `dp_size`, `tp_size`, `pp_size` | Executor topology integers, all `1` for single device. [Topology](../../generation-scheduler/tests/fixtures/single_device_batch_executor.cpp#L109)<!-- prefix: "BatchTopolog" --> |
| `model_path`, `tokenizer_path`, `served_model_name` | Effective checkpoint paths and served ID. |
| `launch_command` | Starts with `sglang-server`. Records explicit options in input order, including repeats. |
| `max_running_requests`, `max_num_batched_tokens` | Lane and per-step aggregate target token limits, default 8 and 32,768. |
| `mtp_steps`, `prefix_cache_entries` | [server draft depth](../../model-qwen/docs/mtp.md#runtime-path), default 4, and retired slot count, always 0. |
| `gpu_memory_utilization`, `prefix_gqa_pages`, `prefix_gdn_slots` | Configured values, default `0.92`, `0`, `0`. Zero selects [automatic sizing](../../sequence-cache/docs/prefix-cache.md#runtime-path). For actual capacity read `sglang_cpp:prefix_gqa_page_capacity` and `sglang_cpp:prefix_gdn_slot_capacity` at `/metrics`. [Pool configuration](../src/protocol.cpp#L287)<!-- prefix: "body += R\"(," --> · [Capacity metrics](../src/loads.cpp#L323-L324)<!-- prefix: "emit(\"sglang" --> |
| `resident_prefix_cache`, `device_memory_pools` | Reuse (default true) and per-rank objects with `device`, arena `budget_bytes`, general `capacity_bytes` and `available_bytes`, cache `cache_bytes` and `cache_available_bytes`. [Rank fields](../src/protocol.cpp#L196)<!-- prefix: "for (int ran" --> · [Memory pools](../../sequence-cache/docs/serving/request-memory.md) |
| `enable_multimodal` | Boolean for [image and video inputs](chat-serving.md#image-and-video-inputs). Vision encoder loads on demand. [Capability field](../src/protocol.cpp#L270)<!-- prefix: "body += R\"(," --> |
| `mtp_online_gqa` | Boolean, true on B200 with positive depth and capacity for two lanes. Waves check eligibility. [Metadata check](../src/protocol.cpp#L254)<!-- prefix: "body += R\"(," --> |
| `mtp_int8_head`, `certified_int8_verify_head` | Availability of the [INT8 draft head](#int8-draft-head) and [certified Tensor Core head](#certified-tensor-core-target-head). |
| `fp8_prefill`, `target_gqa` | B200 uses `"tensor-core"` and `"grouped-split"`. Else both `"exact"`. Dispatch still checks row eligibility. [Backend selection](../src/protocol.cpp#L305)<!-- prefix: "const bool t" --> · [Backend selection](../src/protocol.cpp#L308)<!-- prefix: "sglang::json" --> |
| `paired_prefill` | Boolean gate for eligible [projection groups](../../execution-cuda/docs/native-prefill-workspace.md#projection-pairs-for-mtp) with rank workspace. [Metadata check](../src/protocol.cpp#L311)<!-- prefix: "const bool p" --> |
| `mtp_seed_fc` | Server-info only. Null at K0, else [draft seed FC policy](../../model-qwen/docs/mtp.md#runtime-path). |
| `sampling_defaults` | `"model"` or `"openai"`. |
| `reasoning_parser`, `tool_call_parser` | Same as [model information](#model-information). |
| `eager`, `trace_batches`, `batch_cuda_graphs` | Execution, tracing, and [ordinary decode graph policy](../../generation-scheduler/docs/batch-graphs.md) booleans. Graphs default on for TP1/TP2, off with `--eager`. Replay is step-dependent. [Policy field](../src/protocol.cpp#L236)<!-- prefix: "body += R\"(," --> |
| `startup_time` | Object with numeric `server_e2e`, monotonic seconds through protocol initialization. |
| `internal_states` | Array with one object for the native scheduler rank. |

Positive-depth B200 Tensor Core prefill reports `mtp_seed_fc.preferred: "tma_tcgen05_bf16_fp32"`, `fallback: "wmma_bf16_fp32"`, `outside_shape_limits: "simt_bf16_fp32"`, and limits `min_prompt_tokens: 4096`, `min_rows: 64`, `max_rows: 128`. Other positive-depth configurations prefer `"simt_bf16_fp32"`. [launch eligibility](../../model-qwen/docs/mtp.md#runtime-path) · [Policy attachment](../src/protocol.cpp#L338)<!-- prefix: "return body " -->

| Field in `internal_states[0]` | JSON type and meaning |
| --- | --- |
| `dp_rank`, `world_size` | Integers `0` and `1`. |
| `effective_max_running_requests_per_dp` | Integer equal to `max_running_requests`. |
| `ready` | Boolean shared with `/ready`, false on permanent failure. |
| `num_running_reqs` | Admitted user items still in slots, excluding waiters and probes. |
| `generation_tokens_total` | Published user output IDs including MTP, independent of delivery or reuse. Excludes probes. |

The command records switches and validated numeric or enumerated operands. Every checkpoint operand becomes `'<redacted>'`. Environment, executable paths, and HTTP inputs contribute nothing. Startup spans the model timestamp (or protocol activation) through health and model-info initialization. [Argument recording](../src/protocol.cpp#L75)<!-- prefix: "Arguments pa" --> · [Model startup](../../model-qwen/src/plugin/model_runtime.cpp#L19)<!-- prefix: "const auto n" --> · [Startup measurement](../src/protocol.cpp#L370-L378)<!-- prefix: "std::chrono:" -->

Python-only settings include `kv_events`, `last_gen_throughput`, and `memory_usage`. [Pinned Python routes](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/http_server.py#L888)<!-- prefix: "@app.get(\"/g" --> · [Resolved fields](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/server_utils.py#L206)<!-- prefix: "def build_se" --> · [Scheduler measurements](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/managers/scheduler_components/internal_state.py#L75)<!-- prefix: "state[\"last_" -->

### INT8 draft head

B200 INT8 scores unconstrained draft rows. K0 skips drafting and constrained rows use BF16. Invalid INT8 retries in BF16, ties use lowest ID, and no finite winner ends drafting for the lane. On TP2, 8–16 eligible proposal rows project each 124,160-token shard once per wave, preserving scores and four-row selection. Narrow, constrained or scratch/map-ineligible waves and TP1 use ordinary projection. The isolated `f1490862` B200 check matched 13,657,600 BF16 outputs. [draft dispatch](../../model-qwen/docs/mtp.md#runtime-path) · [INT8 layouts, eligibility and fallback](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#int8-draft-head) · [Rank and wave eligibility](../../model-qwen-decoder/src/text/draft_projection.cpp#L583)<!-- prefix: "const bool w" -->

### Grouped draft projections

Complete draft depths can share normalization and projection. Sparse depths and clean declines use ordinary four-lane packets. See the [wide-round gate](../../model-qwen/docs/mtp.md#target-round), [TP2 repair](../../generation-scheduler/docs/batch-graphs.md#eight-row-tp2-draft-repair) and [projection and repair implementation](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#grouped-draft-projections).

### Certified Tensor Core target head

B200 INT8 bounds plus BF16 refinement preserve target IDs, scores and lowest-ID ties. Eligible routes include eager unscored greedy MTP singletons, M20 score retention, eager unscored M40, and complete TP2 K4 groups of 16 sharing M80 projection with two M40 certificates. K0, sampling, constraints, raw logits and scored singletons use BF16. Two-row graphs retain their graph head. The general certificate refines the greatest finite lower-bound token and retains upper-bound ties. Candidate counts of zero or above 16,384 trigger BF16 scan. [target dispatch](../../model-qwen/docs/mtp.md#target-round) · [eligibility, memory, fallback and exactness checks](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-model-info.md#certified-tensor-core-target-head)

The TP2 B200 K4 check matched 1,536 IDs, usage, and finishes. Warm waves fell from 688.5–709.9 to 570.0–608.2 ms. The diagnostic full scans fell from 681/1,185 to 29/1,167 rows. [Setup, controls and exactness evidence](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/api-protocols/docs/native-model-info.md#certified-tensor-core-target-head)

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

Both routes accept empty GETs, ignore the query, and follow [shared redirects](http-server.md#request-targets-and-redirects). A GET with a body or an unknown path returns 404. Unsupported methods return 405 with `Allow: GET` and `{"detail":"Method Not Allowed"}`. HEAD omits the body. The reader rejects malformed HTTP first. Use [readiness](http-server.md#health-and-readiness) for the decoder and [tokenization](native-tokenization.md) for tokenizer access. [Method response](../src/http.cpp#L394)<!-- prefix: "void write_m" --> · [Request line](../../http-transport/src/http.cpp#L222)<!-- prefix: "Request pars" -->

### Discovery targets and errors

The list ignores the query and returns 404 on a non-GET or nonempty body. Retrieval ignores query and framed body. The case-sensitive ID is the decoded suffix, including any trailing slash. An interior line feed prevents matching. Empty or unknown IDs return 404 with `error.message: "The model '<id>' does not exist"`, `type: "invalid_request_error"`, `param: "model"`, and `code: "model_not_found"`. Unsupported retrieval methods follow the [model-info 405 rule](#model-info-targets). [Path decoding](../../http-transport/src/http.cpp#L193)<!-- prefix: "std::string " --> · [ID lookup and errors](../src/detail/connection_controls.cpp#L98)<!-- prefix: "void retriev" --> · [Method response](../src/http.cpp#L394)<!-- prefix: "void write_m" -->

### Server-info targets

Both aliases ignore queries and framed GET bodies, return 200 even with `ready: false`, and redirect trailing slashes to the corresponding alias. Unknown paths return 404. Apply the [same 405/HEAD rule](#model-info-targets). Invalid framing fails before the handler. [Query split](../../http-transport/src/http.cpp#L236)<!-- prefix: "const auto s" --> · [Method reply](../src/http.cpp#L394)<!-- prefix: "void write_m" --> · [Worker flag](../../generation-scheduler/src/batch_service.cpp#L648)<!-- prefix: "bool BatchSe" -->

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

Require identical 200 model-info objects, matching list and decoded card except `created`, unknown ID 404 `model_not_found`, and POST/HEAD 405 with `Allow: GET` and an empty HEAD body.

### Server information at idle and under load

Start a fresh release server on a reserved B200 with no other clients. The duplicate checkpoint and launch canaries exercise redaction and effective option resolution.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" INFO_TEST=env-canary \
    host ./build/bin/sglang-server --checkpoint /superseded-canary \
    --checkpoint /data0/shared/Qwen3.8-27B-FP8 --device 0 --port 17384 \
    --max-active 2 --max-num-batched-tokens 4096 --mtp-k 0 --prefix-cache-entries 0 \
    --batch-cuda-graphs --eager --sampling-defaults openai
```

Run the [copyable idle and load probes](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/native-model-info.md#server-information-at-idle-and-under-load) with Bash, curl, and jq. Require alias equality, effective settings and paths, exactly two redactions, no canaries, positive startup time, and zero idle counters. Test ignored GET body, query and auth header, plus 405/HEAD, redirects, 404s, and unchanged counters after a health probe.

Require overlap for two 96-token requests, monotonic counts with an intermediate sample in (0, 192), and a ready, idle final count of 192. Lengthen both if overlap is missed and adjust the total. Repeat accounting checks with reuse and MTP, omitting `--eager` for reuse.

[Full verification appendix](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/native-model-info.md#verification)
