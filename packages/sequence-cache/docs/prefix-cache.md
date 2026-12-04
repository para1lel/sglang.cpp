# Native prefix cache

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Server | Configure reuse, validate salts and report usage. | [Salt](../../api-protocols/src/text_request.cpp#L703)<!-- prefix: "void set_cac" --> · [Usage](../../api-protocols/src/text_completion.cpp#L47)<!-- prefix: "void append_" --> |
| HTTP controls | Dispatch reset, metrics, flush and bounded profiling. | [Control routes](../../api-protocols/src/prefix_controls.cpp#L394)<!-- prefix: "void Connect" --> |
| Sequence cache | Key and lease immutable GPU records in separate target GQA, shifted draft KV and GDN checkpoint pools. | [Keys](../src/client/prefix_payload.cpp#L63)<!-- prefix: "PrefixCacheK" --> · [Capacity](../src/prefix_residency.cpp#L90)<!-- prefix: "PoolLimits p" --> · [Allocation](../src/prefix_residency.cpp#L284-L290)<!-- prefix: "PrefixReside" --> |

## Runtime path

Native enables resident reuse by default. `--prefix-cache-entries 0` disables it. Positive values are invalid. `--eager` independently disables [graph replay](../../generation-scheduler/docs/batch-graphs.md#runtime-path). `--prefix-gqa-pages` and `--prefix-gdn-slots` default to zero for automatic sizing. [Server information](../../api-protocols/docs/native-model-info.md#server-information)

Base GDN slots are the minimum of 128 and each rank's fit in one twelfth of its cache arena. A positive `--prefix-gdn-slots` replaces 128, uses half the arena, and disables expansion. After base GDN reservation, page capacity is the smallest per-rank fit capped at 16,384 logical pages times GPU count. A positive `--prefix-gqa-pages` replaces that cap. The fit charges local target and loaded draft storage. Each pool has the same logical capacity across ranks, with no draft pages without draft weights. Pages hold 128 rows. Automatic sizing keeps page counts and raises GDN slots to the smallest remaining rank fit minus one callback slot per lane if larger. [Sizing](../src/prefix_residency.cpp#L90)<!-- prefix: "PoolLimits p" --> · [Arena](serving/request-memory.md)

Text, chat, benchmark IDs and `/generate` accept `cache_salt` up to 256 UTF-8 bytes, default empty. Invalid salts return 400 even with reuse off. C++ uses `DecoderOptions::prefix_cache_salt`. Reuse supports greedy, sampling and text/chat finite choices. Benchmark IDs stay greedy. Positive MTP requires draft weights. [Native per-item salts](../../api-protocols/docs/native-generate.md#constraints-and-failure-behavior)

OpenAI `prompt_tokens` counts the whole prompt. `prompt_tokens_details.cached_tokens` and [native cached usage](../../api-protocols/docs/native-generate.md#json-and-sse) count coherently restored IDs, or zero on miss or disablement. Metrics report GQA-only coverage separately. Zero output prefills only for prompt scores.

### Checkpoint boundaries

Let `a` be the restored GDN endpoint or zero and `b = floor(prompt_length / 64) × 64`. Prefill visits `b` and `b − 2^k` for integers `k ≥ 10`, in ascending order above `a`. A resident text session can replace `b − 1024` with its requested position rounded down to 64. The replacement must be positive, strictly inside `(b − 1024, b)`, and covered by every rank's key. Retry a blocked endpoint if an earlier capture can free a slot. Skip unavailable checkpoints under exhaustion. [Planner](../../model-qwen-decoder/src/runtime/execution/decoder_batch_prefix.cpp#L139)<!-- prefix: "void Decoder" --> · [Reservation](../../model-qwen-decoder/src/runtime/execution/decoder_batch_prefix.cpp#L169)<!-- prefix: "void Decoder" -->

Only prefill captures GDN checkpoints, including prefill for prompt scoring. Successful decode can publish target GQA through the committed cursor. At cursor `P`, it can publish up to `P−1` valid shifted draft rows regardless of proposal depth. Stop and EOS can change the cursor. Draft row `i` pairs target state at `i` with token `i+1`. A later request replays all prompt rows after its GDN checkpoint even when resident attention pages cover them. Prefill a previously emitted ID if decode never consumed it. [Capture](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L555)<!-- prefix: "void capture" --> · [Decode publication](../../model-qwen-decoder/src/runtime/execution/decoder_batch_prefix.cpp#L337)<!-- prefix: "void Decoder" -->

### Checkpoint compatibility and resume

GQA and draft match contiguous MXFP8 spans of up to 256 rows. GDN snapshots bind exact endpoints and hold convolution history, recurrent state, and final BF16 hidden and residual rows. TP2 shards history and recurrence and keeps both score rows per rank. Resume at the deepest positive multiple-of-64 GDN endpoint within target coverage and the request restore limit. MTP endpoint `P` also needs `P−1` contiguous draft rows. Both TP2 ranks must agree on compatible coverage and endpoint. Lookup and duplicate matches can hold a checkpoint. Only committed restores refresh recency. Matched GDN metrics can exceed the restored endpoint. [Lookup](../src/prefix_residency.cpp#L323)<!-- prefix: "ResidentPref" --> · [Accounting](../src/prefix_residency.cpp#L390)<!-- prefix: "void PrefixR" -->

When automatic GDN sizing and local CUDA providers permit, the cache moves immutable checkpoints to spare general GPU storage. General allocations can reclaim those ranges. Primary and loaned checkpoints share one eviction order. Eviction releases both ranks' storage. Explicit GDN caps use the primary pool only. After request allocation, synchronize any deeper loaned restore into rank-local state before resuming. If reclaimed first, use the earlier leased checkpoint or prefill. Copy failure disables the batch. Uncertain completion quarantines storage on every rank. [Checkpoint reservation](../src/prefix_residency.cpp#L430)<!-- prefix: "PrefixSnapsh" --> · [Loan restore](../src/prefix_residency_loan.cpp#L179)<!-- prefix: "int PrefixRe" -->

`sglang_cpp:prefix_gqa_computed_tokens_total` counts regenerated target rows. Covered rows skip key normalization, rotary and append. Fully covered tiles skip K/V projection. Crossing tiles can still use packed QKV. A paired restore at `P` seeds draft row `P−1` with the first suffix ID or, on full hit, the first committed output. Full hits score restored hidden/residual rows using the new grammar and sampler. Restore and full-hit scoring consume no [target rows](../../generation-scheduler/docs/batch-graphs.md#runtime-path) and preserve peers' decode eligibility. [Tile projection](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L264)<!-- prefix: "void Chunk::" --> · [Full hit](../../model-qwen-decoder/src/decoder_batch_step.cpp#L100)<!-- prefix: "void Decoder" -->

Prompt scores cap restore at `logprob_start_len` and leave at least the last row to compute. Offset zero, including OpenAI echo, restores zero rows. Generated-only and [pointwise label scores](../../api-protocols/docs/serving/pointwise-score.md) allow full hits. [Restore limit](../../model-qwen-decoder/src/runtime/execution/decoder_batch_prefix.cpp#L37)<!-- prefix: "int maximum_" -->

### Media identity and prefill

Keys bind covered media patch identity, layout, feature row and rotary positions. External C++ features may omit identity, ending the cacheable prefix before the first such row. Cold and resumed suffixes share the [prefill planner](../../execution-cuda/docs/native-prefill-workspace.md#runtime-path). [Media keys](../src/client/prefix_payload.cpp#L101)<!-- prefix: "const auto e" --> · [Archived exact-only route and probe](https://github.com/para1lel/sglang.cpp/blob/28148cda233e5522274e258d5eb5caa9ab83e313/docs/prefix-cache.md#tensor-core-scheduling)

## Constraints and failure behavior

Active requests retain page and checkpoint leases through use. Each pool evicts its oldest unleased record. Admission can retry when all eligible victims are leased. Recompute evicted state when coverage is insufficient. [Eviction](../src/prefix_residency.cpp#L298)<!-- prefix: "bool PrefixR" --> · [Page reservation](../src/prefix_residency.cpp#L404)<!-- prefix: "PrefixPages " -->

### Native HTTP controls

With local reuse, controls return 200 on success and 400 for malformed POSTs. The [HTTP lifecycle](../../api-protocols/docs/http-server.md#http-admission-and-shutdown) also applies with reuse disabled.

| Route | Input | Result |
| --- | --- | --- |
| `POST /reset_prefix_cache` | `{}` | `{"success":true}` after idle reset, or 409 while busy. |
| `GET /metrics` | Empty body | Prometheus text with native provenance and `engine="0"`. |
| `POST /start_profile` | Exactly `profile_prefix` (string, 1–64 bytes), `max_iterations` (integer 1–64), `profiler_kwargs` (`{"with_stack":false}`). | `{"success":true,"profiler":"native-batch-steps"}`, or 409 if already open. |
| `POST /stop_profile` | `{}` | Adds `profile_prefix` and `steps`, or returns 409 if no capture is open. |

Reset excludes claimed generations and pauses queued work through response write. Reset and [flush](#cache-flush) clear records across both TP2 ranks and preserve capacities and cumulative counters. `vllm:prefix_cache_hits_total` counts coherently restored prompt IDs. `vllm:generation_tokens_total` counts published IDs. `sglang_cpp:prefix_` covers capacity, occupancy, reuse, eviction and planned, resident, published or declined checkpoints. [Reset](../../generation-scheduler/src/batch_service_cache.cpp#L38)<!-- prefix: "std::optiona" --> · [Counters](../../api-protocols/src/loads.cpp#L312)<!-- prefix: "void emit_re" -->

Profiles sample completed nonempty `advance_chunked` iterations started after open. Samples carry host `elapsed_ns`, `width`, `prefill_rows`, `decode_lanes`, `graph_slots` and `verification_graph_slots`. Masks always appear, cover only replayed logical slots, and are zero with `--eager`. Capture stays open at the cap. [Samples](../../generation-scheduler/src/batch_trace.cpp#L124)<!-- prefix: "return {elap" -->

### Cache flush

`GET /flush_cache` and `POST /flush_cache` work with reuse on or off and ignore framed bodies. Other methods return 405 with `Allow: GET, POST`. HEAD omits the body. Form-decode query fields (`+` means space) and use the last `timeout`. Timeout is nonnegative seconds, defaults to zero and accepts positive infinity. [Native reader](../../api-protocols/src/flush_cache.cpp#L89)<!-- prefix: "FlushCacheRe" --> · [Pinned upstream handler](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/http_server.py#L1060)<!-- prefix: "@app.api_rou" -->

| Condition | HTTP response |
| --- | --- |
| Idle, including with reuse off | 200, `Cache flushed.\nPlease check backend logs for more details. (When there are running or waiting requests, the operation will not be performed.)\n` |
| Busy at zero timeout | 400, `Flush cache failed.\n` |
| Still busy when a positive timeout expires | 400, `Timed out waiting for idle state.` |
| Flush queue full | 503 JSON with message `Native cache flush queue is full`. |
| Empty, malformed, negative, or NaN timeout | 400 JSON with `object="error"`, `type="Bad Request"`, `param=null`, `code=400`, and a `message` identifying `query.timeout`. |

The first three replies are plain text without `Content-Type`. Each `\n` is one line feed. Validate timeout before queueing. A dedicated FIFO worker starts timeout at claim and permits `--max-active` waiting flushes. Idle excludes queued or claimed model work, reader-side `/generate` preparation, reset, active jobs and generations. Independent CPU work can continue. While busy, check disconnect at least every 250 ms. Tokenizer, compiled tool grammars and counters persist. [Replies](../../api-protocols/src/flush_cache.cpp#L106)<!-- prefix: "void write_f" --> · [Worker](../../api-protocols/src/prefix_controls.cpp#L378)<!-- prefix: "void Connect" -->

## Verification

Use the [prefix runbook](../tests/prefix/README.md) for CPU `sequence-cache-residency-check` and HTTP checks. Use a Release server, pinned checkpoint, and reserved GPU UUIDs in rank order. Confirm reuse in `/server_info`. For prompt lengths 63, 64 and 65, require zero cold cached IDs and warm counts 0, 64 and 64. The 65-ID warm input replays its last row. Compare cold, warm and evicted continuation IDs. [Checkpoint lifecycle](../../generation-scheduler/tests/batch/README.md#checkpoint-lifecycle)

For automatic GDN retention, fill primary capacity reported by `/metrics` with distinct keys. Compare an older prompt's cached length, IDs and scores against primary restore. After reset require a cold miss. Record per-rank arena capacities. Keep autosizing for [AgentX](../../model-qwen/docs/agentx-256k.md#run-matrix). Before reducing pages, check leased occupancy through drain, coherent reuse and exact GDN retention on every rank.

### Live control regression

Check malformed controls, busy and idle reset, capped profiles, and peer graph eligibility. Require a cold miss after reset, then expected restored length and identical first scores, IDs, finish and usage after response and drain.

### Flush verification

Check both methods, reuse modes, [wire replies](#cache-flush), and `?timeout=invalid`. Successful flush preserves counters and produces miss then hit. At `--max-active ≥ 2`, keep a stream active while three FIFO flushes claim short, short and zero timeouts. Expect timeout, timeout, then busy and verify the primed hit remains. Repeat with two longer waits and drain the stream. Require both to succeed in order. Check `/health` while waiting. [CPU queue checks](../tests/prefix/README.md#cpu-reader-queue)

### Prefix continuation

Compare resumed and cold runs on identical prompt IDs. Check restored and independently computed cache rows, first-token scores, and continuation IDs.
