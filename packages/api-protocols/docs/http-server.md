# Model-serving HTTP protocols

`api-protocols` serves model routes using `model-qwen`, `api-tokenization`, and `generation-scheduler`. `http-transport` owns the loopback listener. [Qwen launch](../../model-qwen/docs/serving.md) · [HTTP framing](../../http-transport/docs/http-server.md#request-targets-and-framing)

## Request targets and redirects

The host splits and percent-decodes targets. Qwen fixed routes are case-sensitive and accept one final decoded LF. Framing uses the same path. [Host framing](../../http-transport/docs/http-server.md#request-targets-and-framing) · [Route matching](../src/http.cpp#L321)<!-- prefix: "std::string_" -->

Exact matches precede redirects. A slash variant of an enabled route returns empty 307. Server-info aliases redirect with their callback installed. Reset and profile require prefix reuse. DeepSeek DEP serves `/metrics` with reuse off. `/v1/models/` retrieves the empty ID and `/v1/models/name/` retrieves `name/`. [Dispatch](../src/prefix_controls.cpp#L394)<!-- prefix: "void Connect" --> · [Enabled routes](../src/prefix_controls.cpp#L508)<!-- prefix: "NativeRoute " -->

`Location` uses HTTP, the decoded path without the trailing slash, and the original nonempty query with URL quoting. Invalid authority falls back to loopback and the available non-80 local port. Text completions POST and both `/generate` methods require `Content-Length` and parameter-free `application/json` (case-insensitive). [Authority](../src/http.cpp#L426)<!-- prefix: "static std::" --> · [Location](../src/http.cpp#L457)<!-- prefix: "void write_r" -->

[Ollama](serving/ollama.md) covers discovery and generation. Other routes include [Cache flush](../../sequence-cache/docs/prefix-cache.md#cache-flush) · [Anthropic Messages](serving/anthropic-messages.md) · [token counting](native-tokenization.md#count-anthropic-prompt-tokens) · [OpenAI Responses](serving/openai-responses.md) · [Decisions and System One](serving/decisions.md) · [`/v1/loads`](../../generation-scheduler/docs/serving/loads.md).

## Health and readiness

Health checks use empty GETs outside the completion queue.

| Route | Response |
| --- | --- |
| `/health` | 200 with `max_active` and `max_num_batched_tokens`, even after permanent decoder failure. |
| `/ready` | 200 for a healthy active Qwen service. Permanent decoder failure gives 503, `reason: "worker_failed"`, and new completions get 500. [Host readiness](../../http-transport/docs/http-server.md#readiness) |
| `/health_generate` | Empty 200 on progress. Empty 503 on overflow, fault, timeout, permanent failure or shutdown. Both use `Connection: close`. Timeout leaves readiness unchanged. |

Defaults are eight active requests per participating GPU and 32,768 tokens per step. Set `--max-active` (1–32) and `--max-num-batched-tokens` (1–32,768). [Health response](../src/protocol.cpp#L149)<!-- prefix: "std::string " --> · [Readiness response](../src/http.cpp#L503)<!-- prefix: "void write_r" --> · [Worker flag](../../generation-scheduler/src/batch_service.cpp#L648)<!-- prefix: "bool BatchSe" --> · [Reply](../src/http.cpp#L512)<!-- prefix: "void write_g" -->

### Generation probe lifecycle

The reader starts a 20-second monotonic deadline at dispatch, including FIFO time. The queue allows `--max-active` waiters plus one claimed probe and prunes disconnected waiters before admitting. The worker holds its receipt through the write attempt. [Deadline](../src/prefix_controls.cpp#L30)<!-- prefix: "constexpr au" --> · [Health admission](../src/prefix_controls.cpp#L839)<!-- prefix: "void Connect" -->

A successful token publication between start and deadline satisfies the probe, independent of socket delivery. Otherwise the scheduler registers one waiter. While all lanes are idle and no reset is pending, it can install a first-lane job with `[0]` and one greedy token at K0. It cancels the job when removing the waiter and retains the lane until retirement. An installed probe makes reset return 409. User counters exclude probe requests and tokens. Lower-level cache and step traces can include them. [Waiter and timestamp](../../generation-scheduler/src/batch_service.cpp#L652)<!-- prefix: "bool BatchSe" --> · [Token publication](../../generation-scheduler/src/batch_service.cpp#L262)<!-- prefix: "void BatchSe" --> · [Idle eligibility](../../generation-scheduler/src/batch_service.cpp#L95)<!-- prefix: "bool BatchSe" --> · [Job creation](../../generation-scheduler/src/batch_service.cpp#L498)<!-- prefix: "auto job = s" -->

### Request, failure, and shutdown behavior

A parsed GET with nonempty body gets JSON 404. Other methods get JSON 405 with `Allow: GET`. HEAD omits the body. They bypass the probe queue. [Input checks](../src/prefix_controls.cpp#L839)<!-- prefix: "void Connect" --> · [Method response](../src/http.cpp#L467)<!-- prefix: "void write_g" -->

Progress wakes the health worker. It checks disconnects up to every 10 ms. Shutdown exits the wait, drains queued probes with empty 503 write attempts, and joins workers. Reads and writes have separate I/O deadlines. [Wait loop](../../generation-scheduler/src/batch_service.cpp#L673)<!-- prefix: "while (!stat" --> · [Queue stop](../src/prefix_controls.cpp#L874)<!-- prefix: "void Connect" -->

### Differences from pinned SGLang

Pinned SGLang waits for detokenizer or scheduler responses, with configurable wall-clock `SGLANG_HEALTH_CHECK_TIMEOUT` (default 20 seconds) and a diagnostic bypass. [Pinned health route and timeout comparison](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/http-server.md#differences-from-pinned-sglang)

## Model discovery

The reader serves [Model discovery](native-model-info.md#model-discovery) and [Server information](native-model-info.md#server-information) outside the completion queue regardless of prefix reuse. Use [`POST /separate_reasoning`](serving/separate-reasoning.md) for supplied reasoning text.

## HTTP admission and shutdown

With `A = --max-active`, the host accepts `A+1` incomplete requests. [Connection limits](../../http-transport/docs/http-server.md#request-targets-and-framing)

Generation (including Anthropic, Responses and Decisions) and [pointwise scoring](serving/pointwise-score.md) share `A` workers plus `A` waiting slots (`2A` total including reservations for idle workers). Reset pauses dispatch and limits the queue to `A`. Full queues return 503 and prune disconnected waiters before admission. The reader prepares `/generate` and reserves IDs before the next abort, outside the queue lock and after capacity check. Flush waits for preparation. Each claim lasts until socket closure. Multi-item batches rotate behind waiters. Single items wait for their owning lane. Failed writes and resets cancel through retirement. [Model queue](../src/prefix_controls.cpp#L682)<!-- prefix: "const int id" --> · [Row grants](../../generation-scheduler/docs/batch-graphs.md#runtime-path)

[Tokenization](native-tokenization.md) and standalone count and parser routes share a CPU FIFO with `A` waiters and one worker. It prunes disconnects, returns protocol-specific 503s, survives decoder failure, and permits reset. Chat endpoints are `POST /v1/chat/completions` and Ollama's default `POST /api/chat`. [CPU worker](../src/prefix_controls.cpp#L784)<!-- prefix: "void Connect" --> · [Ollama route overrides](serving/ollama.md)

Flush has one worker and `A` waiting slots, prunes disconnects, returns 503 when full, and checks the claimed socket every 250 ms while busy. [Flush options](../../sequence-cache/docs/prefix-cache.md#cache-flush) · [Flush worker](../src/prefix_controls.cpp#L348)<!-- prefix: "FlushCacheRe" -->

If uncached work fills the step cap, an empty slot can refresh its snapshot once without waiting, using the smaller row and lane caps. Lock contention, shutdown, reset or resident retry skips refresh. Oldest resident-capacity retry goes first while admitted lanes advance. `/metrics` reports `sglang_cpp:resident_admission_retries_total`, `sglang_cpp:admission_waiting_for_capacity`, and `sglang_cpp:mailbox_grace_timeouts_total`. [Queue admission](../src/prefix_controls.cpp#L617)<!-- prefix: "void Connect" -->

[`POST /abort_request`](../../generation-scheduler/docs/native-abort.md) bypasses the completion queue and shares reader capacity, replacement and deadlines. A CPU worker can remove a fully aborted waiter and reply without a generation slot. Partially aborted batches stay queued. [Control route](../src/prefix_controls.cpp#L407)<!-- prefix: "if (abort_ &" --> · [Abort worker](../src/prefix_controls.cpp#L808)<!-- prefix: "void Connect" -->

Updates drain admitted receipts before stopping affected packages. Protocol and scheduler shutdown join their workers. [Service drain](../../../docs/plugins.md#load-drain-and-update) · [Request memory](../../sequence-cache/docs/serving/request-memory.md)

## Completion streams

Benchmark, text, chat, and `/generate` open SSE 200 after admission, before the first token or successful terminal. Batches need one admission and no observed item error. Fully aborted `/generate` can stream without admission. Success and abort end with one `[DONE]`. Nonstreaming returns JSON.

Pre-header errors return JSON `error.message`. Invalid requests and duplicate live IDs get 400, oversized bodies or headers 413/431, [decoder capacity failures](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission) 413/503, overload 503, and unexpected failures 500. After headers, keep 200, attempt one SSE error, and close without `[DONE]`.

After 15 seconds without a successful header, data or comment write, send `:\n\n` if polling permits. The batch shares one timer and buffered output does not reset it. Single polling yields to pending error or finish. Batch polls before reading results. Failed writes cancel. [TTFT](../../model-qwen/docs/performance.md#streaming-diagnostics) measures each first output ID, excluding zero-output items. [Single-request callback order](../../generation-scheduler/src/batch_service.cpp#L399)<!-- prefix: "const bool a" --> · [Batch callback order](../../generation-scheduler/src/batch_service.cpp#L579)<!-- prefix: "bool BatchSe" --> · [JSON error mapping](../src/prefix_controls.cpp#L64)<!-- prefix: "template <ty" -->

## Decode scheduling

Blocked or cancelled batches keep one poll interval of refill priority. Peers can then claim lanes while the ticket stays valid. Outside the mutex, ordinary readiness waits for mailbox acknowledgement with 1 ms grace. Timeout stops delaying peers until acknowledgement. Recheck at dispatch. Later acknowledgements can form a separate step. [Graph eligibility](../../generation-scheduler/docs/batch-graphs.md#runtime-path) · [Mailbox](../../generation-scheduler/include/sglang/server/detail/output_mailbox.h#L10)<!-- prefix: "struct Outpu" --> · [Early dispatch conditions](../../generation-scheduler/src/batch_state.cpp#L151)<!-- prefix: "bool BatchSe" -->

### Bounded decode output

`DecoderCallbacks::buffer_decode_output` defaults to false. Benchmark and eligible scalar `/generate` SSE opt in. OpenAI text/chat opt in only for positive MTP with one prompt and choice, no media or text stops. Nonstreaming, indexed and K0 OpenAI, Responses, Anthropic and Ollama use ordinary readiness. [Scalar route](../src/text_completion.cpp#L917)<!-- prefix: "void complet" --> · [OpenAI opt-in](../src/text_completion.cpp#L838)<!-- prefix: "callbacks.bu" --> · [Native delivery modes](native-generate.md#text-stops)

Positive MTP buffering needs a per-token writer and sampled or greedy text without media, constraints, eager, scores, top logits or [target-only options](../../model-qwen/docs/mtp.md#sampled-mtp). After header and whole first-packet acknowledgement, overlap decode and writing. At most two whole packets count, including in-flight delivery. Full lanes cannot decode. Accept all IDs to release a packet. Drain deliverable output before stop, length or scalar error. [Packet acknowledgement](../../generation-scheduler/src/batch_service.cpp#L412)<!-- prefix: "if (job.has_" --> · [Scalar streaming verification](text-serving.md#scalar-streaming-verification)

K0 can buffer unindexed native steps with CUDA graphs, greedy prompts of at least 32,768 IDs, and first-output acknowledgement on all live jobs. At 16–31 eligible lanes, all need room to end grace early. At 32 lanes, 25 suffice. After grace any eligible lane with room can advance. Cancelled, aborted or ineligible jobs prevent buffered dispatch. Ordinary readiness requires an empty mailbox.

If native abort wins a fault, its acknowledged eligible positive-MTP lane still owned by the worker yields [abort result](../../generation-scheduler/docs/native-abort.md#runtime-path). Peers get the error. Permanent faults make the worker unhealthy. [Eligibility](../../generation-scheduler/src/batch_state.cpp#L141)<!-- prefix: "bool Job::ca" --> · [FIFO delivery](../../generation-scheduler/src/batch_service.cpp#L412)<!-- prefix: "if (job.has_" --> · [Cohort guards](../../generation-scheduler/src/batch_state.cpp#L151)<!-- prefix: "bool BatchSe" --> · [Fault handling](../../generation-scheduler/src/batch_service.cpp#L70)<!-- prefix: "void BatchSe" -->

## Verification

Run the [CPU reader and queue check](../../http-transport/tests/reader_queue/run.sh#L1)<!-- prefix: "#!/usr/bin/e" --> with reuse off and on. Verify framing, capacity, deadlines, replacement, cancellation, shutdown, health during load and held reset acknowledgement, and 409 while a worker is claimed. The [CPU placement probe](../../generation-scheduler/tests/batch/run_indexed_admission.sh#L1)<!-- prefix: "#!/usr/bin/e" --> checks indexed singleton lane affinity. Run from the repository root in managed Linux Pixi with `artifacts/`. Grace needs GNU linker wrapping and libstdc++.

```bash
bash packages/generation-scheduler/tests/batch/run_service_mtp.sh "$PWD" "$PWD/artifacts/service-mtp-check"
bash packages/generation-scheduler/tests/batch/run_service_decode_grace.sh "$PWD" "$PWD/artifacts/service-decode-grace-check"
bash packages/generation-scheduler/tests/batch/run_service_mtp_mailbox.sh "$PWD" "$PWD/artifacts/service-mtp-mailbox"
```

Require one admission before tokens, grace at 24 acknowledgements despite spurious wake, dispatch at 25, then seven separately. Check ordered IDs and length, reset rejection then success, late arrivals, blocked writes, trace order, phase-dependent abort, and faults with peer survival as applicable. At widths 7–9 mix sampled and greedy with one blocked writer. During resident retry, check older work resolves before younger allocation.

Run `curl -i --max-time 30 http://127.0.0.1:17384/health_generate`. Check empty 200 at idle and on busy token progress without synthetic admission. Check 503 on timeout, overflow and shutdown, plus concurrent responsiveness, disconnect reuse and permanent failure responses.

On reserved B200, run [streaming](../../model-qwen/docs/development.md#streaming-verification) · [traced prefill reset](../../generation-scheduler/tests/prefill/README.md). Check headers before tokens, reset after one traced chunk, retired request bytes zero, replacement success, and [15-second comment, TTFT, and pre/post-header failure rules](#completion-streams) with buffering on/off and a pre-token fault.

[Full verification appendix](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/http-server.md#verification)
