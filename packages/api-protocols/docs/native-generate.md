# Native generation

## Responsibilities and sources of truth

See [HTTP queue admission](http-server.md#http-admission-and-shutdown), [request preparation](../src/text_request.cpp#L846)<!-- prefix: "std::vector<" --> and the [native completion worker](../src/native_generate.cpp#L360)<!-- prefix: "void complet" -->. [Implementation map](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/native-generate.md#responsibilities-and-sources-of-truth)

## Runtime path

[Launch the server](../../../README.md#serve-token-ids-over-http). `POST /generate` and `PUT /generate` share fields, admission, and JSON/SSE responses. For history, use [chat](chat-serving.md) or [native sessions](../../generation-scheduler/docs/serving/native-sessions.md). [Native route matcher](../src/http.cpp#L325)<!-- prefix: "GenerateRout" --> · [Pinned Python methods](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/http_server.py#L963)<!-- prefix: "@app.api_rou" -->

Send a text prompt for a JSON response.

```bash
curl --fail-with-body http://127.0.0.1:17384/generate \
  -H 'Content-Type: application/json' \
  --data-binary '{"text":"The capital of France is","sampling_params":{"max_new_tokens":8,"temperature":0}}'
```

For SSE, set `stream: true` and use `curl -N`. [Copyable batch JSON and SSE examples](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/native-generate.md#runtime-path)

The worker validates and encodes all items before admission. Multi-item batches submit in order from lane zero up to `--max-active`. A lone item can use [score-backed attention](../../ops-sm100-attention/docs/singleton-gqa-decode.md). [shared scheduler](http-server.md#http-admission-and-shutdown) · [Lane selection](../../generation-scheduler/src/batch_service.cpp#L457)<!-- prefix: "void BatchSe" -->

### Parallel sampling

Per-prompt sampling objects must agree on `n`. The worker prepares each prompt once and submits its samples together. Samples share options, salt and any explicit seed. Otherwise lanes seed independently. State, output and cancellation are per sample. Results are prompt-major, with SSE `index = prompt_position * n + sample_position`. Every sample gets a fresh `meta_info.id` UUID even with `rid`. Use observed IDs for [named aborts](../../generation-scheduler/docs/native-abort.md#runtime-path).

### JSON and SSE

JSON 200 returns an object for scalar `n: 1` and an ordered array otherwise. Chunked SSE 200 can interleave items. Scalar `n: 1` omits `index`. [SSE admission](http-server.md#completion-streams) · [Indexed result](../src/native_generate.cpp#L236)<!-- prefix: "std::string " --> · [Batch admission and polling](../../generation-scheduler/src/batch_service.cpp#L579)<!-- prefix: "bool BatchSe" -->

| Field | Meaning |
| --- | --- |
| `index` | Expanded position on indexed events. |
| `text`, `output_ids` | Cumulative text and generated IDs. Text can stay fixed while IDs grow. |
| `meta_info.id` | Stable supplied or generated item ID. |
| `meta_info.prompt_tokens`, `meta_info.completion_tokens` | Prompt length and output ID count. |
| `meta_info.finish_reason` | Null until terminal `length`, `stop`, or [abort](../../generation-scheduler/docs/native-abort.md#runtime-path). |
| `meta_info.cached_tokens` | [Restored prompt IDs](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume), on indexed events and finals. |

Replace text and IDs on each event. Cumulative frames can use quadratic bytes. Each item has one terminal. Budget finish is `{"type":"length","length":N}`, including zero. An ID stop returns `{"type":"stop","matched":ID}`, counts that ID, and hides its text by default. The writer runs outside the scheduler mutex. [end marker, keepalive and TTFT rules](http-server.md#completion-streams) · [Batch result delivery](../../generation-scheduler/src/batch_service.cpp#L535)<!-- prefix: "bool BatchSe" -->

### Text stops

Match generated pieces including specials before commit, even with `ignore_eos` or `skip_special_tokens`. At each step, choose the first configured stop with a match, then its first occurrence, which can start earlier. Text stops supersede ID stops and length. Commit through the matching ID, retaining its usage and score. Peers continue. [Match order](../src/detail/text_stop.cpp#L139)<!-- prefix: "int TokenTex" --> · [Checkpoint coverage](../../sequence-cache/docs/prefix-cache.md#checkpoint-boundaries) · [Commit cutoff](../src/detail/text_stop.cpp#L149)<!-- prefix: "const auto* " -->

The finish is `{"type":"stop","matched":"…"}`. Trim at the first rendered match, or retain it with `no_stop_trim: true`. If hidden specials removed the match, keep visible text through the matching token. `skip_special_tokens: false` exposes specials. `no_stop_trim: true` also retains visible ID-stop text. Buffer partial UTF-8 and stop prefixes so text never retracts. Flush invalid or incomplete UTF-8 as U+FFFD and release unmatched prefixes at finish. [UTF-8 assembly](../../../core/src/utf8.cpp#L91)<!-- prefix: "std::string " --> · [UTF-8 flush](../../../core/src/utf8.cpp#L124)<!-- prefix: "std::string " -->

Unscored, unconstrained scalar `n: 1` without text stops uses per-token callbacks. Indexed requests, scores, constraints and text stops use steps, which can emit multiple MTP IDs. [output buffering and K0 exceptions](http-server.md#bounded-decode-output) · [Dispatch](../src/native_generate.cpp#L377)<!-- prefix: "if (!input.i" -->

### Token logprobs

Scoring requires unconstrained greedy decoding, for example `sampling_params.temperature: 0`. Batches can mix scored and unscored items. [server MTP policy](../../model-qwen/docs/mtp.md#runtime-path) · [Validation](../src/text_request.cpp#L810)<!-- prefix: "void generat" -->

| Top-level field | Accepted values |
| --- | --- |
| `return_logprob` | Boolean, with omission or null using `false`. |
| `logprob_start_len` | `-1` or null for output only. `0` through prompt length for input scores from that offset. Ignored if `return_logprob` is false. |
| `top_logprobs_num` | Integer `0`–`20`, with omission or null using `0`. |
| `return_text_in_logprobs` | Request-wide boolean, with omission or null using `false`. |
| `token_ids_logprob` | Null or omission. |

The first three fields accept broadcast scalars or arrays per prompt at `n: 1`. With `n > 1`, use scalars. Under `meta_info`, `output_token_logprobs` contains `[logprob, token_id, text]` triples plus a sibling `output_token_logprobs_length`. Text is null unless requested, then pieces decode independently with specials and UTF-8 replacement. `input_token_logprobs` starts at the requested offset with a null first score and is empty at prompt length. A positive top count adds `input_top_logprobs` and `output_top_logprobs`, with null at the first input position and ascending IDs on ties. SSE repeats input and accumulates output. Zero budget can return input scores but no output scores. Abort before scoring leaves arrays empty. Unscored items omit score fields. [Serialization](../src/native_generate.cpp#L89)<!-- prefix: "void append_" --> · [Frame](../src/native_generate.cpp#L186)<!-- prefix: "if ((result " -->

Input scores use raw target logits and can restore a [matching checkpoint](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume) through the offset. Output uses FP32 log-softmax outside replay over BF16 logits or FP32 scores after penalties or bias. [Readback](../../model-qwen-sampling/src/decoder_logprobs.cu#L212)<!-- prefix: "cudaError_t " -->

## Constraints and failure behavior

Send one object under [shared JSON validation](text-serving.md#send-a-request). Missing length gets 411. Missing or unsupported media type gets 415. [HTTP/1.1 framing and input limits](http-server.md#request-targets-and-redirects)

| Request field | Accepted values |
| --- | --- |
| `text` | Nonempty UTF-8 string or array of them, at most 1,048,576 bytes each. |
| `input_ids` | Nonempty ID array or array of such arrays. Integers in `[0, 248320)`. |
| `stream` | Boolean. Omission or null uses `false`. |
| `rid` | String or one per indexed prompt. Omission or null generates IDs. [Abort and reuse](../../generation-scheduler/docs/native-abort.md) |
| `sampling_params` | Object or one per indexed prompt. Omission or null uses defaults. |
| `cache_salt` | String or one per indexed prompt, up to 256 UTF-8 bytes each. Omission or null uses empty. [Prefix reuse](../../sequence-cache/docs/prefix-cache.md#runtime-path) |

Send one non-null prompt field. Each array uses one prompt form. Parameter arrays match original prompt count. A prompt array or `n > 1` is indexed. After expansion, the request allows at most 32 items and 262,144 output tokens. [Batch form](../src/native_generate.cpp#L831)<!-- prefix: "(list != nul" --> · [Parameter arrays](../src/native_generate.cpp#L860)<!-- prefix: "const json::" --> · [Batch budget](../src/text_request.cpp#L867)<!-- prefix: "int remainin" -->

| Sampling field | Accepted values and default |
| --- | --- |
| `max_new_tokens` | Nonnegative integer, default 128. Null is invalid. Prompt plus budget must fit 262,144. |
| `min_new_tokens` | [Minimum output](../../model-qwen/docs/output-penalties.md#minimum-output), default zero. |
| `temperature`, `top_p`, `top_k`, `min_p` | [Sampling limits](text-serving.md#sampling). Defaults `1`, `1`, `-1`, `0`. |
| `sampling_seed` | Signed 64-bit integer, unset by default. |
| `frequency_penalty`, `presence_penalty`, `repetition_penalty` | [Output penalties](../../model-qwen/docs/output-penalties.md), defaults zero, zero, one. |
| `logit_bias` | [Per-token offsets](serving/openai-logprobs.md#logit-bias), per item. |
| `n` | Integer `1`–`32`, default `1`. |
| `ignore_eos` | Boolean, default `false`. True disables model and explicit stop IDs. |
| `stop_token_ids` | Up to 248,320 integer IDs in `[0, 248320)`. Omission uses model IDs `248044` and `248046` unless disabled. |
| `stop` | UTF-8 string or up to 32 UTF-8 strings. Omission, null or `[]` disables matching. `""` is a valid pattern. |
| `no_stop_trim`, `skip_special_tokens` | Per-item booleans, defaults `false`, `true`. [Matching](#text-stops) |
| `regex` | Optional [whole-output regular expression](../../model-qwen/docs/output-constraints.md#native-generate). |
| `json_schema` | Optional [JSON-encoded schema string](../../model-qwen/docs/output-constraints.md#native-json-schema). |
| `ebnf` | Optional [finite-choice grammar string](../../model-qwen/docs/output-constraints.md#native-ebnf). |

Null selects sampling defaults except for `max_new_tokens`. Explicit stop IDs are always validated. A selected empty stop retains the first generated ID with empty text. Zero budget reports `length`. Nested stop lists and non-string elements return 400. Compatibility fields accept `return_routed_experts: false` or null and `lora_path: null`. Unknown fields, including `model`, `messages`, and top-level sampling options, return 400. [Stop parser](../src/text_request.cpp#L104)<!-- prefix: "std::vector<" --> · [Batch options](../src/text_request.cpp#L846)<!-- prefix: "std::vector<" -->

Pre-header failure replaces the result with JSON `error.message`. Tokenizer failure returns 500. Post-header failure attempts one unindexed error with `message: "Native decoder failed"`, `type: "server_error"`, `code: 500`, and `retryable: false` inside `error`. Sent events remain visible. Failure or disconnect cancels owned jobs through retirement and drops unsubmitted items. Acknowledged checkpoints can survive. [shared status and SSE rules](http-server.md#completion-streams) · [reset exclusion](../../sequence-cache/docs/prefix-cache.md#native-http-controls) · [Batch cancellation](../../generation-scheduler/src/batch_service.cpp#L438)<!-- prefix: "void BatchSe" --> · [SSE error writer](../src/native_generate.cpp#L386)<!-- prefix: "completion_f" -->

The decoded path ignores queries. `/generate/` redirects under the [shared redirect rules](http-server.md#request-targets-and-redirects). Unsupported canonical methods get 405, `Allow: POST, PUT`, and `{"detail":"Method Not Allowed"}`. HEAD omits the body. [Native route matcher](../src/http.cpp#L325)<!-- prefix: "GenerateRout" --> · [Method response](../src/http.cpp#L394)<!-- prefix: "void write_m" -->

Cancel queued or active work via disconnect or [`POST /abort_request`](../../generation-scheduler/docs/native-abort.md) from a second connection.

## Verification

On a reserved B200, check POST and PUT JSON/SSE at widths 1 and 2. Verify indexed/scalar shape, stable IDs, cumulative output, usage, finishes, one terminal per item and one successful `[DONE]`. Include zero budget, first-ID stop, malformed JSON, both prompt fields, bad array length, invalid later items, PUT 411/415 and HEAD 405. Apply the [stream end and failure checks](http-server.md#verification).

Compare K0 and positive MTP scores for top zero/three, token text settings, offsets, mixed lanes, zero budget and stops. Reject invalid offsets, requested-ID scoring and active sampling. In managed Pixi on the reserved B200, run the full-vocabulary oracle and GPU-resident checkpoint check.

```bash
checkpoint=/data0/shared/Qwen3.8-27B-FP8
xmake f -P . -o build -p linux -a x86_64 -m release --generated-logprobs-check=y
xmake build -P . generated-logprobs-check
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
    ./build/bin/generated-logprobs-check "$checkpoint"
```

Build the [CPU fixture](../tests/text/README.md#native-generate-on-cpu), then run both suites in the same environment from the repository root. Require zero exit status for all three checks.

```bash
out="$PWD/artifacts/native-generate-cpu"
checkpoint=/data0/shared/Qwen3.8-27B-FP8
CUDA_VISIBLE_DEVICES='' /data1/shared/dongwu.chen/.pixi/envs/default/bin/python -B \
    packages/api-protocols/tests/text/test_native_generated_logprobs_cpu.py \
    --binary "$out/server" --checkpoint "$checkpoint" --output "$out/logprob-evidence"
CUDA_VISIBLE_DEVICES='' python3 -B packages/api-protocols/tests/text/test_native_text_stops_cpu.py \
    --binary "$out/server" --checkpoint "$checkpoint" --output "$out/text-stop-evidence"
```

CPU checks cover score text, mixed opt-in, abort, greedy `top_k: 1` at positive temperature, UTF-8 and stop boundaries, reversed and partial matches, speculative cutoff and usage, indexed/broadcast stops with `ignore_eos`, nested-list rejection and lane reuse. After output, require one SSE error and closure without `[DONE]`. On disconnect, require cancellation, retirement and reuse with an unsubmitted item. [transport admission and errors](http-server.md#verification)

[Full verification appendix](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/native-generate.md#verification)
