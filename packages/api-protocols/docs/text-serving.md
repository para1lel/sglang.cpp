# Native text completions

`POST /v1/completions` serves `Qwen3.8-27B-FP8` with text or IDs and the `benchmark` [ID-streaming alias](#token-id-streaming-alias). [Chat](chat-serving.md) · [`/generate`](native-generate.md) · [Tokenization](native-tokenization.md)

## Send a request

Follow the [server launch procedure](../../../README.md#serve-token-ids-over-http).

```bash
curl --fail-with-body http://127.0.0.1:17384/v1/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"Qwen3.8-27B-FP8","prompt":"一、北京\n二、上海\n三、","max_tokens":8}'
```

| `prompt` example | Input |
| --- | --- |
| `"Hello"` | One UTF-8 string |
| `[220, 16]` | One sequence of token IDs |
| `["Hello", "World"]` | Two UTF-8 strings |
| `[[220, 16], [220, 17]]` | Two sequences of token IDs |

Strings require 1–1,048,576 UTF-8 bytes. ID sequences must be nonempty integers in `[0, 248320)` and bypass tokenization. Each prompt plus budget fits 262,144 tokens. Batches allow 1–32 same-form prompts with shared options and at most 262,144 total output tokens. Invalid input gets 400 before admission. [0, 248320)`. IDs go directly to the decoder. Each prompt and its output budget must fit 262,144 tokens. A batch contains 1 to 32 prompts of one form and shares request options across all items. The sum of output budgets must be at most 262,144 tokens. Invalid prompts and options return HTTP 400 before decoder admission. [Prompt parsing](../src/text_request.cpp#L687)<!-- prefix: "TextCompleti" --> · [Resident memory admission](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission)

Text and chat enforce [HTTP reader](http-server.md#http-admission-and-shutdown) and reject malformed JSON, duplicate decoded keys, over 32 nested containers, and float range errors. The [token-ID alias](#token-id-streaming-alias) accepts signed-zero temperature underflow. Oversized `top_k` validates before clamping. [Numeric dispatch](../src/completions.cpp#L155)<!-- prefix: "json::Value " -->

| Field | Behavior |
| --- | --- |
| `max_tokens` | Nonnegative integer, default 16. Null is invalid. Zero yields no output for unconstrained requests. |
| `min_tokens` | [Minimum output](../../model-qwen/docs/output-penalties.md#minimum-output), default zero. |
| `n` | [Choices](serving/openai-choices.md), integer `1`–`4` for one prompt. |
| `echo`, `stream` | Booleans, default false. Echo prepends prompt text. Streaming uses SSE. |
| `stream_options` | `{"include_usage":true}` adds an SSE usage event. |
| `ignore_eos` | Boolean, default false. True disables model IDs `248044`, `248046` and explicit stop IDs. |
| `stop_token_ids` | Explicit IDs in `[0, 248320)`, validated even with `ignore_eos`. |
| `stop` | Nonempty string or array of nonempty strings. Omission, null and `[]` disable text stops. |
| `return_token_ids` | Boolean, default false. Adds `prompt_token_ids` and `token_ids` diagnostics. |
| `logprobs` | Integer `0`–`20`. Requests [token scores](serving/openai-logprobs.md#text-completions). |
| `logit_bias` | Optional [per-token offsets](serving/openai-logprobs.md#logit-bias). |
| `ebnf` | Optional string that restricts output to [one literal choice](#finite-choice-constraints). |
| `regex` | Optional [whole-output regular expression](../../model-qwen/docs/output-constraints.md#regular-expressions). |
| `response_format` | Optional [bounded JSON Schema](../../model-qwen/docs/output-constraints.md#json-schema). |
| `cache_salt` | Optional [prefix cache key](../../sequence-cache/docs/prefix-cache.md#runtime-path) component. |

Echo copies strings or decodes IDs with specials hidden, once per SSE index, including zero budget. Stops affect generated text only. Text accepts [output penalties](../../model-qwen/docs/output-penalties.md) and rejects `max_completion_tokens` and unknown options. [Request options](../src/text_request.cpp#L525)<!-- prefix: "bool is_text" -->

Text, chat and `/generate` share `tokenizer.json`. First use checks size and SHA-256. Missing, unreadable or mismatched assets cause pre-output 500 and later retry. Benchmark IDs bypass loading.

## Token-ID streaming alias

Set `model: "benchmark"` with nonempty ID-array `prompt` and nonnegative integer `max_tokens`. Set `temperature` and `seed` to `0`, `stream`, `ignore_eos` and `return_token_ids` to `true`, `stream_interval: 1`, `add_special_tokens: false`, and `stream_options: {"include_usage":true}`. Optional fields are `cache_salt` and `stop_token_ids` containing one nonnegative integer. Other fields get 400. [Alias parser](../src/completions.cpp#L30)<!-- prefix: "CompletionRe" -->

Each SSE choice has `index: 0`, one new ID in `token_ids` and null `finish_reason`. Terminal sends empty IDs and its reason. First choice carries `prompt_token_ids`, even at zero budget. Usage follows with empty `choices` and `prompt_tokens_details.cached_tokens`, then `data: [DONE]`. [Token and terminal events](../src/completions.cpp#L108)<!-- prefix: "void finish_" --> · [HTTP stream behavior](http-server.md#completion-streams)

## Serial prefill

K0 generator and `Decoder::generate` prefill serially. MTP and all HTTP generation use [batch scheduling](../../generation-scheduler/docs/batch-graphs.md#runtime-path). Device defaults to 0 (`--device` or C++ argument overrides). Serial tile caps are 1,024 B200 and 128 otherwise, including media. Tiles and tail respect prompt, step and workspace limits. On OOM or unsupported pool, retry at 128 then single rows. Other failures propagate. Tile size gates [MXFP8 flash eligibility](../../ops-sm100-attention/docs/flash-prefill.md#constraints-and-failure-behavior) · [Tile loop](../../model-qwen-decoder/src/decoder.cpp#L547)<!-- prefix: "bool Decoder" -->.

### Serial prefill verification

On reserved B200 at K0, check capacity, BF16 scores and IDs at tile boundary, ragged tail, injected large and normal scratch failures, and reuse. [native prefill runbook](../../generation-scheduler/tests/prefill/README.md)

## Request progress

Target position tracks restored/consumed rows separately from emitted IDs. The last prompt row scores the first output. Positive budgets need `prompt length + output budget - 1` logical target KV positions. [Progress state](../../model-qwen-decoder/include/sglang/decoder_internal.h#L117)<!-- prefix: "struct Reque" --> · [First score](../../model-qwen-decoder/src/decoder.cpp#L579)<!-- prefix: "if (progress" -->

Direct C++ checks `is_cancelled` before prefill. Append ID, call `on_token`, record logits. Callback false retains ID and requested logits with `cancelled`. Otherwise constraint or stop wins over length. Direct MTP calls back before committing [consumed target state](../../model-qwen/docs/mtp.md#runtime-path) · [Result update](../../model-qwen-decoder/src/decoder.cpp#L494)<!-- prefix: "bool SerialO" --> · [Finish decision](../../model-qwen-decoder/src/decoder.cpp#L348)<!-- prefix: "std::optiona" -->.

## Sampling

HTTP JSON/SSE, C++, and the generator share controls. C++ and the generator default to greedy. [HTTP validation](../src/text_request.cpp#L247)<!-- prefix: "void set_sam" --> · [C++ options](../../model-qwen/include/sglang/decoder.h#L60)<!-- prefix: "struct Decod" --> · [C++ validation](../../model-qwen-decoder/src/decoder.cpp#L83)<!-- prefix: "void validat" -->

| Field | Valid values |
| --- | --- |
| `temperature` | Finite ≥0. Below `1e-6` is greedy. |
| `top_p` | `(0, 1]`. `1` disables nucleus cutoff. |
| `top_k` | Integer `-1` (full vocabulary) or positive, clamped to 248,320. `1` is greedy. |
| `min_p` | `[0, 1]`, multiplied by maximum row weight for the minimum. |
| `seed` | Signed 64-bit integer. Omission or null leaves it unset. |

Text defaults to `temperature: 1`, `top_p: 1`, `top_k: -1`, `min_p: 0`. Null numeric controls except seed get 400. Chat uses [server defaults](chat-serving.md#sampling-defaults-and-output-budget) · [Route defaults](../src/text_request.cpp#L372)<!-- prefix: "TextRequest " -->.

CUDA orders descending with lowest-ID ties. It exponentiates temperature-scaled differences and draws from top-k, min-p and the nucleus through the first cumulative weight above `top_p` times total. Seed and zero-based output position preserve draws across slots. Omitted seed uses `std::random_device`. Greedy validates controls. Text supports [sampled MTP](../../model-qwen/docs/mtp.md#sampled-mtp) and K0 eager or [eligible graph logits](../../generation-scheduler/docs/batch-graphs.md#runtime-path).

Negative infinity masks IDs. NaN, positive infinity or no finite scores yields `DecoderSamplingError` in direct unconstrained generation or retires the batch lane with `sampling_failed`. Peers continue. [HTTP failure mapping](http-server.md#completion-streams) · [Seed resolution](../../model-qwen-decoder/src/decoder.cpp#L122)<!-- prefix: "SamplingPara" --> · [Cutoff and draw](../../model-qwen-sampling/src/decoder_sampling.cu#L268)<!-- prefix: "__global__ v" --> · [Batch dispatch](../../generation-scheduler/src/batch_service.cpp#L767)<!-- prefix: "DecoderResul" -->

The BF16 histogram uses 8 KiB/block for vocabulary ≥32,768 and preserves draws. A TP2 B200 K4 comparison matched 21,888 IDs. [Score histogram](../../model-qwen-sampling/src/decoder_sampling.cu#L159)<!-- prefix: "__global__ v" --> · [Sampled decode and operator timings, controls and evidence](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/api-protocols/docs/text-serving.md#sampling)

## Finite-choice constraints

Top-level `ebnf` accepts [one rule](../../model-qwen/docs/output-constraints.md#native-ebnf), such as `root ::= "yes" | "no"`, on text/chat. Limits are 32 nonempty UTF-8 literals with JSON escapes, 256 decoded bytes each, 2,048 total, 16,384 grammar bytes, and 4,094 ordinary plus two EOS choices per state. HTTP 400 covers malformed grammar, extra rules, concatenation, repetition, no tokenizable completion within budget, another constraint, explicit `stop_token_ids` (even `[]`), or `ignore_eos: true`. [Runnable literal request](https://github.com/para1lel/sglang.cpp/blob/acbf95b0de14108b37c37bdc3dc40daaf2db2099/docs/text-serving.md#finite-choice-constraints)

The cursor tracks split UTF-8 token bytes across nodes. [Shared selection and finish](../../model-qwen/docs/output-constraints.md#selection-and-finish) cover cap acceptance and later EOS after a shared prefix. Winner readback is four bytes. Serial `top_logits` are full vocabulary. See [constrained MTP](../../model-qwen/docs/mtp.md#constrained-mtp).

Include `sglang/decoder_constraint.h`, link `sglang_tokenizer`, and set `DecoderOptions::constraint` to tokenizer-compiled `TokenConstraint`. MTP requires draft weights and `mtp_steps` 1–4. Only model EOS stop IDs are allowed. Success yields `DecoderFinishReason::constraint`. Invalid winner throws `DecoderConstraintError` or retires the batch lane with `constraint_failed`, following sampling's HTTP error rules. [C++ validation](../../model-qwen-decoder/src/decoder.cpp#L22)<!-- prefix: "void validat" -->

## Read the response

JSON choices in prompt order contain `index`, `text` and `finish_reason`. Join interleaved SSE deltas by zero-based index. After each index terminates, optional usage has empty `choices`, then [stream end marker](http-server.md#completion-streams).

Usage counts prompt and emitted IDs. `prompt_tokens_details.cached_tokens` sums [restored prompt IDs](../../sequence-cache/docs/prefix-cache.md#runtime-path). Stop IDs count in usage and diagnostics, hide their text, and beat length. Special and unmapped IDs yield no text. Buffer partial UTF-8, replacing invalid or flushed bytes with U+FFFD. Diagnostics may have empty text or zero IDs. First diagnostic choice has prompt IDs, even at zero budget.

Text stops match generated text [before commit](native-generate.md#text-stops) even with MTP or `ignore_eos`, and conflict with constraints. Buffer partial prefixes, hide matches and suffix, release unmatched prefixes at finish. Charge through the matching token and report `stop`. Peers continue. [Response writer](../src/text_completion.cpp#L662)<!-- prefix: "bool TextRes" --> · [Stop preview](../src/text_completion.cpp#L387)<!-- prefix: "std::functio" -->

## Run with bundled libraries

Bundle Linux x86-64 Release with `libcudart.so.13`, `libstdc++.so.6`, `libgcc_s.so.1`, `libicuuc.so.78`, `libicudata.so.78`, and `libcrypto.so.3`. Copy ICU and OpenSSL from pinned Pixi. Supply glibc, NVIDIA driver and checkpoint. Use host loader to bypass build `DT_RPATH`. Server and generator must show help without LLVM/Pixi paths. [Loader procedure](https://github.com/para1lel/sglang.cpp/blob/acbf95b0de14108b37c37bdc3dc40daaf2db2099/docs/text-serving.md#run-with-bundled-libraries)

## Tokenizer assets

Match literal added tokens first, then NFC, checkpoint pretokenization, and ByteLevel BPE. No BOS, EOS or template tokens are inserted.

| Asset | Pinned source |
| --- | --- |
| `tokenizer.json` | Qwen `Qwen/Qwen3.8-27B-FP8` revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, 12,809,320 bytes, SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`. [Checkpoint authentication](../../model-qwen/docs/research/checkpoint.md#checkpoint-evidence) |
| Tokenizer license | Apache-2.0 from the pinned checkpoint. [License and asset links](../../model-qwen/docs/unicode/README.md) |
| NFC data | ICU 78.3, filtered to the Unicode 9.0 repertoire. |
| Pretokenizer properties | Unicode 16.0 general categories, `White_Space`, and contraction folds. |


## Verification

In managed Pixi build `text-tokenizer-check` with `--text-tokenizer-check=y`. Use pinned `tokenizer.json` and `packages/api-protocols/tests/text/cases.json` for Hugging Face Tokenizers 0.23.3 parity. [Commands](https://github.com/para1lel/sglang.cpp/blob/acbf95b0de14108b37c37bdc3dc40daaf2db2099/docs/text-serving.md#verification)

On reserved B200, run `python -B packages/api-protocols/tests/text/test_native_text.py --port 17384 --width 1 --tokenizer /data0/shared/Qwen3.8-27B-FP8/tokenizer.json`. Repeat widths 2 and 4 at matching `--max-active`, saving `--evidence FILE`. Check ordered JSON/SSE parity, UTF-8, all prompt forms, zero budget, stops, validation and reset/reuse. Use `--expect-tokenizer-error` with a broken tokenizer to check text 500, alias parity and recovery in-process. [streaming smoke check](../../model-qwen/docs/development.md#streaming-verification)

Run the [CUDA oracle](../tests/text/README.md#sampling) and [positive depth gates](../../model-qwen/docs/mtp.md#sampled-verification) for cutoffs, invalid rows, seeded parity, peer survival and four-byte readback.

### Scalar streaming verification

Stalled CPU loopback chat reached two packets after real `EAGAIN`. The peer finished after eight observed steps. No full-lane dispatch, seed overlap or post-reset decode. Controls covered stops, pre-SSE 503 and reuse. [HTTP scheduler](http-server.md#bounded-decode-output) · [Fixture results](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/api-protocols/docs/text-serving.md#scalar-streaming-verification)

### Finite-choice verification

Run the [fixture](../tests/text/README.md#finite-choice-constraints) · [literal request](https://github.com/para1lel/sglang.cpp/blob/acbf95b0de14108b37c37bdc3dc40daaf2db2099/docs/text-serving.md#finite-choice-constraints) for JSON/SSE literal, finish and committed-ID parity. Reject malformed syntax, budget and stop conflicts. Check eager/replay byte and score parity, mixed K0, peer survival, reuse, dispatch and [scratch](../../generation-scheduler/docs/batch-graphs.md#constraints-and-failure-behavior) · [positive depth checks](../../model-qwen/docs/mtp.md#constrained-verification).
