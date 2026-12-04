# Native chat completions

Send `POST /v1/chat/completions` with `model: "Qwen3.8-27B-FP8"` and a nonempty `messages` array. Follow the [server launch procedure](../../../README.md#serve-token-ids-over-http).

```bash
curl --fail-with-body -N http://127.0.0.1:17384/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"Qwen3.8-27B-FP8","messages":[{"role":"user","content":"What is the capital of Japan?"}],"stream":true,"stream_options":{"include_usage":true}}'
```

## Responsibilities and sources of truth

[request parser](../src/text_request.cpp#L902)<!-- prefix: "TextRequest " --> · [Qwen template](../../model-qwen/apps/server/qwen/qwen_chat_template.cpp#L657)<!-- prefix: "std::string " --> · [serving profile](../src/detail/model_client.cpp#L51)<!-- prefix: "const Sglang" --> · [Implementation map](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/chat-serving.md#responsibilities-and-sources-of-truth) describe validation, rendering and parser selection. The shared writer owns UTF-8 state.

## Runtime path

Chat shares [text validation and tokenization](text-serving.md#send-a-request) and decoder groups. CPU media preparation expands IDs before submission. Cancelled and zero-budget requests skip vision encoding. [multimodal decoder](../../model-qwen-decoder/docs/multimodal-decoder.md)

### Read JSON and SSE

JSON `object: "chat.completion"` has one top-level `chatcmpl-` ID and assistant messages in `choices`. SSE `object: "chat.completion.chunk"` has one ID per index. Both include `model` and Unix seconds `created`. SSE starts each index with `delta.role: "assistant"` and null finish. Join `delta.content` by index. Terminals have `delta: {}`. JSON always includes usage. Media counts expanded prompt IDs. [shared stop, usage, and end marker rules](text-serving.md#read-the-response)

With `return_token_ids: true`, committed `token_ids` appear once, including empty text. UTF-8 flush can carry text with zero IDs. Text `prompt_token_ids` appear in the JSON choice or first diagnostic SSE choice after role. Media puts expanded IDs in top-level JSON or the initial assistant chunk.

### Qwen reasoning and tool calls

The Qwen3 reasoning parser defaults on for unconstrained text without advertised tools. Explicit `--reasoning-parser qwen3` enables it with tools. `none` disables it. `--tool-call-parser qwen3_coder` enables tool parsing. Media or output constraints keep raw text in `content`, as does disabling separation. With logprobs, omission of `separate_reasoning` keeps raw output. [`POST /parse_function_call`](serving/parse-function-call.md) parses supplied text.

Eligible requests default `separate_reasoning` and `stream_reasoning` to true. Separation emits `reasoning_content`, including an empty field or delta when reasoning closes immediately. Reasoning starts with an open prompt `<think>`, and ends at `</think>` or `<tool_call>` with active tool parsing and advertised tools. `stream_reasoning: false` buffers until closure or finish.

With tool parsing, complete advertised calls become `tool_calls`. Invalid wrappers and prose stay in content. Parsing can recover at later wrappers. Call-shaped strings stay arguments. JSON uses `message.reasoning_content` and `message.tool_calls` and sets empty content to null with calls. SSE joins reasoning deltas and groups tool deltas by index. The first supplies ID, function type/name and empty arguments. Append the next arguments delta and parse the JSON object string. Text stops match before parsing. A stop with a complete call reports `tool_calls`. A budget cut reports `length` and can leave incomplete arguments. [Tool frame scanner](../../model-qwen/apps/server/qwen/qwen_chat_output.cpp#L683)<!-- prefix: "std::size_t " --> · [reasoning and weather requests](https://github.com/para1lel/sglang.cpp/blob/acbf95b0de14108b37c37bdc3dc40daaf2db2099/docs/chat-serving.md#qwen-reasoning-and-tool-calls)

### Replay assistant history

Replay the complete assistant message, preserving reasoning, content, calls, whitespace and empty SSE reasoning deltas. Without advertised tools, default `preserve_thinking: true` keeps reasoning and tokenizes the opener separately to preserve boundaries. Set false to drop thinking before the last query. `enable_thinking: false` closes prompt thinking and preserves a literal generated `<think>` in content. Follow-up reuse can restore GDN at the previous prompt length rounded down to 64, or earlier with limited coverage. Attention can reuse farther. Re-encoding can change sampled IDs. [Assistant replay rendering](../../model-qwen/apps/server/qwen/qwen_chat_template.cpp#L338)<!-- prefix: "bool append_" --> · [checkpoint boundaries](../../sequence-cache/docs/prefix-cache.md#checkpoint-boundaries)

## Constraints and failure behavior

### Messages and tools

- Roles are `system`, `developer`, `root`, `user`, `assistant`, `tool`. Developer/root render as system. System comes first. Include a user query distinct from tool responses. Content accepts strings, text parts, null or omission. Media placeholders render outside system.
- Top-level `tools` precede system/developer/root tools. Advertised tools require `type: "function"` and unique names of 1–64 UTF-8 bytes without angle brackets, CR or LF. [Tool selection](../../model-qwen/apps/server/qwen/qwen_chat_template.cpp#L582)<!-- prefix: "ChatTools se" -->
- Assistant `tool_calls` accepts nested `function` or direct `name` and `arguments`, with optional `type: "function"`. Arguments accept objects or JSON object strings. Tool responses use `content`. Reasoning history uses first non-null `reasoning_content`, `thinking`, then `reasoning`.

### Tool choice

| `tool_choice` | Behavior |
| --- | --- |
| `"auto"`, null, omitted | Advertise functions and allow optional calls. `function.strict: true` activates grammar when parsing is available. |
| `"none"` | Disable advertisement and extraction, retaining history and eligible reasoning separation. |
| `"required"` | Require an advertised call. |
| `{"type":"function","function":{"name":"get_weather"}}` | Advertise and require one call to that function. |

`parallel_tool_calls` defaults true. False exposes at most one call. Loose auto leaves later wrappers in content. Named always allows one. Required/named need an eligible tool, text-only input, and `qwen3_coder`. Missing prerequisites or `response_format`, `regex` or `ebnf` return 400. Tool constraints require model EOS stops and reject text stops. [Tool admission](../src/detail/chat_model.cpp#L233)<!-- prefix: "ModelConstra" --> · [Parser dispatch](../../model-qwen/apps/server/qwen/qwen_chat_output.cpp#L847)<!-- prefix: "bool ChatOut" -->

`function.parameters` accepts object schema, null or omission. Reads `properties`, `required` and `additionalProperties`, trims one LF per value edge, and converts scalars/collections. Strict string `null` stays a string. Strict null and loose case-insensitive bare null become JSON null. Loose tools try declared types in order and allow extra keys by default. [Argument conversion](../../model-qwen/apps/server/qwen/qwen_chat_output.cpp#L403)<!-- prefix: "void ToolFra" --> · [Strict schema limits](../../model-qwen/docs/output-constraints.md#tool-call-constraints)

### Request options

| Field | Accepted values and effect |
| --- | --- |
| `max_tokens`, `max_completion_tokens` | Nonnegative integers or null. Non-null `max_completion_tokens` wins. |
| `min_tokens`, `frequency_penalty`, `presence_penalty`, `repetition_penalty` | [Minimum output and penalties](../../model-qwen/docs/output-penalties.md). |
| `n` | [Choices](serving/openai-choices.md), `1`–`4` for text. |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | [Shared limits](text-serving.md#sampling). See defaults below. |
| `ebnf`, `regex`, `response_format` | [Constraints](../../model-qwen/docs/output-constraints.md). |
| `cache_salt` | [Prefix key](../../sequence-cache/docs/prefix-cache.md#runtime-path). |
| `stream`, `return_token_ids`, `ignore_eos`, `stop_token_ids`, `stop` | [Shared text options](text-serving.md#send-a-request). |
| `stream_options` | When streaming, accepts boolean `include_usage`, default false. |
| `logprobs`, `top_logprobs`, `logit_bias` | [Scores and offsets](serving/openai-logprobs.md#chat-completions). |
| `add_generation_prompt`, `add_vision_id` | Booleans default true, false. |
| `enable_thinking`, `preserve_thinking` | Booleans default true. Affect opener and history. |
| `separate_reasoning`, `stream_reasoning` | [Output controls](#qwen-reasoning-and-tool-calls). |
| `tool_choice`, `parallel_tool_calls` | [Tool selection](#tool-choice). |
| `reasoning_effort` | Thinking uses `"xhigh"` (default), `"medium"`, `"low"`. |

Rendered prompts require 1–1,048,576 UTF-8 bytes. Prompt plus budget fits 262,144 tokens. Invalid input gets 400. First render verifies pinned `tokenizer_config.json` and `chat_template.jinja`. Asset failure gets 500 before output and retries on later requests. Writes or resets discard buffered output. [HTTP size limits](http-server.md#http-admission-and-shutdown) · [Tokenizer loading](text-serving.md#send-a-request) · [resident admission](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission) · [graph eligibility](../../generation-scheduler/docs/batch-graphs.md#runtime-path) · [MTP policy](../../model-qwen/docs/mtp.md#runtime-path) · [stream failure handling](http-server.md#completion-streams)

### Sampling defaults and output budget

Default `--sampling-defaults model` reads `generation_config.json` for temperature 1, top-p 0.95, top-k 20, min-p 0. `--sampling-defaults openai` or missing model values use [raw-text values](text-serving.md#sampling). Null or omitted values inherit defaults. Seed comes from the request.

Absent/null budgets use 262,142 minus final prompt length, which must be below 262,138 including media. [Resident admission](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission) can lower implicit budgets. Explicit budgets must fit. [Budget calculation](../src/text_request.cpp#L421)<!-- prefix: "void finish_" -->

### Image and video inputs

Up to four ordered `user` attachments share text stops and sampling. Greedy unconstrained media supports logprobs. Omit `add_special_tokens` or set false. `enable_thinking` can be top-level or the only `chat_template_kwargs` member. [media-aware prefix reuse](../../sequence-cache/docs/prefix-cache.md#media-identity-and-prefill) · [Generated logprobs](serving/openai-logprobs.md#chat-completions)

Each attachment has `type` and a same-named object, `image_url` or `video_url`. Supply inline canonical base64 `url`. Network/file URLs get 400.

| Format | Nested fields |
| --- | --- |
| RGB8 image | `data:application/x-sglang-rgb8;base64,`, `height`, `width`. One frame. |
| RGB8 video | Same URL prefix and dimensions, plus `source_frame_count`, `source_fps`, `frame_indices`. |
| PNG/MP4 | Codec build only. URL alone, with `data:image/png;base64,` or `data:video/mp4;base64,`. |

Dimensions 16–1024. RGB8 packs frame/row/column/channel order. Video carries 2–32 frames with nondecreasing zero-based indices within 2–1,000,000,000 source frames and finite FPS 0.001–1,000,000. PNG drops alpha. MP4 requires one unrotated `mp4v` track with constant spacing, fixed dimensions and YUV420P/YUVJ420P. Limits are 2–256 source frames, 0.001–1,000 FPS, 4,096 packets and 16 MiB selected RGB8. FFmpeg decodes the video. The server selects up to four evenly spaced frames including endpoints, rounding down. Override with `media_io_kwargs.video` alone, `video_backend` and `backend` both `"opencv"`, and `num_frames` 2–32 within source count. Only `mm_processor_kwargs: {"do_sample_frames":false}` is accepted. Patch limits are 4,096/frame, 16,384/request. Malformed media, disabled codecs and limit violations return 400. [Decoded video metadata](../src/chat_media.cpp#L76)<!-- prefix: "VideoMetadat" --> · [MP4 limits](../../api-tokenization/src/media/mp4.cpp#L24)<!-- prefix: "constexpr in" --> · [Frame options](../src/chat_media.cpp#L204)<!-- prefix: "int selected" --> · [body limit](http-server.md#http-admission-and-shutdown) · [Grid bounds](../src/chat_media.cpp#L109)<!-- prefix: "int bound_gr" -->

## Verification

On reserved B200 with pinned checkpoint and `--max-active 1 --mtp-steps 0`, run `python3 -B packages/api-protocols/tests/text/test_native_chat.py --port 17384 -v`. Check exact rendered IDs, usage, JSON/SSE parity, stop IDs without stop text, errors and resets. Compare raw text with cross-token stops, fixed seed and scores. Check omission, null and explicit sampling in both modes, alias order and expanded budget limits. Follow [chat fixtures](../tests/text/README.md#chat-layer-1) and [MTP parity checks](../../model-qwen/docs/mtp.md#verification) · [constraint checks](../../model-qwen/docs/mtp.md#constrained-verification) · [text](text-serving.md#verification) · [streaming smoke](../../model-qwen/docs/development.md#streaming-verification). Compare mixed text/chat/benchmark cohorts to same-policy controls and require multi-lane graph replay, peer and replacement parity.

### Qwen output checks

Run [Qwen chat output checks](../tests/text/README.md#qwen-chat-output) for parser-off IDs, JSON/SSE parity, argument types, choice modes, serial wrappers and pre-header 400s. [masked generation and length cuts](../../model-qwen/docs/output-constraints.md#tool-constraint-checks)

### Ten-turn chat replay

Use [native server](../../../README.md#serve-token-ids-over-http) with prefix reuse and a fresh evidence directory.

```bash
python3 tools/chat_prefix_smoke.py --url http://127.0.0.1:17384 \
    --output-dir artifacts/chat-prefix-tp1
```

The client discovers the sole model unless `--model` is given. Review `report.txt` answers and compare cached tokens with the prior prompt length rounded down to 64. Inspect prompt IDs/checkpoints on lower hits. [Client options, saved evidence and acceptance](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/api-protocols/docs/chat-serving.md#ten-turn-chat-replay)

### Media checks

Use [RGB8 media contract checks](../tests/media/http-contract.md) on reserved B200 for JSON/SSE ID, usage, finish and `[DONE]` parity, rejection, cancellation and mixed cold/warm MTP.

### Codec checks

Set absolute `--media-codec-prefix` with libpng and FFmpeg headers/libraries (`png16`, `avformat`, `avcodec`, `swscale`, `avutil`). Run [codec fixture procedure](../tests/media/http-contract.md#optional-codecs) for RGB8 on both builds, compressed input on codec builds, default/eager parity, and rejection before SSE.
