# Native tokenization

Send `POST /tokenize` to encode text or one chat conversation. Send
`POST /detokenize` to decode checkpoint token IDs to text.
`/v1/tokenize` and `/v1/detokenize` are aliases.
Send `POST /v1/messages/count_tokens` to count a rendered Anthropic-format
prompt for the configured Qwen checkpoint.

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| API protocols | Route, validate media types, queue, and respond. | [Route aliases](../src/http.cpp#L334)<!-- prefix: "Tokenization" --> · [Media type](../src/http.cpp#L119)<!-- prefix: "if ((tokeniz" --> · [Queue admission](../src/prefix_controls.cpp#L714)<!-- prefix: "void Connect" --> |
| Tokenization worker | Validate inputs and use the checkpoint tokenizer. | [Request handler](../../api-tokenization/src/tokenization.cpp#L924)<!-- prefix: "int respond(" --> · [Tokenizer load](../../model-qwen/src/plugin/model_state.cpp#L114)<!-- prefix: "const Tokeni" --> |
| Chat renderer | Render the checkpoint format before encoding. | [Chat tokenization](../../api-tokenization/src/tokenization.cpp#L723)<!-- prefix: "std::vector<" --> · [Renderer](../../model-qwen/apps/server/qwen/qwen_chat_template.cpp#L657)<!-- prefix: "std::string " --> |

The CPU worker calls the [tokenization capability](../../api-tokenization/docs/README.md) for each request.

## Runtime path

Send a JSON object with `Content-Type: application/json`. Encode and decode accept an optional string `model`. Success returns HTTP 200 JSON. A [bounded CPU FIFO](http-server.md#http-admission-and-shutdown) shared with Anthropic counting and the standalone parsers uses one worker and no decoder slot. Tokenization leaves cache flush available. [CPU worker](../src/prefix_controls.cpp#L784)<!-- prefix: "void Connect" --> · [Cache reset guard](../src/prefix_controls.cpp#L270)<!-- prefix: "bool Connect" -->

### Encode text

Send one non-null field, `prompt` or `messages`. A UTF-8 string `prompt` returns flat `tokens` and integer `count`. An array returns nested tokens and ordered counts, even for one input. Empty strings and arrays are valid. `add_special_tokens` defaults to `true`. The [pinned tokenizer](text-serving.md#tokenizer-assets) adds no tokens with either value.  [Encoding and response](../../api-tokenization/src/tokenization.cpp#L810)<!-- prefix: "int tokenize" -->

```bash
curl --fail-with-body http://127.0.0.1:17384/tokenize \
  -H 'Content-Type: application/json' \
  --data-binary '{"prompt":"Hi 世界"}'
```

```json
{"tokens":[12675,220,96748],"count":3,"max_model_len":262144}
```

`{"prompt":["Hi","世界",""]}` returns
`{"tokens":[[12675],[96748],[]],"count":[1,1,0],"max_model_len":262144}`.

### Encode chat

Set `messages` to one nonempty array of message objects. Omit `prompt` or
set it to `null`. The response has flat `tokens`, an integer `count`, and
`max_model_len`. [Chat input](../../api-tokenization/src/tokenization.cpp#L613)<!-- prefix: "ChatTokeniza" -->

```bash
curl --fail-with-body http://127.0.0.1:17384/v1/tokenize \
  -H 'Content-Type: application/json' \
  --data-binary '{"messages":[{"role":"user","content":"你好 🌍 café"}],"reasoning_effort":"medium"}'
```

```json
{"tokens":[248045,846,198,109266,10838,234,235,50203,248046,198,248045,74455,198,248068,198],"count":15,"max_model_len":262144}
```

Default or null `add_generation_prompt` treats a final assistant string as a user turn, then opens an assistant turn. Explicit `true` opens after unchanged history. Explicit `false` leaves the opener out. Top-level `continue_final_message: true` requires a final assistant string, an earlier turn, and a default or true opener. It encodes that string separately and appends its IDs. [Chat normalization and encoding](../../api-tokenization/src/tokenization.cpp#L723)<!-- prefix: "std::vector<" -->

With an opener, no continuation, and no advertised tools, both aliases share Chat Completions prompt boundaries. Replay reasoning and visible text verbatim. Here top-level `enable_thinking` and `preserve_thinking` override template options. [Shared chat rendering](../../api-tokenization/src/tokenization.cpp#L659)<!-- prefix: "std::vector<" -->

With `add_generation_prompt: false`, set `chat_template_kwargs.continue_final_message` to `true` to end at the final string or last text part. Use `"reasoning_content"` to end at that field when rendered. [Template continuation](../../api-tokenization/src/tokenization.cpp#L558)<!-- prefix: "std::optiona" -->

Thinking defaults to enabled with `xhigh` effort. Supported efforts are `xhigh`, `medium`, and `low`. `chat_template_kwargs.reasoning_effort` overrides top-level effort. In that object, `enable_thinking: false` closes the thinking block and `preserve_thinking: false` drops reasoning before the last user query. [Template options](../../api-tokenization/src/tokenization.cpp#L493)<!-- prefix: "json::Ordere" -->

The renderer accepts text parts, assistant function calls, tool results, and request-level function definitions. `tool_choice` selects a named function or controls advertised definitions.

Assistant `function.arguments` accepts objects or JSON object strings. Objects keep integers exact. In strings, integers outside both 64-bit ranges round to finite binary64, and float underflow can yield zero. [Argument parsing](../../api-tokenization/src/tokenization.cpp#L361)<!-- prefix: "json::Value " --> · [Number parsing](../../../core/src/json.cpp#L310)<!-- prefix: "Value Parser" -->

Image and video parts render placeholders without media I/O or expansion. Set `chat_template_kwargs.add_vision_id: true` to number them.

Pinned Python forwards `add_special_tokens: true` to chat processing when `add_generation_prompt` is Boolean. Native renders checkpoint chat markers with either flag. [Python conversion](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/openai/protocol.py#L1917)<!-- prefix: "def to_chat_" --> · [Python tokenization](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/openai/serving_tokenize.py#L92)<!-- prefix: "def _tokeniz" -->

### Decode IDs

Set `tokens` to a flat array of IDs for a string result, or a nonempty array
of ID arrays for an ordered array of strings. An empty flat array returns
`{"text":""}` without loading the tokenizer, and `[[]]` returns
`{"text":[""]}`. `skip_special_tokens` defaults to `true`. Set it to `false`
to retain special tokens as text. Unmapped padding IDs from 248077 through
248319 contribute no text. [ID validation](../../api-tokenization/src/detokenize.cpp#L38)<!-- prefix: "TokenId chec" --> · [Decoding and response](../../api-tokenization/src/detokenize.cpp#L99)<!-- prefix: "int detokeni" -->

```bash
curl --fail-with-body http://127.0.0.1:17384/v1/detokenize \
  -H 'Content-Type: application/json' \
  --data-binary '{"tokens":[[12675,220,96748],[248044],[]],"skip_special_tokens":false}'
```

```json
{"text":["Hi 世界","<|endoftext|>",""]}
```

`{"tokens":[12675,220,96748]}` returns `{"text":"Hi 世界"}`.

### Count Anthropic prompt tokens

Send a nonempty `model` string and a `messages` array. The configured checkpoint serves all requests. Roles `user`, `assistant`, and `system` accept string or block-array content. Top-level `system` and system turns merge into one system message.

```bash
curl --fail-with-body http://127.0.0.1:17384/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"Qwen3.8-27B-FP8","messages":[{"role":"user","content":"Hello, 你好 🌍 café"}]}'
```

```json
{"input_tokens":60}
```

`input_tokens` counts the rendered prompt, including roles, assistant opener, text, search-result blocks, selected custom tools, supported tool history, and image placeholders. There is no media I/O, tool execution, or decoder work. `tool_choice` accepts `auto`, `any`, `tool`, and `none`. Built-in server tools are unselectable and contribute zero. `betas` accepts strings and has no prompt effect. `stream` is ignored. [Anthropic conversion](../src/anthropic_count.cpp#L862)<!-- prefix: "AnthropicCou" --> · [Render and count](../../api-tokenization/src/tokenization.cpp#L779)<!-- prefix: "int anthropi" -->

The template defaults to thinking. Explicit `--reasoning-parser qwen3` preserves thinking history and accepts `enabled` and `adaptive`. An omitted parser flag or `none` drops history and rejects both modes. For the example, `thinking: {"type":"disabled"}` returns 20 with explicit `qwen3` and 60 with the flag omitted. `output_config.effort` can change the count. Redacted thinking and tool-result tool references fail validation. [Thinking options](../src/anthropic_count.cpp#L783)<!-- prefix: "bool thinkin" -->

Requires `application/json`. A supported trailing-slash request gets 307. Other methods get 405 with `Allow: POST`. Invalid requests get 400 `invalid_request_error`. Missing `model` yields the body below. [Method check](../src/prefix_controls.cpp#L598)<!-- prefix: "if ((count |" --> · [Anthropic error body](../src/http.cpp#L493)<!-- prefix: "void write_a" -->

```json
{"type":"error","error":{"type":"invalid_request_error","message":"model: Field required"}}
```

Queue overload gets 503 and internal failure 500, both `api_error`. For malformed `{`, native says `Invalid JSON request body`. Pinned Python says `1: JSON decode error`.

## Constraints and failure behavior

IDs must be in `[0, 248320)`. Decode also accepts booleans, signed-64-bit integral floats, and decimal integer strings as IDs. Flags also accept `0`, `1`, and case-insensitive Boolean strings such as `"false"` and `"yes"`. `add_special_tokens` and `skip_special_tokens` reject null. Encode returns all IDs and reports `max_model_len: 262144`. Limits are 8 KiB headers, 2 MiB bodies, and 32 nested JSON containers. Encode and decode reject duplicate keys. Counting takes the last value. [Vocabulary](../../model-qwen/include/sglang/tokenizer/tokenizer.h#L19)<!-- prefix: "inline const" --> · [HTTP limits](../../http-transport/src/http.cpp#L26)<!-- prefix: "constexpr st" --> · [JSON depth](../../../core/src/json.cpp#L230)<!-- prefix: "if (depth ==" -->

Chat tokenization accepts decimal and exponent underflow to signed zero, as pinned Python does. Raw text tokenization, detokenization, and legacy chat completions reject it. All reject overflow. [Chat body parsing](../../api-tokenization/src/tokenization.cpp#L872)<!-- prefix: "json::Value " --> · [Number parsing](../../../core/src/json.cpp#L310)<!-- prefix: "Value Parser" -->

Chat requires a user query and any system turn first. The pinned Qwen3.8 template excludes audio, message-level tools, `input_ids`, custom templates, other model adapters, and grammars. Native normalizes schema aliases such as `varchar` and checks selected keywords including `type` and `required`. Pinned Python applies Draft 2020-12. [Native tool schema validation](../src/tokenization_validation.cpp#L497)<!-- prefix: "Value normal" --> · [Python tool schema validation](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/openai/serving_chat.py#L1101)<!-- prefix: "normalize_js" -->

Chat validates messages, media metadata, and assistant history before rejecting streaming. Nonstreaming also validates the completion budget, selected `response_format` schemas, and `return_sampling_mask` requiring `return_meta_info: true`. Diagnostics can differ from Python. [Chat input](../../api-tokenization/src/tokenization.cpp#L613)<!-- prefix: "ChatTokeniza" --> · [Generation field checks](../src/tokenization_validation.cpp#L458)<!-- prefix: "void validat" -->

Encode and decode errors contain `object: "error"`, `message`, `type`, `param: null`, and the integer HTTP status as `code`. Sending `{"tokens":[248320]}` returns HTTP 400. [Error writer](../src/http.cpp#L471)<!-- prefix: "void write_t" -->

```json
{"object":"error","message":"Invalid input: token id 248320 is out of vocabulary; valid range is [0, 248320).","type":"BadRequestError","param":null,"code":400}
```

| HTTP status | When it occurs and what to do |
| --- | --- |
| 400 `Bad Request` | Fix malformed JSON, an invalid field or shape, or a missing or incorrect media type. |
| 400 `BadRequestError` | Correct the reported ID or chat formatting error and resend the whole request. |
| 413 or 431 | Reduce the request body or headers, respectively. |
| 501 `NotImplementedError` | Remove a truthy `stream` field from `/tokenize` to receive JSON. `/detokenize` ignores `stream`. |
| 503 `ServiceUnavailableError` | The CPU FIFO is full. Retry when a waiting slot is available. |
| 500 `InternalServerError` | Check the server log and checkpoint `tokenizer.json`. For chat, also check the [chat template assets](chat-serving.md#constraints-and-failure-behavior). Restore an unreadable or mismatched asset before resending. The next request that needs it retries loading. |

## Verification

[Start the server](../../../README.md#serve-token-ids-over-http) with the pinned
checkpoint. Run the commands in [Runtime path](#runtime-path). Require
HTTP 200 and the documented fields and values for each response.

Repeat the chat request on `/tokenize`. Require the same response. Repeat
with `add_generation_prompt: false`. Require the first ten IDs and
`count: 10`. Send the chat request with `prompt: ""`. Require HTTP 400.

Replay an assistant message with separate reasoning and a new user query.
Request `return_token_ids: true` on Chat Completions. Compare its
`choices[0].prompt_token_ids` with `tokens` from both tokenization aliases.
Require the same IDs when the rendering options match.

Send this request body to both tokenization aliases.

```json
{"messages":[{"role":"user","content":" trailing spaces  \n"}],"add_generation_prompt":false,"chat_template_kwargs":{"continue_final_message":true}}
```

Require HTTP 200, `count: 48`, and final IDs `[371,13868,12258]`.
Remove `add_generation_prompt` and require HTTP 400 on both aliases.

Send the out-of-vocabulary example and require the documented HTTP 400 body.
Repeat a valid request on the same server. Require HTTP 200 and the same
result as before the error.

Run the [Anthropic count CPU test](../../api-tokenization/tests/test_anthropic_count_cpu.py#L64)<!-- prefix: "class Anthro" -->
against the pinned checkpoint. It checks exact counts under the default and
`qwen3` parser settings, the error envelope, method dispatch, and redirects.
