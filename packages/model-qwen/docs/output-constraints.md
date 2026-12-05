# Native output constraints

Native text and text-only chat accept one whole-output constraint per request, shared by JSON and SSE. Whole-output constraints keep reasoning and tool markers in `content`. Chat can also use a [tool-call grammar](#tool-call-constraints) with the output parsers.

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| HTTP | Validate requests and compile with the checkpoint tokenizer. | [Request validation](../../api-protocols/src/text_request.cpp#L315)<!-- prefix: "ModelConstra" --> |
| Tokenizer | Compile regex, schema and triggered grammars. | [Regex](../src/tokenizer/regex_constraint.cpp#L151)<!-- prefix: "std::shared_" --> · [Schema](../src/tokenizer/json_schema.cpp#L571)<!-- prefix: "std::shared_" --> · [Trigger](../src/tokenizer/regex_constraint.cpp#L164)<!-- prefix: "std::shared_" --> |
| Decoder | Filter each row and advance the request cursor on committed IDs. | [Selection](../../model-qwen-decoder/src/decoder_constraint.cpp#L29)<!-- prefix: "void select_" --> · [Cursor](../src/tokenizer/constraint.cpp#L242)<!-- prefix: "bool Constra" --> |

## Runtime path

### Selection and finish

The cursor excludes IDs that cannot complete within the remaining budget. CUDA gathers BF16 scores for ≤4,096 allowed IDs. Wider masks and adjusted FP32 rows set disallowed scores to negative infinity. Eager, eligible K0 replay, and [positive MTP depths](mtp.md#constrained-mtp) use the mask for greedy lowest-ID ties or [sampling](../../api-protocols/docs/text-serving.md#sampling). A full K0 prefix hit uses the new cursor and seed for first eager selection.

OpenAI routes report `stop` at a terminal match or acceptance at the cap, without adding EOS. A terminal match can finish below `min_tokens`. A match that can continue admits model EOS once the minimum is reached. Selected EOS counts in usage and diagnostics and omits its text. Nullable regex with `max_tokens: 0` emits no IDs and reports `length`.

### Native generate

In `POST /generate`, set one of `sampling_params.regex`, `sampling_params.json_schema` or `sampling_params.ebnf`. Omit the field or use null or `""` to disable it. Broadcast one sampling object to share compilation or use an array to mix constraints and unconstrained items. Cursors and budgets stay item-local. [Native validation](../../api-protocols/src/native_generate.cpp#L743)<!-- prefix: "ModelConstra" --> · [Batch example](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/output-constraints.md#native-generate)

A terminal match can finish below `min_new_tokens`. Early grammar finish reports `stop` with the last ID as `matched`, including its text. Acceptance at the cap reports `length` unless a text stop or model EOS wins. A continuing match masks EOS below the minimum. Explicit text stops can finish earlier and trim the text. [JSON and cumulative SSE](../../api-protocols/docs/native-generate.md#json-and-sse)

### Native JSON Schema

Pass the serialized [schema](#json-schema) itself, for example `json.dumps({"enum":["ready","pending"]})`. The response's `text` is a string containing JSON. Zero budget is invalid. [Request example](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/output-constraints.md#native-json-schema)

### Native EBNF

Pass a [finite-choice grammar](../../api-protocols/docs/text-serving.md#finite-choice-constraints) such as `root ::= "ready" | "pending"`.

## Constraints and failure behavior

Omit `stop_token_ids` and leave `ignore_eos` false. OpenAI constraints also require omitting nonempty text stops. HTTP returns 400 before admission or SSE for invalid input, field conflicts, compiler limits and impossible budgets. Native same-item generated logprobs are invalid. Unconstrained siblings can request scores. Benchmark and media chat reject regex and `response_format`.

### Regular expressions

Set `regex` on `/v1/completions` or `/v1/chat/completions`. For example, `"regex": "^ORD-[0-9]{2}$"` matches the whole output. End anchors are optional and `(...)` and `(?:...)` are equivalent. [Chat example](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/output-constraints.md#regular-expressions)

- Use literals, concatenation, `|`, `.`, bracket classes, ranges and negation. Dot matches one Unicode scalar other than line feed.
- Quantifiers include `?`, `*`, `+`, `{n}`, `{n,}`, `{m,n}`. Explicit bounds reach 64 and groups reach 32 levels.
- ASCII `\d`, `\w`, `\s` and uppercase complements, `\n`, `\r`, `\t`, `\f`, `\v`, escaped punctuation and scalar escapes `\xHH`, `\uHHHH`, `\UHHHHHHHH` are supported.

Use 1–1,024 decoded UTF-8 bytes and double backslashes in JSON. Reject malformed UTF-8, lone surrogates, lookaround, backreferences, inline flags, lazy quantifiers and Unicode property escapes. Limits are 4,096 NFA states, 256 DFA states and 4,194,304 token transitions. Tokens can split UTF-8 scalars or span pattern positions. Acceptance requires complete UTF-8. C++ uses `TokenConstraint::compile_regex(tokenizer, pattern)`. [Syntax parser](../src/tokenizer/regex_parse.cpp#L320)<!-- prefix: "Expression p" -->

### JSON Schema

Use `response_format` with exactly `type: "json_schema"` and `json_schema`. The descriptor requires `schema` and accepts optional `strict: true`, nonempty `name` ≤64 bytes and `description` ≤256 bytes. Other types and `strict: false` are invalid. Chat returns JSON text in `message.content` and text completions return it in `choices[0].text`. Join SSE deltas before parsing. [Runnable example](https://github.com/para1lel/sglang.cpp/blob/49a48f98e44223bd619e7b6f43569b45175504c0/docs/output-constraints.md#json-schema) · [Responses `text.format`](../../api-protocols/docs/serving/openai-responses.md#json-schema-output) · [Envelope](../../api-protocols/src/text_request.cpp#L281)<!-- prefix: "const json::" -->

| Schema | Supported output |
| --- | --- |
| `object` | ≤8 unique property names of ≤64 UTF-8 bytes, emitted in declaration order. Unique `required` names must be declared. Other declared keys are optional. Omit `additionalProperties` or set it false. |
| `array` | One `items` schema. Integer bounds 0–8. Defaults are 0 and `max(4, minItems)`. |
| `string`, `boolean`, `null` | Valid UTF-8 and JSON escapes including paired surrogates, booleans and null. |
| `integer`, `number` | Optional minus and ≤18 integer digits without leading zeros. Number allows 1–12 fractional digits. Exponents are unsupported. |
| `enum` | 1–16 unique strings ≤128 UTF-8 bytes, parser-supported integers, booleans or null. Match any declared type. `number` accepts integer choices. |

Compact output omits undeclared keys. `title` and `description` allow ≤256 UTF-8 bytes. Reject boolean schemas, unknown keywords, `$ref`, unions, type arrays, `pattern` and numeric bounds. Limits are five levels including root, 64 nodes, 8,192 expanded bytes, 4,096 NFA states and 1,024 DFA states before minimization. The final regex state and transition limits apply. Use `json::ordered` with `TokenConstraint::compile_json_schema(tokenizer, schema)` to preserve property order.

### Tool-call constraints

Strict auto allows prose and enters the grammar at `<tool_call>`. Required or named choice forces a frame after any open reasoning. After a frame, parallel mode allows prose or another frame. Serial and named modes allow only model EOS when budget remains. [Tool choice](../../api-protocols/docs/chat-serving.md#tool-choice)

A loose function constrains wrapper and name. `function.strict: true` uses a closed ordered object of ≤8 properties with unique XML labels of 1–64 UTF-8 bytes. Labels exclude angle brackets and line breaks. List declared keys in `required`. Omitted or null `parameters` allows an empty object. Nested collections use compact JSON in XML values. Direct strings use raw text. String enums exclude line breaks and tool delimiters. Direct integers allow inclusive signed 18-digit `minimum` and `maximum` or an enum. Schema depth, node and pattern limits apply. [Parameter compiler](../src/tokenizer/json_schema.cpp#L555)<!-- prefix: "std::string " -->

Trigger limits are 4,096 NFA states and 4,096 DFA states before minimization, 1,024 final states and 8,388,608 transitions. Rejection returns HTTP 400. The tokenizer's eight-entry LRU keys pattern, choice, parallel mode and open reasoning state. Lookup and cold compile share one mutex. Budget cuts can interrupt a frame. The parser suppresses pending markup and may return a partial call after the opening function tag. Values can be incomplete and required keys absent. Closing a frame on the last allowed token still reports `length`. [Cache](../apps/server/qwen/qwen_tool_constraints.cpp#L70)<!-- prefix: "std::shared_" --> · [Cut recovery](../apps/server/qwen/qwen_chat_output.cpp#L644)<!-- prefix: "bool ToolFra" -->

## Verification

Run the Release server with the pinned checkpoint. Save a linked example as `request.json` and set `ENDPOINT` for its route.

```bash
curl -sS -N -H 'Content-Type: application/json' --data-binary @request.json \
    "${SERVER_URL:-http://127.0.0.1:17384}${ENDPOINT:?set the endpoint}"
```

Repeat with `stream: true`, `return_token_ids: true` and `stream_options: {"include_usage": true}`. Match joined SSE text, usage and finish to committed IDs. Cover nullable matches, shared prefixes, split UTF-8, exact budgets and both EOS IDs. Check JSON order, required and optional keys, bounded arrays and escaped Unicode. Require pre-SSE 400 for malformed or conflicting constraints, unsupported keywords, `strict: false` and insufficient budget. Run `packages/api-protocols/tests/text/test_native_ebnf.py` for literal boundaries and mixed cursors.

Compare sparse and wide BF16 selectors with a CPU token and score oracle, including ties and fixed seeds. On B200 trace mixed K0 eager/replay and change the constraint on a full prefix hit against cold control. Time compile separately from prefill and decode.

### Positive-depth checks

Use the [integration procedure](../../api-protocols/tests/constraints/README.md) at capacities one and four on a reserved B200. Match K1/K4 to exact K0 in greedy and seeded JSON/SSE for EBNF, regex and schema. Trace proposals and eager verification with graphs enabled. Check wider mixed lanes, reset and reuse. Run the C++ probe at K0–K4 for rollback, terminal proposals, EOS and cap completion. Compare score rows on shared histories for differing IDs.

### Tool constraint checks

In default Pixi use the matching Release `build_dir`, writable `evidence` and the [CPU replay server](../../api-protocols/tests/text/README.md#qwen-chat-output) as `cpu_server`.

```bash
bash packages/api-protocols/tests/constraints/build_tool_probe.sh "$PWD" "$build_dir" "$evidence/tool-probe"
python -B packages/api-protocols/tests/constraints/tool_mask.py "$evidence/tool-probe" "$evidence/mask"
python -B packages/api-protocols/tests/constraints/strict_schema_probe.py "$evidence/tool-probe" "$evidence/strict"
PYTHONPATH=packages/api-protocols/tests/text CUDA_VISIBLE_DEVICES='' python -B packages/api-protocols/tests/constraints/tool_cut_replay.py \
    --server "$cpu_server" --evidence "$evidence/cuts"
```

Check frame modes, property order, nested collections and compiler limits. Compare JSON/SSE cuts through wrappers, names, values and closing tags. On a reserved B200 run [chat wire checks](../../api-protocols/docs/chat-serving.md#qwen-output-checks).
