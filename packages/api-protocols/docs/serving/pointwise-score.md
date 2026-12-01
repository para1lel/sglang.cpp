# Native pointwise scoring

`POST /v1/score` scores candidate token IDs after each prompt on Qwen3.8-27B-FP8. It returns one JSON response and generates zero tokens.

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| HTTP reader | Require the `application/json` media type for score `POST` requests. | [Media type](../../src/http.cpp#L119)<!-- prefix: "if ((tokeniz" --> |
| Route dispatcher | Require `POST` before queue admission. | [Method](../../src/prefix_controls.cpp#L590)<!-- prefix: "const bool s" --> |
| Score worker | Parse the request, build prompts, submit the batch, and write the response. | [Worker](../../src/detail/serve_score.cpp#L7)<!-- prefix: "void serve_s" --> · [Parser](../../src/score.cpp#L321)<!-- prefix: "ScoreRequest" --> · [Response](../../src/score.cpp#L390)<!-- prefix: "std::string " --> |
| Decoder | Project the last prompt row and calculate label log probabilities over the model vocabulary. | [Readback](../../../model-qwen-decoder/src/decoder.cpp#L821)<!-- prefix: "void Decoder" --> · [Normalization](../../../model-qwen-decoder/src/text/label_logprobs.cpp#L11)<!-- prefix: "std::vector<" --> |
| Reference | Define causal pointwise scoring with upstream `--enable-mis` off. | [Pinned schema](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/openai/protocol.py#L1619)<!-- prefix: "class Scorin" --> · [Label validation](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/managers/tokenizer_manager_score_mixin.py#L920)<!-- prefix: "is_generatio" --> · [Pointwise prefill](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/managers/tokenizer_manager_score_mixin.py#L1173)<!-- prefix: "batch_reques" --> |

## Runtime path

One HTTP request enters the [shared admission queue](../http-server.md#http-admission-and-shutdown). The worker submits one zero-output decoder job per item. If the client disconnects, the worker cancels unfinished work. A request with zero items returns without decoder work. [Dispatch](../../src/prefix_controls.cpp#L768)<!-- prefix: "} else if (s" --> · [Worker](../../src/detail/serve_score.cpp#L7)<!-- prefix: "void serve_s" -->

Score lanes use K0 and share target prefill grants with generation. Compatible lanes can share dense projections. A full prefix hit restores the terminal hidden and residual rows for next-token scoring. When the prompt completes, the decoder queues its full BF16 vocabulary row for host readback. The response preserves label order. [MTP depth](../../../model-qwen-decoder/src/decoder_batch.cpp#L169)<!-- prefix: "if (options." --> · [Full-hit dispatch](../../../model-qwen-decoder/src/decoder_batch_step.cpp#L100)<!-- prefix: "void Decoder" --> · [Label logits](../../../model-qwen-decoder/src/decoder_batch_step.cpp#L300)<!-- prefix: "void Decoder" -->

## Constraints and failure behavior

Send a JSON object with `Content-Type: application/json`. The route works with native prefix reuse off or on.

| Field | Native behavior |
| --- | --- |
| `items` | Required. Accepts one string, an array of strings, or an array of integer token-ID rows. A bare empty string or empty array returns zero rows. |
| `query` | Optional text or one integer token-ID array. Omission or null supplies an empty query of the item's type. |
| `item_first` | Defaults to `false`. Set it to `true` to put the item before the query. The worker inserts no separator. |
| `label_token_ids` | Required. Use one shared ID array or one ID array per item. For nonempty items, each label row contains one or more distinct integers in `[0, 248044)`. |
| `apply_softmax`, `temperature` | Softmax defaults to `false`. Temperature defaults to `1` and must be finite and positive. A temperature other than `1` requires softmax. |
| `return_token_logprobs` | Defaults to `false`. When enabled, returns raw full-vocabulary log probabilities for the selected IDs in item and label order. |
| `model` | Defaults to `default`. The server echoes the supplied string and uses the loaded checkpoint. |

The worker concatenates text before tokenization and uses no chat template. With a text query and token-ID items, it renders each row as bracketed text such as `[12, 34]` before concatenation. An ID query requires ID rows when items are nonempty. Direct prompt IDs must be in `[0, 248320)`. A request with zero items still requires the label field. The parser checks its type but skips label-row count, length, range, and uniqueness checks. [Prompt construction](../../src/score.cpp#L235)<!-- prefix: "std::vector<" --> · [Empty items](../../src/score.cpp#L345)<!-- prefix: "if (items.si" -->

The HTTP reader limits the request body to 2 MiB. The score parser applies these additional limits to each request with nonempty items. [Body limit](../../../http-transport/src/http.cpp#L403)<!-- prefix: "if (length >" --> · [Score limits](../../include/sglang/server/score.h#L15)<!-- prefix: "inline const" -->

| Resource | Maximum | Counting rule |
| --- | ---: | --- |
| Items | 1,024 | One item produces one prompt and one score row. |
| Tokens per prompt | 262,144 | Each prompt needs at least one token and must fit decoder capacity. |
| Aggregate prompt IDs | 1,048,576 | Count all composed prompts, including each copy of the query. |
| Aggregate composed text | 8 MiB | Count UTF-8 bytes before tokenization, including repeats of the query and rendered ID rows. |
| Returned label values | 262,144 | Count each label once per item in `scores`. If requested, count the same labels again in `token_logprobs`. |

The parser checks item count, direct prompt ID counts, composed text bytes, and label values before building the prompt vectors. Text tokenization uses the smaller of the per-prompt maximum and the remaining aggregate token budget. Requests that exceed a score limit return HTTP 400 with type `BadRequestError`. [Budget checks](../../src/score.cpp#L365)<!-- prefix: "check_label_" --> · [Bounded tokenization](../../src/score.cpp#L254)<!-- prefix: "const auto p" -->

`scores` keeps item order and label order. Let `l` be the full-vocabulary log probability for a label. Without softmax, the score is `exp(l)`. With softmax, let `m` be the maximum `l` among that item's labels. The worker calculates `exp((l - m) / temperature)` for each label. It divides each result by the sum for that item. [Probability conversion](../../src/score.cpp#L266)<!-- prefix: "std::vector<" -->

Temperature and softmax leave the raw log probabilities unchanged. If `return_token_logprobs` is missing or `false`, `token_logprobs` is `null`. If it is `true` and there are zero items, `token_logprobs` is `[]`. `pooled_hidden_states` is always `null`. `object` is `"scoring"`. Usage counts each composed prompt in full. `total_tokens` equals `prompt_tokens`. Completion and reasoning counts are zero. Both token-detail fields are `null`. [Response fields](../../src/score.cpp#L390)<!-- prefix: "std::string " -->

Native checks JSON types directly. The pinned schema also permits Pydantic coercions. For nonempty items, native rejects extraction anchors, embedding overrides, custom `rid`, and `return_pooled_hidden_states: true`. The route has no media, streaming, fused scoring, or classification readouts. [Native subset](../../src/score.cpp#L349)<!-- prefix: "(optional(*f" --> · [Pinned options](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/managers/tokenizer_manager_score_mixin.py#L1015)<!-- prefix: "use_multi_it" -->

Native converts BF16 logits to float and uses host FP64 for log normalization. It floors selected values at the negative finite FP32 limit. Pinned pointwise scoring reads `output_token_ids_logprobs[0]` after FP32 next-token `log_softmax` and label gathering. The two normalization paths can produce different raw values from identical logits. [Native normalization](../../../model-qwen-decoder/src/text/label_logprobs.cpp#L11)<!-- prefix: "std::vector<" --> · [Pinned FP32 conversion](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/layers/logits_processor.py#L1596)<!-- prefix: "def _copy_lo" --> · [Pinned log-softmax](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/layers/logprob_processor.py#L893)<!-- prefix: "logprobs = t" --> · [Pinned pointwise readout](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/managers/tokenizer_manager_score_mixin.py#L406)<!-- prefix: "# Pointwise:" -->

Invalid media type, malformed JSON, and invalid request shapes return HTTP 400 with type `Bad Request`. Invalid scoring arguments return HTTP 400 with type `BadRequestError`. Both include `object="error"`, `code=400`, `param=null`, and a `message`. A full HTTP queue returns 503. Unexpected worker failures return 500. Other methods return HTTP 405 with `Allow: POST` and `{"detail":"Method Not Allowed"}`. `HEAD` advertises 31 bytes and sends no body. Recognized trailing-slash targets follow the native redirect rules. [Errors](../../src/score.cpp#L256)<!-- prefix: "} catch (con" --> · [Method writer](../../src/http.cpp#L394)<!-- prefix: "void write_m" --> · [Redirects](../http-server.md#request-targets-and-redirects)

## Verification

From the repository root, activate the locked default Pixi environment. Use the local checkpoint for the CPU contract and HTTP fixture.

```bash
checkpoint=/data0/shared/Qwen3.8-27B-FP8
output=artifacts/score-cpu
bash packages/api-protocols/tests/decoder/run_score_check.sh "$checkpoint/tokenizer.json" "$output"
bash packages/api-protocols/tests/text/build_chat_cpu.sh . - "$output/sglang-server-cpu"
/data1/shared/dongwu.chen/.pixi/envs/default/bin/python \
    packages/api-protocols/tests/constraints/test_adapter_event_projection_cpu.py --binary "$output/sglang-server-cpu" \
    --checkpoint "$checkpoint" --output "$output" AdapterEvents.test_score_methods_on_wire
```

Require exit status zero for each command. The score contract checks budget arithmetic, prompt composition, ordered labels, empty items, normalization, and response fields. The adapter suite checks the score route for supported methods, `HEAD` body suppression, and an empty score `POST`. [Budget arithmetic](../../tests/decoder/score_check.cpp#L27)<!-- prefix: "void check_b" --> · [HTTP fixture](../../tests/constraints/test_adapter_event_projection_cpu.py#L195)<!-- prefix: "def test_sco" -->

On a reserved B200, match the checkpoint, prefill policy, and token history. Compare label log probabilities with appended-label prompt scores from `/generate`. Compare isolated score requests with concurrent scores and generation. Cover cache-off, cold, full-hit, and suffix-hit requests. Verify label order and check cache counters separately from the score response. [Mixed route checks](../../tests/media/http-contract.md)

An archived replay against pinned SGLang with MIS off agreed on schema, score order, and usage. Raw label log probabilities differed by up to 0.277 nats, and one row exchanged second and third place. The same archive compared native labels with exact `/generate` and tested the previous cache bypass. [Archived comparisons](https://github.com/para1lel/sglang.cpp/blob/28148cda233e5522274e258d5eb5caa9ab83e313/docs/serving/pointwise-score.md#verification)
