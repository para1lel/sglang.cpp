# OpenAI token logprobs

Both `/v1/completions` and `/v1/chat/completions` can return the score of each committed output token and a bounded list of alternatives. Scored calls use the same full-vocabulary target log-softmax as [native `/generate`](../native-generate.md#token-logprobs).

## Request requirements

Set `temperature: 0` for greedy decoding. `top_k: 1` also stays greedy at positive temperature. Eligible greedy requests use the [configured MTP depth](../../../model-qwen/docs/mtp.md#runtime-path), including decoded-media chat. Active sampling, output constraints, and active chat reasoning or tool output parsers return HTTP 400 before SSE. [Score options](../../src/text_request.cpp#L342)<!-- prefix: "int openai_l" --> · [Batch validation](../../../model-qwen-decoder/src/decoder_batch.cpp#L186)<!-- prefix: "if ((options" -->

Generated logprobs use the scores after [output penalties](../../../model-qwen/docs/output-penalties.md) and logit bias.

## Logit bias

In OpenAI completions and native `/generate`, `logit_bias` maps decimal token ID strings in `[0, 248320)` to finite offsets in `[-1e30, 1e30]`. When different spellings identify the same token, the last entry supplies its offset. Omission, null, an empty object, and zero offsets leave scores unchanged. Active offsets apply to FP32 scores before greedy or sampled selection and respect output constraints. Active bias uses target-only decoding for that request, including on an MTP server. Generated logprobs use the adjusted scores and follow the request requirements above. [Bias parser](../../src/text_request.cpp#L150)<!-- prefix: "void set_log" -->

## Text completions

Set integer `logprobs` from `0` through `20` on any of the [four prompt forms](../text-serving.md#send-a-request). `0` returns selected token scores and an empty `top_logprobs` array. Values `1`–`20` add a token-string-to-score map for each selected token. When ranked IDs map to the same string, the last ranked entry supplies that key's score. Omission or null leaves the response field absent. The [token-ID streaming alias](../text-serving.md#token-id-streaming-alias) rejects `logprobs`.

JSON includes `logprobs` inside each choice, with `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset`. Offsets are `-1`. Score token strings preserve valid UTF-8 and map invalid byte fragments through Latin-1. In SSE, collect new scores by choice index. [Completion score writer](../../src/text_completion.cpp#L104)<!-- prefix: "void append_" -->

With `echo: true` and `logprobs` from `1` through `20`, prompt scores precede generated scores in JSON and appear in the first SSE choice event for each index. The first prompt token has a null score and null alternatives. The remaining prompt tokens use the full-vocabulary target scores from their preceding prompt positions, before generation penalties and logit bias. This works with `max_tokens: 0`. At `logprobs: 0`, scores cover generated tokens only. A zero-budget choice with requested scores but no prompt scores has empty arrays in JSON and `logprobs: null` in SSE.

## Chat completions

Set `logprobs: true` and optionally an integer `top_logprobs` from `0` through `20`. Omit the top count or set it to null for zero alternatives. Omission or `false` for `logprobs` leaves scores absent even with a valid top count. An explicit `logprobs: null` returns HTTP 400. Scored text chat defaults to raw output. Active reasoning separation or tool parsing returns HTTP 400 for generated scores.

The choice's `logprobs.content` contains one object per committed token. Each object has `token`, `bytes`, `logprob`, and a `top_logprobs` array. The `token` string uses replacement characters for invalid UTF-8. The `bytes` array contains the original unsigned bytes. A zero-budget JSON choice has empty `content`. The SSE role choice carries `logprobs: null`. [Chat score writer](../../src/text_completion.cpp#L142)<!-- prefix: "void append_" -->

## Streaming and stops

SSE delivers each score once. A scored event can have empty visible text while the writer holds incomplete UTF-8 or a possible stop prefix. In a scored stream, choices with no new scores, including terminal choices, carry `logprobs: null`. Usage events carry no choices. A committed token that matches a text stop or stop ID retains its score and contributes to usage. The visible text follows the ordinary stop trimming rules. [Delta projection](../../src/text_completion.cpp#L662)<!-- prefix: "bool TextRes" --> · [Score alignment](../../src/text_completion.cpp#L751)<!-- prefix: "bool consume" -->

## Verification

Compare JSON with concatenated SSE scores for greedy requests at K0 and the configured positive depth. Check selected-only and top-20 scores, indexed choices, zero budgets, and stops across token boundaries. Repeat on eager and eligible graph decode. Require HTTP 400 before SSE for active sampling or output constraints. Run the [native score checks](../native-generate.md#verification) and [mixed media checks](../../tests/media/http-contract.md).

A CPU probe of the pinned SGLang projection functions matched native projection for invalid single-byte fragments 226 and 227. Chat exposed both alternatives with their original bytes. Responses encoded both as U+FFFD (`[239, 191, 189]`) and kept the last score for the shared display string. [Chat projection](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/openai/serving_chat.py#L3109-L3183) · [Responses projection](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/openai/serving_responses.py#L129-L158) · [Display-key aggregation](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/openai/utils.py#L153-L160)

Build the [CPU fixture](../../tests/text/README.md#native-generate-on-cpu), then run the OpenAI wire suite from the repository root in the managed Pixi environment.

```bash
out="$PWD/artifacts/native-generate-cpu"
checkpoint=/data0/shared/Qwen3.8-27B-FP8
CUDA_VISIBLE_DEVICES='' python3 -B packages/api-protocols/tests/text/test_openai_generated_logprobs_cpu.py \
    --server "$out/server" --checkpoint "$checkpoint" --output "$out/openai-logprob-evidence"
```

Require exit status zero. The suite compares JSON with SSE across all four completion prompt forms and chat. It checks score arrays, byte projection, opt-out, benchmark input rejection, and stop handling.
