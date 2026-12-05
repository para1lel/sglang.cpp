# Scheduler load

`GET /v1/loads` reports Qwen HTTP queue load or DeepSeek DEP scheduler load by rank. It works with prefix reuse off or on. The HTTP reader serves the request without claiming a completion slot or querying CUDA. [Dispatch](../../../api-protocols/src/prefix_controls.cpp#L566)<!-- prefix: "if (path == " --> · [Pinned Python route](https://github.com/sgl-project/sglang/blob/f04d886bf79aa3d6237cbb12a3311838eb9f9bd8/python/sglang/srt/entrypoints/v1_loads.py#L96)<!-- prefix: "@router.get(" -->

## Filters and formats

Omit `dp_rank` to return all rows. Qwen reports rank `0`, and DeepSeek DEP4 reports ranks `0` through `3`. Pass `dp_rank` to request one row. An out-of-range rank returns an empty `loads` array or a single line feed in Prometheus format.

A malformed rank returns HTTP 400 with the native error envelope. The reader form-decodes names and values and uses the last value for repeated parameters. It ignores unrecognized query parameters and a framed GET body. Other methods return HTTP 405 with `Allow: GET`, and HEAD omits the body.

`include` accepts comma-separated section names with surrounding ASCII
whitespace. Core fields always appear for a selected rank. An omitted or
empty `include`, or the section `all`, includes every available section.
`queues` includes the queue breakdown. `core`, `memory`, `spec`, `lora`, and
`disagg` are valid names. Sections without native fields are omitted. An
unknown or empty section in a nonempty list yields the pinned HTTP 500 plain
text response when a rank is selected, unless the list includes `all`.

JSON is the default. Only `format=prometheus` selects `text/plain; version=0.0.4; charset=utf-8`. The text format emits each selected row's numeric fields as `sglang_` gauges labeled with its `dp_rank`. Queue fields use the `sglang_queues_` prefix. [Filter and response writer](../../../api-protocols/src/loads.cpp#L223)<!-- prefix: "void write_l" -->

## Native counters

The JSON envelope contains a UTC timestamp, `version: null`, the accelerator name when available, `num_accelerators`, and `loads`. `num_accelerators` is 1 for Qwen's local snapshot and 4 for DeepSeek DEP4, even with a rank filter. Each row includes its `dp_rank` and Unix timestamp. [Snapshot selection](../../../api-protocols/src/loads.cpp#L197)<!-- prefix: "void write_s" -->

| Field | Qwen HTTP snapshot | DeepSeek DEP4 rank snapshot |
| --- | --- | --- |
| `num_running_reqs` | Claimed completion-queue requests until their response sockets close. | Active scheduler requests on the rank. |
| `num_waiting_reqs` | Requests waiting in the completion queue after removal of disconnected clients. | Requests waiting in the rank's scheduler queue. |
| `max_running_requests` | Configured `--max-active` HTTP admission slots. | Configured `--dep-max-active` scheduler slots per rank. |
| `queues.waiting` | The waiting count when the queue section is selected. | The waiting count when the queue section is selected. |

A Qwen HTTP request counts once even if it contains a batch of prompts. The Qwen counts come from one lock-protected snapshot. DEP4 counts come from scheduler metrics. [HTTP snapshot](../../../api-protocols/src/prefix_controls.cpp#L569)<!-- prefix: "const LoadSn" --> · [Rank counters](../../../api-protocols/src/loads.cpp#L128)<!-- prefix: "RankMetrics " -->

Use [`/ready`](../../../api-protocols/docs/http-server.md#health-and-readiness) for readiness. Use [`/metrics`](../../../sequence-cache/docs/prefix-cache.md#native-http-controls) for prefix cache counters. `/v1/loads` reports request counts and capacity. [DEP4 rank admission](../batch-admission.md#deepseek-dep4-admission)

## Verification

Start the DeepSeek composition and wait for `/ready`. Request all four rank rows. Request one row with `dp_rank=2`.

```bash
curl --fail-with-body http://127.0.0.1:17384/v1/loads
curl --fail-with-body 'http://127.0.0.1:17384/v1/loads?dp_rank=2'
```

Expect four rows and `num_accelerators: 4` in the first response. Expect only rank `2` in the second. Each row reports `max_running_requests: 24` with the default DEP scheduler settings. [DeepSeek launch](../../../../README.md#build-and-serve-deepseek-v41-flash)
