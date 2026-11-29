# Telemetry

The `telemetry` package provides `sglang.telemetry` at `1.0.0`. It owns request measurements and
retains the package names and versions for each published composition. Consumers declare the
capability and resolve it during startup. [Telemetry ABI](../include/sglang/telemetry.h#L50)<!-- prefix: "struct Sglan" -->

## Recording and reading

The service coordinator calls `publish` after activation. Telemetry copies the borrowed package
identity array and its strings. Each published generation must increase. `admit` opens one
measurement and fills a ticket. Keep its fields unchanged. Call `complete` exactly once with that
ticket after response processing finishes. Use a nonzero failure flag for a failed request. Use a
nonzero discard flag to retire a probe without counting it as a completion or error.

`begin_update` closes admissions in the old generation and starts its update window.
`record_rejection` counts a classified application refusal in the current generation. It does not
create a completion. A receipt can finish after the gate closes and preserve its admission window.

Call `snapshot` for an owned, immutable view in ascending generation order. The snapshot includes
copied counters and stable package identities. Call its `release` exactly once. Telemetry stop
fails while measurements or snapshots remain outstanding. Quiesce their owners before stop.
Observations survive replacement of other packages while telemetry stays running. A new telemetry
instance starts with empty history.

## Windows

| Window | Observations |
| --- | --- |
| `total` | All admitted requests, completions, errors and classified rejections in that generation. |
| `steady` | Traffic admitted after the configured warm interval. This also includes classified refusals outside update and warm. |
| `update` | Rejections from gate closure through the next publication. Its duration includes drain, replacement and any recovery before publication. |
| `warm` | Traffic admitted during the configured interval after publication, plus refusals in that interval before gate closure. |

An active count includes retained provisional receipts until they finish or are discarded.
For total, warm and steady, duration spans the earliest admission of a completed request through
the latest completion in that window. It is zero until the first completion. Throughput divides
completed requests by duration. Mean latency covers the elapsed time from admission through the
final release of the receipt. The rate and mean are zero when their divisor is zero. Measurements
use a monotonic clock. A long-running request keeps its original window as it completes.

## Verification

Run `xmake build telemetry-check` and `xmake run telemetry-check`. The CPU consumer verifies
copied version attribution, warm and steady completion, update rejections and probe exclusion.
