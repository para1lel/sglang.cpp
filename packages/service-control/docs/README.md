# Service control

Use the `service-control` package as the manifest coordinator for a serving composition. It exports
`sglang.lifecycle` and `sglang.service-control` at `1.0.0`. It requires `sglang.telemetry` in the
`^1.0.0` range. Consumers declare `sglang.service-control` and resolve it during startup.
[Service-control ABI](../include/sglang/service_control.h#L47)<!-- prefix: "struct Sglan" -->

## Admission and receipts

Call `admit` before accepting work that can use the current composition. `SGLANG_SERVICE_ADMITTED`
returns one owned receipt reference. `SGLANG_SERVICE_UNAVAILABLE` means the service gate is closed.
`SGLANG_SERVICE_ERROR` reports an admission failure through the supplied error buffer.

Keep the receipt through all request processing, including partial input, asynchronous responses,
and stream completion. Call `retain` before giving a reference to another owner. Each owner calls
`release` when it finishes. Report the outcome with `record_result` before releasing that reference.
Pass zero for success and nonzero for failure. Any reported failure persists to completion. Final
release counts an unreported outcome as a failure. Call `discard` before release for a provisional
receipt classified as a probe. Discarded receipts still block drain until final release.

Use `ready` for the open-gate and registered provider readiness checks. Use `state` for a snapshot
of phase, generation, and active receipt count. Generation zero means no composition was published
by this instance. Call `record_rejection` after classifying rejected application traffic. Probe
traffic requires no rejection record. An offline service can still report its last generation
after a drain completes. Its update window remains open until the next successful publication.

## Lifecycle hooks

Register hooks during the dependent package's `start`. Keep the hook context valid until
`remove_hooks` succeeds during stop or partial-start cleanup. The service copies the hook table.
Each callback is optional. Supply a quiesce hook for resources that can outlive a receipt.
[Hook table](../include/sglang/service_control.h#L33)<!-- prefix: "struct Sglan" -->

| Callback | Obligation |
| --- | --- |
| `open` | Prepare the consumer for the committed composition. Use its resolver only during the call. Keep any resolved capability until quiescence succeeds. |
| `close` | Signal closure without waiting. Preserve progress for admitted requests on update. A shutdown notification can follow an earlier update notification. |
| `quiesce` | Fence callback stacks and asynchronous work. Release dynamic capability borrows and finish device work before returning success. |
| `ready` | Return nonzero when the consumer can serve. Keep the callback short and thread-safe. |

The coordinator closes the admission gate and waits for readiness callbacks to return. It then
notifies all active hooks, waits for final receipt releases, and calls the quiescence hooks. The
producer's quiescence hook must wait for the stack that called final release. A zero receipt count
can occur before that stack returns to its owner.

The service opens hooks in registration order. It closes and quiesces hooks in reverse order.
Record dependencies in the descriptors. Providers start before consumers. A consumer that needs
upstream work to finish in a specific order must establish that order through its dependencies
or its own quiescence callback. Keep hook registration and mutation outside lifecycle callbacks.

If an open fails, the coordinator retains the hooks whose activation it attempted for teardown.
If a fence fails, the gate stays closed and the next drain resumes the remaining fences. Keep
fences retryable. After a successful activation, the generation and telemetry epoch become current
and the gate opens. Pass `--service-warm-seconds=N` to set the unsigned warm interval. The default
is 30 seconds. Use zero to classify new traffic as steady immediately.

## Verification

Run `xmake build service-control-check` and `xmake run service-control-check`. The CPU consumer
holds a stream across replacement of `service-control` itself. It holds the producer stack after
final release and checks that replacement remains blocked. It then retries a failed device fence
and verifies attribution across both versions.
