# Batch admission order

## Responsibilities and sources of truth

The `generation-scheduler` package owns the order in which it considers available batch slots. The scheduler accepts requests and publishes outputs through `sglang.generation-scheduler`. Admission order is local to the batch instance. [Scheduler capability](../include/sglang/generation_scheduler_api.h#L6-L7)<!-- prefix: "#define SGLA" --> · [Slot order](../include/sglang/runtime/execution/batch_admission_order.h#L10)<!-- prefix: "class BatchA" -->

## Runtime path

Both orders start with slot indices ascending. The scheduler rotates its row-budget priority after successful model admission, moving the selected slot to the end and preserving the order of the other slots. The scheduler also maintains a separate queue rotation. Each model batch `advance` takes a selected-slot mask and a borrowed ordered array of slot indices with its count. The array must include every selected slot and use unique indices within the session's lane count. It can include unselected slots. The Qwen planner allocates decode and reserved proposal rows in that order before spending the remaining budget on prefill in the same order. [Rotation](../src/batch_admission_order.cpp#L7-L20)<!-- prefix: "BatchAdmissi" --> · [Admission](../src/batch_service_cache.cpp#L80-L91)<!-- prefix: "if (job.mode" --> · [Model batch ABI](../../model-qwen/include/sglang/model_batch_api.h#L274-L275)<!-- prefix: "int (*advanc" --> · [Slot validation](../../model-qwen-decoder/src/plugin/model_batch_step.cpp#L122-L153)<!-- prefix: "select_slots" --> · [Budget planner](../../model-qwen-decoder/src/text/decoder_batch_plan.cpp#L9-L28)<!-- prefix: "StepPlan pla" --> · [Decode scheduling](../../api-protocols/docs/http-server.md#decode-scheduling)

The protocol package submits work to the active scheduler. On replacement, the runtime restarts consumers that bind the changed scheduler package so that new requests use its new API table and context. [Package update](../../../docs/plugins.md#load-drain-and-update)

The scheduler resolves `sglang.model`, `sglang.model.batch`, `sglang.sequence-cache` and `sglang.service-control` from the manifest. Generation submits one scalar prompt or a group of indexed prompts and receives an opaque receipt. Poll each receipt from one consumer. An output contains the tokens and scores added since the previous output for its item. Its pointers remain valid until the next poll or release. Keep model handles and callback contexts available through receipt release. [Scheduler API](../include/sglang/generation_scheduler_api.h#L220-L243)<!-- prefix: "struct Sglan" -->

Closing service admission stops new service receipts. Requests already in the protocol queue may still submit work and poll their output. Quiescence then closes scheduler submission and waits for active receipts to finish. Cancelling a receipt wakes a blocked output producer and stops that request. Release waits until the request has stopped using caller-owned data. [Service quiescence](../src/scheduler_service.cpp#L69)<!-- prefix: "void Schedul" -->

### DeepSeek DEP4 admission

The scheduler assigns each request to one of four ranks. Each rank has a waiting queue and its own GPU-resident prefix cache. The default limits are 24 active requests, 64 waiters, and 32,768 target rows per rank per step. The separate HTTP active-request limit defaults to 64. [Scheduler defaults](../src/scheduler_config.cpp#L94)<!-- prefix: "SchedulerOpt" --> · [HTTP limit](../src/scheduler_service.cpp#L30)<!-- prefix: "config_.max_" -->

Each rank reserves rows for ready decode requests first, then for eligible draft verification. The oldest eligible admitted prefill receives the remaining rows up to its prompt end. A younger prefill can use rows that remain in that step. Prefill order follows admission sequence across steps and lane reuse. [Decode and verification budget](../src/dep_wave.cpp#L97-L122)<!-- prefix: "for (int i =" --> · [Prefill order](../src/dep_wave.cpp#L123-L137)<!-- prefix: "if (wave.row" -->

The scheduler enables CUDA graphs when the model advertises DEP decode graph support and the launch omits `--eager`. The model chooses replay for eligible all-decode waves. The scheduler budgets actual rows, including verification rows. [Capability resolution](../src/scheduler_service.cpp#L32-L40)<!-- prefix: "const auto& " --> · [Model execution modes](../../model-deepseek-v41/docs/README.md#runtime-path)

The persistent cache stores packed KV and index data at 890 bytes per token. Each 256-token page uses 227,840 bytes. The default page count rounds 12 GiB down to 56,552 whole pages per rank. Request-local state uses separate allocations. [Page ABI](../include/sglang/model_dep_batch_api.h#L15-L16)<!-- prefix: "#define SGLA" --> · [Packed layout](../../sequence-cache/include/sglang/dep_page_cache.h#L15-L19)<!-- prefix: "inline const" --> · [DeepSeek replay settings](../../../docs/deepseek-v41-agentx.md#runtime-path)

For an aligned hit of `H` tokens, replay starts at `H - min(H, N)`, where `N` is `--dep-prefix-rewind`. The default is 140. Replayed rows count against the rank's target-row budget. A request retains its assigned rank through completion. [Replay start](../src/dep_routing.cpp#L266)<!-- prefix: "job->replay_" --> · [Routing and cache contract](../../../docs/research/deepseek-v41-routing-cache.md#rank-selection-and-admission)

A DEP lane can queue output from two model steps. When the queue is full, the scheduler skips the lane until its consumer frees an entry. Scalar and indexed consumers receive queued output in production order. Successful completion is reported with or after the last queued output. [Queue capacity](../include/sglang/generation_scheduler/detail/dep_state.h#L33-L35)<!-- prefix: "std::array<D" --> · [Indexed delivery](../src/dep_output.cpp#L37-L54)<!-- prefix: "if (delivere" --> · [Scalar delivery](../src/dep_output.cpp#L82-L94)<!-- prefix: "if (const au" -->

## Constraints and failure behavior

Only a successfully admitted slot advances the order. Capacity retries are governed by the scheduler's resident admission rules, which give the oldest rejected request the next allocation attempt. [Resident admission](batch-graphs.md#resident-memory-admission)

Startup requires the serving and batch model bindings to report the same non-null instance token. When an item carries a media or constraint handle, set `SglangSchedulerItemV1.model_instance` to the issuing model's token. Submission rejects a missing token for an opaque handle or a supplied token that differs from the bound instance before using the handles. [Startup validation](../src/scheduler_plugin.cpp#L207-L216)<!-- prefix: "const void* " --> · [Scheduler item ABI](../include/sglang/generation_scheduler_api.h#L57-L69)<!-- prefix: "struct Sglan" --> · [Submission validation](../src/scheduler_request.cpp#L306-L316)<!-- prefix: "void validat" --> · [Model instance contract](../../model-qwen/docs/serving.md#model-capability-identity)

## Verification

The scheduler fixtures cover slot order with active peers, capacity retry and slot reuse. [Admission order assertion](../tests/batch/service_mtp_mailbox.cpp#L565)<!-- prefix: "check_prefil" --> · [Scheduler verification](batch-graphs.md#verification)

`xmake run generation-scheduler-check` verifies stable rotation and an absent slot. The public scheduler header also compiles as C11 with the core and scheduler include directories. [Admission order test](../tests/admission_order.cpp#L34)<!-- prefix: "int main() {" -->

`xmake run generation-scheduler-split-model-check` verifies that composition rejects separate model and batch instances during scheduler activation. [Split-model fixture target](../xmake.lua#L85-L102)<!-- prefix: "target(\"gene" -->

In the [native DeepSeek build](../../model-deepseek-v41/docs/README.md#build-and-install), build `xmake build generation-scheduler-dep4-check`. Then run `xmake run generation-scheduler-dep4-check`. The CPU fixture checks decode priority, oldest-first prefill, cancellation, and lane reuse through the DEP capability. It also checks that a full output queue pauses the lane and preserves token and score order. [DEP4 fixture target](../xmake.lua#L116)<!-- prefix: "target(\"gene" --> · [Prefill order fixture](../tests/dep4/scheduler.cpp#L772)<!-- prefix: "void check_p" --> · [Output queue fixture](../tests/dep4/scheduler.cpp#L897-L935)<!-- prefix: "void check_m" -->
