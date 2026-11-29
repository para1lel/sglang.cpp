# Batch admission order

## Responsibilities and sources of truth

The `generation-scheduler` package owns the order in which it considers available batch slots. The scheduler accepts requests and publishes outputs through `sglang.generation-scheduler`. Admission order is local to the batch instance. [Scheduler capability](../include/sglang/generation_scheduler_api.h#L6-L7)<!-- prefix: "#define SGLA" --> · [Slot order](../include/sglang/runtime/execution/batch_admission_order.h#L10)<!-- prefix: "class BatchA" -->

## Runtime path

Both orders start with slot indices ascending. The scheduler rotates its row-budget priority after successful model admission, moving the selected slot to the end and preserving the order of the other slots. The scheduler also maintains a separate queue rotation. Each model batch `advance` takes a selected-slot mask and a borrowed ordered array of slot indices with its count. The array must include every selected slot and use unique indices within the session's lane count. It can include unselected slots. The Qwen planner allocates decode and reserved proposal rows in that order before spending the remaining budget on prefill in the same order. [Rotation](../src/batch_admission_order.cpp#L7-L20)<!-- prefix: "BatchAdmissi" --> · [Admission](../src/batch_service_cache.cpp#L125-L136)<!-- prefix: "if (job.mode" --> · [Model batch ABI](../../model-qwen/include/sglang/model_batch_api.h#L309-L310)<!-- prefix: "int (*advanc" --> · [Slot validation](../../model-qwen-decoder/src/plugin/model_batch_step.cpp#L123-L154)<!-- prefix: "select_slots" --> · [Budget planner](../../model-qwen-decoder/src/text/decoder_batch_plan.cpp#L9-L28)<!-- prefix: "StepPlan pla" --> · [Decode scheduling](../../api-protocols/docs/http-server.md#decode-scheduling)

The protocol package submits work to the active scheduler. On replacement, the runtime restarts consumers that bind the changed scheduler package so that new requests use its new API table and context. [Package update](../../../docs/plugins.md#load-drain-and-update)

The scheduler resolves `sglang.model`, `sglang.model.batch`, `sglang.sequence-cache` and `sglang.service-control` from the manifest. Generation submits one scalar prompt or a group of indexed prompts and receives an opaque receipt. Poll each receipt from one consumer. An output contains the tokens and scores added since the previous output for its item. Its pointers remain valid until the next poll or release. Keep model handles and callback contexts available through receipt release. [Scheduler API](../include/sglang/generation_scheduler_api.h#L203-L222)<!-- prefix: "struct Sglan" -->

Closing service admission stops new service receipts. Requests already in the protocol queue may still submit work and poll their output. Quiescence then closes scheduler submission and waits for active receipts and cache transfers to finish. Cancelling a receipt wakes a blocked output producer and stops that request. Release waits until the request has stopped using caller-owned data. [Service quiescence](../src/scheduler_service.cpp#L37)<!-- prefix: "void Schedul" -->

## Constraints and failure behavior

Only a successfully admitted slot advances the order. Capacity retries are governed by the scheduler's resident admission rules, which give the oldest rejected request the next allocation attempt. [Resident admission](batch-graphs.md#resident-memory-admission)

Startup requires the serving and batch model bindings to report the same non-null instance token. When an item carries a media or constraint handle, set `SglangSchedulerItemV1.model_instance` to the issuing model's token. Submission rejects a missing token for an opaque handle or a supplied token that differs from the bound instance before using the handles. [Startup validation](../src/scheduler_plugin.cpp#L175-L184)<!-- prefix: "const void* " --> · [Scheduler item ABI](../include/sglang/generation_scheduler_api.h#L55-L67)<!-- prefix: "struct Sglan" --> · [Submission validation](../src/scheduler_request.cpp#L289-L298)<!-- prefix: "void validat" --> · [Model instance contract](../../model-qwen/docs/serving.md#model-capability-identity)

## Verification

The scheduler fixtures cover slot order with active peers, capacity retry and slot reuse. [Admission order assertion](../tests/batch/service_mtp_mailbox.cpp#L566)<!-- prefix: "check_prefil" --> · [Scheduler verification](batch-graphs.md#verification)

`xmake run generation-scheduler-check` verifies stable rotation and an absent slot. The public scheduler header also compiles as C11 with the core and scheduler include directories. [Admission order test](../tests/admission_order.cpp#L34)<!-- prefix: "int main() {" -->

`xmake run generation-scheduler-split-model-check` verifies that composition rejects separate model and batch instances during scheduler activation. [Split-model fixture target](../xmake.lua#L83-L100)<!-- prefix: "target(\"gene" -->
