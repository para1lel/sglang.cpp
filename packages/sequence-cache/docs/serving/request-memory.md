# Request memory and GPU pools

Each rank starts one device arena. The default `gpu_memory_utilization` is `0.92`. The arena caps the startup budget at that fraction of total device memory and leaves up to 2 GiB of free memory for the CUDA driver. The budget includes startup weights and other framework-owned device storage. The decoder commits separate general and cache backing before serving. [Budget constant](../../../execution-cuda/include/sglang/runtime/backend/device_arena.h#L13)<!-- prefix: "inline const" --> · [Driver headroom](../../../execution-cuda/src/arena.cpp#L35)<!-- prefix: "constexpr st" --> · [Rank startup](../../../model-qwen-decoder/src/runtime/model/decoder_lifecycle.cpp#L46)<!-- prefix: "Decoder::Dec" --> · [Backing commit](../../../execution-cuda/src/arena.cpp#L791)<!-- prefix: "void Arena::" -->

After startup, framework allocations lease ranges from these backings. Releasing a request returns ranges after the execution stream finishes using them. [Range allocation](../../../execution-cuda/src/arena.cpp#L856)<!-- prefix: "void* Arena:" --> · [Stream-ordered return](../../../execution-cuda/src/arena.cpp#L890)<!-- prefix: "cudaError_t " -->

The [native prefix cache](../prefix-cache.md#runtime-path) uses rank-local storage for GQA pages and GDN checkpoints. Shared GQA pages carry immutable complete prefixes. When a hit ends inside a page, its valid rows are copied to a private writable page before appending the suffix. [Slab layout](../../src/prefix_slab.cpp#L71)<!-- prefix: "PrefixSlab::" --> · [Request page table](../../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L369)<!-- prefix: "void Request" -->

The local cache can use spare general ranges for revocable copies of immutable GDN checkpoints within the startup budget. Ordinary allocations treat those ranges as free. If a range overlaps a checkpoint, the allocator reclaims checkpoints in cache eviction order and uses the usual first-fit placement. Reclaiming a checkpoint releases its range on every participating rank. [General allocation](../../../execution-cuda/src/arena.cpp#L856)<!-- prefix: "void* Arena:" --> · [Checkpoint reclaim](../../src/prefix_residency_loan.cpp#L79)<!-- prefix: "void PrefixR" -->

Each resident MTP slot reuses pinned host storage for up to five verifier winners. The batch keeps the buffer through its execution stream drain. Direct generation and a batch that cannot allocate the shared pinned buffer use the existing request-owned readback. [Winner buffer](../../../model-qwen-decoder/src/decoder_verify.cpp#L437)<!-- prefix: "std::shared_" -->

On shutdown, the scheduler joins its service worker. Execution streams drain before their request storage is destroyed. [Scheduler shutdown](../../../api-protocols/docs/http-server.md#http-admission-and-shutdown)

## Per-rank resident admission

With resident admission enabled, the batch measures each participating rank’s free general arena after shared setup, deducts the shared workspace allowance, and applies the configured `resident_memory_limit` to each rank. Charge each slot on the device that owns its state. TP1 counts full state on one device. TP2 counts each rank’s local KV geometry, GDN and replay state, and target, draft and verification workspaces. The prefix pool budgets pooled KV separately. Extra primary-side request storage is charged on rank 0. [Capacity measurement](../../src/client/kv_residency_policy.cpp#L20)<!-- prefix: "void KvResid" --> · [Rank charges](../../../model-qwen-decoder/src/runtime/execution/decoder_batch_state.cpp#L142)<!-- prefix: "std::array\u003cs" -->

Admission tests the output limit against every rank’s measured capacity. For an implicit budget, it selects the largest output count that fits all ranks. An explicit budget must fit in full. It then tests that charge against current free space, live reservations and retired ranges on each rank. A fixed-capacity refusal is terminal. A temporary shortage on either rank is retryable and preserves the chosen output budget. Both ranks must pass before the lane is initialized. [Output limit](../../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L128)<!-- prefix: "int limit_re" --> · [Live headroom](../../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L157)<!-- prefix: "bool has_res" -->

In a scoped B200 witness with 64 prompt tokens and 12 requested outputs, TP2 produced the same K0 and K4 control IDs in both revisions. A 144 MiB per-rank limit admitted one local K0 request that the parent refused. At 272 MiB the revised policy admitted both K0 lanes concurrently. The parent needed a lane retirement and retry. Peer pressure applied after batch setup caused a retryable K4 refusal. Releasing it recovered the same output. Peer pressure present at batch setup caused a terminal K0 refusal. The TP1 control IDs matched. Verify implicit clipping separately by checking the largest fitting budget and the next higher budget. Cover temporary shortage independently with live reservations and unreleased retirements.

<a id="peer-draft-repair"></a>

## Rank-local draft storage

Each TP2 rank holds its own draft shard, KV page map and request workspace. Draft seed, proposal and repair use device-local state. The peer gets the recurrent input needed for its shard as part of the ordered rank wave. Target-forward replay leaves these draft stages outside capture. [Ranked proposal](../../../model-qwen-decoder/src/decoder_tp.cpp#L209)<!-- prefix: "bool Decoder" --> · [Ranked repair](../../../model-qwen-decoder/src/decoder_tp.cpp#L270)<!-- prefix: "void Decoder" --> · [Ranked seeding](../../../model-qwen-decoder/src/decoder_tp.cpp#L307)<!-- prefix: "void Decoder" -->

Resident MTP admission prepares target verification on both ranks with the same prompt prefix and reserved row count. The verification workspace follows the effective output budget. The nonresident path prepares the peer at first verification with the current prefix and packet capacity. [Verifier setup](../../../model-qwen-decoder/src/decoder_batch.cpp#L115)<!-- prefix: "void Decoder" --> · [Peer verifier](../../../model-qwen-decoder/src/decoder_tp.cpp#L134)<!-- prefix: "void Decoder" -->

Each rank retains its resident state until stream work that uses it completes. [Checkpoint compatibility and resume](../prefix-cache.md#checkpoint-compatibility-and-resume)

Check greedy and sampled continuation for both a singleton and mixed draft depths. Record rank-local KV and actual proposal and repair work. Include sparse slot replacement, cancellation and cleanup on both ranks.
