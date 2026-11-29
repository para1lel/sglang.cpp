# Development lessons

Record verified failures from [session review](../.agents/skills/main-mode/references/session-review.md#dispatch-the-batch-review). Keep shared lessons here and package-specific lessons with their owners. Merge recurrences under the same identifier. Keep exact inputs, commands, and results in the review record.

- [API protocols](../packages/api-protocols/docs/lessons.md)
- [HTTP transport](../packages/http-transport/docs/lessons.md)
- [Qwen model](../packages/model-qwen/docs/lessons.md)
- [SM100 operators](../packages/ops-sm100/docs/lessons.md)
- [Sequence cache](../packages/sequence-cache/docs/lessons.md)

## L001 · Header placement

Local includes hid nine project headers outside `include/sglang/`. The original placement gate missed unchanged files. The declarations gate checks indexed project headers at every path, including `.ipp` and `.tpp` files. [Original placement regression](https://github.com/para1lel/sglang.cpp/blob/572627c81b89b1c75c7bcda1c2e9c23a4c8e95f6/docs/lessons.md#l001--header-placement) · [Current rules](../AGENTS.md#integrating-changes)

## L003 · Patch and anchor provenance

A composed patch left stale and blank code anchors after source and layout changes. Record base, ordered patch digests, and resulting tree. Compare the composed tree before qualification and recheck incoming anchors after overlapping source edits. [Frozen review](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/lessons.md#l003--patch-and-anchor-provenance)

## L011 · Saved benchmark counts concealed mismatched controls

Saved counts and medians hid differences in device, inputs, and draft policy. An altered receipt could also claim a different route. Bind results to the physical GPU UUIDs, executable and dependency hashes, observed arguments, resolved policy, actual dispatch, and scored request cohort. Use route checks before interpreting missing activity. [Execution identity](../.agents/skills/coding-mode/references/execution-identity.md) · [AgentX evidence](../packages/model-qwen/docs/agentx-256k.md#scoring-and-evidence)

## L013 · Shared HTTP cache fixture changes missed public runners

The LMCache migration updated constraints, batch admission, and sampled MTP in `f38f03a`.
The next fix updated the media runner in `7e349bb`. The batch lifecycle runner still passed
the former resident entry count `4` to `server_policy`. Its Boolean identity check rejected
even a healthy daemon before the first request. Later assertions still expected resident
store events on individual scheduler steps. [First migration](https://github.com/para1lel/sglang.cpp/commit/f38f03af03450904c1fd4a8499687ee69d214cb4) · [Lifecycle call at the reviewed revision](https://github.com/para1lel/sglang.cpp/blob/7e349bb224fbb5715a2c5ff937d513d860fe6d01/tests/batch/checkpoint_lifecycle.py#L246)<!-- prefix: "http.server_" --> · [Review finding](https://github.com/para1lel/sglang.cpp/pull/1#discussion_r4694496532)

When the shared fixture changes, trace its imports and calls across test directories. Exercise
each affected public entry point in its documented cache mode. For this change, the media
runner checks both daemon-enabled and explicit cache-off workers. The batch runner requires a
dedicated daemon and proves that restoring the stored endpoint recovers the exact rows and produces
the same continuation IDs as a cold request. [Media controls](../packages/api-protocols/tests/media/http-contract.md) · [Lifecycle reproducer](../packages/generation-scheduler/tests/batch/README.md#checkpoint-lifecycle)
