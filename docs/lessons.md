# Development lessons

Active engineering lessons consolidated from root and package reviews. Merge recurrences under the existing ID and keep raw run records under `artifacts/`.

## L001 · Header placement
Local includes hid nine headers outside `include/sglang/`. Keep all native headers under `core/include/` or `packages/<name>/include/` and declaration-only (including `.ipp`/`.tpp`); pre-commit checks every indexed header path ([rules](development.md#native-header-placement)).

## L002 · Remapped KV pages
Prefix store/restore previously assumed identity logical-to-physical page maps and failed when logical page 0 sat at physical page 1. Gather on store and scatter on restore through one physical page-map reader; test independent source/destination permutations across all four KV planes and untouched tails.

## L003 · Patch and anchor provenance
Composed patches left stale and blank code anchors after layout edits. Record base commit, ordered patch digests, and resulting tree before qualification; prefer plain backticked paths over fragile line anchors in docs.

## L004 · Finite-input NaNs in page-parallel GQA
At 1,536 visible tokens, finite inputs overflowed FP32 QK scores or page-local value sums in eager and graph modes while ordered/FP64 replay stayed finite. Keep merge guards routing affected head/channel tiles to ordered replay in both eager and graph regressions.

## L005 · HTTP request parsing on the accept thread
A stalled HTTP body previously blocked `/health` and completions on the accept thread. Drive incomplete readers from a single non-blocking poll loop, verify HTTP 200 replies while one reader stalls, and confirm shutdown joins and discards incomplete readers.

## L006 · FP16 operand loss in split GQA
FP16 narrowing lost small Q channels against large K values and dropped weighted V operands. Keep BF16 Q and decoded KV, FP32 accumulation, and per-head FP64 replay on unsafe range; verify with `gqa-split-fp64-check` on B200.

## L007 · Singleton route parity
Singleton graph attention diverged from eager when capture selected a different operator. Keep identical singleton dispatch before and after eligible launch rejection, and verify slot 31, replacement, rejection, and width-2 replay bitwise against eager.

## L008 · Buffered tokens suppress SSE keepalives
Pending decode steps can buffer tokens without writing SSE bytes, stalling clients past 15 s. Measure the 15 s keepalive deadline from the last successful socket write and verify with `check_stream_keepalive_cpu.py`.

## L009 · Terminal error during first packed decode setup
Packed decode setup previously swallowed terminal CUDA failures and fell back to legacy dispatch. Only clean allocation OOM may retry after error checks and cleanup; select an eligible bucket before requesting packed scratch.

## L010 · Rejected packed winner pin release
A deleter that only logged a failed `cudaFreeHost` leaked the pinned winner buffer. Transfer ownership to batch execution, drain the stream and destroy graphs before freeing, and keep failed releases eligible for deferred retry.

## L011 · Saved benchmark counts concealed mismatched controls
Aggregate numbers hid differences in GPUs, inputs, draft policy, and actual dispatch routes. Bind every benchmark result to physical GPU UUIDs, executable/dependency hashes, effective `/server_info` settings, dispatch counters, and exact scored cohorts ([performance standard](performance.md#agentx-performance-standard)).

## L012 · Manual CUDA launch arguments drifted from the kernel signature
Adding `split_end` to `exact_scores_kernel` left a manual 5-argument launch in chunked drafting that crashed at runtime. Derive host argument packs directly from the typed kernel function pointer so signature drift fails at compile time.

## L013 · Shared HTTP cache fixture changes missed public runners
Changing `server_policy` in a shared HTTP fixture from an integer to a Boolean broke the batch lifecycle runner before its first request. Trace all imports and callers when altering shared fixtures and test every affected public entry point.

## L014 · Score scratch limits hid graph fallback
TP1 MTP verification silently fell back to eager above 5,120 rows (40 pages in the 248,320-element logits buffer), and TP2 had a separate 256-position gate and independent `tp_verification_graphs` flag. Test graph capture and warm replay below, at, and above every scratch limit through 262,144 tokens, verifying actual launch masks.

## L015 · Target parallelism hid rank 0 drafting
TP2 previously ran target layers on both ranks while keeping MTP weights, draft KV, and proposals on rank 0. Verify weight ownership, proposal, acceptance/repair, and committed KV on every rank separately from target topology.

## L016 · A sampled packet tail needed scalar scratch
A 13-row mixed MTP packet with 12 staging slots and no scalar scratch passed a null pointer to `cudaMemsetAsync`. Reuse one complete staging slot on the same stream for tail rows, reject missing scratch before enqueue, and verify with `sampling-check`.

## L017 · Golden generation missed held-out score failures
A DeepSeek build passed golden generation yet failed held-out logprobs because a single byte flip in layer-8 compressed KV cascaded into 342–1,033 attention changes; comparing against a slow native path instead of vLLM FlashMLA also misled audits. Pin independent high-precision or upstream references at quantized/routing boundaries and teacher-force held-out top-20 logprob checks (`production_oracle.py`, [acceptance](deepseek-v41-agentx.md#numerical-acceptance)).

## L018 · Eager decode tuning preceded graph qualification
DeepSeek DEP4 tuned `--eager` before qualifying fixed-size CUDA graph buckets while vLLM ran `FULL_AND_PIECEWISE`. Qualify small capture buckets early with stable addresses, live-row-only KV/RNG/EP updates, eager fallback, and matched `cudaGraphLaunch` replay vs. eager comparisons.

## L019 · Native serving hid build and link dependencies
DeepSeek served in C++ while still invoking Python/CuTe DSL at build time, building external attention sources, and linking cuBLAS directly in the model plugin. Audit configure, build, link, install, and runtime dependencies from a clean independent install before qualification.

## L020 · A profiler session held GPU leases after timeout
A timed-out `nsys` session inherited all eight GPU ordinal/UUID lease FDs, blocking requalification even at 0 MiB / 0% GPU utilization. Close unneeded lease FDs in profiler children, shut down leaked sessions (`nsys shutdown --session=... --kill=none`), and verify nonblocking lease reacquisition separately from device occupancy.

## L021 · Row pitch limited operator alignment
DeepSeek vision patch projection uses 588 BF16 elements/row (1,176 B pitch), leaving odd rows 8-byte aligned. Choose producer row pitch (e.g., 592 BF16 / 1,184 B) or prepack reusable operands to match the fastest aligned operator while zero-filling and masking padding.

## L022 · Width guards hid slower operators
Narrow width guards sent DeepSeek DSpark W60 WO-B to a slow generic path (788 µs) and caused target W64/W72 buckets to miss retained attention; reusing padded W96 cut median cycle time 9.6–11.8%. Trace producer, consumer, and stream dispatch, compare padded graph reuse before adding widths, and remove confirmed slow fallthroughs.

## L023 · Codebase compression introduced silent kernel and cache regressions
Compressing kernels and cache helpers dropped `__shared__` before `alignas(...)` (16-byte shared-memory OOB writes in `text_normalization.cu` and `gdn_chunk.cu`), inverted the `!st.auto_ckpts` GDN checkpoint loan guard, and risked `ReplaySSM` `window < DR` ring overruns alongside HTTP wire regressions (duplicate `[DONE]`, unbracketed `output_ids`, narrow `/v1/score` integer parsing). Enforce ring geometry with `static_assert(window >= DR)`, run `compute-sanitizer --tool memcheck` after kernel refactors, and run `tests/test_http_api_contract.py` against live servers before qualification (`e916eea9`, `a675249c`).

## L024 · Single-rank DEP4 prefills stalled decode behind EP barriers
In lock-step DEP4 waves, one rank running a long prefill stalled all other ranks' decode lanes behind EP collective barriers; full-60m C64 output also hit AgentX's `~13.53 s` closed-loop client think-time ceiling (`avg_active_concurrency ~ 21/64`). The historical fix used 2,048 mixed and 8,192 pure prefill rows, shorter jobs first and decode-only waves (`0d05732f`, `0f2a85e0`, `187cc6f3`). Separate wave efficiency from client think time.

## L025 · Fitting prefill chunks bypassed the fairness limit

**Corrected in the planner.** Inspect `oldest_after_exact_limit` in `git show 9c76bd2e:packages/inference-engine/tests/dep_wave.cpp`. The expected schedule admits 16,384 younger rows while charging 8,192. Fitting completions escaped the limit. One residual row could erase a job’s full charge.

For each runnable predecessor, the [mixed planner](architecture.md#deepseek-v41-flash) enforces `2B ≤ 65,536 + S`. `B` counts younger rows planned ahead of it. `S` counts its committed prefill rows. Without service, at most 32,768 younger rows can pass. Exercise saturated predecessors, continuous arrivals, one-row progress and failed decode reservations in `tests/test_dep_wave.py`.

At ≥36 decode lanes, two heavy ranks skip the extra prefill hold. `6fa43988` required three. Decode debt still takes precedence. With 16–35 decode lanes, planning over 1,024 prefill rows on any rank incurs one decode-only wave.

**[Screen failed](deepseek-v41-agentx.md#dep4-gateway-screen).** `d804ae8f5f` finalized 6,787 turns without profiling errors. Drain cancelled three requests. With 8,192 initial bypass rows, waits over 20 s fell from seven to three versus `68345b85a1`. Interactivity fell 4.47%. 6,608 turns matched cached and output counts.

| Uncached control tokens | Turns | P90 TTFT (ms), control → candidate |
| --- | ---: | ---: |
| 4,097–8,192 | 684 | 996 → 3,022 |
| 8,193–16,384 | 329 | 6,412 → 4,819 |

All 110 turns slowing by over one second in the first cohort overlapped an acknowledged same-rank request awaiting first content. Timestamps cannot reveal wave order or debt. Compare both cohorts alongside [long-job progress and decode pacing](performance.md#dep4-latency-diagnostic).

## L026 · Daemon liveness concealed loss of disk service

**Corrected in the daemon.** Inspect `git show 9c76bd2e:packages/kvcache-lmcache/tools/sglang_lmcache_v059.py` at `_spill_loop`. An exception during disk completion could terminate only the spill thread. The supervisor could still see a live daemon.

Distinguish completed errors from uncertain buffer ownership. Keep leases until completion or worker shutdown. Run `pixi run python -m pytest -q tests/test_lmcache_pressure.py -k fatal_spill`. Require failed admission and [lost readiness](development.md#plugin-boundaries-and-verification) before polling statistics. Fatal exit bypasses locks and logging. A DRAM hit cannot expose spill failure.
