# PR5 status and recovery

[PR5](https://github.com/para1lel/sglang.cpp/pull/5) pools GPU prefix state and measures AgentX at TP1 and TP2. The source, formal AgentX results, and hot synthetic results have distinct identities.

## Source and continuation

| Source | Git identity | Source and support lines | Embedded code lines | Total | Above 30,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| Published benchmark branch | Commit `d24ce1408eec8b17391224010f758449fdcfc8e0`, tree `abc83213fc5e1da444fde62b6820e88bc68eda86` | 127,316 | 562 | 127,878 | 97,878 |
| Unadopted structural donor | Tree `a69bb3564e248158b94fe951631d97fc6f91831f` | 126,354 | 564 | 126,918 | 96,918 |

The donor ledger records 72,754 production, 47,388 fixture, 2,948 gate, and 3,264 tooling lines. Its total is 960 lines below the published tree. The ledger uses the [maintained code inventory](development.md#framework-code-size).

The independent donor pre-commit gate failed with 273 diagnostics, including invalid declaration-only header definitions and broken documentation anchors. The offline Release build failed at `src/mxfp8_gqa.cu:227` because `CUDART_INF_F` expanded to undeclared `__int_as_float`. The donor remains a source of changes for porting. The formal and hot results below apply to their measured images.

The recovery root retains `qualification/precommit.log` and `qualification/offline-build.log`. The build log SHA-256 is `ececbcda0fae7c8bef7e0c66bac10029c57da9701ad3a3cdf50eb10ea19950e4`.

The full donor patch changes 217 paths with 6,919 additions and 7,845 deletions. Its SHA-256 is `21f3c88681dea4ca448615c680ce0b1187d87aac6ec87267eaec15753d0597e3`. It applies from the published commit in the table and reproduces the donor tree. The patch digest matches `git diff --binary --no-color` between those identities.

In the archive, find the patch and its `-ledger.tsv` under `artifacts/generalization/structural-d24ce.8UMbZWOW/`. The patch filename is `selected-suggestions-cuda-daemon-predicate-service-guides-graph-shapes-scheduler-fixtures-kv-identity-guides.patch`. The ledger SHA-256 is `7290f6e0568e6d7d18fa5fa4ab3dc6f466301a8e31012371056d2cb6344f2f40`. The corresponding `.rebased.patch` covers the final seven guide paths from tree `844a6e27625db5e6d212cdab936b9a32c61521bd`. Its SHA-256 is `4d71dcaf3ea5d624decb1a3549ac2ba5098d7af5640d56859e823d5e3edb0e77`. A loose copy of the full patch is in `preservation/donor/` beside `evidence/`.

For continuation, apply a selected change on a clean branch at the published commit. Run the affected build and behavioral gates against the resulting tree. Record that tree with a new inventory. For a new performance claim, measure its sealed Release image.

## Formal AgentX 256k results

The formal native image is commit `b0596c25eab50dfbe4b5a340da3a06f84f89b339`, tree `b250c6c96860e860ca4983d78c9b2bac02e6e06f`. Its executable SHA-256 is `59748dd6424d97019d49360fe42d87ea9d6aaaf5472ed98cdfc19b41a3a806d8`. The vLLM reference is `81a8cb063e6247fe254d7caf7e98a6691d71022a`.

| TP | Engine | P90 output tokens/s/user | Input tokens/s/chip | Output tokens/s/chip | Actual KV hit | Theoretical KV hit | Finalized / sent |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Native + LMCache | 15.92 | 32,105.11 | 280.34 | 89.62% | 96.06% | 700 / 700 |
| 1 | vLLM + Simple KV Offload | 53.66 | 39,992.77 | 365.52 | 94.24% | 95.94% | 837 / 837 |
| 2 | Native + LMCache | 11.86 | 21,646.81 | 188.91 | 89.76% | 95.76% | 794 / 795 |
| 2 | vLLM + Simple KV Offload | 53.05 | 36,530.15 | 331.35 | 94.83% | 96.32% | 1,260 / 1,260 |

Each run used 1,800 seconds of dispatch, a 262,144-token context, a 32,768-token batch limit, and eight clients per GPU. The runs used different effective sampling defaults. Scores use each run's finalized cohort and observation span. [Protocol, counters, and receipt digests](agentx-256k.md#run-receipts)

Earlier native results are historical. Commit `fad939383840a545e03ae2d2fe17277b52403cf3` measured P90 13.47 at TP1 and 11.06 at TP2. Commit `bdaec36dbb985edd57e54b3565315ba321290a23` measured 12.67 and 9.09. The latter's repair reduced second-wave peer memory growth from 4,812 MiB to zero in the matched regression. The comparison reports are `artifacts/agentx-256k/pr-final.md` and `artifacts/agentx-256k/kvfix/pr-final-results.md`.

The four formal arms were restored and rescored from the archive. The scores matched, with only the output path fields changing after relocation.

## Hot TP2 and the next check

The measured native tree was `504d2959d038c2f54b9f820fe88a408a47bfe138`. Its live executable SHA-256 is `2ba902d0c540fbd7a340b6660357349f30968ab73747c4b1d1184af35ed26e32`. Its release seal is `8f5c9847f2a768430e6afe84ac4af39a3653b0e775ffb65eb42d7a459cdfff0b`. The native and pinned vLLM runs paired the same ordered B200 GPUs and CPU placement. They used 16 lanes, 67,968 input IDs, 512 emitted IDs per lane, MTP4, and sampling `1.0/20/0.95`. Both completed an eight-lane, 128-output conditioning wave before the timed wave.

| Client measure | Measured native | Pinned vLLM |
| --- | ---: | ---: |
| Output IDs/chip-s | 606.18 | 700.25 |
| Whole wave, ms | 6,757.053 | 5,849.310 |
| Last first ID to first completion, ms | 2,381.427 | 1,695.107 |
| First to last completion, ms | 1,939.150 | 1,398.877 |
| Hot input cache hits per lane | 64,896 | 63,232 |

The native rate deficit was 13.43%. The timed wave was untraced. The hot decision record identifies the measured binaries and links the raw SSE, counters, and earlier diagnostic traces. Its archive path is `artifacts/generalization/mini-compare/sustained-tp2-d24ce140-decision.md`. Its SHA-256 is `aa387f2998f7875e4005607ff7467e6fa156fef1c335731162869daf420a4c29`.

Two older matched 80-row packet comparisons put long target GQA first for investigation. Native ranks took 8.659/8.645 ms versus pinned 4.932/4.930 ms in one comparison. The other measured 8.244 ms native versus 4.938 ms pinned in the joint GQA activity. The earlier isolated reader issued 512 CTAs versus 128 and read 1.150 GB versus 1.116 GB. These traces guide diagnosis of the gap. The measured hot wave provides no per-packet device attribution.

| Long GQA change | Evidence | Decision |
| --- | --- | --- |
| Exact finite MXFP8 KV conversion | 508.513 → 496.458 µs at TP2 W16 near 68K, with exact caller and FP64 controls | Keep the shipped conversion. |
| Producer overlap | 509.135 → 626.202 µs at TP2 W16/67,968 | Reject this implementation. |
| 128-key tiles | 496.288 → 610.168 µs at the same point | Reject this layout. |
| CTA grid reordering | Equal-length W16 improved 1.34–1.66%. Heterogeneous W16 case 2 regressed 15.29–16.09%. | Keep the existing order. |
| FP16 value-product substitution | All 165,888 held-out outputs exceeded the FP64 envelope. Representative relative error was about 24.8%. | Reject on numerical error. |

The hot decision record links the operator receipts. Reuse the frozen raw-ID plan SHA-256 `dbdda1061af39ebbf3f5390915bbc787a89efba2e9403104d3552d36106a72f7` on the next sealed Release image.

1. Match the hot fixture, conditioning, rank order, affinity, sampler, admission limits, and cache-hit controls.
2. Save the ordinary untraced timing and its release receipt.
3. Capture one approximately 650 ms diagnostic gate during the middle of a separate wave.
4. Keep complete rank-aligned 80-row packets and the later lane-retirement ledger.
5. Compare long GQA time per matched packet and verifier rows per committed ID.

A repeated GQA gap at stable commit yield favors long-reader work. Extra rows per committed ID favor proposal yield and packet packing. A gap after the full-width interval directs investigation to lane retirement and publication.

## Review evidence

The ordered 50-revision review starts from base `3813c20f53a27f31dadb5698ef3d319af25f4b99`. Its selected range runs from `6661788d8f75dd0bf8d29215bd8208ba3918c85f` through `ea1cc571b365de5ca1fd71191696cd7360e83e52`, tip tree `04aff1b9fbe09c56f2131a9bb67dfce4aeddf399`. The selection digest is `3d33f8f3a4a6d69617861446e1e061188c3ac97f370b049b301ef52877e464fa`.

Two archived diagnostics reached `Sample target verification packet: invalid argument` with sampled row 13, 12 staging slots, and no scalar scratch. They exercised TP1 graph and TP2 eager paths. Successor `0c69f6d354ed3044cfcff897dfa7a61c8a4c0782` supplies a staging-slot fallback. [Lesson L016](lessons.md#l016--a-sampled-packet-tail-needed-scalar-scratch)

The archive path is `artifacts/reviews/agentx-generalization-batch-1/`. The `report.md` SHA-256 is `b3c581c4aac34c2683ed40c7d28258e293be6f85185a15f17469454c1ee4c9d2`. The `batch.json` SHA-256 is `9cbc462bee9834a02acebb61154bea5b81296e2c6ba6751ab896fcc703ffd635`.

## Recover archived evidence

Use the `evidence/` directory in the external PR5 recovery root. Its archives retain the original `artifacts/` paths. Raw logs, weights, and private replay inputs are outside Git.

| Evidence | Archive in `evidence/` |
| --- | --- |
| Formal native campaign and Release manifest | `b0596c25-official-release-and-agentx.tar.zst` |
| Pinned vLLM runs and first native report | `agentx-primary-runs.tar.zst` |
| Historical native evidence, including the KV repair report | `agentx-256k-selective.tar.zst` |
| Hot receipts, operator traces, and structural donor patch and ledger | `generalization-selective.tar.zst` |
| Measured hot executable and seal | `pr5-measured-release.tar.zst` |
| Inherited source patches and adoption snapshot | `pr5-adoption.tar.zst` |
| Ordered review records | `reviews-replay.tar.zst` |

The native formal archive SHA-256 is `aeb24045dfbd1d28b70f617c6f7732fe62742c50e15da4f514b1e8385961c236`. The primary-runs archive SHA-256 is `a868aec132ced2465ae1a321c9ace818e67c71aa67dac7509ccf1a8a2caf51a4`.

1. Verify the selected archive against `evidence/SHA256SUMS`.
2. List the member paths with `tar --zstd -tf ARCHIVE`.
3. Extract required members into an empty directory outside the repository.
4. Check the restored receipt against the SHA-256 recorded here or in the benchmark report.

Use `tar --zstd -xf ARCHIVE -C DESTINATION MEMBER...` for selective extraction. If a digest differs, stop using that copy and locate the matching archive.

For formal rescoring, restore the formal native and pinned vLLM archives into the same scratch root. Use the native campaign's `score-run.py` and the archived vLLM scorer at `artifacts/agentx-256k/scoring/score.py`.
