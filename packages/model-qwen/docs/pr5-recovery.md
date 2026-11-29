# PR5 status and recovery

[PR5](https://github.com/para1lel/sglang.cpp/pull/5) pools GPU prefix state and measures AgentX at TP1 and TP2. The source, formal AgentX results, and hot synthetic results have distinct identities.

## Source and continuation

The long-term framework cap remains 30,000 maintained physical lines. Use the [framework code inventory](../../../docs/development.md#framework-code-size) for the census.

| Source | Git identity | Source and support lines | Embedded code lines | Total | Above 30,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| Published baseline before recovery | Commit `d24ce1408eec8b17391224010f758449fdcfc8e0`, tree `abc83213fc5e1da444fde62b6820e88bc68eda86` | 127,316 | 562 | 127,878 | 97,878 |
| Frozen PR5 measurement source | Commit `081d990bc1b170e69c16616f5c5d322ee14f6b8a`, tree `4990ee11d41dc6f357c48534429f3d71bd0c5f16` | 126,697 | 564 | 127,261 | 97,261 |
| Checkpoint transfer census | Commit `d249ca4681a9b0e7bc57bedaa24297594f99b8da`, tree `33261847ca49718931f15fdd5813801293928511` | 126,857 | 562 | 127,419 | 97,419 |
| Unadopted structural donor | Tree `a69bb3564e248158b94fe951631d97fc6f91831f` | 126,354 | 564 | 126,918 | 96,918 |

The [maintained code inventory](../../../docs/development.md#framework-code-size) at `d249ca46` records 459 fewer lines than the published baseline. Production fell from 73,519 to 73,209 and fixtures from 47,585 to 47,436. Embedded code stayed at 562 lines, gate code at 2,948, and tooling at 3,264. The source and support path count rose from 503 to 507. The census is `qualification/census/d249ca46.tsv`, SHA-256 `25179fe2f1d2b69b7ab124a89de0d9b5f9ebe65333b3d5cc55c1f5553e194024`.

The frozen source has 617 fewer maintained physical lines than the takeover baseline. It contains 73,050 production, 47,433 fixture, 2,948 gate, and 3,266 tooling lines. The census is `qualification/census/progress-081d990b.tsv`, SHA-256 `ccfa2285fc9798ec0be0eb42a95df5cc0aa1a343cb7927ba036d37247dc2adb1`.

The donor ledger records 72,754 production, 47,388 fixture, 2,948 gate, and 3,264 tooling lines. Its total is 960 lines below the published tree. The ledger uses the [maintained code inventory](../../../docs/development.md#framework-code-size).

The independent donor pre-commit gate failed with 273 diagnostics, including invalid declaration-only header definitions and broken documentation anchors. The offline Release build failed at `src/mxfp8_gqa.cu:227` because `CUDART_INF_F` expanded to undeclared `__int_as_float`. The donor remains a source of changes for porting.

The recovery root retains `qualification/precommit.log` and `qualification/offline-build.log`. The build log SHA-256 is `ececbcda0fae7c8bef7e0c66bac10029c57da9701ad3a3cdf50eb10ea19950e4`.

The full donor patch changes 217 paths with 6,919 additions and 7,845 deletions. Its SHA-256 is `21f3c88681dea4ca448615c680ce0b1187d87aac6ec87267eaec15753d0597e3`. It applies from `d24ce1408eec8b17391224010f758449fdcfc8e0` and reproduces the donor tree. The patch digest matches `git diff --binary --no-color` between those identities.

In the archive, find the patch and its `-ledger.tsv` under `artifacts/generalization/structural-d24ce.8UMbZWOW/`. The patch filename is `selected-suggestions-cuda-daemon-predicate-service-guides-graph-shapes-scheduler-fixtures-kv-identity-guides.patch`. The ledger SHA-256 is `7290f6e0568e6d7d18fa5fa4ab3dc6f466301a8e31012371056d2cb6344f2f40`. The corresponding `.rebased.patch` covers the final seven guide paths from tree `844a6e27625db5e6d212cdab936b9a32c61521bd`. Its SHA-256 is `4d71dcaf3ea5d624decb1a3549ac2ba5098d7af5640d56859e823d5e3edb0e77`. A loose copy of the full patch is in `preservation/donor/` beside `evidence/`.

### Inherited changes shipped in PR5

The original index and worktree layers affected 202 unique paths. The index modified 150 paths. The worktree layer had 196 modifications, two deletions, and four untracked paths. Of the 150 index paths, 134 matched superseded commit `839930dc09a5d3cc1af5f3a2b61554ba6abd00e5`. The other 16 had their intent in the published lineage. At 86 paths the worktree restored the published bytes.

The PR selected independent changes and retained the published implementations where inherited variants were superseded, regressive, or weakened assertions. The recovery root keeps `preservation/layer-lineage.tsv` and `preservation/layer-lineage-hunks.tsv` for path and hunk dispositions. The runtime selections are in `preservation/runtime-layer-dispositions.tsv`.

| Shipped effect | Commit |
| --- | --- |
| Reuse prefill tile counts and simplify graph selection | `469e19db2a4c817d4d052b86b6250d18e53f3560` |
| Consolidate completion lifecycle callbacks and report TP startup | `ac8bdd38208e3264825d68b4bd5b3f07bcef7247`, `0726266009234b9132a55011d1213f172fbfaca8` |
| Share GDN recurrence and prefill kernels, and transpose long GQA scores in shared memory | `a12b3a22671cb802512821176a40948d70ae536c`, `7221ec04cf2af3cdd01cc907d06b755ad6d34f11` |
| Transfer checkpoint data by rank | `d249ca4681a9b0e7bc57bedaa24297594f99b8da` |
| Match Anthropic keys without temporary strings and decode inline media through OpenSSL | `c05b8de63d1b956d184fb3a16869996569a9898a`, `d6bc382eedd9886a42ebee35bb9aec9ebd610ede` |
| Consolidate ranked prefix and pool fixture checks and fix device arena readback | `5134bbba71f206220e44be181a28cfe647d77d72`, `a74e33ba242388cad270df2a3770fccd919d13cf` |

For continuation, port a selected change onto the current PR branch. Run the affected build and behavioral gates against the resulting tree. Record a new inventory and use the resulting sealed Release image for a performance claim.

## Formal AgentX 256k results

See the [final PR5 comparison](agentx-256k.md#final-pr5-comparison) for the frozen seals, replay protocol, and native and vLLM comparisons.

The [recovery root](#recover-archived-evidence) stores takeover and fresh vLLM receipts under `ax/runs/final-controls/d24ce1408eec8b17391224010f758449fdcfc8e0/full/`, in `pr-tp1`, `pr-tp2`, `vllm-tp1`, and `vllm-tp2`. Final native arms use `ax/runs/final-candidate/081d990bc1b170e69c16616f5c5d322ee14f6b8a/full/pr-tp{1,2}/`.

Each completed arm records `commands.txt`, `execution.sha256`, `readiness.sha256`, `phase-times.tsv`, GPU ownership samples, raw client exports, the replay manifest, and `score.json`.

The six scores were reproduced byte-for-byte with the sealed scorer. The final rows use the same per-width replay, GPU reservation, and configured dispatch and grace as the freshly run controls.

| TP | Arm | `score.json` SHA-256 | `client/profile_export_raw.jsonl` SHA-256 |
| ---: | --- | --- | --- |
| 1 | Takeover | `43106f12cec7283e5bdbb89874402268db6af71f7e3ce985a33f966341c6add0` | `2aea2d4f816bb087bdb8d3cfdf5ae719dd6943c5f00c2fd6c70f2b68424b1865` |
| 1 | Final | `faf36be9434fe12d503613cb8179ed9d5ab1ba51c24f2c6bd4d733c02c2be27c` | `45f256869a370d271ff0a836bffd013a65c1f9908474df8d308972886de8dea9` |
| 1 | Pinned vLLM | `1debee5c8953ea13a68a3278efb6b0d3e8cbd9561c177550bdb4884573a7b326` | `5dc730c7ee819fea115f7d4422a483b1ad58d0bf2b680ba25c280b85ac590075` |
| 2 | Takeover | `d8d6a0d2901f2b1957a3de7ef4db191a9c545630417c02d3038bff7d71e2e388` | `f0a4827053706ccdb405443f97abe6e843164ba293a4b8621fcc812df447caa4` |
| 2 | Final | `4077f247b76467b55de1deb850aa31ab3a5fbce60f44fd354c381fb16776c0c7` | `e884f46cc3bbf5b9e3aa798df93b6361efec8e34275f2ece9a8f35b2bfa5bca7` |
| 2 | Pinned vLLM | `607583a43cd9e9e50f4292c6f64046f44e9f953a3336ae079d0a6104b8eb4393` | `0cdf96ab1d128345e333e609fd71f5f29e0d914f087b688e891b6bd40eeedd07` |

### Archived formal comparison

The archived native image is commit `b0596c25eab50dfbe4b5a340da3a06f84f89b339`, tree `b250c6c96860e860ca4983d78c9b2bac02e6e06f`. Its executable SHA-256 is `59748dd6424d97019d49360fe42d87ea9d6aaaf5472ed98cdfc19b41a3a806d8`. The vLLM reference is `81a8cb063e6247fe254d7caf7e98a6691d71022a`.

| TP | Engine | P90 output tokens/s/user | Input tokens/s/chip | Output tokens/s/chip | Actual KV hit | Theoretical KV hit | Finalized / sent |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Native + LMCache | 15.92 | 32,105.11 | 280.34 | 89.62% | 96.06% | 700 / 700 |
| 1 | vLLM + Simple KV Offload | 53.66 | 39,992.77 | 365.52 | 94.24% | 95.94% | 837 / 837 |
| 2 | Native + LMCache | 11.86 | 21,646.81 | 188.91 | 89.76% | 95.76% | 794 / 795 |
| 2 | vLLM + Simple KV Offload | 53.05 | 36,530.15 | 331.35 | 94.83% | 96.32% | 1,260 / 1,260 |

Each run used 1,800 seconds of dispatch, a 262,144-token context, a 32,768-token batch limit, and eight clients per GPU. The runs used different effective sampling defaults. Scores use each run's finalized cohort and observation span. [Protocol, counters, and receipt digests](agentx-256k.md#run-receipts)

Earlier native results are historical. Commit `fad939383840a545e03ae2d2fe17277b52403cf3` measured P90 13.47 at TP1 and 11.06 at TP2. Commit `bdaec36dbb985edd57e54b3565315ba321290a23` measured 12.67 and 9.09. The latter's repair reduced second-wave peer memory growth from 4,812 MiB to zero in the matched regression. The comparison reports are `artifacts/agentx-256k/pr-final.md` and `artifacts/agentx-256k/kvfix/pr-final-results.md`.

The four formal arms were restored and rescored from the archive. The scores matched, with only the output path fields changing after relocation.

## 90-second AgentX replay diagnostic

Native commit `7221ec04cf2af3cdd01cc907d06b755ad6d34f11` used Release executable SHA-256 `9d0b9f10c936c20e90cec3b76190e662dd94bd553ff2893a97b5bb5473285ec5`. The four arms replayed AgentX turns with 90 seconds of dispatch and `--unsafe-override`. The harness marked them ineligible for submission. The 1,800-second qualification remains the formal result.

| Arm | P90 output tokens/s/user | Input tokens/s/chip | Output tokens/s/chip | Actual KV hit | Finalized / sent |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pr-tp1` | 149.92 | 9,182.63 | 124.75 | 94.03% | 11 / 11 |
| `vllm-tp1` | 79.28 | 7,782.51 | 111.61 | 85.32% | 10 / 10 |
| `pr-tp2` | 77.21 | 17,060.65 | 184.96 | 92.32% | 40 / 40 |
| `vllm-tp2` | 135.33 | 18,515.84 | 200.79 | 92.04% | 41 / 41 |

All finalized turns had profiling, timestamps, trace blocks, token usage, and cache usage. All four arms had zero errors and context-overflow skips.

The TP2 join used 32 unique turns matched by conversation ID, turn index, and agent depth. Completion lengths matched in all 32 pairs. Median prompt length was 92,533 tokens for both engines, and paired cache-hit mass was 93.67% native and 93.70% vLLM. Native median first-token latency was 518.26 ms versus 297.33 ms. Median end-to-end latency was 2,955.12 ms versus 1,700.67 ms.

In the 16-lane synthetic TP2 wave with 67,968 input IDs, native `ac8bdd38` reached 625.69 output IDs/chip-s and fresh pinned vLLM reached 511.50. The fresh vLLM wave had a longer completion tail than its archived counterpart. In the 32 matched AgentX TP2 turns, native took longer to emit the first token and to finish.

The sustained fixture receipts are `sustained/{pr,vllm}-tp2/tail-cells/agents16-checkpoint/hot-summary.json` under `ax/runs/sustained-ac8bdd38-b/ac8bdd38208e3264825d68b4bd5b3f07bcef7247/` in the recovery root.

The replay directory also contains `tp2-turn-join.json`, SHA-256 `cc5a1c72e163627a6d6eb558b2aef4cca19e18d3b06e01f3d8ef3db452ea2d5a`. `ax/pair-replays.py` reproduces the join using the sealed `7221ec0` scorer's finalized-usage filter.

The replay receipts are under `ax/runs/replay90-7221ec0-c/7221ec04cf2af3cdd01cc907d06b755ad6d34f11/prefix/`. Within each arm directory, `score.json` and `client/profile_export_raw.jsonl` have the following SHA-256 digests.

| Arm | Score SHA-256 | Raw export SHA-256 |
| --- | --- | --- |
| `pr-tp1` | `960aef97a6bd15dbcf30729edd2bc0a0acb78c50b7936d3d89045b515b9067a5` | `51c584ddc319c3eb1e33af96ff313dce270ad3063f432372eee6665cc24088a7` |
| `vllm-tp1` | `75b750bdfd59f1fe6327441d6e10d4a2bf80c8356fc382f2572d2211f9a5660f` | `3f0c15df83da46091db631a09b35d936d801bc5a6d7304f9b109142d22cf8209` |
| `pr-tp2` | `58c254a000e348c7a9007d74482816e3850e4873807a7017f2a799c4cac0fff0` | `5a139975eb538c8c31bef0b8f4bcb72fec454484145fecb67f02f2fe0006ad06` |
| `vllm-tp2` | `8b1de6e7c132d10d7297daf9592b0c0ba030c49ba3f130282b0648ea510cbee5` | `432f63ec55758c1c61467debe8acfefb92f96b4ca6ff809c247a28cb64b02603` |

## Hot TP2 evidence and follow-up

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

The shared-memory score transpose shipped in `7221ec04cf2af3cdd01cc907d06b755ad6d34f11`. Paired B200 operator checks covered uniform and mixed lengths, with zero FP64 tolerance failures in the exact-KV control. Their receipt manifest is `qualification/layer-runtime-tp2/transpose-evidence.sha256`.

A separate graph-enabled TP2 hot qualification completed on the same commit. Its `hot.passed` and `release-receipt.txt` are under `ax/runs/nsys45-7221ec0/`, in the commit's `hot/pr-tp2/` directory.

The historical decision record links the original raw-ID receipts. For a fresh paired native and pinned vLLM packet comparison, reuse plan SHA-256 `dbdda1061af39ebbf3f5390915bbc787a89efba2e9403104d3552d36106a72f7`.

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

The recovery root is `/data1/shared/dongwu.chen/cache/sglang-pr5-recovery.zm21jPzR` on the recovery host. Follow `evidence/RESTORE.txt` there. The archives retain the original `artifacts/` paths. Raw logs, weights, and private replay inputs are outside Git.

The verified `evidence/SHA256SUMS` manifest covers 12 archives. Its SHA-256 is `085d5aea6fcb651106c50ad6f2415e61353494ec2d117860013e47fdd4329911`. Verification covered all archive streams, 47 tracked refs, 157 private indexes, and 11 linked worktrees.

| Evidence | Archive in `evidence/` |
| --- | --- |
| Formal native campaign and Release manifest | `b0596c25-official-release-and-agentx.tar.zst` |
| Pinned vLLM runs and first native report | `agentx-primary-runs.tar.zst` |
| Historical native evidence, including the KV repair report | `agentx-256k-selective.tar.zst` |
| Hot receipts, operator traces, and structural donor patch and ledger | `generalization-selective.tar.zst` |
| Measured hot executable and seal | `pr5-measured-release.tar.zst` |
| Supplemental measured Release manifest members | `pr5-measured-manifest-members.tar.zst` |
| Inherited source patches and adoption snapshot | `pr5-adoption.tar.zst` |
| Ordered review records | `reviews-replay.tar.zst` |

The native formal archive SHA-256 is `aeb24045dfbd1d28b70f617c6f7732fe62742c50e15da4f514b1e8385961c236`. The primary-runs archive SHA-256 is `a868aec132ced2465ae1a321c9ace818e67c71aa67dac7509ccf1a8a2caf51a4`.

1. Check the SHA-256 of `evidence/SHA256SUMS` against the manifest digest above.
2. From `evidence/`, run `sha256sum --strict -c SHA256SUMS`.
3. List the member paths with `tar --zstd -tf ARCHIVE`.
4. Extract required members into an empty directory outside the repository.
5. Check the restored receipt against the SHA-256 recorded here or in the benchmark report.

Use `tar --zstd -xf ARCHIVE -C DESTINATION MEMBER...` for selective extraction. If a digest differs, stop using that copy and locate the matching archive.

For archived formal rescoring, restore the historical native and pinned vLLM archives into the same scratch root. Use the native campaign's `score-run.py` and the archived vLLM scorer at `artifacts/agentx-256k/scoring/score.py`.
