# PR5 status and recovery

[PR5](https://github.com/para1lel/sglang.cpp/pull/5) pools GPU prefix state. This record preserves its source census, inherited changes, and standalone long GQA operator evidence. See the [AgentX results](agentx-256k.md#timed-agentx-results) for HBM-only serving measurements.

## Source and continuation

These historical censuses predate the plugin layout. The last column measures the excess under the former repository-wide cap. [Current plugin limit](../../../docs/development.md#plugin-code-size)

| Source | Git identity | Source and support lines | Embedded code lines | Total | Above former 30,000-line cap |
| --- | --- | ---: | ---: | ---: | ---: |
| Published baseline before recovery | Commit `d24ce1408eec8b17391224010f758449fdcfc8e0`, tree `abc83213fc5e1da444fde62b6820e88bc68eda86` | 127,316 | 562 | 127,878 | 97,878 |
| Frozen PR5 source census | Commit `081d990bc1b170e69c16616f5c5d322ee14f6b8a`, tree `4990ee11d41dc6f357c48534429f3d71bd0c5f16` | 126,697 | 564 | 127,261 | 97,261 |
| Checkpoint transfer census | Commit `d249ca4681a9b0e7bc57bedaa24297594f99b8da`, tree `33261847ca49718931f15fdd5813801293928511` | 126,857 | 562 | 127,419 | 97,419 |
| Unadopted structural donor | Tree `a69bb3564e248158b94fe951631d97fc6f91831f` | 126,354 | 564 | 126,918 | 96,918 |

The checkpoint transfer census at `d249ca46` records 459 fewer lines than the published baseline. Production fell from 73,519 to 73,209 and fixtures from 47,585 to 47,436. Embedded code stayed at 562 lines, gate code at 2,948, and tooling at 3,264. The source and support path count rose from 503 to 507. The census is `qualification/census/d249ca46.tsv`, SHA-256 `25179fe2f1d2b69b7ab124a89de0d9b5f9ebe65333b3d5cc55c1f5553e194024`.

The frozen source has 617 fewer maintained physical lines than the takeover baseline. It contains 73,050 production, 47,433 fixture, 2,948 gate, and 3,266 tooling lines. The census is `qualification/census/progress-081d990b.tsv`, SHA-256 `ccfa2285fc9798ec0be0eb42a95df5cc0aa1a343cb7927ba036d37247dc2adb1`.

The donor ledger records 72,754 production, 47,388 fixture, 2,948 gate, and 3,264 tooling lines. Its total is 960 lines below the published tree.

The independent donor pre-commit gate failed with 273 diagnostics, including invalid declaration-only header definitions and broken documentation anchors. The offline Release build failed at `src/mxfp8_gqa.cu:227` because `CUDART_INF_F` expanded to undeclared `__int_as_float`. The donor remains a source of changes for porting.

The recovery root retains `qualification/precommit.log` and `qualification/offline-build.log`. The build log SHA-256 is `ececbcda0fae7c8bef7e0c66bac10029c57da9701ad3a3cdf50eb10ea19950e4`.

The full donor changed 217 paths with 6,919 additions and 7,845 deletions against the published baseline.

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
| Fix device arena readback | `a74e33ba242388cad270df2a3770fccd919d13cf` |

For continuation, port a selected change onto the current PR branch. Run the affected build and behavioral gates against the resulting tree. Record a new inventory and use the resulting sealed Release image for a performance claim.

## Long GQA operator evidence

| Long GQA change | Evidence | Decision |
| --- | --- | --- |
| Exact finite MXFP8 KV conversion | 508.513 → 496.458 µs at TP2 W16 near 68K, with exact caller and FP64 controls | Keep the shipped conversion. |
| Producer overlap | 509.135 → 626.202 µs at TP2 W16/67,968 | Reject this implementation. |
| 128-key tiles | 496.288 → 610.168 µs at the same point | Reject this layout. |
| CTA grid reordering | Equal-length W16 improved 1.34–1.66%. Heterogeneous W16 case 2 regressed 15.29–16.09%. | Keep the existing order. |
| FP16 value-product substitution | All 165,888 held-out outputs exceeded the FP64 envelope. Representative relative error was about 24.8%. | Reject on numerical error. |

The shared-memory score transpose shipped in `7221ec04cf2af3cdd01cc907d06b755ad6d34f11`. Paired B200 operator checks covered uniform and mixed lengths, with zero FP64 tolerance failures in the exact-KV control. Their receipt manifest is `qualification/layer-runtime-tp2/transpose-evidence.sha256`.

## Review evidence

The ordered 50-revision review starts from base `3813c20f53a27f31dadb5698ef3d319af25f4b99`. Its selected range runs from `6661788d8f75dd0bf8d29215bd8208ba3918c85f` through `ea1cc571b365de5ca1fd71191696cd7360e83e52`, tip tree `04aff1b9fbe09c56f2131a9bb67dfce4aeddf399`. The selection digest is `3d33f8f3a4a6d69617861446e1e061188c3ac97f370b049b301ef52877e464fa`.

Two archived diagnostics reached `Sample target verification packet: invalid argument` with sampled row 13, 12 staging slots, and no scalar scratch. They exercised TP1 graph and TP2 eager paths. Successor `0c69f6d354ed3044cfcff897dfa7a61c8a4c0782` supplies a staging-slot fallback. [Lesson L016](lessons.md#l016--a-sampled-packet-tail-needed-scalar-scratch)

The archive path is `artifacts/reviews/agentx-generalization-batch-1/`. The `report.md` SHA-256 is `b3c581c4aac34c2683ed40c7d28258e293be6f85185a15f17469454c1ee4c9d2`. The `batch.json` SHA-256 is `9cbc462bee9834a02acebb61154bea5b81296e2c6ba6751ab896fcc703ffd635`.

## Recover archived evidence

The recovery root is `/data1/shared/dongwu.chen/cache/sglang-pr5-recovery.zm21jPzR` on the recovery host. The archives retain the original `artifacts/` paths. Raw logs and weights are outside Git.

The verified `evidence/SHA256SUMS` manifest covers 12 archives. Its SHA-256 is `085d5aea6fcb651106c50ad6f2415e61353494ec2d117860013e47fdd4329911`. Verification covered all archive streams, 47 tracked refs, 157 private indexes, and 11 linked worktrees.

| Evidence | Archive in `evidence/` |
| --- | --- |
| Operator traces | `generalization-selective.tar.zst` |
| Inherited source patches and adoption snapshot | `pr5-adoption.tar.zst` |
| Ordered review records | `reviews-replay.tar.zst` |

1. Check the SHA-256 of `evidence/SHA256SUMS` against the manifest digest above.
2. From `evidence/`, run `sha256sum --strict -c SHA256SUMS`.
3. List the member paths with `tar --zstd -tf ARCHIVE`.
4. Extract required members into an empty directory outside the repository.
5. Check the restored receipt against the SHA-256 recorded here or in the benchmark report.

Use `tar --zstd -xf ARCHIVE -C DESTINATION MEMBER...` for selective extraction. If a digest differs, stop using that copy and locate the matching archive.
