# DeepSeek-V4.1-Flash Kernels and Collectives: TP2, TEP2, and DEP8 on 8x B200

## Answer and Confidence

**High confidence (static code audit on `73b812a3` and CUTLASS `v4.9.0`; performance deltas are roofline inferences pending B200 profiling):**

1. **Correctness blockers:** Thirteen kernel/ABI sites hardcode 4 ranks, 4 peer pointers, or `heads in {16, 64}`. TP2/TEP2 fail immediately on `heads == 32` (`sparse_mla.cu`, `sparse_attention.cu`), 4-shard `gather_vocab_shards`, 4-rank `ar_retained_shifted`, and TP4 `640/512` FFN sharding (`tp_layer_inter`, `megamoe.cpp`). DEP8 fails on 4-rank `DepGroup` (`runtime-cuda`), 4-peer MegaMoE P2P barrier/dispatch (`megamoe_kernels.cu`), and 4-shard Engram P2P (`mhc_prenorm.cu`).
2. **Primary performance limiters:**
   - **TP2 c=8 (W48, >=150 tok/s/user):** HBM weight-bandwidth bound (`11.2 ms` 40L routed MoE floor at 0.75 tok/expert). `megamoe_small_n.cu` rejects `K > 1024`, forcing L1/L2 onto 2-SM `TileN=64` CUTLASS without PDL; TP2 also loses fused AR+mHC, decode `wo_a`/`wo_b`, `wide_splitk_kernel` at W48, and split-KV MLA.
   - **TEP2 c=24 (W144, >=110 tok/s/user):** HBM weight-bandwidth bound (`19.0 ms` 40L routed MoE floor at 2.25 tok/expert). TP2 MNNVL `kTwoshotRows = 80` causes **silent NCCL fallback at W96–W144**; `megamoe_small_n.cu` miscomputes `avg_x16` and rejects `K = 2304`.
   - **DEP8 c=512 (W384/rank, 3,072 global, >=50 tok/s/user):** Balanced compute + HBM + NVLink (`5.3 ms` MoE weight, `4.1 ms` Tensor Core, `2.0 ms` EP8 comm, `48.0` avg tok/expert). Top wins: CUTLASS SM100 PDL, lowering `Routed2Sm` (`256x128`) cutover below 56 with graphed 2-SM capture, single-pass 64K indexer branch, and single-CTA `select_stream_k` at W384.

## Scope and Pinned Sources

- **Repo:** `sglang.cpp`, branch `feat/deepseek-v41-tp2-tep2-dep8`, HEAD `73b812a3633243073339ba006efff9d70d033eb0` (inspected 2026-12-13).
- **Hardware:** 8x NVIDIA B200 (`sm_100a`, 148 SMs, 180 GiB HBM3e, 8 TB/s peak / ~6.8 TB/s eff, NV18 900 GB/s uni / ~720 GB/s eff).
- **Dependencies:** CUTLASS `v4.9.0` (`0383f97e16189dd5872503395e2f9be7dcf26c3f`), CUDA 13.4, local KernelWiki corpus (2026-12-13).
- **Model (`core.h`, `attention.h`):** 40 target + 3 DSpark layers (`K=5`, 6 verify rows/lane), `H=5120`, `Q=64` (`D=512`), `output_groups=8`, 384 routed experts (`top_k=6`, `inter=2304`, MXFP4 `18.80 MB/expert`), 1 shared MXFP8 expert, KV-owner layers `{2,8,14,20}`, restricted-index layers `{24,28,32,36}`, Engram layers `{1,14}` (`6.34 KB/row`).

## 1. Hardcoded Rank-4, EP4, and TP4 Audit

| File / Symbol | Hardcoded Assumption | Effect | Generalization |
| --- | --- | --- | --- |
| `core/include/sglang/abi/gpu_runtime.h` | `SGLANG_GPU_DEP_MAX_RANKS=4` (L44); `peers[4]` (L137) | Blocks DEP8 | Raise to `8`. |
| `runtime-cuda/src/dep_group.cpp`, `runtime_plugin.cpp`, `runtime.h` | `DepGroup` checks `n==4` (L82–167); `comm_place` L257, `comm_dep_exchange` L409 | Blocks DEP8 & EP2 | Store `num_ranks`; accept `{2,4,8}`. |
| `runtime-cuda/src/mnnvl_workspace.cpp`, `mnnvl_ar.cu`, `runtime.h` | TP2 `kOneshotMaxBytes=1 MiB` (51 rows), `kTwoshotRows=80` (L30–31); no TP2 PDL | TEP2 W96–W144 falls back to NCCL | Raise TP2 workspace >=12 MiB (1-shot W144, 2-shot W384); add PDL + `v8.u32` clear. |
| `ops-deepseek-v41/.../abi.h`, `ops.h`, `plugin.cpp` | `SGLANG_OPS_DEEPSEEK_DEP_RANKS=4` (L81) sizes `ArPeersV1`, `PeerTableV1`, Engram structs, `DraftHandoffV1`, `VocabShardsV1` | Blocks DEP8 & TP2 logits | Raise array cap to `8`; add `num_ranks`/`ep_ranks`/`num_shards`; bump ABI to V4 (`KV_OWNERS=4` is layer groups, keep 4). |
| `ops-deepseek-v41/src/ops/sparse_mla.cu` | `dispatch_mla` rejects `h!=16 && h!=64` (L954) | **Blocks TP2/TEP2 (`h=32`)** | Instantiate `H=32`; allow split-KV up to `d.x<=64`. |
| `ops-deepseek-v41/src/ops/sparse_attention.cu` | `sparse_attention` (L670), `sparse_attention_mxfp8` (L691) reject `h=32` | **Blocks TP2/TEP2 DSpark/eager** | Accept `h==32` (`h/16=2` tiles). |
| `ops-deepseek-v41/src/ops/elementwise.cu` | `gather_vocab_shards` loops fixed `dep_ranks=4` (L734, L750) | **Blocks TP2/TEP2 logits** | Pass `num_shards` (`2` or `4`). |
| `ops-deepseek-v41/src/mhc_prenorm.cu`, `model-deepseek-v41/src/mhc.cpp` | `ar_retained_shifted` hardcodes 4 ranks (`ar_poll3`, `ar_add_u4_4`, `3*kArRowBytes`, L410–703); `mhc.cpp` L33 checks `num_ranks==4` | Disables fused AR+mHC for TP2/TEP2 | Template `ar_retained_shifted<World,R,NTile>` for `World in {2,4}` (`ar_poll1`, `1*kArRowBytes`). |
| `ops-deepseek-v41/src/mhc_prenorm.cu` (Engram) | `pack_requests` (L757), `gather_p2p` (L852) check `shard_end[0..2]` | Blocks DEP8 P2P Engram | Loop `0..num_shards-1` (`2,4,8`). |
| `ops-deepseek-v41/src/ffn/megamoe_kernels.cu` | `run_p2p_barrier` (L178), `p2p_barrier_kernel` (L706), `barrier_plan_routed_dispatch` (L331–374), `make_multi_slice` (L403), `barrier_zero_multi` (L429) hardcode `dep_ranks=4` | **Blocks EP2 & DEP8 MoE** | Pass `ep_ranks` (`2,4,8`); launch `<<<1,ep_ranks>>>`; `128/ep_ranks` gives 64/32/16 blocks/peer. |
| `ops-deepseek-v41/src/ffn/megamoe_small_n.cu` | `op.k>1024` rejected (L614); maps only `96->384`, `32->128` (L627–631) | Mis-routes EP2/EP8; blocks TP2/TEP2 L2 | Pass `global_experts` & `top_k` explicitly; lift `op.k` cap to `5120` when `avg<=6`. |
| `ops-deepseek-v41/src/ops/linear.cu` | Fast `wo_b` checks `w.cols in {8192,2048}` (L855, L923); `wo_a` checks `grps in {8,2}` (L865) | TP2 (`w.cols=4096`, `grps=4`) misses fast paths | Add `w.cols==4096` and `grps==4`. |
| `model-deepseek-v41`: `checkpoint.cpp:670`, `megamoe.cpp:48`, `target_tp.cpp`, `dspark/model.cpp`, `engram.cpp` | `tp_layer_inter` hardcodes TP4 `640/512`; `std::array<...,dep_ranks>` across runtime | Wrong TP2 `inter` (needs `1152=9*128`); fixed 4-rank arrays | Parameterize `world_size` (`2,4,8`); TP2 uniform `inter=1152`. (`DRAFT_CTX_MAX_LANES=64` fits DEP8 c=512.) |

*DEP8 arena note:* `megamoe.cpp:47` sets `slots = 4096 * dp * 6 = 196,608` (~3.5 GiB/GPU vs ~1.8 GiB in DEP4). Lowering DEP8 `capacity` or aliasing `grouped_l1_out`/`grouped_l2_out` reclaims ~1.5 GiB/GPU for KV pages.

## 2. Roofline and Bottleneck Analysis (40 Target Layers)

Analytical floors at 6.8 TB/s HBM3e, 2,800 TFLOPS FP8xFP4 `tcgen05`, 720 GB/s NV18, and ~3.6 accepted tokens/step (`K=5`):

| 40L Decode Step Metric | TP2 c=8 (W48) | TEP2 c=24 (W144) | DEP8 c=512 (W384/rank) |
| --- | ---: | ---: | ---: |
| Global rows / local experts | 48 / 384 (`inter=1152`) | 144 / 192 (`inter=2304`) | 3,072 / 48 (`inter=2304`) |
| Avg tok/expert (`E[active]`) | 0.75 (203/384) | 2.25 (172/192) | 48.0 (48/48) |
| HBM weight floor (MoE / Attn+Sh) | **11.8 ms** (11.2 / 0.6) | **19.6 ms** (19.0 / 0.6) | **6.3 ms** (5.3 / 1.0) |
| Tensor Core / KV-read / Comm floor | 0.26 / 0.06 / 0.25 ms | 0.79 / 0.18 / 0.36 ms | **4.11 / 0.49 / 1.98 ms** |
| 2L Engram (Host PCIe vs HBM P2P) | 0.015 vs 0.0001 ms | 0.046 vs 0.0003 ms | 0.122 vs 0.0007 ms |
| P90 E2E target -> step budget | >=150 -> **<=20–24 ms** | >=110 -> **<=28–32 ms** | >=50 -> **<=61–72 ms** |

- **TP2 c=8 (W48):** Routed MoE weights are 95% of the `11.8 ms` floor against a tight `20–24 ms` budget. Biggest gaps: L1/L2 running 2-SM `TileN=64` CUTLASS on 0.75 tok/expert without PDL or empty-expert compaction; 80 unfused AR+mHC pairs; `wide_gemm` capping split-K at `rows<=36` (43–54% SM util at W48); `sparse_mla.cu` launching only 48 CTAs without split-KV.
- **TEP2 c=24 (W144):** Routed MoE floor is `19.0 ms`. Two severe cliffs: TP2 MNNVL `kTwoshotRows=80` triggers NCCL on 80 ARs (+3–5 ms), and `megamoe_small_n.cu` rejects `K=2304` (+4–6 ms).
- **DEP8 c=512 (W384/rank):** Wide headroom vs 61–72 ms E2E budget; every ms saved scales output tok/s/chip directly. Three limiters: (1) `18,432` routed slots exceed `dispatch_smem_cap=8192` -> multi-block dispatch + non-PDL CUTLASS `RoutedSmall` (graph capture disabled above `avg=56`, `megamoe.cpp:596`); (2) `index.cu:758` computes `bat = 64M / 196,608 = 340 < 384`, splitting W384 into `340+44` on all 4 full-indexer layers even at 8K–64K context, while `index_select.cu:560` forces `Cluster=2` (`768` CTAs) when single-CTA (384 CTAs) saturates 148 SMs; (3) 2L Engram is only `4.87 MB/rank` (`0.12 ms` PCIe, hidden by async 24-CTA prefetch), so **keep host-offloaded Engram** (dual-NUMA copies) rather than spending 23.6 GiB/GPU HBM for <0.12 ms savings.

## 3. Ranked Optimization Roadmap

Gains are analytical B200 inferences ordered by ROI and implementation risk:

| Rank | Optimization (Files & Symbols) | KernelWiki / Source Pin | Regimes | Est. Gain | Risk |
| --- | --- | --- | --- | --- | --- |
| **1** | **Enable CUTLASS SM100 PDL:** Define `-DCUTLASS_ENABLE_GDC_FOR_SM100` in `ops-deepseek-v41/xmake.lua`; pass `launch_with_pdl=true` to `g->run` in `megamoe_gemm.cu` & `wide_projection.cu`. | `hw-pdl-gdc`, `pr-cutlass-2161`, `pr-TensorRT-LLM-10043`, `pr-flashinfer-1086`; CUTLASS `v4.9.0` `grid_dependency_control.h` L50. | All | **-1.2 to -2.2 ms** (+6–10%) | Very Low |
| **2** | **TP2 MNNVL expansion + `ar_retained_shifted<World=2>`:** Raise TP2 workspace >=12 MiB (`mnnvl_workspace.cpp`, `runtime.h`), add `World=2` in `mhc_prenorm.cu`, add PDL + `v8.u32` clear to TP2 AR. | `hw-pdl-gdc`, existing TP4 `ar_retained_shifted` (`mhc_prenorm.cu` L608–674). | TP2, TEP2 | **-1.8–2.5 ms** (TP2), **-4.5–7.0 ms** (TEP2) | Low |
| **3** | **Fix/extend `megamoe_small_n.cu` (`K<=5120`, 1-SM `TileN=8/16`):** Lift `op.k>1024`, fix EP2/EP8 `global_experts`/`top_k`, enable empty-expert compaction for TP2/TEP2 L1+L2. | `kernel-grouped-gemm`, `pr-cutlass-3176`, `pr-sglang-10101`, `pr-DeepGEMM-304`. | TP2, TEP2 | **-2.5–4.5 ms** (TP2), **-4.0–6.5 ms** (TEP2) | Med |
| **4** | **DEP8 MoE CUTLASS schedule (`Routed2Sm` + 1-SM `128x64`):** Allow graphed `Routed2Sm` (`256x128x128`) at `avg>=32` (`megamoe.cpp:596`); test `KernelPtrArrayTmaWarpSpecialized1SmMxf8f6f4Sm100` for `avg in [8,32]`. | `hw-2sm-cooperative`, `pr-TensorRT-LLM-10201`, `pr-cutlass-2790`. | DEP8, TEP2 | **-1.5–2.8 ms** (DEP8, +7–13%) | Low–Med |
| **5** | **MLA `H=32` split-KV + TP2 `linear`/`wide_gemm` fast paths:** Split-KV `H=32` at W48 (`48*3=144` CTAs, `sparse_mla.cu`); add `w.cols==4096`/`grps==4` (`linear.cu`); extend `wide_splitk_kernel` to `Rows=48` and route `rows>256` to 2-SM `256x128` (`wide_projection.cu:546`). | `pr-vllm-20769`, `pr-flashinfer-2836`, `pattern-low-sm-utilization`. | All | **-0.8–1.5 ms** (TP2), **-0.5–1.0 ms** (DEP8) | Low |
| **6** | **Indexer & Top-K W384 tuning (`index.cu`, `index_select.cu`):** Add 4th graph branch `peak<=65536` (`bat=384` single-pass); bypass `Cluster=2` when `p.rows>=148`; add PDL between `sm100_paged_mqa_kernel` and `select_stream_k`. | `pr-TensorRT-LLM-13477`, `kernel-tensorrt-llm-blackwell-indexer`. | DEP8 | **-0.8–1.8 ms** (16K–64K ctx) | Low |
| **7** | **EP8 MegaMoE dispatch/combine fusion (`megamoe_kernels.cu`):** Collapse 4-kernel multi-block dispatch; overlap per-expert `scatter_routed_p2p` with L2 compute; fuse `mhc_pre_rms` + `gate_scores` for TP2. | `pr-DeepGEMM-304` (`sm100_fp8_fp4_mega_moe.cuh`), `pr-vllm-41263`. | DEP8, TP2 | **-1.5–3.0 ms** (DEP8), **-0.4 ms** (TP2) | High |

## 4. Unresolved Questions and Next Step

- **Microbenchmarks needed:** Verify `small_n_kernel` at `K=5120` vs CUTLASS 1-SM `128x64` with NCU, and measure real AgentX DEP8 expert skew to set the exact `RoutedSmall`/`Routed2Sm` cutover (`32` vs `48`).
- **Smallest next step (Coding + Test):** Land Section 1 ABI V4 + rank generalizations, pass `tests/test_inference_accuracy.py` on TP2/TEP2/DEP8, then land Ranks 1–2 and collect `nsys`/`ncu` profiles at W48, W144, and W384 before Ranks 3–7.
