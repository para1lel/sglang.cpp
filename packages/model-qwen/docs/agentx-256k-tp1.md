# AgentX 256K native HBM-only TP1 results

The native TP1 AgentX replays used Qwen3.8-27B-FP8 on B200 GPU 6 (`GPU-d4d87d81-ea84-5dd0-7167-3e1c48fde29b`). Each run used eight lanes, a 262,144-token context window, a 32,768-token batch limit, and 1,800 seconds of dispatch after warmup. The score spans the first profiling request start through the last finalized response, including the drain. [AgentX protocol](../../../docs/performance.md) · [Workload and other runs](agentx-256k.md)

## Scores

### Native release `4c6ca420`

This run used native Release `4c6ca420574f5336bdce32fa78033832ae30fe9a`, NUMA 1, server CPUs `72-81`, and client CPUs `82-83`. Resident prefix reuse was enabled at `gpu_memory_utilization=0.92`, with 16,384 GQA pages and 126 GDN slots. Warmup completed all 87 requests.

| Run | Finalized / sent | P90 E2E interactivity (output tok/s/user) | Input tok/s/chip | Output tok/s/chip | Actual KV hit | Theoretical KV hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4c6ca420` | 839 / 839 | 50.21 | 40,542.38 | 367.658 | 92.58% | 95.96% |

The harness accepted the submission. All 839 requests had complete stream, timing, usage, and trace block records. Three finished during drain. There were zero errors, cancellations, context-overflow skips, or scoring exclusions. The server counter increase matched the cached input token total.

| Run | Observation (s) | Input tokens | Cached input tokens | Output tokens | Hit / total trace blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4c6ca420` | 1801.200162434 | 73,024,934 | 67,608,896 | 662,226 | 1,090,913 / 1,136,793 |

The Release inventory SHA-256 is `722fce44ca3719261c398c202021315cb17ba574fe1af14cbe5a222bf55409f3`. In `artifacts/agentx-256k/pr10-4c6ca420-tp1/`, `native/score.json` has SHA-256 `e2d4c3c9b66549a1093ee60774661a7e844c5a7295b470b623275d1493dbfc9d`. The dataset manifest SHA-256 is `b6605c6ebae6c731079e5edf7d441f290a794d239ef01092a114e4f4e939b703`.

The verified 93-file evidence inventory in the same directory is `native-evidence.sha256`, SHA-256 `0f350b15a967a0f26d904b3f5a9e9e6c5427bebfdfe536d599c171f4739179e1`.

### Historical runs

Both historical runs enabled CUDA Graphs and MTP4 with checkpoint sampling. Their HBM-only prefix caches had 16,384 GQA pages and 93 GDN slots.

| Run | Finalized / sent | P90 E2E interactivity (output tok/s/user) | Input tok/s/chip | Output tok/s/chip | Actual KV hit | Theoretical KV hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final frozen run | 835 / 835 | 46.99 | 40,118.31 | 364.695 | 92.27% | 95.94% |
| Earlier formal run | 837 / 837 | 48.15 | 40,363.38 | 366.647 | 91.64% | 95.93% |

Output throughput was 0.53% lower in the final frozen run. The replays used the same client settings and dataset. Closed-loop dispatch can issue different turns and message payloads, so each arm scores its own finalized cohort and observation span. Both arms finalized every sent profiling request with zero errors, cancellations, overflow skips, or scoring exclusions. Four final-run requests and two earlier requests completed during drain.

| Run | Observation (s) | Input tokens | Cached input tokens | Output tokens | Hit / total trace blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final frozen run | 1808.435862933 | 72,551,392 | 66,944,064 | 659,528 | 1,083,560 / 1,129,426 |
| Earlier formal run | 1800.940830563 | 72,692,059 | 66,613,888 | 660,310 | 1,085,622 / 1,131,640 |

## Evidence

| Run | Source revision | Release manifest SHA-256 | Formal score receipt SHA-256 |
| --- | --- | --- | --- |
| Final frozen run | [7044a847](https://github.com/para1lel/sglang.cpp/commit/7044a8470d9fd6ccc910739a2e18eabbd2f69fe8) | `8d32ea47bf62d90acab9f50ef595a6dae4d3f5b4a46643514809f960a1bac894` | `bdd9cc14c8b77374a967cc513d3efe3feb12d0ca237f2686aa400c9d9e843fca` |
| Earlier formal run | [9c09c5c5](https://github.com/para1lel/sglang.cpp/commit/9c09c5c520397abda46b49466f954b634e6bfa8b) | `c22109063b4767c52eb1de553e2611fda134aa0ac93ff31a8a443b67e8ababf0` | `59d96bb7650d50704049a5c2ad06acb1d73c8b4c028c18a48221a0abcabbf46a` |

The release manifests identify the binaries that ran. The earlier build differs from its source revision by source formatting, an equivalent CUDA warp-vote conversion, documentation and tests. The final qualified release uses a GDN dispatch object that remained byte-identical after recompiling the source with ten blank lines removed. The two runs used the same dataset manifest (`b6605c6ebae6c731079e5edf7d441f290a794d239ef01092a114e4f4e939b703`). The AgentX scorer SHA-256 is `ac8b134bf255fa94e361611d6559a2f613f683cda10410e9e46e775c3edbbfd8`. The client lockfile SHA-256 is `710a36ec0e441a4a482362524c811ee9db12863d9050f37a7c736f62ebfe6863`. [AgentX scorer](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/score.py#L213)<!-- prefix: "def score(ru" --> · [Client lockfile](../../../benchmarks/agentx/pixi.lock)

The final source manifest SHA-256 is `60d9d41f86d7b1b473d7d71047101160d7aacbebd56ec6899ee8cd8d53f898cc`, and the final `score.json` SHA-256 is `ba7beebb1d160af93184fb0ce92e450c260f2d7d501893462922dd7841163db7`. The two formal receipts are under `artifacts/tp1-gdn64/decode-baseline/` in `agentx-1800s-frozen-final.receipts/` and `agentx-1800s-no-native.receipts/`.
