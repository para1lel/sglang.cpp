# LMCache daemon

LMCache 0.5.8 is an optional CPU tier for native prefix reuse. The daemon transfers GQA, GDN, and draft state between rank-local GPU pools and a shared CPU L1 store. Opt in with `--lmcache-socket`. [Dependency pin](../../tools/lmcache/requirements.txt#L1)<!-- prefix: "lmcache==0.5" --> · [Upstream v0.5.8](https://github.com/LMCache/LMCache/commit/651617efcd556edf27387b646997869a2805fad2)

## Start the daemon

Install `packages/sequence-cache/tools/lmcache/requirements.txt` in a CUDA-capable Python environment. Set `LMCACHE_PYTHON` to its interpreter, or leave it unset to use `python3`. Run from the repository root under the same Linux user as the native server. Set `GPU_UUIDS` to one reserved physical GPU UUID for TP1 or a comma-separated pair for TP2 and `LMCACHE_SOCKET` to a private absolute socket path. [Version check](../../tools/lmcache/serve.sh#L69)<!-- prefix: "installed = " -->

```bash
export LMCACHE_PYTHON=/path/to/lmcache-environment/bin/python
CUDA_VISIBLE_DEVICES="${GPU_UUIDS:?set the reserved GPU UUIDs}" \
    bash packages/sequence-cache/tools/lmcache/serve.sh --socket "${LMCACHE_SOCKET:?set an absolute socket path}"
```

Expose the same physical UUID set to the daemon and native server. Set the server’s `CUDA_VISIBLE_DEVICES` in model rank order and use `--lmcache-socket "$LMCACHE_SOCKET"` with namespace `sglang`. Keep the daemon running across compatible worker restarts to retain checkpoints. Start a fresh store when needed and stop native workers before the daemon.

Use a socket parent owned by root or the service UID. A group- or world-writable parent must have the sticky bit. Startup and shutdown take a per-endpoint lock for up to two seconds. The service keeps the `0600` lock file in a `0700` directory named `.sglang-lmcache-locks-<euid>` under the socket parent. Leave it in place across restarts. If shutdown times out acquiring the lock, it closes the listener and leaves the socket path. On restart, the daemon can reclaim a stale socket owned by its UID. A live socket or a different type of file at that path prevents startup. [Lock acquisition](../../tools/lmcache/sglang_socket.py#L26)<!-- prefix: "def locked_d" --> · [Socket recovery](../../tools/lmcache/sglang_socket.py#L79)<!-- prefix: "def remove_s" -->

| Option | Default and behavior |
| --- | --- |
| `--socket PATH` | `$XDG_RUNTIME_DIR/sglang-lmcache.sock` if that variable is absolute, otherwise `/tmp/sglang-lmcache-<euid>.sock`. Use an absolute path shorter than 108 bytes under an existing directory. |
| `--namespace NAME` | `sglang`. The module serves one namespace. The client and daemon must use the same value. |
| `--memory-gib N` | `16`. Sets the initial and maximum CPU L1 capacity in GiB. Use a finite positive value. The paired drivers use 64 GiB for TP1 and 128 GiB for TP2. |
| `--port N` | `17655`. This is the separate upstream LMCache TCP listener on `127.0.0.1`. |
| `--rank N` | Unset. Legacy naming override for a single visible GPU, with `N` from 0 to 15. Omit it for the shared daemon. It suffixes the default socket with `-rN` and sets the default namespace to `sglang-rN` and the default port to `17655+N`. Explicit options override these defaults. [Naming defaults](../../tools/lmcache/serve.sh#L47)<!-- prefix: "if (( rank >" --> |

The launcher selects `--supported-transfer-mode lmcache_driven` and sets `--l1-init-size-gb` and `--l1-size-gb` for the dedicated DRAM L1 with LRU eviction. LMCache registers L1 memory and initializes the CUDA context and PyTorch stream pool before the socket opens. Wait for the ready log before starting native workers. [Daemon invocation](../../tools/lmcache/serve.sh#L101)<!-- prefix: "exec \"$pytho" --> · [Storage binding](../../tools/lmcache/sglang_lmcache.py#L542)<!-- prefix: "class Record" --> · [CUDA initialization](../../tools/lmcache/sglang_gpu_transfer.py#L505)<!-- prefix: "for device i" --> · [Ready log](../../tools/lmcache/sglang_lmcache.py#L919)<!-- prefix: "LOG.info(" -->

The upstream ZeroMQ listener on loopback TCP checks the generated API key. The Unix socket uses mode `0600` and accepts peers with the daemon's effective UID. Peers with access and the configured namespace can transfer, delete, or clear records. Use a separate service UID, private socket directory, and dedicated daemon for each trust domain. [API key](../../tools/lmcache/serve.sh#L99)<!-- prefix: "LMCACHE_API_" --> · [Socket mode](../../tools/lmcache/sglang_socket.py#L123)<!-- prefix: "path.chmod(P" --> · [Peer credentials](../../tools/lmcache/sglang_lmcache.py#L718)<!-- prefix: "credentials " --> · [Native HTTP reset and flush](../prefix-cache.md#native-http-controls)

## Native transport

Run the daemon and native server from the same checkout. Both widths require SLC3 `READY` version `0.5.8+native-v5`. Op 9 returns independent contiguous target GQA and shifted-draft lengths plus exact positive multiple-of-64 GDN endpoints in descending order, each with draft eligibility. The draft length is zero when draft lookup is disabled. A partial-length attention match is specific to its exact key. Ops 10 and 11 transfer four-plane GQA and draft views with explicit KV heads and optional physical page maps. A GDN record names an aligned endpoint and four state spans. [Handshake](../../src/lmcache_client.cpp#L27)<!-- prefix: "constexpr st" --> · [Lookup](../../src/lmcache_client.cpp#L565)<!-- prefix: "LmCachePrefi" --> · [Transfer metadata](../../src/lmcache_client.cpp#L316)<!-- prefix: "void append_" --> · [Daemon operations](../../tools/lmcache/sglang_lmcache.py#L842)<!-- prefix: "def dispatch" -->

The page map translates logical rows to shared slab slots. Allocation offsets locate each plane within the exported backing. Each map must contain distinct in-range slots. The native transfer retains the referenced pages, allocation and event through lease release. The daemon splits a chunk across discontinuous physical pages. [Page validation](../../tools/lmcache/sglang_gpu_transfer.py#L168)<!-- prefix: "first_page =" --> · [Physical spans](../../tools/lmcache/sglang_gpu_transfer.py#L186)<!-- prefix: "def page_run" -->

The daemon uses the request’s physical GPU UUID for its context, stream, event and imported mappings. It validates the UUID before L1 access or ARM and waits for GPU readiness before copying. It uses pitched copy batches or LMCache object-group transfer. Batched submission errors propagate. It synchronizes the stream before releasing each transfer's mapping references. [Copy dispatch](../../tools/lmcache/sglang_gpu_transfer.py#L515)<!-- prefix: "def run(" --> · [UUID validation](../../tools/lmcache/sglang_lmcache.py#L860)<!-- prefix: "self.server." --> · [Allocation ownership](../../tools/lmcache/sglang_gpu_transfer.py#L560)<!-- prefix: "def map_allo" -->

The daemon deadline covers command receipt and ARM acknowledgement. It still applies to unarmed reset and delete requests. Armed GPU transfers can finish beyond that deadline. The daemon checks disconnects before mutation and releases views after synchronization and unmapping. [Deadline check](../../tools/lmcache/sglang_lmcache.py#L247)<!-- prefix: "def check_mu" --> · [ARM acknowledgement](../../tools/lmcache/sglang_lmcache.py#L295)<!-- prefix: "def arm(self" -->

The daemon pins L1 read and write reservations through GPU transfer and cleanup, including past the ordinary reservation timeout. It refuses forced clear or delete while a reservation is active. [Reservation pins](../../tools/lmcache/sglang_lmcache.py#L339)<!-- prefix: "class DmaRes" --> · [Forced reclaim](../../tools/lmcache/sglang_lmcache.py#L391)<!-- prefix: "def reclaim(" -->

After successful STORE or GET, the daemon refreshes resident transferred keys in increasing endpoint order. A STORE can also refresh earlier endpoints named by the client. A listed endpoint needs its exact GDN record and matching GQA and required draft coverage in L1. The wire carries up to 12 endpoint digests. GQA uses chunk ends, GDN exact endpoints, and draft chunk ends plus one. [Recency](../../tools/lmcache/sglang_lmcache.py#L590)<!-- prefix: "def touch_pr" --> · [Matching residents](../../tools/lmcache/sglang_lmcache.py#L601)<!-- prefix: "def resident" --> · [Wire encoding](../../src/lmcache_client.cpp#L398)<!-- prefix: "void append_" -->

Daemon recency tracks past transfers. Native tracks GPU checkpoint recency separately and refreshes it when resident GDN supplies the committed restore. See the [resident cache policy](../prefix-cache.md#checkpoint-compatibility-and-resume).

### Prefix digest cost

The SHA-256 backend preserves the native prefix digests and existing cached keys. In an isolated warm-branch CPU lookup with the pinned daemon, all 3,690 rank and family digests matched. TP2 median worker time fell from 28.370 to 17.503 ms at 33,024 prompt rows and from 97.776 to 55.621 ms at 131,072 rows. A separate 41-process probe measured median first hash latency of 1.277 µs before the change and 668.870 µs with provider initialization. One 256K TP1 RSS observation rose from 12 to 15 MiB. The worker times cover only CPU lookup. [Prefix digest construction](../../src/client/prefix_payload.cpp#L98)<!-- prefix: "std::string " --> · [SHA-256 provider initialization](../../../model-qwen/src/tokenizer/digest.cpp#L13)<!-- prefix: "DigestContex" -->

The native client writes the SLC3 op 9 lookup fields and ordered hexadecimal prefix digests directly into one metadata buffer. The frame bytes and protocol version stay the same. The daemon continues to determine usable endpoints from its live per-rank inventory. Three alternating CPU pairs matched 888 lookup outcomes, covered 1,314 live inventory scans, and verified ten frames byte for byte. The older and newer clients found each other’s published records, including after rank deletion, empty restart, and republish. At TP2, warm-branch singleton medians were 17.441 → 14.373 ms at 33,024 rows and 58.715 → 45.918 ms at 131,072 rows. The eight-request interval improved at 131,072 rows (median 225.181 → 218.074 ms), with overlapping trial ranges. The 33,024-row difference remains inconclusive. These measurements cover CPU lookup before cache transfer. [Lookup frame](../../src/lmcache_client.cpp#L565)<!-- prefix: "LmCachePrefi" --> · [Digest serialization](../../src/keys.cpp#L138)<!-- prefix: "void PrefixC" -->

## Ranked TP2 transport

Both ranks share one absolute socket, the `sglang` namespace, and one CPU L1. Check readiness and reset through the shared connection. Preserve both physical UUIDs in the receipts. [Shared client](../../src/lmcache_group.cpp#L130)<!-- prefix: "LmCacheGroup" --> · [Single reset](../../src/lmcache_client.cpp#L640)<!-- prefix: "void LmCache" -->

Ranked `READY` appends the raw 16-byte physical UUID for every rank. An unknown UUID returns status `3` and leaves LMCache unavailable. An empty list still returns the wire version. [Wire request](../../src/lmcache_client.cpp#L523)<!-- prefix: "bool LmCache" --> · [Daemon validation](../../tools/lmcache/sglang_lmcache.py#L828)<!-- prefix: "def ready(se" -->

Ranked records use a distinct key for each rank. The domain includes world size, rank, target KV and GDN head counts, and the draft KV head count. With MTP at TP2, each rank stores two draft KV heads and transfers its own shifted draft pages. TP1 keeps all four heads. [Key domain](../../src/client/prefix_payload.cpp#L45)<!-- prefix: "std::string " --> · [Ranked cache layout](../../src/client/prefix_cache_layout.cpp#L7)<!-- prefix: "PrefixCacheL" --> · [Draft transfer validation](../../src/lmcache_group.cpp#L40)<!-- prefix: "bool valid_d" -->

The rank-sharded TP2 format uses `split-prefix-mxfp8-v4` for draft, target GQA, and GDN together. Prefixes stored only under TP2 v3 must be rebuilt. The old records occupy CPU L1 until LRU eviction or a cache reset. TP1 retains its `split-prefix-mxfp8-v2` keys. Both widths retain the `0.5.8+native-v5` wire version. [Previous key domain](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/runtime/cache/prefix_payload.cpp#L65)<!-- prefix: "std::string " --> · [Current digest input](../../src/client/prefix_payload.cpp#L98)<!-- prefix: "std::string " --> · [Wire version](../../src/lmcache_client.cpp#L27)<!-- prefix: "constexpr st" -->

Lookup takes common contiguous GQA and shifted draft coverage and the intersection of eligible GDN endpoints. Legacy unaligned GDN records are ineligible for matches and restores. Compatible attention records remain independently reusable. Each rank must provide the required draft rows for a coherent MTP resume. Native can combine CPU and resident coverage. If a backup can free the needed GDN slot, the lane retains its resident fallback and defers GET submission. A ranked GET can retry with GQA alone following a missing GDN or draft record. [Daemon endpoint index](../../tools/lmcache/sglang_lmcache.py#L102)<!-- prefix: "def on_l1_ke" --> · [GDN transfer guard](../../tools/lmcache/sglang_gpu_transfer.py#L107)<!-- prefix: "if endpoint " --> · [Composite lookup](../../src/lmcache_group.cpp#L136)<!-- prefix: "PrefixCacheR" --> · [Restore staging](../../../model-qwen-decoder/src/runtime/execution/decoder_batch_prefix.cpp#L589)<!-- prefix: "bool Decoder" -->

A restore commits after every required rank finishes. A partial failure discards staged extents from the failed transfer before resident fallback or recomputation. Native marks a resident record backed after all required rank acknowledgements and lease releases. CPU L1 can evict a shard, so lookup and GET check current coverage. Physical bytes sum across ranks and restored tokens count once. [Ranked restore](../../src/lmcache_group.cpp#L244)<!-- prefix: "LmCacheStatu" --> · [Backup worker](../../src/prefix_residency.cpp#L418)<!-- prefix: "void PrefixR" -->

## Cache identity and vendor isolation

Each request's key domain embeds a checkpoint identity: a SHA-256 over `config.json`, the safetensors index, and every safetensors file's stat data. [Checkpoint identity](../../../model-qwen-decoder/src/runtime/model/cache_identity.cpp#L46)<!-- prefix: "std::string " --> · [Request domain](../../../generation-scheduler/src/batch_service_cache.cpp#L17)<!-- prefix: "std::string " -->

Current native ranked keys use the checkpoint identity without a recurrence tag. [Frozen vendor recurrence tag behavior](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/serving/lmcache.md#cache-identity-and-vendor-isolation)

If an older vendor opt-in wrote untagged records to persistent daemons, drain and reset the old store or start with a fresh namespace before reusing native keys. A per-request cache salt leaves the namespace unchanged. [Reset controls](../prefix-cache.md#native-http-controls)

## Standalone verification

To verify native-v5 transfers, start a fresh daemon with two reserved B200 UUIDs in rank order. Use the same UUID order and the daemon's Python environment for the fixture. Set `LMCACHE_PID` to the daemon process ID.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" "$LMCACHE_PYTHON" -B \
    packages/sequence-cache/tests/prefix/lmcache_wire_cuda.py "$LMCACHE_SOCKET" "$LMCACHE_PID"
```

The fixture stores and restores mapped GQA and draft pages and exact GDN state on both ranks. It checks transfer bytes, untouched guards, short final pages, invalid maps, allocation bounds, and lease acknowledgement. [Round trip](../../tests/prefix/lmcache_wire_cuda.py#L308)<!-- prefix: "def roundtri" --> · [Rank control](../../tests/prefix/lmcache_wire_cuda.py#L350)<!-- prefix: "def main() -" --> · [Serving pool verification](../prefix-cache.md#verification)

The earlier standalone proof used separate GPU allocations. It compared 459 GQA rows across 16 layers, 458 draft rows, and one GDN span crossing a 64 MiB pinning boundary. It compared transferred data and untouched guards byte for byte.
