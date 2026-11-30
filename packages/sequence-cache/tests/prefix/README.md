# Prefix cache checks

## CPU reader queue

Run from the repository root in the managed Pixi default environment. The test drives the
production HTTP reader and completion queue over loopback. It uses a deterministic model fixture
and explicit barriers for final responses and reset acknowledgement. It needs no GPU or weights.

```bash
bash packages/http-transport/tests/reader_queue/run.sh
```

Each mode prints `HTTP reader queue passed` on success. The cache modes check health and
readiness during partial header and body reads, replacement of the oldest stalled reader, and
completion queue overflow, cancellation, FIFO order, and slot reuse. Fully buffered 48 KiB
requests reach idle workers or wait in the saturated queue. Requests beyond the queue capacity
receive HTTP 503. An incomplete header and body both expire on the original read deadline even
when the clients send more bytes. A held final response and a blocked write to a client that stops
reading make reset return HTTP 409 until the completion releases its slot. Health and readiness
respond while reset acknowledgement is held, and the queued completion starts after reset.
Shutdown closes active, queued, and partial connections. The failure modes inject a fatal accept
error and an unavailable decoder worker, and check error propagation, readiness, and descriptor
cleanup.

The flush mode holds a completion at its final response. It checks ordered timeout budgets,
busy replies, reader responsiveness, and separate reset acknowledgements after the lane is idle.

## Resident pool checks

Build `sequence-cache-residency-check` in the managed Pixi default environment and pass
the built `sglang-sequence-cache` library path as its argument. The probe uses host-backed
device allocations and exercises TP rank capacity, resident page leases, eviction order,
reset, and checkpoint loans without a GPU or model weights.

## HTTP cache routes

Use a Release server, the pinned checkpoint, two reserved B200s, and a fresh evidence directory.
Expose both reserved GPUs for the TP2 cases. The media case uses a single rank.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUIDS:?Set the reserved B200 UUIDs in rank order}" CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python3 -IB packages/sequence-cache/tests/hbm_routes.py "$SGLANG_SERVER" "$CHECKPOINT" "$EVIDENCE"
```

Use `--case tp2`, `--case media`, or `--case disabled` to select cases. The TP2 case checks the
default 0.92 GPU memory utilization, target and K4 hits, eviction under resident pool pressure,
and recomputation with identical output IDs. The media case checks image identity and reset.
The disabled case checks cold repeats and reset returning HTTP 404. The evidence
directory contains `summary.json`, request responses, metric scrapes, and server traces.

## Historical resident-cache checks

Use the source, build, and runners from the linked revisions.

- [CUDA state, remapped pages, and grammar routes](https://github.com/para1lel/sglang.cpp/blob/a7583f7b6346b5eb91aba2cba4748a6461e60fb4/tests/prefix/README.md#cuda-state-and-routes)
- [Committed target state and periodic checkpoints](https://github.com/para1lel/sglang.cpp/blob/a7583f7b6346b5eb91aba2cba4748a6461e60fb4/tests/prefix/README.md#committed-target-state)
- [Tensor Core cache parity](https://github.com/para1lel/sglang.cpp/blob/a7583f7b6346b5eb91aba2cba4748a6461e60fb4/tests/prefix/README.md#historical-tensor-core-cache-parity)
- [Resident prefix cache with MTP](https://github.com/para1lel/sglang.cpp/blob/a7583f7b6346b5eb91aba2cba4748a6461e60fb4/tests/prefix/README.md#prefix-cache-with-mtp)
