# CUDA row-copy capability

The [execution CUDA API](../include/sglang/execution/cuda_api.h#L103-L114)<!-- prefix: "struct Sglan" --> exposes `SglangCudaRowsV1` through `SglangCudaExecutionV1::rows`. Each operation queues work on the supplied borrowed native CUDA stream. Valid device pointers must be accessible to the stream's device. Input and output row ranges must be 16-byte aligned and may not overlap if one range is writable. The row count is 1 through `SGLANG_CUDA_ROW_CAPACITY`.

| Operation | Input | Output |
| --- | --- | --- |
| `gather` | Packed device weight rows and a host array of `count` token IDs in `[0, vocabulary)`. | Host array of `count` device destination addresses, one per token. |
| `gather_device` | Packed device weight rows and a device array of `count` token IDs that index those rows. | Host array of `count` device destination addresses, one per token. |
| `scatter` | `count` packed device rows. | Host array of `count` device destination addresses in source row order. |
| `copy_paired_device` | Device array of `count` source row pairs. | Device array of `count` destination row pairs. The operation always copies the second row and copies the first row when `copy_first` is nonzero. |

`row_bytes` is the length of each row including its stride in a packed input. For `gather`, `gather_device`, and `scatter` it must be a positive multiple of 2,048 bytes, with a maximum of 65,535 such blocks. For `copy_paired_device` it must be a positive multiple of 16 bytes.

Host arrays must remain readable through the API call. The launch records the supplied destination addresses and host token values by value, so the host arrays may be reused as soon as the call returns. During graph replay those recorded values stay fixed. Device tokens and paired row addresses are read when the GPU executes, so their values may change between replays if the writes are ordered before the next launch.

Keep all accessed device storage valid through stream completion. A graph also retains the addresses recorded at capture. Those allocations must remain valid through every replay that uses them. Device tables may point to different backing rows per replay if those rows stay valid through completion. The caller owns the native stream and must keep it valid through submission and completion of work scheduled on it. A capture also requires the recording stream through the end of capture, and a replay requires the launch stream through completion.
