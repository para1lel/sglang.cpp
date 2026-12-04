constexpr int32_t single_draft_rows = 5;
constexpr int32_t vector_elements = sizeof(uint4) / sizeof(uint16_t);
constexpr int32_t vectors_per_head = head_width / vector_elements;

__device__ void stage_draft_query(AttentionTile& tile, const __nv_bfloat16* query) {
    const auto thread = static_cast<int32_t>(threadIdx.x);
    if (thread < tile_size) {
        tile.maxima[thread] = -CUDART_INF_F;
        tile.mass[thread] = 0.0F;
    }
    for (int32_t i = thread; i < tile_size * vectors_per_head; i += threads) {
        auto* dest = tile.query[i / vectors_per_head] + (i % vectors_per_head) * vector_elements;
        *reinterpret_cast<uint4*>(dest) = reinterpret_cast<const uint4*>(query)[i];
    }
}

__device__ void stage_draft_kv(AttentionTile& tile, CacheView cache, QuerySpan span,
                               int32_t first) {
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const int32_t window = span.swa_end - span.swa_first;
    if (thread < tile_size) {
        const int32_t key = first + thread;
        tile.records[thread] =
            key < window ? window_record(cache, span, span.swa_first + key) : nullptr;
    }
    for (int32_t i = thread; i < tile_size * vectors_per_head; i += threads) {
        const int32_t row = i / vectors_per_head;
        const int32_t group = i % vectors_per_head;
        const int32_t key = first + row;
        const auto* record =
            key < window ? window_record(cache, span, span.swa_first + key) : nullptr;
        const auto value = record == nullptr ? uint4{} : unpack_kv(record, group, false);
        auto* dest = tile.kv[row] + static_cast<int64_t>(group) * vector_elements;
        *reinterpret_cast<uint4*>(dest) = value;
    }
    __syncthreads();
}

__global__ void draft_window_kernel(const __nv_bfloat16* query, const float* sink,
                                    const QuerySpan* spans, CacheView cache, __nv_bfloat16* output,
                                    float scale) {
    __shared__ AttentionTile tile;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto first_head = static_cast<int32_t>(blockIdx.y) * tile_size;
    const int64_t offset = (static_cast<int64_t>(row) * packed_heads + first_head) * head_width;
    const QuerySpan span = spans[row];
    const int32_t count = span.swa_end - span.swa_first;
    Numerator accumulator[value_fragments]{};
    stage_draft_query(tile, query + offset);
    __syncthreads();
    for (int32_t first = 0; first < count; first += tile_size) {
        stage_draft_kv(tile, cache, span, first);
        score_tile(tile, scale);
        __syncthreads();
        normalize_tile(tile);
        __syncthreads();
        accumulate_tile(tile, accumulator);
        __syncthreads();
    }
    store_output(tile, sink + first_head, output + offset, tile_size, accumulator);
}
