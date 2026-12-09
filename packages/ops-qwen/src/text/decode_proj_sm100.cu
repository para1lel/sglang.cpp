#include "sglang/text/decode_proj_sm100.cuh"
#include <cuda/ptx>
namespace sglang::decode_proj {
__device__ __inline_hint__ unsigned shared_address(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
__device__ __inline_hint__ void init_barrier(unsigned long long* barrier, int arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(barrier)),
                 "r"(arrivals)
                 : "memory");
}
__device__ __inline_hint__ void wait_barrier(const unsigned long long* barrier, unsigned phase) {
    asm volatile("{ .reg .pred ready;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1;\n"
                 "@!ready bra.uni WAIT; }" ::"r"(shared_address(barrier)),
                 "r"(phase)
                 : "memory");
}
__device__ __inline_hint__ void expect_bytes(unsigned long long* barrier, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(
                     shared_address(barrier)),
                 "r"(bytes)
                 : "memory");
}
__device__ __inline_hint__ void commit_mma(unsigned long long* barrier) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(shared_address(barrier))
        : "memory");
}
__device__ __inline_hint__ void copy_tile(const CUtensorMap* map, unsigned shared,
                                          unsigned long long* barrier, TileCoordinate c) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(shared),
                 "l"(map), "r"(c.column), "r"(c.row), "r"(shared_address(barrier))
                 : "memory");
}
__device__ __inline_hint__ std::uint64_t matrix_desc(unsigned start) {
    constexpr std::uint64_t fixed = (std::uint64_t{2} << 61) | (std::uint64_t{1} << 46) |
                                    (std::uint64_t{64} << 32) | (std::uint64_t{1} << 16);
    return fixed | ((start & 0x3ffffU) >> 4);
}
__device__ __inline_hint__ void fence_after_sync() {
    cuda::ptx::tcgen05_fence_after_thread_sync();
}
__device__ __inline_hint__ void fence_before_sync() {
    cuda::ptx::tcgen05_fence_before_thread_sync();
}
__device__ __inline_hint__ void allocate_tmem(unsigned* address, int columns) {
    cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, address, columns);
    cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
}
__device__ __inline_hint__ void free_tmem(const unsigned* address, int columns) {
    cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, *address, columns);
}
template <int Columns, int Accumulators, int Slots>
__device__ __inline_hint__ void allocate_tmem(DecodePipeline<Slots>& pipe) {
    constexpr int acc = Accumulators ? Accumulators : Slots;
    allocate_tmem(&pipe.tmem, tmem_columns<Columns, acc>);
}
template <int Columns, int Accumulators, int Slots>
__device__ __inline_hint__ void free_tmem(const DecodePipeline<Slots>& pipe) {
    constexpr int acc = Accumulators ? Accumulators : Slots;
    free_tmem(&pipe.tmem, tmem_columns<Columns, acc>);
}
template <bool PerStage, int Slots>
__device__ __inline_hint__ void init_pipeline(DecodePipeline<Slots>& pipe) {
    for (int s = 0; s < Slots; ++s) {
        init_barrier(&pipe.copy_ready[s], 1);
        if constexpr (!PerStage)
            init_barrier(&pipe.copy_empty[s], 1);
        init_barrier(&pipe.accum_ready[s], 1);
        init_barrier(&pipe.accum_empty[s], consumer_warps);
    }
    cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
}
__device__ __inline_hint__ void load_tmem16(unsigned src, unsigned* out) {
    auto& w = *reinterpret_cast<unsigned (*)[16]>(out);
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,"
                 "%10,%11,%12,%13,%14,%15}, [%16];\ntcgen05.wait::ld.sync.aligned;"
                 : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]),
                   "=r"(w[6]), "=r"(w[7]), "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]),
                   "=r"(w[12]), "=r"(w[13]), "=r"(w[14]), "=r"(w[15])
                 : "r"(src)
                 : "memory");
}
__device__ __inline_hint__ void load_tmem8(unsigned src, unsigned* out) {
    auto& w = *reinterpret_cast<unsigned (*)[8]>(out);
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 "\ntcgen05.wait::ld.sync.aligned;"
                 : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]),
                   "=r"(w[6]), "=r"(w[7])
                 : "r"(src)
                 : "memory");
}
__device__ __inline_hint__ float load_tmem1(unsigned src) {
    unsigned v = 0;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];\ntcgen05.wait::ld.sync.aligned;"
                 : "=r"(v)
                 : "r"(src)
                 : "memory");
    return __uint_as_float(v);
}
__device__ __inline_hint__ void wait_dependencies() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __inline_hint__ void consumer_sync() {
    asm volatile("bar.sync 1, %0;" ::"n"(consumer_warps * warp_size) : "memory");
}
__device__ __inline_hint__ void release_slot(unsigned long long* barrier) {
    fence_before_sync();
    __syncwarp();
    if (threadIdx.x % warp_size == 0)
        asm volatile(
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(shared_address(barrier))
            : "memory");
}
template <int Elements, int Columns, bool PerStage, int Slots>
__device__ void produce(DecodePipeline<Slots>& pipe, unsigned shared, TileOperands operands,
                        TileWork work) {
    const auto [weight_row, act_row, first, count] = work;
    const int prefetched = count < Slots ? count : Slots;
    for (int i = 0; i < prefetched; ++i) {
        expect_bytes(&pipe.copy_ready[i], stage_bytes<Columns>);
        copy_tile(operands.weight, shared + i * stage_bytes<Columns>, &pipe.copy_ready[i],
                  {.column = (first + i) * Elements, .row = weight_row});
    }
    wait_dependencies();
    const auto* mma_done = PerStage ? pipe.accum_ready : pipe.copy_empty;
    for (int i = 0; i < count; ++i) {
        const int st = i % Slots;
        const unsigned start = shared + st * stage_bytes<Columns>;
        const int col = (first + i) * Elements;
        if (i >= Slots) {
            wait_barrier(&mma_done[st], static_cast<unsigned>((i / Slots) - 1) & 1U);
            expect_bytes(&pipe.copy_ready[st], stage_bytes<Columns>);
            copy_tile(operands.weight, start, &pipe.copy_ready[st],
                      {.column = col, .row = weight_row});
        }
        copy_tile(operands.activation, start + weight_bytes, &pipe.copy_ready[st],
                  {.column = col, .row = act_row});
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
template <unsigned Instruction, bool PerStage, int Columns, int Slots>
__device__ void multiply(unsigned shared, DecodePipeline<Slots>& pipe, int count) {
    for (int i = 0; i < count; ++i) {
        const int st = i % Slots;
        const int slot = PerStage ? st : 0;
        if (PerStage && i >= Slots)
            wait_barrier(&pipe.accum_empty[slot], static_cast<unsigned>((i / Slots) - 1) & 1U);
        wait_barrier(&pipe.copy_ready[st], static_cast<unsigned>(i / Slots) & 1U);
        fence_after_sync();
        const unsigned start = shared + st * stage_bytes<Columns>;
        const unsigned dst = pipe.tmem + slot * Columns;
#pragma unroll
        for (unsigned chunk = 0; chunk < 128; chunk += 32) {
            const auto wd = matrix_desc(start + chunk);
            const auto id = matrix_desc(start + weight_bytes + chunk);
            const unsigned acc = PerStage ? chunk : (static_cast<unsigned>(i) | chunk);
            if constexpr (((Instruction >> 7) & 7) != 0)
                asm volatile("{ .reg .pred a;\nsetp.ne.u32 a, %4, 0;\n"
                             "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, a; }" ::"r"(dst),
                             "l"(wd), "l"(id), "r"(Instruction), "r"(acc)
                             : "memory");
            else
                asm volatile(
                    "{ .reg .pred a;\nsetp.ne.u32 a, %4, 0;\n"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, a; }" ::"r"(dst),
                    "l"(wd), "l"(id), "r"(Instruction), "r"(acc)
                    : "memory");
        }
        if constexpr (!PerStage)
            commit_mma(&pipe.copy_empty[st]);
        if (PerStage || i == count - 1)
            commit_mma(&pipe.accum_ready[slot]);
    }
}
template <int Columns, int Slots>
static __device__ __forceinline__ void
bf16_tile_impl(DecodePipeline<Slots>& pipe, unsigned char* tiles, const CUtensorMap* weight,
               const CUtensorMap* input, int weight_row, int act_row, int first, int count,
               float (&result)[Columns], int active) {
    const auto warp = threadIdx.x / warp_size;
    if (threadIdx.x == 0)
        init_pipeline(pipe);
    constexpr int acc = Slots == stages ? 0 : 1;
    if (warp == mma_warp)
        allocate_tmem<Columns, acc>(pipe);
    __syncthreads();
    const unsigned shared = shared_address(tiles);
    if (warp < consumer_warps) {
        const unsigned base = pipe.tmem + ((warp * warp_size) << 16);
        wait_barrier(&pipe.accum_ready[0], 0);
        fence_after_sync();
        if (active == 1) {
            result[0] = load_tmem1(base);
        } else {
#pragma unroll
            for (int b = 0; b < Columns; b += 16)
                if (b < active) {
                    unsigned p[16];
                    load_tmem16(base + b, p);
#pragma unroll
                    for (int c = 0; c < 16; ++c)
                        result[b + c] = __uint_as_float(p[c]);
                }
        }
        fence_before_sync();
    } else if (warp == mma_warp && threadIdx.x % warp_size == 0) {
        multiply<bf16_instruction<Columns>, false, Columns>(shared, pipe, count);
    } else if (warp == copy_warp && threadIdx.x % warp_size == 0) {
        produce<bf16_chunk_elements, Columns>(
            pipe, shared, {.weight = weight, .activation = input},
            {.weight_row = weight_row, .activation_row = act_row, .first = first, .count = count});
    }
    wait_dependencies();
    __syncthreads();
    if (warp == mma_warp)
        free_tmem<Columns, acc>(pipe);
}
template <int Columns, int Slots>
__device__ __inline_hint__ void bf16_tile(DecodePipeline<Slots>& pipe, unsigned char* tiles,
                                          const CUtensorMap* weight, const CUtensorMap* input,
                                          int weight_row, int act_row, int first, int count,
                                          int active, float (&result)[Columns]) {
    bf16_tile_impl(pipe, tiles, weight, input, weight_row, act_row, first, count, result, active);
}
template <int Columns, int Slots>
__device__ __inline_hint__ void bf16_tile_scatter(DecodePipeline<Slots>& pipe, unsigned char* tiles,
                                                  const CUtensorMap* weight,
                                                  const CUtensorMap* input, int row_base, int count,
                                                  int active_rows, float (&result)[Columns]) {
    bf16_tile_impl(pipe, tiles, weight, input, row_base, 0, 0, count, result, active_rows);
}
__device__ __inline_hint__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n"
                 "barrier.cluster.wait.acquire.aligned;" ::
                     : "memory");
}
namespace {
struct RowPointers {
    __nv_bfloat16* const* data;
    __device__ __forceinline__ __nv_bfloat16* operator()(int col) const {
        return data[col];
    }
};
struct ContiguousOutput {
    __nv_bfloat16* data;
    int width;
    int first;
    __device__ __forceinline__ __nv_bfloat16* operator()(int col) const {
        return data + (static_cast<std::size_t>(first + col) * width);
    }
};
struct StoreTile {
    int splits;
    int active;
    int row_base;
    int out_width;
};
__device__ __forceinline__ float load_cluster_f32(const float* local, unsigned rank) {
    unsigned remote = 0;
    float v = 0.0F;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(remote)
                 : "r"(shared_address(local)), "r"(rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
    return v;
}
template <typename Output>
__device__ __forceinline__ void reduce_store_output(const float* partials, StoreTile tile,
                                                    Output output) {
    const auto [splits, active, row_base, out_width] = tile;
    const int elems = active * tile_rows;
    const int rank = static_cast<int>(blockIdx.x);
    const int first = rank * elems / splits;
    const int last = (rank + 1) * elems / splits;
    for (int i = first + static_cast<int>(threadIdx.x); i < last; i += threads) {
        float sum = load_cluster_f32(partials + i, 0);
        for (int s = 1; s < splits; ++s)
            sum += load_cluster_f32(partials + i, s);
        const int row = row_base + (i % tile_rows);
        if (row < out_width)
            output(i / tile_rows)[row] = __float2bfloat16_rn(sum);
    }
}
template <int Columns, typename Output>
__device__ __forceinline__ void store_result_output(const float (&result)[Columns], float* partials,
                                                    StoreTile tile, Output output) {
    const auto [splits, active, row_base, out_width] = tile;
    const auto warp = threadIdx.x / warp_size;
    const int local_row = static_cast<int>(threadIdx.x % tile_rows);
    if (splits == 1) {
        const int row = row_base + local_row;
        if (warp < consumer_warps && row < out_width) {
#pragma unroll
            for (int c = 0; c < Columns; ++c)
                if (c < active)
                    output(c)[row] = __float2bfloat16_rn(result[c]);
        }
        return;
    }
    if (warp < consumer_warps) {
#pragma unroll
        for (int c = 0; c < Columns; ++c)
            if (c < active)
                partials[(c * tile_rows) + local_row] = result[c];
    }
    cluster_sync();
    reduce_store_output(partials, tile, output);
    cluster_sync();
}
}
__device__ __inline_hint__ void reduce_store(const float* partials, int splits, int active,
                                             int row_base, int out_width,
                                             __nv_bfloat16* const* output) {
    reduce_store_output(partials, {splits, active, row_base, out_width}, RowPointers{output});
}
template <int Columns>
__device__ __inline_hint__ void store_result(const float (&result)[Columns], float* partials,
                                             int splits, int active, int row_base, int out_width,
                                             __nv_bfloat16* const* output) {
    store_result_output(result, partials, {splits, active, row_base, out_width},
                        RowPointers{output});
}
template <int Columns>
__device__ __inline_hint__ void store_result(const float (&result)[Columns], float* partials,
                                             int splits, int active, int row_base, int out_width,
                                             int act_row, __nv_bfloat16* output) {
    store_result_output(result, partials, {splits, active, row_base, out_width},
                        ContiguousOutput{output, out_width, act_row});
}
#define SGLANG_INIT(P, S) template __device__ void init_pipeline<P, S>(DecodePipeline<S>&)
#define SGLANG_TMEM(C, S)                                                                          \
    template __device__ void allocate_tmem<C, 1, S>(DecodePipeline<S>&);                           \
    template __device__ void free_tmem<C, 1, S>(const DecodePipeline<S>&)
#define SGLANG_PROD(C, P, S)                                                                       \
    template __device__ void produce<128, C, P, S>(DecodePipeline<S>&, unsigned, TileOperands,     \
                                                   TileWork)
#define SGLANG_FP8(C, S)                                                                           \
    SGLANG_PROD(C, true, S);                                                                       \
    template __device__ void multiply<fp8_instruction<C>, true, C, S>(unsigned,                    \
                                                                      DecodePipeline<S>&, int)
#define SGLANG_BF16_TILE(C, S)                                                                     \
    template __device__ void bf16_tile<C, S>(DecodePipeline<S>&, unsigned char*,                   \
                                             const CUtensorMap*, const CUtensorMap*, int, int,     \
                                             int, int, int, float (&)[C])
#define SGLANG_BF16_SCAT(C)                                                                        \
    template __device__ void bf16_tile_scatter<C>(DecodePipeline<4>&, unsigned char*,              \
                                                  const CUtensorMap*, const CUtensorMap*, int,     \
                                                  int, int, float (&)[C])
#define SGLANG_STORE_ROW(C)                                                                        \
    template __device__ void store_result<C>(const float (&)[C], float*, int, int, int, int,       \
                                             __nv_bfloat16* const*)
#define SGLANG_STORE_CONTIG(C)                                                                     \
    template __device__ void store_result<C>(const float (&)[C], float*, int, int, int, int, int,  \
                                             __nv_bfloat16*)
SGLANG_INIT(false, 2);
SGLANG_INIT(false, 3);
SGLANG_INIT(false, 4);
SGLANG_INIT(true, 3);
SGLANG_INIT(true, 4);
SGLANG_INIT(true, 8);
SGLANG_TMEM(8, 4);
SGLANG_TMEM(16, 2);
SGLANG_TMEM(16, 4);
SGLANG_TMEM(32, 2);
SGLANG_TMEM(32, 4);
SGLANG_TMEM(64, 4);
SGLANG_FP8(8, 8);
SGLANG_FP8(16, 8);
SGLANG_FP8(32, 8);
SGLANG_FP8(64, 8);
SGLANG_FP8(8, 4);
SGLANG_FP8(16, 4);
SGLANG_FP8(32, 4);
SGLANG_FP8(48, 4);
SGLANG_FP8(64, 4);
SGLANG_FP8(80, 4);
SGLANG_FP8(160, 3);
SGLANG_PROD(16, false, 2);
SGLANG_PROD(32, false, 2);
SGLANG_PROD(16, false, 4);
SGLANG_PROD(32, false, 4);
SGLANG_PROD(64, false, 4);
SGLANG_PROD(80, false, 4);
SGLANG_PROD(16, false, 8);
template __device__ void multiply<bf16_instruction<32>, false, 32, 3>(unsigned, DecodePipeline<3>&,
                                                                      int);
SGLANG_BF16_TILE(16, 8);
SGLANG_BF16_TILE(32, 8);
SGLANG_BF16_TILE(64, 8);
SGLANG_BF16_TILE(16, 4);
SGLANG_BF16_TILE(32, 4);
SGLANG_BF16_TILE(64, 4);
SGLANG_BF16_SCAT(32);
SGLANG_BF16_SCAT(64);
SGLANG_BF16_SCAT(80);
SGLANG_STORE_ROW(8);
SGLANG_STORE_ROW(10);
SGLANG_STORE_ROW(16);
SGLANG_STORE_ROW(32);
SGLANG_STORE_ROW(40);
SGLANG_STORE_ROW(64);
SGLANG_STORE_ROW(80);
SGLANG_STORE_ROW(160);
SGLANG_STORE_CONTIG(8);
SGLANG_STORE_CONTIG(16);
SGLANG_STORE_CONTIG(32);
SGLANG_STORE_CONTIG(64);
#undef SGLANG_INIT
#undef SGLANG_TMEM
#undef SGLANG_PROD
#undef SGLANG_FP8
#undef SGLANG_BF16_TILE
#undef SGLANG_BF16_SCAT
#undef SGLANG_STORE_ROW
#undef SGLANG_STORE_CONTIG
}
