#include "sglang/text/gqa_decode_split.cuh"
#include "sglang/text/gqa/device_geometry.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace sglang::gqa_decode {
namespace {

__device__ __forceinline__ __nv_bfloat16 probability_residual(float weight, __nv_bfloat16 rounded) {
    return __float2bfloat16_rn(weight - __bfloat162float(rounded));
}

constexpr int group_heads = mxfp8_query_heads / mxfp8_kv_heads;
constexpr int warps = 4;
constexpr int threads = warps * 32;
constexpr int tile_tokens = 16;
constexpr int chunk_tokens = split_chunk_tokens;
constexpr int chunks_per_page = mxfp8_page_size / chunk_tokens;
constexpr int stages = 2;
constexpr int key_stride = mxfp8_head_dim + 32;
constexpr int value_stride = mxfp8_head_dim + 16;
constexpr int scale_row = 2 * mxfp8_groups;
constexpr int value_tiles = mxfp8_head_dim / 16;
constexpr int copies_per_token = mxfp8_head_dim / 16;
constexpr int max_lane_chunks = text_attention_max_tokens / chunk_tokens;
constexpr int max_split_chunks = (max_lane_chunks + max_splits - 1) / max_splits;
constexpr int max_split_pages = ((max_split_chunks + chunks_per_page - 1) / chunks_per_page) + 1;
constexpr unsigned int full_mask = 0xffffffffU;
constexpr unsigned int scale_limit = 0xa0a0a0a0U;
constexpr unsigned int key_bias = 0x1e1e1e1eU;
constexpr int value_bias = 142;
constexpr int fp32_min_exponent = -126;
constexpr int e4m3_min_exponent = -9;
constexpr int fp32_exponent_bias = 127;
constexpr float query_min = 0x1p-100F;
constexpr float query_limit = 0x1p30F;
constexpr float score_scale = 0x1p-34F * 1.44269504088896341F;
constexpr float output_unscale = 0x1p-71F;

static_assert(chunk_tokens == warps * tile_tokens && group_heads == 6);
static_assert(max_splits <= 32);

struct Stage {
    alignas(16) std::uint8_t keys[chunk_tokens * key_stride];
    alignas(16) std::uint8_t values[chunk_tokens * value_stride];
    alignas(16) std::uint8_t key_scales[chunk_tokens * mxfp8_groups];
    alignas(16) std::uint8_t value_scales[chunk_tokens * mxfp8_groups];
};

struct WarpScales {
    float key[mxfp8_groups][tile_tokens];
    float value[mxfp8_groups][tile_tokens];
};

struct Query {
    uint4 words[mxfp8_groups][32];
    bool flag[32];
};

template <int StageCount> struct Shared {
    Stage stage[StageCount];
    WarpScales scales[warps];
    int pages[max_split_pages];
    Query query;
};

struct Merge {
    float value[warps][group_heads][mxfp8_head_dim];
    float maximum[warps][group_heads];
    float mass[warps][group_heads];
    int flag[warps][group_heads];
    float weight[warps][group_heads];
};

static_assert(sizeof(Merge) <= sizeof(Stage) && sizeof(Stage) % 16 == 0);
static_assert(2 * (sizeof(Shared<stages>) + 1024) <= 233472);
static_assert(3 * (sizeof(Shared<1>) + 1024) <= 233472);

struct Running {
    float out[value_tiles][4];
    float maximum;
    float mass;
    unsigned int reference[2];
    bool flag;
};

struct Copy16 {
    void* destination;
    const void* source;
};

struct WarpLane {
    int warp;
    int lane;
};

struct WarpTileCopy {
    int kv_head;
    int chunk;
    int first_page;
    WarpLane thread;
};

struct QueryLane {
    int kv_head;
    int lane;
};

struct TileRange {
    int first;
    int position;
};

struct MmaLane {
    int warp;
    int row;
    int quad;
};

struct SoftmaxMask {
    float min_delta;
    unsigned valid;
};

template <typename Target> __device__ decoder::PagedDecodeLane resolve_input(const Target& input) {
    auto lane = resolve(input);
    if (!decoder::target_split_position(lane.position, input.end)) {
        lane.position = -1;
    }
    return lane;
}

__device__ __forceinline__ void copy_16(Copy16 copy, bool valid) {
    const auto address = static_cast<unsigned int>(__cvta_generic_to_shared(copy.destination));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(copy.source),
                 "r"(valid ? 16 : 0)
                 : "memory");
}

__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Pending> __device__ __forceinline__ void wait_pending() {
    asm volatile("cp.async.wait_group %0;" ::"n"(Pending) : "memory");
}

__device__ __forceinline__ void mma(float (&sum)[4], uint4 lhs, uint2 rhs) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
        : "r"(lhs.x), "r"(lhs.y), "r"(lhs.z), "r"(lhs.w), "r"(rhs.x), "r"(rhs.y));
}

__device__ __forceinline__ uint2 expand(unsigned int bytes) {
    uint2 expanded{};
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\n"
        "cvt.rn.bf16x2.e4m3x2 %0, l;\ncvt.rn.bf16x2.e4m3x2 %1, h;\n}"
        : "=r"(expanded.x), "=r"(expanded.y)
        : "r"(bytes));
    return expanded;
}

__device__ __forceinline__ int byte_of(unsigned int word, int index) {
    return static_cast<int>((word >> static_cast<unsigned>(8 * index)) & 0xffU);
}

__device__ __forceinline__ float power_of_two(int biased) {
    return __uint_as_float(static_cast<unsigned int>(biased) << 23);
}

__device__ void issue_warp_tile(const int* pages, Stage& stage,
                                const decoder::PagedDecodeLane& lane, WarpTileCopy copy) {
    const auto [kv_head, chunk, first_page, thread] = copy;
    const auto [warp, lane_id] = thread;
    const int half = chunk % chunks_per_page;
    const auto physical = static_cast<std::size_t>(pages[(chunk / chunks_per_page) - first_page]);
    const int first = chunk * chunk_tokens;
    const std::size_t payload =
        (physical * gqa_payload_bytes_per_page(lane.cache.kv_heads)) +
        (((static_cast<std::size_t>(half * chunk_tokens) * lane.cache.kv_heads) + kv_head) *
         mxfp8_head_dim);
#pragma unroll
    for (int step = 0; step < tile_tokens * copies_per_token / 32; ++step) {
        const int index = lane_id + (step * 32);
        const int token = (warp * tile_tokens) + (index / copies_per_token);
        const int column = index % copies_per_token * 16;
        const bool valid = first + token <= lane.position;
        const auto source = payload +
                            static_cast<std::size_t>(token * lane.cache.kv_heads * mxfp8_head_dim) +
                            column;
        copy_16(
            {
                stage.keys + static_cast<std::ptrdiff_t>(token * key_stride) + column,
                lane.cache.key_payload + source,
            },
            valid);
        copy_16(
            {
                stage.values + static_cast<std::ptrdiff_t>(token * value_stride) + column,
                lane.cache.value_payload + source,
            },
            valid);
    }
    static_assert(mxfp8_groups == 8 && tile_tokens == 16);
    const int token = (warp * tile_tokens) + (lane_id % tile_tokens);
    const int offset =
        (token % mxfp8_group_size * scale_row) + (token / mxfp8_group_size * mxfp8_groups);
    const bool value = lane_id >= tile_tokens;
    const std::size_t source =
        (((physical * lane.cache.kv_heads) + kv_head) * mxfp8_page_size * mxfp8_groups) +
        static_cast<std::size_t>(
            (token % mxfp8_group_size * (mxfp8_page_size / mxfp8_group_size) * mxfp8_groups) +
            (half * scale_row) + (token / mxfp8_group_size * mxfp8_groups));
    const auto dest =
        __cvta_generic_to_shared((value ? stage.value_scales : stage.key_scales) + offset);
    const auto* source_ptr = (value ? lane.cache.value_scales : lane.cache.key_scales) + source;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(static_cast<unsigned int>(dest)),
                 "l"(source_ptr)
                 : "memory");
}

__device__ void load_query(Query& query, const __nv_bfloat16* queries, QueryLane thread) {
    const auto [kv_head, lane] = thread;
    const int row = lane / 4;
    const int quad = lane % 4;
    const bool active = row < group_heads;
    const auto head = (static_cast<std::ptrdiff_t>(kv_head) * group_heads) + row;
    const auto offset = (head * mxfp8_head_dim) + (static_cast<std::ptrdiff_t>(quad) * 8);
    const auto* base = queries + offset;
    bool bad = false;
#pragma unroll
    for (int group = 0; group < mxfp8_groups; ++group) {
        const uint4 raw =
            active ? *reinterpret_cast<const uint4*>(base + static_cast<std::ptrdiff_t>(group * 32))
                   : make_uint4(0, 0, 0, 0);
        query.words[group][lane] = raw;
        const unsigned int pairs[] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (const auto bits : pairs) {
            const float low = fabsf(__uint_as_float(bits << 16));
            const float high = fabsf(__uint_as_float(bits & 0xffff0000U));
            bad |= !(low < query_limit) || !(high < query_limit);
            bad |= (low != 0.0F && low < query_min) || (high != 0.0F && high < query_min);
        }
    }
    query.flag[lane] = active && bad;
}

__device__ int slot_token(int warp, int quad, int slot) {
    return (warp * tile_tokens) + (slot / 2 * 8) + (2 * quad) + (slot % 2);
}

__device__ void raise_reference(Running& run, const unsigned int (&next)[2]) {
    if (next[0] == run.reference[0] && next[1] == run.reference[1]) {
        return;
    }
#pragma unroll
    for (int group = 0; group < mxfp8_groups; ++group) {
        const int change =
            byte_of(run.reference[group / 4], group % 4) - byte_of(next[group / 4], group % 4);
        run.flag |= change < -126 && run.maximum != -CUDART_INF_F;
        const float factor = power_of_two(max(127 + change, 0));
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            const auto tile = 2 * static_cast<std::ptrdiff_t>(group);
            run.out[tile][index] *= factor;
            run.out[tile + 1][index] *= factor;
        }
    }
    run.reference[0] = next[0];
    run.reference[1] = next[1];
}

__device__ int prepare_scales(const Stage& stage, WarpScales& scales, Running& run, TileRange range,
                              WarpLane thread) {
    const auto [first, position] = range;
    const auto [warp, lane] = thread;
    const int local = lane / 2;
    const int half = lane % 2;
    const int token = (warp * tile_tokens) + local;
    const bool live = first + token <= position;
    const int offset = (token % 32 * scale_row) + (token / 32 * mxfp8_groups) + (4 * half);
    const auto key = *reinterpret_cast<const unsigned int*>(stage.key_scales + offset);
    const auto value = *reinterpret_cast<const unsigned int*>(stage.value_scales + offset);
    const bool over = live && (__vcmpgtu4(key, scale_limit) | __vcmpgtu4(value, scale_limit)) != 0U;
    run.flag |= __any_sync(full_mask, static_cast<int>(over)) != 0;
    const unsigned int key_bytes = __vminu4(key, scale_limit) + key_bias;
    const unsigned int value_bytes = live ? __vminu4(value, scale_limit) : 0U;
    unsigned int tile = value_bytes;
#pragma unroll
    for (int step = 2; step < 32; step *= 2) {
        tile = __vmaxu4(tile, __shfl_xor_sync(full_mask, tile, step));
    }
    const unsigned int next[2] = {
        __vmaxu4(run.reference[0], __shfl_sync(full_mask, tile, 0)),
        __vmaxu4(run.reference[1], __shfl_sync(full_mask, tile, 1)),
    };
    raise_reference(run, next);
    const unsigned int reference = (half != 0) ? run.reference[1] : run.reference[0];
    int min_exponent = value_bias;
    __syncwarp();
#pragma unroll
    for (int index = 0; index < 4; ++index) {
        const int exponent = byte_of(value_bytes, index) + value_bias - byte_of(reference, index);
        min_exponent = min(min_exponent, exponent);
        scales.key[(4 * half) + index][local] = power_of_two(byte_of(key_bytes, index));
        scales.value[(4 * half) + index][local] = live ? power_of_two(max(exponent, 0)) : 0.0F;
    }
    __syncwarp();
    return __reduce_min_sync(full_mask, live ? min_exponent : value_bias);
}

template <bool SharedTail = false>
__device__ void tile_scores(const Stage& stage, const WarpScales& scales, const Query& query,
                            MmaLane thread, float (&score)[4], int last = 0) {
    const auto [warp, row, quad] = thread;
#pragma unroll
    for (auto& value : score) {
        value = 0.0F;
    }
#pragma unroll
    for (int group = 0; group < mxfp8_groups; ++group) {
        const auto words = query.words[group][(4 * row) + quad];
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int token = (warp * tile_tokens) + (tile * 8) + row;
            const auto bits = SharedTail && token > last
                                  ? make_uint2(0, 0)
                                  : *reinterpret_cast<const uint2*>(
                                        stage.keys + static_cast<std::ptrdiff_t>(
                                                         (token * key_stride) +
                                                         (group * mxfp8_group_size) + (quad * 8)));
            const auto first = expand(bits.x);
            const auto second = expand(bits.y);
            float sum[4] = {};
            mma(sum, {words.x, 0U, words.y, 0U}, first);
            mma(sum, {words.z, 0U, words.w, 0U}, second);
            const auto factor =
                *reinterpret_cast<const float2*>(&scales.key[group][(tile * 8) + (2 * quad)]);
            const auto element = 2 * static_cast<std::ptrdiff_t>(tile);
            score[element] = fmaf(sum[0], factor.x, score[element]);
            score[element + 1] = fmaf(sum[1], factor.y, score[element + 1]);
        }
    }
}

__device__ void transposed_scores(const Stage& stage, const WarpScales& scales, const Query& query,
                                  MmaLane thread, float (&score)[4]) {
    const auto [warp, row, quad] = thread;
    float transposed[4] = {};
#pragma unroll
    for (int group = 0; group < mxfp8_groups; ++group) {
        const auto words = query.words[group][(4 * row) + quad];
        const auto* keys =
            stage.keys + static_cast<std::ptrdiff_t>((((warp * tile_tokens) + row) * key_stride) +
                                                     (group * mxfp8_group_size) + (quad * 8));
        const auto low = *reinterpret_cast<const uint2*>(keys);
        const auto high =
            *reinterpret_cast<const uint2*>(keys + static_cast<std::ptrdiff_t>(8 * key_stride));
        const auto lo0 = expand(low.x);
        const auto lo1 = expand(low.y);
        const auto hi0 = expand(high.x);
        const auto hi1 = expand(high.y);
        float sum[4] = {};
        mma(sum, {lo0.x, hi0.x, lo0.y, hi0.y}, {words.x, words.y});
        mma(sum, {lo1.x, hi1.x, lo1.y, hi1.y}, {words.z, words.w});
        const float factor_low = scales.key[group][row];
        const float factor_high = scales.key[group][row + 8];
        transposed[0] = fmaf(sum[0], factor_low, transposed[0]);
        transposed[1] = fmaf(sum[1], factor_low, transposed[1]);
        transposed[2] = fmaf(sum[2], factor_high, transposed[2]);
        transposed[3] = fmaf(sum[3], factor_high, transposed[3]);
    }
    const int lane0 = (8 * quad) + (row / 2);
    const int lane1 = lane0 + 4;
    const float even0 = __shfl_sync(full_mask, transposed[0], lane0);
    const float even1 = __shfl_sync(full_mask, transposed[0], lane1);
    const float odd0 = __shfl_sync(full_mask, transposed[1], lane0);
    const float odd1 = __shfl_sync(full_mask, transposed[1], lane1);
    const float even2 = __shfl_sync(full_mask, transposed[2], lane0);
    const float even3 = __shfl_sync(full_mask, transposed[2], lane1);
    const float odd2 = __shfl_sync(full_mask, transposed[3], lane0);
    const float odd3 = __shfl_sync(full_mask, transposed[3], lane1);
    score[0] = ((row % 2) != 0) ? odd0 : even0;
    score[1] = ((row % 2) != 0) ? odd1 : even1;
    score[2] = ((row % 2) != 0) ? odd2 : even2;
    score[3] = ((row % 2) != 0) ? odd3 : even3;
}

__device__ void update(Running& run, const float (&score)[4], SoftmaxMask mask, int quad,
                       float (&weight)[4]) {
    const auto [min_delta, valid] = mask;
    float logit[4];
    float tile = -CUDART_INF_F;
#pragma unroll
    for (unsigned slot = 0; slot < 4; ++slot) {
        const bool live = ((valid >> slot) & 1U) != 0U;
        logit[slot] = live ? score[slot] * score_scale : -CUDART_INF_F;
        run.flag |= live && !isfinite(logit[slot]);
        tile = fmaxf(tile, logit[slot]);
    }
    tile = fmaxf(tile, __shfl_xor_sync(full_mask, tile, 1));
    tile = fmaxf(tile, __shfl_xor_sync(full_mask, tile, 2));
    const float next = fmaxf(run.maximum, tile);
    const float base = next == -CUDART_INF_F ? 0.0F : next;
    const float prior = run.maximum - base;
    const float alpha = exp2f(prior);
    run.flag |= run.maximum != -CUDART_INF_F && prior < -126.0F;
    float sum = 0.0F;
#pragma unroll
    for (unsigned slot = 0; slot < 4; ++slot) {
        const float delta = logit[slot] - base;
        run.flag |= (((valid >> slot) & 1U) != 0U) && delta < min_delta;
        weight[slot] = exp2f(delta);
        sum += weight[slot];
    }
    run.mass = fmaf(run.mass, alpha, sum);
    run.maximum = next;
    if (__all_sync(full_mask, static_cast<int>(alpha == 1.0F)) == 0) {
        const float even = __shfl_sync(full_mask, alpha, 8 * quad);
        const float odd = __shfl_sync(full_mask, alpha, (8 * quad) + 4);
#pragma unroll
        for (auto& output : run.out) {
            output[0] *= even;
            output[1] *= odd;
            output[2] *= even;
            output[3] *= odd;
        }
    }
}

template <bool SharedTail = false, bool Compensated = false>
__device__ void accumulate(const Stage& stage, const WarpScales& scales, const float (&weight)[4],
                           MmaLane thread, Running& run, int last = 0) {
    const auto [warp, row, quad] = thread;
    const int token = (warp * tile_tokens) + (2 * quad);
    const auto* base =
        stage.values + static_cast<std::ptrdiff_t>((token * value_stride) + (4 * row));
#pragma unroll
    for (int group = 0; group < mxfp8_groups; ++group) {
        const auto low = *reinterpret_cast<const float2*>(
            &scales.value[group][static_cast<std::ptrdiff_t>(2 * quad)]);
        const auto high = *reinterpret_cast<const float2*>(&scales.value[group][8 + (2 * quad)]);
        const float a = weight[0] * low.x;
        const float b = weight[1] * low.y;
        const float c = weight[2] * high.x;
        const float d = weight[3] * high.y;
        const auto rounded_ab = __floats2bfloat162_rn(a, b);
        const auto rounded_cd = __floats2bfloat162_rn(c, d);
        const auto b0 = *reinterpret_cast<const unsigned int*>(&rounded_ab);
        const auto b1 = *reinterpret_cast<const unsigned int*>(&rounded_cd);
        const auto* column = base + static_cast<std::ptrdiff_t>(group * mxfp8_group_size);
        const auto wa =
            SharedTail && token > last ? 0U : *reinterpret_cast<const unsigned int*>(column);
        const auto wb = SharedTail && token + 1 > last
                            ? 0U
                            : *reinterpret_cast<const unsigned int*>(column + value_stride);
        const auto wc = SharedTail && token + 8 > last
                            ? 0U
                            : *reinterpret_cast<const unsigned int*>(
                                  column + static_cast<std::ptrdiff_t>(8 * value_stride));
        const auto wd = SharedTail && token + 9 > last
                            ? 0U
                            : *reinterpret_cast<const unsigned int*>(
                                  column + static_cast<std::ptrdiff_t>(9 * value_stride));
        const auto ab_low = expand(__byte_perm(wa, wb, 0x5140U));
        const auto ab_high = expand(__byte_perm(wa, wb, 0x7362U));
        const auto cd_low = expand(__byte_perm(wc, wd, 0x5140U));
        const auto cd_high = expand(__byte_perm(wc, wd, 0x7362U));
        const uint4 left_low{ab_low.x, ab_low.y, cd_low.x, cd_low.y};
        const uint4 left_high{ab_high.x, ab_high.y, cd_high.x, cd_high.y};
        const auto output = 2 * static_cast<std::ptrdiff_t>(group);
        mma(run.out[output], left_low, {b0, b1});
        mma(run.out[output + 1], left_high, {b0, b1});
        if constexpr (Compensated) {
            const auto residual_ab =
                __halves2bfloat162(probability_residual(a, __low2bfloat16(rounded_ab)),
                                   probability_residual(b, __high2bfloat16(rounded_ab)));
            const auto residual_cd =
                __halves2bfloat162(probability_residual(c, __low2bfloat16(rounded_cd)),
                                   probability_residual(d, __high2bfloat16(rounded_cd)));
            const auto r0 = *reinterpret_cast<const unsigned int*>(&residual_ab);
            const auto r1 = *reinterpret_cast<const unsigned int*>(&residual_cd);
            mma(run.out[output], left_low, {r0, r1});
            mma(run.out[output + 1], left_high, {r0, r1});
        }
    }
}

template <bool SharedTail = false, bool Transposed = false, bool Compensated = false>
__device__ void process_tile(const Stage& stage, WarpScales& scales, const Query& query,
                             Running& run, TileRange range, WarpLane thread) {
    const auto [first, position] = range;
    const auto [warp, lane] = thread;
    if (first + (warp * tile_tokens) > position) {
        return;
    }
    const int row = lane / 4;
    const int quad = lane % 4;
    unsigned int valid = 0;
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        valid |= (first + slot_token(warp, quad, slot) <= position ? 1U : 0U)
                 << static_cast<unsigned>(slot);
    }
    const int min_exponent = prepare_scales(stage, scales, run, range, thread);
    const int min_value_delta =
        fp32_min_exponent - e4m3_min_exponent - (min_exponent - fp32_exponent_bias);
    const auto min_delta = static_cast<float>(max(fp32_min_exponent, min_value_delta));
    float score[4];
    if constexpr (Transposed) {
        transposed_scores(stage, scales, query, {warp, row, quad}, score);
    } else {
        tile_scores<SharedTail>(stage, scales, query, {warp, row, quad}, score, position - first);
    }
    float weight[4];
    update(run, score, {min_delta, valid}, quad, weight);
    accumulate<SharedTail, Compensated>(stage, scales, weight, {warp, row, quad}, run,
                                        position - first);
}

__device__ void store_warp(Merge& merge, const Running& run, int warp, int row, int quad) {
    float mass = run.mass;
    mass += __shfl_xor_sync(full_mask, mass, 1);
    mass += __shfl_xor_sync(full_mask, mass, 2);
    unsigned flag = run.flag ? 1U : 0U;
    flag |= __shfl_xor_sync(full_mask, flag, 1);
    flag |= __shfl_xor_sync(full_mask, flag, 2);
    if (quad == 0 && row < group_heads) {
        merge.maximum[warp][row] = run.maximum;
        merge.mass[warp][row] = mass;
        merge.flag[warp][row] = static_cast<int>(flag);
    }
    if ((2 * quad) + 1 < group_heads) {
#pragma unroll
        for (int tile = 0; tile < value_tiles; ++tile) {
            const int group = tile / 2;
            const float unscale =
                output_unscale * power_of_two(byte_of(run.reference[group / 4], group % 4) + 56);
            const int channel = (group * mxfp8_group_size) + (4 * row) + (2 * (tile % 2));
            const auto even = 2 * static_cast<std::ptrdiff_t>(quad);
            merge.value[warp][even][channel] = run.out[tile][0] * unscale;
            merge.value[warp][even + 1][channel] = run.out[tile][1] * unscale;
            merge.value[warp][even][channel + 1] = run.out[tile][2] * unscale;
            merge.value[warp][even + 1][channel + 1] = run.out[tile][3] * unscale;
        }
    }
}

template <bool CacheWeights, typename State>
__device__ __forceinline__ void merge_warps(State& merge, void* scratch, int kv_head, int split,
                                            int head, int channel) {
    float maximum = -CUDART_INF_F;
    unsigned flag = 0;
#pragma unroll
    for (int warp = 0; warp < warps; ++warp) {
        maximum = fmaxf(maximum, merge.maximum[warp][head]);
        flag |= static_cast<unsigned>(merge.flag[warp][head]);
    }
    float mass = 0.0F;
    float value = 0.0F;
#pragma unroll
    for (int warp = 0; warp < warps; ++warp) {
        const float previous = merge.maximum[warp][head];
        const float delta = previous - maximum;
        flag |= static_cast<unsigned>(previous != -CUDART_INF_F && delta < -126.0F);
        const float weight = previous == -CUDART_INF_F ? 0.0F : exp2f(delta);
        if constexpr (CacheWeights)
            merge.weight[warp][head] = weight;
        mass = fmaf(weight, merge.mass[warp][head], mass);
        if constexpr (!CacheWeights) {
            value = fmaf(weight, merge.value[warp][head][channel], value);
        }
    }
    auto& out = partials(scratch, (kv_head * group_heads) + head)[split];
    if constexpr (!CacheWeights)
        out.value[channel] = value;
    if (CacheWeights || channel == 0) {
        out.maximum = flag != 0 ? CUDART_NAN_F : maximum;
        out.mass = mass;
    }
}

__device__ void write_partials(const Merge& merge, void* scratch, int kv_head, int split) {
    for (int item = static_cast<int>(threadIdx.x); item < group_heads * mxfp8_head_dim;
         item += threads) {
        const int head = item / mxfp8_head_dim;
        const int channel = item % mxfp8_head_dim;
        merge_warps<false>(merge, scratch, kv_head, split, head, channel);
    }
}

__device__ void write_weighted_partials(Merge& merge, void* scratch, int kv_head, int split,
                                        int thread = threadIdx.x) {
    if (thread < group_heads) {
        merge_warps<true>(merge, scratch, kv_head, split, thread, 0);
    }
    __syncthreads();
    for (int item = thread; item < group_heads * mxfp8_head_dim; item += threads) {
        const int head = item / mxfp8_head_dim;
        const int channel = item % mxfp8_head_dim;
        float value = 0.0F;
#pragma unroll
        for (int warp = 0; warp < warps; ++warp) {
            value = fmaf(merge.weight[warp][head], merge.value[warp][head][channel], value);
        }
        partials(scratch, (kv_head * group_heads) + head)[split].value[channel] = value;
    }
}

__device__ __forceinline__ unsigned char* split_storage() {
    alignas(16) extern __shared__ unsigned char shared_raw[];
    return shared_raw;
}

template <typename Input, bool SingleStage = false, bool AllowShort = false>
__global__ void __launch_bounds__(threads, SingleStage ? 3 : 2)
    split_kernel(const __grid_constant__ Input input) {
    auto* const shared_raw = split_storage();
    constexpr int stage_count = SingleStage ? 1 : stages;
    auto& shared = *reinterpret_cast<Shared<stage_count>*>(shared_raw);
    const auto lane = AllowShort ? resolve(input) : resolve_input(input);
    if (!readable(lane) || !tensor_aligned(lane)) {
        return;
    }
    const int chunks = lane.position / chunk_tokens + 1;
    const int splits = split_count(lane.position);
    const int split = static_cast<int>(blockIdx.x);
    if (split >= splits) {
        return;
    }
    const int kv_head = static_cast<int>(blockIdx.y);
    if (kv_head >= lane.cache.kv_heads) {
        return;
    }
    const int first = split * chunks / splits;
    const int last = (split + 1) * chunks / splits;
    const int first_page = first / chunks_per_page;
    const int page_total = ((last - 1) / chunks_per_page) - first_page + 1;
    for (int index = static_cast<int>(threadIdx.x); index < page_total; index += threads) {
        shared.pages[index] = lane.pages.device_pages[first_page + index];
    }
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int lane_id = static_cast<int>(threadIdx.x % 32);
    const WarpLane thread{warp, lane_id};
    if (warp == 0) {
        load_query(shared.query, lane.buffers.queries, {kv_head, lane_id});
    }
    __syncthreads();
    Running run{};
    run.maximum = -CUDART_INF_F;
    run.flag = shared.query.flag[lane_id];
    if constexpr (SingleStage) {
        for (int chunk = first; chunk < last; ++chunk) {
            issue_warp_tile(shared.pages, shared.stage[0], lane,
                            {kv_head, chunk, first_page, thread});
            commit();
            wait_pending<0>();
            __syncwarp();
            process_tile<false, true, AllowShort>(shared.stage[0], shared.scales[warp],
                                                  shared.query, run,
                                                  {chunk * chunk_tokens, lane.position}, thread);
            __syncwarp();
        }
    } else {
#pragma unroll
        for (int index = 0; index < stages - 1; ++index) {
            if (first + index < last) {
                issue_warp_tile(shared.pages, shared.stage[index], lane,
                                {kv_head, first + index, first_page, thread});
            }
            commit();
        }
        for (int chunk = first; chunk < last; ++chunk) {
            wait_pending<stages - 2>();
            __syncwarp();
            const int next = chunk + stages - 1;
            if (next < last) {
                issue_warp_tile(shared.pages, shared.stage[(next - first) % stages], lane,
                                {kv_head, next, first_page, thread});
            }
            commit();
            process_tile<false, false, AllowShort>(shared.stage[(chunk - first) % stages],
                                                   shared.scales[warp], shared.query, run,
                                                   {chunk * chunk_tokens, lane.position}, thread);
        }
        wait_pending<0>();
    }
    __syncthreads();
    auto& merge = *reinterpret_cast<Merge*>(shared_raw);
    store_warp(merge, run, warp, lane_id / 4, lane_id % 4);
    __syncthreads();
    if constexpr (SingleStage) {
        write_weighted_partials(merge, lane.buffers.scratch, kv_head, split);
    } else {
        write_partials(merge, lane.buffers.scratch, kv_head, split);
    }
}

int input_kv_heads(const TargetLane& lane) {
    return (lane.bound.position != nullptr) ? mxfp8_kv_heads : lane.eager.cache.kv_heads;
}

int input_kv_heads(const TargetBatch& batch) {
    return batch.kv_heads;
}

int input_kv_heads(const EagerTargetBatch& batch) {
    return batch.lanes[0].cache.kv_heads;
}

template <bool SingleStage = false, bool AllowShort = false, typename Input>
cudaError_t launch_split(const Input& input, int count, cudaStream_t stream) {
    constexpr std::size_t shared_bytes = sizeof(Shared < SingleStage ? 1 : stages >);
    const auto status = cudaFuncSetAttribute(split_kernel<Input, SingleStage, AllowShort>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(shared_bytes));
    if (status != cudaSuccess) {
        return status;
    }
    const int blocks =
        AllowShort ? split_count(decoder::target_split_first_position + split_chunk_tokens - 1)
                   : max_splits;
    split_kernel<Input, SingleStage, AllowShort>
        <<<dim3(blocks, input_kv_heads(input), count), threads, shared_bytes, stream>>>(input);
    return cudaGetLastError();
}

constexpr int reuse_rows = text_gdn_max_verify_rows;
constexpr int reuse_requests = decoder::target_split_eager_max_rows / reuse_rows;
constexpr int reuse_threads = reuse_rows * threads;
static_assert(reuse_rows == 5 && reuse_requests == 4);

template <typename Lane> struct ReusePacket {
    Lane rows[reuse_requests][reuse_rows];
};

struct ReuseStorage {
    union {
        Stage stage[2];
        Merge merge[reuse_rows];
    } data;
    WarpScales scales[reuse_rows][warps];
    int pages[max_split_pages];
    Query queries[reuse_rows];
};

__device__ decoder::PagedDecodeLane reuse_lane(decoder::PagedDecodeLane lane) {
    return lane;
}

__device__ decoder::PagedDecodeLane reuse_lane(decoder::BoundPagedDecodeLane lane) {
    const decoder::PagedDecodeLane eager{};
    return resolve(TargetLane{eager, lane, text_attention_max_tokens});
}

template <typename Lane>
__global__
__launch_bounds__(reuse_threads,
                  1) void reuse_split_kernel(const __grid_constant__ ReusePacket<Lane> input) {
    auto& shared = *reinterpret_cast<ReuseStorage*>(split_storage());
    const auto& group = input.rows[blockIdx.z];
    const auto newest = reuse_lane(group[reuse_rows - 1]);
    const int query_index = static_cast<int>(threadIdx.x / threads);
    const auto lane = reuse_lane(group[query_index]);
    const int position = lane.position;
    const int split = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int warp_thread = static_cast<int>(threadIdx.x % threads);
    const int warp = warp_thread / 32;
    const int lane_id = warp_thread % 32;
    const WarpLane thread{warp, lane_id};
    const int chunks = newest.position / chunk_tokens + 1;
    const int first = split * chunks / max_splits;
    const int last = (split + 1) * chunks / max_splits;
    const int first_page = first / chunks_per_page;
    const int page_count = ((last - 1) / chunks_per_page) - first_page + 1;
    if (static_cast<int>(threadIdx.x) < page_count) {
        shared.pages[threadIdx.x] = newest.pages.device_pages[first_page + threadIdx.x];
    }
    auto& query = shared.queries[query_index];
    auto& scales = shared.scales[query_index][warp];
    if (warp == 0) {
        load_query(query, lane.buffers.queries, {kv_head, lane_id});
    }
    __syncthreads();
    if (query_index == 0) {
        issue_warp_tile(shared.pages, shared.data.stage[0], newest,
                        {kv_head, first, first_page, thread});
        commit();
        wait_pending<0>();
    }
    __syncthreads();
    Running run{};
    run.maximum = -CUDART_INF_F;
    run.flag = query.flag[lane_id];
    const int tail = position / chunk_tokens;
    for (int chunk = first; chunk < last; ++chunk) {
        const int slot = (chunk - first) % 2;
        if (query_index == 0 && chunk + 1 < last) {
            issue_warp_tile(shared.pages, shared.data.stage[1 - slot], newest,
                            {kv_head, chunk + 1, first_page, thread});
            commit();
        }
        if (chunk < tail) {
            process_tile(shared.data.stage[slot], scales, query, run,
                         {chunk * chunk_tokens, position}, thread);
        } else {
            process_tile<true>(shared.data.stage[slot], scales, query, run,
                               {chunk * chunk_tokens, position}, thread);
        }
        if (query_index == 0) {
            wait_pending<0>();
        }
        __syncthreads();
    }
    auto& merge = shared.data.merge[query_index];
    store_warp(merge, run, warp, lane_id / 4, lane_id % 4);
    __syncthreads();
    write_weighted_partials(merge, lane.buffers.scratch, kv_head, split, warp_thread);
}

bool same_cache(const decoder::PagedDecodeLane& a, const decoder::PagedDecodeLane& b) {
    return a.pages.device_pages == b.pages.device_pages &&
           a.pages.page_count == b.pages.page_count && a.cache.kv_heads == b.cache.kv_heads &&
           a.cache.key_payload == b.cache.key_payload &&
           a.cache.value_payload == b.cache.value_payload &&
           a.cache.key_scales == b.cache.key_scales &&
           a.cache.value_scales == b.cache.value_scales && a.cache.page_count == b.cache.page_count;
}

bool make_reuse_packet(const EagerTargetBatch& batch, int count,
                       ReusePacket<decoder::PagedDecodeLane>& packet) {
    if (count != reuse_requests * reuse_rows || batch.end != text_attention_max_tokens) {
        return false;
    }
    int lengths[reuse_requests]{};
    int groups = 0;
    for (int i = 0; i < count; ++i) {
        const auto& row = batch.lanes[i];
        if (row.position < 32768 || row.position >= 40960 || !readable(row) ||
            !valid_buffers(row.buffers) || !tensor_aligned(row)) {
            return false;
        }
        int group = 0;
        while (group < groups && !same_cache(packet.rows[group][0], row)) {
            ++group;
        }
        if (group == groups) {
            if (groups == reuse_requests) {
                return false;
            }
            ++groups;
        }
        const int index = lengths[group];
        const int start = index == 0 ? row.position : packet.rows[group][0].position;
        if (index >= reuse_rows || row.position != start + index ||
            row.position / chunk_tokens != start / chunk_tokens) {
            return false;
        }
        packet.rows[group][index] = row;
        ++lengths[group];
    }
    return true;
}

bool reuse_kernel_unavailable(cudaError_t status) {
    return status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice ||
           status == cudaErrorNotSupported;
}

std::optional<cudaError_t> reuse_failure(cudaError_t status, bool can_fall_back) {
    const auto pending = cudaPeekAtLastError();
    if (pending == status) {
        (void)cudaGetLastError();
    }
    if (!can_fall_back) {
        return status;
    }
    if (pending != cudaSuccess && pending != status) {
        return pending;
    }
    return std::nullopt;
}

template <typename Lane>
std::optional<cudaError_t> launch_reuse(const ReusePacket<Lane>& packet, int kv_heads,
                                        cudaStream_t stream) {
    if (const auto pending = cudaPeekAtLastError(); pending != cudaSuccess) {
        return pending;
    }
    const auto kernel = reuse_split_kernel<Lane>;
    auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       sizeof(ReuseStorage));
    if (status != cudaSuccess) {
        return reuse_failure(status,
                             status == cudaErrorInvalidValue || reuse_kernel_unavailable(status));
    }
    void* arguments[] = {const_cast<ReusePacket<Lane>*>(&packet)};
    const dim3 blocks(max_splits, kv_heads, reuse_requests);
    status =
        cudaLaunchKernel(kernel, blocks, reuse_threads, arguments, sizeof(ReuseStorage), stream);
    if (status != cudaSuccess) {
        return reuse_failure(status, reuse_kernel_unavailable(status) ||
                                         status == cudaErrorInvalidConfiguration ||
                                         status == cudaErrorLaunchOutOfResources);
    }
    return cudaSuccess;
}
}

std::optional<cudaError_t> try_launch_reuse(const EagerTargetBatch& batch, int count,
                                            cudaStream_t stream) {
    ReusePacket<decoder::PagedDecodeLane> packet;
    if (!make_reuse_packet(batch, count, packet))
        return std::nullopt;
    return launch_reuse(packet, packet.rows[0][0].cache.kv_heads, stream);
}

std::optional<cudaError_t> try_launch_reuse(const TargetBatch& batch, int kv_heads,
                                            cudaStream_t stream) {
    ReusePacket<decoder::BoundPagedDecodeLane> packet{};
    for (int lane = 0; lane < reuse_requests; ++lane) {
        for (int row = 0; row < reuse_rows; ++row)
            packet.rows[lane][row] = batch.lanes[(row * reuse_requests) + lane];
    }
    return launch_reuse(packet, kv_heads, stream);
}

SplitVariant split_variant(const decoder::PagedDecodeLane* lanes, int count, int end,
                           bool allow_reuse) {
    if (end != text_attention_max_tokens || count < 2 * text_gdn_max_verify_rows)
        return SplitVariant::multi_stage;
    if (allow_reuse && count == decoder::target_split_eager_max_rows) {
        EagerTargetBatch batch{{}, end};
        std::copy_n(lanes, count, batch.lanes);
        ReusePacket<decoder::PagedDecodeLane> reuse;
        if (make_reuse_packet(batch, count, reuse))
            return SplitVariant::reuse;
    }
    const bool wide = std::all_of(lanes, lanes + count, [](const auto& lane) {
        return tensor_aligned(lane) && supports_eager_wide_split(lane.position);
    });
    return wide ? SplitVariant::single_stage : SplitVariant::multi_stage;
}

cudaError_t launch_short(const TargetBatch& batch, int count, cudaStream_t stream) {
    return batch.single_stage ? launch_split<true, true>(batch, count, stream)
                              : launch_split<false, true>(batch, count, stream);
}

cudaError_t launch_short(const EagerTargetBatch& batch, int count, cudaStream_t stream) {
    return count >= 2 * text_gdn_max_verify_rows ? launch_split<true, true>(batch, count, stream)
                                                 : launch_split<false, true>(batch, count, stream);
}

cudaError_t launch(TargetLane lane, cudaStream_t stream) {
    return launch_split(lane, 1, stream);
}

cudaError_t launch(const TargetBatch& batch, int count, cudaStream_t stream) {
    if (batch.single_stage)
        return launch_split<true>(batch, count, stream);
    return launch_split(batch, count, stream);
}

cudaError_t launch(const EagerTargetBatch& batch, int count, cudaStream_t stream) {
    if (count >= 2 * text_gdn_max_verify_rows && batch.end == text_attention_max_tokens) {
        return launch_split<true>(batch, count, stream);
    }
    return launch_multistage(batch, count, stream);
}

cudaError_t launch_multistage(const EagerTargetBatch& batch, int count, cudaStream_t stream) {
    return launch_split(batch, count, stream);
}

}
