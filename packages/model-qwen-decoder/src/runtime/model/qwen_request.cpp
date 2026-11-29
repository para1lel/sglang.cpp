#include "sglang/decoder_internal.h"
#include "sglang/runtime/backend/device_arena.h"

#include "sglang/text/decoder_logprobs.h"
#include "sglang/text/gdn_local.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <new>
#include <type_traits>
#include <utility>

namespace sglang::decoder {
namespace {

template <typename Element> void zero(Element* buffer, std::size_t count, cudaStream_t stream) {
    zero_cuda_async(buffer, count * sizeof(Element), stream, "Reset request state");
}

int pages_for(int capacity) {
    return (capacity + mxfp8_page_size - 1) / mxfp8_page_size;
}

std::size_t kv_bytes(int pages, int kv_heads) {
    return 2 * static_cast<std::size_t>(full_attention_layers) * pages *
           (gqa_payload_bytes_per_page(kv_heads) + gqa_scale_bytes_per_page(kv_heads));
}

std::array<Mxfp8KvCache, full_attention_layers> allocate_kv(Allocations& memory, int page_count,
                                                            int kv_heads) {
    const auto payload_per_layer = page_count * gqa_payload_bytes_per_page(kv_heads);
    const auto scales_per_layer = page_count * gqa_scale_bytes_per_page(kv_heads);
    const auto scale_bytes = full_attention_layers * scales_per_layer;
    const auto payload_bytes = full_attention_layers * payload_per_layer;
    auto* keys = memory.allocate_cache<std::uint8_t>(kv_bytes(page_count, kv_heads));
    auto* values = keys + payload_bytes;
    auto* key_scales = values + payload_bytes;
    auto* val_scales = key_scales + scale_bytes;
    std::array<Mxfp8KvCache, full_attention_layers> caches;
    for (int index = 0; index < full_attention_layers; ++index) {
        caches[index] = {
            keys + (index * payload_per_layer),
            values + (index * payload_per_layer),
            key_scales + (index * scales_per_layer),
            val_scales + (index * scales_per_layer),
            page_count,
            kv_heads,
        };
    }
    return caches;
}

void copy_kv_plane(std::uint8_t* destination, const std::uint8_t* source, std::size_t bytes,
                   cudaStream_t stream) {
    copy_cuda_async(destination, source, bytes, cudaMemcpyDeviceToDevice, stream,
                    "Copy MXFP8 cache during growth");
}

template <typename Shape> struct ReplayStorage {
    static constexpr auto rows = static_cast<std::size_t>(gdn_replay_ssm::capacity);
    static constexpr std::size_t keys = rows * Shape::qk_width;
    static constexpr std::size_t updates = rows * Shape::value_width;
    static constexpr std::size_t decay = rows * Shape::value_heads;
    static constexpr std::size_t raw = rows * Shape::qkv_width;
    static constexpr std::size_t floats = keys + updates + decay;
    static constexpr std::size_t bytes =
        gdn_layers *
        ((floats * sizeof(float)) + (raw * sizeof(Bf16)) + sizeof(gdn_replay_ssm::Cursor));

    static void allocate(Request& request) {
        auto* history = request.memory.allocate<float>(gdn_layers * floats);
        auto* raw_rows = request.memory.allocate<Bf16>(gdn_layers * raw);
        auto* cursors = static_cast<gdn_replay_ssm::Cursor*>(
            request.memory.allocate_elements(gdn_layers, sizeof(gdn_replay_ssm::Cursor)));
        for (std::size_t layer = 0; layer < gdn_layers; ++layer) {
            auto* layer_history = history + (layer * floats);
            request.gdn_replay[layer] = {
                request.states[layer],    layer_history,
                layer_history + keys,     layer_history + keys + updates,
                raw_rows + (layer * raw), cursors + layer,
            };
        }
    }
};
}

void validate_batch_options(const DecoderBatchOptions& options) {
    if (options.max_lanes < 1 || options.max_lanes > decoder_batch_max_lanes) {
        throw std::invalid_argument("Invalid decoder batch capacity");
    }
    if (options.prefix_cache_entries != 0) {
        throw std::invalid_argument("Local prefix cache capacity is unsupported with LMCache");
    }
    if (options.prefix_gqa_pages < 0 || options.prefix_gdn_slots < 0) {
        throw std::invalid_argument("Invalid resident prefix pool capacity");
    }
    if (options.max_num_batched_tokens < 0 ||
        options.max_num_batched_tokens > decoder_batch_max_step_tokens) {
        throw std::invalid_argument("Invalid decoder batch step budget");
    }
}

int reserved_verification_rows(int output, int mtp_steps) {
    return mtp_steps != 0 && output > 1 ? std::min(mtp_steps + 1, output - 1) : 0;
}

namespace {

std::size_t request_resident_bytes(int prompt, int output, const DecoderOptions& options,
                                   const RequestMemoryBudget& rank, bool pooled) {
    const bool local = rank.kv_heads != mxfp8_kv_heads;
    const auto history = local ? gdn_local_history_elements : gdn_history_elements;
    const auto state = local ? gdn_local_state_elements : gdn_state_elements;
    const auto replay = local ? ReplayStorage<GdnLocal>::bytes : ReplayStorage<GdnFull>::bytes;
    const auto gdn_bytes = gdn_layers * ((history * sizeof(Bf16)) + (state * sizeof(float)));
    constexpr auto workspace_allowance = std::size_t{16} * 1024 * 1024;
    const bool scoring = options.score_prompt || options.label_token_ids != nullptr;
    const int pages = pages_for(prompt + std::max(output, static_cast<int>(scoring)) - 1);
    const auto table = pages * sizeof(std::int32_t);
    const auto target_kv = pooled ? 0 : kv_bytes(pages, rank.kv_heads);
    const auto target = target_kv + table + gdn_bytes + replay + workspace_allowance;
    const auto draft = options.mtp_steps != 0
                           ? (target_kv / full_attention_layers) + table + workspace_allowance
                           : 0;
    const auto verify_rows = reserved_verification_rows(output, options.mtp_steps);
    const auto verifier = verify_rows * workspace_allowance;
    return target + draft + verifier + rank.extra_bytes;
}

int limit_resident_output(int prompt, const DecoderOptions& options,
                          const RequestMemoryBudget* first, const RequestMemoryBudget* last,
                          bool pooled) {
    const auto fits = [&](int output) {
        return std::all_of(first, last, [&](const auto& rank) {
            return request_resident_bytes(prompt, output, options, rank, pooled) <= rank.capacity;
        });
    };
    int output = options.max_new_tokens;
    if (options.incremental_kv) {
        int low = 0;
        while (low < output) {
            const int middle = low + ((output - low + 1) / 2);
            if (fits(middle)) {
                low = middle;
            } else {
                output = middle - 1;
            }
        }
    }
    if ((output == 0 &&
         ((!options.score_prompt && !options.label_token_ids) || options.max_new_tokens > 0)) ||
        !fits(output)) {
        throw DecoderCapacityError("Prompt and output budget exceed resident decoder capacity",
                                   false);
    }
    return output;
}

bool has_resident_headroom(const RequestMemoryBudget& rank, std::size_t bytes) {
    auto* retired = rank.retired;
    const auto arena = DeviceArena::current(rank.device);
    const auto headroom = [&] {
        const auto unavailable = retired ? retired->unavailable_bytes() : 0;
        return rank.capacity - std::min(rank.capacity, rank.charged + unavailable);
    };
    const auto free_after_reserve = [](std::size_t free) {
        return free - std::min(free, decoder_shared_reserve);
    };
    const auto free = arena->available_bytes();
    const auto reusable = retired != nullptr ? retired->bytes() : 0;
    const auto available = headroom();
    if (bytes <= available && bytes <= free_after_reserve(free) && reusable <= available - bytes) {
        return true;
    }
    if (retired != nullptr &&
        ((bytes <= available && bytes <= free_after_reserve(free + reusable)) ||
         retired->pending_bytes() != 0)) {
        retired->clear();
        return bytes <= headroom() && bytes <= free_after_reserve(arena->available_bytes());
    }
    return false;
}

}

std::array<std::size_t, 2> reserve_request_memory(DecoderOptions& request, int prompt,
                                                  const std::array<RequestMemoryBudget, 2>& ranks,
                                                  int num_ranks, bool pooled) {
    const int output =
        limit_resident_output(prompt, request, ranks.begin(), ranks.begin() + num_ranks, pooled);
    std::array<std::size_t, 2> charges{};
    for (int index = 0; index < num_ranks; ++index) {
        const auto& rank = ranks[index];
        const auto bytes = request_resident_bytes(prompt, output, request, rank, pooled);
        if (!has_resident_headroom(rank, bytes)) {
            throw DecoderCapacityError("Insufficient free resident decoder memory. Retry later.",
                                       true);
        }
        charges[index] = bytes;
    }
    request.max_new_tokens = output;
    request.min_new_tokens = std::min(request.min_new_tokens, output);
    request.incremental_kv = false;
    return charges;
}

constinit const QwenAllocations::StreamStorage QwenAllocations::transfer_storage_{
    sizeof(TransferBuffers),
    [](void* storage) noexcept { std::construct_at(static_cast<TransferBuffers*>(storage)); },
    [](void* storage) noexcept { *static_cast<TransferBuffers*>(storage) = {}; },
    [](void* storage) noexcept { static_cast<TransferBuffers*>(storage)->~TransferBuffers(); },
};

QwenAllocations::QwenAllocations(int device, RequestBlockCache* cache)
    : Allocations(device, cache, transfer_storage_) {
    static_assert(alignof(TransferBuffers) <= alignof(std::max_align_t));
    static_assert(std::is_nothrow_default_constructible_v<TransferBuffers>);
    static_assert(std::is_nothrow_move_assignable_v<TransferBuffers>);
}

TransferBuffers& QwenAllocations::transfers() noexcept {
    return *static_cast<TransferBuffers*>(stream_storage());
}

template <> TextLogitCandidate* Allocations::allocate<TextLogitCandidate>(std::size_t count) {
    return static_cast<TextLogitCandidate*>(allocate_elements(count, sizeof(TextLogitCandidate)));
}

template <> DecoderLogitBias* Allocations::allocate<DecoderLogitBias>(std::size_t count) {
    return static_cast<DecoderLogitBias*>(allocate_elements(count, sizeof(DecoderLogitBias)));
}

template <> MropePosition* Allocations::allocate<MropePosition>(std::size_t count) {
    return static_cast<MropePosition*>(allocate_elements(count, sizeof(MropePosition)));
}

std::shared_ptr<const DecoderTokenLogprobs>
collect_generated_logprobs(const GeneratedLogprobReadback& row, int top) {
    if (row.selected.token_id < 0) {
        throw DecoderSamplingError();
    }
    return std::make_shared<DecoderTokenLogprobs>(
        DecoderTokenLogprobs{row.selected, {row.alternatives, row.alternatives + top}});
}

Workspace::Workspace(Allocations& allocations, Bf16* verification_attention,
                     TextLogitCandidate* verification_winner)
    : hidden(allocations.allocate<Bf16>(hidden_size)),
      normalized(allocations.allocate<Bf16>(hidden_size)),
      residual(allocations.allocate<Bf16>(hidden_size)),
      projected_attention(allocations.allocate<Bf16>(hidden_size)),
      attention(verification_attention != nullptr ? verification_attention
                                                  : allocations.allocate<Bf16>(text_gqa_q_width)),
      mlp_gate(allocations.allocate<Bf16>(intermediate_size)),
      mlp_up(allocations.allocate<Bf16>(intermediate_size)),
      q_gate(allocations.allocate<Bf16>(text_gqa_q_gate_width)),
      keys(allocations.allocate<Bf16>(text_gqa_kv_width)),
      values(allocations.allocate<Bf16>(text_gqa_kv_width)),
      rope_queries(allocations.allocate<Bf16>(text_gqa_q_width)),
      rope_keys(allocations.allocate<Bf16>(text_gqa_kv_width)),
      gdn_qkv(verification_attention != nullptr ? nullptr
                                                : allocations.allocate<Bf16>(text_gdn_qkv_width)),
      gdn_z(verification_attention != nullptr ? nullptr
                                              : allocations.allocate<Bf16>(text_gdn_value_width)),
      gdn_b(verification_attention != nullptr ? nullptr
                                              : allocations.allocate<Bf16>(text_gdn_value_heads)),
      gdn_a(verification_attention != nullptr ? nullptr
                                              : allocations.allocate<Bf16>(text_gdn_value_heads)),
      gdn_scratch(verification_attention != nullptr
                      ? nullptr
                      : allocations.allocate<Bf16>(text_gdn_workspace_bytes(1) / sizeof(Bf16))),
      logits(reinterpret_cast<Bf16*>(allocations.allocate<std::byte>(vocab_size * sizeof(Bf16)))),
      activation{
          allocations.allocate<std::uint8_t>(intermediate_size),
          allocations.allocate<float>(text_fp8_group_count(intermediate_size)),
      },
      argmax_scratch(
          allocations.allocate<TextLogitCandidate>(text_argmax_scratch_count(vocab_size))),
      argmax(verification_winner != nullptr ? verification_winner
                                            : allocations.allocate<TextLogitCandidate>(1)) {
    static_assert(text_gqa_q_width == text_gdn_value_width);
}

ExactGqaWorkspace Workspace::gqa_scores(int capacity) const {
    constexpr std::size_t bytes_per_page =
        static_cast<std::size_t>(mxfp8_page_size) * mxfp8_query_heads * sizeof(float);
    constexpr int score_pages = vocab_size * sizeof(Bf16) / bytes_per_page;
    return {reinterpret_cast<float*>(logits), std::min(capacity, score_pages * mxfp8_page_size)};
}

template <> BatchDecodeBinding* Allocations::allocate<BatchDecodeBinding>(std::size_t count) {
    return static_cast<BatchDecodeBinding*>(allocate_elements(count, sizeof(BatchDecodeBinding)));
}

BatchGraphScratch::BatchGraphScratch(int device)
    : memory(device), device_bindings(static_cast<BatchGraphBindings*>(
                          memory.allocate_elements(1, sizeof(BatchGraphBindings)))),
      device_(device) {
    void* host = nullptr;
    check(cudaMallocHost(&host, sizeof(BatchGraphBindings)), "Allocate batch decode bindings");
    auto* bindings = ::new (host) BatchGraphBindings{};
    host_bindings = std::shared_ptr<BatchGraphBindings>(
        bindings, [](BatchGraphBindings* binding) { cudaFreeHost(binding); });
}

void BatchGraphScratch::prepare(int lanes) {
    if (lanes <= prepared_lanes)
        return;
    auto added = std::make_unique<Allocations>(device_);
    try {
        for (int lane = prepared_lanes; lane < lanes; ++lane)
            work[lane].emplace(*added);
        if (available_device_bytes() < decoder_shared_reserve) {
            check(cudaErrorMemoryAllocation, "Reserve device headroom for batch decode");
        }
    } catch (...) {
        for (int lane = prepared_lanes; lane < lanes; ++lane)
            work[lane].reset();
        throw;
    }
    allocations[prepared_lanes] = std::move(added);
    prepared_lanes = lanes;
}

void allocate_gdn(Allocations& memory, GdnBank& states, std::size_t history_elements,
                  std::size_t state_elements) {
    auto* history = memory.allocate<Bf16>(gdn_layers * history_elements);
    auto* recurrent = memory.allocate<float>(gdn_layers * state_elements);
    for (int index = 0; index < gdn_layers; ++index) {
        states[index] = {
            history + (index * history_elements),
            recurrent + (index * state_elements),
        };
    }
}

Request::Request(int device, bool reusable, RequestBlockCache* cache)
    : memory(device, cache), work(memory),
      decode_position(reusable ? memory.allocate<int>(2) : nullptr), pages{}, states{} {
}

Request::Request(int device, StorageOptions storage, std::shared_ptr<const void> owners)
    : Request(device, storage.reusable) {
    memory.open_stream(std::move(owners));
    initialize(storage.capacity, memory.stream(), storage.kv_limit);
}

void Request::initialize(int capacity, cudaStream_t stream, int kv_limit) {
    RequestKvStorage storage;
    storage.limit = kv_limit;
    initialize(capacity, stream, std::move(storage));
}

void Request::initialize(int capacity, cudaStream_t stream, RequestKvStorage storage) {
    cached_gqa_tokens = 0;
    kv_limit = storage.limit;
    cache_kv_heads = storage.heads;
    const bool rank_local = storage.heads != mxfp8_kv_heads;
    gdn_history_stride = rank_local ? gdn_local_history_elements : gdn_history_elements;
    gdn_state_stride = rank_local ? gdn_local_state_elements : gdn_state_elements;
    initialize_kv(capacity, stream, std::move(storage));
    allocate_gdn(memory, states, gdn_history_stride, gdn_state_stride);
    if (rank_local) {
        ReplayStorage<GdnLocal>::allocate(*this);
    } else {
        ReplayStorage<GdnFull>::allocate(*this);
    }
    reset_gdn_replay(stream);
}

void Request::initialize_kv(int capacity, cudaStream_t stream, RequestKvStorage storage) {
    const int page_count = pages_for(capacity);
    const int table_pages = std::max(page_count, pages_for(kv_limit));
    auto* table = memory.allocate<std::int32_t>(table_pages);
    auto& logical_pages = memory.transfers().logical_pages;
    logical_pages.resize(table_pages);
    if (storage.slab != nullptr) {
        shared_prefix_pages = std::move(storage.pages);
        for (int page = 0; page < page_count; ++page) {
            logical_pages[page] = *shared_prefix_pages.at(page);
        }
        const auto* reuse = storage.reuse;
        if (reuse != nullptr && reuse->gqa_private_from % mxfp8_page_size != 0) {
            const int tail = reuse->gqa_private_from / mxfp8_page_size;
            storage.slab->copy_tail(storage.rank,
                                    {
                                        logical_pages[tail],
                                        *reuse->gqa.at(tail),
                                        reuse->gqa_private_from % mxfp8_page_size,
                                    },
                                    stream);
        }
        for (int layer = 0; layer < full_attention_layers; ++layer) {
            caches[layer] = storage.slab->cache({storage.rank, layer});
        }
    } else {
        std::iota(logical_pages.begin(), logical_pages.end(), 0);
        caches = allocate_kv(memory, page_count, cache_kv_heads);
    }
    copy_cuda_async(table, logical_pages.data(), table_pages * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice, stream, "Upload MXFP8 page table");
    pages = {table, page_count};
}

void Request::grow_kv(int positions, int written, cudaStream_t stream) {
    written = std::max(written, cached_gqa_tokens);
    const int needed = pages_for(positions);
    const int previous = pages.page_count;
    if (needed <= previous) {
        return;
    }
    if (positions > kv_limit || written > previous * mxfp8_page_size) {
        throw std::logic_error("Invalid decoder KV cache growth");
    }
    const int next = std::min(pages_for(kv_limit), std::max(needed, 2 * previous));
    const auto replacement = allocate_kv(memory, next, cache_kv_heads);
    if (written != 0) {
        const auto payload = pages_for(written) * gqa_payload_bytes_per_page(cache_kv_heads);
        const auto scales = pages_for(written) * gqa_scale_bytes_per_page(cache_kv_heads);
        for (int layer = 0; layer < full_attention_layers; ++layer) {
            const auto& old = caches[layer];
            const auto& fresh = replacement[layer];
            copy_kv_plane(fresh.key_payload, old.key_payload, payload, stream);
            copy_kv_plane(fresh.value_payload, old.value_payload, payload, stream);
            copy_kv_plane(fresh.key_scales, old.key_scales, scales, stream);
            copy_kv_plane(fresh.value_scales, old.value_scales, scales, stream);
        }
    }
    synchronize_cuda(stream, "Complete MXFP8 cache growth");
    memory.discard_graph();
    memory.free_block(caches.front().key_payload, kv_bytes(previous, cache_kv_heads));
    caches = replacement;
    pages.page_count = next;
}

void Request::reset(cudaStream_t stream) {
    zero(states.front().history, gdn_layers * gdn_history_stride, stream);
    zero(states.front().recurrent, gdn_layers * gdn_state_stride, stream);
    reset_gdn_replay(stream);
}

void Request::reset() {
    reset(memory.stream());
}

void Request::reset_gdn_replay(cudaStream_t stream) {
    zero(gdn_replay.front().cursor, gdn_layers, stream);
}

void Request::materialize_gdn(cudaStream_t stream) {
    const bool rank_local = cache_kv_heads != mxfp8_kv_heads;
    for (const auto& state : gdn_replay) {
        check(gdn_replay_ssm::materialize(rank_local, state, state.checkpoint, stream),
              "Materialize committed GDN state");
    }
}
}

namespace sglang::decoder {

Workspace::Workspace() noexcept = default;

}
