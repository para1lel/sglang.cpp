#include "sglang/sequence_cache/testing/prefix_fixture.h"

#include "sglang/decoder_internal.h"
#include "sglang/decoder_prefix_cache.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/lmcache_group.h"
#include "sglang/tokenizer/digest.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace prefix_fixture {

std::string run_salt(std::string label) {
    static const std::string prefix = [] {
        std::random_device random;
        std::string nonce{};
        for (int i = 0; i < 4; ++i)
            nonce += std::to_string(random()) + '-';
        return nonce;
    }();
    label.insert(0, prefix);
    return label;
}

sglang::DecoderBatchPrefixUpdate wait(sglang::DecoderBatch& batch, int slot) {
    using namespace std::chrono_literals;
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    while (std::chrono::steady_clock::now() < deadline) {
        auto update = batch.poll_prefix(slot);
        if (!update.pending)
            return update;
        std::this_thread::sleep_for(100us);
    }
    throw std::runtime_error("Prefix transfer timed out");
}

sglang::decoder::LmCacheClient client() {
    using namespace sglang::decoder;
    const auto* socket = std::getenv("LMCACHE_SOCKET");
    if ((socket == nullptr) || ((*socket) == 0))
        throw std::runtime_error("Set LMCACHE_SOCKET to the test daemon");
    LmCacheClient cache({socket, "sglang", 20000});
    if (!cache.ready())
        throw std::runtime_error("Test LMCache daemon is not ready");
    return cache;
}

void Stores::wait() {
    for (auto& receipt : receipts)
        receipt.get();
    receipts.clear();
}

std::shared_ptr<Stores> attach(sglang::DecoderOptions& options,
                               sglang::decoder::LmCacheClient cache, const std::vector<int>& prompt,
                               std::string_view salt, std::function<void()> before_store) {
    using namespace sglang::decoder;
    auto stores = std::make_shared<Stores>();
    auto const keys = std::make_shared<PrefixCacheKeys>(prompt, salt);
    options.restore_prefix = [cache, keys](const PrefixDeviceTransfer& view) {
        return std::async(std::launch::async,
                          [cache, keys, &view] {
                              if (cache.retrieve(*keys, view) != LmCacheStatus::complete) {
                                  throw std::runtime_error("Test LMCache restore did not complete");
                              }
                              return true;
                          })
            .share();
    };
    options.store_prefix = [cache = std::move(cache), keys, stores,
                            before_store = std::move(before_store)](
                               PrefixDeviceTransfer&& view, const int* generated, int count,
                               const std::shared_ptr<void>&,
                               std::shared_ptr<std::atomic_uint64_t> acknowledged_stores) {
        for (int index = 0; index < count; ++index)
            keys->append(generated[index]);
        auto metadata = cache.prepare_store(*keys, view);
        stores->receipts.push_back(
            std::async(std::launch::async,
                       [cache, metadata = std::move(metadata), view = std::move(view), before_store,
                        acknowledged_stores = std::move(acknowledged_stores)] {
                           if (before_store)
                               before_store();
                           if (cache.store_prepared(metadata, nullptr) != LmCacheStatus::complete) {
                               throw std::runtime_error("Test LMCache store did not complete");
                           }
                           ++*acknowledged_stores;
                       }));
    };
    return stores;
}

std::shared_ptr<sglang::decoder::PrefixCacheRead>
read_checkpoint(const sglang::decoder::LmCacheClient& cache, const std::vector<int>& prompt,
                std::string_view salt, int endpoint, bool draft) {
    using namespace sglang::decoder;
    const PrefixCacheKeys keys(prompt, salt);
    auto match = LmCacheGroup(cache).lookup_prefix({&keys}, endpoint, draft);
    if (match.usable_gqa < endpoint || match.usable_gdn != endpoint ||
        (draft && match.usable_draft != endpoint - 1)) {
        throw std::runtime_error("Missing test checkpoint at expected position");
    }
    return std::make_shared<PrefixCacheRead>(std::move(match));
}

namespace {

std::string digest_region(const void* source, std::size_t size) {
    std::string bytes(size, '\0');
    sglang::decoder::check(cudaMemcpy(bytes.data(), source, size, cudaMemcpyDeviceToHost),
                           "Read test device state");
    return sglang::tokenizer::sha256(bytes);
}

using namespace sglang;
using namespace sglang::decoder;

class GuardedMxfp8 {
  public:
    struct InitialContents {
        int pages;
        unsigned seed;
    };

    GuardedMxfp8(Allocations& memory, InitialContents contents) : pages_(contents.pages) {
        auto seed = contents.seed;
        std::size_t span = 67;
        for (int plane = 0; plane < 8; ++plane) {
            offsets_[plane] = span;
            span += (pages_ * page_bytes(plane) * layers(plane)) + 89 + plane;
        }
        bytes.resize(span);
        for (auto& value : bytes) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            value = seed >> 24;
        }
        device = memory.allocate_cache<std::uint8_t>(span);
    }

    PrefixDeviceMxfp8 view(int family, int begin, int end, std::size_t base_offset) const {
        PrefixDeviceMxfp8 result;
        result.begin = begin;
        result.end = end;
        result.layers = layers(family * 4);
        result.page_count = pages_;
        for (int plane = 0; plane < 4; ++plane) {
            result.planes[plane] = {0, base_offset + offsets_[(family * 4) + plane]};
        }
        return result;
    }

    struct Location {
        int plane;
        int layer;
        int row;
        int head;
        int element;
    };

    std::size_t offset(Location location) const {
        const auto [plane, layer, row, head, element] = location;
        const auto page = (layer * pages_) + (row / mxfp8_page_size);
        const auto base = offsets_[plane] + (page_bytes(plane) * static_cast<std::size_t>(page));
        const int token = row % mxfp8_page_size;
        if (plane % 4 < 2) {
            const int token_head = (token * mxfp8_kv_heads) + head;
            const int within_page = (token_head * mxfp8_head_dim) + element;
            return base + static_cast<std::size_t>(within_page);
        }
        const int within_page = (head * mxfp8_page_size * mxfp8_groups) + ((token % 32) * 32) +
                                ((token / 32) * 8) + element;
        return base + static_cast<std::size_t>(within_page);
    }

    static int layers(int plane) {
        return plane < 4 ? full_attention_layers : 1;
    }
    static int elements(int plane) {
        return plane % 4 < 2 ? mxfp8_head_dim : mxfp8_groups;
    }

    std::uint8_t* device;
    std::vector<std::uint8_t> bytes;

  private:
    static std::size_t page_bytes(int plane) {
        return plane % 4 < 2 ? mxfp8_payload_bytes_per_page : mxfp8_scale_bytes_per_page;
    }
    int pages_;
    std::array<std::size_t, 8> offsets_{};
};
}

std::array<std::string, 4> recurrent_digest(const sglang::decoder::Request& request,
                                            const sglang::decoder::Workspace& row) {
    using namespace sglang::decoder;
    const auto state = request.states.front();
    return {
        digest_region(state.history, gdn_layers * gdn_history_elements * sizeof(Bf16)),
        digest_region(state.recurrent, gdn_layers * gdn_state_elements * sizeof(float)),
        digest_region(row.hidden, hidden_size * sizeof(Bf16)),
        digest_region(row.residual, hidden_size * sizeof(Bf16)),
    };
}

std::string target_digest(const sglang::decoder::Request& request, int end) {
    using namespace sglang;
    using namespace sglang::decoder;
    constexpr auto payload_row = mxfp8_payload_bytes_per_page / mxfp8_page_size;
    const int pages = end / mxfp8_page_size;
    const int tail = end % mxfp8_page_size;
    std::string digests{};
    for (const auto& cache : request.caches) {
        const auto payload = (pages * mxfp8_payload_bytes_per_page) + (tail * payload_row);
        const auto scales = pages * mxfp8_scale_bytes_per_page;
        for (const auto* plane : {cache.key_payload, cache.value_payload}) {
            digests += digest_region(plane, payload);
        }
        for (const auto* plane : {cache.key_scales, cache.value_scales}) {
            digests += digest_region(plane, scales);
            if (tail == 0)
                continue;
            std::array<std::uint8_t, mxfp8_scale_bytes_per_page> page{};
            check(cudaMemcpy(page.data(), plane + scales, page.size(), cudaMemcpyDeviceToHost),
                  "Read test target scale tail");
            for (int head = 0; head < mxfp8_kv_heads; ++head) {
                for (int token = 0; token < tail; ++token) {
                    const int lane = (head * mxfp8_group_size) + (token % mxfp8_group_size);
                    const int offset = ((lane * (mxfp8_page_size / mxfp8_group_size)) +
                                        (token / mxfp8_group_size)) *
                                       mxfp8_groups;
                    digests.append(reinterpret_cast<const char*>(page.data() + offset),
                                   mxfp8_groups);
                }
            }
        }
    }
    return tokenizer::sha256(digests);
}

void check_guarded_ranges(const sglang::decoder::LmCacheClient& cache,
                          const std::vector<int>& prompt, sglang::decoder::Allocations& memory) {
    using namespace sglang::decoder;
    const auto require = [](bool predicate, const char* message) {
        if (!predicate)
            throw std::runtime_error(message);
    };
    GuardedMxfp8 source(memory, {4, 0xe457abf3U});
    GuardedMxfp8 destination(memory, {5, 0x117ca31bU});
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "Read test CUDA device UUID");
    const auto arena = DeviceArena::current(0);
    cudaEvent_t done = nullptr;
    check(cudaEventCreateWithFlags(&done, cudaEventInterprocess | cudaEventDisableTiming),
          "Create guarded range ready event");
    const std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)> event(
        done, cudaEventDestroy);

    const auto transfer = [&](const GuardedMxfp8& buffer, int begin, int end) {
        cudaIpcEventHandle_t ready;
        cudaIpcMemHandle_t address;
        const auto exported = arena->export_address(buffer.device, buffer.bytes.size());
        check(cudaIpcGetEventHandle(&ready, done), "Export guarded range ready event");
        check(cudaIpcGetMemHandle(&address, exported.base), "Export guarded range allocation");
        PrefixDeviceTransfer result;
        auto& command = result.transfer;
        std::memcpy(command.device.data(), properties.uuid.bytes, command.device.size());
        std::memcpy(command.ready_event.data(), &ready, command.ready_event.size());
        auto& allocation = command.allocations.emplace_back();
        std::memcpy(allocation.handle.data(), &address, allocation.handle.size());
        allocation.bytes = exported.bytes;
        result.layout.gqa = buffer.view(0, begin, end, exported.offset);
        result.layout.draft = buffer.view(1, begin, end, exported.offset);
        return result;
    };

    check(
        cudaMemcpy(source.device, source.bytes.data(), source.bytes.size(), cudaMemcpyHostToDevice),
        "Initialize guarded range source");
    check(cudaEventRecord(done, memory.stream()), "Record guarded range ready event");
    for (const auto [begin, end] :
         {std::pair{0, 31}, {0, 33}, {0, 127}, {0, 129}, {0, 255}, {0, 257}, {256, 257}}) {
        const PrefixCacheKeys keys(
            prompt, run_salt("guarded-" + std::to_string(begin) + "-" + std::to_string(end)));
        require(cache.store(keys, transfer(source, begin, end)) == LmCacheStatus::complete,
                "Cache store failed");
        check(cudaMemcpy(destination.device, destination.bytes.data(), destination.bytes.size(),
                         cudaMemcpyHostToDevice),
              "Initialize guarded range destination");
        LmCacheReceipt receipt;
        require(cache.retrieve(keys, transfer(destination, begin, end), &receipt) ==
                    LmCacheStatus::complete,
                "Guarded range retrieve failed");
        require(receipt.bytes[0] == static_cast<std::size_t>(end - begin) * 33792 &&
                    receipt.bytes[2] == static_cast<std::size_t>(end - begin) * 2112,
                "Guarded range logical byte count differs");
        auto expected = destination.bytes;
        for (int plane = 0; plane < 8; ++plane) {
            for (int layer = 0; layer < GuardedMxfp8::layers(plane); ++layer) {
                for (int row = begin; row < end; ++row) {
                    for (int head = 0; head < mxfp8_kv_heads; ++head) {
                        for (int i = 0; i < GuardedMxfp8::elements(plane); ++i) {
                            const GuardedMxfp8::Location location{plane, layer, row, head, i};
                            expected[destination.offset(location)] =
                                source.bytes[source.offset(location)];
                        }
                    }
                }
            }
        }
        std::vector<std::uint8_t> actual(expected.size());
        check(cudaMemcpy(actual.data(), destination.device, actual.size(), cudaMemcpyDeviceToHost),
              "Read guarded destination");
        require(expected == actual, "Guarded range data, stride, or untouched padding differs");
        std::cout << "guarded range [" << begin << ',' << end << ") GQA " << receipt.bytes[0]
                  << " draft " << receipt.bytes[2] << '\n';
    }
}

}
