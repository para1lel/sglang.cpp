#include "sglang/sequence_cache_api.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

constexpr int rows = 128;
constexpr int ranks = SGLANG_SEQUENCE_CACHE_MAX_RANKS;

void require(bool condition, const char* reason) {
    if (!condition)
        throw std::runtime_error(reason);
}

void check(int status, const SglangErrorV1& error) {
    require(status == 0, error.message);
}

SglangStringV1 string(std::string_view value) {
    return {value.data(), value.size()};
}

struct Memory {
    int references = 0;
    int allocations = 0;
    int frees = 0;
    std::size_t budget = std::size_t{1024} * 1024;
    std::size_t allocated_bytes = 0;
    std::vector<void*> live;

    ~Memory();

    static void retain(void* context);
    static void release(void* context);
    static int available(void* context, uint64_t* bytes, SglangErrorV1* error);
    static int allocate(void* context, size_t bytes, void** pointer, SglangErrorV1* error);
    SglangCacheMemoryV1 api();
};

Memory::~Memory() {
    for (auto* pointer : live)
        std::free(pointer);
}

void Memory::retain(void* context) {
    ++static_cast<Memory*>(context)->references;
}

void Memory::release(void* context) {
    --static_cast<Memory*>(context)->references;
}

int Memory::available(void* context, uint64_t* bytes, [[maybe_unused]] SglangErrorV1* error) {
    *bytes = static_cast<Memory*>(context)->budget;
    return 0;
}

int Memory::allocate(void* context, size_t bytes, void** pointer,
                     [[maybe_unused]] SglangErrorV1* error) {
    *pointer = std::calloc(1, bytes);
    if (*pointer == nullptr)
        return SGLANG_CACHE_ERROR;
    auto& memory = *static_cast<Memory*>(context);
    memory.live.push_back(*pointer);
    ++memory.allocations;
    memory.allocated_bytes += bytes;
    return 0;
}

SglangCacheMemoryV1 Memory::api() {
    return {
        .owner = {this, retain, release},
        .available = available,
        .allocate = allocate,
        .deallocate =
            [](auto* context, void* pointer) {
                auto& memory = *static_cast<Memory*>(context);
                require(std::erase(memory.live, pointer) == 1, "Unexpected fixture deallocation");
                ++memory.frees;
                std::free(pointer);
            },
        .quarantine = []([[maybe_unused]] void* context) {},
        .export_allocation =
            []([[maybe_unused]] auto* context, [[maybe_unused]] const void* pointer,
               [[maybe_unused]] std::size_t bytes, [[maybe_unused]] SglangCacheExportV1* result,
               [[maybe_unused]] SglangErrorV1* error) { return SGLANG_CACHE_ERROR; },
        .copy =
            []([[maybe_unused]] auto* context, void* to, std::size_t to_pitch, const void* from,
               std::size_t from_pitch, auto width, std::size_t height,
               [[maybe_unused]] void* stream, [[maybe_unused]] SglangErrorV1* error) {
                auto* dest = static_cast<std::byte*>(to);
                const auto* source = static_cast<const std::byte*>(from);
                for (std::size_t row = 0; row < height; ++row)
                    std::memcpy(dest + (row * to_pitch), source + (row * from_pitch), width);
                return 0;
            },
        .record_ready = []([[maybe_unused]] void* context, [[maybe_unused]] auto* device,
                           [[maybe_unused]] uint8_t* event,
                           [[maybe_unused]] SglangCacheRefV1* lease,
                           [[maybe_unused]] SglangErrorV1* error) { return SGLANG_CACHE_ERROR; },
    };
}

struct Read {
    explicit Read(const SglangSequenceCacheV1& api);
    ~Read();
    Read(const Read&) = delete;
    Read& operator=(const Read&) = delete;
    Read(Read&&) = delete;
    Read& operator=(Read&&) = delete;

    static void receive(void* context, const SglangCacheResidentV1* result);

    const SglangSequenceCacheV1& api;
    SglangCachePageV1 page{};
    std::array<SglangCacheCheckpointV1, ranks> checkpoints{};
    int gqa = 0;
    int gdn = 0;
};

Read::Read(const SglangSequenceCacheV1& api) : api(api) {
}

Read::~Read() {
    api.release_lease(page.lease);
    for (const auto& checkpoint : checkpoints)
        api.release_lease(checkpoint.lease);
}

void Read::receive(void* context, const SglangCacheResidentV1* result) {
    auto& read = *static_cast<Read*>(context);
    read.gqa = result->gqa_tokens;
    read.gdn = result->gdn_tokens;
    if (result->gqa_count == 1) {
        read.page = result->gqa[0];
        read.api.retain_lease(read.page.lease);
    }
    for (std::size_t rank = 0; rank < read.checkpoints.size(); ++rank) {
        auto& checkpoint = read.checkpoints[rank];
        checkpoint = result->gdn[rank];
        if (checkpoint.lease != nullptr)
            read.api.retain_lease(checkpoint.lease);
    }
}

using Keys = std::array<const SglangCacheKeysV1*, ranks>;
using PoolRanks = std::array<SglangCachePoolRankV1, ranks>;

Keys keys(const SglangSequenceCacheV1& api, void* provider, int32_t first = 0) {
    const std::array<int32_t, rows> prompt{first};
    Keys result{};
    SglangErrorV1 error{};
    for (int rank = 0; rank < ranks; ++rank) {
        SglangCacheKeysV1* key = nullptr;
        const SglangCacheKeysInitV1 input{
            string("model"), ranks, rank, 1, 1, rows, prompt.data(), nullptr, rows, rows, rows,
        };
        check(api.create_keys(provider, &input, &key, &error), error);
        result[rank] = key;
    }
    return result;
}

void verify_key(const SglangSequenceCacheV1& api, const SglangCacheKeysV1* keys, int end,
                std::string_view expected) {
    std::array<char, 64> digest{};
    SglangErrorV1 error{};
    check(api.key(keys, end, digest.data(), &error), error);
    require(std::string_view(digest.data(), digest.size()) == expected, "Prefix digest changed");
}

void verify_text_keys(const SglangSequenceCacheV1& api, void* provider) {
    constexpr int count = 3;
    constexpr std::array<int32_t, count> prompt{7, -4, 13};
    const SglangCacheKeysInitV1 init{
        string(std::string_view("rank0\0model", 11)),
        ranks,
        0,
        1,
        1,
        5,
        prompt.data(),
        nullptr,
        prompt.size(),
        count,
        count,
    };
    SglangErrorV1 error{};
    SglangCacheKeysV1* keys = nullptr;
    check(api.create_keys(provider, &init, &keys, &error), error);
    require(api.matches_rank(keys, ranks, 0) != 0 && api.matches_rank(keys, ranks, 1) == 0,
            "Prefix key rank changed");
    verify_key(api, keys, 0, "ba180ec17634bd7b8ac035c59b30180a65af3d98388b7c96e3b700eb24d22825");
    verify_key(api, keys, 1, "a30aa85d99abb34cbfe7c08b22a810e83a0bfa1828352fe9bf0f584dd462af05");
    verify_key(api, keys, 3, "412ab249043bba428a961600607fd02f1b4b7646ea5d06891a81530682479591");

    SglangCacheKeysV1* first = nullptr;
    SglangCacheKeysV1* second = nullptr;
    check(api.fork_keys(keys, &first, &error), error);
    check(api.fork_keys(keys, &second, &error), error);
    api.release_keys(keys);
    check(api.append_key(first, 91, &error), error);
    check(api.append_key(first, 19, &error), error);
    check(api.append_key(second, -91, &error), error);
    require(api.same_prefix(first, second, count) != 0 &&
                api.same_prefix(first, second, count + 1) == 0,
            "Forked keys did not preserve and then diverge from the original prefix");
    verify_key(api, first, 4, "8e2b76b5bbb1a5c1575a6d8c49cd2c0134500d6771cd7f1d58fc2ad0eceba7f1");
    verify_key(api, first, 5, "f6563be1825fad333697fb758075eed438e466647fb68e49464ca6d3632457e9");
    verify_key(api, second, 4, "78e8a732b063b7f99ea9b7b4e9470f4eca7f8838d1062538b69c2d471dbe0a70");
    require(api.append_key(first, 31, &error) != 0 && api.tokens(first, 1) == 5,
            "Append over capacity changed the prefix");
    api.release_keys(second);
    api.release_keys(first);
}

void verify_media_keys(const SglangSequenceCacheV1& api, void* provider) {
    std::array<char, 64> media{};
    for (std::size_t i = 0; i < media.size(); ++i)
        media[i] = static_cast<char>(i);
    const std::array<SglangCacheKeyRowV1, 3> prompt{
        SglangCacheKeyRowV1{7, {2, 3, 5}, -1, {}},
        SglangCacheKeyRowV1{-4, {7, 9, 11}, 42, {media.data(), media.size()}},
        SglangCacheKeyRowV1{13, {19, 23, 29}, -1, {}},
    };
    const SglangCacheKeysInitV1 init{
        string(std::string_view("rank1\0model", 11)),
        ranks,
        1,
        1,
        1,
        5,
        nullptr,
        prompt.data(),
        prompt.size(),
        3,
        31,
    };
    SglangErrorV1 error{};
    SglangCacheKeysV1* keys = nullptr;
    check(api.create_keys(provider, &init, &keys, &error), error);
    verify_key(api, keys, 2, "62da372d6263cfeaa19cef7ed8f90439023de87d801080ad76f08d4096875a2b");
    verify_key(api, keys, 3, "6f1b417340eb44736f45cb3afeb228a493ca4afbab8a2e5e17bebc719b46e034");
    check(api.append_key(keys, 91, &error), error);
    verify_key(api, keys, 4, "efcb423dd827a232d3a3da73b95ac51b93916c8c17eefcf876122b2c5dd28191");
    api.release_keys(keys);
}

void fill(const SglangSequenceCacheV1& api, const SglangCachePoolV1* pool, const Keys& keys) {
    const SglangCacheResidentV1 empty{};
    SglangErrorV1 error{};
    const auto* slab = api.pool_slab(pool, 0);
    Read page(api);
    Read checkpoint(api);
    check(api.pool_reserve_pages(pool, &empty, {rows, 0}, &page, Read::receive, &error), error);
    check(api.pool_reserve_checkpoint(pool, nullptr, &checkpoint, Read::receive, &error), error);
    require(page.page.lease != nullptr, "Expected one resident page");
    const SglangCachePageRangeV1 range{&page.page, 1, 0, rows};
    for (int rank = 0; rank < ranks; ++rank) {
        SglangCacheSlabViewV1 view{};
        check(api.slab_view(slab, rank, 0, &view, &error), error);
        view.key_payload[0] = static_cast<uint8_t>(rank + 1);
        auto* data = static_cast<uint8_t*>(checkpoint.checkpoints[rank].data);
        require(data != nullptr, "Expected resident checkpoint buffer");
        data[0] = static_cast<uint8_t>(rank + 1);
    }
    check(api.pool_publish_pages(pool, keys.data(), keys.size(), nullptr, &range, 0, 0, &error),
          error);
    check(api.pool_publish_checkpoint(pool, keys.data(), keys.size(), nullptr, rows - 1,
                                      checkpoint.checkpoints.data(), 0, &error),
          error);
    Read attention_only(api);
    check(api.pool_lookup(pool, keys.data(), keys.size(), rows, 0, &attention_only, Read::receive,
                          &error),
          error);
    require(attention_only.gqa == rows && attention_only.gdn == 0,
            "Unaligned checkpoint must not hide resident attention or become reusable");
    check(api.pool_publish_checkpoint(pool, keys.data(), keys.size(), nullptr, rows,
                                      checkpoint.checkpoints.data(), 0, &error),
          error);
}

SglangCachePoolV1* create_pool(const SglangSequenceCacheV1& api, void* provider,
                               const SglangCachePoolOptionsV1& options) {
    SglangCachePoolV1* pool = nullptr;
    SglangErrorV1 error{};
    check(api.create_pool(provider, &options, &pool, &error), error);
    return pool;
}

void verify_reclaim(const SglangSequenceCacheV1& api, void* provider,
                    SglangCachePoolOptionsV1 options) {
    options.max_pages = 2;
    auto* pool = create_pool(api, provider, options);
    const auto oldest = keys(api, provider);
    const auto newest = keys(api, provider, 1);
    const SglangCacheResidentV1 empty{};
    SglangErrorV1 error{};
    const auto publish = [&](const Keys& ranked, bool backed) {
        Read page(api);
        check(api.pool_reserve_pages(pool, &empty, {rows, 0}, &page, Read::receive, &error), error);
        require(page.page.id != nullptr, "Missing resident page");
        const SglangCachePageRangeV1 range{&page.page, 1, 0, rows};
        check(api.pool_publish_pages(pool, ranked.data(), ranked.size(), nullptr, &range, 0, 0,
                                     &error),
              error);
        if (backed) {
            for (int i = 0; i < 2; ++i) {
                check(api.pool_publish_pages(pool, ranked.data(), ranked.size(), nullptr, &range, 0,
                                             1, &error),
                      error);
            }
        }
        return *page.page.id;
    };
    for (const bool backed : {true, false}) {
        const int first = publish(oldest, false);
        const int second = publish(newest, backed);
        {
            Read victim(api);
            check(api.pool_reserve_pages(pool, &empty, {rows, 0}, &victim, Read::receive, &error),
                  error);
            require(victim.page.id != nullptr && *victim.page.id == (backed ? second : first),
                    "Changed backed priority or resident LRU ordering");
        }
        SglangCachePoolStatsV1 stats{};
        api.pool_stats(pool, &stats);
        require(stats.backed_evictions == 1 && stats.unbacked_evictions == (backed ? 0U : 1U),
                "Incorrect reclaim accounting after publication or reset");
        check(api.pool_reset(pool, &error), error);
    }
    for (const auto* key : oldest)
        api.release_keys(key);
    for (const auto* key : newest)
        api.release_keys(key);
    api.release_pool(pool);
}

struct CapacityCase {
    std::size_t rank_count;
    int expected_pages;
    int max_pages = 0;
    bool draft = true;
};

void verify_capacity(const SglangSequenceCacheV1& api, void* provider, const CapacityCase& test) {
    const auto [rank_count, expected_pages, max_pages, draft] = test;
    constexpr std::size_t page = std::size_t{2} * 128 * (256 + 8);
    constexpr int checkpoint_slots = 2;
    constexpr auto checkpoint_bytes = std::size_t{256} * checkpoint_slots;
    const int slab_count = 1 + static_cast<int>(draft);
    std::array<Memory, ranks> memory{};
    PoolRanks devices{};
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
        const int heads = static_cast<int>(rank) + 1;
        const int fit = rank == 0 && rank_count > 1 ? expected_pages + 4 : expected_pages;
        memory[rank].budget = (slab_count * page * heads * fit) + checkpoint_bytes;
        if (max_pages > 0)
            memory[rank].budget += slab_count * page * heads;
        devices[rank] = {memory[rank].api(), {16, 16, 16, 16}, 0, static_cast<int>(rank), heads};
    }
    const SglangCachePoolOptionsV1 options{
        .identity = {string("capacity"), string("layout"), 1},
        .ranks = devices.data(),
        .rank_count = rank_count,
        .enabled = 1,
        .draft = static_cast<int>(draft),
        .lanes = 1,
        .max_pages = max_pages,
        .max_checkpoints = checkpoint_slots,
        .max_tokens = rows,
        .target_layers = 1,
    };
    auto* pool = create_pool(api, provider, options);
    const auto* target_slab = api.pool_slab(pool, 0);
    const auto* draft_slab = api.pool_slab(pool, 1);
    require(target_slab != nullptr, "Missing target KV slab");
    require((draft_slab != nullptr) == draft, "Incorrect draft KV slab availability");
    SglangErrorV1 error{};
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
        SglangCacheSlabViewV1 view{};
        check(api.slab_view(target_slab, static_cast<int>(rank), 0, &view, &error), error);
        require(view.page_count == expected_pages, "Wrong target KV slab page capacity");
        if (draft) {
            check(api.slab_view(draft_slab, static_cast<int>(rank), 0, &view, &error), error);
            require(view.page_count == expected_pages, "Wrong draft KV slab page capacity");
        }
    }
    SglangCachePoolStatsV1 stats{};
    api.pool_stats(pool, &stats);
    api.release_pool(pool);
    require(stats.gqa_page_capacity == expected_pages, "Wrong logical GQA page capacity");
    require(stats.gdn_slot_capacity == checkpoint_slots, "Incorrect GDN slot reservation");
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
        const auto bytes = (slab_count * page * (rank + 1) * expected_pages) + checkpoint_bytes;
        require(memory[rank].allocated_bytes == bytes, "Wrong per-rank resident allocation size");
        require(memory[rank].references == 0 && memory[rank].allocations == memory[rank].frees,
                "Capacity check leaked resident cache storage");
    }
}

void verify(const SglangSequenceCacheV1& api, const SglangCachePoolV1* pool, const Keys& keys,
            Read& read) {
    SglangErrorV1 error{};
    check(api.pool_lookup(pool, keys.data(), keys.size(), rows, 0, &read, Read::receive, &error),
          error);
    require(read.gqa == rows && read.gdn == rows, "Retained pool lost resident prefix state");
    const auto* slab = api.pool_slab(pool, 0);
    for (int rank = 0; rank < ranks; ++rank) {
        SglangCacheSlabViewV1 view{};
        check(api.slab_view(slab, rank, 0, &view, &error), error);
        require(view.key_payload[0] == rank + 1, "Retained pool lost resident attention bytes");
        const auto* data = static_cast<const uint8_t*>(read.checkpoints[rank].data);
        require(data != nullptr && data[0] == rank + 1, "Retained pool lost checkpoint bytes");
    }
}

void verify_rebuild(const SglangSequenceCacheV1& api, void* provider, const Keys& keys,
                    const SglangCachePoolOptionsV1& options) {
    auto* pool = create_pool(api, provider, options);
    SglangErrorV1 error{};
    {
        Read read(api);
        check(
            api.pool_lookup(pool, keys.data(), keys.size(), rows, 0, &read, Read::receive, &error),
            error);
        require(read.gqa == 0 && read.gdn == 0, "Incompatible pool reused stale prefix state");
    }
    fill(api, pool, keys);
    api.release_pool(pool);
}

constexpr std::size_t stride = 6144;
constexpr std::array<std::size_t, 4> planes{3072, 1536, 768, 768};
using Pair = std::array<std::array<unsigned char, stride>, ranks>;

struct Loans {
    Pair bank{};
    SglangCacheLoanEvictV1 reclaim = nullptr;
    void* cache = nullptr;
    int owners = 0;
    int depth = 0;
    int copies = 0;
    int releases = 0;
    int quarantines = 0;
    bool allocated = false;
    bool fail = false;
    bool unfenced = false;

    static void set_reclaimer(void* context, void* cache_context, SglangCacheLoanEvictV1 callback) {
        static_cast<Loans*>(context)->bind(cache_context, callback);
    }

    void bind(void* cache_context, SglangCacheLoanEvictV1 callback) {
        require(depth == 1 && (!allocated || callback != nullptr), "Unsafe detach");
        cache = cache_context;
        reclaim = callback;
    }

    SglangCacheLoanMemoryV1 table() {
        return {
            sizeof(SglangCacheLoanMemoryV1),
            {
                this,
                [](void* p) { ++static_cast<Loans*>(p)->owners; },
                [](void* p) { --static_cast<Loans*>(p)->owners; },
            },
            [](void* p) { require(++static_cast<Loans*>(p)->depth == 1, "Nested coordinator"); },
            [](void* p) {
                require(--static_cast<Loans*>(p)->depth == 0, "Unbalanced coordinator");
            },
            set_reclaimer,
            [](void* p, const size_t* bytes, void** pointers, SglangErrorV1*) {
                auto& self = *static_cast<Loans*>(p);
                require(self.depth == 1, "Uncoordinated placement");
                if (self.allocated)
                    return 0;
                for (int rank = 0; rank < ranks; ++rank) {
                    require(bytes[rank] == stride, "Wrong rank stride");
                    pointers[rank] = self.bank[rank].data();
                }
                self.allocated = true;
                return 1;
            },
            [](void* p, void* const* pointers) {
                auto& self = *static_cast<Loans*>(p);
                require(self.depth == 1 && self.allocated, "Uncoordinated release");
                for (int rank = 0; rank < ranks; ++rank)
                    require(pointers[rank] == self.bank[rank].data(), "Partial pair retirement");
                self.allocated = false;
                ++self.releases;
            },
            [](void* p, const SglangCacheLoanCopyRankV1* copy, int32_t* complete,
               SglangErrorV1* error) {
                auto& self = *static_cast<Loans*>(p);
                require(self.depth == 1 && self.allocated, "Unprotected copy");
                ++self.copies;
                for (int rank = 0; rank < ranks; ++rank) {
                    if (rank == 1 && self.fail) {
                        std::strcpy(error->message, "Injected rank 1 copy failure");
                        *complete = !self.unfenced;
                        return -1;
                    }
                    for (std::size_t plane = 0; plane < planes.size(); ++plane) {
                        require(copy[rank].bytes[plane] == planes[plane],
                                "Wrong ranked plane size");
                        std::memcpy(copy[rank].destinations[plane], copy[rank].sources[plane],
                                    planes[plane]);
                    }
                }
                *complete = 1;
                return 0;
            },
            [](void* p, void* const*) {
                auto& self = *static_cast<Loans*>(p);
                require(self.depth == 1 && self.allocated, "Uncoordinated quarantine");
                self.allocated = false;
                ++self.quarantines;
            },
            {1, 2},
            ranks,
        };
    }
};

using LoanDestinations = std::array<SglangCacheLoanRestoreRankV1, ranks>;

LoanDestinations loan_destinations(Pair& result) {
    LoanDestinations restore{};
    for (int rank = 0; rank < ranks; ++rank) {
        std::size_t offset = 0;
        for (std::size_t plane = 0; plane < planes.size(); ++plane) {
            restore[rank].planes[plane] = result[rank].data() + offset;
            offset += planes[plane];
        }
        restore[rank].stream = &result[rank];
    }
    return restore;
}

void verify_ranked_restore(const SglangSequenceCacheV1& api, const SglangCachePoolV1* pool,
                           Loans& loans, const SglangCacheCheckpointQueryV1& query) {
    Pair result{};
    const auto restore = loan_destinations(result);
    SglangErrorV1 error{};
    Read legacy(api);
    check(api.pool_lookup_checkpoint(pool, query, &legacy, Read::receive, &error), error);
    require(legacy.checkpoints[0].lease == nullptr, "Loan escaped as a retained pointer");
    int32_t end = -1;
    check(api.pool_restore_checkpoint_loan(pool, query, rows, restore.data(), &end, &error), error);
    require(end == 0 && loans.copies == 1, "Ineligible restore wrote state");
    loans.fail = true;
    require(api.pool_restore_checkpoint_loan(pool, query, 0, restore.data(), &end, &error) ==
                    SGLANG_CACHE_LOAN_ERROR &&
                end == 0 && loans.quarantines == 0 && loans.allocated,
            "Fenced partial-copy failure exposed or discarded state");
    loans.fail = false;
    check(api.pool_restore_checkpoint_loan(pool, query, 0, restore.data(), &end, &error), error);
    require(end == rows, "Ranked restore missed");
    for (int rank = 0; rank < ranks; ++rank)
        require(std::ranges::all_of(
                    result[rank], [rank](unsigned char value) { return value == 19 + (3 * rank); }),
                "Ranked restore changed checkpoint bytes");
}

void verify_duplicate_loan(const SglangSequenceCacheV1& api, const SglangCachePoolV1* pool,
                           Loans& loans, const Keys& oldest, const Keys& newest) {
    SglangErrorV1 error{};
    const SglangCacheCheckpointQueryV1 recent{newest.data(), newest.size(), rows, 1};
    const auto copies = loans.copies;
    {
        Read snapshot(api);
        check(api.pool_lookup_checkpoint(pool, recent, &snapshot, Read::receive, &error), error);
        require(snapshot.checkpoints[0].data != nullptr, "Newer primary is absent");
        check(api.pool_publish_checkpoint(pool, oldest.data(), oldest.size(), nullptr, rows,
                                          snapshot.checkpoints.data(), 0, &error),
              error);
    }
    require(loans.copies == copies, "Duplicate publication copied an existing loan");
    ++loans.depth;
    loans.reclaim(loans.cache, 1, loans.bank[1].data(), stride);
    --loans.depth;
    Read snapshot(api);
    check(api.pool_lookup_checkpoint(pool, recent, &snapshot, Read::receive, &error), error);
    require(snapshot.checkpoints[0].data != nullptr && !loans.allocated,
            "Duplicate publication changed checkpoint eviction order");
}

void attach_loans(const SglangSequenceCacheV1& api, const SglangCachePoolV1* pool,
                  const SglangCacheLoanMemoryV1& table) {
    SglangErrorV1 error{};
    auto wrong = table;
    wrong.storage_owners[1] = 3;
    require(api.pool_set_checkpoint_loans(pool, &wrong, &error) == SGLANG_CACHE_DECLINED,
            "Accepted a wrong storage owner");
    wrong = table;
    --wrong.struct_size;
    require(api.pool_set_checkpoint_loans(pool, &wrong, &error) == SGLANG_CACHE_DECLINED,
            "Accepted a truncated owner table");
    check(api.pool_set_checkpoint_loans(pool, &table, &error), error);
}

void verify_loan_fault(const SglangSequenceCacheV1& api, SglangCachePoolV1* pool, Loans& loans,
                       const SglangCacheCheckpointQueryV1& query) {
    SglangErrorV1 error{};
    loans.fail = true;
    loans.unfenced = true;
    Pair result{};
    const auto restore = loan_destinations(result);
    int32_t end = -1;
    require(api.pool_restore_checkpoint_loan(pool, query, 0, restore.data(), &end, &error) ==
                    SGLANG_CACHE_LOAN_ERROR &&
                end == 0 && loans.quarantines == 1 && !loans.allocated,
            "Unfenced paired copy did not quarantine");
    {
        Read refused(api);
        require(api.pool_reserve_checkpoint(pool, nullptr, &refused, Read::receive, &error) ==
                        SGLANG_CACHE_LOAN_ERROR &&
                    refused.checkpoints[0].data == nullptr,
                "Poisoned primary storage was reissued");
    }
    api.release_pool(pool);
    require(loans.owners == 0 && loans.reclaim == nullptr,
            "Poisoned pool retained registered callback");
}

void verify_loans(const SglangSequenceCacheV1& api, void* provider,
                  std::array<Memory, ranks>& memory) {
    require(api.struct_size == sizeof(api), "Missing optional API tail");
    PoolRanks devices{};
    for (int rank = 0; rank < ranks; ++rank) {
        memory[rank].budget = stride * 12;
        devices[rank] = {
            memory[rank].api(),
            {planes[0], planes[1], planes[2], planes[3]},
            static_cast<uint64_t>(rank + 1),
            rank,
            1,
        };
    }
    SglangCachePoolOptionsV1 options{
        {string("loans"), string("layout"), 7},
        devices.data(),
        devices.size(),
        1,
        0,
        1,
        1,
        1,
        rows,
        1,
    };
    SglangErrorV1 error{};
    Loans loans;
    const auto table = loans.table();
    auto* pool = create_pool(api, provider, options);
    require(api.pool_set_checkpoint_loans(pool, &table, &error) == SGLANG_CACHE_DECLINED,
            "Explicit checkpoint cap extended");
    api.release_pool(pool);
    options.max_checkpoints = 0;
    pool = create_pool(api, provider, options);
    attach_loans(api, pool, table);
    const auto old = keys(api, provider, 1);
    const auto recent = keys(api, provider, 2);
    const auto publish = [&](const Keys& keys, unsigned char seed) {
        Read capture(api);
        check(api.pool_reserve_checkpoint(pool, nullptr, &capture, Read::receive, &error), error);
        for (int rank = 0; rank < ranks; ++rank) {
            require(capture.checkpoints[rank].data != nullptr, "Absent primary");
            std::memset(capture.checkpoints[rank].data, seed + (3 * rank), stride);
        }
        check(api.pool_publish_checkpoint(pool, keys.data(), keys.size(), nullptr, rows,
                                          capture.checkpoints.data(), 0, &error),
              error);
    };
    publish(old, 19);
    {
        Read pinned(api);
        check(api.pool_lookup_checkpoint(pool, {old.data(), old.size(), rows, 1}, &pinned,
                                         Read::receive, &error),
              error);
        Read empty(api);
        check(api.pool_reserve_checkpoint(pool, nullptr, &empty, Read::receive, &error), error);
        require(pinned.checkpoints[0].data != nullptr && empty.checkpoints[0].data == nullptr &&
                    !loans.allocated,
                "Pinned primary was migrated or overwritten");
    }
    publish(recent, 31);
    require(loans.allocated && loans.copies == 1, "Missing ranked primary migration");
    const SglangCacheCheckpointQueryV1 query{old.data(), old.size(), rows, 0};
    verify_ranked_restore(api, pool, loans, query);
    ++loans.depth;
    loans.reclaim(loans.cache, 1, loans.bank[1].data() + stride - 8, 8);
    --loans.depth;
    require(!loans.allocated && loans.releases == 1, "Rank 1 collision did not release pair");
    SglangCachePoolStatsV1 stats{};
    api.pool_stats(pool, &stats);
    require(stats.unbacked_evictions == 2 && stats.entries == 0,
            "Ordinary pressure did not use shared LRU order");
    publish(old, 19);
    publish(recent, 31);
    verify_duplicate_loan(api, pool, loans, old, recent);
    publish(old, 19);
    check(api.pool_reset(pool, &error), error);
    require(!loans.allocated && loans.releases == 3 && loans.owners == 1,
            "Reset leaked a loan or lost the coordinator");
    check(api.pool_set_checkpoint_loans(pool, nullptr, &error), error);
    require(loans.owners == 0 && loans.reclaim == nullptr,
            "Detach left callback or reference alive");

    check(api.pool_set_checkpoint_loans(pool, &table, &error), error);
    publish(old, 19);
    publish(recent, 31);
    verify_loan_fault(api, pool, loans, query);
    pool = create_pool(api, provider, options);
    api.pool_stats(pool, &stats);
    require(stats.entries == 0 && memory[0].allocations == 6 && memory[1].allocations == 6,
            "Poisoned pool was reused during compatible reattachment");
    for (const auto* value : old)
        api.release_keys(value);
    for (const auto* value : recent)
        api.release_keys(value);
    api.release_pool(pool);
}

void exercise(const SglangPluginV1& plugin, SglangCapabilityV1 cap, void* provider) {
    const auto& api = *static_cast<const SglangSequenceCacheV1*>(cap.api);
    verify_text_keys(api, provider);
    verify_media_keys(api, provider);
    verify_capacity(api, provider, {.rank_count = 1, .expected_pages = 4});
    verify_capacity(api, provider, {.rank_count = 2, .expected_pages = 3});
    verify_capacity(api, provider, {.rank_count = 1, .expected_pages = 1});
    verify_capacity(api, provider, {.rank_count = 2, .expected_pages = 2, .max_pages = 2});
    verify_capacity(api, provider, {.rank_count = 1, .expected_pages = 4, .draft = false});
    verify_capacity(api, provider,
                    {.rank_count = 2, .expected_pages = 2, .max_pages = 2, .draft = false});
    const auto ranked_keys = keys(api, provider);
    std::array<Memory, ranks> memory{};
    PoolRanks devices{};
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        devices[rank] = {memory[rank].api(), {16, 16, 16, 16}, rank + 1, static_cast<int>(rank), 1};
    }
    SglangCachePoolOptionsV1 options{
        {string("weights-v1"), string("layout-v1"), 1},
        devices.data(),
        devices.size(),
        1,
        0,
        1,
        8,
        2,
        rows,
        1,
    };
    auto* pool = create_pool(api, provider, options);
    fill(api, pool, ranked_keys);
    api.release_pool(pool);
    pool = create_pool(api, provider, options);
    SglangErrorV1 error{};
    {
        Read read(api);
        verify(api, pool, ranked_keys, read);
        for (const auto& rank : memory)
            require(rank.allocations == 2, "Compatible reattach allocated fresh slabs");
    }
    api.release_pool(pool);
    options.identity.semantics = string("weights-v2");
    verify_rebuild(api, provider, ranked_keys, options);
    options.identity.layout = string("layout-v2");
    verify_rebuild(api, provider, ranked_keys, options);
    devices.back().storage_owner = 3;
    verify_rebuild(api, provider, ranked_keys, options);
    pool = create_pool(api, provider, options);
    {
        Read read(api);
        verify(api, pool, ranked_keys, read);
        api.release_pool(pool);
        for (const auto* key : ranked_keys)
            api.release_keys(key);
        require(plugin.stop(provider, &error) != 0, "Provider stopped while leases were alive");
    }
    verify_reclaim(api, provider, options);
    std::array<Memory, ranks> loan_memory{};
    verify_loans(api, provider, loan_memory);
    check(plugin.stop(provider, &error), error);
    for (const auto& rank : memory) {
        require(rank.references == 0, "Provider retained memory owners after stop");
        require(rank.frees == rank.allocations, "Provider leaked resident cache allocations");
    }
    for (const auto& rank : loan_memory) {
        require(rank.references == 0, "Provider retained loan memory owners after stop");
        require(rank.live.size() == 2 && rank.frees + 2 == rank.allocations,
                "Provider released quarantined slabs or retained healthy slabs");
    }
}
}

int main(int argc, char* const* argv) try {
    require(argc == 2, "Pass the sequence-cache package library path");
    const auto library_path = std::filesystem::canonical(argv[1]);
    auto* library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr)
        throw std::runtime_error(dlerror());
    const auto entry =
        reinterpret_cast<const SglangPluginV1* (*)()>(dlsym(library, "sglang_plugin_v1"));
    require(entry != nullptr, "Missing sequence-cache plugin entry point");
    const auto* plugin = entry();
    SglangErrorV1 error{};
    void* provider = nullptr;
    check(plugin->start(nullptr, nullptr, &provider, &error), error);
    SglangCapabilityV1 capability{};
    check(plugin->get_capability(provider, SGLANG_SEQUENCE_CACHE_CAPABILITY, &capability, &error),
          error);
    exercise(*plugin, capability, provider);
    require(dlclose(library) == 0, "Could not unload sequence-cache package");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
