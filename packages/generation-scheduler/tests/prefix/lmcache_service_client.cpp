#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/server/batch_cache.h"

#include <chrono>
#include <cstddef>
#include <future>
#include <iostream>
#include <string>
#include <thread>

using namespace sglang::decoder;
using namespace sglang::server;
using namespace std::chrono_literals;

namespace {

using Keys = std::vector<std::shared_ptr<PrefixCacheKeys>>;
using Device = std::array<std::uint8_t, 16>;
constexpr int checkpoint = 64;

void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}

PrefixDeviceTransfer view(int rank) {
    PrefixDeviceTransfer transfer{};
    transfer.transfer.device[0] = static_cast<uint8_t>(rank + 1);
    transfer.transfer.allocations.push_back({{}, 4});
    transfer.layout.gdn.end = checkpoint;
    for (unsigned i = 0; i < 4; ++i)
        transfer.layout.gdn.planes[i] = {{0, i}, 1};
    return transfer;
}

void synchronize_delayed_daemon() {
    std::string command;
    require(static_cast<bool>(std::getline(std::cin, command)) && command == "held",
            "missing daemon gate");
}

BatchCacheRead lookup(BatchCache& cache, const Keys& keys) {
    const auto done = std::make_shared<std::promise<BatchCacheRead>>();
    auto result = done->get_future();
    cache.lookup([keys](std::string_view) { return keys; }, checkpoint, false,
                 std::make_shared<std::atomic_bool>(false),
                 [done](BatchCacheRead read) { done->set_value(std::move(read)); });
    require(result.wait_for(1s) == std::future_status::ready, "prefix lookup stuck");
    return result.get();
}

void readiness_case(BatchCache& cache, const Keys& keys) {
    require(!cache.metrics().available, "startup accepted a daemon missing a configured UUID");
    const auto cold = lookup(cache, keys);
    require(cold.keys == keys, "unavailable daemon discarded resident prefix keys");
    require(cold.match.usable_gqa == 0 && cold.match.usable_gdn == 0 &&
                cold.match.usable_draft == 0 && !cache.metrics().available,
            "missing GPU UUID enabled ranked cache lookup");
    cache.reset();
    require(!cache.metrics().available, "namespace reset bypassed ranked readiness");

    std::cout << "restart\n" << std::flush;
    synchronize_delayed_daemon();
    const auto recovered = lookup(cache, keys);
    require(recovered.keys == keys && recovered.match.usable_gdn == 0 && cache.metrics().available,
            "ranked lookup did not recover after daemon restart");
}

void registration_cases(BatchCache& cache, const Keys& keys) {
    for (const std::string which : {"count", "null", "device", "duplicate", "cancel"}) {
        auto const join = cache.begin_restore();
        const auto first = view(0);
        auto peer = view(1);
        auto second_keys = keys;
        auto const pending = cache.restore(join, keys, first, {});
        require(pending.wait_for(0s) == std::future_status::timeout, "early restore");
        if (which == "cancel") {
            join->fail();
        } else {
            if (which == "count")
                second_keys.pop_back();
            if (which == "null")
                second_keys[1].reset();
            if (which == "device")
                peer.transfer.device[0] = 10;
            if (which == "duplicate")
                peer.transfer.device = first.transfer.device;
            bool rejected = false;
            try {
                cache.restore(join, second_keys, peer, {});
            } catch (const std::logic_error&) {
                rejected = true;
            }
            require(rejected, "invalid peer registered");
        }
        require(pending.wait_for(1s) == std::future_status::ready, "abandoned restore wedged");
        bool failed = false;
        try {
            failed = !pending.get();
        } catch (const std::exception&) {
            failed = true;
        }
        require(failed, "invalid restore published");
    }
    std::shared_ptr<void> reservation;
    require(cache.reserve_store(reservation), "reservation rejected");
    auto pairing = std::make_shared<BatchStorePairing>();
    auto const physical = std::make_shared<std::atomic_uint64_t>(0);
    auto const owner = std::make_shared<int>(0);
    auto first = view(0);
    first.store_owner = owner;
    cache.store(pairing, keys, nullptr, 0, std::move(first), reservation, physical, {});
    auto bad_keys = keys;
    bad_keys[1].reset();
    bool rejected = false;
    try {
        cache.store(pairing, bad_keys, nullptr, 0, view(1), reservation, physical, {});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && owner.use_count() == 2, "partial store lost ownership");
    reservation.reset();
    pairing.reset();
    require(owner.use_count() == 1 && !cache.stores_pending() && *physical == 0U, "orphan store");
    cache.reset();
}

void store_case(BatchCache& cache, const Keys& keys, const std::string& mode) {
    auto pair = std::make_shared<BatchStorePairing>();
    auto const owner = std::make_shared<int>(0);
    auto const physical = std::make_shared<std::atomic_uint64_t>(0);
    std::array<std::promise<void>, 2> notifications;
    std::shared_ptr<void> ticket;
    std::shared_ptr<void> blocker;
    require(cache.reserve_store(ticket) && cache.reserve_store(blocker), "capacity setup");
    require(cache.reserve_store(ticket) && !cache.store_capacity(), "ticket double charged");
    for (int const rank : {1, 0}) {
        auto lane = view(rank);
        lane.store_owner = owner;
        cache.store(pair, keys, nullptr, 0, std::move(lane), ticket, physical,
                    [&notifications, rank] { notifications[rank].set_value(); });
    }
    ticket.reset();
    pair.reset();
    synchronize_delayed_daemon();
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (cache.metrics().rank_written_bytes[0][1] != 4 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    const auto held = cache.metrics();
    require(*physical == 1 && held.rank_stores == std::vector<std::uint64_t>({1, 0}) &&
                held.rank_written_bytes[0][1] == 4 && held.rank_written_bytes[1][1] == 0,
            "physical store receipt hidden behind delayed peer");
    require(cache.stores_pending() && held.gdn_written_bytes == 0U && held.gqa_written_tokens == 0U,
            "logical store receipt published before delayed peer finished");
    require(!cache.store_capacity() && owner.use_count() == 3 && cache.metrics().stores == 0U,
            "released checkpoint before delayed peer finished");
    std::cout << "release\n" << std::flush;
    for (auto& n : notifications) {
        require(n.get_future().wait_for(3s) == std::future_status::ready, "lost store callback");
    }
    blocker.reset();
    const auto stats = cache.metrics();
    const bool success = mode == "success";
    require(owner.use_count() == 1 && !cache.stores_pending() && cache.store_capacity(),
            "store retained views or reservations");
    const auto credited = static_cast<std::uint64_t>(success);
    require(*physical == (success ? 2U : 1U) && stats.stores == credited, "store count");
    require(stats.rank_stores == std::vector<std::uint64_t>{1, credited}, "rank store count");
    require(stats.rank_written_bytes[0][1] == 4 && stats.rank_written_bytes[1][1] == 4 * credited,
            "physical receipts");
    require(stats.gdn_written_bytes == (success ? 8U : 0U), "logical receipt bytes");
    require(stats.gqa_written_tokens == (success ? 3U : 0U), "logical token credit");
    require(stats.declined_stores == static_cast<std::uint64_t>(mode == "decline") &&
                stats.io_errors == static_cast<std::uint64_t>(mode == "error"),
            "incorrect failure accounting");
    require(stats.available == (mode != "error"), "store availability after rank failure");
}

void restore_case(BatchCache& cache, const Keys& keys, const std::string& mode) {
    const auto a = view(0);
    const auto b = view(1);
    auto const join = cache.begin_restore();
    auto const f = cache.restore(join, keys, a, {});
    auto const peer = cache.restore(join, keys, b, {});
    synchronize_delayed_daemon();
    join->fail();
    require(f.wait_for(0s) == std::future_status::timeout, "owner abandoned armed restore");
    if (mode == "stop")
        cache.stop_restores();
    if (mode == "stop") {
        require(f.wait_for(50ms) == std::future_status::timeout, "stop released armed GET");
    }
    std::cout << "release\n" << std::flush;
    require(f.wait_for(3s) == std::future_status::ready, "restore worker stuck");
    const bool success = mode == "success";
    require(f.get() == success && peer.get() == success, "inconsistent joint restore");
    const auto stats = cache.metrics();
    const auto credited = static_cast<std::uint64_t>(success);
    require(stats.rank_restores == std::vector<std::uint64_t>{credited, credited}, "restores");
    require(stats.rank_read_bytes[0][1] == 4 * credited && stats.rank_read_bytes[1][1] == credited,
            "restore must use actual per-rank receipts");
    require(stats.gdn_read_bytes == 5 * credited, "joint restore receipt");
    if (mode == "error") {
        require(!stats.available, "restore failure left ranked cache available");
    }
    cache.reset();
}

}

int main(int argc, char* const* argv) try {
    if (argc != 4)
        return 1;
    std::vector<Device> devices(2);
    devices[0][0] = 1;
    devices[1][0] = 2;
    BatchCache cache({argv[1], "service", 2000}, devices, "service", 1);
    Keys keys;
    for (int r = 0; r < 2; ++r) {
        const auto layout = tp2_prefix_cache_layout(r);
        keys.push_back(std::make_shared<PrefixCacheKeys>(std::vector<int>(checkpoint, 52), "test",
                                                         nullptr, &layout));
    }
    const std::string action = argv[2];
    if (action == "readiness") {
        readiness_case(cache, keys);
        return 0;
    }
    require(cache.metrics().available, "shared daemon unavailable");
    if (action == "register") {
        registration_cases(cache, keys);
    } else if (action == "reset") {
        bool failed = false;
        try {
            cache.reset();
        } catch (const CacheResetUnavailable&) {
            failed = true;
        }
        require(failed && cache.metrics().io_errors == 1 && !cache.metrics().available,
                "failed rank reset claimed success");
    } else if (action == "store") {
        store_case(cache, keys, argv[3]);
    } else if (action == "restore") {
        restore_case(cache, keys, argv[3]);
    } else {
        throw std::logic_error("unknown test action");
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
