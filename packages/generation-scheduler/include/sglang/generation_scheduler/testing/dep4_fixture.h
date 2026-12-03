#pragma once

#include "sglang/model_dep_batch_api.h"

#include <array>
#include <condition_variable>
#include <mutex>
#include <span>
#include <string_view>
#include <vector>

namespace sglang::scheduler_test {

constexpr int ranks = 4;
constexpr int target_budget = 32768;
constexpr int million = 1048576;
constexpr int mixed_decode_marker = 301;
constexpr int fixture_pages = 8192;
constexpr auto observer_name = "test.scheduler-dep-observer";
constexpr auto provider_name = "scheduler-test-dep-model";
constexpr auto provider_version = "1.0.0";

enum class CachePlan { normal, small, legacy, empty, changed };

struct Admission {
    int marker;
    int rank;
    int hit;
    int replay_begin;
    int slot;
};

struct Lane {
    int marker;
    int phase;
    int begin;
    int end;
    int hit;
    int replay_begin;
    std::size_t pages;
};

struct Wave {
    std::array<std::vector<Lane>, ranks> lanes;
};

struct Observer {
    std::mutex mutex;
    std::condition_variable changed;
    CachePlan cache_plan = CachePlan::normal;
    bool block_next = false;
    bool blocked = false;
    std::vector<Admission> admissions;
    std::vector<Wave> waves;
    std::vector<Admission> retirements;
};
}

struct SglangModelMediaV1 {
    std::span<const int32_t> expanded_tokens;
    std::vector<SglangModelDepMediaSpanV1> spans;
    mutable bool admitted = false;
};
