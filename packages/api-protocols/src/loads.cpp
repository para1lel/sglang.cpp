#include "sglang/server/loads.h"

#include "sglang/json.h"
#include "sglang/server/batch_client.h"
#include "sglang/server/http.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <span>
#include <type_traits>

namespace sglang::server {
namespace {

std::string_view trim(std::string_view text) {
    constexpr std::string_view whitespace = " \t\n\r\f\v";
    const auto first = text.find_first_not_of(whitespace);
    if (first == std::string_view::npos)
        return {};
    return text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

struct LoadFilters {
    std::optional<std::string> rank;
    std::string include;
    bool prometheus = false;
};

LoadFilters read_filters(std::string_view query) {
    LoadFilters filters;
    while (!query.empty()) {
        const auto end = query.find('&');
        const auto field = query.substr(0, end);
        const auto equals = field.find('=');
        const auto key = decode_url(field.substr(0, equals), true);
        const auto value =
            equals == std::string_view::npos ? std::string_view{} : field.substr(equals + 1);
        if (key == "dp_rank") {
            filters.rank = decode_url(value, true);
        } else if (key == "include") {
            filters.include = decode_url(value, true);
        } else if (key == "format") {
            filters.prometheus = decode_url(value, true) == "prometheus";
        }
        query.remove_prefix(end == std::string_view::npos ? query.size() : end + 1);
    }
    return filters;
}

std::optional<int> read_rank(std::string_view input, int ranks) {
    input = trim(input);
    const bool negative = input.starts_with('-');
    if (!input.empty() && (input.front() == '+' || input.front() == '-'))
        input.remove_prefix(1);
    if (input.empty() || input.front() < '0' || input.front() > '9')
        return std::nullopt;

    int rank = 0;
    bool fractional = false;
    bool needs_digit = false;
    for (const char symbol : input) {
        if (symbol >= '0' && symbol <= '9') {
            if (fractional && symbol != '0')
                return std::nullopt;
            if (!fractional) {
                rank = std::min((rank * 10) + (symbol - '0'), ranks);
            }
            needs_digit = false;
        } else if (symbol == '_' && !needs_digit && !fractional) {
            needs_digit = true;
        } else if (symbol == '.' && !needs_digit && !fractional) {
            fractional = true;
            needs_digit = true;
        } else {
            return std::nullopt;
        }
    }
    return needs_digit ? std::nullopt : std::optional<int>{negative ? -rank : rank};
}

std::optional<bool> includes_queues(std::string_view include) {
    if (include.empty())
        return true;
    bool queues = false;
    bool valid = true;
    constexpr std::array<std::string_view, 5> other_sections{
        "core", "memory", "spec", "lora", "disagg",
    };
    for (;;) {
        const auto end = include.find(',');
        const auto section = trim(include.substr(0, end));
        if (section == "all")
            return true;
        if (section == "queues") {
            queues = true;
        } else if (std::find(other_sections.begin(), other_sections.end(), section) ==
                   other_sections.end()) {
            valid = false;
        }
        if (end == std::string_view::npos)
            return valid ? std::optional<bool>{queues} : std::nullopt;
        include.remove_prefix(end + 1);
    }
}

struct LoadMetric {
    std::string_view name;
    std::string value;
};

void append_metric(std::string& body, const LoadMetric& metric) {
    body.append(",\"").append(metric.name).append("\":").append(metric.value);
}

void append_gauge(std::string& body, const LoadMetric& metric, std::size_t rank, bool first,
                  std::string_view section = std::string_view{}) {
    if (first) {
        body.append("# TYPE sglang_").append(section).append(metric.name).append(" gauge\n");
    }
    body.append("sglang_").append(section).append(metric.name).append("{dp_rank=\"");
    body.append(std::to_string(rank)).append("\"} ").append(metric.value).push_back('\n');
}

using RankMetrics = std::array<LoadMetric, 4>;

RankMetrics rank_metrics(LoadSnapshot snapshot, const SglangSchedulerDepRankV1* state,
                         double epoch) {
    const auto running = state != nullptr ? state->active : snapshot.running;
    const auto waiting = state != nullptr ? state->waiting : snapshot.waiting;
    return {
        LoadMetric{"timestamp", std::to_string(epoch)},
        LoadMetric{"num_running_reqs", std::to_string(running)},
        LoadMetric{"num_waiting_reqs", std::to_string(waiting)},
        LoadMetric{"max_running_requests", std::to_string(snapshot.capacity)},
    };
}

void write_load_prometheus(const Socket& connection, std::span<const RankMetrics> ranks,
                           std::size_t first, bool queues) {
    std::string body;
    if (ranks.empty()) {
        body = '\n';
    } else {
        for (std::size_t index = 0; index < ranks.front().size(); ++index) {
            for (std::size_t i = 0; i < ranks.size(); ++i) {
                append_gauge(body, ranks[i][index], first + i, i == 0);
            }
        }
        if (queues) {
            for (std::size_t i = 0; i < ranks.size(); ++i) {
                append_gauge(body, {"waiting", ranks[i][2].value}, first + i, i == 0, "queues_");
            }
        }
    }
    write_raw_response(connection, "200 OK", body, "text/plain; version=0.0.4; charset=utf-8");
}

void write_load_json(const Socket& connection, LoadSnapshot snapshot,
                     std::span<const RankMetrics> ranks, std::size_t first, bool queues,
                     int accelerators, std::chrono::system_clock::time_point now) {
    const auto seconds = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
    std::array<char, 26> timestamp{};
    if (gmtime_r(&seconds, &utc) == nullptr ||
        std::strftime(timestamp.data(), timestamp.size(), "%Y-%m-%dT%H:%M:%S+00:00", &utc) == 0U) {
        throw std::runtime_error("Cannot format load snapshot time");
    }
    std::string body = R"({"timestamp":)";
    json::append_quoted(body, timestamp.data());
    body += R"(,"version":null,"accelerator":)";
    if (snapshot.accelerator.empty()) {
        body += "null";
    } else {
        json::append_quoted(body, snapshot.accelerator);
    }
    body += R"(,"num_accelerators":)" + std::to_string(accelerators) + R"(,"loads":[)";
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        if (i != 0) {
            body += ',';
        }
        body += R"({"dp_rank":)" + std::to_string(first + i);
        const auto& core = ranks[i];
        for (const auto& metric : core) {
            append_metric(body, metric);
        }
        if (queues) {
            body.append(R"(,"queues":{"waiting":)").append(core[2].value).push_back('}');
        }
        body += '}';
    }
    body += "]}";
    write_json(connection, "200 OK", body);
}

void write_snapshot(const Socket& connection, LoadSnapshot snapshot, std::size_t first,
                    std::size_t count, bool queues, bool prometheus,
                    const SglangSchedulerDepMetricsV1* dep) {
    const auto now = std::chrono::system_clock::now();
    const std::chrono::duration<double> epoch = now.time_since_epoch();
    constexpr auto rank_capacity = std::extent_v<decltype(SglangSchedulerDepMetricsV1::ranks)>;
    std::array<RankMetrics, rank_capacity> metrics;
    const auto selected = std::span(metrics).first(count);
    if (dep != nullptr) {
        snapshot.capacity = dep->max_active_per_rank;
        const auto states = std::span(dep->ranks).subspan(first, count);
        for (std::size_t i = 0; i < selected.size(); ++i) {
            selected[i] = rank_metrics(snapshot, &states[i], epoch.count());
        }
    } else if (count != 0) {
        selected.front() = rank_metrics(snapshot, nullptr, epoch.count());
    }
    if (prometheus) {
        write_load_prometheus(connection, selected, first, queues);
    } else {
        write_load_json(connection, snapshot, selected, first, queues,
                        dep != nullptr ? dep->rank_count : 1, now);
    }
}
}

void write_loads(const Socket& connection, const HttpRequest& request, LoadSnapshot snapshot,
                 const SglangSchedulerDepMetricsV1* dep) {
    if (request.method != "GET") {
        write_get_only(connection, request.method == "HEAD");
        return;
    }
    const auto filters = read_filters(request.query);
    const int ranks = dep != nullptr ? dep->rank_count : 1;
    const auto rank = filters.rank ? read_rank(*filters.rank, ranks) : std::optional<int>{0};
    if (!rank) {
        std::string message =
            "query.dp_rank: Input should be a valid integer, unable to parse string as an integer"
            " (input: ";
        json::append_quoted(message, *filters.rank);
        message += ')';
        write_tokenization_error(connection, {"400 Bad Request", "Bad Request", message});
        return;
    }
    const bool present = *rank >= 0 && *rank < ranks;
    const auto queues = present ? includes_queues(filters.include) : std::optional<bool>{false};
    if (!queues) {
        write_raw_response(connection, "500 Internal Server Error", "Internal Server Error",
                           "text/plain; charset=utf-8");
        return;
    }
    const auto first = present ? static_cast<std::size_t>(*rank) : 0;
    const int requested = filters.rank ? 1 : ranks;
    const auto count = present ? static_cast<std::size_t>(requested) : 0;
    write_snapshot(connection, snapshot, first, count, *queues, filters.prometheus, dep);
}

namespace {

void append_tp_ar_metrics(std::string& text, const decoder::TpArCounters& counters) {
    const auto emit_rank = [&text](std::string_view name, std::size_t rank, auto value) {
        text += name;
        text += R"({engine="0",rank=")";
        text += std::to_string(rank);
        text += "\"} ";
        text += std::to_string(value);
        text += '\n';
    };
    const auto emit_width = [&text](std::string_view name, std::size_t rank, std::uint64_t width,
                                    std::string_view transport, auto value) {
        text += name;
        text += R"({engine="0",rank=")";
        text += std::to_string(rank);
        text += "\",width=\"";
        text += std::to_string(width);
        if (!transport.empty()) {
            text += "\",transport=\"";
            text += transport;
        }
        text += "\"} ";
        text += std::to_string(value);
        text += '\n';
    };
    for (std::size_t rank = 0; rank < counters.per_rank.size(); ++rank) {
        const auto& per_rank = counters.per_rank[rank];
        emit_rank("tp2_ar_calls_total", rank, per_rank.ar_calls_total);
        emit_rank("tp2_ar_mnnvl_oneshot_total", rank, per_rank.ar_mnnvl_oneshot_total);
        emit_rank("tp2_ar_mnnvl_twoshot_total", rank, per_rank.ar_mnnvl_twoshot_total);
        emit_rank("tp2_ar_nccl_total", rank, per_rank.ar_nccl_total);
        emit_rank("tp2_ar_fallback_disabled_total", rank, per_rank.ar_fallback_disabled_total);
        emit_rank("tp2_ar_fallback_setup_unavailable_total", rank,
                  per_rank.ar_fallback_setup_unavailable_total);
        emit_rank("tp2_ar_fallback_oversize_total", rank, per_rank.ar_fallback_oversize_total);
        emit_rank("tp2_ar_fallback_capture_mismatch_total", rank,
                  per_rank.ar_fallback_capture_mismatch_total);
        emit_rank("tp2_ar_fallback_unaligned_total", rank, per_rank.ar_fallback_unaligned_total);
        emit_rank("tp2_ar_fallback_after_error_total", rank,
                  per_rank.ar_fallback_after_error_total);
        emit_rank("tp2_ar_vendor_failed_total", rank, per_rank.ar_vendor_failed_total);
        emit_rank("tp2_ar_bytes_payload_total", rank, per_rank.ar_bytes_payload_total);
        emit_rank("tp2_ar_bytes_aggregated_total", rank, per_rank.ar_bytes_aggregated_total);
    }
    for (const auto& width : counters.widths) {
        for (std::size_t rank = 0; rank < width.mnnvl_calls_total.size(); ++rank) {
            emit_width("tp2_ar_width_calls_total", rank, width.width, "mnnvl",
                       width.mnnvl_calls_total[rank]);
            emit_width("tp2_ar_width_calls_total", rank, width.width, "nccl",
                       width.nccl_calls_total[rank]);
            emit_width("tp2_ar_width_payload_bytes_total", rank, width.width, "",
                       width.bytes_payload_total[rank]);
        }
    }
}

template <typename Emit>
void emit_resident_prefix_metrics(const DecoderPrefixCacheStats& cache, const Emit& emit) {
    emit("sglang_cpp:prefix_cache_entries", cache.entries);
    emit("sglang_cpp:prefix_cache_pages", cache.pages);
    emit("sglang_cpp:prefix_cache_device_bytes", cache.device_bytes);
    emit("sglang_cpp:prefix_cache_hits_total", cache.hits);
    emit("sglang_cpp:prefix_cache_stores_total", cache.stores);
    emit("sglang_cpp:prefix_cache_evictions_total", cache.evictions);
    emit("sglang_cpp:prefix_cache_draft_device_bytes", cache.draft_device_bytes);
    emit("sglang_cpp:prefix_cache_draft_cached_rows_total", cache.draft_cached_rows);
    emit("sglang_cpp:prefix_cache_draft_prefill_rows_total", cache.draft_prefill_rows);
    emit("sglang_cpp:prefix_cache_draft_misses_total", cache.draft_misses);
    emit("sglang_cpp:prefix_gqa_page_capacity", cache.gqa_page_capacity);
    emit("sglang_cpp:prefix_gdn_slot_capacity", cache.gdn_slot_capacity);
    emit("sglang_cpp:prefix_gqa_resident_hits_total", cache.gqa_resident_hits);
    emit("sglang_cpp:prefix_gqa_resident_tokens_total", cache.gqa_resident_tokens);
    emit("sglang_cpp:prefix_gdn_resident_hits_total", cache.gdn_resident_hits);
    emit("sglang_cpp:prefix_gdn_resident_tokens_total", cache.gdn_resident_tokens);
}

void append_dep_metrics(std::string& text, const SglangSchedulerDepMetricsV1& dep) {
    const auto emit = [&text](std::string_view name, auto value) {
        text += "sglang_cpp:dep_";
        text += name;
        text += ' ';
        text += std::to_string(value);
        text += '\n';
    };
    emit("rank_count", dep.rank_count);
    emit("max_active_per_rank", dep.max_active_per_rank);
    emit("max_target_rows_per_rank", dep.max_target_rows_per_rank);
    emit("max_waiting_per_rank", dep.max_waiting_per_rank);
    emit("prefix_rewind_rows", dep.rewind_rows);
    emit("page_tokens", dep.page_tokens);
    emit("page_bytes", dep.page_bytes);
    emit("page_capacity_per_rank", dep.page_capacity_per_rank);
    emit("cache_epoch", dep.cache_epoch);
    emit("waves_total", dep.waves);
    for (int rank = 0; rank < dep.rank_count; ++rank) {
        const auto& values = dep.ranks[rank];
        const auto rank_label = "{dp_rank=\"" + std::to_string(rank) + "\"} ";
        const auto emit_rank = [&](std::string_view name, auto value) {
            text += "sglang_cpp:dep_";
            text += name;
            text += rank_label;
            text += std::to_string(value);
            text += '\n';
        };
        emit_rank("routed_total", values.routed);
        emit_rank("admitted_total", values.admitted);
        emit_rank("queue_wait_ns_total", values.queue_wait_ns);
        emit_rank("cache_hits_total", values.cache_hits);
        emit_rank("cache_misses_total", values.cache_misses);
        emit_rank("matched_rows_total", values.matched_rows);
        emit_rank("replay_rows_total", values.replay_rows);
        emit_rank("fresh_rows_total", values.fresh_rows);
        emit_rank("verify_rows_total", values.verify_rows);
        emit_rank("draft_rows_total", values.draft_rows);
        emit_rank("accepted_draft_rows_total", values.accepted_draft_rows);
        emit_rank("evictions_total", values.evictions);
        emit_rank("dummy_waves_total", values.dummy_waves);
        emit_rank("dummy_wave_ns_total", values.dummy_wave_ns);
        emit_rank("cancelled_waiters_total", values.cancelled_waiters);
        emit_rank("cancelled_active_total", values.cancelled_active);
        emit_rank("queue_rejections_total", values.queue_rejections);
        emit_rank("capacity_rejections_total", values.capacity_rejections);
        emit_rank("active", values.active);
        emit_rank("waiting", values.waiting);
        emit_rank("resident_pages", values.resident_pages);
        emit_rank("pinned_pages", values.pinned_pages);
        emit_rank("max_active_observed", values.max_active_observed);
        emit_rank("max_target_rows_observed", values.max_target_rows_observed);
    }
}
}

std::string format_metrics(const BatchMetrics& metrics, LoadSnapshot snapshot) {
    const auto running = snapshot.running;
    const auto waiting = snapshot.waiting;
    std::string text = "# Native sglang.cpp metrics\n";
    const auto emit = [&text](std::string_view name, auto value) {
        text += name;
        text += "{engine=\"0\"} ";
        text += std::to_string(value);
        text += '\n';
    };
    const int capacity = metrics.cache.gqa_page_capacity;
    emit("vllm:num_requests_running", running);
    emit("vllm:num_requests_waiting", waiting);
    emit("vllm:kv_cache_usage_perc",
         capacity > 0 ? static_cast<double>(metrics.cache.pages) / capacity : 0.0);
    emit("vllm:prompt_tokens_total", metrics.prompt_tokens);
    emit("vllm:generation_tokens_total", metrics.generation_tokens);
    emit("vllm:prefix_cache_hits_total", metrics.cache.cached_tokens);
    emit("vllm:request_prefill_kv_computed_tokens_count", metrics.prefill_requests);
    emit("vllm:request_prefill_kv_computed_tokens_sum", metrics.cache.prefill_tokens);
    emit_resident_prefix_metrics(metrics.cache, emit);
    emit("sglang_cpp:resident_admission_retries_total", metrics.resident_admission_retries);
    emit("sglang_cpp:mailbox_grace_timeouts_total", metrics.mailbox_grace_timeouts);
    emit("sglang_cpp:admission_waiting_for_capacity", metrics.admission_waiting_for_capacity);
    emit("sglang_cpp:prefix_prefill_checkpoints_planned_total",
         metrics.cache.prefill_checkpoints_planned);
    emit("sglang_cpp:prefix_prefill_checkpoints_resident_total",
         metrics.cache.prefill_checkpoints_resident);
    emit("sglang_cpp:prefix_prefill_checkpoints_published_total",
         metrics.cache.prefill_checkpoints_published);
    emit("sglang_cpp:prefix_prefill_checkpoints_declined_total",
         metrics.cache.prefill_checkpoints_declined);
    emit("sglang_cpp:decoder_pending_release_bytes", metrics.cache.pending_release_bytes);
    emit("sglang_cpp:decoder_failed_release_bytes", metrics.cache.failed_release_bytes);
    emit("sglang_cpp:prefix_gqa_computed_tokens_total", metrics.cache.gqa_computed_tokens);
    if (metrics.tp_ar_present) {
        append_tp_ar_metrics(text, metrics.tp_ar);
    }
    if (metrics.dep) {
        append_dep_metrics(text, *metrics.dep);
    }
    if (metrics.dep_all_ranks_active_waves) {
        text += "sglang_dep_all_ranks_active_waves_total ";
        text += std::to_string(*metrics.dep_all_ranks_active_waves);
        text += '\n';
    }
    return text;
}

}
