#include "sglang/generation_scheduler/detail/scheduler_config.h"

#include "sglang/decoder_batch.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <string_view>

namespace sglang::server {
namespace {

constexpr auto dimension_limit = std::numeric_limits<int>::max();

struct IntegerOption {
    std::string_view name;
    decltype(&SglangSchedulerConfigV1::max_active) member;
    int minimum;
    int maximum;
};

constexpr IntegerOption integers[]{
    {"--max-active", &SglangSchedulerConfigV1::max_active, 1, decoder_batch_max_lanes},
    {
        "--max-num-batched-tokens",
        &SglangSchedulerConfigV1::max_num_batched_tokens,
        1,
        decoder_batch_max_step_tokens,
    },
    {"--mtp-steps", &SglangSchedulerConfigV1::mtp_steps, 0, decoder_max_mtp_steps},
    {"--mtp-k", &SglangSchedulerConfigV1::mtp_steps, 0, decoder_max_mtp_steps},
    {"--prefix-gqa-pages", &SglangSchedulerConfigV1::prefix_gqa_pages, 0, dimension_limit},
    {"--prefix-gdn-slots", &SglangSchedulerConfigV1::prefix_gdn_slots, 0, dimension_limit},
    {"--prefix-cache-entries", &SglangSchedulerConfigV1::lmcache_enabled, 0, 0},
};

int read_integer(std::string_view argument, const IntegerOption& option) {
    int value = 0;
    const auto* end = argument.end();
    const auto parsed = std::from_chars(argument.begin(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < option.minimum ||
        value > option.maximum) {
        if (option.name == "--prefix-cache-entries")
            throw std::invalid_argument("Only --prefix-cache-entries 0 is supported");
        const auto name = option.name == "--mtp-k" ? "--mtp-steps" : option.name;
        throw std::invalid_argument(std::string(name) + " must be in [" +
                                    std::to_string(option.minimum) + ", " +
                                    std::to_string(option.maximum) + ']');
    }
    return value;
}

bool takes_value(std::string_view option) {
    return option != "--trace-batches" && option != "--eager" && option != "--batch-cuda-graphs" &&
           option != "--enable-response-store" && !option.starts_with("--service-warm-seconds=");
}

void read_switch(SglangSchedulerConfigV1& config, std::string_view option) {
    if (option == "--trace-batches")
        config.trace_batches = 1;
    if (option == "--eager")
        config.eager = 1;
}

void read_option(SchedulerOptions& result, std::string_view option, const char* value) {
    if (option == "--lmcache-socket") {
        result.lmcache = decoder::LmCacheConfig{.endpoint = value};
        return;
    }
    const auto* integer = std::ranges::find(integers, option, &IntegerOption::name);
    if (integer != std::end(integers))
        result.config.*integer->member = read_integer(value, *integer);
}

}

SchedulerOptions parse_scheduler_options(const SglangPluginArgsV1& arguments) {
    SchedulerOptions options{};
    options.config.max_active = decoder_default_max_running_requests;
    options.config.max_num_batched_tokens = decoder_default_max_num_batched_tokens;
    options.config.mtp_steps = decoder_max_mtp_steps;
    options.config.lmcache_enabled = 1;
    for (int index = 1; index < arguments.argc; ++index) {
        const std::string_view option(arguments.argv[index]);
        if (!takes_value(option)) {
            read_switch(options.config, option);
            continue;
        }
        if (++index == arguments.argc)
            throw std::invalid_argument("Missing value for " + std::string(option));
        read_option(options, option, arguments.argv[index]);
    }
    return options;
}

}
