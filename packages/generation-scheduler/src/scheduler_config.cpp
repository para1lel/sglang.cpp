#include "sglang/generation_scheduler/detail/scheduler_config.h"

#include "sglang/decoder_batch.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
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
    {"--max-active", &SglangSchedulerConfigV1::max_active, 1, 96},
    {
        "--max-num-batched-tokens",
        &SglangSchedulerConfigV1::max_num_batched_tokens,
        1,
        decoder_batch_max_step_tokens,
    },
    {"--mtp-steps", &SglangSchedulerConfigV1::mtp_steps, 0, 5},
    {"--mtp-k", &SglangSchedulerConfigV1::mtp_steps, 0, 5},
    {"--prefix-gqa-pages", &SglangSchedulerConfigV1::prefix_gqa_pages, 0, dimension_limit},
    {"--prefix-gdn-slots", &SglangSchedulerConfigV1::prefix_gdn_slots, 0, dimension_limit},
    {"--prefix-cache-entries", &SglangSchedulerConfigV1::prefix_cache_enabled, 0, 0},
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

void read_option(SchedulerOptions& options, const SglangPluginArgsV1& args, int& index) {
    const std::string_view name(args.argv[index]);
    if (name == "--trace-batches")
        options.config.trace_batches = 1;
    if (name == "--eager")
        options.config.eager = 1;
    const auto value = [&] {
        if (index + 1 == args.argc || std::string_view(args.argv[index + 1]).starts_with("--"))
            throw std::invalid_argument("Missing value for " + std::string(name));
        return args.argv[++index];
    };
    const auto* integer = std::ranges::find(integers, name, &IntegerOption::name);
    if (integer != std::end(integers)) {
        const int number = read_integer(value(), *integer);
        options.config.*integer->member = number;
        if (name == "--max-active")
            options.frontend_explicit = true;
        if (name == "--max-num-batched-tokens")
            options.dep.max_target_rows = number;
        if (name == "--mtp-steps" || name == "--mtp-k")
            options.dep.mtp_steps = number;
        return;
    }
    const auto read = [&](int min, int max) { return read_integer(value(), {name, {}, min, max}); };
    if (name == "--dep-cache-pages")
        options.dep.page_capacity = read(1, dimension_limit / SGLANG_MODEL_DEP_PAGE_TOKENS);
    if (name == "--dep-max-active")
        options.dep.max_lanes = read(1, 24);
    if (name == "--dep-max-target-rows")
        options.dep.max_target_rows = read(1, 32768);
    if (name == "--dep-max-waiting")
        options.dep_max_waiting = read(1, 96);
    if (name == "--dep-prefix-rewind")
        options.dep_prefix_rewind = read(0, 1048576);
    if (name == "--dep-mtp-steps")
        options.dep.mtp_steps = read(0, 5);
}
}

SchedulerOptions parse_scheduler_options(const SglangPluginArgsV1& arguments) {
    constexpr int page_capacity = (12ULL << 30) / SGLANG_MODEL_DEP_PAGE_BYTES;
    SchedulerOptions options{
        .config = {},
        .dep = {SGLANG_MODEL_DEP_PAGE_TOKENS, page_capacity, 24, 32768, 5, 0},
        .dep_prefix_rewind = 140,
        .dep_max_waiting = 64,
        .frontend_explicit = false,
    };
    options.config.max_active = decoder_default_max_running_requests;
    options.config.max_num_batched_tokens = decoder_default_max_num_batched_tokens;
    options.config.mtp_steps = decoder_max_mtp_steps;
    options.config.prefix_cache_enabled = 1;
    for (int index = 1; index < arguments.argc; ++index)
        read_option(options, arguments, index);
    return options;
}
}
