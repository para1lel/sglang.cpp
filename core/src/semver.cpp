#include "sglang/core/detail/semver.h"

#include <algorithm>

namespace sglang::core::detail {
namespace {

constexpr std::string_view whitespace = " \t\r\n";

bool digits(std::string_view text) {
    return !text.empty() && std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
}

bool number(std::string_view text) {
    return digits(text) && (text.size() == 1 || text.front() != '0');
}

std::string_view take_part(std::string_view& text, char separator) {
    const auto end = text.find(separator);
    const auto result = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    return result;
}

bool identifiers(std::string_view text, bool allow_numeric_leading_zeroes) {
    if (text.empty() || text.back() == '.')
        return false;
    while (!text.empty()) {
        const auto word = take_part(text, '.');
        if (word.empty() || !std::ranges::all_of(word, [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                       c == '-';
            })) {
            return false;
        }
        if (!allow_numeric_leading_zeroes && digits(word) && !number(word))
            return false;
    }
    return true;
}

std::strong_ordering compare_numbers(std::string_view lhs, std::string_view rhs) {
    const auto length = lhs.size() <=> rhs.size();
    return length == 0 ? lhs <=> rhs : length;
}

std::strong_ordering compare_prerelease(std::string_view lhs, std::string_view rhs) {
    if (lhs.empty() || rhs.empty())
        return static_cast<int>(lhs.empty()) <=> static_cast<int>(rhs.empty());
    while (!lhs.empty() && !rhs.empty()) {
        const auto left = take_part(lhs, '.');
        const auto right = take_part(rhs, '.');
        const bool left_numeric = digits(left);
        const bool right_numeric = digits(right);
        if (left_numeric != right_numeric)
            return right_numeric ? std::strong_ordering::greater : std::strong_ordering::less;
        const auto result = left_numeric ? compare_numbers(left, right) : left <=> right;
        if (result != 0)
            return result;
    }
    return static_cast<int>(rhs.empty()) <=> static_cast<int>(lhs.empty());
}

bool caret_matches(const SemVer& version, const SemVer& bound) {
    if (version < bound || version.major != bound.major)
        return false;
    if (bound.major != "0")
        return true;
    if (version.minor != bound.minor)
        return false;
    return bound.minor != "0" || version.patch == bound.patch;
}

bool comparison_matches(const SemVer& version, std::string_view operation, const SemVer& bound) {
    if (operation == "^")
        return caret_matches(version, bound);
    const auto relation = version <=> bound;
    if (operation == ">=")
        return relation >= 0;
    if (operation == "<=")
        return relation <= 0;
    if (operation == ">")
        return relation > 0;
    if (operation == "<")
        return relation < 0;
    return relation == 0;
}

std::string_view take_operation(std::string_view& comparison) {
    if (comparison.starts_with(">=") || comparison.starts_with("<=")) {
        const auto operation = comparison.substr(0, 2);
        comparison.remove_prefix(2);
        return operation;
    }
    if (comparison.starts_with('<') || comparison.starts_with('>') || comparison.starts_with('=') ||
        comparison.starts_with('^')) {
        const auto operation = comparison.substr(0, 1);
        comparison.remove_prefix(1);
        return operation;
    }
    return {};
}

}

std::optional<SemVer> SemVer::parse(std::string_view text) {
    const auto plus = text.find('+');
    if (plus != std::string_view::npos) {
        if (!identifiers(text.substr(plus + 1), true))
            return std::nullopt;
        text = text.substr(0, plus);
    }
    const auto dash = text.find('-');
    std::string_view prerelease;
    if (dash != std::string_view::npos) {
        prerelease = text.substr(dash + 1);
        if (!identifiers(prerelease, false))
            return std::nullopt;
        text = text.substr(0, dash);
    }
    const auto major = take_part(text, '.');
    const auto minor = take_part(text, '.');
    if (!number(major) || !number(minor) || !number(text))
        return std::nullopt;
    return SemVer{major, minor, text, prerelease};
}

std::strong_ordering SemVer::operator<=>(const SemVer& other) const {
    if (const auto order = compare_numbers(major, other.major); order != 0)
        return order;
    if (const auto order = compare_numbers(minor, other.minor); order != 0)
        return order;
    if (const auto order = compare_numbers(patch, other.patch); order != 0)
        return order;
    return compare_prerelease(prerelease, other.prerelease);
}

std::optional<bool> match_version_range(const SemVer& version, std::string_view range) {
    const auto first = range.find_first_not_of(whitespace);
    if (first == std::string_view::npos)
        return std::nullopt;
    range = range.substr(first, range.find_last_not_of(whitespace) - first + 1);
    if (range == "*")
        return true;
    bool matched = true;
    while (!range.empty()) {
        const auto end = range.find_first_of(whitespace);
        auto comparison = range.substr(0, end);
        const auto bound_start = range.find_first_not_of(whitespace, comparison.size());
        range =
            bound_start == std::string_view::npos ? std::string_view{} : range.substr(bound_start);
        const auto operation = take_operation(comparison);
        const auto bound = SemVer::parse(comparison);
        if (!bound)
            return std::nullopt;
        matched = matched && comparison_matches(version, operation, *bound);
    }
    return matched;
}

}
