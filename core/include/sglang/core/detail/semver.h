#pragma once

#include <compare>
#include <optional>
#include <string_view>

namespace sglang::core::detail {

struct SemVer {
    std::string_view major;
    std::string_view minor;
    std::string_view patch;
    std::string_view prerelease;

    static std::optional<SemVer> parse(std::string_view text);
    std::strong_ordering operator<=>(const SemVer& other) const;
};

std::optional<bool> match_version_range(const SemVer& version, std::string_view range);

}
