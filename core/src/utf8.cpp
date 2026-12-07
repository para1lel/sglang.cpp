#include "sglang/utf8.h"
#include <stdexcept>
namespace sglang {
namespace {
constexpr std::string_view kRepl = "\xef\xbf\xbd";
template <bool Decode> unsigned read_scalar(std::string_view bytes, char32_t& sc) {
    const auto first = static_cast<unsigned char>(bytes.front());
    const auto [size, lo, hi] = utf8_lead(first);
    if (size == 0 || size > bytes.size())
        return 0;
    if constexpr (Decode)
        sc = first & (0xffU >> (size == 1 ? 1 : size + 1));
    for (unsigned i = 1; i < size; ++i) {
        const auto b = static_cast<unsigned char>(bytes[i]);
        if (b < (i == 1 ? lo : 0x80) || b > (i == 1 ? hi : 0xbf))
            return 0;
        if constexpr (Decode)
            sc = (sc << 6) | (b & 0x3fU);
    }
    return size;
}
}
Utf8Lead utf8_lead(unsigned b) {
    if (b < 0x80)
        return {1, 0, 0};
    if (b < 0xc2 || b > 0xf4)
        return {0, 0, 0};
    if (b < 0xe0)
        return {2, 0x80, 0xbf};
    if (b < 0xf0)
        return {3, b == 0xe0 ? 0xa0U : 0x80U, b == 0xed ? 0x9fU : 0xbfU};
    return {4, b == 0xf0 ? 0x90U : 0x80U, b == 0xf4 ? 0x8fU : 0xbfU};
}
bool valid_utf8(std::string_view bytes) {
    for (char32_t u = 0; !bytes.empty();) {
        const auto n = read_scalar<false>(bytes, u);
        if (n == 0)
            return false;
        bytes.remove_prefix(n);
    }
    return true;
}
std::u32string read_utf8(std::string_view bytes) {
    std::u32string out;
    out.reserve(bytes.size());
    for (char32_t sc = 0; !bytes.empty();) {
        const auto n = read_scalar<true>(bytes, sc);
        if (n == 0)
            throw std::invalid_argument("Invalid UTF-8 input");
        out.push_back(sc), bytes.remove_prefix(n);
    }
    return out;
}
void append_utf8(std::string& out, char32_t sc) {
    if (sc < 0x80) {
        out.push_back(static_cast<char>(sc));
        return;
    }
    const unsigned sz = sc < 0x800 ? 2 : 3 + static_cast<unsigned>(sc >= 0x10000);
    out.push_back(static_cast<char>((0xffU << (8 - sz)) | (sc >> (6 * (sz - 1)))));
    for (unsigned i = sz - 1; i > 0; --i)
        out.push_back(static_cast<char>(0x80 | ((sc >> (6 * (i - 1))) & 0x3f)));
}
std::string Utf8Stream::push(std::string_view bytes) {
    std::string out;
    for (const unsigned char b : bytes) {
        if (size_ > 0) {
            if (b >= low_ && b <= high_) {
                pending_[size_++] = static_cast<char>(b), low_ = 0x80, high_ = 0xbf;
                if (size_ == expected_)
                    out.append(pending_.data(), size_), size_ = 0;
                continue;
            }
            out += kRepl, size_ = 0;
        }
        if (const auto [sz, lo, hi] = utf8_lead(b); sz == 1)
            out.push_back(static_cast<char>(b));
        else if (sz > 1)
            pending_[0] = static_cast<char>(b), size_ = 1, expected_ = sz, low_ = lo, high_ = hi;
        else
            out += kRepl;
    }
    return out;
}
std::string Utf8Stream::finish() {
    if (size_ == 0)
        return {};
    size_ = 0;
    return std::string(kRepl);
}
std::string repair_utf8(std::string_view bytes) {
    Utf8Stream s;
    auto t = s.push(bytes);
    return t += s.finish(), t;
}
}
