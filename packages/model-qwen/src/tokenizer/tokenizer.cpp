#include "sglang/tokenizer/tokenizer.h"

#include "sglang/json.h"
#include "sglang/tokenizer/digest.h"
#include "sglang/tokenizer/regex.h"
#include "sglang/tokenizer/unicode.h"
#include "sglang/utf8.h"

#include <openssl/evp.h>
#include <unicode/bytestream.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/uniset.h>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace sglang {
namespace {
using Str = std::string;
using Sv = std::string_view;
using U32 = std::u32string;
using U32v = std::u32string_view;
using Sz = std::size_t;
using U8 = unsigned char;
using Inv = std::invalid_argument;
template <class T> using Vec = std::vector<T>;
using Flags = std::span<const U8>;
constexpr unsigned kLet = 1, kMrk = 2, kNum = 4, kSp = 8, kPun = 16, kCjk = 32, kWrd = 3;
static_assert(U_ICU_VERSION_MAJOR_NUM == 78 && U_ICU_VERSION_MINOR_NUM == 3);
constexpr auto arr = [](auto... xs) { return std::array{xs...}; };
constexpr auto i32 = [](auto x) { return static_cast<int>(x); };
constexpr auto u32 = [](auto x) { return static_cast<unsigned>(x); };
constexpr auto sz = [](auto x) { return static_cast<Sz>(x); };
constexpr auto u8 = [](auto x) { return static_cast<U8>(x); };
constexpr auto uc = [](auto x) { return static_cast<UChar32>(x); };
constexpr auto c32 = [](auto x) { return static_cast<char32_t>(x); };
constexpr auto icu_ok = [](UErrorCode s) {
    if (U_FAILURE(s) != 0)
        throw std::runtime_error(u_errorName(s));
};
constexpr auto is_nl = [](char32_t c) { return c == U'\r' || c == U'\n'; };
constexpr auto is_asc = [](Sv b) { return std::ranges::all_of(b, [](U8 c) { return c < 128; }); };
constexpr auto fits = [](Sv b) { return b.size() <= sz(INT32_MAX) / 4; };
constexpr auto age_le = [](UChar32 c, unsigned m) {
    UVersionInfo a{};
    return u_charAge(c, a), a[0] < m || (a[0] == m && a[1] == 0);
};
constexpr auto skip = [](Sz e, Sz n, auto p) {
    while (e < n && p(e))
        ++e;
    return e;
};
const icu::FilteredNormalizer2& nfc9() {
    static const icu::UnicodeSet flt = [] {
        UErrorCode s = U_ZERO_ERROR;
        icu::UnicodeSet u(icu::UnicodeString(u"[:age=9.0:]"), s);
        return icu_ok(s), u.freeze(), u;
    }();
    static const auto norm = [] {
        UErrorCode s = U_ZERO_ERROR;
        const auto* base = icu::Normalizer2::getNFCInstance(s);
        return icu_ok(s), icu::FilteredNormalizer2(*base, flt);
    }();
    return norm;
}
template <bool P = false> unsigned props(char32_t c) {
    if (c < 128) {
        if ((c | 32U) >= U'a' && (c | 32U) <= U'z')
            return kLet;
        if (c >= U'0' && c <= U'9')
            return kNum;
        if (c == U' ' || (c >= 9 && c <= 13))
            return kSp;
        return P && c >= 33 && c <= 126 ? kPun : 0;
    }
    const auto p = uc(c);
    if (!age_le(p, 16))
        return 0;
    const auto g = U_GET_GC_MASK(p);
    constexpr auto ms =
        arr(std::pair{U_GC_L_MASK, kLet}, std::pair{U_GC_M_MASK, kMrk},
            std::pair{U_GC_N_MASK, kNum}, std::pair{U_GC_P_MASK | U_GC_S_MASK, kPun});
    for (Sz i = 0; i < (P ? 4U : 3U); ++i)
        if ((g & ms[i].first) != 0)
            return ms[i].second;
    return u_isUWhiteSpace(p) != 0 ? kSp : 0;
}
U32 norm_large(U32 in) {
    using Sc = std::pair<char32_t, unsigned>;
    const auto& n = nfc9();
    Vec<Sc> dec;
    icu::UnicodeString m;
    for (const auto pt : in)
        if (const auto p = uc(pt); n.getDecomposition(p, m) == 0)
            dec.emplace_back(pt, n.getCombiningClass(p));
        else
            for (int i = 0; i < m.length();) {
                const auto s = m.char32At(i);
                dec.emplace_back(c32(s), n.getCombiningClass(s));
                i += 1 + i32(s > 0xffff);
            }
    for (auto it = dec.begin(); it != dec.end();) {
        const auto end = std::find_if(it, dec.end(), [](const Sc& s) { return s.second == 0; });
        if (end - it > 1)
            std::stable_sort(it, end, [](const Sc& a, const Sc& b) { return a.second < b.second; });
        it = end == dec.end() ? end : end + 1;
    }
    in.clear();
    auto st = U32::npos;
    unsigned prev = 0;
    for (const auto [pt, cc] : dec) {
        if (st != U32::npos && (prev == 0 || prev < cc))
            if (const auto c = n.composePair(uc(in[st]), uc(pt)); c >= 0) {
                in[st] = c32(c);
                continue;
            }
        if (cc == 0)
            st = in.size();
        in.push_back(pt), prev = cc;
    }
    return in;
}
Str norm_checked(Sv bytes) {
    if (!valid_utf8(bytes))
        throw Inv("Invalid UTF-8 input");
    Str out;
    icu::StringByteSink<Str> sink(&out);
    UErrorCode s = U_ZERO_ERROR;
    nfc9().normalizeUTF8(0, {bytes.data(), static_cast<int32_t>(bytes.size())}, sink, nullptr, s);
    return icu_ok(s), out;
}
Sz match_apos(U32v t, Sz s) {
    if (t[s] != U'\'')
        return 0;
    static constexpr std::array<U32v, 7> os{U"s", U"t", U"re", U"ve", U"m", U"ll", U"d"};
    const auto sfx = t.substr(s + 1);
    for (const auto o : os)
        if (sfx.size() >= o.size() &&
            std::equal(o.begin(), o.end(), sfx.begin(), [](char32_t e, char32_t c) {
                const auto lo = c >= U'A' && c <= U'Z' ? c + 32 : c;
                return e == (c == 0x17f ? U's' : lo);
            }))
            return s + 1 + o.size();
    return 0;
}
template <bool Ds> Sz piece_end(U32v t, Flags f, Sz s) {
    const auto n = t.size();
    const auto has = [&](Sz i, unsigned w) { return (f[i] & w) != 0; };
    if constexpr (!Ds) {
        if (const auto e = match_apos(t, s); e != 0)
            return e;
    } else if (t[s] < 128 && has(s, kPun) && s + 1 < n && t[s + 1] < 128 && has(s + 1, kLet)) {
        return skip(s + 1, n, [&](Sz i) { return t[i] < 128 && has(i, kLet); });
    }
    constexpr unsigned blk = Ds ? kPun : kLet | kNum;
    if (has(s, kWrd) || (!is_nl(t[s]) && !has(s, blk) && s + 1 < n && has(s + 1, kWrd)))
        return skip(s + 1, n, [&](Sz i) { return has(i, kWrd); });
    if (!Ds && has(s, kNum))
        return s + 1;
    const auto sym = [&](Sz i) { return Ds ? has(i, kPun) : f[i] == 0; };
    if (const auto e = s + sz(t[s] == U' '); e < n && sym(e))
        return skip(skip(e, n, sym), n, [&](Sz i) { return is_nl(t[i]); });
    Sz e = s;
    Sz le = s;
    for (; e < n && has(e, kSp); ++e)
        if (is_nl(t[e]))
            le = e + 1;
    if (le != s)
        return le;
    return e == n || e <= s + 1 ? e : e - 1;
}
struct Profile {
    Sz file_size;
    Sv sha256, added_starts;
    TokenId vocab, mapped;
    std::span<const TokenId> eos;
    decltype(&tokenizer::split_pieces) split;
};
const Profile& profile_for(TokenizerProfile p) {
    static constexpr std::array q_eos{end_of_text, end_of_message};
    static constexpr std::array<TokenId, 1> d_eos{1};
    static constexpr Profile q(model::qwen_tokenizer_size, model::qwen_tokenizer_sha256, "<",
                               model_vocab_size, model::qwen_tokenizer_mapped_vocab, q_eos,
                               tokenizer::split_pieces);
    static constexpr Profile d(
        6367257, "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b", "<\xef",
        129280, 129280, d_eos, tokenizer::split_deepseek_v41_pieces);
    if (p == TokenizerProfile::qwen || p == TokenizerProfile::deepseek_v41)
        return p == TokenizerProfile::qwen ? q : d;
    throw Inv("Unknown tokenizer profile");
}
json::Value read_cp(const std::filesystem::path& path, const Profile& pf) {
    std::ifstream in(path, std::ios::binary);
    Str b(pf.file_size, '\0');
    if (!in.read(b.data(), static_cast<std::streamsize>(b.size())) ||
        in.peek() != std::char_traits<char>::eof() || in.bad() || tokenizer::sha256(b) != pf.sha256)
        throw std::runtime_error("Cannot read pinned tokenizer.json or SHA-256 differs");
    return json::parse(b);
}
constexpr auto pkey = [](TokenId l, TokenId r) {
    return (static_cast<std::uint64_t>(l) << 32) | r;
};
constexpr auto req = [](auto v) {
    if (!v)
        throw std::bad_optional_access();
    return *v;
};
using namespace tokenizer::regex;
using Kind = Expression::Kind;
using Utf8 = std::array<unsigned, 4>;
using VR = Vec<Range>;
using VI = Vec<int>;
using VS = Vec<State>;
constexpr char32_t kMax = 0x10ffff;
constexpr char32_t kEnd = kMax + 1;
constexpr int kMaxNfa = 4096;
constexpr auto dig = [](char32_t c) { return c >= U'0' && c <= U'9'; };
constexpr auto chk = [](bool ok) {
    if (!ok)
        throw Inv("Invalid or unsupported regex syntax");
};
constexpr auto wrap = [](Kind k, Vec<Expression> v) {
    return v.size() == 1 ? std::move(v[0]) : Expression{k, {}, std::move(v)};
};
constexpr auto hex_dig = [](char32_t h) {
    const auto i = U32v(U"0123456789abcdef").find(h >= U'A' && h <= U'F' ? h + 32 : h);
    return i == U32v::npos ? 16U : u32(i);
};
VR norm(VR rs, bool neg) {
    std::ranges::sort(rs, {}, &Range::first);
    Sz n = 0;
    for (const auto r : rs)
        n != 0 && r.first <= rs[n - 1].last + 1
            ? void(rs[n - 1].last = std::max(rs[n - 1].last, r.last))
            : void(rs[n++] = r);
    if (rs.resize(n); !neg)
        return rs;
    VR c;
    char32_t f = 0;
    for (const auto r : rs) {
        if (f < r.first)
            c.push_back({f, r.first - 1});
        f = r.last + 1;
    }
    if (f <= kMax)
        c.push_back({f, kMax});
    return c;
}
struct Parser {
    U32v in;
    bool tool = false;
    char32_t peek() const {
        return in.empty() ? kEnd : in[0];
    }
    bool take(char32_t c) {
        return !in.empty() && in[0] == c ? (in.remove_prefix(1), true) : false;
    }
    char32_t next() {
        chk(!in.empty());
        const auto c = in[0];
        return in.remove_prefix(1), c;
    }
    int count() {
        chk(dig(peek()));
        int r = 0;
        while (dig(peek())) {
            r = (r * 10) + i32(next() - U'0');
            if (r > 64)
                throw Inv("regex repetition bound exceeds 64");
        }
        return r;
    }
    VR hex(int n) {
        char32_t s = 0;
        for (int i = 0; i < n; ++i) {
            const unsigned v = hex_dig(next());
            chk(v != 16U && (s = (s * 16) + v) <= kMax);
        }
        return chk(s < 0xd800 || s > 0xdfff), VR{{s, s}};
    }
    VR esc() {
        const auto c = next();
        const bool neg = c >= U'A' && c <= U'Z';
        const auto d = neg ? c + 32 : c;
        if (d == U'd')
            return norm({{U'0', U'9'}}, neg);
        if (d == U'w')
            return norm({{U'0', U'9'}, {U'A', U'Z'}, {U'_', U'_'}, {U'a', U'z'}}, neg);
        if (d == U's')
            return norm({{U'\t', U'\r'}, {U' ', U' '}}, neg);
        if (const auto i = U32v(U"nrtfv").find(c); i != U32v::npos)
            return {{U32v(U"\n\r\t\f\v")[i], U32v(U"\n\r\t\f\v")[i]}};
        if (c == U'x' || c == U'u' || c == U'U')
            return hex(c == U'x' ? 2 : i32(4U << u32(c == U'U')));
        return chk(U32v(U"\\.^$|?*+()[]{}-/").find(c) != U32v::npos), VR{{c, c}};
    }
    VR char_cls() {
        const auto catom = [&] {
            const auto c = next();
            return c == U'\\' ? esc() : (chk(c != U']' && c != U'['), VR{{c, c}});
        };
        const bool neg = take(U'^');
        VR r;
        for (;;) {
            auto a = catom();
            if (peek() == U'-' && in.size() > 1 && in[1] != U']') {
                take(U'-');
                const auto b = catom();
                chk(a.size() == 1 && b.size() == 1 && a[0].first == a[0].last &&
                    b[0].first == b[0].last && a[0].first <= b[0].last);
                a[0].last = b[0].last;
            }
            if (r.insert(r.end(), a.begin(), a.end()); take(U']'))
                return norm(std::move(r), neg);
        }
    }
    Expression quant(Expression v) {
        int lo = 0;
        int hi = 1;
        if (take(U'+'))
            lo = 1, hi = -1;
        else if (take(U'*'))
            hi = -1;
        else if (take(U'{'))
            lo = hi = count(), take(U',') ? void(hi = peek() == U'}' ? -1 : count()) : void(),
            chk(take(U'}'));
        else if (!take(U'?'))
            return v;
        chk(hi < 0 || hi >= lo);
        Vec<Expression> b;
        return b.push_back(std::move(v)), Expression{Kind::repeat, {}, std::move(b), lo, hi};
    }
    Expression atom() {
        const auto c = next();
        if (c == U'[')
            return {Kind::character, char_cls(), {}};
        if (c == U'.')
            return {Kind::character, {{0, U'\n' - 1}, {U'\n' + 1, kMax}}, {}};
        if (c == U'\\')
            return {Kind::character, esc(), {}};
        return chk(U32v(U"^{}]+*?").find(c) == U32v::npos),
               Expression{Kind::character, {{c, c}}, {}};
    }
    Expression pattern() {
        using Grp = std::pair<Vec<Expression>, Vec<Expression>>;
        const auto push = [](Grp& g) {
            g.first.push_back(wrap(Kind::sequence, std::exchange(g.second, {})));
        };
        take(U'^');
        Vec<Grp> gs(1);
        for (;;) {
            auto& g = gs.back();
            if (take(U'|')) {
                push(g);
            } else if (take(U'(')) {
                if (gs.size() > 32)
                    throw Inv("regex group nesting exceeds 32");
                const bool q = take(U'?');
                if (q && tool && take(U'x'))
                    chk(take(U')')), g.second.push_back(quant({Kind::xml_text, {}, {}}));
                else
                    chk(!q || take(U':')), gs.emplace_back();
            } else if (peek() == U')' || peek() == U'$' || peek() == kEnd) {
                if (gs.size() == 1)
                    break;
                chk(take(U')')), push(g);
                auto res = wrap(Kind::alternate, std::move(g.first));
                gs.pop_back(), gs.back().second.push_back(quant(std::move(res)));
            } else {
                g.second.push_back(quant(atom()));
            }
        }
        return take(U'$'), chk(in.empty()), push(gs[0]),
               wrap(Kind::alternate, std::move(gs[0].first));
    }
};
struct Nfa {
    using Edge = std::tuple<unsigned, unsigned, int>;
    using Ep = std::pair<int, int>;
    using Branch = std::tuple<Utf8, Utf8, unsigned, int>;
    using Node = std::pair<VI, Vec<Edge>>;
    struct Frame {
        const Expression* e;
        Ep ep;
        Sz child = 0;
        int loop = -1;
    };
    Vec<Node> nodes{2};
    int add() {
        if (nodes.size() == kMaxNfa)
            throw Inv("regex exceeds the 4096-state NFA limit");
        return nodes.emplace_back(), i32(nodes.size() - 1);
    }
    static void push_br(std::array<Branch, 7>& q, Sz& n, const Branch& br, unsigned len) {
        const auto& [lo, hi, off, st] = br;
        if (lo[off] == hi[off]) {
            q[n++] = br;
            return;
        }
        std::array<Utf8, 2> bd{};
        bd[0].fill(0x80), bd[1].fill(0xbf);
        const auto neq = [&](const Utf8& v, unsigned x) {
            return !std::all_of(v.begin() + off + 1, v.begin() + len,
                                [x](unsigned b) { return b == x; });
        };
        const bool lp = neq(lo, 0x80);
        const bool up = neq(hi, 0xbf);
        if (up)
            bd[0][off] = hi[off], q[n++] = {bd[0], hi, off, st};
        const unsigned a = lo[off] + u32(lp);
        const unsigned b = hi[off] - u32(up);
        if (a <= b)
            bd[0][off] = a, bd[1][off] = b, q[n++] = {bd[0], bd[1], off, st};
        if (lp)
            bd[1][off] = lo[off], q[n++] = {lo, bd[1], off, st};
    }
    void byte_range(Utf8 lo, Utf8 hi, Ep ep, unsigned len) {
        std::array<Branch, 7> q{};
        Sz n = 0;
        for (unsigned off = 0, s = u32(ep.first);;) {
            if (off + 1 == len)
                nodes[s].second.emplace_back(lo[off], hi[off], ep.second);
            else
                push_br(q, n, {lo, hi, off, i32(s)}, len);
            if (n == 0)
                return;
            const auto [blo, bhi, boff, bst] = q[--n];
            lo = blo, hi = bhi, off = boff, s = u32(add());
            nodes[bst].second.emplace_back(lo[off], hi[off], i32(s)), ++off;
        }
    }
    void chars(const VR& rs, Ep ep) {
        const auto enc = [](char32_t sc) {
            Str t;
            append_utf8(t, sc);
            Utf8 b{};
            return std::ranges::transform(t, b.begin(), u8), b;
        };
        constexpr auto grps =
            arr(std::pair{Range{0, 0x7f}, 1U}, std::pair{Range{0x80, 0x7ff}, 2U},
                std::pair{Range{0x800, 0xd7ff}, 3U}, std::pair{Range{0xe000, 0xffff}, 3U},
                std::pair{Range{0x10000, kMax}, 4U});
        for (const auto r : rs)
            for (const auto& [g, len] : grps)
                if (const auto lo = std::max(r.first, g.first), hi = std::min(r.last, g.last);
                    lo <= hi)
                    byte_range(enc(lo), enc(hi), ep, len);
    }
    void xml_text(Ep ep) {
        static const auto t = [] {
            Vec<std::array<int, 128>> tr(1);
            for (const Sv mk : {"</parameter>", "<parameter=", "</function>", "</tool_call>"})
                for (Sz p = 0, i = 0; i < mk.size(); ++i) {
                    const auto b = u8(mk[i]);
                    if (i + 1 == mk.size()) {
                        tr[p][b] = dead_state;
                        break;
                    }
                    if (tr[p][b] == 0)
                        tr[p][b] = i32(tr.size()), tr.emplace_back();
                    p = sz(tr[p][b]);
                }
            return tr;
        }();
        const int root = add();
        nodes[ep.first].first.push_back(root);
        for (Sz i = 1; i < t.size(); ++i)
            add();
        const int uni = add();
        chars({{0x80, kMax}}, {uni, root});
        for (Sz i = 0; i < t.size(); ++i) {
            auto& st = nodes[root + i];
            st.first = {ep.second, uni};
            auto tr = t[i];
            tr['<'] = t[0]['<'];
            for (unsigned f = 0, e = 0; f < tr.size(); f = e) {
                e = u32(skip(f + 1, tr.size(), [&](Sz j) { return tr[j] == tr[f]; }));
                if (tr[f] != dead_state)
                    st.second.emplace_back(f, e - 1, root + tr[f]);
            }
        }
    }
    std::optional<Frame> step(Frame& f) {
        const auto& e = *f.e;
        if (e.kind == Kind::character || e.kind == Kind::xml_text)
            return e.kind == Kind::character ? chars(e.ranges, f.ep) : xml_text(f.ep), std::nullopt;
        if (e.kind == Kind::sequence) {
            if (f.child == e.children.size())
                return nodes[f.ep.first].first.push_back(f.ep.second), std::nullopt;
            const int nx = add();
            return Frame{&e.children[f.child++], {std::exchange(f.ep.first, nx), nx}};
        }
        if (e.kind == Kind::alternate) {
            if (f.child == e.children.size())
                return std::nullopt;
            const int br = add();
            return nodes[f.ep.first].first.push_back(br),
                   Frame{&e.children[f.child++], {br, f.ep.second}};
        }
        if (const auto lo = sz(e.minimum);
            f.child < lo || (e.maximum >= 0 && f.child < sz(e.maximum))) {
            if (f.child++ >= lo)
                nodes[f.ep.first].first.push_back(f.ep.second);
            const int nx = add();
            return Frame{e.children.data(), {std::exchange(f.ep.first, nx), nx}};
        }
        if (e.maximum < 0) {
            if (f.loop < 0)
                return Frame{e.children.data(), {f.ep.first, f.loop = add()}};
            nodes[f.loop].first.push_back(f.ep.first);
        }
        return nodes[f.ep.first].first.push_back(f.ep.second), std::nullopt;
    }
    VI subset(const VI& sts, unsigned byte) const {
        std::bitset<kMaxNfa> seen;
        VI nx;
        const auto enq = [&](int s) {
            if (!seen.test(s))
                seen.set(s), nx.push_back(s);
        };
        if (sts.empty())
            enq(0);
        for (const int s : sts)
            for (const auto [lo, hi, nxt] : nodes[s].second)
                if (lo <= byte && byte <= hi)
                    enq(nxt);
        Sz i = 0;
        while (i < nx.size())
            for (const int s : nodes[nx[i++]].first)
                enq(s);
        return std::ranges::sort(nx), nx;
    }
    VS det(int lim) const {
        std::array<bool, 257> sp{};
        sp[0] = sp[256] = true;
        for (const auto& nd : nodes)
            for (const auto [lo, hi, _] : nd.second)
                sp[lo] = sp[hi + 1] = true;
        Vec<unsigned> alpha;
        for (unsigned b = 0; b < 257; ++b)
            if (sp[b])
                alpha.push_back(b);
        std::map<VI, int> idx;
        Vec<const VI*> subs{&idx.emplace(subset({}, 0), 0).first->first};
        VS sts;
        for (Sz i = 0; i < subs.size(); ++i) {
            const auto& cur = *subs[i];
            State st{{}, std::ranges::binary_search(cur, 1)};
            for (Sz l = 1; l < alpha.size(); ++l) {
                int tgt = dead_state;
                if (auto nx = subset(cur, alpha[l - 1]); !nx.empty()) {
                    const auto [it, ins] = idx.try_emplace(std::move(nx), i32(subs.size()));
                    tgt = it->second;
                    if (ins && subs.size() == sz(lim))
                        throw Inv("regex exceeds the " + std::to_string(lim) + "-state DFA limit");
                    if (ins)
                        subs.push_back(&it->first);
                }
                std::fill(st.next.begin() + alpha[l - 1], st.next.begin() + alpha[l], tgt);
            }
            sts.push_back(st);
        }
        return sts;
    }
};
VS build_dfa(const Expression& expr, int lim) {
    Nfa nfa;
    for (Vec<Nfa::Frame> st{{&expr, {0, 1}}}; !st.empty();)
        if (auto c = nfa.step(st.back()))
            st.push_back(*c);
        else
            st.pop_back();
    return nfa.det(lim);
}
VS minimize(const VS& sts, Sz lim) {
    for (VI cls(sts.size(), 0);;) {
        std::map<std::array<int, 257>, int> grps;
        VI nx;
        nx.reserve(sts.size());
        for (const auto& s : sts) {
            std::array<int, 257> sig{i32(s.accepting)};
            std::transform(s.next.begin(), s.next.end(), sig.begin() + 1,
                           [&](int t) { return t == dead_state ? dead_state : cls[t]; });
            nx.push_back(grps.try_emplace(sig, i32(grps.size())).first->second);
        }
        if (grps.size() > lim)
            throw Inv("schema exceeds the " + std::to_string(lim) + "-state minimized DFA limit");
        if (cls != nx) {
            cls = std::move(nx);
            continue;
        }
        VS r(grps.size());
        for (const auto& [k, i] : grps)
            r[i].accepting = k[0] != 0, std::copy(k.begin() + 1, k.end(), r[i].next.begin());
        return r;
    }
}
}
tokenizer::Sha256Digest tokenizer::sha256_digest(Sv bytes) {
    thread_local const auto ctx = [] {
        const std::unique_ptr<EVP_MD, decltype(&EVP_MD_free)> alg(
            EVP_MD_fetch(nullptr, "SHA256", nullptr), EVP_MD_free);
        std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> c(EVP_MD_CTX_new(),
                                                                  EVP_MD_CTX_free);
        if (!alg || !c || EVP_DigestInit_ex2(c.get(), alg.get(), nullptr) != 1)
            throw std::runtime_error("Cannot initialize SHA-256 digest");
        return c;
    }();
    Sha256Digest d;
    if (EVP_DigestInit_ex2(ctx.get(), nullptr, nullptr) != 1 ||
        EVP_DigestUpdate(ctx.get(), bytes.data(), bytes.size()) != 1 ||
        EVP_DigestFinal_ex(ctx.get(), reinterpret_cast<U8*>(d.data()), nullptr) != 1)
        throw std::runtime_error("Cannot compute SHA-256 digest");
    return d;
}
Str tokenizer::format_sha256(const Sha256Digest& digest) {
    constexpr Sv h = "0123456789abcdef";
    Str out(2 * digest.size(), '\0');
    Sz o = 0;
    for (const U8 b : digest)
        out[o++] = h[b >> 4], out[o++] = h[b & 0xf];
    return out;
}
Str tokenizer::sha256(Sv bytes) {
    return format_sha256(sha256_digest(bytes));
}
Str tokenizer::normalize_nfc(Sv bytes) {
    if (is_asc(bytes))
        return Str(bytes);
    if (fits(bytes))
        return norm_checked(bytes);
    Str out;
    for (const auto s : norm_large(read_utf8(bytes)))
        append_utf8(out, s);
    return out;
}
U32 tokenizer::casefold(U32v text) {
    U32 out;
    for (const auto pt : text)
        if (pt < 128) {
            out += pt >= U'A' && pt <= U'Z' ? pt + 32 : pt;
        } else if (pt > 0x10ffff || U_IS_SURROGATE(pt) || !age_le(uc(pt), 15)) {
            out += pt;
        } else {
            icu::UnicodeString s(uc(pt));
            s.foldCase();
            for (int32_t i = 0; i < s.length();) {
                const auto sc = s.char32At(i);
                out += c32(sc), i += 1 + static_cast<int32_t>(sc > 0xffff);
            }
        }
    return out;
}
void tokenizer::split_pieces(Sv bytes, const std::function<void(Sv)>& consume) {
    auto text = !is_asc(bytes) && fits(bytes) ? read_utf8(norm_checked(bytes)) : read_utf8(bytes);
    if (!is_asc(bytes) && !fits(bytes))
        text = norm_large(std::move(text));
    Vec<U8> f(text.size());
    for (Sz i = 0; i < text.size(); ++i)
        f[i] = u8(props(text[i]));
    Str p;
    for (Sz s = 0; s < text.size(); consume(p)) {
        const auto e = piece_end<false>(text, f, s);
        for (p.clear(); s < e;)
            append_utf8(p, text[s++]);
    }
}
void tokenizer::split_deepseek_v41_pieces(Sv bytes, const std::function<void(Sv)>& consume) {
    const auto text = read_utf8(bytes);
    Vec<U8> f(text.size());
    for (Sz i = 0; i < text.size(); ++i) {
        const auto c = text[i];
        f[i] = u8(props<true>(c) |
                  ((c >= U'一' && c <= U'龥') || (c >= 0x3040 && c <= 0x30ff) ? kCjk : 0));
    }
    Sz cur = 0;
    const auto emit = [&](Sz end) {
        Sz len = 0;
        for (; cur < end; ++cur)
            len += 1U + sz(text[cur] >= 0x80) + sz(text[cur] >= 0x800) + sz(text[cur] >= 0x10000);
        if (len != 0)
            consume(bytes.substr(0, len)), bytes.remove_prefix(len);
    };
    for (Sz s = 0, e = 0; s < text.size(); s = e) {
        const auto k = f[s] & (kNum | kCjk);
        e = skip(s + 1, k == kNum ? std::min(s + 3, text.size()) : text.size(),
                 [&](Sz i) { return (f[i] & (kNum | kCjk)) == k; });
        if (k != kNum) {
            const auto st = U32v(text).substr(s, e - s);
            const auto sf = Flags(f).subspan(s, e - s);
            for (Sz c = 0; c < st.size();)
                if (const auto me = piece_end<true>(st, sf, c); me == c)
                    ++c;
                else
                    emit(s + c), emit(s + me), c = me;
        }
        emit(e);
    }
}
Expression tokenizer::regex::parse(Sv p) {
    if (p.empty() || p.size() > 1024)
        throw Inv("regex must contain 1 to 1024 UTF-8 bytes");
    return parse_generated(p);
}
Expression tokenizer::regex::parse_generated(Sv p) {
    return Parser{read_utf8(p), false}.pattern();
}
Expression tokenizer::regex::parse_tool_pattern(Sv p) {
    return Parser{read_utf8(p), true}.pattern();
}
VS tokenizer::regex::determinize(const Expression& e) {
    return build_dfa(e, max_dfa_states);
}
VS tokenizer::regex::determinize_schema(const Expression& e) {
    return minimize(build_dfa(e, 1024), max_dfa_states);
}
VS tokenizer::regex::determinize_tool(const Expression& e) {
    return minimize(build_dfa(e, 4096), max_tool_dfa_states);
}
struct Tokenizer::Model {
    struct Merge {
        std::uint64_t key = UINT64_MAX;
        std::uint32_t rank{};
        TokenId res{};
    };
    const Profile& pf;
    Vec<Str> pieces;
    Vec<bool> special;
    std::array<TokenId, 256> byte_ids{};
    Vec<TokenId> added;
    Vec<Merge> merges;
    mutable std::once_flag idx_ready;
    mutable std::unordered_multimap<Sv, TokenId> idx;
    Model(const json::Object& root, const Profile& s)
        : pf(s), pieces(pf.mapped), special(pf.mapped) {
        const auto tid = [](const json::Value& v) {
            return static_cast<TokenId>(req(v.unsigned_integer()));
        };
        for (const auto& v : *root.at("added_tokens").array()) {
            const auto& e = *v.object();
            const auto id = tid(e.at("id"));
            special[id] = req(e.at("special").boolean()),
            pieces[id] = req(e.at("content").string()), added.push_back(id);
        }
        std::ranges::sort(added, {}, [&](TokenId id) -> Sv { return pieces[id]; });
        std::array<U8, 324> inv{};
        unsigned ex = 256;
        for (unsigned b = 0; b < 256; ++b)
            inv[(b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : ex++] = u8(b);
        const auto& mod = *root.at("model").object();
        const auto& voc = *mod.at("vocab").object();
        std::unordered_map<Sv, TokenId> ids;
        ids.reserve(voc.size());
        for (const auto& [txt, val] : voc) {
            const auto id = tid(val);
            ids.emplace(txt, id);
            if (auto& b = pieces[id]; b.empty()) {
                for (const auto sc : read_utf8(txt))
                    b.push_back(static_cast<char>(inv.at(sc)));
                if (b.size() == 1)
                    byte_ids[u8(b[0])] = id;
            }
        }
        const auto& rules = *mod.at("merges").array();
        merges.resize(std::bit_ceil(rules.size() * 2));
        for (std::uint32_t rk = 0; rk < rules.size(); ++rk) {
            const auto r = req(rules[rk].string());
            const auto d = r.find(' ');
            const auto l = r.substr(0, d);
            const auto rt = r.substr(d + 1);
            const auto k = pkey(ids.at(l), ids.at(rt));
            if (auto& m = merges[slot(k)]; m.key == UINT64_MAX)
                m = {k, rk, ids.at(Str(l) + Str(rt))};
        }
    }
    Sz slot(std::uint64_t k) const {
        const auto mk = merges.size() - 1;
        auto h = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        auto i = (h ^ (h >> 31)) & mk;
        while (merges[i].key != UINT64_MAX && merges[i].key != k)
            i = (i + 1) & mk;
        return i;
    }
    void bpe(Sv bytes, Vec<TokenId>& out, Sz lim) const {
        const auto add = [&](TokenId id) {
            if (out.size() == lim)
                throw std::length_error("Prompt exceeds the available token budget");
            out.push_back(id);
        };
        if (bytes.size() == 1) {
            add(byte_ids[u8(bytes[0])]);
            return;
        }
        const auto end = bytes.size();
        Vec<std::tuple<TokenId, Sz, Sz>> nds(end);
        for (Sz i = 0; i < end; ++i)
            nds[i] = {byte_ids[u8(bytes[i])], i == 0 ? end : i - 1, i + 1};
        using Cand = std::tuple<std::uint32_t, Sz, Sz, TokenId, TokenId, TokenId>;
        std::priority_queue<Cand, Vec<Cand>, std::greater<>> pq;
        const auto push = [&](Sz i) {
            if (i == end || std::get<2>(nds[i]) == end)
                return;
            const auto [li, _, nx] = nds[i];
            const auto ri = std::get<0>(nds[nx]);
            if (const auto& m = merges[slot(pkey(li, ri))]; m.key != UINT64_MAX)
                pq.emplace(m.rank, i, nx, li, ri, m.res);
        };
        for (Sz i = 0; i < end; ++i)
            push(i);
        while (!pq.empty()) {
            const auto [rk, i, nx, l, r, res] = pq.top();
            pq.pop();
            if (auto& [id, prev, next] = nds[i];
                next == nx && id == l && std::get<0>(nds[nx]) == r) {
                id = res, next = std::exchange(std::get<2>(nds[nx]), end);
                if (next != end)
                    std::get<1>(nds[next]) = i;
                push(prev), push(i);
            }
        }
        for (Sz i = 0; i != end; i = std::get<2>(nds[i]))
            add(std::get<0>(nds[i]));
    }
};
Tokenizer::Tokenizer(const std::filesystem::path& path) : Tokenizer(path, TokenizerProfile::qwen) {
}
Tokenizer::Tokenizer(const std::filesystem::path& path, TokenizerProfile profile)
    : model_(std::make_unique<Model>(*read_cp(path, profile_for(profile)).object(),
                                     profile_for(profile))) {
}
Tokenizer::~Tokenizer() = default;
Vec<TokenId> Tokenizer::encode(Sv in, Sz lim, bool split_sp) const {
    return encode_impl(in, lim, split_sp, {});
}
Vec<TokenId> Tokenizer::encode_excluding(Sv in, Sz lim,
                                         std::span<const std::pair<Sz, Sz>> lit) const {
    return encode_impl(in, lim, false, lit);
}
Vec<TokenId> Tokenizer::encode_impl(Sv in, Sz lim, bool split_sp,
                                    std::span<const std::pair<Sz, Sz>> lit) const {
    Vec<TokenId> out;
    const auto ord = [&](Sv span) {
        model_->pf.split(span, [&](Sv b) { model_->bpe(b, out, lim); });
    };
    Sz start = 0;
    const auto marks = model_->pf.added_starts;
    for (auto off = in.find_first_of(marks); off != Sv::npos;) {
        const auto sfx = in.substr(off);
        const auto it = std::ranges::upper_bound(
            model_->added, sfx, {}, [&](TokenId id) -> Sv { return model_->pieces[id]; });
        const auto m = it == model_->added.begin() ? TokenId{} : *std::prev(it);
        const auto mk = it == model_->added.begin() ? Sv{} : piece(m, split_sp);
        while (!lit.empty() && (lit[0].second <= off || lit[0].first == lit[0].second))
            lit = lit.subspan(1);
        if (mk.empty() || !sfx.starts_with(mk) ||
            (!lit.empty() && lit[0].first < off + mk.size())) {
            off = in.find_first_of(marks, off + 1);
            continue;
        }
        ord(in.substr(start, off - start));
        if (out.size() == lim)
            throw std::length_error("Prompt exceeds the available token budget");
        out.push_back(m), start = off + mk.size(), off = in.find_first_of(marks, start);
    }
    return ord(in.substr(start)), out;
}
Str Tokenizer::decode(std::span<const TokenId> ids, bool skip_sp) const {
    Str b;
    for (const auto id : ids)
        b += piece(id, skip_sp);
    return valid_utf8(b) ? b : repair_utf8(b);
}
TokenId Tokenizer::vocab_size() const {
    return model_->pf.vocab;
}
std::span<const TokenId> Tokenizer::eos_ids() const {
    return model_->pf.eos;
}
Sv Tokenizer::piece(TokenId id, bool skip_sp) const {
    return id >= model_->pieces.size() || (skip_sp && model_->special[id]) ? Sv{}
                                                                           : model_->pieces[id];
}
void Tokenizer::matching_pieces(Sv bytes, Vec<TokenId>& ids) const {
    std::call_once(model_->idx_ready, [this] {
        model_->idx.reserve(model_->pieces.size());
        for (TokenId t = 0; t < model_->pieces.size(); ++t)
            if (const auto b = piece(t, true); !b.empty())
                model_->idx.emplace(b, t);
    });
    for (auto [it, end] = model_->idx.equal_range(bytes); it != end; ++it)
        ids.push_back(it->second);
}
}
