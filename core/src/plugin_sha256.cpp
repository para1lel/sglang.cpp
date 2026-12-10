#include "sglang/core/detail/runtime_internal.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <stdexcept>
namespace sglang::core::detail {
namespace {
constexpr std::array<std::uint32_t, 64> kShaK = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U,
};
constexpr std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32U - n));
}
void sha256_block(std::array<std::uint32_t, 8>& h, const std::uint8_t* block) noexcept {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i) {
        const std::size_t off = i * 4;
        w[i] = (static_cast<std::uint32_t>(block[off]) << 24U) |
               (static_cast<std::uint32_t>(block[off + 1]) << 16U) |
               (static_cast<std::uint32_t>(block[off + 2]) << 8U) |
               static_cast<std::uint32_t>(block[off + 3]);
    }
    for (std::size_t i = 16; i < 64; ++i) {
        const auto s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3U);
        const auto s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10U);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto [a, b, c, d, e, f, g, hh] = h;
    for (std::size_t i = 0; i < 64; ++i) {
        const auto s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const auto ch = (e & f) ^ ((~e) & g);
        const auto t1 = hh + s1 + ch + kShaK[i] + w[i];
        const auto s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const auto maj = (a & b) ^ (a & c) ^ (b & c);
        const auto t2 = s0 + maj;
        hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
}
}
std::string sha256_file_hex(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Unable to read plugin file for digest: " + path.string());
    std::array<std::uint32_t, 8> h = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    std::array<std::uint8_t, 64> buf{};
    std::size_t used = 0;
    std::uint64_t total_bytes = 0;
    std::array<char, 4096> chunk{};
    while (file) {
        file.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const auto got = static_cast<std::size_t>(file.gcount());
        total_bytes += got;
        std::size_t off = 0;
        while (off < got) {
            const auto take = std::min(got - off, buf.size() - used);
            std::memcpy(buf.data() + used, chunk.data() + off, take);
            used += take, off += take;
            if (used == buf.size())
                sha256_block(h, buf.data()), used = 0;
        }
    }
    buf[used++] = 0x80U;
    if (used > 56) {
        std::memset(buf.data() + used, 0, buf.size() - used);
        sha256_block(h, buf.data()), used = 0;
    }
    std::memset(buf.data() + used, 0, 56 - used);
    const std::uint64_t bits = total_bytes * 8U;
    for (std::size_t i = 0; i < 8; ++i)
        buf[56 + i] = static_cast<std::uint8_t>((bits >> (56U - (i * 8U))) & 0xffU);
    sha256_block(h, buf.data());
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 8; ++i)
        for (std::size_t j = 0; j < 8; ++j)
            out[(i * 8) + j] = kHex[(h[i] >> (28U - (j * 4U))) & 0xfU];
    return out;
}
std::string canonical_plugin_path(const std::filesystem::path& path) {
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(path, ec);
    return ec ? path.lexically_normal().string() : canon.string();
}
void pin_cuda_runtime_libs() noexcept {
    static constexpr const char* kLibs[] = {
        "libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcuda.so.1",
        "libnccl.so",   "libnccl.so.2",    "libcublas.so.13", "libcublasLt.so.13",
    };
    for (const char* name : kLibs) {
        if (void* h = dlopen(name, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE); h != nullptr)
            dlclose(h);
    }
}
}
