#pragma once
#include <cstdint>
#include <string>

// Deterministic pseudo-text: Zipf-like word frequencies over `vocab` distinct words,
// mixed case, punctuation, digits and some bytes >= 0x80 as separators.
inline std::string make_corpus(std::size_t words, std::size_t vocab, std::uint64_t seed) {
    std::uint64_t s = seed;
    auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    std::string out;
    out.reserve(words * 8);
    const char* seps[] = {" ", " ", " ", ", ", ". ", "\n", " - ", "\t", "42 ", "\xC3\xA9", "_", "'"};
    for (std::size_t i = 0; i < words; ++i) {
        std::uint64_t r = next();
        std::size_t id = static_cast<std::size_t>((r % vocab) * ((r >> 20) % vocab) / vocab);   // skewed
        std::uint64_t t = id * 2654435761u + 12345;
        std::size_t len = 2 + t % 9;
        for (std::size_t c = 0; c < len; ++c) {
            char ch = static_cast<char>('a' + (t >> (c * 3 % 40)) % 26);
            if ((next() & 15) == 0) ch = static_cast<char>(ch - 32);
            out += ch;
        }
        out += seps[next() % 12];
    }
    return out;
}
