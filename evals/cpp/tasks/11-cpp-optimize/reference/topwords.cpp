#include "topwords.hpp"
#include <algorithm>
#include <cstdint>
#include <string_view>

namespace {
struct Slot { std::uint64_t hash; std::uint32_t off, len; int count; };

inline unsigned char lower_alpha(unsigned char c) {   // 0 for a non-letter
    unsigned char l = c | 0x20;
    return (l >= 'a' && l <= 'z') ? l : 0;
}
}  // namespace

std::vector<std::pair<std::string, int>> top_words(const std::string& text, std::size_t k) {
    std::string buf;                       // lower-cased words, back to back
    buf.reserve(text.size());
    std::vector<Slot> table(1024);
    std::size_t mask = table.size() - 1, used = 0;
    std::vector<std::uint32_t> order;      // occupied slots

    auto insert = [&](std::uint32_t off, std::uint32_t len, std::uint64_t h) {
        std::size_t i = h & mask;
        std::string_view w(buf.data() + off, len);
        for (;;) {
            Slot& s = table[i];
            if (s.count == 0) {
                s = {h, off, len, 1};
                ++used;
                return true;               // new word: keep its bytes
            }
            if (s.hash == h && s.len == len && std::string_view(buf.data() + s.off, s.len) == w) {
                ++s.count;
                return false;
            }
            i = (i + 1) & mask;
        }
    };
    auto grow = [&] {
        std::vector<Slot> old(table.size() * 2);
        old.swap(table);
        mask = table.size() - 1;
        for (const Slot& s : old) {
            if (!s.count) continue;
            std::size_t i = s.hash & mask;
            while (table[i].count) i = (i + 1) & mask;
            table[i] = s;
        }
    };

    const unsigned char* p = reinterpret_cast<const unsigned char*>(text.data());
    const std::size_t n = text.size();
    std::size_t i = 0;
    while (i < n) {
        while (i < n && !lower_alpha(p[i])) ++i;
        if (i >= n) break;
        std::uint32_t off = static_cast<std::uint32_t>(buf.size());
        std::uint64_t h = 1469598103934665603ull;
        while (i < n) {
            unsigned char l = lower_alpha(p[i]);
            if (!l) break;
            buf.push_back(static_cast<char>(l));
            h = (h ^ l) * 1099511628211ull;
            ++i;
        }
        std::uint32_t len = static_cast<std::uint32_t>(buf.size()) - off;
        if (!insert(off, len, h)) buf.resize(off);
        if (used * 4 > table.size() * 3) grow();
    }

    std::vector<const Slot*> all;
    all.reserve(used);
    for (const Slot& s : table) if (s.count) all.push_back(&s);
    auto better = [&](const Slot* a, const Slot* b) {
        if (a->count != b->count) return a->count > b->count;
        return std::string_view(buf.data() + a->off, a->len) < std::string_view(buf.data() + b->off, b->len);
    };
    std::size_t m = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(m), all.end(), better);
    std::vector<std::pair<std::string, int>> out;
    out.reserve(m);
    for (std::size_t j = 0; j < m; ++j) out.emplace_back(std::string(buf.data() + all[j]->off, all[j]->len), all[j]->count);
    return out;
}
