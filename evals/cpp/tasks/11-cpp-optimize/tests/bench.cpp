#include <chrono>
#include <cstdio>
#include "corpus.hpp"
#include "topwords.hpp"

int main() {
    std::string text = make_corpus(250000, 6000, 7);
    auto t0 = std::chrono::steady_clock::now();
    auto r = top_words(text, 50);
    auto t1 = std::chrono::steady_clock::now();
    std::uint64_t h = 1469598103934665603ull;
    for (auto& [w, c] : r) {
        for (char ch : w) h = (h ^ static_cast<unsigned char>(ch)) * 1099511628211ull;
        h = (h ^ static_cast<std::uint64_t>(c)) * 1099511628211ull;
    }
    std::printf("TIME %.6f\nCHECK %016llx\n", std::chrono::duration<double>(t1 - t0).count(),
                static_cast<unsigned long long>(h));
}
