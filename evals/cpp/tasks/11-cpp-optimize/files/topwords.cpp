#include "topwords.hpp"
#include <algorithm>
#include <cctype>

std::vector<std::pair<std::string, int>> top_words(const std::string& text, std::size_t k) {
    std::vector<std::string> words;
    std::string cur;
    for (char c : text) {
        if (std::isalpha(static_cast<unsigned char>(c)) && static_cast<unsigned char>(c) < 128) {
            cur += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        } else if (!cur.empty()) {
            words.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) words.push_back(cur);

    std::vector<std::pair<std::string, int>> counts;
    for (const std::string& w : words) {
        bool found = false;
        for (auto& entry : counts) {
            if (entry.first == w) {
                entry.second++;
                found = true;
                break;
            }
        }
        if (!found) counts.push_back({w, 1});
    }

    std::sort(counts.begin(), counts.end(), [](auto a, auto b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    if (counts.size() > k) counts.resize(k);
    return counts;
}
