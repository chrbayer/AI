#pragma once
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

// Words are maximal runs of ASCII letters (A-Z, a-z), compared case-insensitively and
// reported in lower case; every other byte separates words. Returns the k most frequent
// words with their counts, by descending count, ties in ascending (byte-wise) order of
// the word. Fewer than k entries when there are fewer distinct words.
std::vector<std::pair<std::string, int>> top_words(const std::string& text, std::size_t k);
