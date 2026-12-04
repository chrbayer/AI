#include <algorithm>
#include <map>
#include "check.h"
#include "corpus.hpp"
#include "topwords.hpp"

namespace {
using R = std::vector<std::pair<std::string, int>>;
R slow(const std::string& text, std::size_t k) {   // straightforward model of the spec
    std::map<std::string, int> m;
    std::string cur;
    for (unsigned char c : text) {
        unsigned char l = c | 0x20;
        if (l >= 'a' && l <= 'z') cur += static_cast<char>(l);
        else if (!cur.empty()) { m[cur]++; cur.clear(); }
    }
    if (!cur.empty()) m[cur]++;
    R v(m.begin(), m.end());
    std::stable_sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
    if (v.size() > k) v.resize(k);
    return v;
}
}

static void t_simple(void) {
    R r = top_words("b a B c a A", 10);
    R want = {{"a", 3}, {"b", 2}, {"c", 1}};
    CHECK(r == want);
}
static void t_k_limits(void) {
    CHECK(top_words("x y z", 0).empty());
    CHECK(top_words("x y z", 2).size() == 2);
    CHECK(top_words("", 5).empty());
    CHECK(top_words("123 !! \xC3\xA9", 5).empty());
}
static void t_ties_bytewise(void) {
    R r = top_words("beta alpha gamma alphabet", 4);
    R want = {{"alpha", 1}, {"alphabet", 1}, {"beta", 1}, {"gamma", 1}};
    CHECK(r == want);
}
static void t_separators(void) {
    R r = top_words("don't_stop\xC3\xA9ver42go-go", 10);
    R want = {{"go", 2}, {"don", 1}, {"stop", 1}, {"t", 1}, {"ver", 1}};
    CHECK(r == want);
}
static void t_non_ascii_letters(void) {
    /* bytes >= 0x80 are separators even where isalpha might say otherwise in some locale */
    std::string s = "ab\xE4" "cd\xFF" "ab";
    R r = top_words(s, 5);
    R want = {{"ab", 2}, {"cd", 1}};
    CHECK(r == want);
}
static void t_long_word(void) {
    std::string w(5000, 'Q');
    R r = top_words(w + " " + w + " q", 2);
    CHECK(r.size() == 2 && r[0].first == std::string(5000, 'q') && r[0].second == 2 && r[1].first == "q");
}
static void t_corpus_small(void) {
    std::string t = make_corpus(20000, 800, 3);
    CHECK(top_words(t, 100) == slow(t, 100));
    CHECK(top_words(t, 100000) == slow(t, 100000));
}
static void t_corpus_large(void) {
    std::string t = make_corpus(150000, 5000, 11);
    CHECK(top_words(t, 40) == slow(t, 40));
}

int main() {
    static const struct test_case T[] = {
        TEST(t_simple), TEST(t_k_limits), TEST(t_ties_bytewise), TEST(t_separators), TEST(t_non_ascii_letters),
        TEST(t_long_word), TEST(t_corpus_small), TEST(t_corpus_large)};
    RUN(T);
}
