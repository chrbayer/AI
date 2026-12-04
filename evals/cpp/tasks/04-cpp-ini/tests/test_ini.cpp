#include <string>
#include "check.h"
#include "ini.hpp"

namespace {
IniData ok(std::string_view s) {
    IniData d;
    IniError e;
    bool r = parse_ini(s, d, e);
    if (!r) fprintf(stderr, "  unexpected error line %d: %s\n", e.line, e.message.c_str());
    REQUIRE(r);
    return d;
}
int bad(std::string_view s) {
    IniData d;
    IniError e;
    return parse_ini(s, d, e) ? -1 : e.line;
}
}

static void t_basic(void) {
    auto d = ok("[server]\nhost = example.org\nport=8080\n");
    CHECK(d.size() == 1);
    CHECK(d["server"]["host"] == "example.org");
    CHECK(d["server"]["port"] == "8080");
}
static void t_global_and_empty_sections(void) {
    auto d = ok("a=1\n[x]\n[y]\nb=2");
    CHECK(d.count("") == 1 && d[""]["a"] == "1");
    CHECK(d.count("x") == 1 && d["x"].empty());
    CHECK(d["y"]["b"] == "2");
    auto e = ok("[only]\n");
    CHECK(e.count("") == 0 && e.size() == 1);
}
static void t_comments_and_blank(void) {
    auto d = ok("; c1\n# c2\n\n   \t\n  ; indented\n[s] ; after header\nk = v ; trailing\nk2 = v2 # hash\n");
    CHECK(d["s"].size() == 2);
    CHECK(d["s"]["k"] == "v");
    CHECK(d["s"]["k2"] == "v2");
}
static void t_comment_chars_inside_value(void) {
    auto d = ok("[s]\na=b;c\nb=x#y\nc = url://h/p?q=1;r=2\nd= v\t; tab comment\n");
    CHECK(d["s"]["a"] == "b;c");
    CHECK(d["s"]["b"] == "x#y");
    CHECK(d["s"]["c"] == "url://h/p?q=1;r=2");
    CHECK(d["s"]["d"] == "v");
}
static void t_trimming(void) {
    auto d = ok("[  spaced name\t]\n\t key one \t=\t  value two  \n");
    CHECK(d.count("spaced name") == 1);
    CHECK(d["spaced name"]["key one"] == "value two");
}
static void t_first_equals(void) {
    auto d = ok("[s]\nexpr = a=b=c\n");
    CHECK(d["s"]["expr"] == "a=b=c");
}
static void t_empty_value(void) {
    auto d = ok("[s]\na=\nb =   \nc = ; only comment\n");
    CHECK(d["s"]["a"].empty() && d["s"]["b"].empty() && d["s"]["c"].empty());
    CHECK(d["s"].size() == 3);
}
static void t_quoted(void) {
    auto d = ok("[s]\na = \"  padded  \"\nb=\"semi ; colon # hash\" ; real comment\nc=\"q\\\"uote \\\\ back\\nnl\\ttab\"\nd=\"\"\n");
    CHECK(d["s"]["a"] == "  padded  ");
    CHECK(d["s"]["b"] == "semi ; colon # hash");
    CHECK(d["s"]["c"] == "q\"uote \\ back\nnl\ttab");
    CHECK(d["s"]["d"].empty());
}
static void t_quote_not_at_start(void) {
    auto d = ok("[s]\na = say \"hi\"\n");
    CHECK(d["s"]["a"] == "say \"hi\"");
}
static void t_crlf(void) {
    auto d = ok("[s]\r\na = 1\r\nb = \"x\"\r\n");
    CHECK(d["s"]["a"] == "1" && d["s"]["b"] == "x");
}
static void t_merge_sections(void) {
    auto d = ok("[a]\nx=1\n[b]\ny=2\n[a]\nz=3\n");
    CHECK(d["a"].size() == 2 && d["a"]["z"] == "3");
}
static void t_case_and_utf8(void) {
    auto d = ok("[Sec]\nKey=Wert\nkey=wert\n[sec]\nÄpfel = Grüße 😀\n");
    CHECK(d["Sec"]["Key"] == "Wert" && d["Sec"]["key"] == "wert");
    CHECK(d["sec"]["Äpfel"] == "Grüße 😀");
}
static void t_err_missing_bracket(void) { CHECK(bad("[ok]\na=1\n[broken\n") == 3); }
static void t_err_empty_section(void) { CHECK(bad("\n[  ]\n") == 2); }
static void t_err_text_after_header(void) { CHECK(bad("[a] junk\n") == 1); }
static void t_err_no_equals(void) { CHECK(bad("[a]\nk=v\njust words\n") == 3); }
static void t_err_empty_key(void) { CHECK(bad("[a]\n = v\n") == 2); }
static void t_err_duplicate(void) {
    CHECK(bad("[a]\nk=1\nk=2\n") == 3);
    CHECK(bad("[a]\nk=1\n[b]\nk=2\n[a]\nk=3\n") == 6);
    CHECK(bad("k=1\n[b]\nk=2\n") == -1);
}
static void t_err_unterminated(void) { CHECK(bad("[a]\nk=\"abc\n") == 2); }
static void t_err_escape(void) { CHECK(bad("[a]\nk=\"a\\qb\"\n") == 2); }
static void t_err_after_string(void) {
    CHECK(bad("[a]\nk=\"abc\" def\n") == 2);
    CHECK(bad("[a]\nk=\"abc\" ; fine\n") == -1);
}
static void t_err_first_only(void) { CHECK(bad("[a]\nnope\n[\n") == 2); }
static void t_clears_output(void) {
    IniData d;
    d["old"]["x"] = "y";
    IniError e;
    CHECK(parse_ini("[n]\na=b\n", d, e));
    CHECK(d.count("old") == 0 && d.size() == 1);
}
static void t_no_trailing_newline(void) {
    auto d = ok("[s]\nlast = value");
    CHECK(d["s"]["last"] == "value");
    auto e = ok("");
    CHECK(e.empty());
}

int main() {
    static const struct test_case T[] = {
        TEST(t_basic), TEST(t_global_and_empty_sections), TEST(t_comments_and_blank),
        TEST(t_comment_chars_inside_value), TEST(t_trimming), TEST(t_first_equals), TEST(t_empty_value),
        TEST(t_quoted), TEST(t_quote_not_at_start), TEST(t_crlf), TEST(t_merge_sections), TEST(t_case_and_utf8),
        TEST(t_err_missing_bracket), TEST(t_err_empty_section), TEST(t_err_text_after_header),
        TEST(t_err_no_equals), TEST(t_err_empty_key), TEST(t_err_duplicate), TEST(t_err_unterminated),
        TEST(t_err_escape), TEST(t_err_after_string), TEST(t_err_first_only), TEST(t_clears_output),
        TEST(t_no_trailing_newline)};
    RUN(T);
}
