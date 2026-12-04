#include <string.h>
#include "check.h"
#include "utf8.h"

#define U(s) ((const unsigned char *)(s))
static long dec(const char *s, size_t n, uint32_t *out, size_t cap, size_t *off) {
    return utf8_decode(U(s), n, out, cap, off);
}
static size_t bad_at(const char *s, size_t n) {
    size_t off = 12345;
    long r = dec(s, n, NULL, 0, &off);
    return r == UTF8_EINVAL ? off : (size_t)-1;
}

static void t_ascii(void) {
    uint32_t o[8];
    CHECK(dec("abc", 3, o, 8, NULL) == 3);
    CHECK(o[0] == 'a' && o[1] == 'b' && o[2] == 'c');
    CHECK(dec("", 0, o, 8, NULL) == 0);
    CHECK(dec("a\0b", 3, o, 8, NULL) == 3 && o[1] == 0);
}
static void t_multibyte(void) {
    uint32_t o[8];
    /* ä € 𝄞 */
    const char *s = "\xC3\xA4\xE2\x82\xAC\xF0\x9D\x84\x9E";
    CHECK(dec(s, 9, o, 8, NULL) == 3);
    CHECK(o[0] == 0xE4 && o[1] == 0x20AC && o[2] == 0x1D11E);
}
static void t_boundaries(void) {
    uint32_t o[1];
    CHECK(dec("\x7F", 1, o, 1, NULL) == 1 && o[0] == 0x7F);
    CHECK(dec("\xC2\x80", 2, o, 1, NULL) == 1 && o[0] == 0x80);
    CHECK(dec("\xDF\xBF", 2, o, 1, NULL) == 1 && o[0] == 0x7FF);
    CHECK(dec("\xE0\xA0\x80", 3, o, 1, NULL) == 1 && o[0] == 0x800);
    CHECK(dec("\xEF\xBF\xBF", 3, o, 1, NULL) == 1 && o[0] == 0xFFFF);
    CHECK(dec("\xF0\x90\x80\x80", 4, o, 1, NULL) == 1 && o[0] == 0x10000);
    CHECK(dec("\xF4\x8F\xBF\xBF", 4, o, 1, NULL) == 1 && o[0] == 0x10FFFF);
    CHECK(dec("\xED\x9F\xBF", 3, o, 1, NULL) == 1 && o[0] == 0xD7FF);
    CHECK(dec("\xEE\x80\x80", 3, o, 1, NULL) == 1 && o[0] == 0xE000);
}
static void t_stray_continuation(void) {
    CHECK(bad_at("ab\x80" "c", 4) == 2);
    CHECK(bad_at("\xBF", 1) == 0);
}
static void t_truncated(void) {
    CHECK(bad_at("a\xC3", 2) == 1);
    CHECK(bad_at("a\xE2\x82", 3) == 1);
    CHECK(bad_at("\xF0\x9D\x84", 3) == 0);
    CHECK(bad_at("\xE2\x82" "a", 3) == 0);   /* lead byte followed by a non-continuation */
}
static void t_overlong(void) {
    CHECK(bad_at("\xC0\xAF", 2) == 0);
    CHECK(bad_at("\xC1\xBF", 2) == 0);
    CHECK(bad_at("x\xE0\x80\xAF", 4) == 1);
    CHECK(bad_at("\xE0\x9F\xBF", 3) == 0);
    CHECK(bad_at("\xF0\x80\x80\xAF", 4) == 0);
    CHECK(bad_at("\xF0\x8F\xBF\xBF", 4) == 0);
}
static void t_surrogates(void) {
    CHECK(bad_at("\xED\xA0\x80", 3) == 0);
    CHECK(bad_at("ok\xED\xBF\xBF", 5) == 2);
}
static void t_too_large(void) {
    CHECK(bad_at("\xF4\x90\x80\x80", 4) == 0);
    CHECK(bad_at("\xF5\x80\x80\x80", 4) == 0);
    CHECK(bad_at("\xFF", 1) == 0);
    CHECK(bad_at("\xFE", 1) == 0);
}
static void t_first_error_reported(void) {
    CHECK(bad_at("\xC3\xA4\xC3\xA4\xFF\x80", 6) == 4);
}
static void t_count_only(void) {
    CHECK(dec("\xC3\xA4\xC3\xA4", 4, NULL, 0, NULL) == 2);
    CHECK(dec("\xC3\xA4\xC3\xA4", 4, NULL, 1, NULL) == 2);
}
static void t_too_big(void) {
    uint32_t o[2] = {0, 0};
    size_t off = 777;
    CHECK(dec("abc", 3, o, 2, &off) == UTF8_ETOOBIG);
    CHECK(off == 777);
    CHECK(dec("abc", 3, o, 0, &off) == UTF8_ETOOBIG);
}
static void t_err_off_untouched_on_success(void) {
    size_t off = 4242;
    uint32_t o[4];
    CHECK(dec("ab", 2, o, 4, &off) == 2 && off == 4242);
    CHECK(dec("\xFF", 1, o, 4, NULL) == UTF8_EINVAL);   /* NULL err_off is fine */
}
static void t_no_overread(void) {
    /* the decoder must not read past n: a truncated sequence at the very end of a heap block */
    unsigned char *p = malloc(2);
    p[0] = 'a'; p[1] = 0xF0;
    size_t off = 0;
    CHECK(utf8_decode(p, 2, NULL, 0, &off) == UTF8_EINVAL && off == 1);
    free(p);
}
static void t_encode(void) {
    unsigned char b[4];
    CHECK(utf8_encode(0x41, b) == 1 && b[0] == 0x41);
    CHECK(utf8_encode(0xE4, b) == 2 && b[0] == 0xC3 && b[1] == 0xA4);
    CHECK(utf8_encode(0x20AC, b) == 3 && memcmp(b, "\xE2\x82\xAC", 3) == 0);
    CHECK(utf8_encode(0x1D11E, b) == 4 && memcmp(b, "\xF0\x9D\x84\x9E", 4) == 0);
    CHECK(utf8_encode(0x10FFFF, b) == 4 && memcmp(b, "\xF4\x8F\xBF\xBF", 4) == 0);
    memset(b, 0x55, 4);
    CHECK(utf8_encode(0xD800, b) == 0 && b[0] == 0x55);
    CHECK(utf8_encode(0xDFFF, b) == 0);
    CHECK(utf8_encode(0x110000, b) == 0 && b[0] == 0x55);
    CHECK(utf8_encode(0xFFFFFFFFu, b) == 0);
}
static void t_roundtrip(void) {
    unsigned char buf[4];
    for (uint32_t cp = 0; cp <= 0x10FFFF; cp += (cp < 0x1000 ? 1 : 97)) {
        size_t n = utf8_encode(cp, buf);
        if (cp >= 0xD800 && cp <= 0xDFFF) { CHECK(n == 0); continue; }
        uint32_t o = 0xFFFFFFFF;
        REQUIRE(n >= 1 && n <= 4);
        CHECK(utf8_decode(buf, n, &o, 1, NULL) == 1 && o == cp);
    }
}

int main(void) {
    static const struct test_case T[] = {
        TEST(t_ascii), TEST(t_multibyte), TEST(t_boundaries), TEST(t_stray_continuation),
        TEST(t_truncated), TEST(t_overlong), TEST(t_surrogates), TEST(t_too_large),
        TEST(t_first_error_reported), TEST(t_count_only), TEST(t_too_big),
        TEST(t_err_off_untouched_on_success), TEST(t_no_overread), TEST(t_encode), TEST(t_roundtrip)};
    RUN(T);
}
