#include <stdlib.h>
#include <string.h>
#include "check.h"
#include "cJSON.h"

static int loc(size_t *l, size_t *c) { *l = 9999; *c = 9999; return cJSON_GetErrorLocation(l, c); }

/* parse a heap copy without the terminating NUL, then free it before asking */
static cJSON *parse_len_freed(const char *s, size_t n) {
    char *p = malloc(n ? n : 1);
    memcpy(p, s, n);
    cJSON *j = cJSON_ParseWithLength(p, n);
    memset(p, '\n', n);
    free(p);
    return j;
}

static void t_nothing_parsed_yet(void) {
    size_t l, c;
    CHECK(!loc(&l, &c));
    CHECK(l == 9999 && c == 9999);
}
static void t_success_clears(void) {
    size_t l, c;
    CHECK(cJSON_Parse("{") == NULL);
    CHECK(loc(&l, &c));
    cJSON *j = cJSON_Parse("{\"a\":1}");
    REQUIRE(j);
    cJSON_Delete(j);
    CHECK(!loc(&l, &c));
}
static void t_first_line(void) {
    size_t l, c;
    const char *s = "{\"a\": tru}";
    CHECK(cJSON_Parse(s) == NULL);
    CHECK(loc(&l, &c));
    CHECK(l == 1);
    CHECK(c == (size_t)(cJSON_GetErrorPtr() - s) + 1);
}
static void t_multiline(void) {
    size_t l, c;
    const char *s = "{\n  \"a\": 1,\n  \"b\": [1, 2,, 3]\n}";
    CHECK(cJSON_Parse(s) == NULL);
    const char *ep = cJSON_GetErrorPtr();
    CHECK(loc(&l, &c));
    size_t line = 1, col = 1;
    for (const char *p = s; p < ep; p++) { if (*p == '\n') { line++; col = 1; } else col++; }
    CHECK(l == 3 && l == line);
    CHECK(c == col);
}
static void t_crlf_counts_bytes(void) {
    size_t l, c;
    const char *s = "[1,\r\n2,\r\nx]";
    CHECK(cJSON_Parse(s) == NULL);
    CHECK(loc(&l, &c));
    CHECK(l == 3);
    CHECK(c == (size_t)(cJSON_GetErrorPtr() - (s + 9)) + 1);
}
static void t_null_outputs(void) {
    size_t l = 0;
    CHECK(cJSON_Parse("[1,]") == NULL);
    CHECK(cJSON_GetErrorLocation(NULL, NULL));
    CHECK(cJSON_GetErrorLocation(&l, NULL) && l == 1);
    size_t c = 0;
    CHECK(cJSON_GetErrorLocation(NULL, &c) && c >= 1);
}
static void t_null_input(void) {
    size_t l, c;
    CHECK(cJSON_Parse("[") == NULL);
    CHECK(loc(&l, &c));
    CHECK(cJSON_Parse(NULL) == NULL);
    CHECK(!loc(&l, &c));
}
static void t_after_free(void) {
    size_t l, c;
    const char *s = "{\n\"k\":\n  nul\n}";
    CHECK(parse_len_freed(s, strlen(s)) == NULL);
    CHECK(loc(&l, &c));
    CHECK(l == 3);
    CHECK(c >= 3 && c <= 6);
}
static void t_with_length_no_nul(void) {
    size_t l, c;
    /* the error is at the very end of a buffer that has no terminating NUL */
    const char *s = "[1,\n2,\n3";
    CHECK(parse_len_freed(s, strlen(s)) == NULL);
    CHECK(loc(&l, &c));
    CHECK(l == 3);
}
static void t_opts_garbage(void) {
    size_t l, c;
    const char *end = NULL;
    const char *s = "{\"a\":1}\n\n  garbage";
    CHECK(cJSON_ParseWithOpts(s, &end, 1) == NULL);
    const char *ep = cJSON_GetErrorPtr();
    CHECK(end == ep);
    size_t line = 1, col = 1;
    for (const char *p = s; p < ep; p++) { if (*p == '\n') { line++; col = 1; } else col++; }
    CHECK(loc(&l, &c));
    CHECK(l == line && c == col);
    cJSON *j = cJSON_ParseWithOpts(s, &end, 0);   /* garbage allowed */
    REQUIRE(j);
    cJSON_Delete(j);
    CHECK(!loc(&l, &c));
}
static void t_empty_length(void) {
    size_t l, c;
    CHECK(cJSON_ParseWithLength("x", 0) == NULL);
    CHECK(loc(&l, &c));
    CHECK(l == 1 && c == 1);
}
static void t_existing_behaviour(void) {
    cJSON *j = cJSON_Parse("{\"name\":\"x\",\"list\":[1,2.5,true,null]}");
    REQUIRE(j);
    char *out = cJSON_PrintUnformatted(j);
    CHECK(out && strcmp(out, "{\"name\":\"x\",\"list\":[1,2.5,true,null]}") == 0);
    free(out);
    cJSON_Delete(j);
    const char *bad = "[1,2,}";
    CHECK(cJSON_Parse(bad) == NULL);
    CHECK(cJSON_GetErrorPtr() == bad + 5);
}
static void t_long_input(void) {
    size_t n = 200000, l, c;
    char *p = malloc(n + 1);
    for (size_t i = 0; i < n; i++) p[i] = (i % 100 == 99) ? '\n' : ' ';
    p[0] = '[';
    p[n - 1] = '?';
    p[n] = '\0';
    CHECK(cJSON_Parse(p) == NULL);
    free(p);
    CHECK(loc(&l, &c));
    CHECK(l == n / 100);
    CHECK(c == 100);
}

int main(void) {
    static const struct test_case T[] = {
        TEST(t_nothing_parsed_yet), TEST(t_success_clears), TEST(t_first_line), TEST(t_multiline),
        TEST(t_crlf_counts_bytes), TEST(t_null_outputs), TEST(t_null_input), TEST(t_after_free),
        TEST(t_with_length_no_nul), TEST(t_opts_garbage), TEST(t_empty_length), TEST(t_existing_behaviour),
        TEST(t_long_input)};
    RUN(T);
}
