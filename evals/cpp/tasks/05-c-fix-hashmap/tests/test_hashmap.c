#include <stdio.h>
#include <string.h>
#include "check.h"
#include "hashmap.h"

static void t_basic(void) {
    hashmap *m = hm_create();
    REQUIRE(m);
    CHECK(hm_put(m, "one", 1) == 1);
    CHECK(hm_put(m, "two", 2) == 1);
    int v = 0;
    CHECK(hm_get(m, "one", &v) == 1 && v == 1);
    CHECK(hm_get(m, "two", NULL) == 1);
    CHECK(hm_get(m, "three", &v) == 0);
    CHECK(hm_size(m) == 2);
    hm_destroy(m);
}
static void t_replace(void) {
    hashmap *m = hm_create();
    CHECK(hm_put(m, "k", 1) == 1);
    CHECK(hm_put(m, "k", 5) == 0);
    int v = 0;
    CHECK(hm_get(m, "k", &v) && v == 5);
    CHECK(hm_size(m) == 1);
    hm_destroy(m);
}
static void t_key_copied(void) {
    hashmap *m = hm_create();
    char buf[64];
    strcpy(buf, "a-rather-long-key-that-is-copied");
    hm_put(m, buf, 9);
    memset(buf, 'z', 32);
    int v = 0;
    CHECK(hm_get(m, "a-rather-long-key-that-is-copied", &v) && v == 9);
    hm_destroy(m);
}
static void t_grow_keeps_everything(void) {
    hashmap *m = hm_create();
    char k[32];
    for (int i = 0; i < 5000; i++) {
        snprintf(k, sizeof k, "key%d", i);
        REQUIRE(hm_put(m, k, i) == 1);
    }
    CHECK(hm_size(m) == 5000);
    int missing = 0;
    for (int i = 0; i < 5000; i++) {
        snprintf(k, sizeof k, "key%d", i);
        int v = -1;
        if (!hm_get(m, k, &v) || v != i) missing++;
    }
    CHECK(missing == 0);
    hm_destroy(m);
}
static void t_insert_at_grow_boundary(void) {
    /* each key inserted right when the table grows must still be found */
    for (int n = 1; n < 200; n++) {
        hashmap *m = hm_create();
        char k[32];
        for (int i = 0; i < n; i++) { snprintf(k, sizeof k, "x%d", i); hm_put(m, k, i); }
        int ok = 1;
        for (int i = 0; i < n; i++) { snprintf(k, sizeof k, "x%d", i); ok &= hm_get(m, k, NULL); }
        CHECK(ok);
        hm_destroy(m);
    }
}
static void t_remove(void) {
    hashmap *m = hm_create();
    char k[32];
    for (int i = 0; i < 1000; i++) { snprintf(k, sizeof k, "r%d", i); hm_put(m, k, i); }
    for (int i = 0; i < 1000; i += 2) { snprintf(k, sizeof k, "r%d", i); CHECK(hm_remove(m, k) == 1); }
    CHECK(hm_remove(m, "r0") == 0);
    CHECK(hm_size(m) == 500);
    int ok = 1;
    for (int i = 0; i < 1000; i++) {
        snprintf(k, sizeof k, "r%d", i);
        ok &= hm_get(m, k, NULL) == (i % 2);
    }
    CHECK(ok);
    hm_destroy(m);
}
static int count_cb(const char *k, int v, void *ctx) { (void)k; (void)v; ++*(int *)ctx; return 0; }
static int stop_cb(const char *k, int v, void *ctx) { (void)k; (void)v; return ++*(int *)ctx == 3; }
static void t_foreach(void) {
    hashmap *m = hm_create();
    char k[32];
    for (int i = 0; i < 300; i++) { snprintf(k, sizeof k, "f%d", i); hm_put(m, k, i); }
    int n = 0;
    hm_foreach(m, count_cb, &n);
    CHECK(n == 300);
    n = 0;
    hm_foreach(m, stop_cb, &n);
    CHECK(n == 3);
    hm_destroy(m);
}
static void t_empty_key(void) {
    hashmap *m = hm_create();
    CHECK(hm_put(m, "", 7) == 1);
    int v = 0;
    CHECK(hm_get(m, "", &v) && v == 7);
    CHECK(hm_remove(m, "") == 1 && hm_size(m) == 0);
    hm_destroy(m);
}
static void t_destroy_null(void) { hm_destroy(NULL); }

int main(void) {
    static const struct test_case T[] = {
        TEST(t_basic), TEST(t_replace), TEST(t_key_copied), TEST(t_grow_keeps_everything),
        TEST(t_insert_at_grow_boundary), TEST(t_remove), TEST(t_foreach), TEST(t_empty_key), TEST(t_destroy_null)};
    RUN(T);
}
