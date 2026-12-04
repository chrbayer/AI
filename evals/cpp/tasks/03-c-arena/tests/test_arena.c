#include <stdint.h>
#include <string.h>
#include "check.h"
#include "arena.h"

static int aligned(const void *p, size_t a) { return ((uintptr_t)p & (a - 1)) == 0; }

static void t_basic(void) {
    arena *a = arena_create(0);
    REQUIRE(a);
    char *p = arena_alloc(a, 10, 1);
    REQUIRE(p);
    memcpy(p, "123456789", 10);
    CHECK(arena_bytes_used(a) == 10);
    arena_destroy(a);
    arena_destroy(NULL);
}
static void t_alignment(void) {
    arena *a = arena_create(1024);
    for (size_t al = 1; al <= 4096; al <<= 1) {
        arena_alloc(a, 3, 1);
        void *p = arena_alloc(a, 24, al);
        CHECK(p && aligned(p, al));
    }
    arena_destroy(a);
}
static void t_invalid(void) {
    arena *a = arena_create(256);
    CHECK(arena_alloc(a, 0, 8) == NULL);
    CHECK(arena_alloc(a, 8, 0) == NULL);
    CHECK(arena_alloc(a, 8, 3) == NULL);
    CHECK(arena_alloc(a, 8, 24) == NULL);
    CHECK(arena_alloc(a, 8, 8192) == NULL);
    CHECK(arena_alloc(a, SIZE_MAX, 1) == NULL);
    CHECK(arena_alloc(a, SIZE_MAX - 8, 16) == NULL);
    CHECK(arena_alloc(a, SIZE_MAX / 2, 16) == NULL);   /* out of memory, not a crash */
    CHECK(arena_bytes_used(a) == 0);
    CHECK(arena_alloc(a, 8, 8) != NULL);
    arena_destroy(a);
}
static void t_no_overlap(void) {
    arena *a = arena_create(512);
    enum { N = 3000 };
    static unsigned char *ptrs[N];
    static size_t sizes[N];
    size_t total = 0;
    for (int i = 0; i < N; i++) {
        sizes[i] = (size_t)(i * 37 % 200) + 1;
        ptrs[i] = arena_alloc(a, sizes[i], (size_t)1 << (i % 7));
        REQUIRE(ptrs[i]);
        memset(ptrs[i], i & 0xFF, sizes[i]);
        total += sizes[i];
    }
    int ok = 1;
    for (int i = 0; i < N; i++)
        for (size_t k = 0; k < sizes[i]; k++) ok &= ptrs[i][k] == (unsigned char)(i & 0xFF);
    CHECK(ok);
    CHECK(arena_bytes_used(a) == total);
    arena_destroy(a);
}
static void t_large(void) {
    arena *a = arena_create(128);
    unsigned char *small = arena_alloc(a, 16, 16);
    unsigned char *big = arena_alloc(a, 100000, 64);
    unsigned char *small2 = arena_alloc(a, 16, 16);
    REQUIRE(small && big && small2);
    CHECK(aligned(big, 64));
    memset(big, 0xAB, 100000);
    memset(small, 1, 16);
    memset(small2, 2, 16);
    CHECK(big[0] == 0xAB && big[99999] == 0xAB && small[15] == 1);
    CHECK(arena_bytes_used(a) == 100032);
    arena_destroy(a);
}
static void t_save_restore(void) {
    arena *a = arena_create(256);
    char *keep = arena_alloc(a, 100, 8);
    REQUIRE(keep);
    memset(keep, 'k', 100);
    arena_mark m = arena_save(a);
    for (int i = 0; i < 50; i++) memset(arena_alloc(a, 100, 8), 'x', 100);   /* spills into new chunks */
    CHECK(arena_bytes_used(a) == 5100);
    arena_restore(a, m);
    CHECK(arena_bytes_used(a) == 100);
    char *again = arena_alloc(a, 100, 8);
    REQUIRE(again);
    memset(again, 'y', 100);
    int ok = 1;
    for (int i = 0; i < 100; i++) ok &= keep[i] == 'k';
    CHECK(ok);
    CHECK(arena_bytes_used(a) == 200);
    arena_destroy(a);   /* LeakSanitizer: nothing from before the restore may leak */
}
static void t_nested_marks(void) {
    arena *a = arena_create(64);
    arena_alloc(a, 10, 1);
    arena_mark m1 = arena_save(a);
    arena_alloc(a, 50, 1);
    arena_mark m2 = arena_save(a);
    arena_alloc(a, 500, 1);
    CHECK(arena_bytes_used(a) == 560);
    arena_restore(a, m2);
    CHECK(arena_bytes_used(a) == 60);
    arena_alloc(a, 5, 1);
    arena_restore(a, m1);
    CHECK(arena_bytes_used(a) == 10);
    arena_destroy(a);
}
static void t_restore_at_start(void) {
    arena *a = arena_create(64);
    arena_mark m = arena_save(a);   /* before any chunk exists */
    for (int i = 0; i < 20; i++) arena_alloc(a, 40, 8);
    arena_restore(a, m);
    CHECK(arena_bytes_used(a) == 0);
    CHECK(arena_alloc(a, 8, 8) != NULL);
    arena_destroy(a);
}
static void t_reset(void) {
    arena *a = arena_create(100);
    for (int round = 0; round < 100; round++) {
        for (int i = 0; i < 30; i++) REQUIRE(arena_alloc(a, 50, 4));
        CHECK(arena_bytes_used(a) == 1500);
        arena_reset(a);
        CHECK(arena_bytes_used(a) == 0);
    }
    arena_destroy(a);
}
static void t_chunk_reuse_after_reset(void) {
    /* the memory may be reused after reset; writing all of it must stay in bounds */
    arena *a = arena_create(4096);
    unsigned char *p = arena_alloc(a, 4000, 16);
    REQUIRE(p);
    memset(p, 1, 4000);
    arena_reset(a);
    unsigned char *q = arena_alloc(a, 4096, 16);
    REQUIRE(q);
    memset(q, 2, 4096);
    CHECK(q[4095] == 2);
    arena_destroy(a);
}

int main(void) {
    static const struct test_case T[] = {
        TEST(t_basic), TEST(t_alignment), TEST(t_invalid), TEST(t_no_overlap), TEST(t_large),
        TEST(t_save_restore), TEST(t_nested_marks), TEST(t_restore_at_start), TEST(t_reset),
        TEST(t_chunk_reuse_after_reset)};
    RUN(T);
}
