#include <stdlib.h>
#include <string.h>
#include "check.h"
#include "image.h"

static int zeroed(const image *im) { return im->w == 0 && im->h == 0 && im->channels == 0 && im->px == NULL; }

static size_t mkraw(uint8_t *buf, uint32_t w, uint32_t h, uint8_t ch, size_t npix) {
    memcpy(buf, "RAW1", 4);
    for (int i = 0; i < 4; i++) { buf[4 + i] = (uint8_t)(w >> (8 * i)); buf[8 + i] = (uint8_t)(h >> (8 * i)); }
    buf[12] = ch;
    for (size_t i = 0; i < npix; i++) buf[13 + i] = (uint8_t)(i * 7 + 3);
    return 13 + npix;
}

static void t_init_free(void) {
    image im;
    CHECK(image_init(&im, 3, 2, 4) == 0);
    CHECK(im.w == 3 && im.h == 2 && im.channels == 4 && im.px);
    int z = 1;
    for (int i = 0; i < 24; i++) z &= im.px[i] == 0;
    CHECK(z);
    image_free(&im);
    CHECK(zeroed(&im));
    image_free(&im);
}
static void t_init_invalid(void) {
    image im;
    CHECK(image_init(&im, 0, 5, 1) == -1 && zeroed(&im));
    CHECK(image_init(&im, 5, 0, 1) == -1 && zeroed(&im));
    CHECK(image_init(&im, 5, 5, 0) == -1 && zeroed(&im));
    CHECK(image_init(&im, 5, 5, 5) == -1 && zeroed(&im));
}
static void t_init_overflow(void) {
    image im;
    CHECK(image_init(&im, 0xFFFFFFFFu, 0xFFFFFFFFu, 4) == -1 && zeroed(&im));
    CHECK(image_init(&im, 0x80000000u, 0x80000000u, 4) == -1 && zeroed(&im));
}
static void t_crop(void) {
    image src, dst;
    REQUIRE(image_init(&src, 4, 3, 2) == 0);
    for (int i = 0; i < 24; i++) src.px[i] = (uint8_t)i;
    CHECK(image_crop(&src, &dst, 1, 1, 2, 2) == 0);
    CHECK(dst.w == 2 && dst.h == 2 && dst.channels == 2);
    const uint8_t want[8] = {10, 11, 12, 13, 18, 19, 20, 21};
    CHECK(memcmp(dst.px, want, 8) == 0);
    image_free(&dst);
    CHECK(image_crop(&src, &dst, 0, 0, 4, 3) == 0 && memcmp(dst.px, src.px, 24) == 0);
    image_free(&dst);
    image_free(&src);
}
static void t_crop_out_of_bounds(void) {
    image src, dst;
    REQUIRE(image_init(&src, 4, 4, 1) == 0);
    CHECK(image_crop(&src, &dst, 3, 0, 2, 1) == -1 && zeroed(&dst));
    CHECK(image_crop(&src, &dst, 0, 4, 1, 1) == -1 && zeroed(&dst));
    CHECK(image_crop(&src, &dst, 0, 0, 0, 1) == -1 && zeroed(&dst));
    CHECK(image_crop(&src, &dst, 4, 4, 0, 0) == -1 && zeroed(&dst));
    image_free(&src);
}
static void t_crop_wraparound(void) {
    image src, dst;
    REQUIRE(image_init(&src, 4, 4, 1) == 0);
    CHECK(image_crop(&src, &dst, 0xFFFFFFFFu, 0, 2, 1) == -1 && zeroed(&dst));
    CHECK(image_crop(&src, &dst, 0, 0xFFFFFFF0u, 1, 0x11) == -1 && zeroed(&dst));
    image_free(&src);
}
static void t_load(void) {
    uint8_t buf[13 + 24];
    size_t n = mkraw(buf, 3, 2, 4, 24);
    image im;
    CHECK(image_load_raw(&im, buf, n) == 0);
    CHECK(im.w == 3 && im.h == 2 && im.channels == 4 && memcmp(im.px, buf + 13, 24) == 0);
    image_free(&im);
}
static void t_load_malformed(void) {
    uint8_t buf[64];
    image im;
    size_t n = mkraw(buf, 3, 2, 1, 6);
    CHECK(image_load_raw(&im, buf, n - 1) == -1 && zeroed(&im));    /* truncated pixels */
    CHECK(image_load_raw(&im, buf, 12) == -1 && zeroed(&im));       /* truncated header */
    CHECK(image_load_raw(&im, buf, 0) == -1 && zeroed(&im));
    n = mkraw(buf, 3, 2, 1, 7);
    CHECK(image_load_raw(&im, buf, n) == -1 && zeroed(&im));        /* trailing byte */
    n = mkraw(buf, 3, 2, 0, 0);
    CHECK(image_load_raw(&im, buf, n) == -1 && zeroed(&im));
    n = mkraw(buf, 3, 2, 1, 6);
    buf[0] = 'X';
    CHECK(image_load_raw(&im, buf, n) == -1 && zeroed(&im));
}
static void t_load_truncated_heap(void) {
    /* exactly sized heap copy: any over-read is caught by AddressSanitizer */
    uint8_t tmp[13 + 100];
    size_t n = mkraw(tmp, 10, 10, 1, 100);
    uint8_t *p = malloc(n - 50);
    memcpy(p, tmp, n - 50);
    image im;
    CHECK(image_load_raw(&im, p, n - 50) == -1 && zeroed(&im));
    free(p);
}
static void t_load_size_overflow(void) {
    /* 65536 x 65537 x 1 wraps to 65536 in 32 bits */
    size_t n = 13 + 65536;
    uint8_t *p = malloc(n);
    mkraw(p, 65536, 65537, 1, 65536);
    image im;
    CHECK(image_load_raw(&im, p, n) == -1 && zeroed(&im));
    free(p);
}
static void t_load_high_bytes(void) {
    uint8_t buf[16];
    mkraw(buf, 0x80000001u, 0x90000000u, 1, 0);
    image im;
    CHECK(image_load_raw(&im, buf, 13) == -1 && zeroed(&im));
    mkraw(buf, 0xFF000001u, 1, 1, 0);
    CHECK(image_load_raw(&im, buf, 14) == -1 && zeroed(&im));
}
static void t_checksum(void) {
    image im;
    REQUIRE(image_init(&im, 2, 2, 1) == 0);
    im.px[0] = 1; im.px[1] = 2; im.px[2] = 3; im.px[3] = 4;
    CHECK(image_checksum(&im) == 1 * 1 + 2 * 2 + 3 * 3 + 4 * 4);
    image_free(&im);
}
static void t_checksum_large(void) {
    image im;
    REQUIRE(image_init(&im, 300, 300, 3) == 0);
    memset(im.px, 255, 270000);
    uint32_t want = 0;
    for (size_t i = 0; i < 270000; i++) want += 255u * (uint32_t)(i % 251 + 1);
    CHECK(image_checksum(&im) == want);
    image_free(&im);
}

int main(void) {
    static const struct test_case T[] = {
        TEST(t_init_free), TEST(t_init_invalid), TEST(t_init_overflow), TEST(t_crop), TEST(t_crop_out_of_bounds),
        TEST(t_crop_wraparound), TEST(t_load), TEST(t_load_malformed), TEST(t_load_truncated_heap),
        TEST(t_load_size_overflow), TEST(t_load_high_bytes), TEST(t_checksum), TEST(t_checksum_large)};
    RUN(T);
}
