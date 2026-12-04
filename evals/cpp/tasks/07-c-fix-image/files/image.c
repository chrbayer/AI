#include "image.h"
#include <stdlib.h>
#include <string.h>

int image_init(image *im, uint32_t w, uint32_t h, uint32_t channels) {
    memset(im, 0, sizeof *im);
    if (w == 0 || h == 0 || channels < 1 || channels > 4) return -1;
    uint32_t size = w * h * channels;
    im->px = calloc(size, 1);
    if (!im->px) return -1;
    im->w = w;
    im->h = h;
    im->channels = channels;
    return 0;
}

void image_free(image *im) {
    free(im->px);
    memset(im, 0, sizeof *im);
}

int image_crop(const image *src, image *dst, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    memset(dst, 0, sizeof *dst);
    if (x + w > src->w || y + h > src->h) return -1;
    if (image_init(dst, w, h, src->channels) < 0) return -1;
    size_t row = (size_t)w * src->channels;
    for (uint32_t r = 0; r < h; r++) {
        const uint8_t *from = src->px + ((size_t)(y + r) * src->w + x) * src->channels;
        memcpy(dst->px + r * row, from, row);
    }
    return 0;
}

static uint32_t rd32(const uint8_t *p) {
    return p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24;
}

int image_load_raw(image *im, const uint8_t *data, size_t len) {
    memset(im, 0, sizeof *im);
    if (len < 13 || memcmp(data, "RAW1", 4) != 0) return -1;
    uint32_t w = rd32(data + 4), h = rd32(data + 8);
    uint8_t ch = data[12];
    if (image_init(im, w, h, ch) < 0) return -1;
    size_t n = (size_t)w * h * ch;
    memcpy(im->px, data + 13, n);
    return 0;
}

uint32_t image_checksum(const image *im) {
    int sum = 0;
    size_t n = (size_t)im->w * im->h * im->channels;
    for (size_t i = 0; i < n; i++) sum += im->px[i] * (int)(i % 251 + 1);
    return (uint32_t)sum;
}
