#ifndef IMAGE_H
#define IMAGE_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t w, h, channels;   /* channels 1..4 */
    uint8_t *px;               /* w * h * channels bytes, row-major, rows without padding */
} image;

/* Allocates a zeroed image. Returns 0, or -1 for w == 0, h == 0, channels outside
 * 1..4, a size that does not fit in memory (size_t), or out of memory; *im is then
 * set to all zeroes. */
int image_init(image *im, uint32_t w, uint32_t h, uint32_t channels);
void image_free(image *im);   /* frees px and zeroes *im; safe on a zeroed image */

/* Copies the w x h rectangle at (x, y) of src into a new image *dst.
 * Returns -1 (and leaves *dst zeroed) when the rectangle is empty or not entirely inside src. */
int image_crop(const image *src, image *dst, uint32_t x, uint32_t y, uint32_t w, uint32_t h);

/* Parses data[0..len): "RAW1", then w, h as little-endian uint32, then one byte
 * channels, then exactly w*h*channels pixel bytes (trailing bytes are an error).
 * Returns 0, or -1 for any malformed input (*im zeroed). */
int image_load_raw(image *im, const uint8_t *data, size_t len);

/* Sum over all pixel bytes b at index i (0-based) of b * (i % 251 + 1),
 * computed modulo 2^32. */
uint32_t image_checksum(const image *im);

#endif
