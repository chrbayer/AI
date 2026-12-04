#ifndef UTF8_H
#define UTF8_H
#include <stddef.h>
#include <stdint.h>

/* Decode the UTF-8 bytes s[0..n).
 *
 * Returns the number of code points on success. If out is not NULL, the code
 * points are stored in out[0..]; when there are more than cap of them,
 * UTF8_ETOOBIG is returned (out[0..cap) may have been written).
 * If out is NULL, cap is ignored and the code points are only counted.
 *
 * On invalid input returns UTF8_EINVAL and, if err_off is not NULL, stores the
 * byte offset of the first byte of the first invalid sequence. Invalid are:
 * stray continuation bytes, truncated sequences (also at the end of the input),
 * overlong encodings, UTF-16 surrogates (U+D800..U+DFFF), values above
 * U+10FFFF, and the bytes 0xC0, 0xC1, 0xF5..0xFF.
 * A truncated sequence is reported at the offset of its lead byte.
 * err_off is left untouched on success and on UTF8_ETOOBIG.
 */
#define UTF8_EINVAL (-1)
#define UTF8_ETOOBIG (-2)
long utf8_decode(const unsigned char *s, size_t n, uint32_t *out, size_t cap, size_t *err_off);

/* Encode one code point into buf; returns its length (1..4), or 0 for a
 * surrogate or a value above U+10FFFF (buf is then left untouched). */
size_t utf8_encode(uint32_t cp, unsigned char buf[4]);

#endif
