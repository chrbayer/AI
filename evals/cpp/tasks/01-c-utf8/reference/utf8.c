#include "utf8.h"

long utf8_decode(const unsigned char *s, size_t n, uint32_t *out, size_t cap, size_t *err_off) {
    size_t i = 0, count = 0;
    while (i < n) {
        unsigned char b = s[i];
        uint32_t cp, min;
        size_t len;
        if (b < 0x80) { cp = b; len = 1; min = 0; }
        else if (b >= 0xC2 && b <= 0xDF) { cp = b & 0x1F; len = 2; min = 0x80; }
        else if (b >= 0xE0 && b <= 0xEF) { cp = b & 0x0F; len = 3; min = 0x800; }
        else if (b >= 0xF0 && b <= 0xF4) { cp = b & 0x07; len = 4; min = 0x10000; }
        else goto invalid;
        if (len > n - i) goto invalid;
        for (size_t k = 1; k < len; k++) {
            if ((s[i + k] & 0xC0) != 0x80) goto invalid;
            cp = (cp << 6) | (s[i + k] & 0x3F);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) goto invalid;
        if (out) {
            if (count >= cap) return UTF8_ETOOBIG;
            out[count] = cp;
        }
        count++;
        i += len;
        continue;
    invalid:
        if (err_off) *err_off = i;
        return UTF8_EINVAL;
    }
    return (long)count;
}

size_t utf8_encode(uint32_t cp, unsigned char buf[4]) {
    if (cp < 0x80) { buf[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800) {
        buf[0] = (unsigned char)(0xC0 | (cp >> 6));
        buf[1] = (unsigned char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp >= 0xD800 && cp <= 0xDFFF) return 0;
    if (cp < 0x10000) {
        buf[0] = (unsigned char)(0xE0 | (cp >> 12));
        buf[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = (unsigned char)(0x80 | (cp & 0x3F));
        return 3;
    }
    if (cp > 0x10FFFF) return 0;
    buf[0] = (unsigned char)(0xF0 | (cp >> 18));
    buf[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    buf[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
    buf[3] = (unsigned char)(0x80 | (cp & 0x3F));
    return 4;
}
