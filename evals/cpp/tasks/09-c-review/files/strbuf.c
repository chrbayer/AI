#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *data;
    size_t len;   /* bytes used, without the terminating NUL */
    size_t cap;   /* bytes allocated */
} strbuf;

int sb_init(strbuf *sb, size_t cap) {
    if (cap == 0) cap = 16;
    sb->data = malloc(cap);
    if (!sb->data) return -1;
    sb->data[0] = '\0';
    sb->len = 0;
    sb->cap = cap;
    return 0;
}

void sb_free(strbuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
}

static int sb_reserve(strbuf *sb, size_t extra) {
    if (sb->len + extra < sb->cap) return 0;
    size_t ncap = sb->cap * 2;
    while (ncap < sb->len + extra + 1) ncap *= 2;
    sb->data = realloc(sb->data, ncap);
    if (!sb->data) return -1;
    sb->cap = ncap;
    return 0;
}

int sb_append(strbuf *sb, const char *s, size_t n) {
    if (sb_reserve(sb, n) < 0) return -1;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 0;
}

int sb_appendf(strbuf *sb, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap);
    if (n < 0) {
        va_end(ap);
        return -1;
    }
    if ((size_t)n >= sb->cap - sb->len) {
        if (sb_reserve(sb, (size_t)n) < 0) {
            va_end(ap);
            return -1;
        }
        vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap);
    }
    va_end(ap);
    sb->len += (size_t)n;
    return 0;
}

/* Removes leading and trailing whitespace in place. */
void sb_trim(strbuf *sb) {
    size_t start = 0;
    while (start < sb->len && isspace((unsigned char)sb->data[start])) start++;
    size_t end = sb->len - 1;
    while (end > start && isspace((unsigned char)sb->data[end])) end--;
    sb->len = end - start + 1;
    memmove(sb->data, sb->data + start, sb->len);
    sb->data[sb->len] = '\0';
}

/* Parses "key=value" into the caller's buffers; both are NUL-terminated.
 * Returns 0, or -1 if there is no '=' or a part does not fit. */
int parse_kv(const char *line, char *key, size_t key_size, char *val, size_t val_size) {
    const char *eq = strchr(line, '=');
    if (!eq) return -1;
    size_t klen = (size_t)(eq - line);
    if (klen > key_size) return -1;
    memcpy(key, line, klen);
    key[klen] = '\0';
    size_t vlen = strlen(eq + 1);
    if (vlen >= val_size) return -1;
    memcpy(val, eq + 1, vlen + 1);
    return 0;
}

/* Parses a decimal port number 1..65535. */
int parse_port(const char *s, unsigned short *out) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || errno) return -1;
    *out = (unsigned short)v;
    return 0;
}

/* Reads one line from f into sb (without the newline). Returns 1 on a line,
 * 0 at end of file, -1 on error. */
int sb_getline(strbuf *sb, FILE *f) {
    sb->len = 0;
    char c;
    while ((c = fgetc(f)) != EOF) {
        if (c == '\n') break;
        if (sb_append(sb, &c, 1) < 0) return -1;
    }
    if (c == EOF && sb->len == 0) return 0;
    sb->data[sb->len] = '\0';
    return 1;
}

/* Returns a newly allocated copy of the buffer's contents, upper-cased. */
char *sb_upper_dup(const strbuf *sb) {
    char *out = malloc(sb->len);
    if (!out) return NULL;
    for (size_t i = 0; i <= sb->len; i++) out[i] = (char)toupper((unsigned char)sb->data[i]);
    return out;
}

int load_config(const char *path, char *host, size_t host_size, unsigned short *port) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    strbuf line;
    if (sb_init(&line, 0) < 0) return -1;
    char key[32], val[256];
    int rc = 0;
    while (sb_getline(&line, f) > 0) {
        sb_trim(&line);
        if (line.len == 0 || line.data[0] == '#') continue;
        if (parse_kv(line.data, key, sizeof key, val, sizeof val) < 0) { rc = -1; break; }
        if (strcmp(key, "host") == 0) {
            snprintf(host, host_size, "%s", val);
        } else if (strcmp(key, "port") == 0) {
            if (parse_port(val, port) < 0) { rc = -1; break; }
        }
    }
    sb_free(&line);
    fclose(f);
    return rc;
}
