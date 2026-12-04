#include "arena.h"
#include <stdint.h>
#include <stdlib.h>

typedef struct chunk {
    struct chunk *prev;
    size_t cap, used;
    unsigned char *data;
} chunk;

struct arena {
    chunk *cur;
    size_t chunk_size;
    size_t live;
};

arena *arena_create(size_t chunk_size) {
    arena *a = calloc(1, sizeof *a);
    if (!a) return NULL;
    a->chunk_size = chunk_size ? chunk_size : 65536;
    return a;
}

static void free_until(arena *a, chunk *keep) {
    while (a->cur && a->cur != keep) {
        chunk *p = a->cur->prev;
        free(a->cur);
        a->cur = p;
    }
}

void arena_destroy(arena *a) {
    if (!a) return;
    free_until(a, NULL);
    free(a);
}

static chunk *new_chunk(size_t cap) {
    if (cap > SIZE_MAX - sizeof(chunk)) return NULL;
    chunk *c = malloc(sizeof(chunk) + cap);
    if (!c) return NULL;
    c->cap = cap;
    c->used = 0;
    c->data = (unsigned char *)(c + 1);
    return c;
}

void *arena_alloc(arena *a, size_t size, size_t align) {
    if (!a || size == 0 || align == 0 || (align & (align - 1)) || align > 4096) return NULL;
    if (size > SIZE_MAX - align) return NULL;
    chunk *c = a->cur;
    if (c) {
        uintptr_t base = (uintptr_t)c->data + c->used;
        size_t pad = (size_t)(-base & (align - 1));
        if (pad <= c->cap - c->used && size <= c->cap - c->used - pad) {
            void *p = c->data + c->used + pad;
            c->used += pad + size;
            a->live += size;
            return p;
        }
    }
    size_t need = size + align;
    size_t cap = need > a->chunk_size ? need : a->chunk_size;
    chunk *n = new_chunk(cap);
    if (!n) return NULL;
    n->prev = c;
    a->cur = n;
    uintptr_t base = (uintptr_t)n->data;
    size_t pad = (size_t)(-base & (align - 1));
    n->used = pad + size;
    a->live += size;
    return n->data + pad;
}

arena_mark arena_save(const arena *a) {
    arena_mark m = { a->cur, a->cur ? a->cur->used : 0, a->live };
    return m;
}

void arena_restore(arena *a, arena_mark m) {
    free_until(a, (chunk *)m.p);
    if (a->cur) a->cur->used = m.n;
    a->live = m.live;
}

void arena_reset(arena *a) {
    free_until(a, NULL);
    a->live = 0;
}

size_t arena_bytes_used(const arena *a) { return a->live; }
