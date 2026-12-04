#include "hashmap.h"
#include <stdlib.h>
#include <string.h>

typedef struct node {
    char *key;
    int value;
    struct node *next;
} node;

struct hashmap {
    node **buckets;
    size_t cap;
    size_t size;
};

static size_t hash(const char *s) {
    size_t h = 1469598103934665603u;
    while (*s) {
        h ^= (unsigned char)*s++;
        h *= 1099511628211u;
    }
    return h;
}

hashmap *hm_create(void) {
    hashmap *m = malloc(sizeof *m);
    if (!m) return NULL;
    m->cap = 8;
    m->size = 0;
    m->buckets = calloc(m->cap, sizeof *m->buckets);
    if (!m->buckets) {
        free(m);
        return NULL;
    }
    return m;
}

void hm_destroy(hashmap *m) {
    if (!m) return;
    for (size_t i = 0; i < m->cap; i++) {
        node *n = m->buckets[i];
        while (n) {
            node *next = n->next;
            free(n->key);
            free(n);
            n = next;
        }
    }
    free(m->buckets);
    free(m);
}

static int grow(hashmap *m) {
    size_t ncap = m->cap * 2;
    node **nb = calloc(ncap, sizeof *nb);
    if (!nb) return -1;
    for (size_t i = 0; i < m->cap; i++) {
        node *n = m->buckets[i];
        while (n) {
            node *next = n->next;
            size_t j = hash(n->key) & (ncap - 1);
            n->next = nb[j];
            nb[j] = n;
            n = next;
        }
    }
    free(m->buckets);
    m->buckets = nb;
    m->cap = ncap;
    return 0;
}

int hm_put(hashmap *m, const char *key, int value) {
    size_t i = hash(key) & (m->cap - 1);
    for (node *n = m->buckets[i]; n; n = n->next) {
        if (strcmp(n->key, key) == 0) {
            n->value = value;
            return 0;
        }
    }
    if ((m->size + 1) * 4 > m->cap * 3) {
        if (grow(m) < 0) return -1;
        i = hash(key) & (m->cap - 1);
    }
    node *n = malloc(sizeof *n);
    if (!n) return -1;
    n->key = malloc(strlen(key) + 1);
    if (!n->key) {
        free(n);
        return -1;
    }
    strcpy(n->key, key);
    n->value = value;
    n->next = m->buckets[i];
    m->buckets[i] = n;
    m->size++;
    return 1;
}

int hm_get(const hashmap *m, const char *key, int *out) {
    size_t i = hash(key) % m->cap;
    for (node *n = m->buckets[i]; n; n = n->next) {
        if (strcmp(n->key, key) == 0) {
            if (out) *out = n->value;
            return 1;
        }
    }
    return 0;
}

int hm_remove(hashmap *m, const char *key) {
    size_t i = hash(key) & (m->cap - 1);
    node *prev = NULL;
    for (node *n = m->buckets[i]; n; n = n->next) {
        if (strcmp(n->key, key) == 0) {
            if (prev) prev->next = n->next;
            else m->buckets[i] = n->next;
            free(n->key);
            free(n);
            m->size--;
            return 1;
        }
        prev = n;
    }
    return 0;
}

size_t hm_size(const hashmap *m) { return m->size; }

void hm_foreach(const hashmap *m, int (*fn)(const char *key, int value, void *ctx), void *ctx) {
    for (size_t i = 0; i < m->cap; i++) {
        for (node *n = m->buckets[i]; n; n = n->next) {
            if (fn(n->key, n->value, ctx)) return;
        }
    }
}
