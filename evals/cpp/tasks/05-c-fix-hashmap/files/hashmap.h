#ifndef HASHMAP_H
#define HASHMAP_H
#include <stddef.h>

typedef struct hashmap hashmap;

hashmap *hm_create(void);                    /* NULL when out of memory */
void hm_destroy(hashmap *m);                 /* m may be NULL */
/* Sets key to value (the key is copied). Returns 1 if the key was new, 0 if an
 * existing value was replaced, -1 when out of memory. */
int hm_put(hashmap *m, const char *key, int value);
/* Returns 1 and stores the value in *out (if out is not NULL) when found, else 0. */
int hm_get(const hashmap *m, const char *key, int *out);
int hm_remove(hashmap *m, const char *key);  /* 1 if removed, 0 if absent */
size_t hm_size(const hashmap *m);
/* Calls fn for every entry, in no particular order; stops early when fn returns nonzero. */
void hm_foreach(const hashmap *m, int (*fn)(const char *key, int value, void *ctx), void *ctx);

#endif
