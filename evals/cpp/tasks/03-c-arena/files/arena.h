#ifndef ARENA_H
#define ARENA_H
#include <stddef.h>

/* A region allocator: memory comes from chunks obtained with malloc and is
 * given back all at once (reset/destroy) or back to a saved mark (restore). */
typedef struct arena arena;

/* chunk_size: size of the regular chunks; 0 means 64 KiB. NULL when out of memory. */
arena *arena_create(size_t chunk_size);
void arena_destroy(arena *a);            /* frees every chunk; a may be NULL */

/* size bytes aligned to align (a power of two, at most 4096). Returns NULL for
 * size 0, an invalid align, when out of memory, or when size + alignment would
 * overflow. A request larger than the regular chunk size gets a chunk of its own.
 * Memory is uninitialized; live allocations never overlap. */
void *arena_alloc(arena *a, size_t size, size_t align);

/* An opaque position; the fields are for the implementation's use. */
typedef struct { void *p; size_t n, live; } arena_mark;
arena_mark arena_save(const arena *a);
/* Releases everything allocated after the mark was taken; later allocations
 * may reuse that memory. Chunks obtained after the mark may be kept or freed,
 * but not leaked. Marks taken after this mark become invalid. */
void arena_restore(arena *a, arena_mark m);
void arena_reset(arena *a);              /* same as restoring to a mark taken right after create */

/* Sum of the sizes passed to arena_alloc for the allocations still live
 * (padding not counted). */
size_t arena_bytes_used(const arena *a);

#endif
