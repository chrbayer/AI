Below is cJSON 1.7.18 (`cJSON.h`, `cJSON.c`). Add this public function, declared in
`cJSON.h` right after `cJSON_GetErrorPtr` and implemented in `cJSON.c`:

```c
/* Line and column (both 1-based) of the position cJSON_GetErrorPtr points at, for the
 * most recent failed parse. Returns false (and leaves line/column untouched) if the most
 * recent parse succeeded, if it was given a NULL pointer, or if nothing was parsed yet.
 * Lines are counted by '\n'; the column counts bytes from the start of the line. */
CJSON_PUBLIC(cJSON_bool) cJSON_GetErrorLocation(size_t *line, size_t *column);
```

It must work for every parse entry point (`cJSON_Parse`, `cJSON_ParseWithOpts`,
`cJSON_ParseWithLength`, `cJSON_ParseWithLengthOpts`), give the same position as
`cJSON_GetErrorPtr`, accept NULL for either output pointer, and stay valid after the
caller has freed or overwritten the parsed text. It must never read input bytes beyond the
length the parse was given. Keep the existing behaviour of cJSON otherwise unchanged and
keep the code C89/C99-compatible in cJSON's style.

Give your changes to both files as SEARCH/REPLACE edit blocks.
