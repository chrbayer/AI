Below are parts of the Lua 5.4.7 sources. Add two functions to Lua's string library in
`lstrlib.c`, so that they are available as `string.split`/`string.strip` and, like the
other string functions, as methods (`s:split(",")`):

`string.split(s, sep [, maxsplit])`
- Splits `s` at every occurrence of `sep` and returns a new sequence (table) of the pieces,
  in order. `sep` is a plain string, not a pattern; matching runs left to right without
  overlaps. Empty pieces are kept: `("a,,b"):split(",")` gives `{"a", "", "b"}`, and
  `(""):split(",")` gives `{""}`.
- With `maxsplit` (an integer >= 0), at most `maxsplit` splits are made and the rest of the
  string is the last piece; `maxsplit` 0 gives `{s}`. `nil` means no limit.
- Errors (raised the way the other string functions raise argument errors): `sep` empty;
  `maxsplit` negative or not an integer. `s` and `sep` accept numbers like the other
  string functions do.
- Strings may contain any bytes, including `"\0"`.

`string.strip(s [, chars])`
- Returns `s` without its leading and trailing bytes that occur in `chars`; `chars` is a set
  of bytes (any bytes, including `"\0"`), default `" \t\n\v\f\r"`. With `chars == ""`
  it returns `s` unchanged.

Give your changes as SEARCH/REPLACE edit blocks for `lstrlib.c`.
