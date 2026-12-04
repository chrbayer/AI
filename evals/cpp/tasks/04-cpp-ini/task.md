Implement `parse_ini` from `ini.hpp` (below) in `ini.cpp`, C++17, standard library only.
Output only `ini.cpp`.

The format, line by line (lines end in `\n`; a `\r` right before it is dropped; the last
line need not end in `\n`):
1. "Whitespace" means space and tab only. Blank lines, and lines whose first non-whitespace
   character is `;` or `#`, are ignored.
2. `[name]` opens a section. The name is trimmed and must not be empty; after `]` only
   whitespace or a comment (`;` or `#` to the end of the line) may follow. A section may be
   opened more than once; its keys merge. Keys before any section belong to section `""`.
   Every opened section appears in the result, even without keys; section `""` appears only
   if it has keys.
3. `key = value` sets a key (split at the first `=`). The key is trimmed and must not be
   empty. A key may appear only once per section — a duplicate is an error, also when
   the section was reopened.
4. The value is trimmed. If it then starts with `"`, it is a quoted string: it ends at the
   next unescaped `"`, and inside it `\"`, `\\`, `\n`, `\t` are the only escapes (any other
   backslash sequence is an error). After the closing quote only whitespace or a comment may
   follow. An unterminated quote is an error.
5. An unquoted value ends at an inline comment, which starts at a `;` or `#` that is
   preceded by whitespace; the value is trimmed again after removing it. A `;` or `#` not
   preceded by whitespace is part of the value (`a=b;c` gives `b;c`). Empty values are fine.
6. Any other non-ignored line (no `=` and not a section header, or a `[` line without `]`)
   is an error.
7. Names and values are case-sensitive and kept byte for byte (UTF-8 passes through).
