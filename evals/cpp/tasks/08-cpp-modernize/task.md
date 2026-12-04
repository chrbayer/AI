Modernize this legacy class to idiomatic C++20. It also has latent bugs (copying a
`Document` is broken, among others) that the rewrite must not keep.

Requirements:
- Keep the public interface of `Document` exactly (same member function names, parameter
  and return types), plus these guarantees:
  - copy construction and copy assignment make independent deep copies;
  - move construction and move assignment are cheap and `noexcept`; a moved-from
    `Document` is empty (`size() == 0`, `title()` returns `""`) and still usable;
  - self-assignment (copy and move) leaves the document unchanged;
  - the `const char*` returned by `title()` and `paragraph(i)` stays valid until that
    document is next modified or destroyed;
  - `paragraph(i)` with `i >= size()` returns `nullptr`; `remove(i)` with `i >= size()`
    returns `false` and changes nothing.
- No manual memory management: no `new`, `delete`, `malloc`, `free`, and no C string
  functions such as `strcpy`/`strcat`; use standard containers and `std::string`.
- Output the complete `document.hpp` and `document.cpp`.
