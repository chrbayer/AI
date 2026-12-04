`image.c` handles images that arrive from untrusted files. A fuzzer found crashes and
undefined behaviour in it. Make it robust: every function must behave as documented in
`image.h` for every possible input, without undefined behaviour, out-of-bounds access or
leaks. Keep the API. Output the complete fixed `image.c`.
