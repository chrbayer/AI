`top_words` in `topwords.cpp` is correct but far too slow on large inputs (hundreds of
thousands of words). Make it as fast as you can on a single thread while keeping its exact
behaviour, as documented in `topwords.hpp`. Standard library only, no threads, no SIMD
intrinsics. Do not change `topwords.hpp`. Output the complete `topwords.cpp`.
