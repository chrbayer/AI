Write the header-only C++20 class template `SpscRing<T>` in `spsc_ring.hpp`: a bounded,
lock-free single-producer/single-consumer queue. One thread calls only the push functions,
another thread only `try_pop`; `capacity()`, `size_approx()` and `empty()` may be called
from either.

```cpp
template <class T>
class SpscRing {
public:
    explicit SpscRing(std::size_t min_capacity); // capacity() = smallest power of two >= max(min_capacity, 1)
    ~SpscRing();                                  // destroys the elements still queued
    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;

    std::size_t capacity() const noexcept;        // exactly this many elements fit
    bool try_push(const T& v);                    // false when full
    bool try_push(T&& v);
    template <class... Args> bool try_emplace(Args&&... args);
    std::optional<T> try_pop();                   // std::nullopt when empty
    std::size_t size_approx() const noexcept;
    bool empty() const noexcept;
};
```

Requirements:
- No locks of any kind (no mutex, no condition variable); use `std::atomic` with the
  weakest memory orders that are correct.
- `T` need not be default-constructible or copyable (move-only types must work); construct
  elements in place only when pushed and destroy them when popped — no default-constructed
  placeholder objects.
- Every element pushed is popped exactly once, in FIFO order; no leaks, no double destruction.
- Avoid false sharing between the producer's and the consumer's hot data.
