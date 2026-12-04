#pragma once
#include <atomic>
#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <utility>

template <class T>
class SpscRing {
public:
    explicit SpscRing(std::size_t min_capacity)
        : cap_(round_up(min_capacity)), mask_(cap_ - 1),
          slots_(static_cast<Slot*>(::operator new(sizeof(Slot) * cap_, std::align_val_t{alignof(Slot)}))) {}

    ~SpscRing() {
        std::size_t h = head_.load(std::memory_order_relaxed), t = tail_.load(std::memory_order_relaxed);
        for (; h != t; ++h) std::destroy_at(ptr(h));
        ::operator delete(slots_, std::align_val_t{alignof(Slot)});
    }
    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;

    std::size_t capacity() const noexcept { return cap_; }
    bool try_push(const T& v) { return try_emplace(v); }
    bool try_push(T&& v) { return try_emplace(std::move(v)); }

    template <class... Args>
    bool try_emplace(Args&&... args) {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (t - head_cache_ == cap_) {
            head_cache_ = head_.load(std::memory_order_acquire);
            if (t - head_cache_ == cap_) return false;
        }
        ::new (static_cast<void*>(ptr(t))) T(std::forward<Args>(args)...);
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    std::optional<T> try_pop() {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_cache_) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (h == tail_cache_) return std::nullopt;
        }
        T* p = ptr(h);
        std::optional<T> v(std::move(*p));
        std::destroy_at(p);
        head_.store(h + 1, std::memory_order_release);
        return v;
    }

    std::size_t size_approx() const noexcept {
        std::size_t h = head_.load(std::memory_order_acquire), t = tail_.load(std::memory_order_acquire);
        return t >= h ? t - h : 0;
    }
    bool empty() const noexcept { return size_approx() == 0; }

private:
    struct Slot { alignas(T) unsigned char b[sizeof(T)]; };
    static std::size_t round_up(std::size_t n) {
        std::size_t c = 1;
        while (c < n) c <<= 1;
        return c;
    }
    T* ptr(std::size_t i) noexcept { return std::launder(reinterpret_cast<T*>(slots_[i & mask_].b)); }

    const std::size_t cap_, mask_;
    Slot* const slots_;
    alignas(64) std::atomic<std::size_t> tail_{0};
    std::size_t head_cache_ = 0;          // producer's view of head
    alignas(64) std::atomic<std::size_t> head_{0};
    std::size_t tail_cache_ = 0;          // consumer's view of tail
    char pad_[64 - sizeof(std::size_t)]{};
};
