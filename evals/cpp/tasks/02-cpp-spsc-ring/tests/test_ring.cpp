#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "check.h"
#include "spsc_ring.hpp"

namespace {
struct Counted {
    static inline std::atomic<int> alive{0};
    int v;
    explicit Counted(int x) : v(x) { ++alive; }
    Counted(const Counted& o) : v(o.v) { ++alive; }
    Counted(Counted&& o) noexcept : v(o.v) { ++alive; }
    Counted& operator=(const Counted&) = default;
    Counted& operator=(Counted&&) = default;
    ~Counted() { --alive; }
};
struct NoDefault {
    explicit NoDefault(int a, int b) : s(a + b) {}
    int s;
};
}

static void t_capacity(void) {
    CHECK(SpscRing<int>(0).capacity() == 1);
    CHECK(SpscRing<int>(1).capacity() == 1);
    CHECK(SpscRing<int>(5).capacity() == 8);
    CHECK(SpscRing<int>(8).capacity() == 8);
    CHECK(SpscRing<int>(1000).capacity() == 1024);
}
static void t_fifo_and_full(void) {
    SpscRing<int> r(4);
    CHECK(r.empty());
    for (int i = 0; i < 4; i++) CHECK(r.try_push(i));
    CHECK(!r.try_push(99));
    CHECK(r.size_approx() == 4);
    for (int i = 0; i < 4; i++) { auto v = r.try_pop(); CHECK(v && *v == i); }
    CHECK(!r.try_pop());
    CHECK(r.empty());
}
static void t_wraparound(void) {
    SpscRing<int> r(4);
    int next_in = 0, next_out = 0;
    for (int round = 0; round < 1000; round++) {
        for (int k = 0; k < 3; k++) CHECK(r.try_push(next_in++));
        for (int k = 0; k < 3; k++) { auto v = r.try_pop(); CHECK(v && *v == next_out++); }
    }
    CHECK(r.empty());
}
static void t_move_only(void) {
    SpscRing<std::unique_ptr<int>> r(2);
    CHECK(r.try_push(std::make_unique<int>(7)));
    CHECK(r.try_emplace(new int(8)));
    auto a = r.try_pop(), b = r.try_pop();
    CHECK(a && **a == 7 && b && **b == 8);
}
static void t_no_default_ctor(void) {
    SpscRing<NoDefault> r(3);
    CHECK(r.try_emplace(1, 2));
    auto v = r.try_pop();
    CHECK(v && v->s == 3);
}
static void t_lifetimes(void) {
    Counted::alive.store(0);
    {
        SpscRing<Counted> r(16);
        CHECK(Counted::alive == 0);   // no placeholder objects
        for (int i = 0; i < 10; i++) CHECK(r.try_emplace(i));
        CHECK(Counted::alive == 10);
        for (int i = 0; i < 4; i++) { auto v = r.try_pop(); CHECK(v && v->v == i); }
        CHECK(Counted::alive == 6);
        Counted c(42);
        CHECK(r.try_push(c));
        CHECK(Counted::alive == 8);
    }
    CHECK(Counted::alive == 0);       // the destructor destroyed the rest
}
static void t_strings(void) {
    SpscRing<std::string> r(8);
    std::string long_s(1000, 'x');
    CHECK(r.try_push(long_s));
    CHECK(r.try_push(std::string("short")));
    CHECK(*r.try_pop() == long_s);
    CHECK(*r.try_pop() == "short");
}
static void t_threads(void) {
    constexpr int N = 400000;
    SpscRing<int> r(64);
    std::thread prod([&] { for (int i = 0; i < N; ) if (r.try_push(i)) i++; else std::this_thread::yield(); });
    long long sum = 0;
    int expect = 0;
    bool order_ok = true;
    while (expect < N) {
        if (auto v = r.try_pop()) { order_ok &= (*v == expect); sum += *v; expect++; }
        else std::this_thread::yield();
    }
    prod.join();
    CHECK(order_ok);
    CHECK(sum == (long long)N * (N - 1) / 2);
    CHECK(r.empty());
}
static void t_threads_objects(void) {
    constexpr int N = 100000;
    Counted::alive.store(0);
    {
        SpscRing<std::unique_ptr<Counted>> r(8);
        std::thread prod([&] { for (int i = 0; i < N; ) if (r.try_push(std::make_unique<Counted>(i))) i++; });
        int got = 0;
        bool ok = true;
        while (got < N) if (auto v = r.try_pop()) { ok &= ((*v)->v == got); got++; }
        prod.join();
        CHECK(ok);
    }
    CHECK(Counted::alive == 0);
}

int main() {
    static const struct test_case T[] = {
        TEST(t_capacity), TEST(t_fifo_and_full), TEST(t_wraparound), TEST(t_move_only),
        TEST(t_no_default_ctor), TEST(t_lifetimes), TEST(t_strings), TEST(t_threads), TEST(t_threads_objects)};
    RUN(T);
}
