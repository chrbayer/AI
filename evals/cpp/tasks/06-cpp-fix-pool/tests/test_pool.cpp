#include <atomic>
#include <chrono>
#include <stdexcept>
#include "check.h"
#include "pool.hpp"

static void t_runs_all(void) {
    std::atomic<int> n{0};
    {
        ThreadPool p(4);
        for (int i = 0; i < 2000; i++) p.submit([&] { n.fetch_add(1, std::memory_order_relaxed); });
        p.wait_idle();
        CHECK(n.load() == 2000);
    }
    CHECK(n.load() == 2000);
}
static void t_wait_idle_many_times(void) {
    ThreadPool p(3);
    std::atomic<int> n{0};
    for (int round = 0; round < 300; round++) {
        for (int i = 0; i < 5; i++) p.submit([&] { n++; });
        p.wait_idle();
        CHECK(n.load() == (round + 1) * 5);
    }
}
static void t_wait_idle_when_idle(void) {
    ThreadPool p(2);
    p.wait_idle();   /* must return at once */
    p.submit([] {});
    p.wait_idle();
    p.wait_idle();
}
static void t_destructor_drains_queue(void) {
    std::atomic<int> n{0};
    {
        ThreadPool p(1);
        for (int i = 0; i < 500; i++)
            p.submit([&] { std::this_thread::sleep_for(std::chrono::microseconds(10)); n++; });
    }
    CHECK(n.load() == 500);
}
static void t_submit_from_task(void) {
    ThreadPool p(2);
    std::atomic<int> n{0};
    for (int i = 0; i < 100; i++)
        p.submit([&] { n++; p.submit([&] { n++; p.submit([&] { n++; }); }); });
    p.wait_idle();
    CHECK(n.load() == 300);
}
static void t_exceptions(void) {
    ThreadPool p(2);
    std::atomic<int> n{0};
    for (int i = 0; i < 50; i++) p.submit([] { throw std::runtime_error("boom"); });
    for (int i = 0; i < 50; i++) p.submit([&] { n++; });
    p.wait_idle();
    CHECK(p.failed_count() == 50);
    CHECK(n.load() == 50);
}
static void t_failed_count_while_running(void) {
    ThreadPool p(4);
    for (int i = 0; i < 400; i++) p.submit([i] { if (i % 4 == 0) throw 1; });
    std::size_t last = 0;
    bool monotonic = true;
    for (int k = 0; k < 2000; k++) { std::size_t f = p.failed_count(); monotonic &= f >= last; last = f; }
    p.wait_idle();
    CHECK(monotonic);
    CHECK(p.failed_count() == 100);
}
static void t_many_pools(void) {
    for (int i = 0; i < 200; i++) {
        ThreadPool p(3);
        std::atomic<int> n{0};
        p.submit([&] { n++; });
        p.wait_idle();
        CHECK(n.load() == 1);
    }
    for (int i = 0; i < 200; i++) { ThreadPool p(4); }   /* create and destroy idle */
}
static void t_concurrent_submitters(void) {
    ThreadPool p(4);
    std::atomic<int> n{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; t++)
        ts.emplace_back([&] { for (int i = 0; i < 500; i++) p.submit([&] { n++; }); });
    for (auto& t : ts) t.join();
    p.wait_idle();
    CHECK(n.load() == 2000);
}

int main() {
    static const struct test_case T[] = {
        TEST(t_runs_all), TEST(t_wait_idle_many_times), TEST(t_wait_idle_when_idle),
        TEST(t_destructor_drains_queue), TEST(t_submit_from_task), TEST(t_exceptions),
        TEST(t_failed_count_while_running), TEST(t_many_pools), TEST(t_concurrent_submitters)};
    RUN(T);
}
