#pragma once
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// A fixed-size thread pool.
// - submit() may be called from any thread, including from inside a task.
// - wait_idle() blocks until the queue is empty and no task is running.
// - A task that throws does not take its worker down; the exception is counted.
// - The destructor runs every task already submitted, then joins the workers.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void submit(std::function<void()> task);
    void wait_idle();
    std::size_t failed_count() const;   // tasks that threw so far

private:
    void worker();

    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> queue_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::size_t pending_ = 0;     // queued + running
    std::size_t failed_ = 0;
    bool stop_ = false;
};
