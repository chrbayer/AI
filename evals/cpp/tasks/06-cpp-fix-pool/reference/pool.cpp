#include "pool.hpp"

ThreadPool::ThreadPool(std::size_t threads) {
    for (std::size_t i = 0; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::submit(std::function<void()> task) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++pending_;
        queue_.push_back(std::move(task));
    }
    cv_.notify_one();
}

void ThreadPool::wait_idle() {
    std::unique_lock<std::mutex> lock(mu_);
    idle_cv_.wait(lock, [this] { return pending_ == 0; });
}

std::size_t ThreadPool::failed_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return failed_;
}

void ThreadPool::worker() {
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;   // stop_ and nothing left to run
            task = std::move(queue_.front());
            queue_.pop_front();
        }
        bool threw = false;
        try {
            task();
        } catch (...) {
            threw = true;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (threw) ++failed_;
        if (--pending_ == 0) idle_cv_.notify_all();
    }
}
