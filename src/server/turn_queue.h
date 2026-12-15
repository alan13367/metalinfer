#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>

/// Hands out exclusive turns in order of arrival.
class TurnQueue {
public:
    /// Waits for a turn. `alive` is polled about every two seconds meanwhile;
    /// when it returns false the place in the queue is given up, and so is the
    /// wait. After true, call release() when done.
    bool acquire(const std::function<bool()>& alive) {
        std::unique_lock<std::mutex> lock(mutex);
        const int me = tickets++;
        waiting.push_back(me);
        while (waiting.front() != me) {
            if (changed.wait_for(lock, std::chrono::seconds(2)) == std::cv_status::no_timeout) continue;
            lock.unlock();
            const bool ok = alive();
            lock.lock();
            if (ok) continue;
            waiting.erase(std::find(waiting.begin(), waiting.end(), me));
            changed.notify_all();
            return false;
        }
        return true;
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        waiting.pop_front();
        changed.notify_all();
    }

private:
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<int> waiting;   // the front one has the turn
    int tickets = 0;
};
