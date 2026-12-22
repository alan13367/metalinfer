#pragma once
#include "base/common.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

struct SharedStep;

/// Lets several requests share the model by taking turns. The one that had it for
/// the shortest time so far goes next, so a short request does not have to wait for
/// a long one to end. While it reads its prompt, whoever has the turn asks due() now
/// and then and calls pass(). Those that write their replies hand in their steps
/// with share(), and one of them runs a pass for all.
class TurnQueue {
public:
    /// Whether a request may begin next to the ones under way.
    enum class Entry {
        kNow,
        kLater,   // better not yet
        kFull,    // no room, and none for those that came after it either
    };
    /// One request, from enter() to leave().
    struct Place {
        /// Only called while nobody uses the model, or by the one who does.
        std::function<Entry()> entry;

    private:
        friend TurnQueue;
        double used = 0, since = 0;   // seconds with the model; when this turn began
        bool begun = false, invited = false;
        bool writing = false;         // takes part in the shared passes
        SharedStep* step = nullptr;   // handed in, and not run yet
        bool fresh = false;           // it has run, and its results still have to be read
    };

    explicit TurnQueue(double slice = 0.5) : slice(slice) {}

    /// Waits for the first turn. `alive` is polled about every two seconds meanwhile;
    /// when it returns false the place is given up, and so is the wait. After true,
    /// call leave() when done.
    bool enter(Place& p, const std::function<bool()>& alive) {
        std::unique_lock<std::mutex> lock(mutex);
        p.used = beginning();
        places.push_back(&p);
        if (!turn) next();
        if (!wait(lock, p, alive, true)) {
            if (turn == &p) turn = nullptr;   // it came in the meantime
            remove(p);
            return false;
        }
        p.begun = true;
        return true;
    }
    /// Takes the turn if there is no request at all.
    bool enterAlone(Place& p) {
        std::lock_guard<std::mutex> lock(mutex);
        if (places.size()) return false;
        places.push_back(&p);
        turn = &p;
        p.begun = true;
        p.since = nowSec();
        return true;
    }
    /// Whether another request should have the turn that p has.
    bool due(const Place& p) {
        std::lock_guard<std::mutex> lock(mutex);
        const double now = nowSec();
        if (places.size() < 2 || now - p.since < slice) return false;
        const Place* other = best(&p);
        return other && (!other->begun || other->used + slice <= p.used + now - p.since);
    }
    /// Gives the turn away and waits for the next one, also when `alive` returned
    /// false in between. It returns false then.
    bool pass(Place& p, const std::function<bool()>& alive) {
        std::unique_lock<std::mutex> lock(mutex);
        count(p);
        next();
        return wait(lock, p, alive, false);
    }
    /// How many requests write their replies, with p, and which of them p is.
    struct Writers { int count, index; };
    Writers writers(Place& p) {
        std::lock_guard<std::mutex> lock(mutex);
        p.writing = true;
        Writers w{0, 0};
        for (const Place* x : places) {
            if (x == &p) w.index = w.count;
            w.count += x->writing;
        }
        return w;
    }
    /// Hands in a step and returns with the turn once it has run. That is when all
    /// that write have handed in theirs: then `run` gets them, on the thread of one of
    /// them. It must not throw. The results stay until everyone has read them, which
    /// ends with the next call of share() or leave(). False as in pass().
    bool share(Place& p, SharedStep& step, const std::function<void(const std::vector<SharedStep*>&)>& run, const std::function<bool()>& alive) {
        std::unique_lock<std::mutex> lock(mutex);
        count(p);
        p.fresh = false;
        p.step = &step;
        next();
        bool ok = wait(lock, p, alive, false);
        if (!p.step) return ok;
        std::vector<Place*> all;
        std::vector<SharedStep*> steps;
        for (Place* x : places) if (x->step) { all.push_back(x); steps.push_back(x->step); }
        lock.unlock();
        const double t0 = nowSec();
        run(steps);
        lock.lock();
        p.since = nowSec();
        for (Place* x : all) {
            x->used += (p.since - t0) / (double)all.size();
            x->step = nullptr;
            x->fresh = true;
        }
        return ok;
    }
    void leave(Place& p) {
        std::lock_guard<std::mutex> lock(mutex);
        turn = nullptr;
        remove(p);
    }

private:
    const double slice;   // shortest turn, in seconds
    std::mutex mutex;     // of the rest, and of all places
    std::condition_variable changed;
    std::vector<Place*> places;   // in order of arrival
    Place* turn = nullptr;

    /// Adds the turn that p has to its time.
    static void count(Place& p) {
        const double now = nowSec();
        p.used += now - std::exchange(p.since, now);
    }
    /// The time that a new request starts with: a slice less than the least that one
    /// under way has had. So it goes next, but does not catch up on more.
    double beginning() const {
        double least = -1;
        for (const Place* p : places) {
            if (!p->begun) continue;
            const double t = p->used + (p == turn ? nowSec() - p->since : 0);
            if (least < 0 || t < least) least = t;
        }
        return std::max(least - slice, 0.0);
    }
    /// Who should be next, apart from `except`.
    Place* best(const Place* except) {
        Place *found = nullptr, *first = nullptr;
        bool full = false, any = false, missing = false;
        for (Place* p : places) {
            // What they have to read would be gone after anything else.
            if (p->fresh && p != except) return p;
            missing |= p->writing && !p->step;
        }
        for (Place* p : places) {
            any |= p->begun;
            if (p == except || (p->step && missing)) continue;
            if (!first) first = p;
            if (!p->begun) {
                const Entry e = full ? Entry::kFull : p->entry ? p->entry() : Entry::kNow;
                full |= e == Entry::kFull;
                if (e != Entry::kNow) continue;
                // It must not catch up on the time it waited for its entry.
                if (!std::exchange(p->invited, true)) p->used = std::max(p->used, beginning());
            }
            if (!found || p->used < found->used) found = p;
        }
        return found || any ? found : first;   // nothing is under way that could change the answer
    }
    void next() {
        turn = best(nullptr);
        if (turn) turn->since = nowSec();
        changed.notify_all();
    }
    void remove(Place& p) {
        places.erase(std::find(places.begin(), places.end(), &p));
        if (!turn) next();
    }
    /// Until p has the turn, or with `leave` until alive() returns false.
    bool wait(std::unique_lock<std::mutex>& lock, Place& p, const std::function<bool()>& alive, bool leave) {
        bool ok = true;
        while (turn != &p) {
            // Two seconds in all, not since the last change: shared passes bring many a second.
            if (changed.wait_for(lock, std::chrono::seconds(2), [&] { return turn == &p; }) || !ok) continue;
            lock.unlock();
            ok = alive();
            lock.lock();
            if (!ok && leave) return false;
        }
        return ok;
    }
};
