// g9-turn.h: what an engine needs to run several chats on one GPU from the HTTP threads themselves (GlimmerEngine --slots N,
// g9-server-glimmer.inc). No GPU, no model: tested on the CPU in tests/test_turn.cpp.
//
//   TurnLock    the GPU, one forward pass at a time. A ticket lock: turns are given in the order they were asked for, so a
//               thread that lets go and asks again goes behind every thread already waiting (std::mutex makes no such
//               promise: the thread that just unlocked usually wins, and one chat would starve the others).
//   SlotGate    which request has which slot. A request waits, first come first served, until a slot is idle, and leaves the
//               line when its client has gone (polled: the flag is set by another thread without a notify).
//   pick_slot   the idle slot a request takes (see there).
#pragma once
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace g9turn {

class TurnLock {
public:
    void lock() {
        std::unique_lock<std::mutex> lk(m_);
        const uint64_t t = next_++;
        cv_.wait(lk, [&] { return serving_ == t; });
    }
    void unlock() {
        { std::lock_guard<std::mutex> lk(m_); ++serving_; }
        cv_.notify_all();   // the waiters are a handful of requests: each looks whether it is its ticket
    }
    // threads holding or waiting for a turn
    int queued() { std::lock_guard<std::mutex> lk(m_); return (int) (next_ - serving_); }
private:
    std::mutex m_;
    std::condition_variable cv_;
    uint64_t next_ = 0, serving_ = 0;
};

// a slot as a request sees it: reuse = the tokens of its prompt the slot's state would really give it (its live state, else its
// longest checkpoint), held = the tokens the slot holds, used = when it last ran (0: never; larger: later)
struct SlotView { bool idle = false; size_t reuse = 0, held = 0; uint64_t used = 0; };

// The idle slot a request takes (-1: none is idle):
//   1. one whose chat it goes on with: it reuses at least keep_pct % of what the slot holds (and something). Of those the
//      longest reuse, then the least recently used.
//   2. else the least recently used idle slot (then the longer reuse, then the lower index): a new chat that shares little or
//      nothing with any slot does not take the slot of the chat that is being used, whose cache it would overwrite.
// keep_pct 0: always the longest reuse, then the least recently used (Engine::admit, InkSlots).
inline int pick_slot(const std::vector<SlotView> & v, int keep_pct) {
    int best = -1;
    for (int s = 0; s < (int) v.size(); ++s) {
        if (!v[s].idle || v[s].reuse == 0) continue;
        if (keep_pct > 0 && v[s].reuse * 100 < v[s].held * (size_t) keep_pct) continue;
        if (best < 0 || v[s].reuse > v[best].reuse || (v[s].reuse == v[best].reuse && v[s].used < v[best].used)) best = s;
    }
    if (best >= 0) return best;
    for (int s = 0; s < (int) v.size(); ++s) {
        if (!v[s].idle) continue;
        if (best < 0 || v[s].used < v[best].used || (v[s].used == v[best].used && v[s].reuse > v[best].reuse)) best = s;
    }
    return best;
}

class SlotGate {
public:
    explicit SlotGate(int n) : busy_((size_t) n, false), used_((size_t) n, 0) {}
    int n() const { return (int) busy_.size(); }
    // Wait in line for an idle slot and take it. pick(busy, used) runs under the gate's lock when this request is first in line
    // and a slot is idle: it returns an idle slot (an idle slot's own data may be read there: its last request has let go of
    // it), or -1 to wait on. gone(): the client has left; asked about every poll_ms while waiting. Returns the slot, -1 when gone.
    template <class Pick, class Gone>
    int acquire(Pick pick, Gone gone, int poll_ms = 50) {
        std::unique_lock<std::mutex> lk(m_);
        const uint64_t t = next_++;
        q_.push_back(t);
        for (;;) {
            if (q_.front() == t) {
                bool idle = false;
                for (bool b : busy_) idle = idle || !b;
                if (idle) {
                    int s = -1;
                    try { s = pick(const_cast<const std::vector<bool> &>(busy_), const_cast<const std::vector<uint64_t> &>(used_)); }
                    catch (...) { leave(t); lk.unlock(); cv_.notify_all(); throw; }   // not left standing in line
                    if (s >= 0 && s < n() && !busy_[(size_t) s]) {
                        busy_[(size_t) s] = true;
                        q_.pop_front();
                        lk.unlock();
                        cv_.notify_all();   // the next in line: another slot may be idle too
                        return s;
                    }
                }
            }
            if (gone()) {
                leave(t);
                lk.unlock();
                cv_.notify_all();   // it may have been first in line
                return -1;
            }
            cv_.wait_for(lk, std::chrono::milliseconds(poll_ms));
        }
    }
    // the slot is idle again, and the most recently used one
    void release(int s) {
        { std::lock_guard<std::mutex> lk(m_); busy_[(size_t) s] = false; used_[(size_t) s] = ++tick_; }
        cv_.notify_all();
    }
    int waiting() { std::lock_guard<std::mutex> lk(m_); return (int) q_.size(); }
private:
    void leave(uint64_t t) { for (auto it = q_.begin(); it != q_.end(); ++it) if (*it == t) { q_.erase(it); break; } }
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<bool> busy_;
    std::vector<uint64_t> used_;
    std::deque<uint64_t> q_;   // the line: tickets, the first one in front
    uint64_t next_ = 0, tick_ = 0;
};

} // namespace g9turn
