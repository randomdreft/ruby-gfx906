// tools/g9-turn.h on the CPU (no GPU, no model): the fair turn lock, the slot choice and the line for a slot that
// GlimmerEngine --slots N stands on.
//
//   test_turn
#include "g9-turn.h"
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>

using namespace g9turn;
static int g_fail = 0;
static void check(bool ok, const std::string & what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); g_fail += !ok; }
template <class F> static void until(F f) { while (!f()) std::this_thread::sleep_for(std::chrono::microseconds(200)); }

static SlotView sv(bool idle, size_t reuse, size_t held, uint64_t used) { SlotView v; v.idle = idle; v.reuse = reuse; v.held = held; v.used = used; return v; }

int main() {
    printf("turn lock\n");
    {   // turns in the order they were asked for
        TurnLock t;
        std::vector<int> order;
        t.lock();
        std::vector<std::thread> th;
        for (int i = 0; i < 6; ++i) {
            th.emplace_back([&, i] { t.lock(); order.push_back(i); t.unlock(); });
            until([&] { return t.queued() == i + 2; });   // i stands in line before i + 1 is started
        }
        t.unlock();
        for (auto & x : th) x.join();
        bool fifo = order.size() == 6;
        for (int i = 0; fifo && i < 6; ++i) fifo = order[i] == i;
        check(fifo, "six waiters get their turns first come, first served");
        check(t.queued() == 0, "nobody left in line");
    }
    {   // a thread that lets go and asks again at once does not pass one that waits
        TurnLock t;
        std::vector<char> order;
        t.lock();
        std::thread h([&] { for (int i = 0; i < 200; ++i) { t.lock(); order.push_back('h'); t.unlock(); } });
        until([&] { return t.queued() == 2; });
        std::thread w([&] { t.lock(); order.push_back('w'); t.unlock(); });
        until([&] { return t.queued() == 3; });
        t.unlock();
        h.join(); w.join();
        check(order.size() == 201 && order[0] == 'h' && order[1] == 'w', "the waiting thread goes after one turn of the busy one, not after its 200");
    }
    {   // three threads that never rest: none gets two turns running while another waited during the first of them
        TurnLock t;
        std::vector<int> order, waiting;   // whose turn; threads in line behind it when it let go
        std::vector<std::thread> th;
        t.lock();
        for (int i = 0; i < 3; ++i) {
            th.emplace_back([&, i] { for (int k = 0; k < 300; ++k) { t.lock(); order.push_back(i); waiting.push_back(t.queued() - 1); t.unlock(); } });
            until([&] { return t.queued() == i + 2; });
        }
        t.unlock();
        for (auto & x : th) x.join();
        int twice = 0, shared = 0;
        for (size_t i = 1; i < order.size(); ++i) {
            if (order[i] == order[i - 1] && waiting[i - 1] > 0) ++twice;
            if (order[i] != order[i - 1]) ++shared;
        }
        check(order.size() == 900, "900 turns taken");
        check(twice == 0, "no thread took two turns running past a waiting one (" + std::to_string(twice) + " of 900)");
        check(shared >= 2, "the three took turns");
    }

    printf("slot choice\n");
    {
        check(pick_slot({sv(false, 0, 0, 0), sv(false, 0, 0, 0)}, 50) == -1, "no idle slot: none");
        check(pick_slot({sv(true, 0, 0, 0), sv(true, 0, 0, 0)}, 50) == 0, "all empty: the first");
        check(pick_slot({sv(true, 900, 1000, 9), sv(true, 0, 5000, 1)}, 50) == 0, "the slot whose chat the prompt goes on with, though it ran last");
        check(pick_slot({sv(true, 900, 1000, 9), sv(true, 4000, 4100, 8)}, 50) == 1, "two chats it could go on with: the longer reuse");
        check(pick_slot({sv(true, 900, 1000, 9), sv(true, 900, 1000, 3)}, 50) == 1, "equal reuse: the least recently used");
        check(pick_slot({sv(true, 2000, 30000, 9), sv(true, 0, 8000, 2), sv(true, 0, 100, 5)}, 50) == 1,
              "a new chat that shares only a system prompt with the active slot: the least recently used one, not the active chat's");
        check(pick_slot({sv(true, 2000, 30000, 9), sv(true, 0, 8000, 2)}, 0) == 0, "keep 0: the longest reuse always");
        check(pick_slot({sv(false, 5000, 5000, 1), sv(true, 0, 30000, 9)}, 50) == 1, "its own chat's slot is busy: an idle one");
        check(pick_slot({sv(true, 0, 30000, 4), sv(true, 0, 0, 0)}, 50) == 1, "a slot never used before a used one");
        check(pick_slot({sv(true, 100, 30000, 4), sv(true, 200, 30000, 4)}, 50) == 1, "little shared anywhere, equally old: the longer reuse");
        check(pick_slot({sv(true, 500, 1000, 4)}, 50) == 0 && pick_slot({sv(true, 499, 1000, 4), sv(true, 0, 0, 1)}, 50) == 1, "the share that counts as going on: 50 %");
    }

    printf("slot gate\n");
    {
        SlotGate g(2);
        auto first = [](const std::vector<bool> & busy, const std::vector<uint64_t> &) { for (int s = 0; s < (int) busy.size(); ++s) if (!busy[s]) return s; return -1; };
        auto never = [] { return false; };
        const int a = g.acquire(first, never), b = g.acquire(first, never);
        check(a == 0 && b == 1, "two requests, two slots");
        std::vector<int> order;
        std::mutex om;
        std::atomic<bool> leave{false};
        int got[3] = {-2, -2, -2};
        std::thread w0([&] { got[0] = g.acquire(first, never, 2); { std::lock_guard<std::mutex> l(om); order.push_back(0); } });
        until([&] { return g.waiting() == 1; });
        std::thread w1([&] { got[1] = g.acquire(first, [&] { return leave.load(); }, 2); { std::lock_guard<std::mutex> l(om); order.push_back(1); } });
        until([&] { return g.waiting() == 2; });
        std::thread w2([&] { got[2] = g.acquire(first, never, 2); { std::lock_guard<std::mutex> l(om); order.push_back(2); } });
        until([&] { return g.waiting() == 3; });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        check(got[0] == -2 && got[1] == -2 && got[2] == -2, "all slots busy: three requests wait");
        leave = true;   // the second in line: its client goes
        w1.join();
        check(got[1] == -1 && g.waiting() == 2, "a client that leaves while waiting takes no slot and leaves the line");
        g.release(1);
        w0.join();
        check(got[0] == 1 && got[2] == -2, "a slot comes free: the first in line has it, the later one still waits");
        g.release(0);
        w2.join();
        check(got[2] == 0, "the next free slot goes to the one left");
        check(order.size() == 3 && order[0] == 1 && order[1] == 0 && order[2] == 2, "in the order they came (the one that left first)");
        g.release(got[0]); g.release(got[2]);
        // the pick sees when each slot last ran
        uint64_t u0 = 0, u1 = 0;
        const int c = g.acquire([&](const std::vector<bool> &, const std::vector<uint64_t> & used) { u0 = used[0]; u1 = used[1]; return used[0] < used[1] ? 0 : 1; }, never);
        check(u1 > 0 && u0 > u1 && c == 1, "release marks a slot as the most recently used (slot 0 was let go last)");
        // a waiter at the head that leaves lets the next one through
        const int d = g.acquire(first, never);
        std::atomic<bool> leave2{false};
        int e1 = -2, e2 = -2;
        std::thread x1([&] { e1 = g.acquire(first, [&] { return leave2.load(); }, 2); });
        until([&] { return g.waiting() == 1; });
        std::thread x2([&] { e2 = g.acquire(first, never, 2); });
        until([&] { return g.waiting() == 2; });
        leave2 = true;
        x1.join();
        g.release(d);
        x2.join();
        check(e1 == -1 && e2 == d, "the first in line leaves: the second is first");
        (void) c;
    }
    printf(g_fail ? "FAILED: %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
