#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

struct aks_task {};
struct aks_graph {};
// SNAPSHOT_TYPES

int main() {
    dispatch_snapshot snapshot;
    uint64_t seen = 0;
    uint32_t active = 0;
    dispatch_message message, value;
    assert(!snapshot.read(seen, value, active));
    snapshot.sequence.store(1);
    snapshot.count.store(123);
    assert(!snapshot.read(seen, value, active) && seen == 0);
    snapshot.sequence.store(std::numeric_limits<uint64_t>::max() - 3);
    message.count = 7;
    snapshot.publish(message, 1);
    assert(snapshot.read(seen, value, active) && value.count == 7 && active == 1);
    snapshot.publish(message, 2);
    assert(snapshot.read(seen, value, active) && seen == 0 && active == 2);
    assert(!snapshot.read(seen, value, active));

    aks_task task;
    aks_graph graph;
    std::atomic<bool> start{false}, finished{false};
    std::atomic<unsigned> ready{0};
    std::atomic<uint64_t> reads{0};
    std::atomic<uint64_t> observed[8]{};
    std::vector<std::thread> readers;
    for (unsigned i = 0; i != 8; ++i) readers.emplace_back([&, i] {
        uint64_t last = snapshot.sequence.load();
        ready.fetch_add(1, std::memory_order_release);
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        do {
            dispatch_message current;
            uint32_t participants = 0;
            if (snapshot.read(last, current, participants)) {
                const auto token = current.count;
                assert(token && current.offset == token * 3 && current.trace == token * 7);
                assert(current.workers == token % 32 + 1 && current.policy == token % 2);
                assert(participants == current.workers);
                assert(current.is_graph == (token % 3 == 1));
                assert(current.shutdown == (token % 3 == 2));
                if (current.is_graph) assert(current.plan == &graph);
                else assert(current.tasks == &task);
                reads.fetch_add(1, std::memory_order_relaxed);
                observed[i].store(token, std::memory_order_release);
            }
        } while (!finished.load(std::memory_order_acquire));
    });
    while (ready.load(std::memory_order_acquire) != 8) std::this_thread::yield();
    start.store(true, std::memory_order_release);
    for (uint64_t token = 1; token <= 100000; ++token) {
        dispatch_message next;
        next.count = token;
        next.offset = token * 3;
        next.trace = token * 7;
        next.workers = token % 32 + 1;
        next.policy = token % 2;
        next.is_graph = token % 3 == 1;
        next.shutdown = token % 3 == 2;
        if (next.is_graph) next.plan = &graph;
        else next.tasks = &task;
        snapshot.publish(next, next.workers);
        // Force every reader to observe intermediate publications, even when
        // compiler probing leaves this process bound to a single CPU.
        if (token % 512 == 0) {
            for (auto &progress : observed)
                while (progress.load(std::memory_order_acquire) < token)
                    std::this_thread::yield();
        }
    }
    finished.store(true, std::memory_order_release);
    for (auto &reader : readers) reader.join();
    assert(reads.load() >= 8 * (100000 / 512));
    std::printf("SHARED_DISPATCH_SNAPSHOT_PASS %llu\n", static_cast<unsigned long long>(reads.load()));
}
