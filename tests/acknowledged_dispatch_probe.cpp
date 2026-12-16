#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

struct aks_task;
struct aks_graph;
// PUBLICATION_TYPES

int main() {
    constexpr uint32_t workers = 8;
    constexpr uint64_t iterations = 20000;
    dispatch_slot slots[workers];
    acknowledged_dispatch publication;
    std::atomic<uint32_t> pending{0};
    std::atomic<uint64_t> reads{0}, errors{0};
    uint64_t payload[8]{};
    std::vector<std::thread> threads;
    for (uint32_t id = 0; id < workers; ++id) {
        threads.emplace_back([&, id] {
            uint64_t seen = 0;
            for (;;) {
                dispatch_message value;
                if (!publication.read(slots[id], value)) {
                    std::this_thread::yield();
                    continue;
                }
                const auto version = value.count;
                auto *borrowed = reinterpret_cast<const uint64_t *>(
                    value.is_graph ? static_cast<const void *>(value.plan)
                                   : static_cast<const void *>(value.tasks));
                bool valid = version > seen && value.workers > id &&
                    value.offset == version * 3 && value.trace == version * 7 &&
                    value.policy == version % 2 && value.is_graph == bool(version % 2);
                // Clearing our notification must not release the borrowed payload.
                if ((version + id) % 31 == 0) std::this_thread::yield();
                for (uint32_t j = 0; j < 8; ++j)
                    valid = valid && borrowed[j] == version * 11 + j;
                if (!valid) errors.fetch_add(1, std::memory_order_relaxed);
                seen = version;
                reads.fetch_add(1, std::memory_order_relaxed);
                pending.fetch_sub(1, std::memory_order_acq_rel);
                if (value.shutdown) break;
            }
        });
    }
    uint64_t expected = 0;
    for (uint64_t version = 1; version <= iterations + 1; ++version) {
        while (pending.load(std::memory_order_acquire)) std::this_thread::yield();
        const bool shutdown = version == iterations + 1;
        const uint32_t active = shutdown ? workers : 1 + (version % workers);
        for (uint32_t j = 0; j < 8; ++j) payload[j] = version * 11 + j;
        dispatch_message value;
        value.count = version;
        value.offset = version * 3;
        value.trace = version * 7;
        value.workers = active;
        value.policy = version % 2;
        value.is_graph = version % 2;
        value.shutdown = shutdown;
        if (value.is_graph) value.plan = reinterpret_cast<aks_graph *>(payload);
        else value.tasks = reinterpret_cast<const aks_task *>(payload);
        pending.store(active, std::memory_order_relaxed);
        publication.publish(slots, active, value);
        expected += active;
    }
    for (auto &thread : threads) thread.join();
    if (errors.load() || pending.load() || reads.load() != expected) return 1;
    std::printf("ACKNOWLEDGED_DISPATCH_PASS %llu\n", static_cast<unsigned long long>(expected));
}
