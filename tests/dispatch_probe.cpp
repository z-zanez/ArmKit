#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

static std::atomic<bool> entered{false}, released{false};
static std::atomic<int> marks{0};
extern "C" {
void reset_probe() { entered = false; released = false; marks = 0; }
int is_entered() { return entered.load(); }
int mark_count() { return marks.load(); }
void release_probe() { released = true; }
int hold_task(void **, void **, const int64_t *, void *) {
    entered = true;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!released.load()) {
        if (std::chrono::steady_clock::now() >= deadline) return -91;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return 0;
}
int fail_task(void **, void **, const int64_t *, void *) { return -37; }
int mark_task(void **, void **, const int64_t *, void *) { ++marks; return 0; }
}
