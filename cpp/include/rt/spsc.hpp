// Lock-free single-producer / single-consumer ring buffer (vision thread -> control loop).
//
// Why a queue and not a "latest value" seqlock: the Kalman filter must fuse EVERY image
// at its capture time; two images may arrive within one tick. A fixed ring keeps them all.
//
// Memory orders (the whole correctness argument):
// - head_ is written only by the producer, tail_ only by the consumer. Each thread reads
//   its OWN index with relaxed (nobody else writes it).
// - push: write the slot, THEN head_.store(release). pop: head_.load(acquire), THEN read
//   the slot. Release/acquire on head_ makes the slot write happen-before the slot read:
//   the consumer can never see the new head with a half-written measurement.
// - pop: read the slot, THEN tail_.store(release). push: tail_.load(acquire) before
//   overwriting a slot. So the consumer's read of slot k happens-before the producer
//   reuses it N pushes later: no overwrite while the consumer is still copying.
// - No CAS, no lock, no syscall: both sides are wait-free (bounded steps). Full ring:
//   push returns false and the producer counts a drop (never blocks the vision thread,
//   never blocks the loop). Indices are free-running size_t (wrap-around is harmless
//   because N is a power of two and only differences are used).
// - alignas(64): head_ and tail_ on separate cache lines (no false sharing).
#pragma once

#include <atomic>
#include <cstddef>
#include <type_traits>

namespace rt {

template <class T, std::size_t N>
class SpscRing {
    static_assert(N >= 2 && (N & (N - 1)) == 0, "N must be a power of two");
    // A slot copy runs inside the loop: it must not allocate or throw. T is NOT required to be
    // std::is_trivially_copyable (Measurement holds fixed-size Eigen matrices: their copy is
    // user-provided, so the trait says no, and Eigen does not mark it noexcept), but that copy is
    // a plain element-wise copy of inline storage: no heap, no throw. Proxy check below: a type
    // that owns heap memory (std::vector, std::string, MatrixXd) has a non-trivial destructor.
    static_assert(std::is_trivially_destructible<T>::value,
                  "T must own no heap memory (slot copies run in the real-time loop)");

public:
    bool push(const T& v) {  // producer thread only
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h - tail_.load(std::memory_order_acquire) == N) return false;  // full
        buf_[h & (N - 1)] = v;
        head_.store(h + 1, std::memory_order_release);  // publish the slot
        return true;
    }

    bool pop(T& out) {  // consumer thread only
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (head_.load(std::memory_order_acquire) == t) return false;  // empty
        out = buf_[t & (N - 1)];
        tail_.store(t + 1, std::memory_order_release);  // hand the slot back
        return true;
    }

private:
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    alignas(64) T buf_[N];
};

}  // namespace rt
