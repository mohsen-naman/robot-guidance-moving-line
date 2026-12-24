// rt_loop <replay.txt> <rate_hz> <duration_s> <out.csv> [rt] [watchdog=N] [inject=K:MS[:COUNT]]
//
// The real-time structure, on wall-clock time:
// - "vision" thread: publishes each recorded measurement at start + t_arrival
//   through the lock-free SPSC ring (in production: the pose estimator's output).
// - control thread: absolute-time periodic loop, sleep_until(next); next += period.
//   Each tick: drain the ring, tracker.step(), record wake-up latency and compute time
//   into preallocated arrays. Nothing is printed or written until both threads joined.
// "rt": ask the OS for real-time scheduling of the control thread (macOS: Mach
// time-constraint policy; Linux: SCHED_FIFO + mlockall, needs privileges). Without it the
// thread is a normal one and the OS may coalesce/delay its timer wake-ups.
// Overruns: a tick whose work ends after the NEXT grid time is a deadline miss. The loop then
// SKIPS to the next grid time after now (no burst of catch-up ticks with stale setpoints) and
// counts the skipped ticks; N misses in a row (watchdog=N, default 3) fault the tracker
// (Reason::Watchdog): it stops tracking and brakes. inject=K:MS[:COUNT] is a TEST-ONLY hook:
// sleep MS ms inside the tick at grid index K (and the next COUNT-1 executed ticks).
// Exit code 1 if any heap allocation happened inside the loop (either thread).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "rt/alloc_counter.hpp"
#include "rt/replay_io.hpp"
#include "rt/spsc.hpp"

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

using clk = std::chrono::steady_clock;

// Real-time scheduling for the CALLING thread, at startup (before the loop). true = granted.
static bool request_realtime(double period_s) {
#ifdef __APPLE__
    // macOS has no SCHED_FIFO for user code; the closest is the Mach time-constraint
    // policy (what CoreAudio uses): "every period, I need `computation` within `constraint`".
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    auto ticks = [&](double s) { return static_cast<uint32_t>(s * 1e9 * tb.denom / tb.numer); };
    thread_time_constraint_policy_data_t p;
    p.period = ticks(period_s);
    p.computation = ticks(std::min(0.5e-3, period_s / 4));
    p.constraint = ticks(period_s / 2);
    p.preemptible = 1;
    return thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                             reinterpret_cast<thread_policy_t>(&p), THREAD_TIME_CONSTRAINT_POLICY_COUNT) == KERN_SUCCESS;
#else
    (void)period_s;
    const bool locked = mlockall(MCL_CURRENT | MCL_FUTURE) == 0;  // no page faults in the loop
    sched_param sp{};
    sp.sched_priority = 80;
    return locked && pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0;
#endif
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: rt_loop <replay.txt> <rate_hz> <duration_s> <out.csv> [rt] [watchdog=N] "
                             "[inject=K:MS[:COUNT]]\n");
        return 2;
    }
    bool want_rt = false;
    int watchdog_n = 3;
    long inject_k = -1, inject_count = 1;
    double inject_ms = 0.0;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "rt") want_rt = true;
        else if (a.rfind("watchdog=", 0) == 0) watchdog_n = std::atoi(a.c_str() + 9);
        else if (a.rfind("inject=", 0) == 0) {
            if (std::sscanf(a.c_str() + 7, "%ld:%lf:%ld", &inject_k, &inject_ms, &inject_count) < 2) return 2;
        } else {
            std::fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    // ---------------- startup: allocate, read files, build everything ----------------
    rt::Replay rp = rt::load_replay(argv[1]);
    const double rate = std::atof(argv[2]), duration = std::atof(argv[3]);
    const auto period = std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(1.0 / rate));
    rp.cfg.dt = 1.0 / rate;  // the tracker's dt follows the loop rate (8 ms or 2 ms)
    const std::size_t n_ticks = static_cast<std::size_t>(duration * rate);

    rt::Tracker tracker(rp.cfg, rp.q0);
    static rt::SpscRing<rt::Measurement, 64> ring;  // static: 64 x ~200 B off the stack
    std::vector<double> wake_late_s(n_ticks), compute_s(n_ticks);
    std::vector<int> status(n_ticks), n_meas(n_ticks);
    std::vector<rt::Measurement> vision_out(rp.meas);
    std::size_t loop_allocs = 0, vision_allocs = 0, drops = 0;
    bool rt_granted = false;
    // Loop counters (preallocated: plain integers written by the control thread only).
    std::size_t misses = 0, skipped = 0, max_consecutive = 0;
    bool watchdog_fired = false;

    const clk::time_point start = clk::now() + std::chrono::milliseconds(100);  // both threads ready

    std::thread vision([&] {
        const std::size_t a0 = rt::thread_alloc_count();
        for (const rt::Measurement& m : vision_out) {
            if (m.t_arrival > duration) break;
            std::this_thread::sleep_until(start + std::chrono::duration_cast<clk::duration>(
                                                      std::chrono::duration<double>(m.t_arrival)));
            if (!ring.push(m)) ++drops;  // full: drop, never block either side
        }
        vision_allocs = rt::thread_alloc_count() - a0;
    });

    std::thread control([&] {
        if (want_rt) rt_granted = request_realtime(1.0 / rate);
        rt::Measurement buf[rt::Tracker::kMaxMeasPerTick];
        const std::size_t a0 = rt::thread_alloc_count();
        std::fill(status.begin(), status.end(), -1);  // -1 = tick skipped (never executed)
        std::size_t consecutive = 0;
        long injected = 0;
        std::size_t k = 0;
        while (k < n_ticks) {  // ---- the loop ----
            const clk::time_point next = start + static_cast<long long>(k) * period;  // grid time of tick k
            std::this_thread::sleep_until(next);  // ABSOLUTE time: no drift accumulates
            const clk::time_point wake = clk::now();
            int n = 0;  // at most 16 per tick; the rest stay in the ring for the next tick
            while (n < rt::Tracker::kMaxMeasPerTick && ring.pop(buf[n])) ++n;
            const rt::Setpoint sp = tracker.step(static_cast<double>(k) / rate, buf, n);
            if (inject_k >= 0 && static_cast<long>(k) >= inject_k && injected < inject_count) {
                ++injected;  // TEST-ONLY overrun hook
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(inject_ms));
            }
            const clk::time_point done = clk::now();
            wake_late_s[k] = std::chrono::duration<double>(wake - next).count();
            compute_s[k] = std::chrono::duration<double>(done - wake).count();
            status[k] = static_cast<int>(sp.status);
            n_meas[k] = n;
            // Deadline of tick k = grid time of tick k+1. Missed: skip to the first grid time
            // after now (never a burst of late ticks with stale data), count, maybe fault.
            std::size_t k_next = k + 1;
            if (done > next + period) {
                ++misses;
                k_next = static_cast<std::size_t>((done - start) / period) + 1;
                skipped += k_next - (k + 1);
                max_consecutive = std::max(max_consecutive, ++consecutive);
                if (static_cast<int>(consecutive) >= watchdog_n && !watchdog_fired) {
                    watchdog_fired = true;
                    tracker.fault(rt::Reason::Watchdog);  // stop tracking; brake from the next tick
                }
            } else {
                consecutive = 0;
            }
            k = k_next;
        }
        loop_allocs = rt::thread_alloc_count() - a0;
    });
    control.join();
    vision.join();

    // ---------------- shutdown: write results ----------------
    FILE* f = std::fopen(argv[4], "w");
    if (!f) return 3;
    std::fprintf(f, "k,wake_late_us,compute_us,status,n_meas\n");  // status -1 = skipped tick
    for (std::size_t k = 0; k < n_ticks; ++k)
        std::fprintf(f, "%zu,%.3f,%.3f,%d,%d\n", k, 1e6 * wake_late_s[k], 1e6 * compute_s[k], status[k], n_meas[k]);
    std::fclose(f);
    std::printf("rt_policy %d rate_hz %.0f ticks %zu loop_allocs %zu vision_allocs %zu drops %zu deadline_misses %zu "
                "skipped_ticks %zu max_consecutive_misses %zu watchdog %d final_status %d reason %d\n",
                rt_granted ? 1 : 0, rate, n_ticks, loop_allocs, vision_allocs, drops, misses, skipped,
                max_consecutive, watchdog_fired ? 1 : 0, static_cast<int>(tracker.status()),
                static_cast<int>(tracker.reason()));
    return (loop_allocs == 0 && vision_allocs == 0) ? 0 : 1;
}
