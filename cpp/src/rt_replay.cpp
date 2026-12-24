// rt_replay <replay.txt> <out.txt> [compute_us.txt]
// Runs the C++ tracker over a recorded step-7 input file (same measurements, same
// ticks as the Python run) and writes one line per tick, in the format of
// control/rt_replay.py: t status reason q(6) qd(6) qdd(6) kf_t kf_x(6) n_updates.
// Also prints the per-tick compute time and the heap allocations made inside the loop.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "rt/alloc_counter.hpp"
#include "rt/replay_io.hpp"

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "usage: rt_replay <replay.txt> <out.txt> [compute_us.txt]\n");
        return 2;
    }
    const rt::Replay rp = rt::load_replay(argv[1]);
    rt::Tracker tracker(rp.cfg, rp.q0);
    const std::size_t n = rp.ticks.size();

    struct Row {
        rt::Setpoint sp;
        double kf_t;
        rt::Vec6 kf_x;
        int n_updates;
    };
    std::vector<Row> rows(n);          // preallocated before the loop
    std::vector<double> compute_s(n);  // per-tick compute time

    using clk = std::chrono::steady_clock;
    const std::size_t allocs0 = rt::thread_alloc_count();
    for (std::size_t k = 0; k < n; ++k) {  // ---- the loop: no allocation, no I/O ----
        const rt::ReplayTick& tk = rp.ticks[k];
        const auto t0 = clk::now();
        const rt::Setpoint sp = tracker.step(tk.t, rp.meas.data() + tk.first, tk.n);
        compute_s[k] = std::chrono::duration<double>(clk::now() - t0).count();
        rows[k] = Row{sp, tracker.kf().t, tracker.kf().x, tracker.kf().n_updates};
    }
    const std::size_t loop_allocs = rt::thread_alloc_count() - allocs0;

    FILE* f = std::fopen(argv[2], "w");
    if (!f) return 3;
    for (std::size_t k = 0; k < n; ++k) {
        const Row& r = rows[k];
        std::fprintf(f, "%.17g %d %d", rp.ticks[k].t, static_cast<int>(r.sp.status), static_cast<int>(r.sp.reason));
        for (const rt::Vec6* v : {&r.sp.s.q, &r.sp.s.qd, &r.sp.s.qdd})
            for (int i = 0; i < 6; ++i) std::fprintf(f, " %.17g", (*v)[i]);
        std::fprintf(f, " %.17g", r.kf_t);
        for (int i = 0; i < 6; ++i) std::fprintf(f, " %.17g", r.kf_x[i]);
        std::fprintf(f, " %d\n", r.n_updates);
    }
    std::fclose(f);
    if (argc == 4) {  // per-tick compute time (us), for the C++ vs Python comparison
        FILE* g = std::fopen(argv[3], "w");
        if (!g) return 3;
        for (double x : compute_s) std::fprintf(g, "%.4f\n", 1e6 * x);
        std::fclose(g);
    }

    std::vector<double> c = compute_s;
    std::sort(c.begin(), c.end());
    double mean = 0;
    for (double x : c) mean += x;
    mean /= static_cast<double>(n);
    std::printf("ticks %zu loop_allocs %zu compute_us mean %.3f p99 %.3f max %.3f\n", n, loop_allocs, 1e6 * mean,
                1e6 * c[static_cast<std::size_t>(0.99 * (n - 1))], 1e6 * c.back());
    return loop_allocs == 0 ? 0 : 1;
}
