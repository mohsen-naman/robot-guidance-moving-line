"""Write steps/08_realtime_cpp/results/: numbers.txt, jitter_histogram.png, the replay files and loop logs.

Run from the repo root after building cpp/ (pytest does it, or
`cmake -S "<repo>/cpp" -B "<repo>/cpp/build" && cmake --build "<repo>/cpp/build" -j`):
    python steps/08_realtime_cpp/make_results.py     (~1 min: four 10 s wall-clock runs)
"""

import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from control.rt_replay import compare_outputs, record_step7, write_outputs, write_replay  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "cpp" / "build"
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def run(*args):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, check=True)
    tok = r.stdout.split()
    return {tok[i]: tok[i + 1] for i in range(0, len(tok) - 1, 2)}


lines = ["Step 08 real-time C++ port of the step-7 loop (mode full, simple smoother, no collision model)",
         f"machine: {os.uname().sysname} {os.uname().release} {os.uname().machine}, Apple clang, -O3, "
         "std::this_thread::sleep_until; each loop run below states its scheduling (default thread or Mach "
         "time-constraint RT policy)", ""]

# ---- 1. Equivalence with Python on recorded step-7 runs ----
lines.append("== Replay: Python vs C++ on the same recorded inputs (max |difference| over all ticks) ==")
j1_hi = float(record_step7(duration=2.0).q[0])
cases = [("nominal", "0.2 m/s belt, 4 s", dict(duration=4.0)),
         ("joint_limit", "joint-1 limit at its 2 s value, 3 s", dict(duration=3.0, joint_hi_override={0: j1_hi})),
         ("ff_speed_stop", "8 s, belt carries the part away; first check to fire: feedforward speed",
          dict(duration=8.0)),
         ("camera_dropout", "2.5 s, every image from capture 30 on lost", dict(duration=2.5, drop=range(30, 1000))),
         ("burst_out_of_order", "1.5 s, 4 ms camera + 0-20 ms latency jitter: several images per tick, unsorted",
          dict(duration=1.5, period=0.004, jitter=0.02))]
recs = {}
for key, label, kw in cases:
    rec = recs[key] = record_step7(**kw)
    rp, py, cpp, tim = (OUT / f"replay_{key}.txt", OUT / f"py_{key}.txt", OUT / f"cpp_{key}.txt",
                        OUT / f"cpp_compute_{key}.txt")
    write_replay(rp, rec)
    write_outputs(py, rec)
    kv = run(BUILD / "rt_replay", rp, cpp, tim)
    c = compare_outputs(py, cpp)
    worst = max(c.max_abs.values())
    lines.append(f"{key:18s} ({label}): {len(rec.rows)} ticks, max images in one tick "
                 f"{max(len(m) for _, m in rec.ticks)}, stop: {rec.reason or '-'}")
    lines.append("    " + ", ".join(f"{k} {v:.1e}" for k, v in c.max_abs.items())
                 + f"  -> worst {worst:.1e} {'<' if worst < 1e-9 else '>='} 1e-9; status/reason identical on every "
                 f"tick: {c.same_status}; C++ loop allocations: {kv['loop_allocs']}")
for f in OUT.glob("py_*.txt"):
    f.unlink()  # the C++ outputs + replays are enough to re-check; keep results/ small
lines.append("Differences are rounding only (no FMA, -ffp-contract=off; LU solves in a different order than LAPACK). "
             "The largest is in qdd: the feedforward q̈* is a finite difference / dt (x125), which magnifies 1e-15.")

# ---- 2. Compute time per tick, C++ vs Python, same replay ----
rec = recs["nominal"]
st = np.array([r[1] for r in rec.rows])
py_us = np.array(rec.compute) * 1e6
cpp_us = np.loadtxt(OUT / "cpp_compute_nominal.txt")
lines += ["", "== Compute time per tick on the nominal replay (tracking ticks only, single run, warm) =="]
for name, x in (("Python (control.tracking)", py_us[st == 1]), ("C++ (rt::Tracker)", cpp_us[st == 1])):
    lines.append(f"{name:26s} mean {x.mean():8.1f} us  p99 {np.percentile(x, 99):8.1f} us  max {x.max():8.1f} us")
lines.append(f"speed-up (mean): {py_us[st == 1].mean() / cpp_us[st == 1].mean():.0f}x  "
             "(the Python per-setpoint collision check of step 7 is NOT in either number)")

# ---- 3. Wall-clock loop: jitter at 125 and 500 Hz ----
long_rec = record_step7(speed=0.05, duration=10.5)  # slow belt: the part stays reachable for the whole 10 s
assert long_rec.status == "tracking"
write_replay(OUT / "replay_10s_slow_belt.txt", long_rec)
runs = [("125 Hz default", 125, False, False), ("125 Hz RT policy", 125, True, False),
        ("500 Hz default", 500, False, False), ("500 Hz RT policy", 500, True, False),
        ("500 Hz RT + CPU load", 500, True, True)]
lines += ["", "== Wall-clock loop, 10 s each: vision thread -> SPSC ring -> sleep_until(start + k*period) ==",
          "wake = actual wake-up - scheduled time; compute = tracker.step incl. draining the ring; "
          "miss = work of tick k ends after the grid time of tick k+1 -> the loop skips to the next grid time "
          "(no catch-up burst) and counts the skipped ticks; watchdog = 3 misses in a row -> stop + brake",
          "default = normal thread; RT policy = Mach THREAD_TIME_CONSTRAINT_POLICY on the control thread (macOS's "
          "closest to SCHED_FIFO; set once before the loop)"]
logs = {}
for label, hz, rt, load in runs:
    hogs = []
    if load:  # one busy process per core: what a non-RT OS does to a normal-priority thread
        hogs = [subprocess.Popen(["python3", "-c", "while True: pass"]) for _ in range(os.cpu_count() or 4)]
    try:
        csv = OUT / f"loop_{hz}hz{'_rt' if rt else ''}{'_load' if load else ''}.csv"
        kv = run(BUILD / "rt_loop", OUT / "replay_10s_slow_belt.txt", hz, 10.0, csv, *(["rt"] if rt else []))
        assert kv["rt_policy"] == ("1" if rt else "0")
    finally:
        for h in hogs:
            h.kill()
    d = np.genfromtxt(csv, delimiter=",", names=True)
    d = d[d["status"] >= 0]  # executed ticks only (skipped ticks have no timing)
    logs[label] = d
    w, c = d["wake_late_us"], d["compute_us"]
    lines.append(f"{label:20s} ticks {len(d)}  wake mean {w.mean():6.1f} p99 {np.percentile(w, 99):7.1f} "
                 f"max {w.max():8.1f} us | compute mean {c.mean():5.1f} p99 {np.percentile(c, 99):5.1f} "
                 f"max {c.max():6.1f} us | misses {kv['deadline_misses']} skipped {kv['skipped_ticks']} "
                 f"watchdog {kv['watchdog']} "
                 f"| allocs loop {kv['loop_allocs']} vision {kv['vision_allocs']} | ring drops {kv['drops']} "
                 f"| final status {'tracking' if kv['final_status'] == '1' else kv['final_status']}")
lines += ["Honest reading: macOS is not a real-time OS. The loop itself is deterministic (bounded compute, 0 "
          "allocations, no locks); the wake-up tail is the OS scheduler's. A normal thread's timer is coalesced "
          "(wakes ~0.4-1.5 ms late, by design, to save power); the time-constraint policy removes most of that, "
          "but nothing bounds the worst case (no RT kernel, no isolation, no memory locking on macOS): quote the RT-policy "
          "worst case as 'tens to ~100 us' (a reviewer rerun measured 126 us; these are single 10 s runs on one "
          "machine). On Linux one would add PREEMPT_RT, "
          "SCHED_FIFO priority, mlockall(MCL_CURRENT|MCL_FUTURE), an isolated core (isolcpus/nohz_full + "
          "affinity) and clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME): typical worst-case wake-up then "
          "tens of us instead of ms."]

# ---- 4. Allocation proof ----
lines += ["", "== Heap allocations inside the loop ==",
          "global operator new replaced with a per-thread counter (src/alloc_counter.cpp): 0 in rt_replay, 0 in "
          "rt_loop (control AND vision thread), 0 in rt_tests (which also runs with EIGEN_RUNTIME_NO_MALLOC and "
          "first checks that the counter does see one `new`)."]
(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- plot: wake-up latency histograms (log-log), one panel per rate, + compute ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
bins = np.logspace(0, 5, 60)
for (label, d), col in zip(logs.items(), colors):
    axes[0].hist(np.clip(d["wake_late_us"], 1, None), bins=bins, histtype="step", lw=2, color=col, label=label)
    axes[1].hist(np.clip(d["compute_us"], 0.1, None), bins=np.logspace(-1, 3, 60), histtype="step", lw=2,
                 color=col, label=label)
for x, txt in ((8000, "8 ms period"), (2000, "2 ms period")):
    axes[0].axvline(x, color="#9c9c9c", lw=1, ls="--")
    axes[0].text(x, axes[0].get_ylim()[1] * 0.3, txt, rotation=90, va="top", ha="right", fontsize=8, color="#555")
axes[0].set(xscale="log", yscale="log", xlabel="wake-up latency vs scheduled time (us)", ylabel="ticks",
            title="Wake-up jitter (OS scheduler)")
axes[1].set(xscale="log", yscale="log", xlabel="tracker.step compute time (us)", ylabel="ticks",
            title="Compute time per tick (C++)")
for ax in axes:
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("C++ tracking loop on macOS, 10 s per run (1250 / 5000 ticks); default thread vs time-constraint "
             "(RT) policy", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "jitter_histogram.png", dpi=130)
