# Step 08 — Real-time C++

**Status:** done — 392 tests pass, independent review APPROVED (round 1) + post-approval check.

This step shows how to write a deterministic control loop in C++: it does no allocation, takes no locks and does no I/O in the cycle, receives vision data through a lock-free handover, schedules each cycle by absolute time, and I can measure its jitter and prove it matches the reference implementation.

## Goal
Port the control loop. No allocation, locks or I/O in the loop; a lock-free handover from the vision thread; an absolute-time loop; measure jitter.

## Where the code lives
- C++ (C++17, CMake, Eigen 3.4.0 vendored in `cpp/third_party/eigen/`, see `SOURCE.txt`):
  - `cpp/include/rt/geometry.hpp`: fixed-size types, `Pose`, quaternions, SLERP (port of `core/transforms.py`, the parts the loop needs).
  - `cpp/include/rt/ur5e.hpp`: FK, closed-form IK (closest branch), Jacobian, singularity margins (port of `core/ur5e.py`).
  - `cpp/include/rt/filter.hpp`: constant-velocity Kalman filter and the PD smoother with a/j/v limits.
  - `cpp/include/rt/tracker.hpp`: one tick of the step-7 loop (mode "full") with the safety stops and the joint-limit braking check.
  - `cpp/include/rt/spsc.hpp`: lock-free single-producer/single-consumer ring (vision → loop).
  - `cpp/src/alloc_counter.cpp`: replaces the global `operator new` with a per-thread counter.
  - `cpp/src/rt_replay.cpp`: replays a recorded run and writes the setpoints. `cpp/src/rt_loop.cpp`: the wall-clock loop with a vision thread and a jitter log.
  - `cpp/tests/rt_tests.cpp`: assert-based unit tests. `cpp/tests/spsc_stress.cpp`: ThreadSanitizer target.
- Python: `control/rt_replay.py` records step-7 runs, writes and reads replay files and compares outputs.
- Tests: `tests/test_realtime_cpp.py` builds `cpp/` (it skips if cmake or a compiler is missing) and runs everything.
- Run: `pytest tests/test_realtime_cpp.py -q` · results: `python steps/08_realtime_cpp/make_results.py`
- Build by hand (the repo folder name ends with a space, so quote it): `cmake -S "<repo>/cpp" -B "<repo>/cpp/build" && cmake --build "<repo>/cpp/build" -j`

## Scope: what is in C++ and what stays in Python
| Ported to C++ (equal to Python to 1e-12) | Stays in Python |
|---|---|
| Kalman filter fused at capture time, pure prediction to the command time | Capsule collision model and the clearance scan along the braking path (step 6/7) |
| Orientation SLERP smoothing | The "naive" / "capture" comparison modes, the Ruckig backend |
| IK closest, goal checks (limits, singularities, jump), feedforward q̇* and q̈* | The simulation (conveyor, camera, pose history) |
| Jerk-aware PD smoother, jerk-limited brake | Readable stop reasons (C++ uses an enum with the same order) |
| Joint-limit braking guarantee (brake table + exact brake path) | |

## Design choices
- **Header-only core, fixed-size Eigen everywhere** (`Matrix<double,6,1>`, `Matrix<double,6,6>`, `std::array` for the 8 IK solutions). Fixed-size types live on the stack and never touch the heap. I rejected dynamic `MatrixXd`.
- **A line-by-line port** of the Python formulas, keeping the same branch order and the same tie-breaks. Only then does "equal to 1e-9" test anything. `-ffp-contract=off` turns off fused multiply-add, so C++ rounds the way NumPy does.
- **SPSC ring, not a seqlock.** The filter must fuse every image at its capture time, and two images can land in one tick, so a "latest value" slot would lose one. head and tail use release/acquire (the reasoning is in `spsc.hpp`), they sit on separate cache lines, and a full ring drops the newest item and counts it. It never blocks.
- **Absolute-time loop:** `sleep_until(start + k·period)`. A late tick does not shift the grid, so drift cannot build up.
- **Overruns:** if tick k's work ends after tick k+1's grid time, the loop counts a miss and skips to the next grid time after now. It never bursts through the missed ticks with stale setpoints. Skipped ticks are logged (`status -1`). After `watchdog=N` misses in a row (default 3) it calls `Tracker::fault(Watchdog)`: tracking stops and the robot brakes. Tested with a stall hook (`inject=K:MS[:COUNT]`) that is compiled into every build but inactive unless `inject=` is given (not compile-gated).
- **"No allocation" is checked mechanically, two ways:** a per-thread `operator new` counter (the test first checks that the counter does see a `new`), plus `EIGEN_RUNTIME_NO_MALLOC` in the unit tests.
- **The brake horizon is in seconds** (2 s = 250 ticks at 8 ms, 1000 at 2 ms). The step-7 table used a fixed 250 steps, which at 500 Hz would only cover 0.5 s.
- **Stop reasons are an enum**, because formatting a string in the loop would allocate. Python maps its prose reasons to the same codes by prefix.
- **macOS real-time knob:** `rt_loop ... rt` puts the control thread on the Mach time-constraint policy. On Linux the same flag asks for SCHED_FIFO plus `mlockall`.

## Results
Saved in `results/`: `numbers.txt`, `jitter_histogram.png`, `pytest_8.txt`, `pytest_all.txt`, `cpp_unit_tests.txt`, the replay files and the C++ outputs, and the loop CSVs.

| Metric | Value | Notes |
|---|---|---|
| Python vs C++, nominal 4 s replay | max 1.6e-13 (qdd), 6.7e-16 (q) | status and reason identical on all 501 ticks |
| Python vs C++, joint-limit / feedforward-speed / camera-dropout stops | 1.5e-13 / 4.5e-13 / 2.1e-13 | same stop, on the same tick |
| Python vs C++, burst of up to 6 images per tick, out of order | 1.6e-13 | capture-time sort and stale-image skip compared |
| Compute per tick, Python vs C++ | 482 µs vs 1.7 µs mean (p99 682 vs 2.3 µs) | about 290×, no collision check in either |
| Heap allocations in the loop | **0** | control and vision threads, rt_replay, rt_tests |
| 125 Hz wake-up latency, default thread | mean 1548, p99 1994, max 5009 µs | macOS timer coalescing; 0 misses at 8 ms |
| 125 Hz, time-constraint policy | mean 6–22, p99 12–50, max 24–83 µs (two runs) | 0 misses |
| 500 Hz default / RT policy | p99 ≈ 0.5 ms / 9–34 µs, max ≈ 5–6 ms / 16–84 µs | default: 1–2 misses in 5000 (skipped ahead, no burst); RT: 0 |
| Overrun test (20 ms stall at 8 ms) | 1 miss, 2 ticks skipped, no burst; 3 in a row → watchdog stop | `test_rt_loop_overrun_*`, `test_rt_loop_watchdog_*` |
| 500 Hz RT policy with all cores busy | p99 5.4 µs, max 19 µs | 0 misses |
| ThreadSanitizer | ring clean; a copy with relaxed `head_` is flagged | `test_spsc_under_thread_sanitizer` |
| Tests | 12 pytest (8 C++ test groups inside) · whole suite 392 passed | |

These are one machine's numbers (single 10 s runs). Quote the RT-policy worst-case wake-up as **tens to ~100 µs**: an independent rerun measured 126 µs. These are typical values, not guarantees.

## Pitfalls hit
- **The ThreadSanitizer check passed even when the code was broken.** The first stress test sent a 200-byte struct through a ring held in a function-local `static`, and TSan reported nothing even when the memory orders were deliberately wrong. I changed it to a ring of `long` at namespace scope: the correct ring runs clean and the relaxed copy is flagged. The pytest now runs that negative control every time.
- **Quoted `#include` looks in the source file's own folder first.** A scratch copy of a broken `rt/spsc.hpp` next to a test file "won" over `-I`, which made the correct ring look racy. The negative-control test copies the source into a temp folder for exactly this reason.
- **A normal thread on macOS wakes 0.4–1.5 ms late.** This is timer coalescing, not a bug in the loop. Fixed with the time-constraint policy (now about 5 µs).
- **A brake horizon counted in ticks** would have covered only 0.5 s at 500 Hz. It is now counted in seconds.

## Open (for step 10 / production)
- Collision checks are not in C++: a production loop would need the capsule model ported, with a bounded number of clearance checks per tick (step-7 hand-off). The motion *between* two accepted setpoints is still not formally covered.
- No clock-offset estimation between the vision and robot clocks (as in step 7). A prediction to before the filter time stops the loop (`ClockOffset`).
- Measurement cap: `rt_loop` pops at most 16 measurements per tick and leaves the rest in the ring for the next tick. It defers them and does not drop them. If a caller passes `Tracker::step` more than 16 at once, the tracker keeps the newest 16 and counts the rest (`dropped_measurements()`).
- macOS has no `mlockall` or core isolation, and gives no hard bound on the worst case. The Linux path (SCHED_FIFO + mlockall) is written but untested here.

## Review notes
- **Round 1 — APPROVED**, no blocking issues. Verified independently: Eigen 3.4.0 SHA-256 + licences, replay reads only raw inputs (C++ = Python to 4.5e-13), 0 allocations incl. stop/brake paths (counter + Eigen no-malloc), SPSC orders/wrap/padding, steady_clock absolute-time loop. Independent RT rerun: worst wake-up 126 µs (claim was 16 µs) → docs now say "tens to ~100 µs".
- **Post-approval fixes (89bf6b4), checked:** overrun skips to the next grid time (no burst of stale setpoints), misses counted in-loop, watchdog brakes after 3 in a row; camera-dropout + burst replays (VisionLost, sort path) match Python ≤ 2.1e-13; newest 16 measurements kept, drops counted; docs on PREEMPT_RT / SCHED_FIFO / mlockall / isolcpus and robot-owned clock.
- **Notes:** stall hook not compile-gated (wording fixed; `#ifdef RT_TEST_HOOKS` would be stricter); exact m ≥ 2-period-late tie skips one tick that could start on time (safe). Collision checks stay in Python; no vision/robot clock-offset estimate.
