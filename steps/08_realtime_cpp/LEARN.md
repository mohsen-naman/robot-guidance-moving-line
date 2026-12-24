# Step 08 — Real-time C++: what you need to know

## 1. The idea in plain words
- A robot controller asks for a new target every few milliseconds (8 ms here, 2–4 ms on many robots). If you answer late, the robot stops with a fault.
- Python gave the right answers, but sometimes it pauses on its own (cleaning up memory, the OS doing other things). So the loop moves to C++.
- Being fast is not enough. The loop must also be *predictable*. Inside the loop it must never:
  - ask the system for memory (that can take a long, unknown time),
  - wait on a lock (another thread might hold it),
  - read or write files or print (the disk or terminal can block).
- The camera runs in its own thread. It drops each result into a small ring of mailboxes, and the loop collects them. Nobody waits for anybody.
- The loop wakes at fixed times: 0 ms, 8 ms, 16 ms… If one wake-up is a little late, the next one is still at its planned time, so small delays do not add up into drift.
- If a tick runs so long that it misses the next planned time, the loop does not rush through the missed ticks one after another with old data. It skips to the next planned time and counts the miss. Three misses in a row trip a watchdog: tracking stops and the robot brakes.
- Then I check two things. First, C++ gives the *same numbers* as Python on recorded data. Second, I measure how late the loop wakes up (the "jitter").

## 2. Key math and rules
- **Same loop as step 7:** Kalman filter at capture time, then `p(t) = p + (t − t_c)·v`, then `T_base_tool = T_base_part · T_part_tool`, then IK closest, then `q̇* = J⁻¹ [v; 0]`, `q̈* ≈ (q̇*(q + dt·q̇*) − q̇*)/dt`, then the PD smoother `a = kp(q* − q) + kd(q̇* − q̇) + q̈*`, clamped by the a/j/v limits.
- **Absolute schedule:** `t_k = t_0 + k·T`. With a relative sleep (`sleep_for(T)`), every tick adds its lateness and compute time. After N ticks the drift is `Σ (late_k + compute_k)`, and it only grows. With `sleep_until(t_k)` the error of each tick stays that tick's own.
- **Jitter numbers:** `wake_late = t_wake − t_k` and `compute = t_done − t_wake`. A deadline miss is `wake_late + compute > T`. Report the mean, p99 and max. The max is the one that faults robots.
- **SPSC happens-before:** the producer does `write slot → head.store(release)`; the consumer does `head.load(acquire) → read slot`. Release/acquire means "everything written before the release is visible after the acquire", so the consumer never reads a half-written slot. For slot reuse, the same pair is used on `tail` in the other direction.

## 3. File map and data flow
```
step-7 Python sim ──record_step7()──► RecordingController (control/rt_replay.py)
        │ write_replay()                       │ write_outputs()  (Python reference)
        ▼                                      ▼
  replay_*.txt ──► cpp/build/rt_replay ──► cpp_*.txt ──compare_outputs()──► max |Δ| < 1e-9
        │
        └──► cpp/build/rt_loop:  vision thread ──push──► SpscRing<Measurement,64> ──pop──► control thread
                                 (sleep_until t_arrival)                         sleep_until(t0 + k·T) 
                                                                                 Tracker::step()
                                                                                 log[k] = wake, compute
                                 after join: loop_*.csv ──make_results.py──► numbers.txt, jitter_histogram.png
```
- `rt/geometry.hpp` (Pose, quaternions, SLERP) ← `rt/ur5e.hpp` (FK, IK, J) ← `rt/filter.hpp` (KF, smoother) ← `rt/tracker.hpp` (one tick).
- `rt/spsc.hpp`: the handover. `src/alloc_counter.cpp`: counts `new` per thread. `rt/replay_io.hpp`: file parsing, used at startup only.

## 4. The five lines that matter (and the bug each prevents)
1. `sleep_until(start + k * period)`, and on a miss `k_next = (done - start) / period + 1` (rt_loop.cpp)
   **Prevents drift, and prevents a catch-up burst.** With `sleep_for(period)` or `next = now() + period`, every late wake-up shifts all later ticks, and the loop slowly falls behind the robot clock. A plain `next += period` keeps the grid, but after a long stall it fires the missed ticks back to back with stale data. Skipping to the next grid time, counting the skipped ticks, and tripping a watchdog after N misses in a row avoids both. The overrun test injects a 20 ms stall and checks exactly this: 1 miss, 2 skipped ticks, no burst.
2. `head_.store(h + 1, std::memory_order_release);` with `head_.load(std::memory_order_acquire)` (spsc.hpp)
   **Prevents a torn measurement.** With relaxed orders, the CPU or compiler may publish the new index before the slot's bytes. The loop would then read half of the old pose and half of the new one. That is a pose that never existed, and it goes straight into the Kalman filter. TSan flags exactly this in our negative-control test.
3. `Eigen::Matrix<double, 6, 1>` / `std::array<Vec6, 8> sols;` (ur5e.hpp, everywhere)
   **Prevents hidden heap allocation.** `MatrixXd` or `std::vector` allocate when created. A `malloc` can take the allocator lock or fault in a fresh page and stall for milliseconds. Fixed-size types live on the stack.
4. `CHECK(thread_alloc_count() - a_probe == 1);` before `CHECK(thread_alloc_count() - a0 == 0);` (rt_tests.cpp)
   **Prevents a test that proves nothing.** If the `operator new` replacement were not linked, the counter would always read 0 and the "0 allocations" test would always pass. The probe `new` shows the counter really counts.
5. `max_brake_steps_(std::lround(2.0 / cfg.dt))` (tracker.hpp)
   **Prevents an unsafe brake check at a higher rate.** Step 7 used a fixed 250 steps (2 s at 8 ms). At 500 Hz that is only 0.5 s, so the braking-distance table and the brake path would stop too early and pass setpoints whose real stop crosses a joint limit.

## 5. How production systems do it (and what we simplified)
- **OS:** production runs Linux with PREEMPT_RT. The control thread uses SCHED_FIFO at high priority, `mlockall(MCL_CURRENT|MCL_FUTURE)` (no page faults), a pre-touched stack, an isolated CPU core (`isolcpus`, `nohz_full`, IRQ affinity) and `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME)`. That gives a worst-case wake-up of tens of µs, and it is measured over hours with `cyclictest` under load, not over 10 s. We ran on macOS and used the closest knob there, the Mach time-constraint policy (about 5–20 µs typical; worst case tens to ~100 µs, since an independent rerun saw 126 µs; single 10 s runs on one machine). macOS gives no bound on the worst case.
  - **PREEMPT_RT** makes almost all of the kernel preemptible (interrupt handlers become threads, spinlocks become sleeping locks). A high-priority task then waits for at most a short, bounded non-preemptible section, not for an entire driver or syscall path.
  - **SCHED_FIFO** gives a fixed-priority real-time class. The thread runs as soon as it is ready and is never time-sliced away by normal (CFS) tasks. Only higher RT priorities or interrupts can preempt it.
  - **mlockall(MCL_CURRENT|MCL_FUTURE)** pins all memory in RAM. There are no page faults (first touch or swap) in the loop, and each of those costs µs to ms.
  - **isolcpus / nohz_full / IRQ affinity** give the loop a core of its own: no other tasks, no scheduler tick, no device interrupts on it. This removes most of the remaining wake-up tail and cache disturbance.
- **Who owns the clock:** on robot interfaces that pace you (UR RTDE at 500 Hz, KUKA RSI at 4/12 ms, ABB EGM), the robot packet is the tick. You must answer EVERY packet before its deadline. If the new setpoint is not ready, send an extrapolated one (last setpoint + q̇·dt) or a braking one, never nothing, because a missing answer faults the robot (RSI stops after a few late packets).
- **Robot interface:** the loop's deadline comes from the robot (UR RTDE 500 Hz, KUKA RSI 4/12 ms, ABB EGM about 4 ms, FANUC DPM / Stream Motion). Production uses the robot's packet as the clock, with a watchdog. We used our own timer.
- **Vision:** production runs a real pose estimator on a GPU or other cores, with timestamps from the camera's hardware trigger, synchronised to the robot clock (PTP or an estimated offset). We replay recorded measurements.
- **What we left out of C++:** the collision model and clearance scan (they stay in Python), with no limit on checks per tick. There is no logging thread (production pushes telemetry through a second SPSC ring to a low-priority writer). There are no memory-locked pools for big data such as point clouds. And there are no hours-long soak tests.
- **What is like production:** fixed-size math, no allocation, locks or I/O in the cycle, an SPSC handover, absolute-time scheduling, recorded-data replay for regression (bit-level equivalence with the reference), and a mechanical allocation check.

## 6. Key questions
1. **Why `sleep_until` and not `sleep_for`?**
   `sleep_for(T)` sleeps T *after* the work, so every tick adds its compute time and its wake-up lateness, and the period drifts. `sleep_until(t0 + k·T)` targets absolute times, so a late tick does not move later ticks. On Linux, use `clock_nanosleep` with `TIMER_ABSTIME` on `CLOCK_MONOTONIC`, never the wall clock, which can jump with NTP.
2. **Explain the memory orders in your SPSC ring.**
   Each index has one writer. The producer writes the slot, then stores `head` with release. The consumer loads `head` with acquire, then reads the slot. Release/acquire creates a happens-before edge, so the slot write is visible before the index. Slot reuse works the same way in reverse on `tail`. A thread reads its own index relaxed, because nobody else writes it. There are no CAS loops, so both sides are wait-free. I checked it with ThreadSanitizer, including a negative control with relaxed orders that TSan does flag.
3. **How do you *prove* there is no allocation in the loop?**
   I replace the global `operator new`/`delete` with versions that count calls per thread, read the counter before and after the loop on the loop thread, and assert a difference of 0. First I check that a probe `new` *is* counted, so the test cannot pass by accident. Eigen allocates through `malloc` directly, so I also build the tests with `EIGEN_RUNTIME_NO_MALLOC` and `set_is_malloc_allowed(false)` around the loop. Production adds `malloc` hooks, or runs under a tool that traps any allocation after startup.
4. **Your C++ and Python differ by 1e-13. Is that a bug?**
   No. It is rounding: LAPACK and Eigen do LU pivoting in different orders, and the operations are ordered slightly differently. I turned off FMA contraction (`-ffp-contract=off`) so C++ uses the same IEEE operations as NumPy. The largest difference is in q̈*, because it is a finite difference divided by dt (×125). That magnifies 1e-15 to 1e-13. The status and stop reason match on every tick, and that matters more than the last digit. The test also checks that a 1e-6 change *is* caught.
5. **You measured 5 ms worst-case wake-up on macOS. What would you do on the real system?**
   First, separate my code from the OS: compute is bounded (about 2 µs mean, under 0.3 ms worst observed), so the tail comes from the scheduler. On the production Linux box I would use PREEMPT_RT, SCHED_FIFO, mlockall, an isolated core, IRQs moved off that core and absolute `clock_nanosleep`. Then I would measure with cyclictest and my own per-tick log under realistic load (vision on the GPU, logging, network) for hours. The loop already skips ahead on an overrun and trips a watchdog after 3 misses in a row. With a robot-owned clock, I would also answer every packet, using an extrapolated or braking setpoint if the new one is late, never nothing.
