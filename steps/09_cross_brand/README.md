# Step 09 — Cross-brand layer

**Status:** done — independent review APPROVED (round 2). 100 contract tests; 483 passed + 9 skipped with URSim live, 462 passed + 30 skipped without it.

One internal language (SI, named frames), one adapter per brand, and the same contract tests for every brand. The guidance code drives any robot through the interface alone.

## Goal
Robot interface + capabilities, adapters (sim robot, brand mocks, URSim over RTDE), same contract tests for all.

## Where the code lives
- Facts the design is built from (sub-step 9a): vendor manuals and public pose-format pages, tagged S (public source), S-3p (third-party copy) or [A] (our assumption). See `LEARN.md` section 4.
- Source:
  - `robots/interface.py`: `Robot` (ABC), `Capabilities`, `StreamReport`, `RobotStopped`, shared checks.
  - `robots/sim_robot.py`: `SimRobot` (MuJoCo UR5e, kinematic, 8 ms lockstep).
  - `robots/brand_mock.py`: `ABBLikeRobot` + `FakeABBController`, `KUKARSILikeRobot` + `FakeKUKAController`.
  - `robots/ursim_rtde.py`: `RTDEClient` (RTDE v2), `URSimRobot` (URScript movej / servoj, watchdog).
- Tests: `tests/test_robot_contract.py` (parametrized over `sim`, `abb`, `kuka`, `ursim`).
- URSim: `steps/09_cross_brand/ursim.sh start && ./ursim.sh power` (Docker, `--platform linux/amd64`), then `./ursim.sh stop`. GUI: http://localhost:6080/vnc.html
- Run: `pytest tests/test_robot_contract.py -q` · results: `python steps/09_cross_brand/make_results.py`

## Design choices
- **`stream(policy, n)`: the adapter drives the cycle and calls our policy.** On every sourced moving-line interface the robot owns the clock, so our code is a callback with a deadline. I rejected a `send_target()` that the PC calls on its own timer: it drifts against the controller clock (URSim: the controller's 2.000 ms were 3.0 ms of wall time under emulation).
- **Capabilities are data** (units, period, clock owner, stream target, correction limits, late replies allowed, controller timestamp). They are validated on construction: a streaming adapter needs a period and a target kind.
- **Brand conversion only in adapters, only through `core/brand_formats.py`**, with frame names on every decoded pose. Joint values: deg on ABB/KUKA, rad on UR.
- **The TCP lives on the PC side** (`T_flange_tool`), and the controller tool is the flange. URSim strips the controller TCP using RTDE `tcp_offset`, so the TCP is applied exactly once whatever the installation holds.
- **Async moves:** `move_joints(q, wait=False)` returns after sending. `status` turns from `moving` to `idle` when the robot is done, and `wait()` blocks. The mocks advance their clock only when ticked (simulated time).
- **The same safety checks for every adapter:** limits, NaN and shape are refused before sending. A streamed target that jumps more than `π rad/s × period` stops the robot. A stop needs `reset()`. On URSim, `reset(unlock_protective_stop=True)` also unlocks a controller protective stop through the dashboard; that is **test/simulator only**, because on a real cell unlocking is an operator action.
- **A move is verified, never assumed.** `wait()` checks the robot actually arrived (1e-4 rad, or 1e-5 m for a pose target) and raises `MoveFailed` otherwise. URSim also refuses to send a movej unless the robot mode is RUNNING. The mocks have `motors_on=False` and reject motion.
- **`stream()` requires an idle robot.** A queued or running move raises `RobotBusy` ("call wait() first").
- **Missed cycles are counted on every streaming adapter.** URSim reads the newest RTDE package each cycle, counts skipped controller cycles from the timestamp gaps, and stops after more than 5 in a row (declared as `on_miss="stop"`, `max_consecutive_misses=5`; the field was `late_replies_allowed` until step 9b). The KUKA mock stops after more than 3 late replies. The lockstep sim waits for the policy (`on_miss="wait"`), but counts every cycle where the policy took longer than the period.
- **URSim client:** the `ur_rtde` wheel installs on macOS arm64 and its receive side works, but `RTDEControlInterface` times out ("Failed to start RTDE data synchronization") on PolyScope 5.26 under emulation. So: a ~100-line RTDE v2 client (upper registers 24–29), with URScript over the secondary port. It has no extra dependency.
- **KUKA-RSI mock:** each correction is relative to the pose at stream start, as a **split correction** `(Δt, ΔR)` (Δt added, ΔR pre-multiplied, in base). It is not a Pose, so it is never composed as one: `core.brand_formats.to_kuka_correction` / `from_kuka_correction`. Components are clamped to ±5 mm / ±5°, and `|Δt| > 6 mm` stops the robot. Our interpretations [A], not sourced: "6 mm" is the length of the clamped translation (rotation not counted), and the 5° clamp acts on the A, B, C Euler components. A late reply or an IPOC mismatch keeps the previous correction, and `max_late` (default 3) such replies in a row stop it.

## Results
Saved in `results/`: `pytest_ursim_live.txt`, `pytest_ursim_only_live.txt`, `pytest_ursim_skipped.txt`, `numbers.txt`, `capabilities.md`, `sim_step4.png`, `ursim_polyscope.png` (PolyScope Move tab after our step-4 path).

| Metric | Sim | ABB-like mock | KUKA-RSI-like mock | URSim (RTDE) |
|---|---|---|---|---|
| move_joints round trip | 0 rad | 0 rad | 0 rad | 4.4e-16 rad |
| move_pose round trip (TCP) | 2.7e-16 m | 3.8e-16 m | 3.8e-16 m | 5.8e-11 m |
| Controller pose vs our FK | 2.3e-16 m | 0 | 0 | 5.8e-11 m |
| Step-4 correct_path via interface, max waypoint error | 4.7e-16 m | 5.7e-16 m | 5.4e-16 m | 5.6e-10 m |
| Stream period, robot clock | 8.000 ms (simulated) | not streaming | 4.000 ms (simulated) | 2.000 ms, std 0 (controller stamps) |
| Stream period, PC wall | n/a (lockstep) | — | 4.000 ± 0.018 ms (`realtime=True`) | 3.00 ± 0.29 ms (emulated at ~0.67× real time) |
| Slow policy, 6 ms per cycle | 300 cycles, 0 late (the period is 8 ms); the 3× test (24 ms) counts 10/10 late | — | stop after 3 cycles: "4 late replies in a row (> 3 allowed)" | stop after 4 cycles: "6 controller cycles missed in a row (> 5 allowed)" |
| Move that cannot execute | — | motors off → `MoveFailed` (rejected) | motors off → `MoveFailed` (rejected) | power off → `MoveFailed` "robot mode POWER_OFF, not RUNNING" |
| Our reply time (median / max) | 0.24 / 0.27 ms | — | 0.09 / 0.10 ms | 0.72 / 4.8 ms (latest run; 0 controller cycles missed in 1000) |
| Late / lost input | — | 4 s without messages + a corrupt one: keeps the last target (1.9e-16 m), status idle | 4 late in a row: stop, "4 late replies in a row (> 3 allowed)" | 400 ms silent: real watchdog protective stop (C207A0), unlocked on reset |
| Correction limit | — | — | asks 8 mm → moves 5.000 mm; asks 7.07 mm → stop "> 6 mm" | — |

Capabilities per adapter: `results/capabilities.md`.

## Pitfalls hit
- **The double TCP (400 mm).** URSim's default installation TCP is 400 mm out. PolyScope showed Z = −160 mm while the flange was at +240 mm. `actual_TCP_pose` reports the controller TCP, so the adapter strips `tcp_offset`. A test sets a 400 mm controller TCP and checks that our pose does not change.
- **The watchdog fires as a protective stop.** It did not just end the program. The robot then refuses every move until the stop is unlocked, and UR refuses to unlock for about 5 s. `reset(unlock_protective_stop=True)` retries the unlock through the dashboard (test only), and the test helper uses it to clear a stop left over from an earlier run.
- **A leaked RTDE connection** left the input registers `IN_USE` for every later test. The adapter is now closed when setup fails.
- **The first RTDE cycle stamp** came from a pre-loop packet (t = 2 ms instead of 0). Stream time now starts at the first cycle.
- **A 2° rotation correction in one 4 ms cycle** is above the joint speed limit, so the RSI mock rightly stops. The test ramps it in over 10 cycles.
- **Async status** stayed `moving` after the robot had arrived. `status` is now derived from the controller.
- `ur_rtde` control does not run under emulation (see the design choices).
- **Review round 1 (two bugs, both reproduced live in independent review).** (1) After a power-off, `move_joints` returned "idle" with 0 rad moved, because the program never started and nobody checked. Now the robot mode is checked before sending and arrival is checked after. (2) A 6 ms policy on the 2 ms clock read old buffered packages and drifted more than 1 s behind the robot without ever stopping. Now it reads the newest package, counts missed cycles and stops after more than 5 in a row. Each has a contract test.

## Review notes
- **Round 1 — CHANGES REQUESTED (both reproduced live on URSim):** (1) `move_joints` reported success with the robot powered off (0 rad moved); (2) a slow policy read buffered RTDE packages and drifted > 1 s behind the robot clock without stopping. Fixed: arrival check + `MoveFailed` on every adapter, newest-package reads, missed cycles counted from controller timestamps, stop after > 5 in a row (declared in capabilities), slow-policy contract test. Also: `RobotBusy` idle check, sim counts late cycles, KUKA correction as split (Δt, ΔR) not a Pose, [A] tags, try/finally in `_stream`, LEARN wire-check wording.
- **Round 2 — APPROVED.** Live repros pass (power off / brakes on → MoveFailed; 6 ms policy stops after 4 cycles); 21 URSim tests stable 3×.
- **Carry to step 10:** `late_replies_allowed` means late replies on the KUKA mock but missed controller cycles on URSim — rename/document before reading it generically; `to_kuka_correction` doesn't validate dR; an exception in `_stream`'s finally can mask the original; if the sim becomes actuator-driven, add fault injection and settle-aware arrival check.
