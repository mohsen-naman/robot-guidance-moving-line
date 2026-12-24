# Step 07 — Dynamic guidance (conveyor)

**Status:** done — 380 tests pass (39 new), independent review APPROVED (round 3, extra round).

This step shows how to track a part on a moving line with a delayed, noisy eye-in-hand camera: capture-time robot pose,
Kalman filter + prediction, a fixed-rate loop with feedforward, and clean safety stops (ROLE_MAP row 6).

## Goal
Delayed and noisy measurements, capture-time robot pose, Kalman filter + prediction, fixed-rate loop with feedforward; tracking error with vs without latency compensation.

## Where the code lives
- Source:
  - `sim/conveyor.py`: `Conveyor` (`T_base_part(t)`, `velocity_base`), `demo_conveyor(speed)`, `DelayedCamera`
    (period, latency, jitter, dropped indices; SimCamera noise), `simulate(controller, conveyor, camera, duration)` → `SimLog`.
  - `control/tracking.py`: `PoseHistory`, `ConstantVelocityKF`, `JointSmoother` (`"simple"` default, `"ruckig"` optional),
    `Measurement`, `Setpoint`, `TrackingConfig`, `TrackingController.step(t, measurements)`.
- Tests: `tests/test_conveyor.py` (8), `tests/test_kalman.py` (8), `tests/test_tracking.py` (23).
- Also: `sim/cell.py: calibrated_mount(seed)` (step-3 X estimate, for step 7/10 runs).
- Run: `pytest tests/test_conveyor.py tests/test_kalman.py tests/test_tracking.py -q`.
  Results: `python steps/07_dynamic_guidance/make_results.py` (~30 s).
- Step-10 call (one tick of the real loop; the vision side stamps `Measurement.T_base_flange` from a `PoseHistory`):
  ```python
  cfg = TrackingConfig(T_part_tool, X_cal, T_FLANGE_TOOL, scene.dh, scene.joint_limits,
                       collision_model=CollisionModel(scene.dh, [fixture], margin=0.02, T_flange_tool=T_FLANGE_TOOL))
  ctrl = TrackingController(cfg, q_now)          # q_now: already near the part (transfer via plan_motion)
  sp = ctrl.step(t, new_measurements)            # every 8 ms; sp.q is the setpoint for t + 8 ms
  if sp.status == "stopped": print(sp.reason)    # robot keeps braking on later ticks
  ```

| Sub-step | Commit | What |
|---|---|---|
| 7a | sim + module | conveyor truth, pose history (lerp + SLERP), delayed noisy camera with capture-time flange stamp |
| 7b | Kalman | CV filter fused at capture time, pure prediction, out-of-order drop; acceleration feedforward |
| 7c | loop | 125 Hz controller, jerk-aware PD from the commanded state, safety stops with braking |
| 7d | results | (a)/(b)/(c) + variants, timing, workspace exit, plot, MuJoCo strip |
| 7e | docs | LEARN.md, this README |

## Design choices
- **Measurement carries the flange pose at capture time**, interpolated from a 1 s `PoseHistory` (lerp + SLERP
  between 8 ms samples). Out-of-window lookups raise: an image older than the buffer is a timing bug.
- **Filter state lives at the last capture time; prediction is pure.** No re-ordering buffer: images older than the
  state are dropped (with jitter < period this never happens; the jitter test makes it happen).
- **Position-only CV filter, orientation SLERP-averaged.** A belt translates the part; yaw tracking is not needed.
  Process noise 1e-4 m²/s³ (near-constant speed). Position noise at fusion is 0.63× raw; velocity ~3 mm/s RMS.
- **Smoother: critically damped PD + q̇*/q̈* feedforward, clamped (a, jerk, jerk-aware speed).** Chosen over Ruckig
  after measuring: Ruckig's time-optimal re-plan to a moving target chatters (38 mm mean, 64 mm max) while the PD gives
  0.54 mm. Ruckig remains an optional backend for comparison; no dependency is needed.
- **Re-plan from the commanded state** (q, q̇, q̈), never the measured one (step 5 hand-off). The jerk limit holds by
  construction, so the step-5 25× re-plan spike cannot occur (tested: max jerk ≤ j_max over every run and stop).
- **Prediction horizon = now (+ `command_latency`, 0 in sim).** The PD compares the goal with the commanded state for
  the same instant; predicting to t + 8 ms made the robot lead by v·dt = 1.6 mm.
- **Safety per tick, first failure stops:** IK exists, goal inside limits, singularity margins, goal jump ≤ 0.1 rad,
  feedforward ≤ 90 % v_max, newest image ≤ 300 ms old, and **the whole braking path from the next setpoint stays
  inside the joint limits and (optional step-6 model) collision-free with clearance ≥ margin/2**. The brake is
  simulated exactly; fast paths use a per-joint braking-distance table D(|q̇|) (worst q̈ = +a_max; 0.64 / 0.51 rad at
  v_max; valid only for the "simple" smoother within its v/a limits, tested): skip the limit scan when every joint
  is farther than D from its limits, skip the collision scan when clearance − Σ rho_i·D_i ≥ margin. Otherwise
  conservative advancement along the brake (next check after an arc bound of c − margin/2). A stop then brakes
  along an already-checked path. Holds only while limits, smoother and obstacles do not change at runtime.
- **Timing edges:** `KF.predict` refuses a time before the filter state (clock offset); `PoseHistory.at` refuses a
  time newer than the newest robot sample, and the camera WAITS until the stream covers the capture time (no
  extrapolation; at most one robot period).
- **Simulated time only**; `perf_counter` measures compute but never drives logic. One seed drives the noise.

## Results
Saved in `results/`: `pytest_7a/7b/7c/all.txt`, `numbers.txt`, `tracking_error.png`, `tracking_mujoco.png`.
Belt 0.2 m/s, camera 20 Hz, latency 80 ms, noise 0.5 mm / 0.1°, 125 Hz loop; steady state t ≥ 2 s, 5 seeds pooled.

| Variant | Mean (mm) | p95 (mm) | Max (mm) | Notes |
|---|---|---|---|---|
| (a) naive: image + flange pose now, no prediction | 56.1 | 56.5 | 56.7 | no feedforward: PD lag 50 mm dominates |
| (b) flange pose at capture, no prediction | 72.8 | 73.2 | 73.4 | = 50 mm lag + 22 mm image age |
| **(c) capture pose + KF + prediction + feedforward** | **0.54** | **0.93** | **1.33** | noise-free: < 0.01 mm |
| (a') = (a) + belt-encoder feedforward | 5.6 | 6.0 | 6.2 | estimate frozen between images ≈ 0.2 m/s × 28 ms |
| (b') = (b) + belt-encoder feedforward | 22.4 | 22.8 | 23.0 | v × (80 + 25 ms) = 21.0 mm predicted; +1.4 mm tick quantisation |
| (c) with Ruckig smoother | 37.5 | 61.1 | 64.4 | bang-bang limit cycle |
| (c) with the step-3 calibrated mount | 0.90 | 1.41 | 1.67 | X_cal off by 0.77 mm / 0.07° |

| Metric | Value | Notes |
|---|---|---|
| Capture pose vs now pose, static part, robot turning 0.5 rad/s | 0.001 mm vs ~26 mm | `test_capture_time_robot_pose_matters_when_the_robot_moves` |
| Loop compute, mode (c) incl. setpoint + braking-path collision check vs the fixture | mean 1.52 ms, p99 2.14 ms, max 2.35 ms | 2390 ticks, 0 misses of 8 ms (Python, varies per run) |
| Loop compute, worst obstacle run (wall, 0.4 m/s) | mean 2.28 ms, p99 3.51 ms, max 3.72 ms | numbers.txt, braking section |
| Loop compute near a joint limit (no obstacles) | mean 0.57 ms, p99 1.42 ms, max 1.43 ms | joint-limit stop run |
| Workspace exit, fixture checked | stop at 4.34 s: collision ahead (braking path) | part at y = 0.57 m |
| Workspace exit, no obstacles | stop at 5.21 s: feedforward joint speed above limit | part at y = 0.74 m (arm stretching) |
| Joint-limit stop (joint-1 limit = its value at t = 2 s, 0.45 rad/s) | stop at 1.88 s, max q1 = limit − 1.9 mrad | before the fix: 52 mrad past the limit |
| Limits | 0 violations of q, q̇, q̈, jerk | all loop tests, incl. stops and braking (`test_joint_limit_stop_brakes_inside_the_limit`) |
| Min clearance incl. braking, box straight ahead, 0.1 / 0.2 / 0.3 / 0.4 m/s | 20.1 / 20.8 / 20.5 / 25.6 mm | before round 3: +10.4 / −3.6 / −15.8 / −25.9 mm |
| Min clearance incl. braking, angled wall, 0.2 / 0.3 / 0.4 m/s | 20.3 / 20.6 / 20.4 mm | guarantee ≥ 10 mm (margin/2) |

**Why (a) beats (b) here:** the image is camera-relative. While the robot moves with the part, "old image + current
flange pose" puts the two motions on top of each other and they cancel. It fails whenever the robot moves relative to
the part (approach, seam travel, speed changes): see the static-part test (26 mm). So the expected "(a) worst" order
holds in that test, not in steady-state tracking. (a') with encoder feedforward gets 5.6 mm: its estimate is frozen
between images (≈ v × 28 ms). So in steady tracking latency compensation buys 5.6 → 0.54 mm; its larger value is in
transients. Prediction + feedforward is what removes v × delay.

## Pitfalls hit
- **Limit check at the next setpoint is too late** (review round 1): the stop fired with the joint at the limit and
  braking carried it 52 mrad past. Fixed by checking the end of the braking path (cheap fast path far from limits).
- **Same for collisions** (review round 2): only the setpoint was checked, so with a box straight ahead the brake drove
  into it (−3.6 mm at 0.2 m/s). My earlier "20 mm margin holds up to 0.4 m/s" came from one angled geometry and was
  wrong. Fixed by checking the whole braking path.
- **Ruckig on a moving target chatters** (38 mm): it plans a full time-optimal move to a state that is gone next cycle.
- **Plain speed clip + jerk limit overshoots v_max** (1.7 %): the acceleration cannot drop instantly. Fixed with the
  discrete bound `a ≤ j(−1.5 dt + √(2.25 dt² + 2 Δv/j))`.
- **Predicting to t + dt** made the tool lead by 1.6 mm: the PD compares with the commanded state at t.
- **No q̈ feedforward** left 1.6 mm of systematic lag: a straight belt line is a curved joint path.
- **KF process noise 1e-3** only reduced noise to 0.78×; 1e-4 gives 0.63× with no loss in this constant-speed case.

## Open (known simplifications)
- Obstacles must be static and known: the braking-path guarantee assumes they (and the limits, the smoother) do not
  change at runtime. The moving part and the belt are not obstacles.
- The braking check costs ~1 ms per tick near obstacles in Python (brake simulation ~0.8 ms + a few clearances).
- Large goal steps: the PD overshoots ~12 % on a 0.5 rad step once a_max saturates. Use the tracker only after a
  transfer (`plan_motion` + `trajectories.line`) has brought the robot near the part.
- No Mahalanobis gating of outliers (only the goal-jump check); no clock-offset estimation between vision and robot.
- Robot follows setpoints exactly (kinematic sim); a real controller adds delay → set `command_latency`.
- Python timing is not hard real-time (step 8).

## Review notes
- **Round 1 — CHANGES REQUESTED:** joint-limit stop braked 3° past the limit (checks fired only at the limit; `_brake` ignored position). Also: braking margin unquantified, (a')/(b') unexplained, calibrated X not exercised, timing guards.
- **Round 2 — CHANGES REQUESTED:** joint-limit fix verified (161 probes, 0.64 rad bound true). New blocker: braking drove into an obstacle straight ahead even at 0.2 m/s (−3.6 mm); "holds up to 0.4 m/s" came from one angled geometry. A 3rd round was added.
- **Round 3 — APPROVED:** every setpoint is accepted only if its whole braking path is inside joint limits AND collision-free (adaptive scan, ≥ margin/2 = 10 mm guaranteed; conservative skip table). Review probes (head-on, yawed plates, 2 mm plate, swing-in box) all ≥ 18 mm; max tick 3.7 ms < 8 ms.
- **Carry to step 8/10:** (1) the 8 ms step *between* two accepted setpoints is not formally covered (up to 55.6 mm arm travel at full joint speed) — accept only if clearances sum ≥ travel + margin, else sample the step; (2) cap clearance checks per tick (cost grows with travel / (margin/2)); (3) moving part is not an obstacle; (4) guarantee assumes limits/smoother/obstacles fixed at runtime; start inside margin needs a retreat move.
