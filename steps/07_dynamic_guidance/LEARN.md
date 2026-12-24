# Step 07 — Dynamic guidance (conveyor tracking): what you need to know

## 1. The idea in plain language

A part rides on a belt at 0.2 m/s. The robot must keep its tool 10 cm above one point of the part, the whole time.
- **The camera is late.** A photo is taken, then processed. The answer arrives 80 ms later. In 80 ms the part has
  moved 16 mm. If you aim where the photo says, you aim where the part *was*.
- **The camera rides on the robot.** The photo says "the part is 30 cm in front of the camera". To turn that into a
  position on the belt, you need to know where the camera was **when the photo was taken**, not where it is now.
  So we keep a short diary of robot poses (the last second) and look up the pose at the photo's timestamp.
- **The photos are noisy** (0.5 mm). A **Kalman filter** averages them smartly: it believes "the part moves in a
  straight line at constant speed" and uses each photo to correct its guess of position *and* speed.
- **Predict.** With position and speed known, "where is the part now?" is just `position + speed × age`. That
  cancels the delay.
- **Move smoothly, every 8 ms.** Each tick: predict the part, compute where the tool must be, solve IK, then take one
  small, smooth step. We also tell the joints how fast the part is moving (**feedforward**), so they do not wait to
  fall behind before they move.
- **Stop safely.** If the part goes out of reach, the camera loses it, or a joint would hit a limit or a wall, the
  loop stops with a reason and the robot brakes gently.

Result: with the full method the tool error is **0.54 mm** (mean). Without prediction it is **22 mm** (close to
0.2 m/s × 105 ms image age = 21 mm), and **73 mm** without feedforward either. Be honest about one thing: a naive
camera-relative loop *with* belt-encoder feedforward already gets **5.6 mm** in steady tracking (its estimate only
freezes between images: ≈ 0.2 m/s × 28 ms). So, while locked on, latency compensation buys 5.6 → 0.54 mm; its big
value is in transients (approach, travel along a seam, speed changes), where the naive loop is tens of mm off.
With the step-3 calibrated camera mount instead of the true one, (c) is **0.90 mm** (the mount error adds a bias).

**Key math**
- Pose chain at capture time: `T_base_part(t_c) = T_base_flange(t_c) · T_flange_camera · T_camera_part(t_c)`.
  Pose history lookup: `T(t) = lerp/SLERP(T_i, T_i+1, s)`, `s = (t − t_i)/(t_i+1 − t_i)`.
- Constant-velocity model, state `x = [p, v]` (6), over Δt:
  `F = [[I, Δt I], [0, I]]`, `Q = q · [[Δt³/3 I, Δt²/2 I], [Δt²/2 I, Δt I]]` (white-noise acceleration, q = 1e-4 m²/s³).
  Update with `z = p_meas`, `H = [I 0]`, `R = σ² I`: `K = P Hᵀ (H P Hᵀ + R)⁻¹`, `x += K (z − H x)`,
  `P = (I − K H) P (I − K H)ᵀ + K R Kᵀ` (Joseph form).
- Prediction to the control time t: `p(t) = p + v (t − t_c)` (pure; the filter state stays at t_c).
- Feedforward: `q̇* = J(q*)⁻¹ [v_part; 0]`, `q̈* ≈ (J(q* + Δt q̇*)⁻¹ [v; 0] − q̇*) / Δt` (a straight Cartesian line is
  a curved joint path).
- Smoother: `a* = kp (q* − q) + kd (q̇* − q̇) + q̈*`, kp = 64, kd = 16 (critically damped, ω = 8 rad/s), then clamp
  `|a| ≤ a_max`, `|Δa| ≤ j_max Δt`, and a jerk-aware speed bound `a ≤ j (−1.5 Δt + √(2.25 Δt² + 2 (v_max − q̇)/j))`.
- Error budget: no prediction → `e ≈ v × (latency + period/2) = 0.2 × 0.105 = 21 mm`; no feedforward → PD lag
  `e ≈ (kd/kp) v = 0.25 s × 0.2 = 50 mm`.

## 2. File map and data flow

| File | What it holds |
|---|---|
| `sim/conveyor.py` | Ground truth: `Conveyor.T_base_part(t)`, `DelayedCamera` (period, latency, jitter, drops; SimCamera noise), `simulate()` closed loop with a kinematic robot |
| `control/tracking.py` | `PoseHistory`, `ConstantVelocityKF`, `JointSmoother` (PD default, Ruckig optional), `Measurement`, `TrackingConfig`, `TrackingController.step()` |
| `tests/test_conveyor.py` | Belt truth, pose history, camera timing, **capture pose vs now pose** |
| `tests/test_kalman.py` | Convergence, noise reduction, unbiased prediction, pure predict, out-of-order, gaps |
| `tests/test_tracking.py` | Loop accuracy, limits (v, a, j, q), stops (reach, vision lost, outlier, collision), determinism |
| `steps/07_dynamic_guidance/make_results.py` | numbers.txt, tracking_error.png, tracking_mujoco.png |

Data flow per 8 ms tick (`simulate` → `TrackingController.step`):

```
robot q_k ──fk──► PoseHistory.add(t_k, T_base_flange)
camera: capture at t_c (true flange, true part, noise) ──80 ms──► Measurement(t_c, T_camera_part,
                                                                  T_base_flange = history.at(t_c))
step(t_k, measurements):
  T_base_part(t_c) = T_base_flange(t_c) @ X_cal @ T_camera_part ──► KF.update(t_c, p)
  p, v = KF.predict(t_k)                      (pure)
  T_base_tool* = T_base_part_pred @ T_part_tool ──► ik_closest(q_cmd) ──► checks (limits, singularity, jump)
  q̇*, q̈* = feedforward(J, v) ──► smoother.step(q_cmd, q̇_cmd, q̈_cmd → q*, q̇*, q̈*) ──► limits / collision
  ──► setpoint q_k+1      (any failed check: stop(reason) + jerk-limited brake)
```

Reused: `core.transforms` (Pose, `pose_interpolate`), `core.ur5e` (`fk`, `ik_closest`, `jacobian`,
`near_singularities`), `sim.camera.SimCamera` (noise model), `sim.cell` (X, TCP, taught approach point, fixture),
`trajectories.joint.UR5E_LIMITS`, `planning.collision.CollisionModel` (per-setpoint check).

## 3. The 5 lines that matter (and the bug each prevents)

1. `T_base_part = T_base_flange @ T_flange_camera @ m.T_camera_part` with `T_base_flange = m.T_base_flange`
   (the pose **at capture**, from the history).
   *Bug prevented:* composing an 80 ms old image with today's flange pose. Error = camera travel during the latency:
   ~26 mm in the test where the robot turns joint 1 at 0.5 rad/s, 0.001 mm with the capture pose.
2. `p, v, _ = self.kf.predict(t)` — prediction is **pure**; the filter state stays at the last capture time.
   *Bug prevented:* advancing the filter to "now" every tick, then fusing the next image (captured 80 ms ago) as if it
   were newer than the state: wrong Δt, biased velocity.
3. `if t <= self.t: return False` (KF) / the same check in `_ingest`.
   *Bug prevented:* with latency jitter an older image can arrive after a newer one. Fusing it would pull the estimate
   back in time. Dropping it is the simplest correct rule.
4. `qd_goal = np.linalg.solve(jacobian(q_goal), [v_part; 0])` (+ the q̈* line).
   *Bug prevented:* a pure position servo must fall behind to move at all: (kd/kp)·v = 50 mm of lag at 0.2 m/s.
   q̈* removes the last ~1.5 mm (the joint path of a straight line is curved).
5. `q, qd, qdd = self.smoother.step(self.q, self.qd, self.qdd, q_goal, qd_goal, qdd_goal)` — from the
   **commanded** state, with the jerk-aware speed bound.
   *Bug prevented:* re-planning from the measured state (noisy, lagging) or ignoring q̈ makes the acceleration jump at
   every re-plan (step 5: up to 25× the jerk limit). A plain `q̇ + a Δt ≤ v_max` clip overshot v_max by 1.7 %
   because the jerk limit makes a lag; the bound in the docstring fixed it (tested on a 1 rad step).

## 4. How production systems do it (and what we simplified)

- **Timestamps.** Production: the camera is hardware-triggered or PTP-synchronised; the robot pose stream comes over
  the brand interface (UR RTDE 500 Hz, KUKA RSI 4 ms, ABB EGM 4 ms, FANUC DPM/stream motion) with controller
  timestamps; the clock offset between vision PC and robot is estimated and monitored. *Here:* one simulated clock,
  exact timestamps.
- **Conveyor speed.** Production often has a **belt encoder** (or the robot's conveyor tracking option): speed is known
  and vision corrects position only. *Here:* the KF estimates velocity; a `belt_velocity` option shows the encoder
  case (row b').
- **Filter.** Production: often per-axis filters with outlier gating (Mahalanobis test on the innovation), orientation
  filtered on SO(3), sensor latency calibrated. *Here:* 3-D CV filter on position; orientation SLERP-averaged (a belt
  does not rotate the part); outlier gate only via the IK goal-jump check.
- **Motion.** Production streams to the robot controller, which adds its own interpolation/filter delay (UR servoj
  lookahead, KUKA RSI correction mode); that delay is measured and added to the prediction horizon
  (`command_latency`, 0 here because our sim robot follows exactly). Joint limits and protective stops are also
  enforced by the robot controller.
- **Real time.** Production: C++ in an RT thread, no allocation, lock-free handover from the vision thread
  (step 8). *Here:* Python; 1.52 ms mean, 2.14 ms p99, 2.35 ms max per tick against 8 ms with the fixture checked
  (the brake is simulated and scanned whenever the fixture is within reach of it); worst run 3.72 ms max (0.4 m/s
  towards the wall); no misses —
  but Python gives no worst-case guarantee.
- **Collision.** Each setpoint is accepted only if its whole braking path is collision-free (step-6 capsules,
  conservative advancement: from a checked point with clearance c, the next check is due after an arc bound of
  c − margin/2, so clearance ≥ margin/2 everywhere). Checking only the setpoint was NOT enough: with a box straight
  ahead, braking (≈ v_tool·(1/kd + a/j) ≈ 30 mm at 0.2 m/s) reached −3.6 mm at 0.2 m/s and −25.9 mm at 0.4 m/s.
  Now the clearance incl. braking is guaranteed ≥ 10 mm (margin/2); about 18–26 mm was observed for 0.1–0.4 m/s (box ahead, angled wall, review probes). Cheap path: skip
  the scan when clearance − Σ rho_i · (braking-distance bound at the current speed) ≥ margin. Valid only for static,
  known obstacles; the moving part and the belt are not obstacles here.

## 5. Key questions

1. **Your camera has 80 ms latency and the part moves at 0.2 m/s. What happens if you ignore it, and how do you fix
   it?** You aim 16 mm behind the part, more with the image period (21 mm at 20 Hz on average). Fix: timestamp the
   image at capture, use the robot pose at that time to get the part in base, filter with a constant-velocity model,
   predict to the time the command executes, and feed the part velocity forward. In my sim: 22 mm → 0.5 mm.
2. **Why the robot pose at capture time, if the robot follows the part anyway?** While the robot moves exactly with the
   part, the two errors cancel (that is why my naive mode was better than capture-without-prediction in steady state).
   But it is wrong whenever the robot moves relative to the part: during approach, along a seam, on a speed change.
   My test with a static part and a moving robot: 26 mm off with "now", 0.001 mm with the capture pose. Also, the
   naive loop is a delayed feedback loop, which limits how stiff the controller may be.
3. **How do you handle an image that arrives out of order or not at all?** The filter state lives at the last capture
   time. An older image is dropped (it would move the estimate back in time). A missing image just means a longer
   prediction: the covariance grows, the motion continues. If the newest image gets too old (300 ms here), stop with
   "vision lost" and brake.
4. **Why not just re-plan with Ruckig every cycle?** I tried. Ruckig is time-optimal to a target state; when the target
   keeps moving it plans bang-bang and re-decides every cycle, which became a 38 mm (mean) limit cycle here. For tracking a
   smoothly moving target, a critically damped PD with velocity/acceleration feedforward and jerk/acceleration/speed
   clamps is simpler and gave 0.54 mm. Ruckig stays the tool for point-to-point moves.
5. **What safety checks run every tick, and what happens on failure?** IK exists (else "out of reach"); the goal is
   inside the joint limits and away from singularities; the IK goal did not jump more than 0.1 rad in one tick (branch
   flip or wrong detection); the feedforward speed is below 90 % of v_max; the **whole braking path** from the next
   setpoint stays inside the joint limits (checked at the end of the stopping path, not at the next setpoint, which
   would be too late by the braking distance: before this fix a limit stop overshot by 52 mrad) **and stays
   collision-free** with the margin (before that fix, a box straight ahead was hit while braking: −3.6 mm at
   0.2 m/s, −25.9 mm at 0.4 m/s). On failure: stop with the reason and brake with the same jerk-limited smoother
   along the path that was already checked (induction: every accepted state's brake was checked). Guarantee: joint
   limits hold and clearance stays ≥ margin/2 through every stop — as long as the limits, the smoother and the
   obstacles do not change at runtime.
