# Step 05 — Trajectories: what you need to know

## 1. The idea in plain language

Step 4 gives a list of joint waypoints. A robot cannot jump between them. It needs a **setpoint every controller
cycle** (8 ms on a UR at 125 Hz, 2 ms at 500 Hz), and those setpoints must never ask a joint for more speed,
acceleration or jerk than allowed. A **profile** is that timing law.
- **Trapezoid:** accelerate at a_max, cruise at v_max, brake at a_max. It is time-optimal for (v, a) limits. If the move is
  short, v_max is never reached and the trapezoid becomes a **triangle**. The acceleration jumps, so the jerk is
  infinite at 4 instants. That shakes the arm and the payload and excites the structure.
- **S-curve:** the acceleration also ramps at j_max (7 constant-jerk phases). Smoother, slightly slower: +10 % for a 1 rad
  move, up to +100 % for tiny moves, where the jerk dominates.
- **Synchronisation:** all 6 joints must start and stop together. Otherwise the TCP traces a weird dog-leg.
  We plan ONE scalar profile s: 0 → 1 and move every joint as q0 + s·Δq. That is a straight line in joint space, and the
  slowest joint sets the time.
- **Re-targeting:** the target changes while the robot moves (step 7: the part on a conveyor). The new plan must start
  from the **current position and velocity**, braking first if needed. Re-planning from rest would put a velocity
  jump on the robot.

**Key math**
- Trapezoid, rest to rest, distance D:
  - Peak speed `v_p = min(v_max, √(a·D))`.
  - Ramps of `v_p/a`, cruise of `(D − v_p²/a)/v_p`.
  - `T = D/v + v/a` (cruise case), `T = 2√(D/a)` (triangle).
- Trapezoid from a start speed u0 toward the target:
  - `v_p = min(v_max, √(a·D + u0²/2))`.
  - If u0 points away, or the stop distance `u0²/2a > D`: brake to rest first (an overshoot), then plan from rest.
  - If u0 > v_max: ramp DOWN to v_max first.
- S-curve, 0 → v:
  - `Tj = a/j`, `Ta = v/a − a/j` if `v ≥ a²/j` (a_max reached).
  - Otherwise `Tj = √(v/j)`, Ta = 0.
  - Distance of accel + decel = `v·(2Tj + Ta)`.
  - If that exceeds D, v_max is never reached. Closed form: `v = (−a²/j + √(a⁴/j² + 4aD))/2` (a_max reached), and if then
    `v < a²/j`, `v = ∛(jD²/4)` (a_max not reached either).
- Sync on the line q = q0 + s·Δq: joint i needs `|Δq_i|·ṡ ≤ v_i`, so the scalar limits are
  `v_s = min_i v_i/|Δq_i|` (same for a, j). The scalar problem is the same 1-D problem with D = 1.
- Stretch to a given T (multi-joint re-target): lower the cruise cap until the duration equals T. Bisection
  works because the duration falls monotonically as the cap rises (derivative `1/a − K/c² < 0` below the free peak speed).

## 2. File map and data flow

```
control/static_guidance.correct_path (step 4) ──► GuidanceResult(accepted, q_path, reason, transfer_step)
                                                                   │
trajectories/profiles.py                                           ▼
  Profile1D(p0, v0, p_end, segments=((dt, a_start, jerk), ...))  .sample(t) -> p, v, a, j
  trapezoid(p0, p1, v_max, a_max, v0=0)          rest-to-rest or from a moving start
  trapezoid_with_duration(..., T, v0)            same, stretched to T (bisection on the cruise cap)
  scurve(p0, p1, v_max, a_max, j_max)            rest-to-rest, 7 segments, closed form
trajectories/joint.py
  UR5E_LIMITS = JointLimits(v, a, j)             configuration (50 % datasheet speeds)
  line(q0, q1, limits, kind)  ──► JointTrajectory   synced straight line (one s-profile, scaled by Δq_i)
  retarget(q, qd, q_target, limits, joint_limits) ──► JointTrajectory   per-joint trapezoids stretched to max T
  waypoints(q_current, q_path, limits, kind) ──► ChainedTrajectory   transfer + one `line` per segment, stop at each
  sample_fixed_rate(traj, dt=0.008) ──► t, q, qd, qdd   the setpoint stream for the controller / MuJoCo
```
Step 10: `res = correct_path(...)`, then `if res.accepted: t, q, *_ = sample_fixed_rate(waypoints(q_now, res.q_path))`,
and send `q[k]` every 8 ms. Step 7 calls `retarget(q_cmd, qd_cmd, q_new)` when the vision target moves.

## 3. The 5 lines that matter (and the bug each prevents)

1. `if v != 0.0 and (v * (p1 - p) < 0 or abs(d_stop) > abs(p1 - p)):` → brake first (`profiles.trapezoid`).
   *Bug prevented:* re-planning as if the robot could turn around instantly. With v0 pointing away (or too fast to
   stop in time), the naive formula gives a negative or complex ramp time, or silently overshoots with
   an acceleration above a_max.
2. `vp = min(v_max, np.sqrt(a * dist + u0**2 / 2))` → the triangle case.
   *Bug prevented:* on short moves, assuming v_max is reached gives a **negative cruise time**. The robot overshoots, or
   the profile asks for more than a_max to stop.
3. `if v * j < a * a: v = np.cbrt(j * dist**2 / 4)` → the "a_max never reached" S-curve case.
   *Bug prevented:* for tiny moves (0.01 rad), `Ta = v/a − a/j` goes negative, the segments overlap, and the jerk or
   acceleration limit is broken exactly on the small seam corrections guidance produces most often.
4. `v_s, a_s = np.min(limits.v[moving] * inv), np.min(limits.a[moving] * inv)` → sync on normalised limits (`joint.line`).
   *Bug prevented:* a path shape nobody can predict. Stretching each joint to the slowest joint's T on its own
   (time sync, as `retarget` does) is also limit-safe, because each joint is re-planned with its own limits. But each
   joint then has its own phase times, so the path bends in joint space, and the TCP sweep you collision-check
   (step 6) is not the one the robot runs. One shared s(t) gives a predictable straight line and one profile to
   compute instead of six. The price: up to 8.7 % more time with `UR5E_LIMITS` (§5 Q2). `moving` also avoids a
   divide-by-zero for joints that do not move.
5. `t[-1] = max(t[-1], T)` in `sample_fixed_rate`, and `after → p_end` in `Profile1D.sample` → the setpoint stream ends ON the target.
   *Bug prevented:* `np.arange(0, T, dt)` drops the last sample (and `ceil(T/dt)·dt` can land 1e-9·dt before T). The robot then stops up to v·dt short, and
   float integration leaves an error of about 1e-15. Guidance then reports mm errors that are really sampling artefacts.

## 4. How production systems do it (and what we simplified)

- **The robot controller owns the final profile.** On FANUC, ABB, KUKA and Yaskawa, a guidance system often sends **targets**
  (corrected poses or offsets) and the controller's own planner (with its own dynamics model, payload and blending)
  moves there. Our profiles matter where the guidance system **streams** setpoints itself: UR RTDE `servoj` at 125/500 Hz,
  KUKA RSI (4 ms), ABB EGM, FANUC DPM/stream motion. There every cycle must be limit-safe and continuous, or the
  controller faults ("joint speed exceeded", "position deviation").
- **Online trajectory generation** in production: Ruckig-class algorithms (jerk-limited, from any state including the
  acceleration, time- or phase-synchronised, ~µs per plan in C++), called **every cycle** with the newest target.
  Ours: trapezoid only for re-targeting, Python, 0.67 ms mean / 0.70 ms p99 / 0.80 ms max per plan (1000 calls).
  - **Our trapezoid does not beat Ruckig.** In the re-target demo ours takes 0.779 s and jerk-limited Ruckig 0.862 s,
    but Ruckig with jerk → ∞ (1e7) also gives 0.779 s: the 0.083 s gap is purely the jerk limit.
  - **The re-target ignores the current acceleration.** Re-targeting from a moving S-curve steps q̈ by up to
    2·a_max. Measured over one 8 ms cycle: the base joint steps by 8 rad/s² (1000 rad/s³), **25× its jerk limit of 40**;
    wrist 2 steps by 14 rad/s² (1750 rad/s³), ~22× its limit of 80. After that, the
    trapezoid re-target has infinite jerk at every switch. For step 7 (re-plan every cycle on a conveyor), use Ruckig
    with (q, q̇, q̈), or at least rate-limit the commanded acceleration; otherwise the wrists will visibly jerk.
  - **Python is not hard real-time.** Garbage-collection pauses and per-call allocation make the worst case
    unbounded in principle; the p99 above is from a quiet laptop. A 2 ms (UR 500 Hz) or 4 ms (KUKA RSI) loop needs a
    measured worst-case budget, so the re-plan runs in C++ with no allocation (step 8) or outside the control thread.
  The cross-check tests show our durations equal Ruckig's to 1e-6 where the problems coincide.
- **Limits come from the application**, not the datasheet: payload, cable dress, the TCP speed allowed near people
  (ISO/TS 15066 for UR collaborative cells), and the controller's own safety limits (UR's safety configuration caps
  joint speed independently). We use 50 % of the UR5e datasheet speed (180 °/s on all six joints, so 90 °/s; the
  180/180/180/360/360/360 split is the UR3e) and chosen a, j: **configuration, not truth**.
- **Simplifications:**
  - Stop at every waypoint (no blending or corner rounding; a real seam is blended or done as a Cartesian linear move).
  - Joint-space lines (the TCP leaves the 4 cm Cartesian seam by 0.54 mm).
  - Kinematic limits only (no torque or dynamics model).
  - No acceleration in the re-target start state.
  - No collision check of the transfer move (step 6).

## 5. Key questions

1. **Trapezoid or S-curve, and what does the S-curve cost?**
   - The trapezoid is time-optimal for v and a, but its acceleration steps are infinite jerk. That excites
     vibration, makes the payload slip, and wears the gearboxes.
   - The S-curve bounds the jerk. It costs about one ramp time a/j extra on long moves (+0.1 s, +10 % for 1 rad here).
     On tiny moves it costs relatively more (+100 % at 0.01 rad), because the jerk phases dominate.
   - On a vision-guided line most corrections are small, so I tune j_max with the cycle-time budget in mind.
2. **How do you synchronise 6 joints, and is the result time-optimal?**
   - Plan one scalar s(t) with limits `min_i limit_i/|Δq_i|`, and set q = q0 + s·Δq. All joints start and stop
     together, the path is a straight line in joint space, and no joint exceeds its limits.
   - It is time-optimal **for that straight line**. Without the straight-line constraint (Ruckig "time sync"), it can be
     faster. T equals the slowest joint alone only when v:a:j has the same ratio on every joint. Our `UR5E_LIMITS`
     (same v, wrists accelerate 2× faster) give equal T in 66 % of 1000 random moves and at most +8.7 %;
     arbitrary per-joint limits up to +21 %. Ruckig's phase sync gives the same straight line where it can, and
     otherwise falls back to a bent, time-synced path (the cross-check test shows both cases).
3. **The target moves while the robot is moving. What do you do?**
   - Re-plan from the **current commanded state** (q, q̇, ideally q̈), not from rest and not from the noisy measured state.
   - If a joint moves away from the new target, or cannot stop in time, brake first at a_max, then go.
   - Keep position and velocity continuous at the switch (the test checks both).
   - Check that the braking overshoot stays inside the joint limits; `retarget` raises otherwise.
   - In production, do this every cycle with a jerk-limited OTG such as Ruckig.
4. **Why does it matter that the last setpoint is exactly the target, and how do you test limits?**
   - Sampling with `arange(0, T, dt)` drops the final point, and float integration drifts. Both show up as fake
     guidance error. We return p_end exactly from T on, and sample up to ceil(T/dt)·dt.
   - To test limits: sample densely, compare against the limits with a tiny tolerance, then **integrate the acceleration
     numerically** and compare with the velocity and position (independent of the closed form). Also cross-check
     durations with Ruckig (1e-6).
5. **The UR controller says "joint speed limit exceeded" during a streamed guided move. How do you debug it?**
   - Log the commanded setpoints. Compute Δq/dt per cycle and compare with the controller's limits, which may be lower:
     the safety config, or a reduced mode near a person.
   - Then check:
     - the planner's limits match the controller's;
     - dt matches the real cycle time (planning at 2 ms but streaming at 8 ms multiplies the speed by 4);
     - there is no re-plan from rest while moving (a velocity jump);
     - there is no IK branch flip between waypoints (step 4's jump check), and no wrist singularity (step 2: q̇ ~ 1/sin θ5).
