# Step 05 — Trajectories

**Status:** done — 303 tests pass (49 new), independent review APPROVED (round 2).

This step shows how to turn checked joint waypoints into smooth, limit-safe, synchronised motion at the controller rate, and re-plan from a moving state when the target changes (ROLE_MAP row 4).

## Goal
Trapezoidal, S-curve (jerk-limited), multi-joint sync, online re-targeting from any state; compare with Ruckig.

## Where the code lives
- Source:
  - `trajectories/profiles.py`: `Profile1D`, `trapezoid` (with `v0`), `trapezoid_with_duration`, `scurve`.
  - `trajectories/joint.py`: `UR5E_LIMITS`, `line`, `min_durations`, `retarget`, `waypoints`, `sample_fixed_rate`.
- Tests: `tests/test_profiles.py` (30), `tests/test_joint_trajectories.py` (15), `tests/test_ruckig_crosscheck.py` (4, skipped without `ruckig`; installed in .venv, extra `crosscheck`).
- Run: `pytest tests/test_profiles.py tests/test_joint_trajectories.py tests/test_ruckig_crosscheck.py -q`. Results: `python steps/05_trajectories/make_results.py` (~2 s).
- Step-10 call:
  ```python
  res = correct_path(...)                      # step 4, GuidanceResult (4 fields)
  if res.accepted:
      t, q, qd, qdd = sample_fixed_rate(waypoints(q_now, res.q_path, UR5E_LIMITS), dt=0.008)
  ```
  Step 7: `retarget(q_cmd, qd_cmd, q_new, joint_limits=scene.joint_limits)` (trapezoid, ignores q̈: see Open for the jerk step; Ruckig from (q, q̇, q̈) is the proper tool).

| Sub-step | Commit | What |
|---|---|---|
| 5a | 1-D profiles | trapezoid (triangle, zero, negative, moving start, brake-first, |v0|>v_max), stretch to T, S-curve (all 4 cases) |
| 5b | multi-joint | sync straight line, re-target, waypoint chain, fixed-rate sampling, UR5e limits config |
| 5c | Ruckig | durations and states vs Ruckig 0.19.4 (S-curve, phase sync, huge-jerk trapezoid re-target) |
| 5d | results | numbers, 3 plots, MuJoCo frame strip |
| 5e | docs | LEARN.md, this README |

## Design choices
- **One representation for every profile:** a start state plus segments `(dt, a_start, jerk)`.
  - Sampling integrates the cubic per segment; the trapezoid is jerk 0 with jumping `a_start`.
  - Joint scaling (sync) is just multiplying a and j by Δq_i.
- **Sync = one scalar s(t) with normalised limits** (`min_i limit_i/|Δq_i|`), not per-joint stretching.
  - The path stays a straight joint-space line, no joint can exceed its own a or j, and joints with Δq = 0 are skipped.
  - Time-optimal for the straight line. Equal to the slowest joint alone only when v:a:j have the same ratio on all joints. Not true for `UR5E_LIMITS` (same v, faster wrist a): equal in 66 % of random moves, at most +8.7 %. That is the price of a predictable straight path; per-joint time sync (as in `retarget`) is also limit-safe but bends the path.
- **Re-target = trapezoid only**, per joint from (q, q̇), braking first if it moves away or cannot stop. All joints are stretched to the slowest T (bisection on the cruise cap; monotone).
  - The path is not straight (it cannot be with an arbitrary start velocity), and the acceleration jumps at the switch (quantified below: up to 25× j_max, base joint).
  - Jerk-limited re-targeting from (q, q̇, q̈) is Ruckig's job; we cross-check durations only.
  - Optional `joint_limits` makes it raise if a braking overshoot leaves the joint range.
- **Stop at every waypoint** in `waypoints` (no blending): exact and simple, but slower than a blended path. Blending and Cartesian linear seams are out of scope.
  - Joint position limits need no extra check here: rest-to-rest straight lines between in-limit waypoints stay inside the (convex) joint box.
- **Endpoint exact by construction:** `sample(t ≥ T)` returns `p_end` at rest, and `sample_fixed_rate` samples up to `ceil(T/dt)·dt`.
- **Limits are configuration** (`UR5E_LIMITS`): 50 % of the UR5e datasheet speed, which is 180 °/s on all six joints (ur_description `joint_limits.yaml`: π rad/s), so 90 °/s everywhere; a = 4 (arm) / 8 (wrists) rad/s², j = 40 / 80 rad/s³. The 180/180/180/360/360/360 °/s split is the UR3e (the round-1 review caught this mix-up).
- **Rejected alternatives:**
  - Polynomial (quintic) segments: smooth, but not limit-tight, so they are never time-optimal.
  - Re-implementing Ruckig: too big for the gain; used as an optional test oracle instead.

## Results
Saved in `results/`: `pytest_5a.txt`, `pytest_5b.txt`, `pytest_5c.txt`, `pytest_all.txt`, `numbers.txt`, `profiles_trap_vs_scurve.png`, `retarget.png`, `step4_path_joints.png`, `step4_path_mujoco.png`.

| Metric | Value | Notes |
|---|---|---|
| 1 rad base move, trapezoid vs S-curve | 1.029 s vs 1.129 s (+9.7 %) | the extra is a/j = 0.1 s on long moves |
| S-curve cost vs move size | +100 % (0.01 rad), +36 % (0.1), +15 % (0.5), +4 % (3 rad) | small corrections pay the most |
| Peak values / limits (1-D, 6-joint, re-target, step-4 path) | ≤ 1.000 everywhere | dense sampling, tests use 1e-9 relative tolerance |
| Durations vs Ruckig 0.19.4 | equal to 1e-6 (100 random S-curves; 6-joint moves where Ruckig's phase sync stays straight); trapezoid re-target vs Ruckig with j = 1e7 to 1e-4 | independent implementation; where Ruckig falls back to time sync, its bent path is faster or equal |
| Synced T / slowest joint alone | `UR5E_LIMITS`: equal in 66 % of 1000 moves, p95 1.052, max 1.087; random per-joint limits: median 1.02, max 1.21 | straight line costs time when the v:a:j ratios differ between joints |
| Mid-motion re-target (target changed at 0.61 s) | 0.779 s from the moving state (0.888 s if it were at rest) | continuous q and q̇; Ruckig with jerk → ∞ gives the same 0.779 s; jerk-limited Ruckig 0.862 s (the gap is purely the jerk limit; our trapezoid does not beat Ruckig) |
| Acceleration step at a re-target from a moving S-curve | over one 8 ms cycle: base joint 8 rad/s² step = 1000 rad/s³ = **25× its j_max (40)**; wrist 2: 14 rad/s² = 1750 rad/s³ ≈ 22× its j_max (80) | trapezoid re-target ignores q̈; infinite jerk at every later switch too |
| Re-plan time (1000 calls) | Python: mean 0.67 / p99 0.70 / max 0.80 ms; Ruckig: mean 1 / p99 2 / max 16 µs | quiet laptop; Python is not hard real-time (GC) |
| Step-4 path (transfer + 5 segments) | 3.45 s S-curve, 2.78 s trapezoid; 432 setpoints at 8 ms, last = target exactly | max per-cycle step 0.70° (8 ms), 0.18° (2 ms) |
| TCP off the straight 4 cm seam | 0.54 mm | joint-space line, not a Cartesian linear move |

![trapezoid vs S-curve](results/profiles_trap_vs_scurve.png)
![re-target](results/retarget.png)
![step-4 path joints](results/step4_path_joints.png)
![step-4 path in MuJoCo](results/step4_path_mujoco.png)

## Pitfalls hit
- **UR3e speeds used for the UR5e (review round 1).** The first version had 360 °/s wrists, so the wrists ran at 100 % of the real UR5e maximum, and the test compared the constant with itself. Now the test holds the cited datasheet values. Side effect: the limit ratios are no longer equal on all joints, so the synced line is sometimes slower than the slowest joint (66 % equal, max +8.7 %), and some Ruckig phase-sync cases fall back to time sync (the test now handles both).
- **Boundary samples of a chain** carry ~1e-16 rad/s velocity (float integration). Tests compare to 1e-12, not `== 0`.
- **Ruckig's default is time sync, not phase sync.** Our straight line equals Ruckig with `Synchronization.Phase`. Default Ruckig can be faster, because its path need not be straight.
- No GIF: `imageio` is not installed (no new system packages), so a 6-frame MuJoCo strip instead.

## Open (known simplifications)
- No blending: the robot stops at every waypoint (cycle time cost).
- Seams are joint-space lines (0.54 mm off a 4 cm Cartesian line here). A real seam would use a Cartesian linear move.
- Re-target: trapezoid only, start acceleration ignored. From a moving S-curve that is a q̈ step of up to 2·a_max (over one 8 ms cycle up to 25× j_max on the base joint, ~22× on wrist 2), and infinite jerk at every later switch. **Step 7 hand-off:** re-plan every cycle with Ruckig from (q, q̇, q̈), or rate-limit the commanded acceleration.
- Kinematic limits only; no torque, payload or dynamics model. The transfer move is not collision-checked (step 6).
- Planning in Python (0.67 ms mean, 0.80 ms max here) is fine in sim at 8 ms, but Python is not hard real-time (GC pauses). A 2 ms / 4 ms (KUKA RSI) loop needs a measured worst-case budget: C++ with no allocation (step 8).

## Review notes
- **Round 1 — CHANGES REQUESTED:** UR5e speed limits used UR3e numbers (wrists 360°/s; UR5e is 180°/s on all joints), and the test compared the constant with itself. Fixed + cited test; the "synced = slowest joint" claim was rechecked (now 66 %, ≤ +8.7 %). Also: re-target jerk spike quantified, sampling end exact, overspeed assert, planning time p99/max, LEARN fixes.
- **Round 2 — APPROVED.** Ruckig cross-check still meaningful (ours = Ruckig 1-D on the line in 300/300). Our re-target equals Ruckig at infinite jerk (0.779 s); the gap to 0.862 s is only the jerk limit. Post-approval doc-only commit 12f381c (jerk-spike attribution, infinite-jerk note, 1-D line test), checked again after approval.
- **Carry to step 7:** re-target ignores acceleration → up to 25× jerk-limit spike per re-plan; use Ruckig with (q, q̇, q̈) or an acceleration rate limit. Python planning ~0.7 ms, not hard real-time.
