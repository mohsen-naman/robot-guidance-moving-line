# Step 04 — Static guidance: what you need to know

## 1. The idea in plain language

An operator teaches a path once, on one part, at one placement (the **reference**). On the line, every new part
lands a few centimetres and degrees away from that spot. Static guidance makes the taught path follow the part.
Each cycle goes like this:
1. The robot stops at a measurement pose.
2. The robot-mounted camera measures the part (`T_camera_part`).
3. The calibrated camera mount (step 3) turns that into `T_base_part`.
4. The waypoints, stored **in the part frame**, are re-expressed in base.
5. Before anything moves, every corrected waypoint is checked: IK exists, joints inside the limits, far enough from
   singularities, no branch flip between waypoints.

The answer is all or nothing. Either the robot gets the full joint path, or it gets a reject with the reason
(e.g. "waypoint 0 (approach): unreachable"). It never gets a partial path that stops half-way through a seam.

"Static" means that the part does not move while the robot works on it. Step 7 handles a moving part (conveyor).

**Key math**
- Measurement (pose of the robot **at capture time**): `T_base_part = T_base_flange · X_cal · T_camera_part`.
- Teach: the operator jogs to `T_base_tool_k` on the reference part, and we store `T_part_tool_k = T_base_partref⁻¹ · T_base_tool_k`.
- Part-frame form: `T_base_tool_k = T_base_part · T_part_tool_k`.
- Offset form: `D = T_base_part · T_base_partref⁻¹`, then `T_base_tool_k = D · T_base_tool_k_taught`.
  - Substitute the teach formula: `D · T_base_tool_k_taught = T_base_part · T_base_partref⁻¹ · T_base_partref · T_part_tool_k = T_base_part · T_part_tool_k`.
  - So the two forms are **the same product**, bracketed differently. The test checks this to 1e-12 over 50 random poses, including any yaw and ±17° tilt.
- **Which frame does the offset live in?** D maps base to base (`T_base_base`). It is a rigid motion **expressed in
  the base (user) frame**, so it multiplies the taught targets **from the left**.
  - The same motion written in the reference part frame is `D_part = T_base_partref⁻¹ · T_base_part` (= `T_partref_part`). It goes **on the right** of `T_base_partref`.
  - The two are conjugates: `D = T_base_partref · D_part · T_base_partref⁻¹`.
  - Classic bug: you compute D_part (in the part or camera frame), then add its numbers to base-frame targets (or vice versa). A pure 10° part yaw then turns every waypoint about the base origin, not about the part: the test shows > 5 cm of error.
  - On a real controller, "apply an offset in user frame `uf`" means `T_base_uf · D_uf · T_base_uf⁻¹ · T_base_target`. Here user frame = base.
- **Where the hand-eye error goes.** Write the calibrated mount as `X_cal = X · E`, where E is a small error in the camera frame. Let `M = T_camera_part · T_camera_partref⁻¹` be the part's motion as the camera sees it.
  - (A) Reference known from CAD or a fixture: `T_base_part_meas = T_base_flange · X · E · T_camera_part`. The error is first order in E, with a 0.4 m lever arm. **All of it lands on the part.**
  - (B) Reference **measured by the same camera, from the same robot pose**:
    `D_meas = T_base_flange · X · (E·M·E⁻¹) · X⁻¹ · T_base_flange⁻¹`. If the part did not move (M = I), the error is exactly zero. In general it is **bilinear**: (calibration error) × (part motion as seen from the camera).
    That motion includes the ~0.4 m lever arm: a 15° yaw moves the part by θ × 0.4 m in camera coordinates, so it is not negligible.
    The derivation is general, for any cell geometry. It holds under three conditions: the **same measurement pose** (`T_base_flange`) at teach and at run, the **same X_cal**, and a repeatable robot at that pose.
    If the capture pose changes (e.g. moved to avoid a fixture), E stops cancelling: re-take the reference shot from the new pose.
    This is why real lines teach the reference through the camera. Measured (one source switched on at a time): calibration-only error 0.63 mm (A) → **0.088 mm** (B), about 7× less.
  - **The reference shot's own noise does not cancel.** It becomes a constant offset added to every cycle: 0.27 mm here, from 10 averaged shots.
    The fix is to average more reference shots at teach time (the error falls as 1/√N). Recalibrating X does not help.

## 2. File map and data flow

```
calib/hand_eye.calibrate_eye_in_hand (step 3) ──► X_cal = T_flange_camera (≠ X_TRUE)

TEACH (once)                                     sim/cell.py: ground truth of the demo cell
  robot at q_meas (sim/cell.measurement_joints)    X_TRUE, T_FLANGE_TOOL (10 cm), T_BASE_PARTREF,
  SimCamera(..., target_frame="part").observe ×10  T_PART_TOOL_TAUGHT (approach, seam1..4, retract)
  measure_part_pose ─► mean_pose ─► T_base_partref
  teach_path(T_base_partref, jogged T_base_tool_k) ─► TaughtPath(T_base_partref, T_part_tool_k)

EACH CYCLE                                       control/static_guidance.py
  T_base_flange = fk(q_meas)  (pose AT CAPTURE)
  T_camera_part = camera.observe(...)
  T_base_part   = measure_part_pose(T_base_flange, X_cal, T_camera_part)
  correct_path(T_base_part, taught, q_current, dh=, joint_limits=, T_flange_tool=)
     └─ plausibility: part within 8 cm / 20° of the reference (max_offset)
     └─ correct_waypoints (T_base_part @ T_part_tool_k)
        └─ for k: ik_closest(seed = q_{k-1}) → limits → near_singularities → |Δq| ≤ 60° (k > 0)
  ─► GuidanceResult(accepted, q_path (n×6) | None, reason, transfer_step)   <- the step-10 call
     transfer_step = max |q_path[0] − q_current| (optional limit max_transfer_step)
```

| File | What |
|---|---|
| `control/static_guidance.py` | `TaughtPath`, `teach_path`, `measure_part_pose`, `correct_waypoints`, `offset_in_base`, `correct_path` → `GuidanceResult` |
| `sim/cell.py` | Demo cell ground truth: camera bracket, TCP, part size, reference placement, waypoints, measurement pose, `random_part_pose` |
| `sim/scene.py` | Now also `MENAGERIE_JOINT_LIMITS` (elbow ±π), `scene.dh` / `scene.joint_limits` (one source), `render(markers=...)` |
| `sim/camera.py` | `target_frame="part"`: the same simulated camera measures the part |
| `core/transforms.py` | `mean_pose` (multi-shot averaging; `hand_eye_residuals` now uses it too) |
| `tests/test_static_guidance.py` | 20 tests: forms equal, wrong-frame offset, chain closure, every reject reason (incl. implausible offset, transfer limit), no partial path, calibration cancellation |
| `steps/04_static_guidance/make_results.py` | 100 realistic + 100 stress placements, error split, plot, MuJoCo screenshot |

## 3. The 5 lines that matter (and the bug each prevents)

1. `return T_base_flange @ T_flange_camera @ T_camera_part` (`measure_part_pose`, with the frame checks on each input)
   — **Bug prevented:** a wrong inverse, i.e. passing `T_camera_flange` or `T_part_camera` by mistake. Each input's frames are checked, so the call raises instead of returning a part pose that looks plausible but sits 10 cm off.
   The robot pose must be the one **at capture time**. That does not matter here (the robot stands still), but it is the core of step 7.
2. `return [T_base_part @ T for T in taught.T_part_tool]` (`correct_waypoints`)
   — **Bug prevented:** applying the offset in the wrong frame. The waypoints live in the part frame, so a part rotation turns them about the **part**, not about the base origin.
   The offset form `offset_in_base(...) @ T_base_tool_taught` gives the same result. Right-multiplying it raises a frame mismatch.
3. `q = ik_closest(T_base_tool, q_prev, dh, T_flange_tool=T_flange_tool)` with `q_prev = q` after each waypoint
   — **Bug prevented:** a configuration flip mid-path. Solving each waypoint independently (e.g. from home) can pick a different elbow or wrist branch for neighbouring points. Chaining keeps the path on one branch.
   The TCP is applied here: forget it and every target is off by the 10 cm tool length.
4. `limit = max_joint_step if k > 0 else max_transfer_step` and then `if limit is not None and step > limit: return GuidanceResult(False, None, ...)`
   — **Bug prevented:** a 120° wrist swing between two seam points that are 4 cm apart. Every waypoint is reachable and inside the limits, yet the robot sweeps through space nobody checked.
   The move from `q_current` to the approach is a transfer move, planned in steps 5 and 6. It is limited only on request (`max_transfer_step`), but its size is always returned (`transfer_step`), so step 10 cannot send it blindly. Here it is 39° median, mostly elbow and wrist 1.
5. `def correct_path(..., *, dh: DH, joint_limits, T_flange_tool: Pose, ...)`. These are required keyword arguments, not defaults.
   — **Bug prevented:** the step-2 review trap. The official UR5e DH and the Menagerie model differ by ~1.5 mm, and the elbow limit is ±2π on the controller but ±π in the model. A forgotten `dh=` used to be a silent error; now it is a `TypeError`.
   Also important: every reject returns `q_path=None` before anything is sent. No partial path ever exists.

## 4. How production systems do it (and what we simplified)

| Production | Here |
|---|---|
| The part pose comes from a 3D point cloud registered to a CAD model (global match, then ICP). Accuracy depends on the viewpoint, part geometry and surface finish. | `SimCamera` returns the true pose plus isotropic noise (0.5 mm, 0.1° per axis). |
| The reference is taught with the camera: "take a reference shot" at a fixed measurement pose, often averaged. The offset is relative to it, so most of the calibration error cancels. | The same (path B), 10 shots averaged. Path A (CAD reference) is kept for comparison. |
| The correction is sent to the robot as a **user-frame / work-object shift** in the robot's own language: FANUC `OFFSET CONDITION PR[]` / user frame update, ABB `wobj.oframe`, KUKA `BASE`, UR `pose_trans` on a feature. Or the robot gets corrected targets streamed in. The brand's controller does the IK. | We compute the corrected **joint** path ourselves (UR5e analytic IK), which lets us check limits and singularities up front. |
| The checks run in the controller or a digital twin: reach, joint limits, singularity, collision with the cell (step 6), speed limits. Rejects become an operator message plus a retry or an "eject part" decision. | Reach, limits, singularity margins and joint jump are checked; collision is left to step 6. There is no retry: the caller decides. |
| Waypoint changes are often clamped: offsets larger than e.g. 30 mm or 10° are refused as a "wrong part / bad detection" plausibility check. | The same: `max_offset` (default 8 cm / 20°, part-origin shift and rotation angle against the reference) runs before any kinematics. |
| A wrong IK branch is avoided by teaching configuration flags (e.g. FANUC "N U T", ABB `confdata`) along with each point. | Chained closest-IK from the previous waypoint, plus a jump limit. |

**Known simplifications (open):**
- The 60° jump limit is a fixed angle, not scaled by waypoint spacing: for seam points 4 cm apart, 60° of wrist motion is already a near-singular spin. A deg-per-cm bound would be tighter.
- Motion **between** waypoints is not checked. A straight-line seam can cross a singularity even when both endpoints pass. Steps 5 and 6 handle that.
- `ik_closest` returns only the branch closest to the seed. If that branch violates a limit while another branch (or the same angle ±2π) would pass, the path is falsely rejected. This is conservative, never unsafe.

## 5. Key questions

**Q1. You measure the part 2 cm and 5° off. How do you correct a taught path, and in which frame?**
Store the waypoints in the part frame at teach time: `T_part_tool = T_base_partref⁻¹ T_base_tool`. Then use `T_base_part_new · T_part_tool`.
Equivalently, `D = T_base_part T_base_partref⁻¹` is a base-frame motion, applied from the left.
Never add (dx, dy, dθ) to base-frame targets: the rotation has to happen about the part, not about the base origin or the TCP.

**Q2. The customer says "after the correction the robot is right at the centre of the part but 4 mm off at the edges". What do you suspect?**
The error grows with distance from one point, so the rotation part of the correction is wrong. That points to an offset applied about the wrong pivot or in the wrong frame (e.g. a camera-frame yaw used as a base yaw), or to a mirrored or transposed rotation.
A translation-only error (e.g. a calibration bias) would be the same everywhere.
I would test with a pure-yaw placement: the waypoint at the part origin must not move.

**Q3. Why does teaching the reference with the camera make the hand-eye error matter less?**
The same `X_cal` and the same measurement pose appear in both the reference and the current measurement.
The offset is `T_bf X E M E⁻¹ X⁻¹ T_bf⁻¹`, where M is the part motion in the camera frame. At M = I the error E cancels exactly; in general the error is about |E| × |part motion|.
Measured here, with one error source on at a time: the calibration-only error dropped from 0.63 mm (CAD reference) to 0.088 mm (camera reference).
It does **not** cancel when the measurement pose or X_cal changes between teach and run, or with a CAD/fixture reference: then re-take the reference shot.
Beware a trap: the reference shot's own noise (0.27 mm here) is frozen into every cycle. The remedy is more shots at teach time, not a new calibration.

**Q4. All waypoints are reachable. Why would you still reject a path?**
- Near a singularity: joint speeds of about 1/margin, so a small Cartesian move spins the wrist.
- At a joint limit: it only works this cycle.
- A big joint jump between consecutive points: an IK branch flip that sweeps the arm through unchecked space.
- Plausibility: an offset much larger than mechanical tolerance suggests a wrong detection.

All checks run before sending, and the result is all or nothing. Stopping half-way through a weld or a glue seam is worse than not starting.

**Q5. Your success rate drops from 100 % to 72 % on a new line. How do you find out why?**
Look at the reject reasons first (here every reject names the waypoint and the check). In the stress run (plausibility check off), there were 26 unreachable rejects in total, and 22 of the 28 rejects of any kind happened at the **approach**. So the part lands outside the reach envelope for that path.
Fixes, in order:
- tighter part presentation (fixture or guides);
- move the robot or the reference;
- shorten the approach;
- allow a second IK branch, or rotate the tool about its axis when the process allows (a symmetric tool).

Also check that the measured offsets are physically plausible. A jump in offsets points to vision or calibration, not to geometry.
