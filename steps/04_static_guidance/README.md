# Step 04 — Static guidance

**Status:** done — 254 tests pass (24 new), independent review APPROVED (round 2).

This step shows how to make a taught robot path follow a part that lands differently each cycle: camera → calibrated mount → part pose → corrected waypoints, and refuse unsafe paths before sending them (ROLE_MAP row 3).

## Goal
Random part pose, camera measurement, shift a taught path (user frame), check reachability, joint limits, singularity margin.

## Where the code lives
- Source: `control/static_guidance.py`. Demo cell ground truth: `sim/cell.py`.
- Small additions:
  - `sim/scene.py`: `MENAGERIE_JOINT_LIMITS`, `scene.dh` / `scene.joint_limits`, `render(markers=...)`.
  - `sim/camera.py`: `target_frame`.
  - `core/transforms.py`: `mean_pose`.
- Tests: `tests/test_static_guidance.py` (20). Also `test_scene.py` (+2), `test_camera.py` (+1), `test_distances.py` (+1).
- Run: `pytest tests/test_static_guidance.py -q`. Results: `python steps/04_static_guidance/make_results.py` (~2 s).
- Step-10 call:
  `correct_path(T_base_part_measured, taught_path, q_current, dh=scene.dh, joint_limits=scene.joint_limits, T_flange_tool=...)`
  `-> GuidanceResult(accepted, q_path | None, reason, transfer_step)` (a NamedTuple).
  Options: `max_offset=(0.08, rad(20))` plausibility, `max_joint_step=rad(60)`, `max_transfer_step=None`.

| Sub-step | Commit | What |
|---|---|---|
| 4a | sim limits + camera + markers | Menagerie limits in one place (pinned to the XML by a test), `SimCamera(target_frame="part")`, render markers |
| 4b | guidance | `teach_path`, `measure_part_pose`, `correct_waypoints`, `offset_in_base`, `correct_path` with all checks; `mean_pose`; `sim/cell.py` |
| 4c | results | 100 realistic + 100 stress placements, error split, plot, MuJoCo screenshot |
| 4d | docs | LEARN.md, this README |

## Design choices
- **Waypoints are stored in the part frame** (`T_part_tool_k`), not as base targets plus an offset.
  - Correcting is then a single product, `T_base_part @ T_part_tool_k`, and the frame checker guarantees the order.
  - The offset view `D = T_base_part @ T_base_partref⁻¹` (a `T_base_base`, applied on the left) is provided too, for explaining and for brand interfaces that take a user-frame shift. A test proves both views equal.
- **The reference pose and the measured pose are both the frame `"part"`**: one rigid frame, two placements. This makes `T_base_part @ T_base_partref.inv()` a well-formed `T_base_base`, while `T_base_tool @ D` raises.
- **`dh`, `joint_limits`, `T_flange_tool` are required keyword arguments.** This answers the step-2 review: a silent DH or limits default is a silent mm error, and a silent TCP default is a 10 cm error.
  The sim values live once, on `sim/scene.py` (`scene.dh`, `scene.joint_limits`), and a test pins them to the Menagerie XML.
- **Chained IK** (`ik_closest` seeded with the previous waypoint's joints) keeps the path on one branch.
  - A max joint step of 60° **between consecutive waypoints** catches branch flips.
  - The move from `q_current` to the first waypoint is a transfer move: it only seeds the branch. Steps 5 and 6 plan it.
- **All or nothing.** Any failed check returns `(False, None, "waypoint k (name): <check>: <detail>", ...)`. There is no partial path.
  Checks, in order:
  - plausibility: the part is within `max_offset` (8 cm / 20°) of the reference, otherwise it is a suspect detection;
  - current joints inside the limits;
  - IK exists;
  - joint limits;
  - singularity margins (step-2 thresholds);
  - joint jump between waypoints;
  - the transfer move, only if `max_transfer_step` is set. Its size is always returned in `transfer_step`.
- **The robot pose at capture** (`fk(q_meas)`, what the controller reports) is what goes into `T_base_part`. Here the robot stands still. Step 7 makes the timing matter.
- **Two ways to know the reference:**
  - (A) CAD or fixture: the true pose;
  - (B) measured by the same camera at teach time (10 shots, `mean_pose`).

  B is what a real line does, and it cancels most of the hand-eye error (see LEARN §1). `correct_path` is the same for both.
- **`mean_pose` moved to core/transforms** (SVD projection of the mean rotation). `calib.hand_eye.hand_eye_residuals` now reuses it, instead of having two copies.
- **Rejected alternatives:**
  - Stream the base-frame offset and let the controller do the IK: we could not check limits and singularity up front.
  - Numeric IK: the analytic IK from step 2 is exact and gives every branch.

## Results
Saved in `results/`: `pytest_4a.txt`, `pytest_4b.txt`, `pytest_all.txt`, `numbers.txt`, `error_split.png`, `corrected_path_mujoco.png`.
Setup:
- X_cal from step 3 (15 views, 45°): 0.77 mm / 0.070° from the truth.
- Camera noise: 0.5 mm / 0.1° per axis.
- Part placement: ±5 cm, ±15° yaw, ±2° tilt.
- Path: 6 waypoints with a 10 cm TCP.
- Error = the worst waypoint per cycle, FK of the sent joints vs the true waypoint on the true part.

| Metric | Value | Notes |
|---|---|---|
| Success rate, 100 realistic placements | **100 / 100** | reference B (camera-taught) |
| Final waypoint error (sent joints vs truth) | **0.92 mm median, 1.56 mm p95, 2.13 mm max; 0.14° / 0.30° / 0.42°** | end to end, through IK + FK |
| Split, CAD reference (A): cycle noise / calib only / all | 0.90 / 0.63 / 1.10 mm median | the calibration error lands on the part in full |
| Split, camera reference (B): cycle noise / ref-shot noise / calib only / all | 0.90 / 0.27 (constant) / **0.088** (p95 0.15) / 0.92 mm median | the hand-eye error cancels ~7×; the reference-shot noise is a fixed offset on every cycle; camera noise dominates |
| Transfer move q_meas → approach | 39° median, 44° max (mostly elbow and wrist 1) | reported in `transfer_step`, not limited by default |
| Largest joint step between waypoints | 18° median, 21° max | 60° limit |
| Offset form vs part-frame form | identical to < 1e-12 | 50 random poses, any yaw, ±17° tilt |
| Offset applied in the wrong frame (10° yaw, 2 cm) | > 5 cm wrong | right-multiplied 4×4 or part delta used as a base delta; `Pose` refuses the first |
| Stress, ±50 cm / any yaw / ±20° tilt, clamp off | 72 / 100 accepted | 26 unreachable (22 at the approach, 4 on seam points), 1 singularity (retract), 1 joint jump (seam1); no partial paths |
| Same stress set, 8 cm / 20° clamp on | 0 / 100 accepted | all "implausible offset", before any IK |

![error split](results/error_split.png)
![corrected path in MuJoCo](results/corrected_path_mujoco.png)

## Pitfalls hit
- **Joint jump from the measurement pose.** The first version applied the 60° jump check to the move from `q_current` to the approach.
  With the first measurement-pose seed (step 3's `Q_HOME`, shoulder −205°), that move exceeded 60° and every cycle was rejected. That move is a transfer move, not a path segment, so the jump check is now between waypoints only (as specified).
  With the current seed the transfer is 39° median, 44° max, mostly elbow and wrist 1; wrist 3 moves about 15°. It is reported in `transfer_step`, with an optional limit.
- **Seed matters.** Seeding the measurement-pose IK from step 3's `Q_HOME` gave a shoulder at −205° (an odd but valid branch). The classic UR home `[-180, -90, 90, -90, -90, 0]°` gives an elbow-up, wrist-down pose.
- **Results-script bug, caught by the numbers.** Swapping in the "true X" path for one variant reassigned the loop variable. The next variants silently used the wrong path, and calib-only jumped from 0.28 to 0.77 mm. Fixed with a local variable.
  The lesson: when a split does not add up, suspect the bookkeeping before the physics.
- **Review round 1: the B "calib only" 0.28 mm was mostly reference-shot noise.** It was counted in two columns. With each source switched on alone: calibration 0.088 mm, reference-shot noise 0.27 mm (constant).
  The engineering action differs: more teach shots, not a recalibration.
- **The hand-eye error does not fully cancel with a camera-taught reference.** What is left is about |E| × |part motion| (0.7 mm for a 3.6 cm / 10° move with a 2 mm / 0.3° X error). The test asserts a ≥ 4× reduction, not zero.

## Open (known simplifications)
- The 60° jump limit ignores waypoint spacing (it is not a deg-per-cm bound).
- Motion between waypoints is not checked (a seam can cross a singularity between two passing endpoints): steps 5–6.
- `ik_closest`-only: a pose whose closest branch violates a limit is rejected even if another valid branch exists (conservative).
- The transfer move from `q_current` to the approach is not planned or collision-checked (steps 5–6).

## Review notes
- **Round 1 — CHANGES REQUESTED (docs/numbers):** the camera-taught "calibration share 0.28 mm" was mostly reference-shot noise (counted in two variants). Separated: calibration-only 0.088 mm (≈7× cancellation vs 0.63 mm CAD), reference-shot noise a constant 0.27 mm → fix is more teach shots, not recalibration. Also added `transfer_step` (+ optional `max_transfer_step`), `max_offset` plausibility clamp (8 cm / 20°, before IK), LEARN corrections.
- **Round 2 — APPROVED.** Results reproducible (no diff on re-run). Notes: camera-reference "cycle noise only" row equals the CAD row by construction; 8 cm / 20° is a per-line setting, not universal; `GuidanceResult` has 4 fields — step 10 must unpack 4 or use names.
