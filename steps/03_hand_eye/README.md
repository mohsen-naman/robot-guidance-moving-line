# Step 03 — Hand-eye calibration (eye-in-hand)

**Status:** done — 230 tests pass (35 new), independent review APPROVED (round 2).

This step shows how to calibrate a robot-mounted camera (X = T_flange_camera) from robot poses and target observations,
know when the data cannot determine X, and judge the result on site without ground truth (ROLE_MAP row 2).

## Goal
Simulated noisy camera, solve AX = XB, error vs number and spread of poses.

## Where the code lives
- Source: `sim/camera.py` (simulated camera), `calib/hand_eye.py` (relative motions, Park–Martin, residuals, pose planning)
- Tests: `tests/test_camera.py` (5), `tests/test_hand_eye.py` (25), `tests/test_hand_eye_cv2.py` (5, optional: needs `pip install .[crosscheck]`)
- Run: `pytest tests/test_camera.py tests/test_hand_eye.py tests/test_hand_eye_cv2.py -q`; results: `python steps/03_hand_eye/make_results.py` (~70 s)
- Step-10 call: `calibrate_eye_in_hand(T_base_flange_list, T_camera_target_list) -> Pose(flange, camera)`

| Sub-step | Commit | What |
|---|---|---|
| 3a | camera | `SimCamera.observe(T_base_flange)` → noisy `T_camera_target`, seeded rng, behind-camera check |
| 3b | solver | `relative_motions` (named frames), Park–Martin `solve_ax_xb`, degeneracy checks, `hand_eye_residuals`, `plan_calibration_joints` |
| 3c | cv2 cross-check | `cv2.calibrateHandEye` PARK and TSAI; `crosscheck` optional dependency |
| 3d | results | sweeps, plot, practical residuals, MuJoCo screenshot |
| 3e | docs + review fixes | LEARN.md, this README; drop near-180° pairs, thresholds, `holdout_check`, perturbed-nominal planning test |

## Design choices
- **Park–Martin closed form, NumPy only.** It is exact without noise, needs no initial guess and is ~40 lines.
  The rotation is solved as orthogonal Procrustes on rotation vectors (SVD with a det = +1 fix). That is the same polar factor as
  Park–Martin's `(MᵀM)^(-1/2)Mᵀ`, but it can never return a reflection. cv2 is used only in an optional test.
  Its PARK rotation equals ours to 1e-13 rad on noisy data.
- **All pairs (i < j), not just consecutive ones.** This uses every station combination (as OpenCV does). Large-rotation pairs
  automatically weigh more, because |α| is larger.
- **Strict frame names** `("base", "flange")` and `("camera", "target")` on the inputs, and A = T_flange_flange,
  B = T_camera_camera checked inside. A wrong-side inverse or an inverted input list raises instead of returning a wrong X.
- **Refuse degenerate data** (`DegenerateCalibrationError`): fewer than 3 poses, no rotation, or rotation axes nearly parallel
  (σ₂/σ₁ of the stacked robot rotation vectors < 0.05, a heuristic: tan(θ/2) for two equal rotations, so about 5.7°).
  The check runs on the robot motions (exact), not on the camera noise. If the largest pair rotation is under 10°, the solver warns
  (it is still solvable, but 5° of spread gives ~8 mm).
- **Drop pairs rotated by more than 170°.** At about 180°, the sign of the rotation vector is ambiguous: noise flips β but not α,
  and that pair is the heaviest in M. The drop decision uses the exact robot rotation. If fewer than 2 pairs remain, the solver raises.
  The planner also redraws views that are more than 170° from an earlier one.
- **Camera noise in the camera frame:** rotation as a left rotvec ~ N(0, (0.1°)²) per axis, translation ~ N(0, (0.5 mm)²)
  per axis. These are realistic magnitudes for a 3D camera at 0.4 m. Real noise is anisotropic; it is kept isotropic here for clarity.
- **Pose planning lives in the calibration module.** It assumes a nominal (CAD) X and a roughly known T_base_target
  (taught on site). It is tested with a 2 cm / 5° wrong mount and still gives < 1.5 mm.
  - Views look at the target from a cone of half-angle `spread` around the target normal, 0.4 m away, with roll ±spread.
  - IK picks the solution closest to a seed; unreachable and near-singular views are redrawn.
  - Robot poses are then FK of the joints, i.e. what the controller would report.
- **Site check without ground truth:** `hand_eye_residuals` returns:
  - the scatter of `T_base_flange_i X T_camera_target_i` (it should equal the camera noise);
  - the AX−XB mismatch;
  - the mean `T_base_target` (useful in step 4).

  Because this check is in-sample, it reads low. `holdout_check(..., n_holdout)` fits on the first stations and scores
  the rest; use that one for a pass/fail threshold.

## Results
Saved in `results/`: `pytest_3a.txt`, `pytest_3b.txt`, `pytest_3c.txt`, `pytest_all.txt`, `numbers.txt`,
`error_vs_poses_spread.png`, `calib_poses_mujoco.png`.
Noise 0.5 mm / 0.1° per axis, 200 trials per point, medians (p95 in `numbers.txt`).

| Metric | Value | Notes |
|---|---|---|
| Zero-noise recovery | 1.5e-16 m, 4.6e-16 rad | 10 poses; tests require < 1e-9 for 5 random X and for n = 3 |
| X error, 3 / 10 / 30 poses (45° spread) | 2.55 / 0.87 / 0.45 mm, 0.26 / 0.10 / 0.05° | 1 of 200 three-pose draws refused as near-degenerate |
| X error, 5° / 20° / 45° / 60° spread (10 poses) | 8.1 / 2.0 / 0.87 / 0.65 mm, 0.83 / 0.21 / 0.10 / 0.08° | spread matters more than count |
| X error, 15 poses, 45° | 0.69 mm, 0.078° | translation error ≈ rotation error × 0.4 m target distance |
| Residual seen on site (same setup) | target scatter 0.81 mm / 0.16° rms; AX−XB 1.74 mm / 0.23° rms | in-sample; scatter ≈ camera noise (0.87 mm, 0.17°) |
| Held-out check (fit 15, score 5) | 0.94 mm / 0.19° (in-sample on the same 15: 0.82 mm / 0.16°) | the number to threshold on site |
| One 179.9° pair, 5 stations, noise | old: worst 366 mm / 180°, 17/200 > 10 mm; now: worst 4.7 mm, 0/200 | pairs > 170° dropped |
| vs cv2 PARK (noisy) | rotation identical (< 1e-9), translation < 0.5 mm apart | TSAI and PARK: same accuracy class |

![error vs poses and spread](results/error_vs_poses_spread.png)
![calibration poses in MuJoCo](results/calib_poses_mujoco.png)

## Pitfalls hit
- The frame-name guard "A and B must map a frame to itself" is **not enough**. An inverted input list
  (T_target_camera) still gives T_target_target motions. It took strict input frame names to catch it (test added).
- With only 3 random poses, a draw can be almost degenerate (σ₂/σ₁ = 0.027). The solver refuses (1/200 draws), and the results script counts these.
- **Near-180° pairs (found in review):** log(R) has an ambiguous axis sign at π. Zero-noise tests at exactly 180° passed,
  but with noise one pair corrupted X silently. Pairs over 170° are now dropped, with a noisy regression test.
- A duplicate `[project.optional-dependencies]` table in `pyproject.toml` broke pytest collection. Fixed in its own commit.
- The first noisy test, at 30° spread, gave 1.4 mm with 20 poses. That was not a bug but the spread dependence; the test now uses 45°.

## Review notes
- **Round 1 — CHANGES REQUESTED:** a station pair rotated ~180° could silently flip the camera rotation axis under noise (17/200 trials > 10 mm, worst 366 mm, no error). Fixed by dropping pairs with robot rotation > 170° (deterministic, robot data is exact) + planner avoids them; noisy 179.9° test. Also: thresholds documented, <10° spread warning, held-out check, docs framed as a simulation project.
- **Round 2 — APPROVED.** 170° cut verified conservative (no flips even at 30× noise at 169.9°). Notes for later: `holdout_check` holds out the last stations (use a seeded random split in step 10); move the near-π station helper from tests/ to sim/ if step 10 needs it.
