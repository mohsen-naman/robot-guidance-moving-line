# Step 03 — Eye-in-hand calibration: what you need to know

## 1. The idea in plain language

The camera is bolted to the flange, but nobody knows *exactly* where: the CAD bracket says one thing, the
real mount is off by millimetres and a fraction of a degree. That unknown pose is **X = T_flange_camera**.
Every part pose the camera reports goes through X before the robot can use it
(`T_base_part = T_base_flange @ X @ T_camera_part`), so an error in X becomes an error in every robot move.

To find X, park a calibration target somewhere fixed and move the robot to N stations. At each one we
record what the robot says (`T_base_flange_i`, exact enough) and what the camera says (`T_camera_target_i`, noisy).
Take any two stations i and j. The flange+camera body moved once, and both sensors saw that same motion,
each from its own point of view: the robot as A (flange-to-flange), the camera as B (camera-to-camera).
Being the same motion seen from two frames gives **A X = X B**. With at least two motions about **non-parallel**
axes, X is unique. Closed form (Park–Martin): first rotation, then translation.

**Key math**
- Relative motions (all pairs i < j):
  - `A_ij = T_base_flange_i⁻¹ · T_base_flange_j` = T_flange_i_flange_j
  - `B_ij = T_camera_target_i · T_camera_target_j⁻¹` = T_camera_i_camera_j
  - Why: the target is fixed, so `T_base_flange_i X T_camera_target_i = T_base_target` for all i. Equate i and j: `T_bf_i⁻¹ T_bf_j X = X T_ct_i T_ct_j⁻¹`.
- Rotation: `R_A R_X = R_X R_B` ⇒ `α = R_X β` with α = log R_A, β = log R_B (rotation vectors; same angle, axis seen in two frames).
  Best fit over all pairs = orthogonal Procrustes: `M = Σ α βᵀ = U S Vᵀ`, `R_X = U diag(1, 1, det(UVᵀ)) Vᵀ`.
  (Park–Martin write `(MᵀM)^(-1/2) Mᵀ` with their M = Σ β αᵀ: the same polar factor; SVD also forces det = +1.)
- Translation: `(R_A − I) t_X = R_X t_B − t_A`, all pairs stacked, linear least squares.
- Observability: a rotation about axis u leaves `(R_A − I)` blind along u. One rotation axis ⇒ X is unknown along it.
  We need ≥ 2 non-parallel axes ⇒ ≥ 3 stations. Checked (heuristically) by σ₂/σ₁ of the stacked α's: for two
  equal rotations with axes θ apart, σ₂/σ₁ = tan(θ/2), so the 0.05 threshold ≈ 5.7°.
- **Near 180° the log map is ambiguous:** at θ = π, +πu and −πu are the same rotation. α (exact) and β (noisy)
  can land on opposite signs, so α ≈ −R_X β, and that pair carries the *largest* weight in M. We drop pairs whose
  robot rotation exceeds 170° (exact data, so the choice is deterministic). Without that, one 179.9° pair gave X
  off by 366 mm / 180° in the worst of 200 trials, with no error raised.
- Error scaling seen in the results: rotation error ~ σ_cam_rot / (rotation spread). The translation error is mostly
  that rotation error leaking through `R_X t_B`. The camera moves on a sphere of radius d = 0.4 m around the target, so
  |t_B| ≈ 2d·sin(θ/2) while |R_A − I| = 2 sin(θ/2). Their ratio is d, so δt_X ≈ δθ_X · d (0.08° × 0.4 m ≈ 0.55 mm).

## 2. File map and data flow

```
T_base_target (fixed target)   X_nominal (CAD bracket)
        │                            │
        ▼  calib/hand_eye.py         ▼
  plan_calibration_joints(...) ──► Q (n×6)   look-at views, cone of half-angle `spread`, IK + singularity check
        │
        ▼  core/ur5e.fk  (robot_poses)
  T_base_flange_i  ──────────────┐
        │                        │
        ▼  sim/camera.py         │
  SimCamera.observe(T_bf_i) ──► T_camera_target_i   truth + noise (0.5 mm, 0.1° per axis), seeded rng
        │                        │
        ▼  calib/hand_eye.py     ▼
  relative_motions ──► A_ij (flange,flange), B_ij (camera,camera)   frame names checked
  solve_ax_xb      ──► R_X (Procrustes), t_X (least squares)        degeneracy check first
  calibrate_eye_in_hand(T_bf_list, T_ct_list) ──► Pose(flange, camera)   <- the step-10 call
  hand_eye_residuals(...) ──► target scatter, AX−XB mismatch, mean T_base_target   (what you see on site)
```

| File | What |
|---|---|
| `sim/camera.py` | `SimCamera(T_flange_camera, T_base_target, sigma_trans, sigma_rot, rng).observe(T_base_flange)`; raises if the target is behind the camera |
| `calib/hand_eye.py` | `relative_motions`, `solve_ax_xb`, `calibrate_eye_in_hand`, `hand_eye_residuals`, `holdout_check`, `plan_calibration_joints`, `robot_poses`, `DegenerateCalibrationError` |
| `tests/test_camera.py` | 5 tests: zero-noise loop closure, noise statistics, seeding, behind camera, wrong frames |
| `tests/test_hand_eye.py` | 25 tests: A/B frames and count, AX = XB exact, wrong order breaks it, inverted inputs rejected, zero noise 1e-9 (5 random X), 3 poses suffice, noise sub-mm, more poses help, degenerate cases, residuals, planning, near-180° pair with noise, small-rotation warning, held-out check, planning with a 2 cm / 5° wrong CAD mount |
| `tests/test_hand_eye_cv2.py` | 5 tests vs `cv2.calibrateHandEye` (PARK, TSAI); skipped without cv2 |
| `steps/03_hand_eye/make_results.py` | sweeps → `numbers.txt`, `error_vs_poses_spread.png`, `calib_poses_mujoco.png` |

## 3. The 5 lines that matter (and the bug each one prevents)

1. `A = T_base_flange_list[i].inv() @ T_base_flange_list[j]` and `B = T_camera_target_list[i] @ T_camera_target_list[j].inv()`
   (`relative_motions`). The classic hand-eye bug: invert on the wrong side and B becomes a motion of the
   *target* frame. It still looks like a valid rigid motion, the solver still returns something, and X is off
   by centimetres (`test_wrong_order_breaks_ax_equals_xb`: > 1 cm mismatch).
2. `if (A.parent, A.child) != ("flange", "flange") or (B.parent, B.child) != ("camera", "camera"): raise`, plus the strict
   input frames `ROBOT_FRAMES = ("base", "flange")` and `CAMERA_FRAMES = ("camera", "target")`. A wrong-side product gives
   (base, base) or (target, target), and named frames catch it. An *inverted input list* (OpenCV's `target2cam` vs `cam2target` confusion) still gives
   frame-to-itself motions, so only the strict input names catch that one.
3. `if s[1] / s[0] < MIN_AXIS_SPREAD: raise DegenerateCalibrationError(...)`. With rotations about one axis
   (e.g. only wrist 3 turning, a very tempting "calibration routine"), X along that axis is unobservable.
   Least squares would still return a number, built from noise. Refusing is the only honest answer.
4. `D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])`. Without it, Procrustes can return a reflection
   (det = −1) on noisy or near-degenerate data. `Pose` would then raise far from the cause, or worse, a mirror-image
   camera frame would get into the chain.
5. `keep = np.linalg.norm(alphas, axis=1) <= MAX_PAIR_ANGLE` (`solve_ax_xb`, 170°). A pair rotated by about 180° has
   an ambiguous rotation-vector sign. With noise, β flips while α does not, and the heaviest pair in M pulls R_X the wrong
   way. X came out 366 mm / 180° off with no error raised. Zero-noise tests can't see this bug (exact data at exactly 180°
   happens to work), so the test uses noise. The planner also avoids such pairs, but the public API must defend itself:
   an operator rotating wrist 3 by ±90° creates exactly that pair.

## 4. How production systems do it (and what we simplified)

**In production:**
- The camera sees a real target: a checkerboard/ChArUco for 2D (PnP gives T_camera_target), or a 3D target
  (spheres, a machined part) for a 3D camera, matched in the point cloud.
- The robot pose comes from the controller at the exact image time (KUKA RSI / FANUC / UR RTDE), in the
  robot's units, converted at the boundary (step 1c).
- Closed form (Park–Martin, Tsai, Daniilidis) is only the **initial guess**. It is refined by nonlinear least squares
  that estimates X and T_base_target *together*. The cost is the reprojection error in pixels (2D) or the point-to-model
  distance (3D), weighted by the real, anisotropic noise (depth z is worse than x/y).
- Pose plans are automatic (like `plan_calibration_joints`): 15–30 views, ±30–60° of tilt, checked for reach,
  singularity and collision.
- After the solve, a **validation** step: the target-in-base scatter, plus a touch-up or verification move at
  held-out poses, reported in mm. Recalibrate if the camera is knocked or after a crash.
- Robot accuracy matters too: the robot's own error (0.1–1 mm absolute, worse with an uncalibrated robot) goes straight into A.
  Production cells may calibrate the robot kinematics as well, or keep the stations compact.

**Simplified here:**
- No images: the camera outputs the pose with isotropic Gaussian noise.
- The robot pose is exact (FK); no robot error, no timing error.
- Closed-form only, no nonlinear refinement. Most of our remaining error (0.07° with 20 poses) is simply averaged
  camera noise. With our isotropic pose noise, a refinement would gain little. It matters with real anisotropic or
  pixel-level noise, where weighting the measurements properly is the point.
- The planner assumes a nominal X and a known T_base_target. On site: CAD for X, and a rough target pose taught by jogging.
  Results use the true X as nominal; `test_planning_with_perturbed_nominal_X_still_calibrates` plans with a 2 cm / 5°
  wrong mount and still gets < 1.5 mm, because the plan only needs to keep the target in view.
- No field-of-view or collision check.

## 5. Key questions

**Q1. Write the eye-in-hand equation and say where A and B come from.**
X = T_flange_camera. For stations i and j: `A = T_base_flange_i⁻¹ T_base_flange_j`, the flange motion from the robot;
`B = T_camera_target_i T_camera_target_j⁻¹`, the camera motion seen through the fixed target. Then A X = X B.
I name every frame, so A is T_flange_flange and B is T_camera_camera, and the code refuses anything else.
Eye-to-hand (camera fixed, target on the gripper) is the same equation with the robot pose inverted.
Mixing the two up is the most common bug.

**Q2. How many poses do you need, and how should they be chosen?**
At least 3, giving two relative motions with non-parallel rotation axes. Otherwise X along the common axis is
unobservable, and my solver raises. In practice I'd use 15–20 views with large rotations (±45°) about
different axes, keeping the target in view. Results: at 10 poses, going from 5° to 45° of spread cuts the error from
8 mm to 0.9 mm. Going from 10 to 30 poses at 45° only goes from 0.9 to 0.45 mm. **Spread beats count.**
But keep each pair's relative rotation between about 10° and 170°: under 10° the solver warns (the error grows as noise/angle),
and over 170° it drops the pair (ambiguous axis sign).

**Q3. On site you don't know the true X. How do you know the calibration is good?**
The target is fixed, so `T_base_flange_i · X · T_camera_target_i` should give the same target pose at every station.
Its scatter (we get 0.81 mm, 0.16° rms) should match the camera's own noise. If it is much larger, something
is wrong: bad detections, a robot-pose timestamp mismatch, wrong units, or wrong order.
But scored on the fit stations it reads **low**, because X was fitted to them. It also hides robot errors that X partly absorbs.
So the pass/fail uses held-out stations (`holdout_check`): fit on 15, predict the target from 5 new ones.
We get 0.94 mm / 0.19° held out vs 0.82 mm / 0.16° in-sample. Then a physical verification: touch a known point.
The scatter does not shrink with more poses, but the X error does (roughly as 1/√N).

**Q4. Why is the translation error (0.7 mm) so much bigger than the camera translation noise suggests?**
Because the rotation error leaks into translation through `(R_A − I) t_X = R_X t_B − t_A`.
- The camera orbits the target at d = 0.4 m, so |t_B| ≈ 2d·sin(θ/2), while |R_A − I| = 2 sin(θ/2).
- An error δθ in R_X shifts the right-hand side by δθ·|t_B|; dividing by |R_A − I| gives δt_X ≈ δθ·d.
- With 0.08° × 0.4 m ≈ 0.55 mm, that is most of the 0.7 mm.

A better rotation (more spread), a closer target, or a joint X + T_base_target optimization reduce it.

**Q5. Park–Martin vs Tsai vs Daniilidis vs nonlinear: which do you use?**
They are all closed-form, two-step (rotation then translation) except Daniilidis (dual quaternions, simultaneous).
Park–Martin is a clean least-squares fit on rotation vectors, and it matched OpenCV's PARK rotation to 1e-13 rad in our cross-check.
On a real line I'd use a closed form only to initialize. Then I'd run nonlinear least squares on the actual
measurement error (pixels or 3D point distances), estimating X and T_base_target together, with robust weights
to drop bad detections.
