# Step 02 — Kinematics (UR5e)

**Status:** done — 195 tests pass (40 new), independent review APPROVED (round 1).

This step shows how to go from a guidance target pose to safe joint angles: FK, all 8 IK solutions, the right one
for the current robot state, and reach and singularity checks, validated against MuJoCo (ROLE_MAP row 1).

## Goal
FK, analytical IK with all 8 solutions, closest solution, Jacobian, singularity detection (wrist, elbow, shoulder).

## Where the code lives
- Source: `core/ur5e.py` (kinematics), `sim/scene.py` (MuJoCo, kinematic mode), `robots/ur5e/` (Menagerie model + LICENSE)
- Tests: `tests/test_ur5e.py` (34), `tests/test_scene.py` (6)
- Run: `pytest tests/test_ur5e.py tests/test_scene.py -q`; results: `python steps/02_kinematics/make_results.py`

| Sub-step | Commit | What |
|---|---|---|
| 2a | DH + FK | official UR5e DH table, `fk` → `Pose(base, flange)`, optional `T_flange_tool` |
| 2b | IK | `ik_all` (≤ 8 solutions + reasons), `ik_closest` (unwrap toward current, joint limits), `UnreachableError` |
| 2c | Jacobian | geometric J of the flange in base frame, `singularity_margins`, `near_singularities` |
| 2d | MuJoCo | Menagerie UR5e in `robots/ur5e/`, `UR5eScene`, frame offsets, FK = MuJoCo test, offscreen render |
| 2e | Results + docs | `numbers.txt`, screenshots, LEARN.md, this README |

## Design choices
- **Plain functions + a frozen `DH` dataclass, not a robot class hierarchy.** FK/IK take the DH table as a
  parameter. This lets the MuJoCo test run with the Menagerie's rounded lengths and the robot run with official
  (later: calibrated) values, with no second implementation.
- **Analytical IK (Hawkins), not numeric.** It is exact (1e-12), fast, returns *all* branches, and needs no
  initial guess. Numeric IK (damped least squares) finds one solution near the seed and can silently switch branches.
- **`ik_all` returns `(Q, notes)`; `ik_closest` raises `UnreachableError` with the notes.** "Why is there no
  solution" (θ3: too far; θ1: inside the d4 cylinder; θ5) is what an application engineer needs on site.
- **Closest = min of max |Δq|** after unwrapping each joint by 2πk toward the current joints, within ±2π.
  Max |Δq| sets the synchronized move time. Unwrapping prevents 360° unwinds near ±π.
- **Wrist singularity:** snap θ5 to 0/π (one branch instead of two rounding twins), θ6 = current θ6.
- **Jacobian in base frame at the flange origin**, stated in the docstring and pinned by tests (joint 1 column = (0,0,1),
  joint 6 linear column = 0). Singularity margins come from the closed-form `det J = a2 a3 s3 s5 ρ`, also pinned by a test.
- **Frames vs MuJoCo:** world = DH base. The Menagerie body "base" is ROS `base_link` = Rz(180°) from it
  (`T_BASELINK_BASE`). The `attachment_site` is the flange (`T_FLANGE_SITE` = identity, but explicit).
  `T_world_base` is read from the model, so moving the robot in the step-10 scene keeps working.
- **Kinematic mode only:** `set_joints` writes qpos and calls `mj_forward`, with no `mj_step`. Joint qpos addresses are looked
  up by name, so step 10 can add free bodies (part, conveyor) before the robot.
- **Model vendored, not `robot_descriptions`:** the 20 meshes + MJCF + LICENSE live in `robots/ur5e/` (unmodified,
  provenance in `SOURCE.txt`). Nothing is fetched at runtime and nothing is written outside the repo.

## Results
Saved in `results/`: `pytest_2a..2d.txt`, `pytest_all.txt`, `numbers.txt`, `ur5e_home.png`, `ik_8_solutions.png`.

| Metric | Value | Notes |
|---|---|---|
| FK vs MuJoCo flange (Menagerie DH) | 6.9e-16 m, 1.2e-15 rad max | 1000 random q in [-2π, 2π]⁶ |
| Official DH vs Menagerie model | 0.96 mm mean, 1.47 mm max | rounded model lengths; same order as per-robot calibration |
| FK∘IK round trip | 6.5e-13 m, 5.8e-12 rad max | over ALL solutions of 10 000 random poses |
| Current q found among IK solutions | 10 000 / 10 000 | |
| Solution count | 8: 76%, 6: 5%, 4: 15%, 2: 3% | fewer = branches out of reach |
| IK time (Python) | 139 µs `ik_all`, 172 µs `ik_closest` | laptop, not real-time code |
| Jacobian vs finite differences | 2.3e-10 max | central differences, h = 1e-6 |
| σ_min(J) at elbow / wrist / shoulder singularity | 5e-17 / 5e-17 / 7e-17 | generic pose: 0.20 |
| IK target → MuJoCo flange | < 1e-9 m and rad | `test_ik_target_reached_in_mujoco` |

![8 IK solutions](results/ik_8_solutions.png)

## Pitfalls hit
- **Menagerie "base" body is ROS base_link (180° about z).** With q = 0, our FK already matched the MuJoCo site. The
  rotated body is the mesh frame, not the kinematic base. Pinned in `test_dh_base_is_mujoco_world_and_base_link_is_turned_180`.
- **Model lengths ≠ datasheet** (d1 0.163 vs 0.1625, d4 0.134 vs 0.1333, d5/d6 0.1 vs 0.0997/0.0996): a 1.5 mm gap that
  would have failed a 1e-6 test. Solved by making DH a parameter, not by tolerating mm.
- **Wrist singular branch duplicates:** ±θ5 with θ5 ≈ 1e-8 gave two "different" solutions. Fixed by snapping θ5.
- **Wrong expectation in my own limits test:** near the +2π limit, the closest legal solution is another IK branch,
  not the same branch unwound. The test now checks the real property: within limits, reaches the pose, max move < π.
- **Offscreen framebuffer** defaults to 640×480. It is raised in `UR5eScene.__init__` so the vendored XML stays untouched.

## Review notes
**APPROVED, round 1**, no blocking issues; claims re-measured independently.
Carry into later steps:
- **Step 10:** two DH tables — sim must use `MENAGERIE_UR5E_DH` (FK/IK default to official `UR5E_DH`; forgetting `dh=` is a silent ~1.5 mm error). Store the table (and joint limits — Menagerie elbow is ±π) on the scene and take them from there.
- Wrist-singularity snap (|sin θ5| < 1e-6) costs up to ~1e-6 rad (now stated in LEARN).
- Step 7: near θ5 = 0 joint speeds grow ~1/sin θ5 — add a per-cycle Δq / joint-velocity check.
- Minor: r < 1e-12 reason is "inside d4 cylinder", not "shoulder singularity"; duplicate-solution tol 1e-9 → ~1e-6; reject current joints outside limits.
