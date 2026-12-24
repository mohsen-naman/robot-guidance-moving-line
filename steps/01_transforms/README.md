# Step 01 — Transforms

**Status:** done — 155 tests green, independent review APPROVED (round 2)

## Goal
Poses, inverses, composition, conversions (quaternion, rotation matrix, rotation vector, ABB quaternion, KUKA ABC, FANUC WPR, UR), tests.

**Sub-steps**
| # | Topic | Done when |
|---|---|---|
| 1a | `Pose` with named frames; quaternion ↔ matrix | 7 tests below pass |
| 1b | Rotation vector (exp/log maps) | round trip incl. θ≈0 and θ≈π; matches SciPy |
| 1c | Euler + brand formats: ABB, KUKA ABC, FANUC WPR, UR, (Yaskawa) | known-pose tables pass; gimbal lock handled; mm/deg ↔ m/rad at the boundary |
| 1d | Distances & interpolation: angle error, pose error, SLERP | shortest path (q vs −q); midpoint tests |
| 1e | Frame graph (world, base, flange, tool, camera, user, part) | `lookup("base","part")` through a chain; missing link raises |
| 1f | Wrap-up: README, results, LEARN.md (key questions) | done |

## Where the code lives
- Source: `core/transforms.py` (1a, 1b, 1d), `core/brand_formats.py` (1c), `core/frame_graph.py` (1e)
- Tests: `tests/test_transforms.py`, `tests/test_brand_formats.py`, `tests/test_distances.py`, `tests/test_frame_graph.py`
- Run: `pytest -q | tee steps/01_transforms/results/pytest_all.txt`
- Numbers + plot: `python steps/01_transforms/make_results.py` -> `results/numbers.txt`, `results/gimbal_lock.png`
- Learning notes: `LEARN.md`

This step shows how to keep frames, units and rotation conventions right across robot brands, and prove it with tests.

## Design choices
- **Pose = (R, t, parent, child), immutable.** Frame names are checked on every `@`, so a wrong order fails at once. Rejected: bare 4x4 arrays (no frame check).
- **Quaternion (w, x, y, z) Hamilton inside; SciPy reorder in one tested function.** Rejected: Euler angles inside (gimbal lock, 12 conventions).
- **One ZYX Euler pair for KUKA and FANUC.** They are the same convention; only the order in which the angles are listed differs. Two adapters, one formula, so the formulas can't drift apart.
- **mm/deg only in `brand_formats.py`.** All other code is SI.
- **Gimbal lock: atan2 for pitch, roll from R21/R22, yaw computed *consistently* from the chosen roll; `roll = 0` only at |cos pitch| < 1e-14 (a true lock).** Reading yaw from R @ Rx(roll)ᵀ absorbs any noise in roll, so the matrix round trip stays at rounding level for every pitch. Rejected: independent yaw/roll formulas (review round 1: rounding noise amplified by 1/cos B, up to 5e-7 just above the old 1e-9 threshold). Rejected: asin (NaN when rounding gives |x| slightly above 1), "closest to previous" (needs state; belongs in a driver).
- **Angle/SLERP built on the 1b exp/log maps.** The log map's w >= 0 gives the short path for free; its Taylor branch covers tiny angles, so no separate lerp fallback is needed.
- **Frame graph is a tree (loops raise, re-add updates).** One answer per lookup, like ROS tf. Rejected: allowing loops and averaging (hides inconsistent calibrations). No timestamps yet (step 7).

## Results
Saved in `results/`: `pytest_1a.txt` … `pytest_1e.txt`, `pytest_all.txt`, `numbers.txt`, `gimbal_lock.png`.

| Metric | Value | Notes |
|---|---|---|
| Tests | 155 passed | `pytest_all.txt` |
| Brand round trip, rotation (1000 random poses each) | max 1.0e-15 | ABB 8.9e-16, KUKA 8.0e-16, FANUC 6.8e-16, UR 1.0e-15 |
| Brand round trip, translation | max 2.2e-16 m | mm<->m conversion exact enough |
| Gimbal lock B = ±90°, matrix reconstruction | ≤ 1.1e-16 | A = 40, B = 90, C = -25 -> (65, 90, 0) |
| Near gimbal lock, quaternion-built (20000 poses, B = ±(90 − 1e-16 … 1e-2) deg) | max matrix err 1.9e-14 | consistent ZYX extraction; was 4.9e-7 before review fix |
| SLERP midpoint with target given as −q | 45.000° | naive normalized blend: 135° (long way) |
| `quat_angle(q, q)` on random q | < 1e-14 rad | atan2; acos would give ~1e-8 |

## Pitfalls hit
- KUKA (A,B,C) and FANUC (W,P,R) are the same rotation but listed in reverse order; a test with the same numbers for both brands checks they give different rotations.
- At B = 90° the output angles are not the input angles. The test compares matrices and the defined combination A − C (A + C at −90°), not raw angles.
- Past B = 90° the extractor returns the equivalent (A+180, 180−B, C+180) triple. That's correct, but surprising on a pendant (see `gimbal_lock.png`).
- Euler angles must be compared modulo 360° (180 vs −180 from atan2's sign of zero).
- ABB quaternions are rounded to ~6 decimals on the controller; the adapter renormalizes those, but rejects |‖q‖ − 1| > 1e-3 (a typo or wrong field).
- Testing near-gimbal only with Euler-built matrices hid a 5e-7 error: matrices built from quaternions (the real input) have noise in every entry. Test with the input the field gives you.

## Open
- `Pose` attributes can still be reassigned (`T.parent = ...`); make it truly immutable (`__slots__` + properties or frozen dataclass) before sharing poses across threads.
- `Pose` does not re-orthonormalize R; decide who re-projects (quaternion/SVD) before long composition loops (step 7).
- No Yaskawa/Comau adapter yet; frame graph has no timestamps (step 7); no robot configuration flags.
- A commanded exact 180° turn has no unique short direction: step 5 must choose it explicitly.

## Review notes
- **Round 1 — CHANGES REQUESTED:** near-gimbal claim "< 1e-8" was false for quaternion-built matrices (worst 4.9e-7 at B = 89.99999993°): yaw and roll took independent noise. Fixed by reading yaw consistently from R·Rx(roll)ᵀ and lowering the lock threshold to |cos B| < 1e-14; now ~2e-14 everywhere, with a quaternion-based test. Also: ABB rejects non-unit quaternions, SLERP 180° caveat documented.
- **Round 2 — APPROVED.** Note for step 9: just above the threshold C can jitter (up to ~0.6°, matrix still exact); a real driver picks the solution closest to the previous one.

---

## 1a brief — Pose with named frames, quaternion ↔ matrix

**Implement** in `core/transforms.py`:
1. `quat_normalize`, `quat_multiply`, `quat_conjugate`, `quat_to_matrix`, `matrix_to_quat` (Shepperd's method).
2. `Pose(R, t, parent, child)`: `@` composition (raises `ValueError` on frame mismatch), `.inv()` (swaps frames), `.apply(points)` for `(3,)` and `(N,3)`, `as_matrix()` / `from_matrix()`, validation of R (orthonormal, det = +1).

**Acceptance tests** (`tests/test_transforms.py`):
1. 90° about z + t=(1,0,0): p_b=(1,0,0) → p_a=(1,1,0).
2. `T @ T.inv()` = identity, frames a→a, 1000 random poses.
3. Associativity on random poses.
4. `T_a_b @ T_c_d` raises `ValueError`.
5. quat → matrix → quat round trip up to sign: 1000 random + 180° cases (w = 0) about x, y, z, diagonal.
6. Agreement with `scipy.spatial.transform.Rotation` (SciPy is x,y,z,w — one explicit, tested reorder function).
7. Rejects non-orthonormal and reflection matrices.
