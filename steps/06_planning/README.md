# Step 06 — Planning

**Status:** done — 341 tests pass (38 new), independent review APPROVED (round 1) + post-approval safety check CONFIRMED.

This step shows how to keep corrected paths away from fixtures, the part, the floor and the robot itself. I use simple
collision shapes, a margin-bounded segment check and a deterministic RRT-Connect (ROLE_MAP row 5).

## Goal
Collision checking with simple shapes, RRT-Connect in joint space, shortcutting, deterministic seeding.

## Where the code lives
- Source:
  - `planning/collision.py`: `UR5E_CAPSULES`, `Box`, `box_signed_distance`, `CollisionModel` (`clearance`, `in_collision`, `edge_samples`, `segment_free`, `path_free`).
  - `planning/rrt.py`: `rrt_connect` → `PlanResult(ok, path, reason, iterations, time_s)`, `shortcut`, `path_length`.
  - `planning/motion.py`: `plan_motion` → `MotionPlan(ok, waypoints, reason, transfer)`, the step-10 helper.
  - `sim/cell.py` (added): `Q_PARK`, `T_BASE_FIXTURE`, `FIXTURE_HALF`, `FLOOR_Z`, `cell_obstacles(T_base_part)`.
  - `sim/scene.py` (added): `mesh_box_distances`, MuJoCo's mesh distance used for validation.
- Tests: `tests/test_collision.py` (14), `tests/test_rrt.py` (17), `tests/test_motion.py` (7).
- Run: `pytest tests/test_collision.py tests/test_rrt.py tests/test_motion.py -q`. Results: `python steps/06_planning/make_results.py` (~20 s).
- Step-10 call:
  ```python
  res = correct_path(T_base_part, taught, q_now, dh=scene.dh, joint_limits=scene.joint_limits, T_flange_tool=T_FLANGE_TOOL)
  cm = CollisionModel(scene.dh, cell_obstacles(T_base_part), margin=0.02, T_flange_tool=T_FLANGE_TOOL)
  plan = plan_motion(cm, q_now, res.q_path, scene.joint_limits, seed=cycle)
  if plan.ok:
      t, q, qd, qdd = sample_fixed_rate(waypoints(q_now, plan.waypoints, UR5E_LIMITS), dt=0.008)
  ```
  For park → measurement or retract → park, pass `q_path=[q_target]`.

| Sub-step | Commit | What |
|---|---|---|
| 6a | collision model | capsules fitted to the meshes, box/floor/self checks, margin, edge-sampling bound, cell obstacles, MuJoCo validation |
| 6b | RRT-Connect | seeded rng, step, iteration + time budgets, joint limits, clear failure reasons, random + greedy shortcutting |
| 6c | integration | `plan_motion`: check the step-4 path, direct transfer if free, else RRT; output for `trajectories.joint.waypoints` |
| 6d | results | numbers, benchmark, capsule overlay, MuJoCo frame strip; coarse-to-fine sample order in `segment_free` |
| 6e | docs | LEARN.md, this README |

## Design choices
- **Capsules in the DH link frames, run as sphere chains.**
  - 11 capsules: 1 per link, 3 for the upper arm and the forearm (housing, tube, housing), plus a 10 cm tool capsule.
    They were fitted to the Menagerie meshes in `MENAGERIE_UR5E_DH` frames, radii rounded up + 1 mm.
  - Each capsule becomes spheres with spacing ≤ r/2 and radius √(r² + (h/2)²). That is a superset, ≤ 3.1 % fatter.
    Every check is then a vectorised point distance (81 spheres, ~70 µs per configuration).
  - Rejected:
    - Menagerie's own collision capsules: up to 26 mm *thinner* than the meshes, and no base.
    - One fat capsule per link: the forearm "touched" wrist 2 in every configuration.
    - Exact capsule–box distance: more code for no safety gain.
- **One margin (20 mm).** It applies to boxes, the floor and self-collision. The edge resolution defaults to the margin.
- **Edge sampling bounded by arm motion, not by joint step.**
  - `n = ⌈Σ ρ_i|Δq_i| / margin⌉`, with ρ_i an all-configuration lever-arm bound from the DH lengths.
  - This guarantees ≥ margin/2 of true clearance between samples.
  - Samples are visited coarse to fine (by stride), so blocked segments exit early (matters for shortcutting).
- **Allowed self-collision pairs:** non-adjacent pairs, minus forearm/wrist 2 and wrist 1/wrist 3 (joined through one
  0.1 m wrist link; our padded capsules overlap there by 1–2 cm). Plus one capsule pair: the base sphere vs the upper
  arm's shoulder housing, which sit on the q1 and q2 axes, so their distance is constant for every q. The rest of
  the upper arm is checked against the base, with or without the floor check.
- **The part is an obstacle at its measured pose.** The tool may touch it (`tool_may_touch`) **only on the process
  path** (`process=True`, passed by `plan_motion` for the seam). Transfers and RRT keep the tool clear of the part
  too. The arm may never touch it. The floor ignores the base.
- **RRT-Connect, Euclidean joint metric, step 0.3 rad.**
  - It samples uniformly inside the given joint limits. Nodes inside the limits imply segments inside them (box).
  - `max_iters` defines the result; `max_time` is only a safety net, because a wall-clock cut-off breaks determinism.
    `plan_motion` defaults to `max_time=2.0` s: when it binds, success depends on the machine (step 10 may raise it
    or set None).
- **Shortcutting:** random pairs (same rng), then a greedy farthest-reachable pass. Each new segment goes through the
  same `segment_free`.
- **`plan_motion` never re-plans the process path.** The seam is checked (joint limits, collisions) and rejected if
  blocked. Only the transfer is planned: direct if free, otherwise RRT + shortcut. An empty `q_path` or a
  configuration outside the joint limits is rejected with the reason.
- **Rejected:**
  - PRM: needs pre-processing per cell, and the part moves.
  - RRT*: slower, and only asymptotically better; shortcutting gets most of the gain.
  - Planning in Cartesian space: IK branches and joint limits get messy.

## Results
Saved in `results/`: `pytest_6a.txt`, `pytest_6b.txt`, `pytest_6c.txt`, `pytest_all.txt`, `numbers.txt`, `capsules_vs_meshes.png`, `park_to_seam_mujoco.png`.

| Metric | Value | Notes |
|---|---|---|
| Capsule coverage of the meshes | every vertex inside (−1.0 to −2.0 mm) | all 7 bodies, in DH link frames |
| vs MuJoCo `mj_geomDistance` (300 configs through the wall) | 33 mesh contacts, **0 missed**; we flag 42 | conservative |
| Conservatism (MuJoCo − ours, free configs) | median 11.6 mm, 5th pct 3.4 mm, max 65 mm | 1/267 where MuJoCo was 10 mm closer: the convex hull of a long non-convex mesh |
| Check time per configuration | ours ~70 µs, MuJoCo meshes ~2.3 ms | Python, 81 spheres |
| Success, 50 random blocked pairs (upper arm at or above horizontal) | **50/50** | budget 3000 iterations, seed = pair index |
| RRT planning time | median 54 ms, p95 0.23 s, max 0.50 s | median 10 iterations, max 361 |
| RRT + shortcut time | median 0.15 s, p95 0.36 s | |
| Path length before → after shortcutting | median 7.52 → 6.31 rad (×0.87, best ×0.38) | waypoints 26 → 3 |
| Unrestricted q2 (16 pairs) | 14/16; both failures are pairs labelled "opposite sides of the floor band" | clean failure in ~1 s (1000 iterations); the label (`q2_region`, q2 > π/2) is a heuristic, not a proof that no path exists |
| Demo: park → measurement | direct line hits the wall (−21 mm); RRT 5 iterations, 27 ms; 3.78 → 3.37 rad (straight 2.18) | over the wall |
| Demo cycle timed at 8 ms | 2.93 s transfer + 3.35 s seam; min clearance **22.9 mm** over 788 setpoints | margin 20 mm |

![capsules vs meshes](results/capsules_vs_meshes.png)
![park to seam](results/park_to_seam_mujoco.png)

## Pitfalls hit
- **Menagerie's collision capsules are not conservative.** They are up to 26 mm inside the visual meshes (upper arm),
  and the base has none. Refitted from the mesh vertices.
- **One fat capsule per link made the whole C-space "in collision".** The forearm capsule (r = 9 cm) touched wrist 2
  at home. Fixed with 3 capsules for each long link and an allowed-pair list.
- **MuJoCo's mesh distance is not ground truth either.** GJK works on the convex hull of each mesh piece, which is
  fatter than a long non-convex link. We compare "no contact missed", not "always ≤".
- **The random benchmark first gave 80 %.** All 10 failures had start and goal on opposite sides of the floor band
  (upper arm pointing down, q2 ≈ π/2). With ±2π limits and no wrap, those pairs have no path. They now run as a
  separate, labelled experiment.
- **Review: the tool/part exemption applied on every move**, so a transfer could push the tool 3–7 cm into the part.
  Now it applies only to the process path (`process=True`), with a test.
- The first `segment_free` scanned linearly. Long blocked shortcut candidates cost the full scan, so shortcutting took
  longer than planning. A coarse-to-fine order fixed it.

## Open (known simplifications)
- Capsules are up to a few cm fatter than the robot. Tight cells would need finer shapes or mesh-level checks (FCL).
- The tool is a 10 cm capsule. No cable dress, gripper or held part.
- Static obstacles only, known exactly. Vision uncertainty in the part pose must be covered by the margin.
- No blending: the robot stops at every shortcut waypoint (3–4 for a transfer). Time-optimal path parameterisation
  of the whole path is out of scope.
- **The check covers the executed motion only for synchronised `line()` / `waypoints()` moves**, which follow the
  checked straight joint-space segments. `retarget()` (step 7) and any blending leave those lines.
  **Step 7/10 hand-off:** re-check their setpoints (`cm.in_collision` per setpoint, `process=True` only on the seam),
  or plan them as checked segments.
- Only the IK branch chosen by step 4 is planned to. If that goal is unreachable (other q2 region), the cycle is
  rejected; trying other branches is future work.
- Python planning (~50 ms median, 0.5 s worst here) happens once per cycle, outside the control loop.
- The "no path exists" explanation for the unrestricted-q2 failures is a heuristic label plus the floor argument
  (upper arm pointing down always hits the floor; ±2π limits do not wrap). It is not a formal proof.

## Review notes
- **Round 1 — APPROVED**, all numbers reproduced. Edge-sampling bound is a true upper bound (≥ margin/2 real clearance, also for self-collision); executed motion = checked motion for synchronised `line()` moves.
- **Post-approval safety fixes (7364db8), CONFIRMED by independent review:** tool–part contact only on the seam (`process=True`), transfers can't push the tool into the part; base/upper-arm skip narrowed to the shoulder housing (constant distance) so floorless mounts are covered; `plan_motion` checks joint limits and rejects empty paths.
- **Carry to step 7/10:** (1) on the seam the whole tool is excused vs the part, so a joint-space dip between seam points could gouge the part unseen — check tool-tip depth on seam segments or use Cartesian seam moves; (2) `retarget()` / blending leave the checked line — re-check setpoints.
