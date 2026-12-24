# Step 06 — Planning: what you need to know

## 1. The idea in plain language

Step 4 turns a measured part into joint waypoints. Step 5 times them. Nobody has yet asked: **does the arm hit something
on the way?** Two moves were unchecked: the motion between waypoints, and the transfer from where the robot is now to
the first waypoint. This step closes that gap.
- **Collision model:** we do not test the real meshes (slow, and non-convex). Each link is wrapped in 1 to 3
  **capsules** (a segment with a radius). Checking a capsule against a box or another capsule is a few lines of math.
  The capsules are a little fatter than the robot, so the check errs on the safe side.
- **Margin:** a configuration counts as "in collision" if any clearance is below a safety margin (20 mm here), not
  only below 0. The margin covers model error, calibration error and the gap between samples (below).
- **Edge checking:** a motion is a continuous segment in joint space, but we can only test points on it. The classic
  bug is to test every 0.1 rad: a thin obstacle can sit between two samples. We pick the number of samples so that **no
  point of the arm moves more than the margin** between two samples.
- **RRT-Connect:** if the straight line is blocked, grow two random trees in joint space, one from the start and one
  from the goal, and try to join them greedily at every step. It is fast for one or two obstacles, needs no tuning
  beyond a step size, and returns *a* path, not the shortest one.
- **Shortcutting:** RRT paths zig-zag. Try to replace pieces by straight segments (random tries, then a greedy pass).
  Every new segment is checked again, so shortcutting can never introduce a collision.
- **Deterministic seed:** all randomness comes from one `np.random.default_rng(seed)`. The same inputs give the same
  path. That makes bugs reproducible and the robot's behaviour explainable on a production line.

**Key math**
- Box signed distance (point p in the box frame, half sizes h): `d = |max(|p| − h, 0)| + min(max_i(|p_i| − h_i), 0)`.
  Sphere clearance = d − R. Negative = penetration.
- A capsule (segment p0–p1, radius r) is covered by spheres spaced h ≤ r/2 with radius `R = √(r² + (h/2)²) ≤ 1.031 r`.
  This is a superset of the capsule, so it stays conservative. Every test becomes a point distance.
- Edge-sampling bound. A point at distance ρ from joint i's axis moves at most ρ·|Δq_i| when joint i turns by Δq_i. On
  a straight joint-space segment all joints move together, so the arc length of any point is at most
  `Σ_i ρ_i |Δq_i|`. Here ρ_i bounds the distance of any sphere centre distal to joint i from that axis, for every q:
  `ρ_i = max over spheres on links k ≥ i of [Σ_{j=i..k} √(a_j² + d_j²) + |c_local|]`. UR5e + 10 cm tool:
  ρ = [1.41, 1.25, 0.83, 0.43, 0.30, 0.20] m.
  - Take `n = ⌈Σ ρ_i |Δq_i| / resolution⌉` intervals, with resolution = margin.
  - Any configuration on the segment is then within resolution/2 of a checked sample.
  - All samples have clearance ≥ margin, so the true clearance everywhere is ≥ margin/2 > 0.
- RRT-Connect step: `q_new = q_near + min(step, |q_rand − q_near|) · (q_rand − q_near)/|q_rand − q_near|`.

## 2. File map and data flow

```
sim/cell.py      Q_PARK, T_BASE_FIXTURE, FIXTURE_HALF, FLOOR_Z, cell_obstacles(T_base_part) -> (fixture Box, part Box)
sim/scene.py     mesh_box_distances(boxes, qs): MuJoCo's own mesh-to-box distance (used to validate)
planning/
  collision.py   UR5E_CAPSULES (fitted to the meshes in the DH link frames), Box, box_signed_distance,
                 CollisionModel(dh, boxes, margin, floor_z, T_flange_tool)
                   .clearance(q) -> (distance, "forearm vs fixture")   .in_collision(q)
                   .edge_samples(q0, q1)   .segment_free(q0, q1)   .path_free(path)
  rrt.py         rrt_connect(cm, q_start, q_goal, limits, rng, step, max_iters, max_time) -> PlanResult
                 shortcut(cm, path, rng)   path_length(path)
  motion.py      plan_motion(cm, q_now, q_path, limits, seed) -> MotionPlan(ok, waypoints, reason, transfer)
```

One cycle in step 10:
```
camera -> T_base_part -> correct_path (step 4) -> q_path (n, 6)
cell_obstacles(T_base_part) -> CollisionModel(scene.dh, boxes, margin=0.02, T_flange_tool=T_FLANGE_TOOL)
plan_motion(cm, q_now, q_path, scene.joint_limits, seed=cycle)
   1. path_free(q_path)          the seam must be followed as taught: a collision rejects the cycle
   2. segment_free(q_now, q_path[0])?  yes -> direct;  no -> rrt_connect + shortcut
   -> waypoints (m, 6), without q_now
waypoints(q_now, plan.waypoints, UR5E_LIMITS) (step 5) -> sample_fixed_rate(..., 0.008) -> robot
```
The trajectory from step 5 stops at every waypoint and moves on straight joint-space lines between them. Those are
exactly the segments we checked, so the timed motion is collision-free too (the test re-checks every 8 ms setpoint).
This holds ONLY for synchronised `line()` / `waypoints()` moves. `retarget()` (step 7) and blending leave the
straight lines, so their setpoints must be re-checked (step 7/10 hand-off).

## 3. The 5 lines that matter (and the bug each prevents)

1. `n = max(1, int(np.ceil(sweep / self.resolution)))` with `sweep = rho @ |q1 − q0|` (collision.py, `edge_samples`).
   **Bug prevented:** a fixed joint step (e.g. every 0.1 rad) skips a thin obstacle. Joint 1 moves the tool 1.4 m per
   rad, so 0.1 rad is 14 cm. The test puts a 1 mm needle between the samples of a 0.2 rad step: endpoints and the
   coarse check pass, `segment_free` catches it.
2. `R = np.sqrt(r * r + (step / 2) ** 2)` (collision.py, `_sphere_chain`). **Bug prevented:** spheres with radius r
   placed along a capsule leave "waists" between them. An edge or corner can slip into the dip, so the check is
   no longer conservative.
3. `p = (np.asarray(points, float) - T.t) @ T.R` (collision.py, `box_signed_distance`). This is `R^T (p − t)`, which
   brings the points into the box frame. **Bug prevented:** using `R` instead of `R^T` turns a rotated fixture
   the wrong way. The test uses a 90° box whose faces would swap.
4. `if process and box.tool_may_touch: d[self.link == TOOL] = np.inf` (collision.py). **Bug prevented:** the TCP
   touches the part at every seam point. Without the exemption, every guided path is "in collision". Dropping the
   part as an obstacle instead would let the forearm crash into it. Only the tool is excused, only for the
   workpiece, and only on the process path: the first version excused it on every move, so a transfer could drive
   the tool 4 cm into the part (found in testing, now tested).
5. `ok, why = cm.path_free(q_path, process=True)` ... `return MotionPlan(False, None, f"process path: {why}")` (motion.py).
   **Bug prevented:** silently "fixing" a blocked seam by re-planning it. The seam is the process: a detour would
   weld or glue in the wrong place. Only the free transfer move is re-planned; a blocked process path is rejected
   with the reason.

Honourable mention: `half_a, half_b = a.branch(i_new), b.branch(j)[::-1][1:]` and `if a is tb: path = path[::-1]`
(rrt.py). The trees swap roles every iteration. Without the reversal, half the paths would come out goal → start.

## 4. How production systems do it (and what we simplified)

- **The robot controller is the last line of defence, not the planner.** On a real cell the brand's own safety
  (UR safety planes and tool spheres, FANUC DCS, ABB SafeMove, KUKA SafeOperation) enforces zones in certified
  firmware. Our planner keeps motion away from those limits so the safety system never has to trip.
- **Geometry:** a production system loads the cell CAD (fixtures, conveyor, tables), the robot's link meshes and the
  tool or gripper. It uses convex decomposition plus a library such as FCL, Bullet or HPP-FCL with GJK/EPA and BVHs.
  We used hand-fitted capsules and boxes. They are fast, conservative and easy to explain, but up to a few cm fat.
- **Collision matrix:** MoveIt's setup assistant samples thousands of configurations to find pairs that are always
  or never in contact. We skip 2 link pairs by reasoning (forearm/wrist 2, wrist 1/wrist 3) and one capsule pair
  whose distance is constant (base sphere vs the upper arm's shoulder housing, both on joint axes).
- **The part pose changes every cycle**, so the part obstacle must be built from the *measured* pose:
  `cell_obstacles(T_base_part)`. The vision uncertainty belongs in the margin.
- **Planners:** OMPL (RRT-Connect is MoveIt's default), often with time-bounded runs and a fallback. Industrial
  guidance mostly reuses taught approach/retract corridors and plans only when the direct move is blocked. That is
  the same "direct first, RRT if needed" logic as `plan_motion`. Determinism matters on a line: same part pose, same
  path, so operators can trust and validate it.
- **Online:** planning is not inside the 2–8 ms control loop. It runs once per cycle, and its output is timed and
  streamed (step 5, step 8). A real system would also smooth the path (blending, time-optimal path
  parameterisation) instead of stopping at every waypoint.
- **What we simplified:** one static fixture, a floor plane and the part box, all known exactly. Capsules instead of
  meshes, no cables or hose dress, no dynamic obstacles (people, other robots), no blended paths, and Python
  (~70 µs per configuration check; C++/FCL would be ~10× faster).

## 5. Key questions

1. **"How do you make sure the motion BETWEEN two collision-free waypoints is also collision-free?"**
   Sample the segment densely enough that no point of the robot moves more than the safety margin between two
   samples. The bound is `Σ ρ_i |Δq_i|`, with ρ_i the max lever arm about joint i. If every sample keeps the margin,
   the whole segment keeps at least half of it. A fixed joint step is the classic bug: 0.1 rad on the base moves the
   tool 14 cm. The exact alternative is continuous collision detection (conservative advancement, swept volumes).

2. **"Why capsules and not the CAD meshes?"**
   A capsule distance is a segment-to-point (or segment-to-segment) distance: microseconds, exact, convex. Meshes are
   non-convex and need a BVH or convex decomposition. Capsules are conservative by construction: I fitted them so every
   mesh vertex is inside, and checked against MuJoCo's mesh distance that no contact is ever missed. The cost is
   fatness: a median 12 mm extra here, which forbids some legal configurations. On a tight cell you would refine the
   shapes near the bottleneck, not everywhere.

3. **"Your RRT fails. What do you do?"**
   First, read the reason: start or goal in collision? outside limits? budget hit? A start in collision usually means a
   bad measurement or a wrong margin, not a planning problem. If the budget was hit, ask whether a path exists at
   all. Here the floor splits joint 2 into disconnected regions, and the ±2π limits do not wrap, so some random pairs
   have no path. No planner can fix that: the answer is a different IK branch for the goal. On a production line I
   would reject the cycle cleanly with the reason, rather than retry with random seeds until something passes.

4. **"Why a fixed seed? Isn't randomness the point of RRT?"**
   The randomness explores. The seed makes it repeatable. Same scene + same seed = same path, so a strange motion seen
   on the line can be reproduced offline, tests are stable, and a validated cycle does not change its path from one
   day to the next. Use an iteration budget, not only a time budget: a wall-clock cut-off can stop at a different
   iteration on a busier CPU, which breaks determinism.

5. **"What does shortcutting guarantee, and what not?"**
   It never adds a collision, because every replacement segment is checked with the same edge checker. The path never
   gets longer: a straight segment is the shortest line between its ends. Here the median length dropped to 0.87×
   and the waypoints from 26 to 3. It does NOT give the optimal path (it stays in the RRT's homotopy class) and it
   does not smooth corners. The robot still stops at each waypoint until we add blending or time-parameterise the
   whole path.
