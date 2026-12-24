# Step 01 — Transforms: what you need to know

## 1. The idea in plain language

A guidance system is a chain of "where is X seen from Y". The camera sees the part
(`T_camera_part`), hand-eye calibration says where the camera is on the flange
(`T_flange_camera`), the robot says where its flange is (`T_base_flange`). Multiply
them in the right order and you get `T_base_part`, a target the robot can go to.
Almost every field bug is a wrong frame, a wrong multiplication order, a wrong unit
(mm vs m) or a wrong rotation convention. So this step makes those mistakes hard to make:
each pose carries its frame names, composing in the wrong order raises, all internal
values are SI, and each robot brand's format is converted in exactly one tested place.

**Key math**
- Pose: `p_a = R_ab p_b + t_ab`. Composition `T_a_c = T_a_b @ T_b_c`: inner frames cancel.
  Inverse: `T_b_a = (R^T, -R^T t)`.
- Unit quaternion `q = (cos θ/2, sin θ/2 · u)`, Hamilton (`ij = k`), `q` and `-q` are the same rotation.
- Rotation vector `r = θ u`. Exp: `q = (cos θ/2, sin(θ/2)/θ · r)`. Log: `θ = 2 atan2(|v|, w)`, with w ≥ 0 for the short turn.
- Z-Y-X Euler: `R = Rz(yaw) Ry(pitch) Rx(roll)`. KUKA: (A,B,C) = (yaw, pitch, roll). FANUC: (W,P,R) = (roll, pitch, yaw).
  At pitch = ±90° (gimbal lock) only yaw ∓ roll is defined.
- Angle between orientations: `θ = 2 atan2(|v_rel|, |w_rel|)` with `q_rel = q1* ⊗ q2`.
- SLERP: `q(s) = q0 ⊗ exp(s · log(q0* ⊗ q1))`, constant angular speed, short way.

## 2. File map and data flow

```
robot controller values (mm/deg, brand order)
        │  core/brand_formats.py   from_abb / from_kuka / from_fanuc / from_ur
        ▼
   Pose(R, t, parent, child)  ◄── core/transforms.py (quaternions, matrices, rotvec,
        │                                              Pose, angle, pose_error, SLERP)
        ▼
   core/frame_graph.py  FrameGraph.add(T) ... lookup("base", "part")
        │
        ▼
   target pose (SI)  ──►  to_kuka / to_fanuc / to_abb / to_ur  ──►  robot
```

| File | What |
|---|---|
| `core/transforms.py` | quaternion ops, quat↔matrix (Shepperd), SciPy reorder, `Pose`, rotvec exp/log, `quat_angle`, `pose_error`, `quat_slerp`, `pose_interpolate` |
| `core/brand_formats.py` | ZYX Euler ↔ matrix with gimbal handling; ABB / KUKA / FANUC / UR adapters |
| `core/frame_graph.py` | tree of named poses, BFS lookup |
| `tests/test_transforms.py`, `test_brand_formats.py`, `test_distances.py`, `test_frame_graph.py` | 155 tests |
| `steps/01_transforms/make_results.py` | writes `results/numbers.txt` and `results/gimbal_lock.png` |

## 3. The 5 lines that matter (and the bug each one prevents)

1. `if self.child != other.parent: raise ValueError(...)` (`Pose.__matmul__`)
   Prevents multiplying `T_base_flange @ T_camera_part` (forgot the hand-eye pose, or
   wrong order). Without it you get a valid-looking pose that is off by decimetres.
2. `yaw = np.arctan2(sr * R[0, 2] - cr * R[0, 1], cr * R[1, 1] - sr * R[1, 2])` (`matrix_to_euler_zyx`)
   Yaw is read from R @ Rx(roll)ᵀ, so it is *consistent* with whatever roll was computed. This prevents
   the near-gimbal error where ~1e-16 noise in R becomes 1e-16/cos B in yaw and roll separately (found
   in testing: up to 5e-7 for a quaternion with B = 89.99999993°). Together with `atan2` for B (no NaN from
   `asin(1.0000000001)`) and `roll = 0` only at a true lock (|cos B| < 1e-14), the matrix round trip stays
   at ~1e-14 for every B, which matters for KUKA tools pointing along a side (B = ±90°).
3. `return Pose(euler_zyx_to_matrix(r, p, w), ...)` (`from_fanuc`): WPR is fed as (yaw=R, pitch=P, roll=W).
   Prevents the classic cross-brand bug of copying KUKA's (A,B,C) into FANUC's (W,P,R) slot
   in the same order, which swaps yaw and roll.
4. `r = quat_to_rotvec(quat_multiply(quat_conjugate(q0), q1))` (`quat_slerp`), where the log map forces w ≥ 0.
   Prevents the wrist taking the 270° way round when the target quaternion arrives with
   the other sign (e.g. from another controller or a filter).
5. `if not is_update and self._path(a, b) is not None: raise` (`FrameGraph.add`)
   Prevents two different chains giving two different `T_base_part` (e.g. an old and a new
   calibration both in the graph), where the answer then depends on search order.

Also: `v[:3] * MM_TO_M` exists only in `brand_formats.py`. Nowhere else knows about mm.

## 4. How production systems do it (and what we simplified)

- **Production:** one internal SI/quaternion pose type in C++ (Eigen `Isometry3d` or similar),
  per-brand drivers that also handle the controller's user/tool frame numbers, configuration flags
  (KUKA S/T, FANUC CONFIG "N U T 0 0 0", ABB `confdata`) and external axes. Frame graph similar to
  ROS tf2, with **timestamps** so that "robot pose at image capture time" can be looked up
  (needed for step 7, dynamic guidance). Contract tests run the same known-pose table against every
  driver, and real-controller readings are recorded for regression.
- **Simplified here:** Python, no timestamps in the graph, no robot configuration/turn flags,
  no external axes, no Comau/Yaskawa adapter (Yaskawa Rx Ry Rz default is the same ZYX convention
  as FANUC). Gimbal lock is resolved by the fixed rule "roll = 0"; a real driver would pick the
  solution closest to the previous one to avoid jumps on the pendant display.

## 5. Key questions

**Q1. KUKA reports A=30, B=20, C=10. What do you send to a FANUC to get the same orientation?**
W=10, P=20, R=30. Both are R = Rz·Ry·Rx (Z-Y-X); KUKA lists the Z angle first, FANUC lists the X angle
first. Also mm stays mm for both, but our internal pose is in metres. I'd prove it with a known-pose test, not by reasoning alone.

**Q2. What is gimbal lock and how do you handle it when converting a matrix to KUKA ABC?**
At B = ±90° the A and C axes line up, so only A−C (or A+C) is defined: infinitely many triples
give the same matrix. I use `atan2` (never `asin`) for B, take C from R21/R22, and compute A
*consistently* from R·Rx(C)ᵀ so that the noise in C is absorbed. Only at a true lock (`cos B < 1e-14`) I set
C = 0 and put the whole turn into A. Test: the matrix round trip is exact even if the angles differ. Internally
I never store Euler angles, only quaternions/matrices, so the lock only exists at the boundary.

**Q3. Why does SLERP need to care about the sign of the quaternion?**
q and −q are the same rotation, but blending toward −q goes the other way round the sphere
(360° − θ). I take the log of the relative quaternion with w ≥ 0, which always gives θ ≤ π. In
`results/numbers.txt` the naive blend with the wrong sign gives a 135° midpoint instead of 45°.

**Q4. How do you measure the orientation error between the measured and the expected part pose?**
The angle of the relative rotation, `2·atan2(|v|, |w|)` of `q_meas* ⊗ q_ref`, in rad, next to the
translation error norm in m. It doesn't depend on which frame you express it in, unlike Euler-angle
differences, which jump at ±180° and blow up near gimbal lock. atan2 instead of acos keeps identical
poses at ~1e-16 rad instead of ~1e-8.

**Q5. The camera reports the part. How do you get the robot target, and what can go wrong?**
`T_base_part = T_base_flange(t_capture) @ T_flange_camera @ T_camera_part`. Things that go wrong: wrong
order (caught by named frames), the flange pose taken at the wrong time (needs timestamps), a stale
hand-eye calibration, camera in mm vs robot in m, and a ZYX/XYZ mix-up at the robot output.
The frame graph does the chain lookup and refuses loops, so there is only one answer.
