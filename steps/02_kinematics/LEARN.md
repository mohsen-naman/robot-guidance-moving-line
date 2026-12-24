# Step 02 — UR5e kinematics: what you need to know

## 1. The idea in plain language

Guidance produces a target pose (`T_base_flange` or `T_base_tool`), but the robot moves its joints.
**FK** turns 6 joint angles into the flange pose: multiply 6 small link transforms (DH table).
**IK** goes the other way. For a UR (three parallel middle joints, last two axes crossing) it has a
closed form with three binary choices: shoulder left/right, wrist up/down, elbow up/down. That gives
**up to 8 joint solutions for one pose**. We compute all of them, then pick the one closest to where the
robot is now, so a 2 mm correction gives a 2 mm move and not a flip of the whole arm.
The **Jacobian** maps joint speeds to flange speed. Where it loses rank (a **singularity**), some
Cartesian direction can't be produced, and joint speeds for a straight-line move blow up.
Guidance must check reach and singularity margin *before* sending a corrected target.
Finally, the same robot appears in MuJoCo, and we prove our FK equals the simulator's flange to 1e-15.

**Key math**
- Standard DH link: `T_{i-1,i} = Rz(θ_i) Tz(d_i) Tx(a_i) Rx(α_i)`, `T_base_flange = T_01 … T_56`.
  UR5e: d = (0.1625, 0, 0, 0.1333, 0.0997, 0.0996), a = (0, −0.425, −0.3922, 0, 0, 0), α = (π/2, 0, 0, π/2, −π/2, 0).
- IK (Hawkins 2013):
  - Wrist point `p05 = T06·(0, 0, −d6)`.
  - `θ1 = atan2(p05y, p05x) ± acos(d4 / r) + π/2`, with r = |p05xy|. This needs r ≥ d4: the wrist point can't enter a cylinder of radius d4 around joint 1.
  - `θ5 = ±acos((px s1 − py c1 − d4)/d6)`.
  - `θ6` from the joint-2 axis seen in the flange frame: `(s5c6, −s5s6, c5)`.
  - Strip joints 1, 5 and 6 off to get a planar 2-link problem: `c3 = (|p13|² − a2² − a3²)/(2 a2 a3)`, `θ3 = ±acos c3`, `θ2 = atan2(py, px) − atan2(a3 s3, a2 + a3 c3)`.
  - `θ4 = θ234 − θ2 − θ3`.
- Geometric Jacobian, flange point, **base frame**: column i = `[z_{i−1} × (p_flange − p_{i−1}); z_{i−1}]`. So `[v; ω] = J q̇`, with v the flange-origin velocity and ω the angular velocity, both in base coordinates.
- `det J = a2·a3·sin θ3·sin θ5·ρ`, with `ρ = a2 c2 + a3 c23 + d5 s234`. The three factors are the three singularities:
  - **elbow**: sin θ3 = 0, arm straight or folded.
  - **wrist**: sin θ5 = 0, the joint 4 and joint 6 axes are parallel.
  - **shoulder**: ρ = 0, the wrist point lies in the vertical plane through the joint-1 axis and parallel to the joint-2 axis. No joint can then push it sideways.

## 2. File map and data flow

```
target pose T_base_flange (or T_base_tool + T_flange_tool)          [from step 4 guidance]
      │
      ▼  core/ur5e.py
  ik_all(T) ──► (Q up to 8x6 wrapped, notes)       notes = why branches are missing
  ik_closest(T, q_now) ──► q   (unwrap ±2π toward q_now, inside ±2π limits, min max|Δq|)
      │                         raises UnreachableError("θ3: cos=1.4 ...") if none
      ▼
  near_singularities(q) / jacobian(q)   ──► refuse or slow down before sending
      │
      ▼  sim/scene.py
  UR5eScene.set_joints(q)  ──► mj_forward (no dynamics)  ──► T_base_flange() from MuJoCo, render()
```

| File | What |
|---|---|
| `core/ur5e.py` | `DH`, `UR5E_DH`, `fk_frames`, `fk`, `ik_all`, `ik_closest`, `wrap_angle`, `jacobian`, `singularity_margins`, `near_singularities`, `UnreachableError` |
| `sim/scene.py` | `UR5eScene` (load, set_joints, `T_world_base`, `T_world_flange`, `T_base_flange`, render), `MENAGERIE_UR5E_DH`, fixed poses `T_BASELINK_BASE`, `T_FLANGE_SITE` |
| `robots/ur5e/` | Menagerie MJCF and meshes, unmodified, plus LICENSE and SOURCE.txt |
| `tests/test_ur5e.py` | 34 tests: FK known poses, IK round trip (1000 random), limits/unwrap, unreachable, 3 singularities, Jacobian vs finite differences, det J closed form |
| `tests/test_scene.py` | 6 tests: frames vs MuJoCo, FK = MuJoCo over 500 configs, IK → MuJoCo flange = target, render |
| `steps/02_kinematics/make_results.py` | writes `results/numbers.txt`, `ur5e_home.png`, `ik_8_solutions.png` |

**Frames.**
- `base` is the DH base. In the Menagerie scene it is the MuJoCo world.
- `base_link` is the MuJoCo body named "base", Rz(180°) from `base`. This is the ROS `base_link` vs UR `base` trap: get it wrong and every x/y has the wrong sign.
- `flange` is the MuJoCo site `attachment_site`, with an identity offset.
- `tool` hangs on `flange` via `T_flange_tool`.

## 3. The 5 lines that matter (and the bug each one prevents)

1. `q = q_ref + wrap_angle(q - q_ref)` (`_unwrap_towards`).
   UR joints turn ±360°, so 3.20 rad and −3.08 rad are two different robot states. Without this,
   a 0.1 rad correction near ±π is executed as a 6.18 rad unwind of joint 1, a full turn of the arm in the cell.
2. `cost = np.max(np.abs(Q - q_current), axis=1) + ...` (`ik_closest`).
   Choosing among the 8 solutions by the largest joint move (it sets the move time) prevents a configuration
   flip (elbow up → down) on a small correction. With "first solution" or "no current joints",
   a 1 mm offset can swing the arm through the fixture.
3. `th5_abs = 0.0 if th5_abs < np.pi / 2 else np.pi` + `th6 = q6_free` (wrist singularity).
   At sin θ5 ≈ 0 the textbook formula divides by s5 ≈ 1e-9 and gives a random θ6. That is a wrist-3 spin
   on an ordinary pose (θ5 = 0 whenever the tool axis is parallel to the shoulder/elbow axes, e.g. a horizontal
   tool reaching sideways into a fixture). We keep θ6 at its current value and let θ4 absorb the rest.
4. `if abs(c) > 1.0 + _ACOS_TOL: notes.append(...)` / `np.clip(c, -1, 1)` (`_safe_acos`).
   `arccos(1.0000000002)` is NaN. Without the tolerance, a target exactly at full stretch gives NaN joints.
   Without the explicit check, an out-of-reach target gives NaN joints instead of a clear
   "θ3: arm too stretched" error that application engineers can act on.
5. `T_world_baselink @ T_BASELINK_BASE` with `T_BASELINK_BASE = Rz(π)` (`UR5eScene.T_world_base`).
   The Menagerie body called "base" is ROS `base_link`, 180° from the UR controller base. Using it as our
   base flips the sign of x and y, while z still matches, so targets land mirrored through the base axis (errors up to twice the reach).

## 4. How production systems do it (and what we simplified)

**In production:**
- The robot controller does the IK. The guidance system sends a Cartesian target (plus configuration/turn flags on
  KUKA S/T, FANUC CONFIG, ABB confdata) or streams joint/pose corrections.
- Our own kinematics is still needed to check *before sending* that the corrected target is reachable, within joint limits, with the same configuration (no flip), and away from singularities. It is also needed for simulation and for hand-eye calibration (step 3).
- They use the robot's **calibrated** kinematics (UR: `calibration.conf`, per-unit DH deltas). Nominal DH is ~1 mm off; we saw 1.5 mm between the datasheet and the Menagerie model.
- Code is C++, IK runs in µs, and there is an IK library for other brands (e.g. OPW kinematics for 6R industrial arms with an offset wrist, IKFast, or numeric IK with joint-limit handling).

**Simplified here:**
- Python (~140 µs per `ik_all`).
- Nominal DH only.
- Singularity check is a fixed threshold on |sin θ3|, |sin θ5| and |ρ|. Production would also limit the joint speed predicted by J⁻¹ along the actual path.
- No collision check between solutions: in `ik_8_solutions.png`, some go through the floor. That comes in step 6.
- Elbow joint limit ±2π (the MuJoCo model uses ±π).

## 5. Key questions

**Q1. Why does a UR have 8 IK solutions, and how do you choose one?**
Three independent binary choices:
- shoulder left/right, the ±acos in θ1;
- wrist up/down, ±θ5;
- elbow up/down, ±θ3.

So 2³ = 8 for a pose well inside the workspace. Near the boundary, branches drop out (we saw 2, 4 or 6 in 24% of random poses).
I choose the one with the smallest largest-joint move from the current joints. Before that, I shift every joint by
2πk toward the current value, inside the ±2π limits. That keeps the configuration stable from cycle to cycle.
If the closest one needs a large move, it is a sign the target crossed a singularity or limit. I'd flag it rather than send it.

**Q2. What are the singularities of a UR and how do you detect them?**
`det J = a2 a3 · sin θ3 · sin θ5 · ρ`:
- **elbow** (θ3 = 0, arm straight: the edge of the reach);
- **wrist** (θ5 = 0: the joint 4 and joint 6 axes are parallel, only θ4 + θ6 is defined);
- **shoulder** (ρ = 0: the wrist point lies in the plane of joint 1 and parallel to joint 2).

I monitor each margin separately, not just σ_min(J), because each one needs a different fix. A wrist singularity
is fixed by tilting the tool a few degrees. A shoulder singularity is fixed by moving the part or the robot base.

**Q3. In which frame is your Jacobian, and why does it matter?**
Base frame, flange origin as the reference point: `[v; ω] = J q̇`. If you mix it with a twist
measured in the tool or camera frame, you must rotate it by R_base_tool *and* shift the reference point
(v_tool = v_flange + ω × r). Forgetting the ω × r term is a classic bug with long tools. I verified it
with central finite differences of FK, using the base-frame rotation vector of R(q+h)R(q−h)ᵀ, to 2e-10.

**Q4. Your FK and the simulator disagree by 1.5 mm. What do you check?**
In this order:
- **Frames**: is "base" the UR base or ROS base_link (180° about z)? Is "flange" tool0 or a tool TCP?
- **Units** and joint sign conventions.
- **Model parameters.** Here the Menagerie model uses rounded lengths (d1 = 0.163 vs 0.1625, d4 = 0.134 vs 0.1333). With the model's own DH table, the error drops to 1e-15. On a real robot, the same reasoning applies to the per-unit calibration file.

**Q5. A corrected target is out of reach. What should the system do?**
Never send NaNs or a "best effort" pose. IK reports *why*:
- θ3 out of range: too far or too close;
- θ1: inside the shoulder cylinder;
- θ5 out of range.

The guidance layer then rejects the part with a clear error (the part is outside the correction envelope), and the cell
stops or skips safely. The envelope is checked at commissioning by running IK over the expected part-placement range.
