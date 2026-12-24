"""Write the step-01 numbers and plot to results/. Run from the repo root:
    python steps/01_transforms/make_results.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scipy.spatial.transform import Rotation

from core.brand_formats import (from_abb, from_fanuc, from_kuka, from_ur,
                                to_abb, to_fanuc, to_kuka, to_ur)
from core.frame_graph import FrameGraph
from core.transforms import (Pose, pose_error, quat_angle, quat_multiply, quat_slerp,
                             quat_to_matrix, rotvec_to_quat)

OUT = Path(__file__).parent / "results"
lines = []

# 1. One physical pose in all four brand formats.
lines.append("## Same TCP pose in four brand formats (KUKA input X Y Z A B C = 500 -200 300 30 20 10)")
T = from_kuka([500, -200, 300, 30, 20, 10], "base", "tool")
for name, f in [("ABB   x y z q1..q4", to_abb), ("KUKA  X Y Z A B C ", to_kuka),
                ("FANUC X Y Z W P R ", to_fanuc), ("UR    x y z rx ry rz", to_ur)]:
    lines.append(f"{name}: " + " ".join(f"{v:9.4f}" for v in f(T)))

# 2. Gimbal lock: angles are not unique, the matrix is.
lines.append("\n## Gimbal lock: KUKA in -> KUKA out (A, B, C deg); max |R_in - R_out|")
for abc in [(40, 90, -25), (65, 90, 0), (10, -90, 30), (40, -90, 0)]:
    T = from_kuka([0, 0, 0, *abc], "base", "tool")
    out = to_kuka(T)
    err = np.abs(from_kuka(out, "base", "tool").R - T.R).max()
    lines.append(f"in {abc} -> out ({out[3]:.3f}, {out[4]:.3f}, {out[5]:.3f})   matrix err {err:.1e}")

# 3. SLERP: q1 vs -q1, the short way.
q0 = np.array([1.0, 0, 0, 0])
q1 = rotvec_to_quat([0, 0, np.deg2rad(90)])
naive = q0 * 0.5 + (-q1) * 0.5  # componentwise blend with the "wrong sign" target
naive /= np.linalg.norm(naive)
lines.append("\n## SLERP midpoint, identity -> 90 deg about z, target given as -q1")
lines.append(f"slerp midpoint angle from start: {np.rad2deg(quat_angle(q0, quat_slerp(q0, -q1, 0.5))):.3f} deg (expected 45)")
lines.append(f"naive normalized blend:          {np.rad2deg(quat_angle(q0, naive)):.3f} deg (sign bug: the long way)")

# 4. Frame graph lookup and pose error.
g = FrameGraph()
g.add(Pose(np.eye(3), [0.4, 0.0, 0.6], "base", "flange"))
g.add(Pose(np.eye(3), [0.0, 0.05, 0.1], "flange", "camera"))
g.add(Pose(np.eye(3), [0.0, 0.0, 0.5], "camera", "part"))
T_bp = g.lookup("base", "part")
T_ref = Pose(np.eye(3), [0.4, 0.05, 1.2], "base", "part")
dt, dr = pose_error(T_bp, T_ref)
lines.append(f"\n## Frame graph: base->flange->camera->part, t = {T_bp.t.round(4).tolist()} m; error vs ref {dt*1e3:.3f} mm, {np.rad2deg(dr):.3f} deg")

# 5. Brand round trips on random poses.
lines.append("\n## Brand round trip, 1000 random poses each: max |R err|, max |t err| (m)")
rng = np.random.default_rng(3)
for name, f, t in [("ABB", from_abb, to_abb), ("KUKA", from_kuka, to_kuka),
                   ("FANUC", from_fanuc, to_fanuc), ("UR", from_ur, to_ur)]:
    eR = et = 0.0
    for _ in range(1000):
        T = Pose(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-2, 2, 3), "base", "tool")
        T2 = f(t(T), "base", "tool")
        eR, et = max(eR, np.abs(T2.R - T.R).max()), max(et, np.abs(T2.t - T.t).max())
    lines.append(f"{name:5s} {eR:.1e}  {et:.1e}")

# 6. Near gimbal lock on quaternion-built matrices (the real ABB/vision -> KUKA path).
def axis_quat(i, deg):
    q = np.array([np.cos(np.deg2rad(deg) / 2), 0.0, 0.0, 0.0])
    q[i] = np.sin(np.deg2rad(deg) / 2)
    return q

lines.append("\n## Near gimbal lock, 20000 quaternion-built poses, B = ±(90 - 10^U(-16,-2)) deg")
rng = np.random.default_rng(7)
worst = 0.0
for _ in range(20000):
    b = rng.choice([1.0, -1.0]) * (90 - 10 ** rng.uniform(-16, -2))
    a, c = rng.uniform(-180, 180, 2)
    T = Pose(quat_to_matrix(quat_multiply(quat_multiply(axis_quat(3, a), axis_quat(2, b)), axis_quat(1, c))),
             np.zeros(3), "base", "tool")
    worst = max(worst, np.abs(from_kuka(to_kuka(T), "base", "tool").R - T.R).max())
lines.append(f"max |R_in - R_out| after quat -> KUKA -> matrix: {worst:.1e}")

(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# Plot: KUKA A and C jump as B sweeps through 90 deg; the matrix never does.
Bs = np.linspace(85, 95, 401)
A_out, C_out, err = [], [], []
for b in Bs:
    T = from_kuka([0, 0, 0, 40, b, -25], "base", "tool")
    out = to_kuka(T)
    A_out.append(out[3]); C_out.append(out[5])
    err.append(np.abs(from_kuka(out, "base", "tool").R - T.R).max())
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
ax1.plot(Bs, A_out, label="A out (deg)")
ax1.plot(Bs, C_out, label="C out (deg)")
ax1.set_ylabel("deg"); ax1.legend(); ax1.set_title("KUKA (A=40, B, C=-25) -> matrix -> KUKA")
ax2.semilogy(Bs, np.maximum(err, 1e-17))
ax2.set_ylabel("max |R_in - R_out|"); ax2.set_xlabel("B input (deg)")
fig.tight_layout()
fig.savefig(OUT / "gimbal_lock.png", dpi=120)
