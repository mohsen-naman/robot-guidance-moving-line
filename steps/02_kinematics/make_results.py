"""Write steps/02_kinematics/results/: numbers.txt and MuJoCo screenshots.

Run from the repo root:  python steps/02_kinematics/make_results.py
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from core.transforms import matrix_to_rotvec, pose_error  # noqa: E402
from core.ur5e import (UR5E_DH, fk, ik_all, ik_closest, jacobian,  # noqa: E402
                       singularity_margins, wrap_angle)
from sim.scene import MENAGERIE_UR5E_DH, UR5eScene  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


scene = UR5eScene()

# --- FK vs MuJoCo ------------------------------------------------------------
N = 1000
et = er = 0.0
off = []
for _ in range(N):
    q = rng.uniform(-2 * np.pi, 2 * np.pi, 6)
    scene.set_joints(q)
    T_mj = scene.T_base_flange()
    dt, dr = pose_error(fk(q, MENAGERIE_UR5E_DH), T_mj)
    et, er = max(et, dt), max(er, dr)
    off.append(pose_error(fk(q, UR5E_DH), T_mj)[0])
say("== FK vs MuJoCo flange (attachment_site), random q in [-2pi, 2pi]^6 ==")
say(f"configs: {N}")
say(f"our FK (Menagerie DH) vs MuJoCo: max translation {et:.2e} m, max rotation {er:.2e} rad")
say(f"official UR5e DH vs Menagerie model: mean {np.mean(off)*1e3:.2f} mm, max {np.max(off)*1e3:.2f} mm")
say("fixed offsets: T_world_base = identity, T_base_link_base = Rz(180 deg), T_flange_attachment_site = identity")

# --- IK round trip -----------------------------------------------------------
N = 10000
counts = np.zeros(9, int)
et = er = 0.0
found = 0
for _ in range(N):
    q = rng.uniform(-np.pi, np.pi, 6)
    T = fk(q)
    Q, _ = ik_all(T)
    counts[len(Q)] += 1
    for s in Q:
        dt, dr = pose_error(fk(s), T)
        et, er = max(et, dt), max(er, dr)
    found += np.min(np.max(np.abs(wrap_angle(Q - q)), axis=1)) < 1e-7
say()
say("== IK (official DH), FK∘IK round trip on random q in [-pi, pi]^6 ==")
say(f"poses: {N}; original q among the solutions: {found}/{N}")
say(f"max error over ALL solutions: translation {et:.2e} m, rotation {er:.2e} rad")
say("solution count histogram: " + ", ".join(f"{k}: {c}" for k, c in enumerate(counts) if c))
say("  (fewer than 8 = some branches out of reach: theta5 or theta3 has |cos| > 1)")

q0 = np.array([0.3, -1.2, 1.4, -1.0, 1.2, 0.5])
T0 = fk(q0)
n = 2000
t = time.perf_counter()
for _ in range(n):
    ik_all(T0)
t_all = (time.perf_counter() - t) / n
t = time.perf_counter()
for _ in range(n):
    ik_closest(T0, q0)
t_cl = (time.perf_counter() - t) / n
say(f"timing (Python, this laptop): ik_all {t_all*1e6:.0f} us, ik_closest {t_cl*1e6:.0f} us per call")

# --- Jacobian -----------------------------------------------------------------
h, worst = 1e-6, 0.0
for _ in range(200):
    q = rng.uniform(-np.pi, np.pi, 6)
    Jn = np.zeros((6, 6))
    for i in range(6):
        dq = np.zeros(6); dq[i] = h
        Tp, Tm = fk(q + dq), fk(q - dq)
        Jn[:3, i] = (Tp.t - Tm.t) / (2 * h)
        Jn[3:, i] = matrix_to_rotvec(Tp.R @ Tm.R.T) / (2 * h)
    worst = max(worst, np.abs(jacobian(q) - Jn).max())
say()
say("== Jacobian (flange, base frame) vs central finite differences, 200 random q ==")
say(f"max abs difference: {worst:.2e}")

# --- singularities ------------------------------------------------------------
q2, q3 = -np.pi / 2 - 0.3, 0.626
a2, a3, d5 = UR5E_DH.a[1], UR5E_DH.a[2], UR5E_DH.d[4]
q4 = np.arcsin(-(a2 * np.cos(q2) + a3 * np.cos(q2 + q3)) / d5) - q2 - q3
cases = {
    "generic": q0,
    "elbow (q3=0)": np.array([0.3, -1.2, 0.0, -1.0, 1.2, 0.5]),
    "wrist (q5=0)": np.array([0.3, -1.2, 1.4, -1.0, 0.0, 0.5]),
    "shoulder (rho=0)": np.array([0.4, q2, q3, q4, 1.0, 0.3]),
}
say()
say("== Singularity margins and smallest singular value of J ==")
say(f"{'case':<18} {'shoulder |rho| m':>16} {'elbow |s3|':>11} {'wrist |s5|':>11} {'sigma_min':>10}")
for name, q in cases.items():
    m = singularity_margins(q)
    smin = np.linalg.svd(jacobian(q), compute_uv=False)[-1]
    say(f"{name:<18} {m['shoulder']:>16.2e} {m['elbow']:>11.2e} {m['wrist']:>11.2e} {smin:>10.2e}")

(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")

# --- screenshots ----------------------------------------------------------------
home = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
scene.set_joints(home)
plt.imsave(OUT / "ur5e_home.png", scene.render(width=800, height=600, distance=1.8))

# The 8 IK solutions of one flange pose (Menagerie DH, so MuJoCo shows exactly them).
T_target = fk(q0, MENAGERIE_UR5E_DH)
Q, _ = ik_all(T_target, MENAGERIE_UR5E_DH)
best = ik_closest(T_target, q0, MENAGERIE_UR5E_DH)
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, q in zip(axes.flat, Q):
    scene.set_joints(q)
    err = pose_error(scene.T_base_flange(), T_target)[0]
    ax.imshow(scene.render(width=400, height=300, azimuth=150, distance=2.2, lookat=(0, 0, 0.3)))
    tag = "  <- closest to current" if np.allclose(wrap_angle(q - best), 0, atol=1e-9) else ""
    ax.set_title(f"q = {np.round(q, 2).tolist()}\nflange err {err:.0e} m{tag}", fontsize=8)
    ax.axis("off")
fig.suptitle("Same flange pose, 8 analytical IK solutions (kinematic only: some would collide)")
fig.tight_layout()
fig.savefig(OUT / "ik_8_solutions.png", dpi=90)
print("wrote", OUT)
