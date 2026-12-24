"""Write steps/05_trajectories/results/: numbers.txt, profiles_trap_vs_scurve.png, retarget.png,
step4_path_joints.png, step4_path_mujoco.png.

Run from the repo root:  python steps/05_trajectories/make_results.py   (~5 s)
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from control.static_guidance import correct_path, teach_path  # noqa: E402
from core.ur5e import fk  # noqa: E402
from sim.cell import (PART_SIZE, T_BASE_PARTREF, T_FLANGE_TOOL, WAYPOINT_NAMES,  # noqa: E402
                      measurement_joints, random_part_pose, taught_waypoints_in_base)
from sim.scene import UR5eScene  # noqa: E402
from trajectories.joint import UR5E_LIMITS as L, JointLimits, line, min_durations, retarget, sample_fixed_rate, waypoints  # noqa: E402
from trajectories.profiles import scurve, trapezoid  # noqa: E402

try:
    import ruckig
except ImportError:  # optional
    ruckig = None

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#666666", "#191919"
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def peaks(traj_or_prof, n=100001):
    t = np.linspace(0, traj_or_prof.duration, n)
    x = traj_or_prof.sample(t)
    return [np.max(np.abs(np.asarray(y)), axis=0) for y in x[1:]]


say("Step 05 - trajectories. Limits (CONFIGURATION, not truth):")
say(f"  v = 50 % of UR5e datasheet = {np.degrees(L.v).round(0)} deg/s = {L.v.round(3)} rad/s")
say(f"  a = {L.a} rad/s^2 (0 -> v_max in ~0.4 s arm, ~0.2 s wrists);  j = {L.j} rad/s^3 (0 -> a_max in 0.1 s)")

# ---------- 1. trapezoid vs S-curve, 1 joint ----------
say("\n1. One joint (base limits v=%.3f a=%.1f j=%.0f), rest to rest" % (L.v[0], L.a[0], L.j[0]))
say("   move [rad]   trapezoid T [s]   S-curve T [s]   S-curve cost   case")
for D in (0.01, 0.1, 0.5, 1.0, 2.0, 3.0):
    tr, sc = trapezoid(0, D, L.v[0], L.a[0]), scurve(0, D, L.v[0], L.a[0], L.j[0])
    vt, at, _ = peaks(tr)
    vs, as_, _ = peaks(sc)
    case = ("cruise" if vs >= L.v[0] * 0.9999 else "no cruise") + (", a_max hit" if as_ >= L.a[0] * 0.9999 else ", a_max not hit")
    say(f"   {D:8.2f}   {tr.duration:15.4f}   {sc.duration:13.4f}   {100 * (sc.duration / tr.duration - 1):+10.1f} %   {case}")
D = 1.0
tr, sc = trapezoid(0, D, L.v[0], L.a[0]), scurve(0, D, L.v[0], L.a[0], L.j[0])
for name, p in (("trapezoid", tr), ("S-curve", sc)):
    v, a, j = peaks(p)
    say(f"   {name:9s} 1 rad: max |v| {v:.4f}/{L.v[0]:.4f}  max |a| {a:.4f}/{L.a[0]:.1f}  "
        f"max |j| {'inf (a steps)' if name == 'trapezoid' else f'{j:.2f}/{L.j[0]:.0f}'}")

fig, axs = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
dt = 1e-3
for p, name, c in ((tr, "trapezoid", ORANGE), (sc, "S-curve (jerk-limited)", BLUE)):
    t = np.arange(0, max(tr.duration, sc.duration) + 0.1, dt)
    x, v, a, j = p.sample(t)
    j_num = np.gradient(a, dt)  # numeric: the trapezoid's steps show up as spikes
    for ax, y in zip(axs, (x, v, a, j_num)):
        ax.plot(t, y, color=c, lw=2, label=name)
for ax, lim, lab in zip(axs, (None, L.v[0], L.a[0], L.j[0]), ("position [rad]", "velocity [rad/s]",
                                                                "acceleration [rad/s²]", "jerk [rad/s³]")):
    ax.set_ylabel(lab, color=INK)
    if lim:
        for s in (1, -1):
            ax.axhline(s * lim, color=GREY, lw=1, ls="--")
    ax.grid(alpha=0.25)
axs[3].set_ylim(-2 * L.j[0], 2 * L.j[0])
axs[3].text(0.01, 0.85, "trapezoid: acceleration steps = jerk spikes (clipped, really ~a/dt)",
            transform=axs[3].transAxes, color=GREY, fontsize=8)
axs[0].legend(frameon=False)
axs[0].set_title(f"1 rad base-joint move: trapezoid {tr.duration:.3f} s vs S-curve {sc.duration:.3f} s "
                 "(dashed = limits)", color=INK, fontsize=10)
axs[3].set_xlabel("time [s]")
fig.tight_layout()
fig.savefig(OUT / "profiles_trap_vs_scurve.png", dpi=120)
plt.close(fig)

# ---------- 2. sync ----------
say("\n2. Six-joint synchronised straight-line move (S-curve)")
q0, q1 = np.zeros(6), np.radians([60, -40, 50, 30, -90, 120])
own = min_durations(q0, q1)
tl = line(q0, q1)
say(f"   dq = {np.degrees(q1 - q0).round(0)} deg")
say(f"   each joint alone [s]: {own.round(3)}  -> slowest {own.max():.3f} s;  synced line {tl.duration:.3f} s")
vp, ap, jp = peaks(tl)
say(f"   peak |v|/v_max {(vp / L.v).round(3)}\n   peak |a|/a_max {(ap / L.a).round(3)}\n   peak |j|/j_max {(jp / L.j).round(3)}")
rng = np.random.default_rng(0)
for name, lim_fn in (("UR5E_LIMITS", lambda: L),
                     ("random per-joint limits", lambda: JointLimits(rng.uniform(0.5, 3, 6), rng.uniform(1, 10, 6),
                                                                    rng.uniform(10, 100, 6)))):
    ratios = []
    for _ in range(1000):
        a_, b_, lim = rng.uniform(-3, 3, 6), rng.uniform(-3, 3, 6), lim_fn()
        ratios.append(line(a_, b_, lim).duration / min_durations(a_, b_, lim).max())
    ratios = np.array(ratios)
    say(f"   1000 random moves, {name}: synced T / slowest joint alone: median {np.median(ratios):.4f}, "
        f"p95 {np.percentile(ratios, 95):.4f}, max {ratios.max():.4f}; equal in {np.mean(ratios < 1 + 1e-9) * 100:.0f} %")
say("   T equals the slowest joint alone whenever v:a:j has the same ratio on all joints. UR5E_LIMITS do not")
say("   (same v, wrists accelerate 2x faster), so the straight line can cost time: e.g. the slowest joint is a wrist")
say("   bound by v, while an arm joint's tighter a or j bound, scaled onto the line, also slows the shared s(t).")
say("   That is the exact price of the straight path (Ruckig's phase sync falls back to a bent, time-synced path).")

# ---------- 3. re-target mid-motion ----------
say("\n3. Re-target mid-motion (trapezoid, from the current (q, qd))")
qa, qb = np.zeros(6), np.radians([60, -40, 50, 30, -90, 120])
q_new = np.radians([20, -60, 10, 60, -30, 90])
first = line(qa, qb, kind="trapezoid")
t_sw = 0.4 * first.duration
qs, qds, _, _ = first.sample(t_sw)
times = []
for _ in range(1000):
    t0 = time.perf_counter()
    rt = retarget(qs[0], qds[0], q_new)
    times.append(time.perf_counter() - t0)
times = np.array(times) * 1e3
say(f"   first plan {first.duration:.3f} s, target changed at t = {t_sw:.3f} s, qd = {qds[0].round(3)} rad/s")
say(f"   new plan from the moving state: {rt.duration:.3f} s (arrive at {t_sw + rt.duration:.3f} s); "
    f"from rest at the same q it would be {retarget(qs[0], np.zeros(6), q_new).duration:.3f} s")
vp, ap, _ = peaks(rt)
say(f"   peak |v|/v_max {(vp / L.v).round(3)}  peak |a|/a_max {(ap / L.a).round(3)}")
say(f"   planning time (Python, 6 joints, bisection stretch, 1000 calls): mean {times.mean():.2f} ms, "
    f"p99 {np.percentile(times, 99):.2f} ms, max {times.max():.2f} ms  (not hard real-time: GC, allocation)")
if ruckig is not None:
    otg, inp, trk = ruckig.Ruckig(6), ruckig.InputParameter(6), ruckig.Trajectory(6)
    inp.current_position, inp.current_velocity = list(qs[0]), list(qds[0])
    inp.current_acceleration = inp.target_velocity = inp.target_acceleration = [0.0] * 6
    inp.target_position = list(q_new)
    inp.max_velocity, inp.max_acceleration, inp.max_jerk = list(L.v), list(L.a), list(L.j)
    rt_times = []
    for _ in range(1000):
        t0 = time.perf_counter()
        otg.calculate(inp, trk)
        rt_times.append(time.perf_counter() - t0)
    rt_times = np.array(rt_times) * 1e6
    inp.max_jerk = [1e7] * 6
    otg.calculate(inp, trk)
    say(f"   Ruckig with jerk -> inf (1e7) same re-target: {trk.duration:.3f} s (= ours: the gap below is the jerk limit)")
    inp.max_jerk = list(L.j)
    otg.calculate(inp, trk)
    say(f"   Ruckig (jerk-limited, C++) same re-target: {trk.duration:.3f} s, mean {rt_times.mean():.0f} us, "
        f"p99 {np.percentile(rt_times, 99):.0f} us, max {rt_times.max():.0f} us per plan (incl. Python call)")
# Jerk at the switch when re-targeting from a moving S-curve (our re-target ignores the current acceleration)
sc_line = line(qa, qb)
q_s, qd_s, qdd_s, _ = sc_line.sample(0.15)
rt_s = retarget(q_s[0], qd_s[0], q_new)
qdd_after = rt_s.sample(0.0)[2][0]
jump = np.abs(qdd_after - qdd_s[0])
say(f"   re-target from a moving S-curve (t = 0.15 s): acceleration steps by up to {jump.max():.2f} rad/s^2 "
    f"(joint {jump.argmax() + 1}, <= 2 a_max)")
ratio = jump / 0.008 / L.j
say(f"   over one 8 ms cycle, jerk / j_max per joint: {ratio.round(1)}; worst = joint {ratio.argmax() + 1} "
    f"({jump[ratio.argmax()]:.2f} rad/s^2 step vs j_max {L.j[ratio.argmax()]:.0f}) = {ratio.max():.0f}x. "
    "The trapezoid re-target then has infinite jerk at")
say("   every later switch too. Step 7 needs Ruckig with (q, qd, qdd) or an acceleration rate limit.")

fig, axs = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
t_old = np.linspace(0, first.duration, 2000)
t_new = np.linspace(0, rt.duration, 2000)
yo, yn = first.sample(t_old), rt.sample(t_new)
for jn, c in ((0, BLUE), (2, ORANGE), (4, AQUA)):
    for ax, k in zip(axs, range(3)):
        m = t_old <= t_sw
        ax.plot(t_old[~m], yo[k][~m, jn], color=c, lw=1, ls=":")
        ax.plot(t_old[m], yo[k][m, jn], color=c, lw=2, label=f"joint {jn + 1}" if k == 0 else None)
        ax.plot(t_sw + t_new, yn[k][:, jn], color=c, lw=2)
for ax, lab in zip(axs, ("position [rad]", "velocity [rad/s]", "acceleration [rad/s²]")):
    ax.axvline(t_sw, color=GREY, lw=1, ls="--")
    ax.set_ylabel(lab)
    ax.grid(alpha=0.25)
axs[0].scatter([t_sw + rt.duration] * 3, q_new[[0, 2, 4]], color=INK, s=20, zorder=3)
axs[0].legend(frameon=False, ncol=3)
axs[0].set_title(f"Target changed at t = {t_sw:.2f} s (dashed line); dotted = old plan. "
                 "Position and velocity stay continuous", fontsize=10)
axs[2].set_xlabel("time [s]")
fig.tight_layout()
fig.savefig(OUT / "retarget.png", dpi=120)
plt.close(fig)

# ---------- 4. step-4 corrected path -> sampled joint trajectory ----------
say("\n4. Step-4 corrected path -> one sampled joint trajectory (stop at every waypoint)")
scene = UR5eScene()
q_meas = measurement_joints(scene.dh)
taught = teach_path(T_BASE_PARTREF, taught_waypoints_in_base(), WAYPOINT_NAMES)
T_part = random_part_pose(np.random.default_rng(4))
res = correct_path(T_part, taught, q_meas, dh=scene.dh, joint_limits=scene.joint_limits, T_flange_tool=T_FLANGE_TOOL)
assert res.accepted, res.reason
for kind in ("trapezoid", "scurve"):
    traj = waypoints(q_meas, res.q_path, kind=kind)
    say(f"   {kind:9s}: segments {[round(p.duration, 3) for p in traj.parts]} s, total {traj.duration:.3f} s")
traj = waypoints(q_meas, res.q_path)
for dt in (0.008, 0.002):
    t, q, qd, qdd = sample_fixed_rate(traj, dt)
    say(f"   S-curve sampled at {dt * 1e3:.0f} ms: {len(t)} setpoints, last = q_path[-1] exactly: "
        f"{np.array_equal(q[-1], res.q_path[-1])}, max per-cycle step {np.degrees(np.abs(np.diff(q, axis=0)).max()):.3f} deg")
vp, ap, jp = peaks(traj)
say(f"   peak |v|/v_max {(vp / L.v).round(3)}\n   peak |a|/a_max {(ap / L.a).round(3)}\n   peak |j|/j_max {(jp / L.j).round(3)}")
# TCP deviation from the straight Cartesian seam (joint-space lines are not Cartesian lines)
seam = traj.parts[2]  # seam1 -> seam2
ts = np.linspace(0, seam.duration, 201)
p_tcp = np.array([(fk(q, scene.dh) @ T_FLANGE_TOOL).t for q in seam.sample(ts)[0]])
a_, b_ = p_tcp[0], p_tcp[-1]
d = np.linalg.norm(np.cross(p_tcp - a_, b_ - a_), axis=1) / np.linalg.norm(b_ - a_)
say(f"   seam1->seam2 (4 cm): TCP leaves the straight Cartesian segment by up to {d.max() * 1e3:.2f} mm "
    "(joint-space line, not a linear move)")

t, q, qd, qdd = sample_fixed_rate(traj, 0.008)
fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
cols = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#6a4ce2"]
for jn in range(6):
    axs[0].plot(t, np.degrees(q[:, jn]), color=cols[jn], lw=2, label=f"q{jn + 1}")
    axs[1].plot(t, np.degrees(qd[:, jn]), color=cols[jn], lw=2)
starts = np.cumsum([0] + [p.duration for p in traj.parts])
for ax in axs:
    for s in starts:
        ax.axvline(s, color=GREY, lw=0.8, ls="--")
    ax.grid(alpha=0.25)
for s, name in zip(starts[1:], WAYPOINT_NAMES):
    axs[0].text(s, axs[0].get_ylim()[1], name, fontsize=7, ha="center", va="bottom", color=GREY)
axs[0].set_ylabel("joint [deg]")
axs[1].set_ylabel("joint speed [deg/s]")
axs[1].set_xlabel("time [s] (8 ms setpoints)")
fig.legend(*axs[0].get_legend_handles_labels(), ncol=6, frameon=False, fontsize=8, loc="lower center")
fig.suptitle("Step-4 corrected path: transfer + 5 segments, synchronised S-curves, stop at each waypoint", fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "step4_path_joints.png", dpi=120)
plt.close(fig)

# MuJoCo frame strip (cheap: 6 offscreen renders; no GIF, imageio is not installed)
part = dict(type="box", size=PART_SIZE / 2, pos=T_part.t - T_part.R @ [0, 0, PART_SIZE[2] / 2], mat=T_part.R,
            rgba=(0.9, 0.6, 0.2, 1))
frames = []
for tf in np.linspace(0, traj.duration, 6):
    scene.set_joints(traj.sample(tf)[0][0])
    frames.append(scene.render(400, 300, azimuth=150, elevation=-30, distance=1.2, lookat=(0.35, 0.1, 0.3),
                               markers=[part]))
fig, axs = plt.subplots(1, 6, figsize=(18, 3.2))
for ax, img, tf in zip(axs, frames, np.linspace(0, traj.duration, 6)):
    ax.imshow(img)
    ax.set_title(f"t = {tf:.2f} s", fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "step4_path_mujoco.png", dpi=100)
plt.close(fig)

(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print("wrote", OUT)
