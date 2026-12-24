"""Write steps/07_dynamic_guidance/results/: numbers.txt, tracking_error.png, tracking_mujoco.png.

Run from the repo root:  python steps/07_dynamic_guidance/make_results.py   (~1 min)
"""

import gc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from control.tracking import TrackingConfig, TrackingController  # noqa: E402
from core.ur5e import fk_frames, ik_closest  # noqa: E402
from planning.collision import CollisionModel  # noqa: E402
from core.transforms import pose_error  # noqa: E402
from sim.cell import (PART_SIZE, Q_HOME, T_FLANGE_TOOL, T_PART_TOOL_TAUGHT, X_TRUE, calibrated_mount,  # noqa: E402
                      cell_obstacles)
from sim.conveyor import DelayedCamera, demo_conveyor, simulate  # noqa: E402
from sim.scene import UR5eScene  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
scene = UR5eScene()
DH, LIM = scene.dh, scene.joint_limits
SPEED, LATENCY, PERIOD = 0.2, 0.080, 0.05
DURATION, T_SS = 4.0, 2.0           # s; steady state = after 2 s
SEEDS = range(5)
T_PART_TOOL = T_PART_TOOL_TAUGHT[0]  # hover 10 cm above the seam start
conv = demo_conveyor(SPEED)
q0 = ik_closest(conv.T_base_part(0.0) @ T_PART_TOOL, Q_HOME, DH, T_flange_tool=T_FLANGE_TOOL)
FIXTURE = cell_obstacles()[0]       # the step-6 wall; the part moves, so it is not a static box here
CM = CollisionModel(DH, [FIXTURE], margin=0.02, T_flange_tool=T_FLANGE_TOOL)
X_CAL = calibrated_mount(seed=0)    # step-3 estimate of the camera mount (15 views, 45 deg spread)


def run(seed, duration=DURATION, conveyor=conv, X=X_TRUE, **kw):
    """The controller uses X (its belief of the mount); the camera always images with X_TRUE."""
    cfg = TrackingConfig(T_PART_TOOL, X, T_FLANGE_TOOL, DH, LIM, **kw)
    cam = DelayedCamera(X_TRUE, period=PERIOD, latency=LATENCY, rng=np.random.default_rng(seed))
    gc.collect()
    return simulate(TrackingController(cfg, q0), conveyor, cam, duration)


VARIANTS = [  # (key, label, config)
    ("a", "(a) naive: newest image + flange pose NOW, no prediction", dict(mode="naive")),
    ("b", "(b) flange pose AT CAPTURE, no prediction", dict(mode="capture")),
    ("c", "(c) capture pose + Kalman + prediction + feedforward", dict(mode="full", collision_model=CM)),
    ("a_ff", "(a') = (a) + belt-encoder velocity feedforward", dict(mode="naive", belt_velocity=conv.velocity_base)),
    ("b_ff", "(b') = (b) + belt-encoder velocity feedforward", dict(mode="capture", belt_velocity=conv.velocity_base)),
    ("c_ruckig", "(c) with Ruckig as the smoother instead of the PD", dict(mode="full", backend="ruckig")),
    ("c_cal", "(c) with the step-3 CALIBRATED mount instead of X_TRUE", dict(mode="full", X=X_CAL)),
]
lines = [f"Step 07 dynamic guidance: belt {SPEED} m/s along base +y, camera {1 / PERIOD:.0f} Hz, latency "
         f"{LATENCY * 1e3:.0f} ms, noise 0.5 mm / 0.1 deg; 125 Hz loop, {DURATION} s per run, "
         f"steady state t >= {T_SS} s, seeds {list(SEEDS)}",
         "tool target: 10 cm above the seam start of the moving part (T_part_tool = taught approach point)",
         "", "== Tool position error vs the true moving target (mm), steady state, all seeds pooled =="]
logs, compute = {}, []
for key, label, kw in VARIANTS:
    errs, reasons = [], set()
    for s in SEEDS:
        log = run(s, **kw)
        errs.append(log.err[log.t >= T_SS])
        reasons.add(log.reason or "-")
        if s == 0:
            logs[key] = log
        if key == "c":
            compute.append(log.compute[np.array(log.status) == "tracking"])
    e = np.concatenate(errs) * 1e3
    lines.append(f"{label:58s} mean {e.mean():6.2f}  p95 {np.percentile(e, 95):6.2f}  max {e.max():6.2f}"
                 f"   stop: {', '.join(sorted(reasons))}")

age = LATENCY + PERIOD / 2
kd_over_kp = 16.0 / 64.0
lines += ["", "== Why: error ~ v x delay ==",
          f"mean image age at a tick = latency + period/2 = {age * 1e3:.0f} ms -> v x age = {SPEED * age * 1e3:.1f} mm "
          f"(compare b')",
          f"PD without velocity feedforward lags kd/kp x v = {kd_over_kp:.2f} s x v = {SPEED * kd_over_kp * 1e3:.1f} mm "
          f"(b = b' + this)",
          "naive (a): image (camera-relative, t_c) + flange NOW. While the robot moves WITH the part the two errors "
          "cancel, so (a) < (b) here;",
          "  it is wrong whenever the robot moves differently from the part (approach, seam travel, speed change): "
          "tests/test_conveyor.py: static part, robot moving -> ~26 mm error vs 0.001 mm with the capture pose.",
          "naive + encoder feedforward (a') is not 0 because its base estimate is FROZEN between images (no "
          "prediction): ~ v x (period/2 + arrival-to-tick quantisation) = 0.2 m/s x ~28 ms = 5.6 mm.",
          "  So in steady tracking, capture pose + prediction buys 5.6 -> 0.54 mm over a camera-relative loop with "
          "encoder feedforward; its big value is in transients (approach, seam travel, speed changes).",
          "b' measured 22.4 mm vs v x age = 21.0 mm predicted: the extra ~1.4 mm is arrival-to-tick quantisation "
          "(images arrive between 8 ms ticks).",
          "ruckig: time-optimal re-planning to a target that keeps moving chatters (bang-bang limit cycle).",
          f"calibrated mount: X_cal vs X_TRUE = {pose_error(X_CAL, X_TRUE)[0] * 1e3:.2f} mm / "
          f"{np.degrees(pose_error(X_CAL, X_TRUE)[1]):.3f} deg; the mount error is a near-constant bias at the part "
          "(lever arm ~0.3 m), added to the tracking error."]

c = np.concatenate(compute) * 1e3
lines += ["", "== Loop compute time, mode (c) incl. per-setpoint collision check vs the fixture, tracking ticks only ==",
          f"n = {len(c)} ticks: mean {c.mean():.3f} ms, p99 {np.percentile(c, 99):.3f} ms, max {c.max():.3f} ms; "
          f"budget 8 ms -> misses {(c > 8.0).sum()} ({100 * (c > 8.0).mean():.2f} %)",
          "(Python, perf_counter around controller.step; simulated time drives the logic. Not hard real-time: "
          "GC/OS pauses are why step 8 is C++.)"]

lines += ["", "== Part leaving the workspace (8 s runs, the belt carries the part to y = 1.3 m) =="]
for tag, kw in (("with the step-6 fixture wall checked", dict(collision_model=CM)), ("without obstacles", {})):
    long = run(0, duration=8.0, **kw)
    i = long.status.index("stopped")
    lines.append(f"{tag}: stopped at t = {long.t[i]:.3f} s, part at y = {conv.T_base_part(long.t[i]).t[1]:.3f} m: "
                 f"{long.reason}; final max |qd| = {np.abs(long.qd[-1]).max():.1e} rad/s (jerk-limited brake)")

lines += ["", "== Joint-limit stop: joint-1 upper limit set to its value at t = 2 s (joint 1 at ~0.45 rad/s) =="]
ref = run(0, duration=2.0)
lim = LIM.copy()
lim[0, 1] = ref.q[-1, 0]
cfg = TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, lim)
lg_lim = simulate(TrackingController(cfg, q0), conv,
                  DelayedCamera(X_TRUE, period=PERIOD, latency=LATENCY, rng=np.random.default_rng(0)), 3.0)
i = lg_lim.status.index("stopped")
lines.append(f"stopped at t = {lg_lim.t[i]:.3f} s: {lg_lim.reason}; max q1 over the run incl. braking = limit "
             f"{(lg_lim.q[:, 0].max() - lim[0, 1]) * 1e3:+.3f} mrad (before the review fix: +52 mrad)")
cl = lg_lim.compute[np.array(lg_lim.status) == "tracking"] * 1e3
lines.append(f"compute while within the worst-case braking distance (0.64 rad) of a limit, so the brake is simulated "
             f"every tick: mean {cl.mean():.2f} ms, p99 {np.percentile(cl, 99):.2f} ms, max {cl.max():.2f} ms")

lines += ["", "== Braking path collision-checked (every accepted setpoint's whole brake; margin 20 mm, "
          "guarantee >= margin/2 = 10 mm) =="]
from core.transforms import Pose  # noqa: E402
from planning.collision import Box  # noqa: E402
P_AHEAD = (demo_conveyor(0.2).T_base_part(1.5) @ T_PART_TOOL).t  # a 4 cm box ON the tool path (review round 2)
CM_AHEAD = CollisionModel(DH, [Box("ahead", Pose(np.eye(3), P_AHEAD, "base", "box"), np.full(3, 0.02))],
                          margin=0.02, T_flange_tool=T_FLANGE_TOOL)
for tag, cm_ in (("box straight ahead", CM_AHEAD), ("angled fixture wall", CM)):
    for v in (0.1, 0.2, 0.3, 0.4):
        lg = run(0, duration=8.0, conveyor=demo_conveyor(v), collision_model=cm_)
        clear = min(cm_.clearance(q).distance for q in lg.q)
        ct = lg.compute[np.array(lg.status) == "tracking"] * 1e3
        stop = (f"stop at {lg.t[lg.status.index('stopped')]:.3f} s ({lg.reason.split(':')[0]})"
                if lg.reason else "no stop in 8 s")
        lines.append(f"{tag:20s} belt {v} m/s: {stop}, min clearance over the run incl. braking {clear * 1e3:5.1f} mm; "
                     f"compute mean {ct.mean():.2f} / p99 {np.percentile(ct, 99):.2f} / max {ct.max():.2f} ms")
lines.append("Before round 3 (setpoints only, brake unchecked), box ahead: +10.4 / -3.6 / -15.8 / -25.9 mm at "
             "0.1 / 0.2 / 0.3 / 0.4 m/s (reviewer's repro).")

# --- plot ------------------------------------------------------------------------------
COL = {"a": "#257de0", "b": "#f47230", "c": "#00b894", "b_ff": "#f2a600"}
fig, ax = plt.subplots(figsize=(8, 4.2))
for key, name in (("a", "(a) naive"), ("b", "(b) capture pose"), ("b_ff", "(b') capture + encoder ff"),
                  ("c", "(c) full")):
    lg = logs[key]
    ax.plot(lg.t, np.maximum(lg.err * 1e3, 1e-2), color=COL[key], lw=1.6, label=name)
    ax.annotate(name, (lg.t[-1], lg.err[-1] * 1e3), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color="#333333")
ax.axhline(SPEED * age * 1e3, color="#9c9c9c", lw=1, ls="--")
ax.text(1.5, SPEED * age * 1e3 * 0.72, f"v x image age = {SPEED * age * 1e3:.0f} mm", fontsize=8, color="#555555")
ax.set_yscale("log")
ax.set_xlim(0, DURATION + 1.1)
ax.set_xlabel("time (s)")
ax.set_ylabel("tool position error (mm, log)")
ax.set_title(f"Tracking a part at {SPEED} m/s with {LATENCY * 1e3:.0f} ms camera latency (seed 0)", fontsize=10)
ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "tracking_error.png", dpi=110)
plt.close(fig)

# --- MuJoCo frame strip ----------------------------------------------------------------
lg = logs["c"]
frames, titles = [], []
for tf in (0.0, 1.0, 2.0, 3.0, 4.0):
    k = int(round(tf / 0.008))
    q = lg.q[k]
    scene.set_joints(q)
    T_part = conv.T_base_part(lg.t[k])
    F6 = fk_frames(q, DH)[-1]
    tip = F6[:3, :3] @ T_FLANGE_TOOL.t + F6[:3, 3]
    markers = [dict(type="box", size=PART_SIZE / 2, pos=T_part.apply([0, 0, -PART_SIZE[2] / 2]), mat=T_part.R,
                    rgba=(0.96, 0.45, 0.19, 1)),
               dict(type="box", size=[0.15, 0.6, 0.002], pos=[0.5, 0.15, 0.001], rgba=(0.3, 0.3, 0.3, 1)),
               dict(type="capsule", size=[0.01, np.linalg.norm(T_FLANGE_TOOL.t) / 2, 0], pos=(F6[:3, 3] + tip) / 2,
                    mat=F6[:3, :3], rgba=(0.2, 0.8, 0.4, 1)),
               dict(type="sphere", size=[0.012, 0, 0], pos=(T_part @ T_PART_TOOL).t, rgba=(0.15, 0.5, 0.9, 1))]
    frames.append(scene.render(400, 340, azimuth=200, elevation=-25, distance=1.7, lookat=(0.3, 0.1, 0.2),
                               show_frames=False, markers=markers))
    titles.append(f"t = {lg.t[k]:.1f} s, error {lg.err[k] * 1e3:.1f} mm")
fig, axs = plt.subplots(1, len(frames), figsize=(3.2 * len(frames), 3.0))
for ax, img, title in zip(axs, frames, titles):
    ax.imshow(img), ax.set_title(title, fontsize=8), ax.axis("off")
fig.suptitle("UR5e following a part on a 0.2 m/s belt (mode c). Orange = part, green = 10 cm tool, "
             "blue dot = target 10 cm above the seam start", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "tracking_mujoco.png", dpi=100)
plt.close(fig)

(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
