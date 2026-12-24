"""Write steps/03_hand_eye/results/: numbers.txt, error_vs_poses_spread.png, calib_poses_mujoco.png.

Run from the repo root:  python steps/03_hand_eye/make_results.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import calib.hand_eye as he  # noqa: E402
from calib.hand_eye import (DegenerateCalibrationError, calibrate_eye_in_hand, hand_eye_residuals,  # noqa: E402
                            holdout_check, plan_calibration_joints, robot_poses)
from core.transforms import Pose, pose_error, rotvec_to_matrix  # noqa: E402
from sim.camera import SIGMA_ROT_DEFAULT, SIGMA_TRANS_DEFAULT, SimCamera  # noqa: E402
from sim.scene import MENAGERIE_UR5E_DH, UR5eScene  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


# Ground truth (unknown to the solver): camera 7 cm off the flange axis, 5 cm out,
# turned ~86 deg about the flange z and tilted a few degrees (a typical bracket).
X_TRUE = Pose(rotvec_to_matrix([0.05, -0.1, 1.5]), [0.03, -0.07, 0.05], "flange", "camera")
T_BASE_TARGET = Pose(rotvec_to_matrix([0.0, 0.0, 0.3]), [0.5, -0.1, 0.0], "base", "target")
Q_HOME = np.array([-0.3, -1.6, 1.6, -1.6, -1.57, 0.0])
TRIALS = 200


def trial(n, spread, seed, sigma_t=SIGMA_TRANS_DEFAULT, sigma_r=SIGMA_ROT_DEFAULT):
    rng = np.random.default_rng(seed)
    T_bf = robot_poses(plan_calibration_joints(T_BASE_TARGET, X_TRUE, n, spread, rng, Q_HOME))
    cam = SimCamera(X_TRUE, T_BASE_TARGET, sigma_t, sigma_r, rng)
    T_ct = [cam.observe(T) for T in T_bf]
    X = calibrate_eye_in_hand(T_bf, T_ct)
    return pose_error(X, X_TRUE), hand_eye_residuals(T_bf, T_ct, X)


# Small spreads trigger the solver's "poorly determined" warning on purpose; the
# sweep measures exactly that regime, so silence it here.
warnings.filterwarnings("ignore", message=".*poorly determined.*")


def sweep(ns, spreads):
    """List of (trials_ok, 2) errors in (mm, deg), and the number of rejected trials.

    A random draw of few poses can be near-degenerate (rotation axes almost
    parallel); the solver then refuses, as it would on site. We count those.
    """
    E, rejected = [], []
    for n, sp in zip(ns, spreads):
        e, bad = [], 0
        for s in range(TRIALS):
            try:
                e.append(trial(n, sp, s)[0])
            except DegenerateCalibrationError:
                bad += 1
        E.append(np.array(e) * [1e3, np.degrees(1.0)])
        rejected.append(bad)
    return E, rejected


say("== Setup ==")
say(f"camera noise per axis: {SIGMA_TRANS_DEFAULT*1e3:.2f} mm, {np.degrees(SIGMA_ROT_DEFAULT):.2f} deg "
    f"(rotation as a left rotvec in the camera frame)")
say("views: camera 0.4 m from target, optical axis tilted up to `spread` from the target normal, "
    "roll +-spread; robot poses from FK of IK-planned joints (official UR5e DH)")
say(f"trials per point: {TRIALS} (different views and noise each)")

(dt, dr), _ = trial(10, np.radians(45), 0, 0.0, 0.0)
say()
say("== Zero noise, 10 poses ==")
say(f"X error: {dt:.1e} m, {dr:.1e} rad")

N_LIST = [3, 4, 5, 6, 8, 10, 15, 20, 30]
SPREAD_FIXED = np.radians(45)
E_n, rej_n = sweep(N_LIST, [SPREAD_FIXED] * len(N_LIST))
SPREAD_LIST_DEG = [5, 10, 15, 20, 30, 45, 60]
N_FIXED = 10
E_s, rej_s = sweep([N_FIXED] * len(SPREAD_LIST_DEG), np.radians(SPREAD_LIST_DEG))


def table(title, xs, xname, E, rej):
    say()
    say(title)
    say(f"{xname:>8} {'median mm':>10} {'p95 mm':>8} {'median deg':>11} {'p95 deg':>8} {'rejected':>9}")
    for x, e, r in zip(xs, E, rej):
        say(f"{x:>8} {np.median(e[:, 0]):>10.2f} {np.percentile(e[:, 0], 95):>8.2f} "
            f"{np.median(e[:, 1]):>11.3f} {np.percentile(e[:, 1], 95):>8.3f} {r:>5}/{TRIALS}")


table(f"== X error vs number of poses (spread {np.degrees(SPREAD_FIXED):.0f} deg) ==", N_LIST, "poses", E_n, rej_n)
table(f"== X error vs rotation spread ({N_FIXED} poses) ==", SPREAD_LIST_DEG, "deg", E_s, rej_s)
say("  rejected = solver refused: rotation axes too close to parallel (DegenerateCalibrationError)")

# What a solver sees on a real line (true X unknown): residuals at a typical setup.
res = [trial(15, np.radians(45), s) for s in range(TRIALS)]
err = np.array([r[0] for r in res]) * [1e3, np.degrees(1.0)]
R = {k: np.median([r[1][k] for r in res]) for k in
     ("target_trans_rms", "target_rot_rms", "axxb_trans_rms", "axxb_rot_rms")}
say()
say("== Residuals a solver sees in practice (15 poses, spread 45 deg, median over trials) ==")
say(f"true X error (unknown on site):        {np.median(err[:, 0]):.2f} mm, {np.median(err[:, 1]):.3f} deg")
say(f"target-in-base scatter (rms):           {R['target_trans_rms']*1e3:.2f} mm, {np.degrees(R['target_rot_rms']):.3f} deg")
say(f"AX vs XB mismatch over all pairs (rms): {R['axxb_trans_rms']*1e3:.2f} mm, {np.degrees(R['axxb_rot_rms']):.3f} deg")
say("  -> scatter ~ camera noise (0.87 mm, 0.17 deg as 3D rms); it does NOT shrink with more poses,")
say("     the X error does. A scatter far above the noise level = bad data or a frame/order bug.")
say("     In-sample, it reads LOW (X was fitted to these stations). Held-out version below.")


def holdout_trial(seed, n=20, k=5):
    rng = np.random.default_rng(seed)
    T_bf = robot_poses(plan_calibration_joints(T_BASE_TARGET, X_TRUE, n, np.radians(45), rng, Q_HOME))
    cam = SimCamera(X_TRUE, T_BASE_TARGET, SIGMA_TRANS_DEFAULT, SIGMA_ROT_DEFAULT, rng)
    T_ct = [cam.observe(T) for T in T_bf]
    h = holdout_check(T_bf, T_ct, k)
    X_in = calibrate_eye_in_hand(T_bf[:n - k], T_ct[:n - k])
    r_in = hand_eye_residuals(T_bf[:n - k], T_ct[:n - k], X_in)
    return h["holdout_trans_rms"], h["holdout_rot_rms"], r_in["target_trans_rms"], r_in["target_rot_rms"]


H = np.median([holdout_trial(s) for s in range(TRIALS)], axis=0)
say()
say("== Held-out site check (fit on 15 stations, predict the target from 5 more; spread 45 deg) ==")
say(f"in-sample target scatter (15 fit stations): {H[2]*1e3:.2f} mm, {np.degrees(H[3]):.3f} deg")
say(f"held-out target error (5 new stations):     {H[0]*1e3:.2f} mm, {np.degrees(H[1]):.3f} deg")
say("  -> use the held-out number for a pass/fail threshold.")

# --- the near-180 deg trap (review round 1) ---------------------------------
# 5 stations, one pair rotated 179.9 deg; same construction as the unit test
# (repo root on sys.path so `tests` imports when run as a script).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_hand_eye import _near_pi_stations  # noqa: E402


def near_pi_errors(max_pair_angle):
    saved, he.MAX_PAIR_ANGLE = he.MAX_PAIR_ANGLE, max_pair_angle
    try:
        return np.array([pose_error(calibrate_eye_in_hand(*_near_pi_stations(179.9, s)), X_TRUE)
                         for s in range(TRIALS)])
    finally:
        he.MAX_PAIR_ANGLE = saved


say()
say("== One station pair at 179.9 deg, default noise, 5 stations ==")
for label, lim in (("all pairs kept (old solver)", np.pi + 1.0), ("pairs > 170 deg dropped", he.MAX_PAIR_ANGLE)):
    e = near_pi_errors(lim)
    say(f"{label:<28} median {np.median(e[:, 0])*1e3:6.2f} mm, worst {e[:, 0].max()*1e3:7.1f} mm / "
        f"{np.degrees(e[:, 1].max()):6.1f} deg, > 10 mm in {np.sum(e[:, 0] > 0.01)}/{TRIALS}")
say("  -> log(R) near 180 deg has an ambiguous axis sign: noise flips beta, alpha ~ -R_X beta.")

(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")

# --- plot: 2x2, rows = mm / deg (one axis per chart), cols = vs poses / vs spread -----
BLUE, TXT2 = "#257de0", "#6b6b6b"
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex="col")
for col, (xs, E, xlabel) in enumerate([(N_LIST, E_n, f"number of poses (spread {np.degrees(SPREAD_FIXED):.0f}°)"),
                                       (SPREAD_LIST_DEG, E_s, f"rotation spread, deg ({N_FIXED} poses)")]):
    for row, unit in enumerate(["translation error, mm", "rotation error, deg"]):
        ax = axes[row, col]
        med = [np.median(e[:, row]) for e in E]
        lo, hi = np.array([np.percentile(e[:, row], [5, 95]) for e in E]).T
        ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.15, linewidth=0, label="5–95 %")
        ax.plot(xs, med, color=BLUE, lw=2, marker="o", ms=5, label="median")
        ax.set_ylim(bottom=0)
        ax.set_ylabel(unit)
        ax.grid(True, color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if row == 1:
            ax.set_xlabel(xlabel)
        if row == 0 and col == 0:
            ax.legend(frameon=False)
fig.suptitle(f"Eye-in-hand calibration error (Park–Martin), camera noise "
             f"{SIGMA_TRANS_DEFAULT*1e3:.1f} mm / {np.degrees(SIGMA_ROT_DEFAULT):.1f}° per axis, "
             f"{TRIALS} trials per point", fontsize=10)
fig.text(0.5, 0.005, "Simulated data (sim/camera.py); error = estimated vs true T_flange_camera",
         ha="center", fontsize=8, color=TXT2)
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
fig.savefig(OUT / "error_vs_poses_spread.png", dpi=110)

# --- MuJoCo: UR5e at 4 calibration poses, camera and target frames drawn ------------
scene = UR5eScene()
Q = plan_calibration_joints(T_BASE_TARGET, X_TRUE, 4, np.radians(45), np.random.default_rng(3),
                            Q_HOME, dh=MENAGERIE_UR5E_DH)


def add_frame(scn, T_world: Pose, length=0.08, width=0.006):
    for k, rgba in enumerate(([1, 0, 0, 1], [0, 0.8, 0, 1], [0, 0.3, 1, 1])):
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, T_world.t, T_world.t + length * T_world.R[:, k])
        scn.ngeom += 1


fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
cam = mujoco.MjvCamera()
cam.azimuth, cam.elevation, cam.distance = 200.0, -20.0, 1.25
cam.lookat[:] = (0.4, -0.1, 0.25)
with mujoco.Renderer(scene.model, height=420, width=480) as r:
    for i, (ax, q) in enumerate(zip(axes, Q)):
        scene.set_joints(q)
        T_wb = scene.T_world_base()
        r.update_scene(scene.data, camera=cam)
        add_frame(r.scene, T_wb @ T_BASE_TARGET, 0.1, 0.008)
        T_world_camera = scene.T_world_flange() @ X_TRUE
        add_frame(r.scene, T_world_camera)
        # Optical axis: thin line from the camera to the target origin.
        g = r.scene.geoms[r.scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([1, 1, 0, 1], dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 2.0, T_world_camera.t, (T_wb @ T_BASE_TARGET).t)
        r.scene.ngeom += 1
        ax.imshow(r.render())
        ax.set_title(f"calibration pose {i + 1}", fontsize=9)
        ax.axis("off")
fig.suptitle("UR5e at 4 planned calibration poses: camera frame (small) on the flange, "
             "target frame (large) on the floor; x red, y green, z blue; yellow = optical axis (camera z)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "calib_poses_mujoco.png", dpi=90)
print("wrote", OUT)
