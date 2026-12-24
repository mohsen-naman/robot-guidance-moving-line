"""Write steps/04_static_guidance/results/: numbers.txt, error_split.png, corrected_path_mujoco.png.

Run from the repo root:  python steps/04_static_guidance/make_results.py   (~5 s)

Real-line flow, simulated:
  1. calibrate X = T_flange_camera with step 3 (15 views, noisy camera) -> X_cal != X_TRUE
  2. teach: operator jogs the waypoints on the reference part; the reference pose is either
       (A) CAD: the true T_base_partref (known exactly; e.g. a fixture), or
       (B) camera: measured at teach time with X_cal from the measurement pose (10 shots averaged)
  3. 100 cycles: part lands at a random pose, robot at the measurement pose, camera (noisy) gives
     T_camera_part, T_base_part = T_base_flange @ X_cal @ T_camera_part, correct_path -> joints.
     Error = FK(joints, TCP) vs the TRUE waypoint on the TRUE part.
"""

import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from calib.hand_eye import calibrate_eye_in_hand, plan_calibration_joints, robot_poses  # noqa: E402
from control.static_guidance import MAX_OFFSET_DEFAULT, correct_path, correct_waypoints, measure_part_pose, teach_path  # noqa: E402
from core.transforms import Pose, mean_pose, pose_error, rotvec_to_matrix  # noqa: E402
from core.ur5e import fk  # noqa: E402
from sim.camera import SimCamera  # noqa: E402
from sim.cell import (PART_SIZE, Q_HOME, T_BASE_PARTREF, T_FLANGE_TOOL,  # noqa: E402
                      WAYPOINT_NAMES, X_TRUE, measurement_joints, random_part_pose, taught_waypoints_in_base)
from sim.scene import UR5eScene  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
lines = []
scene = UR5eScene()
DH, LIM = scene.dh, scene.joint_limits  # the sim's kinematics: one source
KW = dict(dh=DH, joint_limits=LIM, T_flange_tool=T_FLANGE_TOOL)
N = 100


def say(s=""):
    print(s)
    lines.append(s)


def stats(e, scale, unit):
    e = np.asarray(e) * scale
    return f"median {np.median(e):.3f}  p95 {np.percentile(e, 95):.3f}  max {np.max(e):.3f} {unit}"


# --- 1. hand-eye calibration (step 3), so its error flows into guidance -------------------
rng = np.random.default_rng(0)
T_BASE_TARGET = Pose(rotvec_to_matrix([0.0, 0.0, 0.3]), [0.5, -0.1, 0.0], "base", "target")
T_bf_cal = robot_poses(plan_calibration_joints(T_BASE_TARGET, X_TRUE, 15, np.radians(45), rng, Q_HOME, dh=DH), DH)
cal_cam = SimCamera(X_TRUE, T_BASE_TARGET, rng=rng)
X_cal = calibrate_eye_in_hand(T_bf_cal, [cal_cam.observe(T) for T in T_bf_cal])
ex_t, ex_r = pose_error(X_cal, X_TRUE)

# --- 2. teach --------------------------------------------------------------------------------
q_meas = measurement_joints(DH)
T_bf = fk(q_meas, DH)  # what the controller reports at capture time
cam = SimCamera(X_TRUE, T_BASE_PARTREF, rng=rng, target_frame="part")
shots = [cam.observe(T_bf) for _ in range(10)]  # noisy reference shots, averaged
shot_true = cam.true_T_camera_target(T_bf)      # noise-free reference shot (for the split only)
taught_base = taught_waypoints_in_base()  # jogged on the real (reference) part


def taught_by_camera(X, shots):
    return teach_path(mean_pose([measure_part_pose(T_bf, X, T_cp) for T_cp in shots]), taught_base, WAYPOINT_NAMES)


PATH_A = teach_path(T_BASE_PARTREF, taught_base, WAYPOINT_NAMES)      # CAD / fixture reference
PATH_B = taught_by_camera(X_cal, shots)                                # what the line does
# Error-split variants of B: each switches on exactly one error source.
PATH_B_CLEAN_TRUE_X = taught_by_camera(X_TRUE, [shot_true])            # no error at all (= PATH_A)
PATH_B_NOISY_TRUE_X = taught_by_camera(X_TRUE, shots)                  # reference-shot noise only
PATH_B_CLEAN_X_CAL = taught_by_camera(X_cal, [shot_true])              # calibration error only
er_t, er_r = pose_error(PATH_B.T_base_partref, T_BASE_PARTREF)
en_t, en_r = pose_error(PATH_B_NOISY_TRUE_X.T_base_partref, T_BASE_PARTREF)

# (label, taught path, cycle measurement): cycle measurement keys are built in run().
VARIANTS = [
    ("A cycle noise only", PATH_A, "noisy_true_X"),
    ("A calib only", PATH_A, "clean_X_cal"),
    ("A full", PATH_A, "noisy_X_cal"),
    ("B cycle noise only", PATH_B_CLEAN_TRUE_X, "noisy_true_X"),
    ("B ref-shot noise only", PATH_B_NOISY_TRUE_X, "clean_true_X"),
    ("B calib only", PATH_B_CLEAN_X_CAL, "clean_X_cal"),
    ("B full", PATH_B, "noisy_X_cal"),
]

say("== Setup ==")
say(f"hand-eye X_cal (step 3, 15 views, 45 deg): error vs truth {ex_t*1e3:.2f} mm, {np.degrees(ex_r):.3f} deg")
say(f"camera noise per axis: {cam.sigma_trans*1e3:.2f} mm, {np.degrees(cam.sigma_rot):.2f} deg; part ~0.40 m from camera")
say(f"teach (B): reference measured with X_cal, 10 shots averaged: {er_t*1e3:.2f} mm, {np.degrees(er_r):.3f} deg "
    f"from truth (of which shot noise alone, true X: {en_t*1e3:.2f} mm, {np.degrees(en_r):.3f} deg)")
say("part placement per cycle: +-5 cm x/y, +-15 deg yaw, +-2 deg tilt (uniform, in the reference part frame)")
say(f"path: {len(WAYPOINT_NAMES)} waypoints {WAYPOINT_NAMES}, 10 cm TCP; sim DH + Menagerie limits (elbow +-pi)")
say("checks: offset plausibility (8 cm / 20 deg), IK chained from q_meas, joint limits, singularity margins,")
say("        max joint step 60 deg between waypoints; transfer move q_meas -> approach reported, not limited")


# --- 3. cycles -------------------------------------------------------------------------------
def run(n, rng, max_offset=MAX_OFFSET_DEFAULT, **placement):
    """Per cycle: accept flag, reason, transfer, and per-variant (max trans, max rot) waypoint errors."""
    rows = []
    for _ in range(n):
        T_part = random_part_pose(rng, **placement)
        truth = correct_waypoints(T_part, PATH_A)  # true waypoints on the true part
        cam = SimCamera(X_TRUE, T_part, rng=rng, target_frame="part")
        T_cp_true = cam.true_T_camera_target(T_bf)
        T_cp = cam.observe(T_bf)
        meas = {"noisy_X_cal": measure_part_pose(T_bf, X_cal, T_cp),
                "noisy_true_X": measure_part_pose(T_bf, X_TRUE, T_cp),
                "clean_X_cal": measure_part_pose(T_bf, X_cal, T_cp_true),
                "clean_true_X": measure_part_pose(T_bf, X_TRUE, T_cp_true)}
        res = correct_path(meas["noisy_X_cal"], PATH_B, q_meas, max_offset=max_offset, **KW)
        row = {"accepted": res.accepted, "reason": res.reason, "transfer": res.transfer_step}
        if res.accepted:  # end to end: the joints we would send, through FK, vs the truth
            e = [pose_error(fk(q, DH, T_FLANGE_TOOL), T) for q, T in zip(res.q_path, truth)]
            row["B_full_sent"] = np.max(e, axis=0)
            row["max_step"] = np.max(np.abs(np.diff(res.q_path, axis=0)))
        for label, path, key in VARIANTS:
            e = [pose_error(a, b) for a, b in zip(correct_waypoints(meas[key], path), truth)]
            row[label] = np.max(e, axis=0)
        rows.append(row)
    return rows


rows = run(N, np.random.default_rng(1))
ok = [r for r in rows if r["accepted"]]
say()
say(f"== {N} realistic placements (reference B, what is sent) ==")
say(f"accepted: {len(ok)}/{N}  rejects: {dict(Counter(r['reason'] for r in rows if not r['accepted']))}")
E = np.array([r["B_full_sent"] for r in ok])
say("final waypoint error, worst waypoint per cycle, FK of sent joints vs truth:")
say(f"  position: {stats(E[:, 0], 1e3, 'mm')}")
say(f"  rotation: {stats(E[:, 1], np.degrees(1), 'deg')}")
say(f"transfer move q_meas -> approach (max |dq|): {stats([r['transfer'] for r in ok], np.degrees(1), 'deg')}")
say(f"largest joint step between waypoints: {stats([r['max_step'] for r in ok], np.degrees(1), 'deg')}")
say()
say("== Error split (worst waypoint per cycle, same noise draws; each variant switches on ONE source) ==")
split = {}
for label, _, _ in VARIANTS:
    e = np.array([r[label] for r in rows])
    split[label] = e
    say(f"{label:22s} pos {stats(e[:, 0], 1e3, 'mm')} | rot median {np.degrees(np.median(e[:, 1])):.3f} deg")
say("cycle noise = noisy camera in the cycle (true X, exact reference); calib = X_cal, noise-free camera")
say("everywhere; ref-shot noise = true X, clean cycle, reference from the 10 noisy teach shots; full = all.")
say("A = reference from CAD/fixture: the calibration error lands on the part in full.")
say("B = reference measured by the same camera, same X_cal, same capture pose: the hand-eye error mostly")
say("    cancels (what is left ~ |X error| x part motion seen from the camera). The reference-shot noise")
say("    does NOT cancel: it is a constant offset on every cycle -> average more teach shots.")


def category(reason: str) -> str:
    for key in ("implausible", "unreachable", "joint limit", "singularity", "jumps", "outside limits"):
        if key in reason:
            return key
    return reason


def waypoint(reason: str) -> str:
    m = re.match(r"waypoint \d+ \((\w+)\)", reason)
    return m.group(1) if m else "-"


stress_rng = dict(xy=0.5, yaw=np.pi, tilt=np.radians(20))
stress = run(N, np.random.default_rng(2), max_offset=None, **stress_rng)
say()
say(f"== Stress: {N} placements +-50 cm, any yaw, +-20 deg tilt (to exercise the rejects) ==")
say("kinematic checks only (plausibility clamp off):")
say(f"accepted: {sum(r['accepted'] for r in stress)}/{N}")
say(f"reject reasons: {dict(Counter(category(r['reason']) for r in stress if not r['accepted']))}")
say(f"(reason, rejecting waypoint): "
    f"{dict(Counter((category(r['reason']), waypoint(r['reason'])) for r in stress if not r['accepted']))}")
for r in [r for r in stress if not r["accepted"]][:3]:
    say(f"  e.g. {r['reason'][:150]}")
clamped = run(N, np.random.default_rng(2), **stress_rng)
say(f"same placements with the 8 cm / 20 deg plausibility clamp on: accepted {sum(r['accepted'] for r in clamped)}/{N}, "
    f"rejects {dict(Counter(category(r['reason']) for r in clamped if not r['accepted']))}")
(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")

# --- plot: error split -----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.8))
labels, data = [], []
for label, _, _ in VARIANTS:
    labels.append(label.replace(" ", "\n", 1))
    data.append(split[label][:, 0] * 1e3)
ax.boxplot(data, showfliers=True)
ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
ax.set_ylabel("worst waypoint position error [mm]")
ax.set_title(f"Static guidance, {N} random placements: where the error comes from", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "error_split.png", dpi=150)

# --- MuJoCo screenshot: reference part + taught path vs moved part + corrected path -----------
T_part = T_BASE_PARTREF @ Pose(rotvec_to_matrix([0, 0, np.radians(15)]), [0.05, -0.04, 0], "part", "part")
cam = SimCamera(X_TRUE, T_part, rng=np.random.default_rng(3), target_frame="part")
T_meas = measure_part_pose(T_bf, X_cal, cam.observe(T_bf))
res = correct_path(T_meas, PATH_B, q_meas, **KW)
assert res.accepted, res.reason
T_wb = scene.T_world_base()


def box(T_base_part, rgba):
    T = T_wb @ T_base_part
    return {"type": "box", "size": PART_SIZE / 2, "pos": T.apply([0, 0, -PART_SIZE[2] / 2]), "mat": T.R, "rgba": rgba}


def dots(poses, rgba, r=0.008):
    return [{"type": "sphere", "size": [r, 0, 0], "pos": (T_wb @ T).t, "rgba": rgba} for T in poses]


markers = ([box(T_BASE_PARTREF, (0.2, 0.4, 1.0, 0.35)), box(T_part, (0.9, 0.6, 0.2, 0.9))]
           + dots(taught_base, (0.1, 0.3, 1.0, 1.0)) + dots(correct_waypoints(T_meas, PATH_B),
                                                            (1.0, 0.3, 0.0, 1.0)))
scene.set_joints(res.q_path[2])  # robot on seam2 of the corrected path
T_wf = scene.T_world_flange()  # draw the 10 cm tool as a thin cylinder along flange z
markers.append({"type": "cylinder", "size": [0.006, T_FLANGE_TOOL.t[2] / 2, 0],
                "pos": T_wf.apply(T_FLANGE_TOOL.t / 2), "mat": T_wf.R, "rgba": (0.8, 0.8, 0.8, 1)})
img = scene.render(1280, 960, azimuth=150, elevation=-55, distance=0.75, lookat=T_part.t,
                   markers=markers, show_frames=False)
fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(img)
ax.axis("off")
ax.set_title("blue: reference part + taught waypoints   orange: moved part (+5/-4 cm, 15 deg) + corrected waypoints\n"
             "robot at seam2 of the corrected path (IK + checks passed)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "corrected_path_mujoco.png", dpi=150)
print("wrote", OUT)
