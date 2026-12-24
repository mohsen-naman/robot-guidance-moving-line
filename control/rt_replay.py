"""Replay files: record the step-7 loop in Python, replay it through the C++ port (cpp/).

A replay file holds everything the loop sees: the configuration, q0, and for every
125 Hz tick the time and the measurements that arrived before it (capture time,
arrival time, T_camera_part, T_base_flange at capture). Python and C++ both run the
SAME ticks with the SAME measurements, so their outputs must agree to rounding.

Text, one token per number, written with repr (17 significant digits): every double
crosses the file exactly. Format (keys in this order):
    rt_replay 1 | dt | q0 (6) | T_part_tool, T_flange_camera, T_flange_tool (R row-major 9 + t 3)
    | dh_d, dh_a, dh_alpha (6 each) | joint_lo, joint_hi (6) | v_max, a_max, j_max (6)
    | sigma_meas | accel_psd | rot_smoothing | min_updates | max_meas_age | max_goal_step
    | ff_speed_fraction | command_latency | sing_thresholds (shoulder, elbow, wrist)
    | ticks N | N x ("tick" t n, then n x "meas" t_c t_a T_camera_part(12) T_base_flange(12))
Output (Python reference and C++ rt_replay), one line per tick:
    t status reason q(6) qd(6) qdd(6) kf_t kf_x(6) n_updates

Scope: mode "full", backend "simple", no collision model (the C++ port has none).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from control.tracking import TrackingConfig, TrackingController
from core.transforms import Pose

STATUS = {"waiting": 0, "tracking": 1, "stopped": 2}
# Same order as rt::Reason in cpp/include/rt/tracker.hpp. Python reasons are prose;
# each starts with one of these prefixes. (C++-only codes: 9 ClockOffset, 10 Watchdog.)
REASONS = ["", "vision lost", "part out of reach", "IK goal outside the joint limits", "IK goal near singularity",
           "IK goal jumped", "feedforward joint speed above limit", "joint limit ahead", "brake does not converge"]


def reason_code(reason: str) -> int:
    if not reason:
        return 0
    for i, prefix in enumerate(REASONS[1:], start=1):
        if reason.startswith(prefix):
            return i
    raise ValueError(f"no C++ reason code for {reason!r}")


class RecordingController(TrackingController):
    """TrackingController that records every tick's inputs and outputs (the replay)."""

    def __init__(self, cfg: TrackingConfig, q0):
        if cfg.mode != "full" or cfg.backend != "simple" or cfg.collision_model is not None:
            raise ValueError("the C++ port covers mode='full', backend='simple', no collision model")
        super().__init__(cfg, q0)
        self.q0 = np.asarray(q0, float).copy()
        self.ticks: list[tuple[float, list]] = []
        self.rows: list[np.ndarray] = []
        self.compute: list[float] = []

    def step(self, t, measurements=()):
        meas = list(measurements)
        t0 = time.perf_counter()
        sp = super().step(t, meas)
        self.compute.append(time.perf_counter() - t0)
        self.ticks.append((float(t), meas))
        kf = self.kf
        x = np.zeros(6) if kf.x is None else kf.x
        self.rows.append(np.concatenate([[t, STATUS[sp.status], reason_code(sp.reason)], sp.q, sp.qd, sp.qdd,
                                         [kf.t or 0.0], x, [kf.n_updates]]))
        return sp


def _nums(xs) -> str:
    return " ".join(repr(float(x)) for x in np.ravel(xs))


def _pose(T: Pose) -> str:
    return _nums(np.concatenate([T.R.ravel(), T.t]))


def write_replay(path, rec: RecordingController) -> None:
    cfg = rec.cfg
    th = cfg.singularity_thresholds
    lines = [
        "rt_replay 1", f"dt {_nums([cfg.dt])}", f"q0 {_nums(rec.q0)}",
        f"T_part_tool {_pose(cfg.T_part_tool)}", f"T_flange_camera {_pose(cfg.T_flange_camera)}",
        f"T_flange_tool {_pose(cfg.T_flange_tool)}",
        f"dh_d {_nums(cfg.dh.d)}", f"dh_a {_nums(cfg.dh.a)}", f"dh_alpha {_nums(cfg.dh.alpha)}",
        f"joint_lo {_nums(cfg.joint_limits[:, 0])}", f"joint_hi {_nums(cfg.joint_limits[:, 1])}",
        f"v_max {_nums(cfg.limits.v)}", f"a_max {_nums(cfg.limits.a)}", f"j_max {_nums(cfg.limits.j)}",
        f"sigma_meas {_nums([cfg.sigma_meas])}", f"accel_psd {_nums([cfg.accel_psd])}",
        f"rot_smoothing {_nums([cfg.rot_smoothing])}", f"min_updates {cfg.min_updates}",
        f"max_meas_age {_nums([cfg.max_meas_age])}", f"max_goal_step {_nums([cfg.max_goal_step])}",
        f"ff_speed_fraction {_nums([cfg.ff_speed_fraction])}", f"command_latency {_nums([cfg.command_latency])}",
        f"sing_thresholds {_nums([th['shoulder'], th['elbow'], th['wrist']])}",
        f"ticks {len(rec.ticks)}",
    ]
    for t, meas in rec.ticks:
        lines.append(f"tick {_nums([t])} {len(meas)}")
        lines += [f"meas {_nums([m.t_capture, m.t_arrival])} {_pose(m.T_camera_part)} {_pose(m.T_base_flange)}"
                  for m in meas]
    Path(path).write_text("\n".join(lines) + "\n")


def write_outputs(path, rec: RecordingController) -> None:
    np.savetxt(path, np.array(rec.rows), fmt="%.17g")


class Comparison(NamedTuple):
    max_abs: dict          # per output group: q, qd, qdd, kf_x, kf_t -> max |Python - C++|
    same_status: bool      # status and reason code identical on every tick
    first_status_diff: int  # tick index of the first status/reason mismatch (-1 if none)


def compare_outputs(py_path, cpp_path) -> Comparison:
    a, b = np.loadtxt(py_path, ndmin=2), np.loadtxt(cpp_path, ndmin=2)
    if a.shape != b.shape:
        raise ValueError(f"output shapes differ: {a.shape} vs {b.shape}")
    if np.max(np.abs(a[:, 0] - b[:, 0])) != 0.0:
        raise ValueError("tick times differ")
    cols = {"q": slice(3, 9), "qd": slice(9, 15), "qdd": slice(15, 21), "kf_t": slice(21, 22), "kf_x": slice(22, 28)}
    max_abs = {k: float(np.max(np.abs(a[:, s] - b[:, s]))) for k, s in cols.items()}
    st = np.any(a[:, [1, 2, 28]] != b[:, [1, 2, 28]], axis=1)
    return Comparison(max_abs, not st.any(), int(np.argmax(st)) if st.any() else -1)


# --------------------------------------------------------------------------------------
# The step-7 scenario (same cell, belt, camera as steps/07_dynamic_guidance)
# --------------------------------------------------------------------------------------
def record_step7(speed: float = 0.2, duration: float = 4.0, seed: int = 0, joint_hi_override: dict | None = None,
                 latency: float = 0.08, period: float = 0.05, jitter: float = 0.0,
                 drop: frozenset = frozenset()) -> RecordingController:
    """Run the step-7 closed loop (mode "full", no obstacles) and return the recording.

    joint_hi_override {joint index: upper limit (rad)} forces a joint-limit stop.
    drop (capture indices that never arrive) forces a vision-lost stop; a fast camera (small
    period) with latency jitter delivers several images per tick, out of capture order (sort and
    stale-image paths).
    Deterministic: the camera noise comes from default_rng(seed).
    """
    from core.ur5e import ik_closest
    from sim.cell import Q_HOME, T_FLANGE_TOOL, T_PART_TOOL_TAUGHT, X_TRUE
    from sim.conveyor import DelayedCamera, demo_conveyor, simulate
    from sim.scene import MENAGERIE_JOINT_LIMITS, MENAGERIE_UR5E_DH  # the step-7 scene's kinematics

    T_part_tool = T_PART_TOOL_TAUGHT[0]
    conv = demo_conveyor(speed)
    q0 = ik_closest(conv.T_base_part(0.0) @ T_part_tool, Q_HOME, MENAGERIE_UR5E_DH, T_flange_tool=T_FLANGE_TOOL)
    lim = MENAGERIE_JOINT_LIMITS.copy()
    for j, hi in (joint_hi_override or {}).items():
        lim[j, 1] = hi
    cfg = TrackingConfig(T_part_tool, X_TRUE, T_FLANGE_TOOL, MENAGERIE_UR5E_DH, lim, mode="full")
    rec = RecordingController(cfg, q0)
    cam = DelayedCamera(X_TRUE, period=period, latency=latency, jitter=jitter, drop=frozenset(drop),
                        rng=np.random.default_rng(seed))
    simulate(rec, conv, cam, duration)
    return rec
