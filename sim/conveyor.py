"""A part on a constant-speed conveyor, a delayed noisy camera, and the closed-loop sim.

Ground truth of the simulation (the controller never reads it):
- `Conveyor.T_base_part(t)`: the part slides along the belt x axis at `speed`.
- `DelayedCamera`: takes an image every `period` s (not a multiple of the 8 ms
  control tick, so captures fall BETWEEN ticks), measures T_camera_part with
  the step-3 SimCamera noise model, and delivers it `latency` (+ jitter) s later,
  stamped with the robot flange pose at capture time from the robot pose history.
- `simulate(...)`: the 125 Hz loop. The robot follows the commanded joints
  exactly (kinematic, linear between ticks), the camera looks with the TRUE
  flange pose and the TRUE mount, the controller gets only measurements.

Frames: base (robot DH base), conveyor (x = belt direction, z up, on the belt
surface), part (top-face centre, as in sim/cell.py), flange, camera, tool.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from control.tracking import Measurement, PoseHistory, TrackingController
from core.transforms import Pose, rotvec_to_matrix
from core.ur5e import fk
from sim.camera import SIGMA_ROT_DEFAULT, SIGMA_TRANS_DEFAULT, SimCamera
from sim.cell import PART_SIZE


@dataclass(frozen=True)
class Conveyor:
    T_base_conveyor: Pose    # belt frame: x = direction of travel
    speed: float             # m/s along conveyor x
    T_conveyor_part0: Pose   # part pose on the belt at t = 0

    def __post_init__(self):
        if (self.T_base_conveyor.parent, self.T_base_conveyor.child) != ("base", "conveyor"):
            raise ValueError("T_base_conveyor must be T_base_conveyor")
        if (self.T_conveyor_part0.parent, self.T_conveyor_part0.child) != ("conveyor", "part"):
            raise ValueError("T_conveyor_part0 must be T_conveyor_part")

    @property
    def velocity_base(self) -> np.ndarray:
        """Part velocity in base (m/s): what a belt encoder would give."""
        return self.speed * self.T_base_conveyor.R[:, 0]

    def T_base_part(self, t: float) -> Pose:
        shift = Pose(np.eye(3), [self.speed * t, 0.0, 0.0], "conveyor", "conveyor")
        return self.T_base_conveyor @ shift @ self.T_conveyor_part0


# Demo line: belt along base +y at x = 0.5 m, surface on the floor plane (z = 0).
# The part enters at y = -0.30 m, yawed 0.3 rad in base like the step-4 reference.
T_BASE_CONVEYOR = Pose(rotvec_to_matrix([0.0, 0.0, np.pi / 2]), [0.5, -0.30, 0.0], "base", "conveyor")
T_CONVEYOR_PART0 = Pose(rotvec_to_matrix([0.0, 0.0, 0.3 - np.pi / 2]), [0.0, 0.0, PART_SIZE[2]], "conveyor", "part")


def demo_conveyor(speed: float = 0.2) -> Conveyor:
    return Conveyor(T_BASE_CONVEYOR, speed, T_CONVEYOR_PART0)


@dataclass
class DelayedCamera:
    """Periodic camera with processing latency, noise, optional jitter and dropped images."""
    T_flange_camera: Pose                 # TRUE mount
    period: float = 0.05                  # s (20 Hz)
    phase: float = 0.003                  # s, first capture time (off the 8 ms grid on purpose)
    latency: float = 0.08                 # s, capture -> result available to the controller
    jitter: float = 0.0                   # s, extra latency ~ U(0, jitter)
    drop: frozenset = frozenset()         # capture indices that never arrive (detection failed)
    sigma_trans: float = SIGMA_TRANS_DEFAULT
    sigma_rot: float = SIGMA_ROT_DEFAULT
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    _k: int = 0
    _queue: list = field(default_factory=list)

    def poll(self, t_now: float, conveyor: Conveyor, true_flange_at, history: PoseHistory) -> list[Measurement]:
        """Take every image due by t_now, return the measurements that ARRIVE by t_now."""
        # Wait until the robot pose stream covers the capture time (never extrapolate).
        while (t_c := self.phase + self._k * self.period) <= t_now and history.covers(t_c):
            k, self._k = self._k, self._k + 1
            # Same noise model as step 3/4: SimCamera at this instant's true part pose.
            cam = SimCamera(self.T_flange_camera, conveyor.T_base_part(t_c), self.sigma_trans, self.sigma_rot,
                            self.rng, target_frame="part")
            T_camera_part = cam.observe(true_flange_at(t_c))
            t_arr = t_c + self.latency + (self.rng.uniform(0.0, self.jitter) if self.jitter > 0 else 0.0)
            if k not in self.drop:
                self._queue.append(Measurement(t_c, t_arr, T_camera_part, history.at(t_c)))
        out = [m for m in self._queue if m.t_arrival <= t_now]
        self._queue = [m for m in self._queue if m.t_arrival > t_now]
        return sorted(out, key=lambda m: m.t_arrival)


class SimLog(NamedTuple):
    t: np.ndarray          # (n,) s
    q: np.ndarray          # (n, 6) commanded = actual joints at t
    qd: np.ndarray         # (n, 6)
    qdd: np.ndarray        # (n, 6)
    err: np.ndarray        # (n,) m, |tool - desired tool| position error at t
    status: list           # (n,) controller status after the tick at t
    reason: str            # stop reason ("" if never stopped)
    compute: np.ndarray    # (n,) s, wall time of controller.step (measured, not used in the logic)
    n_meas: int            # measurements delivered


def simulate(controller: TrackingController, conveyor: Conveyor, camera: DelayedCamera,
             duration: float) -> SimLog:
    """Run the closed loop for `duration` s of SIMULATED time (no sleeps).

    The camera images with its TRUE mount; the controller uses its calibrated one
    (cfg.T_flange_camera). The TCP is taken as known (cfg.T_flange_tool).
    """
    cfg, dt = controller.cfg, controller.cfg.dt
    T_flange_tool = cfg.T_flange_tool
    history = PoseHistory(horizon=1.0)
    qs, qds, qdds = [controller.q.copy()], [controller.qd.copy()], [controller.qdd.copy()]

    def true_flange_at(t_c):  # robot moves linearly in joint space between ticks
        if len(qs) == 1:
            return fk(qs[0], cfg.dh)
        i = min(int(t_c / dt), len(qs) - 2)
        s = (t_c - i * dt) / dt
        return fk((1 - s) * qs[i] + s * qs[i + 1], cfg.dh)

    n = int(round(duration / dt)) + 1
    err, status, compute, n_meas = np.zeros(n), [], np.zeros(n), 0
    T_part_tool = cfg.T_part_tool
    for k in range(n):
        t = k * dt
        q = qs[k]
        T_base_flange = fk(q, cfg.dh)
        history.add(t, T_base_flange)
        T_desired = conveyor.T_base_part(t) @ T_part_tool
        err[k] = np.linalg.norm((T_base_flange @ T_flange_tool).t - T_desired.t)
        meas = camera.poll(t, conveyor, true_flange_at, history)
        n_meas += len(meas)
        t0 = time.perf_counter()
        sp = controller.step(t, meas)
        compute[k] = time.perf_counter() - t0
        status.append(sp.status)
        if k < n - 1:
            qs.append(sp.q), qds.append(sp.qd), qdds.append(sp.qdd)
    return SimLog(np.arange(n) * dt, np.array(qs), np.array(qds), np.array(qdds), err, status,
                  controller.reason, compute, n_meas)
