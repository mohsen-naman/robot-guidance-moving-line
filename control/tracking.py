"""Dynamic guidance: track a part on a moving conveyor with a delayed, noisy camera.

The problem in one line: the camera tells us where the part WAS (capture time
t_c, ~80 ms ago) relative to where the CAMERA was at t_c; the robot must be
where the part WILL BE when the next setpoint is executed (t_now + dt).

Pieces (all simulated-time, no wall clock in the logic):
- `PoseHistory`: short buffer of (t, T_base_flange) from the robot; `at(t)`
  interpolates (lerp + SLERP) so an image can be stamped with the flange pose
  at its exact capture time.
- `ConstantVelocityKF`: Kalman filter on the part origin, state [p, v] in base.
  Each measurement is fused AT ITS CAPTURE TIME; the filter state stays there.
  `predict(t)` is pure: predicting to "now" for control never modifies the state
  (otherwise the next, older-stamped measurement would be fused at the wrong time).
- `JointSmoother`: one cycle of a jerk-limited tracker from the COMMANDED
  (q, q̇, q̈) to the moving goal (q*, q̇*). Default "simple": PD on the error
  plus feedforward, acceleration and jerk clamped (no dependency). "ruckig" is
  kept for comparison only: time-optimal re-planning towards a target that keeps
  moving chatters (bang-bang limit cycle, ~38 mm here), see the step-7 README.
- `TrackingController.step(t, measurements)`: one 125 Hz tick. Predict the part
  at the command time, T_base_tool = T_base_part_pred @ T_part_tool, IK closest,
  feedforward q̇* = J⁻¹ [v_part; 0], safety checks, smooth setpoint. Any failed
  check stops tracking with a reason, and the robot brakes jerk-limited.

Modes (for the latency comparison, steps/07_dynamic_guidance):
- "naive":   latest image, composed with the CURRENT flange pose, no prediction.
- "capture": latest image, composed with the flange pose AT CAPTURE, no prediction.
- "full":    capture-time pose + Kalman filter + prediction to the command time
             + velocity feedforward.

Frames: base, flange, camera, part, tool. Units: m, rad, s.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from core.transforms import Pose, pose_interpolate
from core.ur5e import DH, SINGULARITY_THRESHOLDS, UnreachableError, fk, ik_closest, jacobian, near_singularities
from trajectories.joint import UR5E_LIMITS, JointLimits

try:  # optional dependency (extra "crosscheck"); the fallback keeps the loop working without it
    import ruckig
except ImportError:  # pragma: no cover - depends on the environment
    ruckig = None

DT = 0.008  # s, 125 Hz control period (UR RTDE runs at 500 Hz; 125 Hz = the CB-series rate)
MODES = ("naive", "capture", "full")
BRAKE_HORIZON_S = 2.0  # s: the PD brake stops from v_max in ~1 s; a TIME, not a step count (= 250 steps at 8 ms,
#                        500 at 4 ms, 1000 at 2 ms; the C++ tracker uses lround(2.0 / dt), the same numbers)
BRAKE_TABLE_N = 16     # speed grid of the braking-distance table


# --------------------------------------------------------------------------------------
# Robot pose history
# --------------------------------------------------------------------------------------
class PoseHistory:
    """The last `horizon` seconds of T_base_flange, interpolated by time.

    Times must be added in increasing order. `at(t)` raises outside the stored
    window: an image older than the buffer (or from the future) is a timing bug,
    and silently using the nearest pose would hide it.
    """

    def __init__(self, horizon: float = 1.0):
        if horizon <= 0:
            raise ValueError("horizon must be > 0")
        self.horizon = float(horizon)
        self._t: list[float] = []
        self._T: list[Pose] = []

    def add(self, t: float, T_base_flange: Pose) -> None:
        if (T_base_flange.parent, T_base_flange.child) != ("base", "flange"):
            raise ValueError(f"expected T_base_flange, got T_{T_base_flange.parent}_{T_base_flange.child}")
        if self._t and t <= self._t[-1]:
            raise ValueError(f"pose history times must increase ({t} after {self._t[-1]})")
        self._t.append(float(t))
        self._T.append(T_base_flange)
        while self._t[-1] - self._t[0] > self.horizon:  # drop the oldest (a ring buffer in C++)
            self._t.pop(0)
            self._T.pop(0)

    def latest(self) -> Pose:
        return self._T[-1]

    def covers(self, t: float) -> bool:
        return bool(self._t) and self._t[0] <= t <= self._t[-1]

    def at(self, t: float) -> Pose:
        """T_base_flange at t, interpolated. Policy for t NEWER than the newest robot sample
        (the image stamp is ahead of the robot stream, e.g. transport delay on RTDE/RSI):
        WAIT, never extrapolate. The caller holds the image until `covers(t)` (at most one
        robot period); `at` raises so a missing wait is loud."""
        if not self.covers(t):
            span = f"[{self._t[0]:.4f}, {self._t[-1]:.4f}]" if self._t else "empty"
            if self._t and t > self._t[-1]:
                raise ValueError(f"t = {t:.4f} s is newer than the newest robot sample {self._t[-1]:.4f} s: "
                                 "wait for the next sample (no extrapolation)")
            raise ValueError(f"t = {t:.4f} s outside the pose history {span}")
        i = bisect.bisect_right(self._t, t) - 1
        if i == len(self._t) - 1:
            return self._T[i]
        s = (t - self._t[i]) / (self._t[i + 1] - self._t[i])
        return pose_interpolate(self._T[i], self._T[i + 1], s)


# --------------------------------------------------------------------------------------
# Constant-velocity Kalman filter
# --------------------------------------------------------------------------------------
def cv_matrices(dt: float, accel_psd: float):
    """F, Q of the 3-D constant-velocity model over dt (white-noise acceleration, PSD in m²/s³)."""
    I3 = np.eye(3)
    F = np.block([[I3, dt * I3], [np.zeros((3, 3)), I3]])
    Q = accel_psd * np.block([[dt ** 3 / 3 * I3, dt ** 2 / 2 * I3], [dt ** 2 / 2 * I3, dt * I3]])
    return F, Q


class ConstantVelocityKF:
    """x = [p (3), v (3)] of the part origin in base; z = measured p.

    accel_psd: how much the speed may wander (m²/s³). A conveyor is nearly
    constant, so small; larger = faster reaction to speed changes, noisier v.
    """

    H = np.hstack([np.eye(3), np.zeros((3, 3))])

    def __init__(self, sigma_meas: float = 0.5e-3, accel_psd: float = 1e-4, sigma_v0: float = 0.5):
        self.R = sigma_meas ** 2 * np.eye(3)
        self.accel_psd, self.sigma_v0 = float(accel_psd), float(sigma_v0)
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.t: float | None = None  # time of the state = capture time of the last fused image
        self.n_updates = 0

    def update(self, t: float, z) -> bool:
        """Fuse a position measured at capture time t. False (ignored) if not newer than the state."""
        z = np.asarray(z, dtype=float)
        if self.x is None:  # first image: position known, velocity unknown
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.diag([*np.diag(self.R), *[self.sigma_v0 ** 2] * 3])
            self.t, self.n_updates = float(t), 1
            return True
        if t <= self.t:
            # Out of order (latency jitter) or duplicate. Simplest correct choice:
            # drop it. (Fusing it after a newer one would apply it at the wrong time.)
            return False
        F, Q = cv_matrices(t - self.t, self.accel_psd)
        x, P = F @ self.x, F @ self.P @ F.T + Q
        S = self.H @ P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ P).T  # P H^T S^-1 (S, P symmetric)
        self.x = x + K @ (z - self.H @ x)
        IKH = np.eye(6) - K @ self.H
        self.P = IKH @ P @ IKH.T + K @ self.R @ K.T  # Joseph form: stays symmetric PSD
        self.t, self.n_updates = float(t), self.n_updates + 1
        return True

    def predict(self, t: float):
        """(p, v, P) at time t WITHOUT changing the filter (pure prediction)."""
        if self.x is None:
            raise ValueError("filter not initialised")
        if t < self.t - 1e-9:
            # Asking for a time before the last fused image means the vision and robot clocks
            # disagree (offset not estimated). Q would not be PSD: refuse instead of guessing.
            raise ValueError(f"predict to t = {t:.4f} s before the filter time {self.t:.4f} s (clock offset?)")
        F, Q = cv_matrices(max(t - self.t, 0.0), self.accel_psd)
        return (F @ self.x)[:3], self.x[3:].copy(), F @ self.P @ F.T + Q


# --------------------------------------------------------------------------------------
# Jerk-limited setpoint generation
# --------------------------------------------------------------------------------------
class JointSmoother:
    """One control cycle of a jerk-limited trajectory from the commanded (q, q̇, q̈).

    Re-planned EVERY cycle from the commanded state (not the measured one: the
    measured q lags and is noisy, re-planning from it makes q̈ jump; step 5 hand-off).
    backend "simple" (default): a* = kp (q* - q) + kd (q̇* - q̇), clamped so that
        |q̈| <= a_max, |q̈ change| <= j_max·dt and |q̇| <= v_max (jerk-aware).
        kp = ω², kd = 2ω, ω = 8 rad/s: critically damped while nothing saturates (no overshoot
        on the few-mrad goal changes of tracking); once a_max saturates on a big step it
        overshoots (~12 % on 0.5 rad), so big moves belong to trajectories.line.
        With feedforward q̇* = joint speed of the part, the steady-state lag is 0;
        without it, it is kd/kp · v = 0.25 s · v.
    backend "ruckig": time-optimal online trajectory to (q*, q̇*). Bounded, but
        chatters on a moving target; kept for comparison (optional dependency).
    """

    def __init__(self, limits: JointLimits = UR5E_LIMITS, dt: float = DT, backend: str = "simple",
                 kp: float = 64.0, kd: float = 16.0):
        if backend == "ruckig" and ruckig is None:
            raise ImportError("ruckig not installed; use backend='simple'")
        if backend not in ("ruckig", "simple"):
            raise ValueError(f"unknown backend {backend!r}")
        self.backend, self.limits, self.dt, self.kp, self.kd = backend, limits, float(dt), kp, kd
        n = len(limits.v)
        if backend == "ruckig":
            self._otg = ruckig.Ruckig(n, self.dt)
            self._inp, self._out = ruckig.InputParameter(n), ruckig.OutputParameter(n)
            self._inp.max_velocity, self._inp.max_acceleration = list(limits.v), list(limits.a)
            self._inp.max_jerk = list(limits.j)

    def step(self, q, qd, qdd, q_goal=None, qd_goal=None, qdd_goal=None):
        """New (q, q̇, q̈) one cycle later. q_goal=None: brake to standstill (q̇* = 0)."""
        if self.backend == "ruckig":
            return self._step_ruckig(q, qd, qdd, q_goal, qd_goal)
        return self._step_simple(q, qd, qdd, q_goal, qd_goal, qdd_goal)

    def _step_ruckig(self, q, qd, qdd, q_goal, qd_goal):
        inp, out = self._inp, self._out
        inp.current_position, inp.current_velocity, inp.current_acceleration = list(q), list(qd), list(qdd)
        n = len(q)
        if q_goal is None:
            inp.control_interface = ruckig.ControlInterface.Velocity
            inp.target_velocity, inp.target_acceleration = [0.0] * n, [0.0] * n
        else:
            inp.control_interface = ruckig.ControlInterface.Position
            inp.target_position, inp.target_velocity = list(q_goal), list(qd_goal)
            inp.target_acceleration = [0.0] * n
        res = self._otg.update(inp, out)
        if res not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise RuntimeError(f"ruckig failed: {res}")
        return np.array(out.new_position), np.array(out.new_velocity), np.array(out.new_acceleration)

    def _step_simple(self, q, qd, qdd, q_goal, qd_goal, qdd_goal=None):
        L, dt = self.limits, self.dt
        q, qd, qdd = (np.asarray(x, dtype=float) for x in (q, qd, qdd))
        if q_goal is None:
            a_des = -self.kd * qd
        else:
            a_des = self.kp * (np.asarray(q_goal) - q) + self.kd * (np.asarray(qd_goal) - qd)
            if qdd_goal is not None:
                a_des = a_des + qdd_goal
        # Speed limit, jerk-aware: after this cycle's a, ramping a down to 0 at j_max in
        # steps of j·dt still adds a²/(2j) + a·dt/2 of speed. Keep a·dt + that <= v_max ∓ q̇:
        #   a <= j (−1.5 dt + sqrt(2.25 dt² + 2 (v_max ∓ q̇) / j)).
        # (A plain "q̇ + a·dt <= v_max" clip overshoots v_max: the jerk limit makes a lag.)
        def a_room(dv):
            return L.j * (-1.5 * dt + np.sqrt(2.25 * dt ** 2 + 2 * np.maximum(dv, 0.0) / L.j))
        a_des = np.clip(a_des, -np.minimum(a_room(L.v + qd), L.a), np.minimum(a_room(L.v - qd), L.a))
        a = qdd + np.clip(a_des - qdd, -L.j * dt, L.j * dt)  # jerk limit
        qd_new = qd + a * dt
        return q + qd * dt + 0.5 * a * dt ** 2, qd_new, a


# --------------------------------------------------------------------------------------
# The 125 Hz tracking loop
# --------------------------------------------------------------------------------------
class Measurement(NamedTuple):
    """One processed image: the part in the camera at t_capture, delivered at t_arrival.

    T_base_flange is the robot flange pose AT t_capture (stamped from the robot
    pose history by the vision side), not at t_arrival.
    """
    t_capture: float
    t_arrival: float
    T_camera_part: Pose
    T_base_flange: Pose


class Setpoint(NamedTuple):
    q: np.ndarray    # (6,) rad, to be reached at t + dt
    qd: np.ndarray   # (6,) rad/s
    qdd: np.ndarray  # (6,) rad/s²
    status: str      # "waiting" | "tracking" | "stopped"
    reason: str      # why stopped ("" otherwise)


@dataclass
class TrackingConfig:
    T_part_tool: Pose                 # where the tool must be, in the part frame (e.g. hover above it)
    T_flange_camera: Pose             # the CALIBRATED camera mount (step 3), not the truth
    T_flange_tool: Pose               # TCP
    dh: DH
    joint_limits: np.ndarray          # (6, 2) rad, position limits
    limits: JointLimits = UR5E_LIMITS  # v, a, j
    dt: float = DT
    mode: str = "full"
    command_latency: float = 0.0      # s, robot-side delay between setpoint and motion (0 in this sim)
    sigma_meas: float = 0.5e-3        # m, camera translation noise per axis
    accel_psd: float = 1e-4           # m²/s³, KF process noise (near-constant belt speed)
    rot_smoothing: float = 0.2        # SLERP weight of a new image's orientation (constant-orientation part)
    min_updates: int = 3              # images before the robot starts moving
    max_meas_age: float = 0.3         # s, stop if the newest image is older (camera lost the part)
    max_goal_step: float = 0.1        # rad, max change of the IK goal in one tick (branch flip / outlier)
    ff_speed_fraction: float = 0.9    # feedforward q̇* must stay below this × v_max
    singularity_thresholds: dict = field(default_factory=lambda: dict(SINGULARITY_THRESHOLDS))
    collision_model: object = None    # planning.collision.CollisionModel (STATIC obstacles): setpoint + braking path
    backend: str = "simple"
    belt_velocity: np.ndarray | None = None  # m/s in base, from a belt encoder: feedforward in naive/capture

    def __post_init__(self):
        for T, (a, b) in ((self.T_part_tool, ("part", "tool")), (self.T_flange_camera, ("flange", "camera")),
                          (self.T_flange_tool, ("flange", "tool"))):
            if (T.parent, T.child) != (a, b):
                raise ValueError(f"expected T_{a}_{b}, got T_{T.parent}_{T.child}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")


class TrackingController:
    """Fixed-rate tracking loop. Call `step(t, new_measurements)` every cfg.dt."""

    def __init__(self, cfg: TrackingConfig, q0):
        self.cfg = cfg
        self.q = np.asarray(q0, dtype=float).copy()
        self.qd, self.qdd = np.zeros(6), np.zeros(6)
        self.smoother = JointSmoother(cfg.limits, cfg.dt, cfg.backend)
        self.brake_steps = int(np.ceil(BRAKE_HORIZON_S / cfg.dt - 1e-9))  # horizon in ticks AT THIS PERIOD
        self.brake_table = self._brake_table()
        self.brake_dist_max = self.brake_table[-1]  # worst case (q̇ = v_max), 0.64 / 0.51 rad
        self.kf = ConstantVelocityKF(cfg.sigma_meas, cfg.accel_psd)
        self.R_part: np.ndarray | None = None   # smoothed part orientation (full mode)
        self.T_base_part_latest: Pose | None = None  # naive / capture modes
        self.t_last_capture: float | None = None
        self.q_goal_prev: np.ndarray | None = None
        self.status, self.reason = "waiting", ""

    # -- measurements ------------------------------------------------------------------
    def _ingest(self, m: Measurement) -> None:
        if self.t_last_capture is not None and m.t_capture <= self.t_last_capture:
            return  # stale (arrived out of order): a newer image is already in
        T_flange_camera = self.cfg.T_flange_camera
        if self.cfg.mode == "naive":
            # THE BUG we compare against: the flange pose NOW, the image from 80 ms ago.
            T_base_flange = fk(self.q, self.cfg.dh)
        else:
            T_base_flange = m.T_base_flange
        T_base_part = T_base_flange @ T_flange_camera @ m.T_camera_part  # frames checked by Pose.@
        self.t_last_capture = m.t_capture
        if self.cfg.mode == "full":
            self.kf.update(m.t_capture, T_base_part.t)
            R_new = T_base_part.R
            if self.R_part is None:
                self.R_part = R_new
            else:  # constant-orientation part: a light SLERP average of the measured rotations
                T0 = Pose(self.R_part, np.zeros(3), "base", "part")
                self.R_part = pose_interpolate(T0, Pose(R_new, np.zeros(3), "base", "part"),
                                               self.cfg.rot_smoothing).R
        else:
            self.T_base_part_latest = T_base_part

    def _part_at(self, t: float):
        """(T_base_part, v_part) the controller believes in for time t."""
        if self.cfg.mode == "full":
            p, v, _ = self.kf.predict(t)  # pure: the filter state stays at the last capture time
            return Pose(self.R_part, p, "base", "part"), v
        v = np.zeros(3) if self.cfg.belt_velocity is None else np.asarray(self.cfg.belt_velocity, float)
        return self.T_base_part_latest, v  # no prediction; feedforward only from a belt encoder

    def _ready(self) -> bool:
        if self.cfg.mode == "full":
            return self.kf.n_updates >= self.cfg.min_updates
        return self.T_base_part_latest is not None

    # -- one tick ------------------------------------------------------------------------
    def stop(self, reason: str) -> None:
        if self.status != "stopped":
            self.status, self.reason = "stopped", reason

    def _brake_table(self) -> np.ndarray:
        """D[k, i]: braking distance (rad) of joint i from q̇ = (k/16)·v_max_i and q̈ = +a_max_i.

        Valid ONLY for the "simple" smoother (its brake is per joint and independent), within
        |q̇| <= v_max and |q̈| <= a_max (which that smoother enforces). Braking distance grows with
        |q̇| and with q̈ in the direction of motion (tested on a grid), so D at the next grid speed
        bounds every brake. Row 16 (v_max) = the worst case, 0.64 / 0.51 rad here. + 1 mrad round-off.
        """
        L = self.cfg.limits
        D = []
        for f in np.linspace(0.0, 1.0, BRAKE_TABLE_N + 1):
            q, qd, qdd = np.zeros(len(L.v)), f * L.v, L.a.copy()
            for _ in range(self.brake_steps):
                q, qd, qdd = self.smoother.step(q, qd, qdd)
            D.append(np.abs(q) + 1e-3)
        return np.array(D)

    def _brake_bound(self, qd) -> np.ndarray:
        """Per-joint upper bound of the braking distance from speed q̇ (simple smoother only)."""
        k = np.minimum(np.ceil(np.abs(qd) / self.cfg.limits.v * BRAKE_TABLE_N - 1e-9), BRAKE_TABLE_N).astype(int)
        return self.brake_table[k, np.arange(len(k))]

    def _brake_path(self, q, qd, qdd):
        """The exact stop from (q, q̇, q̈): joint positions every dt until standstill, or None.

        Simple backend: the SAME arithmetic as JointSmoother._step_simple(q_goal=None), inlined with
        precomputed constants (~3x faster; the horizon is 2 s / dt steps, so at 4 ms this loop is most of a
        tick). tests/test_tracking checks it is bit-identical to stepping the smoother."""
        if self.smoother.backend != "simple":
            path = [q]
            for _ in range(self.brake_steps):
                if np.max(np.abs(qd)) < 1e-4 and np.max(np.abs(qdd)) < 1e-3:
                    return np.array(path)  # remaining drift < 1e-4 / kd ~ 1e-5 rad
                q, qd, qdd = self.smoother.step(q, qd, qdd)
                path.append(q)
            return None
        L, dt, kd = self.smoother.limits, self.smoother.dt, self.smoother.kd
        j, amax, v = np.asarray(L.j, float), np.asarray(L.a, float), np.asarray(L.v, float)
        c1, c2, jdt, hdt2 = 1.5 * dt, 2.25 * dt ** 2, j * dt, 0.5 * dt ** 2
        q, qd, qdd = (np.asarray(x, dtype=float) for x in (q, qd, qdd))
        path = [q]
        for _ in range(self.brake_steps):
            if np.abs(qd).max() < 1e-4 and np.abs(qdd).max() < 1e-3:
                return np.array(path)
            lo = -np.minimum(j * (-c1 + np.sqrt(c2 + 2 * np.maximum(v + qd, 0.0) / j)), amax)
            hi = np.minimum(j * (-c1 + np.sqrt(c2 + 2 * np.maximum(v - qd, 0.0) / j)), amax)
            a = qdd + np.clip(np.clip(-kd * qd, lo, hi) - qdd, -jdt, jdt)
            q, qd, qdd = q + qd * dt + hdt2 * a, qd + a * dt, a
            path.append(q)
        return None

    def _check_brake(self, q, qd, qdd) -> str:
        """"" if a stop braking from (q, q̇, q̈) stays inside the joint limits and collision-free.

        Every accepted setpoint passes this, so a later stop for ANY reason brakes along a
        path already checked (induction: the brake from an accepted state is exactly the
        path checked when it was accepted). Limits and obstacles are checked at the END of
        the stopping path, not only at the next setpoint (too late by the braking distance).
        The guarantee holds only while the joint limits, the smoother and the obstacles do
        not change at runtime (a moving obstacle or a changed limit needs a re-check).

        Collision: conservative advancement along the brake (see the code), so clearance along
        the whole brake stays >= margin/2, the step-6 guarantee; checked samples >= margin. Fast paths (simple smoother only):
        joints farther than their braking bound from every limit skip the limit scan; a
        start clearance above margin + Σ rho_i · bound_i skips the collision scan.
        """
        cfg, cm = self.cfg, self.cfg.collision_model
        lo, hi = cfg.joint_limits[:, 0], cfg.joint_limits[:, 1]
        fast = self.smoother.backend == "simple"
        bound = self._brake_bound(qd) if fast else None
        limits_ok = fast and np.all(q - lo > bound) and np.all(hi - q > bound)
        c0 = cm.clearance(q).distance if cm is not None else np.inf
        if cm is not None and c0 < cm.margin:
            return "setpoint in collision (margin)"
        coll_ok = cm is None or (fast and c0 - cm.rho @ bound >= cm.margin)
        if limits_ok and coll_ok:
            return ""
        path = self._brake_path(q, qd, qdd)
        if path is None:
            return "brake does not converge"
        if not limits_ok and (np.any(path < lo + 1e-5) or np.any(path > hi - 1e-5)):
            return "joint limit ahead: braking from the next setpoint would cross a joint limit"
        if not coll_ok:
            # Conservative advancement along the brake. From a checked sample with clearance c,
            # a point reached after an arc s (bound Σ rho_i |Δq_i|) keeps >= c − s. So every point
            # within s <= c − margin/2 of a checked sample keeps >= margin/2 (the step-6 guarantee);
            # check the point where that arc runs out (joint-space interpolation between brake
            # samples, as the robot moves between setpoints), require >= margin there, repeat.
            # Each check advances >= margin/2 of arc, so the count is bounded by arc / (margin/2).
            arcs = np.abs(np.diff(path, axis=0)) @ cm.rho            # arc bound per 8 ms step (m)
            cum = np.concatenate([[0.0], np.cumsum(arcs)])
            s_arc, c = 0.0, c0
            while (s_arc := s_arc + c - cm.margin / 2) < cum[-1]:
                k = int(np.searchsorted(cum, s_arc, side="right")) - 1   # cum[k] <= s_arc < cum[k+1]
                f = (s_arc - cum[k]) / arcs[k]
                c = cm.clearance(path[k] + f * (path[k + 1] - path[k])).distance
                if c < cm.margin:
                    return "collision ahead: the braking path from the next setpoint enters the margin"
        return ""

    def _brake(self) -> Setpoint:
        self.q, self.qd, self.qdd = self.smoother.step(self.q, self.qd, self.qdd)
        return Setpoint(self.q.copy(), self.qd.copy(), self.qdd.copy(), self.status, self.reason)

    def ingest(self, measurements) -> None:
        """Fuse measurements WITHOUT commanding (e.g. a backlog, outside the robot cycle; step() calls it too).
        Fusing ~25 queued images in one tick cost ~6 ms in Python (found in testing): keep backlogs out of the hard cycle."""
        for m in sorted(measurements, key=lambda m: m.t_capture):
            self._ingest(m)

    def step(self, t: float, measurements=()) -> Setpoint:
        """One control cycle at time t. Returns the setpoint for t + dt."""
        cfg = self.cfg
        self.ingest(measurements)
        if self.status == "stopped" or not self._ready():
            return self._brake()  # waiting: stand still (q̇ = 0 already); stopped: jerk-limited brake
        if t - self.t_last_capture > cfg.max_meas_age:
            self.stop(f"vision lost: newest image is {1e3 * (t - self.t_last_capture):.0f} ms old "
                      f"(> {1e3 * cfg.max_meas_age:.0f} ms)")
            return self._brake()
        self.status = "tracking"

        # 1. Where is the part NOW (t = the time of the commanded state self.q), plus any
        #    robot-side command delay? The image is ~80-130 ms old: the filter bridges that.
        T_base_part, v_part = self._part_at(t + cfg.command_latency)
        # 2. Where must the tool be: the step-4 composition, now per tick.
        T_base_tool = T_base_part @ cfg.T_part_tool
        # 3. IK closest to the COMMANDED joints (same branch as now).
        try:
            q_goal = ik_closest(T_base_tool, self.q, cfg.dh, T_flange_tool=cfg.T_flange_tool)
        except UnreachableError as e:
            self.stop(f"part out of reach: {e}")
            return self._brake()
        reason = self._check_goal(q_goal)
        if reason:
            self.stop(reason)
            return self._brake()
        # 4. Velocity feedforward: the tool must move with the part (pure translation, ω = 0).
        #    A straight Cartesian line is a curved joint path, so q̇* changes: feed q̈* forward
        #    too (finite difference of J⁻¹ v along q̇*), else the PD lags ~1.5 mm.
        qd_goal, qdd_goal = np.zeros(6), np.zeros(6)
        if np.any(v_part):
            twist = np.concatenate([v_part, np.zeros(3)])
            qd_goal = np.linalg.solve(jacobian(q_goal, cfg.dh), twist)
            if np.any(np.abs(qd_goal) > cfg.ff_speed_fraction * cfg.limits.v):
                self.stop("feedforward joint speed above limit (part too fast here / near a singularity)")
                return self._brake()
            qd_next = np.linalg.solve(jacobian(q_goal + cfg.dt * qd_goal, cfg.dh), twist)
            qdd_goal = (qd_next - qd_goal) / cfg.dt
        # 5. Smooth, limited step towards (q_goal, q̇*, q̈*) from the commanded state.
        q, qd, qdd = self.smoother.step(self.q, self.qd, self.qdd, q_goal, qd_goal, qdd_goal)
        reason = self._check_brake(q, qd, qdd)
        if reason:
            self.stop(reason)
            return self._brake()  # from the previous state, whose braking path was checked
        self.q, self.qd, self.qdd, self.q_goal_prev = q, qd, qdd, q_goal
        return Setpoint(q.copy(), qd.copy(), qdd.copy(), self.status, "")

    def _check_goal(self, q_goal) -> str:
        cfg = self.cfg
        lo, hi = cfg.joint_limits[:, 0], cfg.joint_limits[:, 1]
        if np.any(q_goal < lo) or np.any(q_goal > hi):
            return "IK goal outside the joint limits"
        sing = near_singularities(q_goal, cfg.dh, cfg.singularity_thresholds)
        if sing:
            return f"IK goal near singularity: {', '.join(sing)}"
        if self.q_goal_prev is not None:
            jump = float(np.max(np.abs(q_goal - self.q_goal_prev)))
            if jump > cfg.max_goal_step:
                return f"IK goal jumped {np.degrees(jump):.1f} deg in one tick (branch flip or outlier)"
        return ""
