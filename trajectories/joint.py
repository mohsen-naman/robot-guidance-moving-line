"""Multi-joint trajectories: synchronised straight-line moves, re-targeting, waypoint chains.

- `line(q0, q1, limits)`: rest-to-rest, all joints start and stop together AND
  stay on the straight joint-space line q0 + s(t) (q1 - q0). One scalar profile
  s: 0 -> 1 is planned with the tightest normalised limits
      v_s = min_i v_i / |dq_i|,  a_s = min_i a_i / |dq_i|,  j_s = min_i j_i / |dq_i|
  and each joint is that profile scaled by dq_i. The slowest joint sets the
  duration; the others are stretched by the same s(t), so none exceeds its limits.
- `retarget(q, qd, q_target, limits)`: from ANY current (q, qd), each joint gets
  a trapezoid (braking first if needed) stretched to the slowest joint's time.
  All joints arrive together; the path is NOT straight (it cannot be with an
  arbitrary start velocity). Acceleration jumps at the switch: trapezoid only.
- `waypoints(q_current, q_path, limits)`: the step-10 helper. Transfer move to
  q_path[0], then segment by segment, each a synchronised `line`, STOPPING at
  every waypoint (no blending: simple and exact, but slower than a blended path).

Units: rad, rad/s, rad/s^2, rad/s^3. Joint order: UR base .. wrist 3.
"""

from typing import NamedTuple

import numpy as np

from trajectories.profiles import Profile1D, scurve, trapezoid, trapezoid_with_duration


class JointLimits(NamedTuple):
    v: np.ndarray  # (n,) rad/s
    a: np.ndarray  # (n,) rad/s^2
    j: np.ndarray  # (n,) rad/s^3 (used by S-curves only)


# UR5e max joint speed: +-180 deg/s on ALL six joints (UR5e e-Series datasheet;
# ur_description config/ur5e/joint_limits.yaml: max_velocity = pi rad/s).
# (180/180/180/360/360/360 deg/s is the UR3e, a common mix-up.)
# CONFIGURATION, NOT TRUTH: we run at 50 % of that speed. Accelerations: 0 ->
# v_max in ~0.4 s (base, shoulder, elbow) and ~0.2 s (lighter wrists); jerks:
# 0 -> a_max in 0.1 s. A real cell sets these from the application (payload,
# cable dress, cycle time); the UR controller enforces its own safety limits.
_V_DATASHEET = np.radians([180.0] * 6)
UR5E_LIMITS = JointLimits(v=0.5 * _V_DATASHEET,
                          a=np.array([4.0, 4.0, 4.0, 8.0, 8.0, 8.0]),
                          j=np.array([40.0, 40.0, 40.0, 80.0, 80.0, 80.0]))


class JointTrajectory(NamedTuple):
    """One Profile1D per joint, all of the same duration."""
    profiles: tuple

    @property
    def duration(self) -> float:
        return max(p.duration for p in self.profiles)

    def sample(self, t):
        """q, qd, qdd, qddd, each (len(t), n). Before 0 / after the end: start / final state."""
        out = [p.sample(np.atleast_1d(t)) for p in self.profiles]
        return tuple(np.stack([o[k] for o in out], axis=1) for k in range(4))


class ChainedTrajectory(NamedTuple):
    """Trajectories executed one after the other (each ends at rest where the next starts)."""
    parts: tuple

    @property
    def duration(self) -> float:
        return float(sum(p.duration for p in self.parts))

    def sample(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        starts = np.cumsum([0.0] + [p.duration for p in self.parts[:-1]])
        k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(self.parts) - 1)
        out = [np.zeros((len(t), len(self.parts[0].profiles))) for _ in range(4)]
        for i, part in enumerate(self.parts):
            m = k == i
            if m.any():
                for o, x in zip(out, part.sample(t[m] - starts[i])):
                    o[m] = x
        return tuple(out)


def line(q0, q1, limits: JointLimits = UR5E_LIMITS, kind: str = "scurve") -> JointTrajectory:
    """Synchronised rest-to-rest straight-line move in joint space ("scurve" or "trapezoid")."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dq = q1 - q0
    moving = np.abs(dq) > 0.0
    if not moving.any():
        return JointTrajectory(tuple(Profile1D(float(x), 0.0, float(x), ()) for x in q0))
    inv = 1.0 / np.abs(dq[moving])
    v_s, a_s = np.min(limits.v[moving] * inv), np.min(limits.a[moving] * inv)
    if kind == "scurve":
        s = scurve(0.0, 1.0, v_s, a_s, np.min(limits.j[moving] * inv))
    elif kind == "trapezoid":
        s = trapezoid(0.0, 1.0, v_s, a_s)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    # q_i(t) = q0_i + dq_i s(t): scale the acceleration and jerk of every segment by dq_i.
    return JointTrajectory(tuple(
        Profile1D(float(q0[i]), 0.0, float(q1[i]), tuple((dt, a * dq[i], j * dq[i]) for dt, a, j in s.segments))
        for i in range(len(q0))))


def min_durations(q0, q1, limits: JointLimits = UR5E_LIMITS, kind: str = "scurve") -> np.ndarray:
    """Each joint's own time-optimal duration, ignoring the others (for comparison with `line`)."""
    f = (lambda i: scurve(q0[i], q1[i], limits.v[i], limits.a[i], limits.j[i])) if kind == "scurve" else \
        (lambda i: trapezoid(q0[i], q1[i], limits.v[i], limits.a[i]))
    return np.array([f(i).duration for i in range(len(q0))])


def retarget(q, qd, q_target, limits: JointLimits = UR5E_LIMITS, joint_limits=None) -> JointTrajectory:
    """Plan from the current state (q, qd) to q_target at rest; all joints arrive together.

    Each joint: time-optimal trapezoid from its current velocity (braking first
    if it moves away or cannot stop in time), then all are stretched to the
    slowest joint's duration. joint_limits ((n, 2) rad, optional): raise if a
    braking overshoot would leave them (a position extreme is where v = 0,
    which in a trapezoid is always a segment boundary).
    """
    q, qd, q_target = (np.asarray(x, float) for x in (q, qd, q_target))
    fast = [trapezoid(q[i], q_target[i], limits.v[i], limits.a[i], qd[i]) for i in range(len(q))]
    T = max(p.duration for p in fast)
    profs = tuple(trapezoid_with_duration(q[i], q_target[i], limits.v[i], limits.a[i], T, qd[i])
                  for i in range(len(q)))
    if joint_limits is not None:
        lim = np.asarray(joint_limits, float)
        for i, p in enumerate(profs):
            pk = p._knots()[1]  # positions at segment ends; v = 0 (an extreme) only happens there
            if pk.min() < lim[i, 0] or pk.max() > lim[i, 1]:
                raise ValueError(f"joint {i}: re-target leaves the joint limits "
                                 f"([{pk.min():.3f}, {pk.max():.3f}] rad vs {lim[i]})")
    return JointTrajectory(profs)


def waypoints(q_current, q_path, limits: JointLimits = UR5E_LIMITS, kind: str = "scurve") -> ChainedTrajectory:
    """q_current -> q_path[0] -> ... -> q_path[-1], each segment a synchronised `line`, stopping at each waypoint."""
    if len(q_path) == 0:
        raise ValueError("q_path is empty")
    qs = [np.asarray(q_current, float)] + [np.asarray(q, float) for q in q_path]
    return ChainedTrajectory(tuple(line(a, b, limits, kind) for a, b in zip(qs[:-1], qs[1:])))


def sample_fixed_rate(traj, dt: float = 0.008):
    """Sample at the controller period dt (8 ms = UR's 125 Hz servo rate; 2 ms = 500 Hz).

    Returns t (N,), q, qd, qdd (N, n). Uniform steps of dt; the last sample is at
    max(n dt, T) with n = ceil(T/dt - 1e-9), so it is never before the end T
    (the tolerance only avoids an extra cycle from float noise and can stretch
    the last step by < 1e-9 dt). The final commanded position is exactly the target.
    """
    T = traj.duration
    n = int(np.ceil(T / dt - 1e-9))
    t = np.arange(n + 1) * dt
    t[-1] = max(t[-1], T)
    q, qd, qdd, _ = traj.sample(t)
    return t, q, qd, qdd
