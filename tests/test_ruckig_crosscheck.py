"""Cross-check against Ruckig (time-optimal, jerk-limited, open source), if installed.

Ruckig is an independent implementation: matching its durations shows our
profiles are time-optimal, not just limit-respecting. Optional dependency:
`pip install ruckig` (extra "crosscheck"); skipped otherwise.
"""

import numpy as np
import pytest

ruckig = pytest.importorskip("ruckig")

from trajectories.joint import UR5E_LIMITS as L, line, retarget  # noqa: E402
from trajectories.profiles import scurve, trapezoid  # noqa: E402


def ruckig_traj(p0, p1, v, a, j, v0=None, sync=None):
    n = len(p0)
    otg, inp, traj = ruckig.Ruckig(n), ruckig.InputParameter(n), ruckig.Trajectory(n)
    inp.current_position, inp.target_position = list(p0), list(p1)
    inp.current_velocity = list(v0) if v0 is not None else [0.0] * n
    inp.current_acceleration = inp.target_velocity = inp.target_acceleration = [0.0] * n
    inp.max_velocity, inp.max_acceleration, inp.max_jerk = list(v), list(a), list(j)
    if sync is not None:
        inp.synchronization = sync
    assert otg.calculate(inp, traj) == ruckig.Result.Working
    return traj


def test_scurve_duration_matches_ruckig_1d():
    rng = np.random.default_rng(5)
    for _ in range(100):
        D = rng.choice([-1, 1]) * 10 ** rng.uniform(-4, 0.5)
        v, a, j = rng.uniform(0.2, 3), rng.uniform(0.5, 8), rng.uniform(2, 100)
        ours = scurve(0.0, D, v, a, j)
        ref = ruckig_traj([0.0], [D], [v], [a], [j])
        assert ours.duration == pytest.approx(ref.duration, rel=1e-6, abs=1e-6)
        # and the same motion, not just the same time
        for t in np.linspace(0, ours.duration, 7):
            p, vel, acc = ref.at_time(t)
            np.testing.assert_allclose(ours.sample(t)[:3], [p[0], vel[0], acc[0]], atol=1e-6)


def test_line_matches_ruckig_phase_sync_on_ur5e_limits():
    """Where Ruckig's phase sync gives a straight line, it has our duration.

    Ruckig falls back to time sync (a NON-straight path, possibly faster) when
    phase sync would break a joint's limit; with the UR5e limits (same v, but
    wrists accelerate faster) that happens for some moves. Then we must be
    slower or equal, never faster, and Ruckig's path must really bend.
    """
    rng = np.random.default_rng(6)
    n_straight = 0
    for _ in range(30):
        q0, q1 = rng.uniform(-3, 3, 6), rng.uniform(-3, 3, 6)
        ours = line(q0, q1)
        phase = ruckig_traj(q0, q1, L.v, L.a, L.j, sync=ruckig.Synchronization.Phase)
        time = ruckig_traj(q0, q1, L.v, L.a, L.j)  # default time sync: any path shape, never slower
        assert ours.duration >= time.duration - 1e-6
        dq = q1 - q0
        qs = np.array([phase.at_time(t)[0] for t in np.linspace(0, phase.duration, 50)]) - q0
        off_line = np.max(np.linalg.norm(qs - np.outer(qs @ dq / (dq @ dq), dq), axis=1))
        if off_line < 1e-6:
            n_straight += 1
            assert ours.duration == pytest.approx(phase.duration, rel=1e-6)
        else:
            assert ours.duration > phase.duration - 1e-6
            # Ruckig in 1-D on the line parameter s (0 -> 1, normalised limits) = our straight line
            inv = 1.0 / np.abs(dq)
            s_ref = ruckig_traj([0.0], [1.0], [np.min(L.v * inv)], [np.min(L.a * inv)], [np.min(L.j * inv)])
            assert ours.duration == pytest.approx(s_ref.duration, rel=1e-6)
    assert n_straight >= 10  # the equal case is really exercised


def test_trapezoid_retarget_matches_ruckig_with_huge_jerk():
    """With j -> infinity Ruckig becomes a trapezoid: compare the moving-start cases."""
    for p1, v0 in [(1.0, -0.8), (0.1, 1.0), (1.0, 0.5), (0.0, 0.6), (-2.0, 1.0)]:
        ours = trapezoid(0.0, p1, 1.0, 2.0, v0=v0)
        ref = ruckig_traj([0.0], [p1], [1.0], [2.0], [1e7], v0=[v0])
        assert ours.duration == pytest.approx(ref.duration, abs=1e-4)


def test_multi_joint_retarget_duration_matches_ruckig():
    q, qd = np.zeros(6), np.array([0.5, -0.8, 1.0, -2.0, 1.5, 0.0])
    q_new = np.radians([20, 30, -10, 15, -60, 45])
    ours = retarget(q, qd, q_new)
    ref = ruckig_traj(q, q_new, L.v, L.a, np.full(6, 1e7), v0=qd)
    assert ours.duration == pytest.approx(ref.duration, abs=1e-4)
