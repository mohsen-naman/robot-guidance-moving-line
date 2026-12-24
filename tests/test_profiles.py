"""1-D profiles: limits, continuity, exact endpoint, edge cases.

Independent checks: the sampled acceleration is integrated NUMERICALLY
(cumulative trapezoid rule) and compared with the sampled velocity and
position, so a wrong closed form cannot pass by agreeing with itself.
Durations are checked against hand-derived textbook values.
"""

import numpy as np
import pytest

from trajectories.profiles import scurve, trapezoid, trapezoid_with_duration

TOL = 1e-9


def dense(p, n=200001):
    t = np.linspace(0.0, p.duration, n) if p.duration > 0 else np.zeros(1)
    return (t,) + p.sample(t)


def cumtrapz(y, t):
    return np.concatenate([[0.0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(t))])


def check(p, v_max, a_max, j_max=None, start_v=0.0):
    t, x, v, a, j = dense(p)
    # limits (a start speed above v_max is allowed and must only decrease)
    assert np.max(np.abs(v)) <= max(v_max, abs(start_v)) * (1 + TOL) + TOL
    if abs(start_v) > v_max:  # overspeed start: back under v_max after (|v0| - v_max) / a_max
        t_down = (abs(start_v) - v_max) / a_max
        assert np.max(np.abs(v[t >= t_down + 1e-9])) <= v_max * (1 + TOL) + TOL
    assert np.max(np.abs(a)) <= a_max * (1 + TOL) + TOL
    if j_max is not None:
        assert np.max(np.abs(j)) <= j_max * (1 + TOL) + TOL
    # endpoints
    assert x[0] == pytest.approx(p.p0, abs=1e-12) and v[0] == pytest.approx(start_v, abs=1e-12)
    xe, ve, ae, _ = p.sample(p.duration)
    assert xe == p.p_end and ve == 0.0 and ae == 0.0  # exact by construction ...
    assert p._knots()[1][-1] == pytest.approx(p.p_end, abs=1e-9)  # ... and by integration
    assert p._knots()[2][-1] == pytest.approx(0.0, abs=1e-9)
    if len(t) > 1:
        # independent: integrate a numerically -> v -> x
        v_int = start_v + cumtrapz(a, t)
        x_int = p.p0 + cumtrapz(v, t)
        dt = t[1] - t[0]
        assert np.max(np.abs(v_int - v)) < a_max * dt * 2 + 1e-9  # a steps cost one dt
        assert np.max(np.abs(x_int - x)) < 1e-6
        # continuity of x and v (jumps bounded by the limits times dt)
        assert np.max(np.abs(np.diff(x))) <= max(v_max, abs(start_v)) * dt * (1 + 1e-6)
        assert np.max(np.abs(np.diff(v))) <= a_max * dt * (1 + 1e-6)
        if j_max is not None:  # S-curve: acceleration is continuous too
            assert np.max(np.abs(np.diff(a))) <= j_max * dt * (1 + 1e-6)


# ---------- trapezoid ----------

def test_trapezoid_textbook_durations():
    # cruise reached: T = D/v + v/a ;  triangle: T = 2 sqrt(D/a)
    assert trapezoid(0, 1, 1, 1).duration == pytest.approx(2.0)
    assert trapezoid(0, 3, 1, 2).duration == pytest.approx(3 / 1 + 1 / 2)
    assert trapezoid(0, 0.5, 1, 1).duration == pytest.approx(2 * np.sqrt(0.5))
    # one segment structure: accel, cruise, decel
    assert len(trapezoid(0, 3, 1, 2).segments) == 3
    assert len(trapezoid(0, 0.5, 1, 1).segments) == 2  # triangle: no cruise


@pytest.mark.parametrize("p0,p1,v,a", [(0, 1, 1, 1), (0.3, -2.0, 1.5, 4.0), (1, 1.2, 3.0, 2.0),
                                       (-1, 2, 0.2, 10.0), (0, 1e-6, 1, 1)])
def test_trapezoid_limits_continuity_endpoint(p0, p1, v, a):
    check(trapezoid(p0, p1, v, a), v, a)


def test_trapezoid_triangle_never_reaches_v_max():
    p = trapezoid(0, 0.1, 2.0, 1.0)
    _, _, v, _, _ = dense(p)
    assert np.max(np.abs(v)) == pytest.approx(np.sqrt(0.1 * 1.0), rel=1e-6)  # < v_max = 2


def test_zero_move_is_empty_and_holds():
    p = trapezoid(0.7, 0.7, 1, 1)
    assert p.duration == 0.0 and p.segments == ()
    x, v, a, _ = p.sample(np.array([0.0, 1.0]))
    assert np.all(x == 0.7) and np.all(v == 0) and np.all(a == 0)


def test_negative_move_mirrors_positive():
    pp, pn = trapezoid(0, 2, 1, 3), trapezoid(0, -2, 1, 3)
    t = np.linspace(0, pp.duration, 1001)
    assert pn.duration == pytest.approx(pp.duration)
    np.testing.assert_allclose(pn.sample(t)[0], -pp.sample(t)[0], atol=1e-12)


def test_invalid_limits_raise():
    with pytest.raises(ValueError):
        trapezoid(0, 1, 0.0, 1)
    with pytest.raises(ValueError):
        scurve(0, 1, 1, 1, -1)


# ---------- trapezoid from a moving start (re-target) ----------

@pytest.mark.parametrize("p1,v0", [(1.0, 0.5),    # toward the target, can stop: no brake
                                   (1.0, -0.8),   # pointing AWAY from the target: brake, come back
                                   (0.1, 1.0),    # toward, but too fast to stop in 0.1: overshoot, come back
                                   (0.0, 0.6),    # already at the target but moving
                                   (-2.0, 1.0)])  # at v_max, away
def test_trapezoid_from_moving_start(p1, v0):
    v_max, a_max = 1.0, 2.0
    p = trapezoid(0.0, p1, v_max, a_max, v0=v0)
    check(p, v_max, a_max, start_v=v0)


def test_away_start_velocity_brakes_first_and_is_optimal():
    # v0 = -0.8 away from p1 = 1: brake 0.4 s to x = -0.16, then rest-to-rest over 1.16.
    p = trapezoid(0.0, 1.0, 1.0, 2.0, v0=-0.8)
    assert p.segments[0] == pytest.approx((0.4, 2.0, 0.0))
    assert p.duration == pytest.approx(0.4 + trapezoid(-0.16, 1.0, 1.0, 2.0).duration)
    _, x, _, _, _ = dense(p)
    assert x.min() == pytest.approx(-0.16, abs=1e-9)


def test_start_faster_than_v_max_slows_down_first():
    p = trapezoid(0.0, 5.0, 1.0, 2.0, v0=1.5)
    check(p, 1.0, 2.0, start_v=1.5)
    _, _, v, _, _ = dense(p)
    t_cruise = p.segments[0][0]
    assert t_cruise == pytest.approx(0.25)  # 1.5 -> 1.0 at 2 rad/s^2
    assert np.all(np.abs(v[int(len(v) * 0.3):]) <= 1.0 + 1e-9)


@pytest.mark.parametrize("v0", [0.0, 0.7, -0.5])
def test_stretched_trapezoid_lasts_T_and_respects_limits(v0):
    fast = trapezoid(0.0, 1.0, 1.0, 2.0, v0=v0)
    for T in (fast.duration, fast.duration * 1.01, fast.duration * 3):
        p = trapezoid_with_duration(0.0, 1.0, 1.0, 2.0, T, v0=v0)
        assert p.duration == pytest.approx(T, abs=1e-12)
        check(p, 1.0, 2.0, start_v=v0)
    with pytest.raises(ValueError):
        trapezoid_with_duration(0.0, 1.0, 1.0, 2.0, fast.duration * 0.9, v0=v0)


# ---------- S-curve ----------

def test_scurve_textbook_cases():
    # all limits reached: Tj = a/j, Ta = v/a - a/j, T = D/v + v/a + a/j
    assert scurve(0, 10, 1, 2, 10).duration == pytest.approx(10 + 0.5 + 0.2)
    # v_max not reached, a_max not reached: pure jerk, T = 4 Tj with D = 2 j Tj^3
    D, j = 1e-3, 10.0
    assert scurve(0, D, 1, 2, j).duration == pytest.approx(4 * (D / (2 * j)) ** (1 / 3))
    # jerk "infinite" -> trapezoid duration
    assert scurve(0, 3, 1, 2, 1e9).duration == pytest.approx(trapezoid(0, 3, 1, 2).duration, abs=1e-6)


@pytest.mark.parametrize("p1,v,a,j,case", [
    (10.0, 1.0, 2.0, 10.0, "all limits reached"),
    (1.0, 2.0, 2.0, 10.0, "v_max not reached, a_max reached"),
    (0.01, 2.0, 2.0, 10.0, "neither v_max nor a_max reached"),
    (2.0, 0.3, 2.0, 10.0, "a_max not reached because v_max is low (v < a^2/j)"),
    (-1.5, 1.0, 3.0, 20.0, "negative move"),
    (1e-7, 1.0, 1.0, 1.0, "tiny move"),
])
def test_scurve_limits_continuity_endpoint(p1, v, a, j, case):
    p = scurve(0.0, p1, v, a, j)
    check(p, v, a, j)
    _, _, vs, as_, _ = dense(p)
    if "v_max not reached" in case or "neither" in case:
        assert np.max(np.abs(vs)) < v * 0.999
    if "a_max not reached" in case or "neither" in case:
        assert np.max(np.abs(as_)) < a * 0.999


def test_scurve_zero_move():
    p = scurve(1.0, 1.0, 1, 1, 1)
    assert p.duration == 0.0 and float(p.sample(0.5)[0]) == 1.0


def test_scurve_peak_speed_root_matches_bisection():
    """The closed-form peak-speed root equals a bisection on the same accel-time model.

    This checks the root solve (the case split and the two formulas), NOT
    time-optimality: it reuses the same model. Optimality evidence is the
    independent Ruckig comparison in test_ruckig_crosscheck.py.
    """
    rng = np.random.default_rng(0)
    for _ in range(50):
        D, v, a, j = rng.uniform(0.01, 3), rng.uniform(0.1, 2), rng.uniform(0.5, 5), rng.uniform(2, 50)

        def accel_time(vp):  # 0 -> vp with limits a, j
            return vp / a + a / j if vp >= a * a / j else 2 * np.sqrt(vp / j)

        lo, hi = 0.0, v
        if accel_time(v) * v <= D:
            T_ref = D / v + accel_time(v)
        else:
            for _ in range(200):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if accel_time(mid) * mid < D else (lo, mid)
            T_ref = 2 * accel_time(lo)
        assert scurve(0, D, v, a, j).duration == pytest.approx(T_ref, rel=1e-8)


def test_scurve_costs_time_vs_trapezoid():
    for D in (0.05, 0.5, 3.0):
        assert scurve(0, D, 1, 2, 20).duration >= trapezoid(0, D, 1, 2).duration - 1e-12
