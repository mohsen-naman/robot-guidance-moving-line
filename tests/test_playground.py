"""Step 10 playground: the live logic, headless (no viewer)."""

import numpy as np
import pytest

from sim.playground import KEY_LEFT, KEY_UP, Playground
from sim.conveyor import T_BASE_CONVEYOR


@pytest.fixture(scope="module")
def pg_sim():
    return Playground("sim", seed=0)


def test_tracks_live_headless(pg_sim):
    for _ in range(100):  # ~3.3 s of robot time
        pg_sim.step()
    assert pg_sim.cycle.phase == "track" and not pg_sim.stop_reason
    assert pg_sim.cycle.log[-1]["err_m"] < 3e-3


def test_keys_nudge_the_part_along_and_across_the_belt(pg_sim):
    T0 = pg_sim.T_part_now()
    pg_sim.key(KEY_UP)                                  # +1 cm along the belt (conveyor x)
    pg_sim.key(KEY_LEFT)                                # +1 cm across (conveyor y)
    d = T_BASE_CONVEYOR.R.T @ (pg_sim.T_part_now().t - T0.t)
    np.testing.assert_allclose(d, [0.01, 0.01, 0.0], atol=1e-12)
    np.testing.assert_allclose(pg_sim.T_part_now().R, T0.R, atol=1e-12)


def test_speed_keys_change_the_belt_without_a_jump():
    pg = Playground("sim", seed=1)
    T0 = pg.T_part_now()
    pg.key(ord("="))
    assert pg.speed == pytest.approx(0.25)
    np.testing.assert_allclose(pg.T_part_now().t, T0.t, atol=1e-12)    # no jump at the change
    t0 = pg.cycle.t
    pg.step()
    moved = np.linalg.norm(pg.T_part_now().t - T0.t)
    assert moved == pytest.approx(0.25 * (pg.cycle.t - t0), rel=1e-9)
    pg.key(ord("-")), pg.key(ord("-"))
    assert pg.speed == pytest.approx(0.15)
    pg.key(ord("0"))
    T1 = pg.T_part_now()
    pg.step()
    np.testing.assert_allclose(pg.T_part_now().t, T1.t, atol=1e-12)    # belt stopped


@pytest.mark.parametrize("brand,expect", [  # brand mocks stream on the wall clock; the sim is lockstep
    pytest.param("fanuc", ["FANUC controller interface (mock)", "W P R", "@ 8 ms", "X="], marks=pytest.mark.wallclock),
    pytest.param("abb", ["ABB controller interface (mock)", "quaternion", "@ 4 ms", "q1="], marks=pytest.mark.wallclock),
    ("sim", ["MuJoCo kinematic sim", "m, rad", "q = "])])
def test_overlay_shows_what_the_brand_controller_receives(brand, expect):
    pg = Playground(brand, seed=0)
    for _ in range(25):                                 # past the look phase: streaming has started
        pg.step()
    left, right = pg.overlay()
    assert "Controller gets" in left and "Misses" in left and "Tracking error" in left
    text = left + right
    for s in expect:
        assert s in text, (s, text)


@pytest.mark.parametrize("brand,rsi,reason", [("kuka", "default", "±5 mm"), ("comau", "default", "loop budget")])
def test_refusal_is_on_screen_and_the_robot_stays_still(brand, rsi, reason):
    pg = Playground(brand, rsi=rsi)
    q0 = pg.robot.get_joints()
    for _ in range(20):
        pg.step()
    _, right = pg.overlay()
    assert "REFUSED" in right and reason in right.replace("\n", " ") and "robot not moved" in right
    np.testing.assert_array_equal(pg.robot.get_joints(), q0)
    assert pg.T_part_now().t[1] > -0.45                 # the belt still runs


def _tracks(pg, frames=100):
    for _ in range(frames):                             # ~3.3 s of robot time: look, plan, approach, track
        pg.step()
    assert not pg.stop_reason, pg.stop_reason
    assert pg.cycle.phase == "track" and pg.cycle.log[-1]["err_m"] < 3e-3, (pg.cycle.phase, pg.cycle.log[-1]["err_m"])


@pytest.mark.wallclock
def test_kuka_engineered_profile_tracks():
    pg = Playground("kuka", rsi="engineered")
    assert pg.route.ok and "engineered" in pg.route.warning
    _tracks(pg)
    assert "RKorr" not in pg.overlay()[1] and "X=" in pg.overlay()[1]


@pytest.mark.wallclock
def test_ur_tracks_at_a_slower_servoj_period_with_lookahead():
    """UR: 2 ms clock, but servoj accepts 4 ms setpoints; the route picks 4 ms (our loop cannot serve 2 ms)."""
    pg = Playground("ur")
    assert pg.route.ok and pg.route.period_s == pytest.approx(0.004) and pg.dt == pytest.approx(0.004)
    assert pg.caps.setpoint_lag_s > 0 and pg.cycle.lag == pg.caps.setpoint_lag_s
    _tracks(pg)
    assert "@ 4 ms" in pg.overlay()[1]


@pytest.mark.wallclock
def test_chunks_resume_the_stream_so_the_miss_count_and_rsi_reference_persist():
    """The viewer pulls 33 ms chunks; they must be ONE stream for the robot (found in testing: the in-a-row count
    and the RSI reference were reset every chunk)."""
    import time
    from robots.factory import make_robot

    def late(_t, q):                                    # every reply misses the 2 ms deadline
        time.sleep(0.003)
        return q
    for resume, stops in ((False, False), (True, True)):
        r = make_robot("ur", "stream")                  # robot holds, adapter stops after > 5 in a row
        r.stream(late, 3)                               # 3 misses in a row
        rep = r.stream(late, 3, resume=resume)          # 3 more: 6 in a row only if the count persists
        assert rep.stopped == stops, (resume, rep.reason)
    pg = Playground("kuka", rsi="engineered")
    for _ in range(40):
        pg.step()
    assert pg.cycle.phase == "track" and pg.resume
    T_nom = pg.robot._T_nom
    pg.step()
    assert pg.robot._T_nom is T_nom                     # RSI correction reference kept across chunks


def test_speed_change_rechecks_the_route():
    pg = Playground("sim", seed=2)
    pg.key(ord("="))
    assert pg.route.ok and "tracking" in pg.route.route


def test_panel_flags_slower_than_real_time(pg_sim):
    pg_sim.rt_ratio = 0.5
    assert "SLOWER THAN REAL TIME (x0.50)" in pg_sim.overlay()[1]
    pg_sim.rt_ratio = 1.0


def test_a_stopped_robot_is_not_streamed_again_and_a_new_part_resets_it():
    """A brand stop between frames (e.g. FANUC-like: one late reply under load) must not crash the next frame:
    the panel shows STOPPED, the belt runs on, and 2 s later a new part resets the robot."""
    pg = Playground("sim", seed=0)                      # lockstep: no real miss can interfere
    for _ in range(25):                                 # streaming has started
        pg.step()
    pg.robot._status, pg.robot.reason = "stopped", "test: forced stop"
    for _ in range(3):
        pg.step()                                       # used to raise RobotStopped here
    assert "forced stop" in pg.stop_reason and "STOPPED" in pg.overlay()[1]
    for _ in range(int(2.5 / 0.033) + 1):
        pg.step()
    assert pg.robot.status != "stopped" and not pg.stop_reason.startswith("robot stopped: test")
