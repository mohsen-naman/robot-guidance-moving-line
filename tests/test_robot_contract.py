"""Step 9 / 9b: ONE contract, run against EVERY robot adapter of EVERY brand.

Adapters come from robots.factory.make_robot: the MuJoCo sim, a static (messaging)
and a streaming mock per brand (FANUC, ABB, UR, KUKA, Yaskawa, COMAU), and URSim
over RTDE (skipped unless URSim is running: steps/09_cross_brand/ursim.sh).

RULE: the shared tests never ask which brand they drive. Only DECLARED capabilities
(streaming, period, stream target, on_miss, max_consecutive_misses, correction limits)
change what is expected; the backend (sim / mock / real controller) only sets the
numeric tolerance and how to make a move fail. Protocol-specific pins (wire field
order, RSI late-reply rules, URSim watchdog) are in their own section at the end.
"""

import re
import time
from pathlib import Path

import numpy as np
import pytest

from control.static_guidance import T_FLANGE_TOOL_NONE, correct_path, correct_waypoints, teach_path
from control.tracking import TrackingConfig, TrackingController
from core.brand_formats import from_kuka_correction, from_ur, to_kuka_correction
from core.transforms import Pose, pose_error, rotvec_to_matrix
from core.ur5e import ik_closest
from robots.brand_mock import ABBLikeRobot, KUKARSILikeRobot
from robots.factory import (ADAPTERS as FACTORY_ADAPTERS, BRANDS, CPP_LOOP_BUDGET_S, LOOP_BUDGET_MARGIN,
                            PYTHON_LOOP_BUDGET_S,
                            make_robot, select_route)
from robots.fanuc_mock import FANUCStreamMotionRobot
from robots.interface import Capabilities, MoveFailed, RobotBusy, RobotStopped
from robots.sim_robot import SimRobot
from robots.ursim_rtde import ursim_reachable
from robots.yaskawa_mock import YaskawaIncrementRobot
from sim.cell import (Q_HOME, T_BASE_PARTREF, T_FLANGE_TOOL, T_PART_TOOL_TAUGHT, WAYPOINT_NAMES, X_TRUE,
                      measurement_joints, taught_waypoints_in_base)
from sim.conveyor import DelayedCamera, demo_conveyor
from control.tracking import PoseHistory
from tests.test_brand_formats import KNOWN_POSES, KNOWN_POSES_9B, angle_diff_deg

# id -> (brand, mode, backend, adapter kwargs)
SPECS = {
    "sim": ("sim", "stream", "sim", {}),
    "fanuc": ("fanuc", "static", "mock", {}),
    "fanuc/stream": ("fanuc", "stream", "mock", {}),
    "fanuc/stream-cart": ("fanuc", "stream", "mock", {"data_style": "cartesian"}),
    "abb": ("abb", "static", "mock", {}),
    "abb/stream": ("abb", "stream", "mock", {}),
    "ur": ("ur", "stream", "mock", {}),
    "kuka": ("kuka", "static", "mock", {}),
    "kuka/stream": ("kuka", "stream", "mock", {}),
    "kuka/stream-eng": ("kuka", "stream", "mock", {"limits": "engineered"}),
    "yaskawa": ("yaskawa", "static", "mock", {}),
    "yaskawa/stream": ("yaskawa", "stream", "mock", {}),
    "comau": ("comau", "static", "mock", {}),
    "comau/stream": ("comau", "stream", "mock", {}),
    "ursim": ("ur", "stream", "ursim", {}),
}
ADAPTERS = list(SPECS)
MOCKS = [n for n in ADAPTERS if SPECS[n][2] == "mock"]
URSIM_SKIP = "URSim not reachable on 127.0.0.1:30004 (run steps/09_cross_brand/ursim.sh start && ./ursim.sh power)"
# Round-trip tolerance per BACKEND (rad for joints, m / rad for poses). The mocks go through
# deg/mm and back (~1e-13); URSim reports doubles from its own kinematics.
TOL = {"sim": 1e-12, "mock": 1e-9, "ursim": 1e-6}
# What each adapter must declare, from the public-source fact sheet (this pins the DATA, not behaviour):
# (streaming, period_s, clock_owner, stream_target, wire units start, on_miss, max_consecutive_misses)
EXPECTED_CAPS = {
    "sim": (True, 0.008, "pc", "joints", "m", "wait", None),
    "fanuc": (False, None, "pc", None, "mm", None, None),
    "fanuc/stream": (True, 0.008, "robot", "joints", "mm", "stop", 0),
    "fanuc/stream-cart": (True, 0.008, "robot", "pose", "mm", "stop", 0),
    "abb": (False, None, "pc", None, "mm", None, None),
    "abb/stream": (True, 0.004, "robot", "pose", "mm", "hold", 25),
    "ur": (True, 0.002, "robot", "joints", "m", "hold", 5),
    "kuka": (False, None, "pc", None, "mm", None, None),
    "kuka/stream": (True, 0.004, "robot", "pose_correction", "mm", "stop", 3),
    "kuka/stream-eng": (True, 0.004, "robot", "pose_correction", "mm", "stop", 3),
    "yaskawa": (False, None, "pc", None, "mm", None, None),
    "yaskawa/stream": (True, 0.004, "robot", "pose_increment", "mm", "hold", 25),
    "comau": (False, None, "pc", None, "mm", None, None),
    "comau/stream": (True, 0.0004, "robot", "joints", "mm", "hold", 250),
    "ursim": (True, 0.002, "robot", "joints", "m", "hold", 5),
}
DELTA = np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1])


def make(name: str, T_flange_tool: Pose = T_FLANGE_TOOL_NONE, **kw):
    brand, mode, backend, spec_kw = SPECS[name]
    if backend == "ursim":
        if not ursim_reachable():
            pytest.skip(URSIM_SKIP)
        r = make_robot("ur", backend="ursim", T_flange_tool=T_flange_tool)
        r.reset(unlock_protective_stop=True)  # TEST ONLY: clear a protective stop left by an earlier run
    else:
        r = make_robot(brand, mode, backend, T_flange_tool=T_flange_tool, **{**spec_kw, **kw})
    r.name, r.backend = name, backend
    try:
        r.move_joints(measurement_joints(r.dh))  # same start for every adapter
    except Exception:
        if backend == "ursim":
            r.close()  # else the next test finds the input registers IN_USE
        raise
    return r


@pytest.fixture(params=ADAPTERS)
def robot(request):
    r = make(request.param)
    yield r
    if r.backend == "ursim":
        r.close()


def tol(robot) -> float:
    return TOL[robot.backend]


def assert_pose_close(A: Pose, B: Pose, tol: float):
    assert (A.parent, A.child) == (B.parent, B.child)
    dt, dr = pose_error(A, B)
    assert dt < tol and dr < tol, (dt, dr)


def hold(t, q):
    return q


def ramp_then_settle(robot, target_at, ramp_s: float, max_s: float = 3.0):
    """ONE stream: target_at(t) during the ramp, then the final target until the robot stands still
    (servo lag, e.g. URSim servoj lookahead 0.1 s) for 50 ms of robot time; bounded by max_s.
    One stream, not several: a correction interface (RSI-like) is relative to the stream START."""
    period = robot.capabilities.period_s
    still_needed = max(int(round(0.05 / period)), 1)
    state = {"q_prev": None, "still": 0}

    def policy(t, q):
        if state["q_prev"] is not None and t > ramp_s:
            state["still"] = state["still"] + 1 if np.abs(q - state["q_prev"]).max() < 1e-9 else 0
            if state["still"] >= still_needed:
                return None
        state["q_prev"] = q
        return target_at(min(t, ramp_s))
    return robot.stream(policy, int(round((ramp_s + max_s) / period)))


# --- capabilities ------------------------------------------------------------------------

def test_capabilities_are_declared_and_match_the_fact_sheet(robot):
    caps = robot.capabilities
    assert isinstance(caps, Capabilities)
    streaming, period, clock, target, unit, on_miss, max_miss = EXPECTED_CAPS[robot.name]
    assert (caps.streaming, caps.period_s, caps.clock_owner, caps.stream_target) == (streaming, period, clock, target)
    assert (caps.on_miss, caps.max_consecutive_misses) == (on_miss, max_miss)
    assert caps.boundary_units.startswith(unit)
    if robot.backend != "sim":
        assert caps.source and caps.moving_line, "every brand value carries its source tags"
    if caps.streaming and robot.backend != "sim":
        assert caps.miss_note, "the brand-specific meaning of a miss is written down"


def test_capabilities_reject_inconsistent_declarations():
    base = dict(brand="x", interface="y", boundary_units="m")
    with pytest.raises(ValueError):
        Capabilities(**base, streaming=True, period_s=None, clock_owner="robot", stream_target="joints", on_miss="hold")
    with pytest.raises(ValueError):
        Capabilities(**base, streaming=False, period_s=None, clock_owner="sometimes", stream_target=None)
    with pytest.raises(ValueError, match="on_miss"):
        Capabilities(**base, streaming=True, period_s=0.004, clock_owner="robot", stream_target="joints")
    with pytest.raises(ValueError, match="max_consecutive_misses"):
        Capabilities(**base, streaming=True, period_s=0.004, clock_owner="robot", stream_target="joints",
                     on_miss="stop")
    with pytest.raises(ValueError, match="max_consecutive_misses"):  # a hold robot needs OUR stop rule
        Capabilities(**base, streaming=True, period_s=0.004, clock_owner="robot", stream_target="joints",
                     on_miss="hold")
    with pytest.raises(ValueError, match="max_consecutive_misses"):
        Capabilities(**base, streaming=True, period_s=0.008, clock_owner="pc", stream_target="joints",
                     on_miss="wait", max_consecutive_misses=3)
    with pytest.raises(ValueError, match="moving_line_status"):
        Capabilities(**base, streaming=False, period_s=None, clock_owner="pc", stream_target=None,
                     moving_line_status="documented [S]")
    with pytest.raises(ValueError, match="correction_profile"):
        Capabilities(**base, streaming=True, period_s=0.004, clock_owner="robot", stream_target="pose_correction",
                     on_miss="stop", max_consecutive_misses=3, max_correction_m=0.005)
    with pytest.raises(ValueError, match="stream_target"):
        Capabilities(**base, streaming=True, period_s=0.004, clock_owner="robot", stream_target="offset",
                     on_miss="hold")


# --- SI and named frames at the interface --------------------------------------------------

def test_state_is_si_with_named_frames(robot):
    q = robot.get_joints()
    assert q.shape == (6,) and q.dtype == float
    assert np.all(q >= robot.joint_limits[:, 0]) and np.all(q <= robot.joint_limits[:, 1])
    np.testing.assert_allclose(q, measurement_joints(robot.dh), atol=tol(robot))
    T = robot.get_tcp_pose()
    assert isinstance(T, Pose) and (T.parent, T.child) == ("base", "tool")
    assert 0.2 < np.linalg.norm(T.t) < 1.2, "metres, not millimetres"
    # The controller's own pose (decoded from its brand format) agrees with our FK of its joints.
    assert_pose_close(T, robot.fk_tool(q), max(tol(robot), 1e-8))


def test_move_joints_round_trip(robot):
    q1 = robot.get_joints() + DELTA
    robot.move_joints(q1)
    np.testing.assert_allclose(robot.get_joints(), q1, atol=tol(robot))
    assert_pose_close(robot.get_tcp_pose(), robot.fk_tool(q1), max(tol(robot), 1e-8))
    assert robot.status == "idle"


def test_async_move_then_wait_finishes_at_the_target(robot):
    q1 = robot.get_joints() + DELTA
    robot.move_joints(q1, wait=False)
    assert robot.status in ("moving", "idle")  # a kinematic sim may already be there
    robot.wait()
    assert robot.status == "idle"
    np.testing.assert_allclose(robot.get_joints(), q1, atol=tol(robot))


def test_move_pose_round_trip(robot):
    T_target = robot.fk_tool(robot.get_joints() + DELTA)
    robot.move_pose(T_target)
    assert_pose_close(robot.get_tcp_pose(), T_target, max(tol(robot), 1e-8))


def test_move_pose_needs_base_tool_frames(robot):
    T = robot.get_tcp_pose()
    with pytest.raises(ValueError, match="T_base_tool"):
        robot.move_pose(Pose(T.R, T.t, "base", "flange"))


# --- limits are refused before anything is sent ---------------------------------------------

@pytest.mark.parametrize("bad", ["above", "below", "nan", "shape"])
def test_joint_limits_and_garbage_are_refused(robot, bad):
    q0 = robot.get_joints()
    q = q0.copy()
    if bad == "above":
        q[2] = robot.joint_limits[2, 1] + 0.01
    elif bad == "below":
        q[0] = robot.joint_limits[0, 0] - 0.01
    elif bad == "nan":
        q[4] = np.nan
    else:
        q = q[:5]
    with pytest.raises(ValueError):
        robot.move_joints(q)
    np.testing.assert_allclose(robot.get_joints(), q0, atol=tol(robot))
    assert robot.status != "stopped"


# --- streaming ------------------------------------------------------------------------------

def test_static_only_adapter_refuses_stream(robot):
    if robot.capabilities.streaming:
        pytest.skip("streaming adapter")
    with pytest.raises(NotImplementedError, match="no streaming"):
        robot.stream(hold, 10)
    assert robot.status == "idle"


def test_stream_runs_on_the_declared_period(robot):
    caps = robot.capabilities
    if not caps.streaming:
        pytest.skip("not a streaming adapter")
    q0 = robot.get_joints()
    rep = robot.stream(hold, 50)
    assert rep.cycles == 50 and not rep.stopped and rep.reason == ""
    assert len(rep.t_robot) == 50
    np.testing.assert_allclose(np.diff(rep.t_robot), caps.period_s, atol=1e-9)
    np.testing.assert_allclose(robot.get_joints(), q0, atol=max(tol(robot), 1e-6))


def test_stream_policy_can_end_early(robot):
    if not robot.capabilities.streaming:
        pytest.skip("not a streaming adapter")
    rep = robot.stream(lambda t, q: q if t < 10 * robot.capabilities.period_s - 1e-9 else None, 100)
    assert rep.cycles == 10 and not rep.stopped


def test_stream_pose_target_reaches_it(robot):
    """A 2 mm ramp in x, as a pose target: every adapter converts it to its wire format."""
    if not robot.capabilities.streaming:
        pytest.skip("not a streaming adapter")
    T0 = robot.get_tcp_pose()
    T1 = Pose(T0.R, T0.t + [0.002, 0.0, 0.0], "base", "tool")
    period = robot.capabilities.period_s
    ramp = 0.25  # s
    rep = ramp_then_settle(robot, lambda t: Pose(T0.R, T0.t + [0.002 * t / ramp, 0.0, 0.0], "base", "tool"), ramp)
    assert not rep.stopped, rep.reason
    assert_pose_close(robot.get_tcp_pose(), T1, 1e-4 if robot.backend == "ursim" else 1e-9)


def test_streamed_target_outside_limits_stops_with_reason_and_needs_reset(robot):
    if not robot.capabilities.streaming:
        pytest.skip("not a streaming adapter")
    q0 = robot.get_joints()

    def policy(t, q):
        bad = q.copy()
        bad[2] = robot.joint_limits[2, 1] + 0.01
        return bad if t >= 5 * robot.capabilities.period_s - 1e-9 else q
    rep = robot.stream(policy, 50)
    assert rep.stopped and "refused" in rep.reason and robot.status == "stopped"
    np.testing.assert_allclose(robot.get_joints(), q0, atol=max(tol(robot), 1e-6))
    with pytest.raises(RobotStopped):
        robot.move_joints(q0)
    robot.reset()
    robot.move_joints(q0 + 0.01)


def test_joint_streamed_jump_stops(robot):
    """A joint jump that no real robot can do in one cycle (IK flip, unit bug) stops the stream."""
    if robot.capabilities.stream_target != "joints":
        pytest.skip("not a joint-streaming adapter")
    rep = robot.stream(lambda t, q: q + np.array([0.05, 0, 0, 0, 0, 0]), 20)
    assert rep.stopped and "jump" in rep.reason and rep.cycles == 0


def test_correction_limit_as_declared(robot):
    """Ask 8 mm, or 1.6 x a smaller declared clamp: clamped to the limit, or reached exactly (after settling)."""
    caps = robot.capabilities
    if not caps.streaming:
        pytest.skip("not a streaming adapter")
    T0 = robot.get_tcp_pose()
    lim = caps.max_correction_m
    ask = 1.6 * lim if lim is not None and lim < 0.008 else 0.008
    ramp = 0.1  # s: ramp it in, a step this size in one 0.4-2 ms cycle would be a speed stop
    rep = ramp_then_settle(robot, lambda t: Pose(T0.R, T0.t + [ask * t / ramp, 0, 0], "base", "tool"), ramp)
    assert not rep.stopped, rep.reason
    moved = robot.get_tcp_pose().t - T0.t
    expect = ask if lim is None else min(ask, lim)
    np.testing.assert_allclose(moved, [expect, 0, 0], atol=1e-4 if robot.backend == "ursim" else 1e-9)
    assert (rep.clamped > 0) == (lim is not None and ask > lim)


def test_one_late_reply_behaves_as_declared(robot):
    """One reply late, in the middle of a ramp: held (robot keeps its target), or stopped if 0 misses allowed."""
    caps = robot.capabilities
    if not caps.streaming:
        pytest.skip("not a streaming adapter")
    T0 = robot.get_tcp_pose()
    period, k_late = caps.period_s, 5
    # The delay must be >= 3 periods of ROBOT time: an emulated or loaded controller can run slower
    # than the wall clock (URSim here: ~0.67x), so measure its clock rate first.
    rep0 = robot.stream(hold, 20)
    span_wall = rep0.t_wall[-1] - rep0.t_wall[0]
    rate = (rep0.t_robot[-1] - rep0.t_robot[0]) / span_wall if span_wall > 0 else 1.0
    # Bounded: a 20-cycle probe can under-estimate the rate (host load) and turn a 3-cycle delay
    # into > max misses and a stop. URSim measured ~0.67; real or simulated clocks are ~1 or faster.
    rate = float(np.clip(rate, 0.5, 1.0))
    delay = 3 * period / rate + 0.001
    seen = []

    def policy(t, q):
        k = int(round(t / period))
        seen.append(q.copy())
        if k == k_late:
            time.sleep(delay)  # this reply misses its cycle (at least 3 robot cycles)
        return Pose(T0.R, T0.t + [1e-6 * k, 0, 0], "base", "tool")  # 1 um per cycle
    rep = robot.stream(policy, 10)
    assert rep.late >= 1
    if caps.on_miss == "stop" and caps.max_consecutive_misses == 0:
        assert rep.stopped and "late" in rep.reason and rep.cycles == k_late
        return
    assert not rep.stopped, rep.reason
    if caps.on_miss in ("hold", "stop") and robot.backend != "ursim":  # URSim: servo lag, no exact hold
        # The late cycle was not applied: the robot is where the cycle before left it.
        np.testing.assert_allclose(seen[k_late + 1], seen[k_late], atol=1e-15)
        assert np.abs(seen[k_late] - seen[k_late - 1]).max() > 1e-12  # it was moving before


def test_slow_policy_behaves_as_declared(robot):
    """Policy 3x slower than the robot cycle: every cycle misses; stopped after the declared count
    (by the robot for "stop", by our adapter for "hold"), or only counted ("wait")."""
    caps = robot.capabilities
    if not caps.streaming:
        pytest.skip("not a streaming adapter")
    q0 = robot.get_joints()
    step = np.array([5e-4, 0, 0, 0, 0, 0])  # below pi rad/s even for the 0.4 ms cycle

    def slow(t, q):
        time.sleep(3 * caps.period_s)
        return q + step
    n = 10 if caps.max_consecutive_misses is None else caps.max_consecutive_misses + 3
    rep = robot.stream(slow, n)
    if caps.on_miss in ("stop", "hold"):
        assert rep.stopped and ("late" in rep.reason or "missed" in rep.reason), rep.reason
        assert rep.late > caps.max_consecutive_misses
        assert rep.cycles <= caps.max_consecutive_misses + 2  # stopped early, did not drift on
        assert ("adapter" in rep.reason) == (caps.on_miss == "hold" and robot.backend == "mock")
    else:
        assert not rep.stopped and rep.cycles == n and rep.late == n, rep.reason
    if caps.on_miss == "hold" and robot.backend != "ursim":  # no reply was in time: the robot never moved
        np.testing.assert_allclose(robot.get_joints(), q0, atol=1e-12)
    if robot.backend == "ursim" and len(rep.t_robot) > 1:
        # Real robot clock, no backlog: the robot time we saw advanced at least as fast as the
        # wall clock we spent (the emulated URSim runs at ~0.67x real time, hence 0.5).
        assert rep.t_robot[-1] - rep.t_robot[0] >= 0.5 * (rep.t_wall[-1] - rep.t_wall[0])


def test_stream_refuses_while_a_move_is_queued_or_running(robot):
    if not robot.capabilities.streaming:
        pytest.skip("not a streaming adapter")
    robot.move_joints(robot.get_joints() + DELTA, wait=False)
    if robot.status != "moving":
        pytest.skip("this backend finishes every move before move_joints returns")
    with pytest.raises(RobotBusy, match="wait"):
        robot.stream(hold, 5)
    robot.wait()
    assert not robot.stream(hold, 5).stopped


# --- failed moves ---------------------------------------------------------------------------

def _cannot_execute(robot):
    """Make the robot unable to move (drives off). Returns an undo function."""
    if robot.backend == "mock":
        robot.controller.motors_on = False
        return lambda: setattr(robot.controller, "motors_on", True)
    if robot.backend == "ursim":
        from robots.ursim_rtde import dashboard
        dashboard("power off")
        time.sleep(1.0)

        def undo():
            dashboard("power on")
            time.sleep(3.0)
            dashboard("brake release")
            t_end = time.time() + 30
            while robot.state()["robot_mode"] != 7 and time.time() < t_end:
                time.sleep(0.5)
        return undo
    pytest.skip("the kinematic sim always executes a move inside the limits")


def test_move_that_cannot_execute_raises_move_failed(robot):
    q0 = robot.get_joints()
    undo = _cannot_execute(robot)
    try:
        with pytest.raises(MoveFailed):
            robot.move_joints(q0 + DELTA)
        np.testing.assert_allclose(robot.get_joints(), q0, atol=max(tol(robot), 1e-6))
        assert robot.status != "moving"
    finally:
        undo()
    robot.move_joints(q0 + DELTA)  # works again once the robot can move


@pytest.mark.parametrize("name", MOCKS)
def test_lost_message_is_caught_by_the_arrival_check(name):
    """The controller never got the move but reports 'done': wait() must not call it a success."""
    r = make(name)
    r.controller.send = lambda msg: None  # message lost on the wire, no rejection
    with pytest.raises(MoveFailed, match="away from the target"):
        r.move_joints(r.get_joints() + DELTA)
    # Pose target: the controller picks the joints, so the POSE is checked.
    with pytest.raises(MoveFailed, match="away from the pose target"):
        r.move_pose(r.fk_tool(r.get_joints() + DELTA))


@pytest.mark.parametrize("name", MOCKS)
def test_unreachable_pose_is_rejected_by_the_controller(name):
    r = make(name)
    q0 = r.get_joints()
    far = Pose(np.eye(3), [3.0, 0.0, 0.5], "base", "tool")  # 3 m away
    with pytest.raises(MoveFailed, match="rejected"):
        r.move_pose(far)
    np.testing.assert_allclose(r.get_joints(), q0, atol=1e-12)


# --- brand boundaries: the known-pose table on every brand's wire ---------------------------

# brand -> column of the hand-written known-pose table (tests/test_brand_formats.py)
WIRE_COLUMN = {"abb": lambda n: KNOWN_POSES[n][0], "kuka": lambda n: KNOWN_POSES[n][1],
               "fanuc": lambda n: KNOWN_POSES[n][2], "ur": lambda n: KNOWN_POSES[n][3],
               "yaskawa": lambda n: KNOWN_POSES_9B[n][0], "comau": lambda n: KNOWN_POSES_9B[n][1]}


@pytest.mark.parametrize("name", list(KNOWN_POSES))
@pytest.mark.parametrize("brand", list(WIRE_COLUMN))
def test_wire_format_matches_the_known_pose_table(brand, name):
    """move_pose puts the hand-written brand row on the wire; the controller decodes it back."""
    r = make_robot(brand, "static")
    T = from_ur(KNOWN_POSES[name][3], "base", "tool")  # the same physical pose, from the UR column
    r.move_pose(T, wait=False)
    c = r.controller
    sent, row = np.asarray(c.wire[-1][c.POSE_KEY]), np.asarray(WIRE_COLUMN[brand](name), float)
    np.testing.assert_allclose(sent[:3], row[:3], atol=1e-9)
    if brand in ("abb", "ur"):  # quaternion (w >= 0) / rotation vector: compare as is
        np.testing.assert_allclose(sent[3:], row[3:], atol=1e-9)
    else:                       # Euler angles: 180 and -180 are the same angle
        np.testing.assert_allclose(angle_diff_deg(sent[3:], row[3:]), 0, atol=1e-7)
    assert_pose_close(c.pose_from_wire(row, "base", "tool"), T, 1e-9)


# --- the step-4 / step-7 code drives any adapter through the interface alone ------------------

TAUGHT = teach_path(T_BASE_PARTREF, taught_waypoints_in_base(), WAYPOINT_NAMES)
T_PART_MOVED = T_BASE_PARTREF @ Pose(rotvec_to_matrix([0, 0, np.radians(5)]), [0.02, -0.01, 0], "part", "part")


def run_step4(robot) -> list[float]:
    """Step-4 correct_path, fed ONLY from the Robot interface; returns the per-waypoint error (m)."""
    res = correct_path(T_PART_MOVED, TAUGHT, robot.get_joints(), dh=robot.dh,
                       joint_limits=robot.joint_limits, T_flange_tool=robot.T_flange_tool)
    assert res.accepted, res.reason
    errors = []
    for q, T_want in zip(res.q_path, correct_waypoints(T_PART_MOVED, TAUGHT)):
        robot.move_joints(q)
        errors.append(pose_error(robot.get_tcp_pose(), T_want)[0])
    return errors


@pytest.mark.parametrize("name", ADAPTERS)
def test_step4_correct_path_runs_unchanged_on_every_adapter(name):
    r = make(name, T_FLANGE_TOOL)
    try:
        errors = run_step4(r)
    finally:
        if r.backend == "ursim":
            r.close()
    assert len(errors) == len(WAYPOINT_NAMES)
    assert max(errors) < (1e-6 if r.backend == "ursim" else 1e-9), errors


@pytest.mark.parametrize("name", MOCKS)
def test_step4_through_native_brand_poses(name):
    """Same corrected path, sent as the brand's own pose message: the controller solves IK."""
    r = make(name, T_FLANGE_TOOL)
    for T_want in correct_waypoints(T_PART_MOVED, TAUGHT):
        r.move_pose(T_want)
        assert_pose_close(r.get_tcp_pose(), T_want, 1e-9)


def tracking_policy(robot, speed=0.2):
    """Step-7 TrackingController as a stream policy. Only the Robot interface is used."""
    conv = demo_conveyor(speed)
    T_part_tool = T_PART_TOOL_TAUGHT[0]
    cfg = TrackingConfig(T_part_tool, X_TRUE, robot.T_flange_tool, robot.dh, robot.joint_limits,
                         dt=robot.capabilities.period_s)
    ctrl = TrackingController(cfg, robot.get_joints())
    camera = DelayedCamera(X_TRUE, rng=np.random.default_rng(1))
    history = PoseHistory(horizon=1.0)
    err = []

    def policy(t, q):
        T_base_tool = robot.get_tcp_pose()
        history.add(t, T_base_tool @ robot.T_flange_tool.inv())
        err.append(np.linalg.norm(T_base_tool.t - (conv.T_base_part(t) @ T_part_tool).t))
        return ctrl.step(t, camera.poll(t, conv, history.at, history)).q
    return policy, ctrl, conv, err


TRAVEL_M = 0.2 * 3.0  # the step-7 demo: 0.2 m/s belt, followed for 3 s


# Not run on URSim (emulated at ~0.67x real time, 3 s of tracking): the step-7 numbers are mocks + sim.
@pytest.mark.parametrize("name", [n for n in ADAPTERS if SPECS[n][2] != "ursim"])
def test_step7_tracking_runs_unchanged_where_the_route_allows_it(name):
    r = make(name, T_FLANGE_TOOL)
    route = select_route(r.capabilities, "tracking", travel_m=TRAVEL_M)  # Python loop budget
    if not route.ok:  # refused BEFORE moving, with a reason: static-only, corrections only, or too fast
        assert route.reason
        return
    conv = demo_conveyor(0.2)
    r.move_joints(ik_closest(conv.T_base_part(0.0) @ T_PART_TOOL_TAUGHT[0], Q_HOME, r.dh,
                             T_flange_tool=T_FLANGE_TOOL))
    policy, ctrl, _, err = tracking_policy(r)
    rep = r.stream(policy, int(3.0 / r.capabilities.period_s))
    assert not rep.stopped and ctrl.status == "tracking", rep.reason
    steady = np.array(err[int(2.0 / r.capabilities.period_s):])
    assert steady.mean() < 1.0e-3 and steady.max() < 2.5e-3


# --- one entry point, routes decided by capabilities -----------------------------------------

@pytest.mark.parametrize("brand", [b for b in BRANDS if b != "sim"])
def test_every_brand_has_a_static_and_a_stream_adapter(brand):
    for mode in ("static", "stream"):
        assert (brand, mode) in FACTORY_ADAPTERS
        assert make_robot(brand, mode).capabilities.moving_line


def test_make_robot_refuses_unknown_names():
    with pytest.raises(ValueError, match="unknown brand"):
        make_robot("staubli")
    with pytest.raises(ValueError, match="mode"):
        make_robot("abb", "fast")
    with pytest.raises(ValueError, match="UR only"):
        make_robot("abb", backend="ursim")


def test_ur_falls_back_to_the_mock_when_ursim_is_down():
    if ursim_reachable():
        pytest.skip("URSim is running")
    with pytest.warns(UserWarning, match="UR-like mock"):
        r = make_robot("ur", backend="ursim")
    assert r.capabilities.brand.startswith("UR-like mock")
    with pytest.warns(UserWarning) as w:  # URSim-only kwargs must not crash the fallback
        r = make_robot("ur", backend="ursim", host="10.0.0.2", v=0.5)
    msgs = [str(x.message) for x in w]
    assert any("UR-like mock" in m for m in msgs) and any("ignored" in m for m in msgs)
    assert r.capabilities.brand.startswith("UR-like mock")


@pytest.mark.parametrize("name", [n for n in ADAPTERS if SPECS[n][2] != "ursim"])
def test_select_route_reads_capabilities_only(name):
    caps = make(name).capabilities
    assert select_route(caps, "static").ok
    budget = PYTHON_LOOP_BUDGET_S
    far, near = select_route(caps, "tracking", travel_m=TRAVEL_M), select_route(caps, "tracking", travel_m=0.003)
    if not caps.streaming:
        assert not far.ok and not near.ok and "static-only" in far.reason and "streaming interface" in far.reason
    elif caps.period_s < LOOP_BUDGET_MARGIN * budget:
        assert not far.ok and not near.ok and "loop budget" in far.reason
        assert select_route(caps, "tracking", travel_m=0.003, loop_period_min_s=CPP_LOOP_BUDGET_S).ok
    elif caps.max_correction_m is not None and caps.max_correction_m < TRAVEL_M:
        assert not far.ok and "absolute targets" in far.reason and "configured" in far.reason and near.ok
    else:
        assert far.ok and near.ok and f"{1e3 * caps.period_s:g} ms" in far.route
    if far.ok:
        assert ("not a validated moving-line route" in far.warning) == (caps.moving_line_status not in ("documented", "simulation"))
        assert ("risk assessment" in far.warning) == (caps.correction_profile == "engineered")


def test_select_route_needs_the_travel_for_tracking():
    caps = make_robot("kuka", "stream").capabilities
    with pytest.raises(ValueError, match="travel_m"):
        select_route(caps, "tracking")
    with pytest.raises(ValueError, match="travel_m"):
        select_route(caps, "tracking", travel_m=-0.1)
    # The tighter per-axis clamp (5 mm) decides, not the 6 mm total.
    assert not select_route(caps, "tracking", travel_m=0.0055).ok
    assert select_route(caps, "tracking", travel_m=0.0045).ok


def test_rsi_default_profile_refuses_the_moving_line():
    caps = make_robot("kuka", "stream", limits="default").capabilities
    assert caps.correction_profile == "default" and caps.max_correction_m == pytest.approx(0.005)
    r = select_route(caps, "tracking", travel_m=TRAVEL_M)
    assert not r.ok and "±5 mm" in r.reason and "600 mm" in r.reason and "configured default limits" in r.reason


def test_rsi_engineered_profile_allows_it_with_a_warning():
    caps = make_robot("kuka", "stream", limits="engineered").capabilities
    assert caps.correction_profile == "engineered" and caps.max_correction_m >= TRAVEL_M
    r = select_route(caps, "tracking", travel_m=TRAVEL_M)
    assert r.ok and "risk assessment" in r.warning and "safety layer stays active" in r.warning
    assert "K2-ABS" in r.warning and "not validated" in r.warning and "K2-WIDE" in r.warning
    assert "goal-jump" in r.warning and "candidate [A]" in r.warning
    with pytest.raises(ValueError, match="limits"):
        make_robot("kuka", "stream", limits="unlimited")


def test_comau_open_controller_needs_a_faster_loop_than_python():
    caps = make_robot("comau", "stream").capabilities
    r = select_route(caps, "tracking", travel_m=TRAVEL_M)
    assert not r.ok and "0.4 ms cycle is shorter than 1.5 x our loop budget" in r.reason and "C++" in r.reason
    assert select_route(caps, "tracking", travel_m=TRAVEL_M, loop_period_min_s=CPP_LOOP_BUDGET_S).ok


def test_route_refusal_reads_like_the_spec():
    r = select_route(make_robot("kuka", "static").capabilities, "tracking", travel_m=TRAVEL_M)
    assert r.reason.startswith("KUKA-EKI-like mock static-only (EKI")
    assert r.reason.endswith("moving-line tracking needs a streaming interface")


def test_guidance_code_never_branches_on_the_brand():
    """Steps 4 and 7 read capabilities; brand names live only in robots/ and core/brand_formats.py."""
    pattern = re.compile(r"\b(fanuc|abb|kuka|yaskawa|comau|motoman)\b", re.IGNORECASE)
    root = Path(__file__).resolve().parents[1]
    offenders = [str(p.relative_to(root)) for d in ("control", "planning", "trajectories", "calib")
                 for p in (root / d).rglob("*.py") if pattern.search(p.read_text())]
    assert offenders == []


# =============================================================================================
# Protocol pins: brand-specific wire details (not part of the shared contract)
# =============================================================================================

@pytest.mark.parametrize("corr_si, rkorr", [
    (([0.001, -0.002, 0.003], [0, 0, np.radians(2)]), [1, -2, 3, 2, 0, 0]),  # A = about z
    (([0.0, 0.0, 0.0], [np.radians(2), 0, 0]), [0, 0, 0, 0, 0, 2]),          # C = about x
    (([0.0, 0.0, 0.0], [0, np.radians(-3), 0]), [0, 0, 0, 0, -3, 0]),        # B = about y
])
@pytest.mark.wallclock
def test_kuka_rsi_reply_is_mm_and_abc_in_the_right_order(corr_si, rkorr):
    r = KUKARSILikeRobot(measurement_joints())
    T0 = r.get_tcp_pose()
    (dt, rv) = corr_si
    T = Pose(rotvec_to_matrix(rv) @ T0.R, T0.t + dt, "base", "tool")
    # Ramp in over 10 cycles: 2 deg in ONE 4 ms cycle is above the joint speed limit (stop).
    s = lambda t: min(t / 0.040, 1.0)
    rep = r.stream(lambda t, q: Pose(rotvec_to_matrix(s(t) * np.array(rv)) @ T0.R, T0.t + s(t) * np.array(dt),
                                     "base", "tool"), 15)
    assert not rep.stopped, rep.reason
    np.testing.assert_allclose(r.controller.last_reply["RKorr"], rkorr, atol=1e-9)
    assert_pose_close(r.get_tcp_pose(), T, 1e-9)


def test_kuka_state_decodes_mm_to_m():
    r = KUKARSILikeRobot(measurement_joints())
    np.testing.assert_allclose(r.get_tcp_pose().t, r.controller.read_pos()[:3] * 1e-3, atol=1e-12)
    np.testing.assert_allclose(r.get_joints(), np.radians(r.controller.read_axes()), atol=1e-15)


def test_abb_message_is_asynchronous_and_robot_keeps_last_target():
    r = ABBLikeRobot(measurement_joints())
    T_a = r.fk_tool(r.get_joints() + DELTA)
    r.move_pose(T_a, wait=False)
    assert r.status == "moving" and r.controller.moving  # returned before the robot moved
    r.controller.tick(500)                                # the robot's own clock
    assert_pose_close(r.get_tcp_pose(), T_a, 1e-9)
    assert r.status == "idle"
    r.controller.tick(1000)                               # no new message: keep the last target
    assert_pose_close(r.get_tcp_pose(), T_a, 1e-9)
    # A corrupt message (quaternion norm 2) is rejected; the robot keeps the last target.
    r.controller.send({"type": "robtarget", "pose": [400, 0, 400, 2, 0, 0, 0]})
    r.controller.tick(100)
    assert "norm" in r.controller.rejected[-1]
    assert_pose_close(r.get_tcp_pose(), T_a, 1e-9)
    assert r.status != "stopped"


@pytest.mark.wallclock
def test_rsi_too_many_late_replies_stop_the_robot_with_a_reason():
    r = KUKARSILikeRobot(measurement_joints(), max_late=3)

    def slow(t, q):
        if t >= 0.020 - 1e-9:
            time.sleep(0.005)
        return q
    rep = r.stream(slow, 50)
    assert rep.stopped and rep.late == 4 and "late replies" in rep.reason
    # 5 on time + 3 late (tolerated: the robot ran them with the previous correction), the 4th stops.
    assert rep.cycles == 8
    with pytest.raises(RobotStopped, match="late"):
        r.stream(hold, 5)
    r.reset()
    assert not r.stream(hold, 5).stopped


@pytest.mark.wallclock
def test_rsi_total_correction_beyond_6mm_stops():
    r = KUKARSILikeRobot(measurement_joints())
    T0 = r.get_tcp_pose()
    rep = r.stream(lambda t, q: Pose(T0.R, T0.t + [0.005, 0.005, 0], "base", "tool"), 10)  # 7.07 mm
    assert rep.stopped and "6 mm" in rep.reason and rep.cycles == 0
    assert_pose_close(r.get_tcp_pose(), T0, 1e-12)


def test_rsi_capabilities_carry_the_limits():
    caps = KUKARSILikeRobot(measurement_joints(), max_late=7).capabilities
    assert caps.max_correction_m == pytest.approx(0.005) and caps.max_correction_rad == pytest.approx(np.radians(5))
    assert caps.max_total_correction_m == pytest.approx(0.006) and caps.max_consecutive_misses == 7


def test_rsi_correction_is_a_split_correction_not_a_pose():
    dt, rv = np.array([0.001, -0.002, 0.003]), np.radians([0.0, 0.0, 2.0])
    v = to_kuka_correction(dt, rotvec_to_matrix(rv))
    np.testing.assert_allclose(v, [1, -2, 3, 2, 0, 0], atol=1e-12)
    dt2, dR2 = from_kuka_correction(v)
    np.testing.assert_allclose(dt2, dt, atol=1e-15)
    np.testing.assert_allclose(dR2, rotvec_to_matrix(rv), atol=1e-15)
    # Applied to a nominal pose away from the base origin, the split correction moves the
    # TCP by exactly dt; a T_base_base product would also swing it about the base origin.
    T_nom = Pose(np.eye(3), [0.5, 0.2, 0.3], "base", "flange")
    split_t = T_nom.t + dt2
    D = Pose(dR2, dt2, "base", "base")
    assert np.linalg.norm((D @ T_nom).t - split_t) > 0.01  # 2 deg x 0.54 m ≈ 19 mm off


@pytest.mark.wallclock
def test_fanuc_underrun_stops_smoothly_not_dead():
    """Stream Motion: a late target underruns the queue; the robot ramps its last speed down to zero."""
    r = FANUCStreamMotionRobot(measurement_joints())
    v = np.array([0.02, 0, 0, 0, 0, 0])  # rad per 8 ms cycle (2.5 rad/s, under pi rad/s)

    def policy(t, q):
        k = int(round(t / 0.008))
        if k == 10:
            time.sleep(0.010)  # > 8 ms: underrun
        return measurement_joints() + v * min(k, 10)
    rep = r.stream(policy, 30)
    assert rep.stopped and "underrun" in rep.reason and rep.cycles == 10
    speeds = np.abs(np.diff(np.array(r.controller.q_log)[:, 0]))  # deg per cycle
    tail = speeds[-r.controller.DECEL_CYCLES - 1:]
    assert tail[0] == pytest.approx(np.degrees(0.02), rel=1e-9)  # was moving at full speed
    assert np.all(np.diff(tail) < 0) and tail[-1] == pytest.approx(0.0, abs=1e-12)  # ramps down, no jump


@pytest.mark.wallclock
def test_fanuc_stream_format_is_fixed_per_session():
    r = FANUCStreamMotionRobot(measurement_joints(), data_style="joint")
    c = r.controller
    log = c.run_stream(lambda msg: {"seq": msg["seq"], "data_style": "cartesian", "data": msg["xyzwpr"]}, 5)
    assert "fixed per session" in log["stop"] and log["cycles"] == 0
    with pytest.raises(ValueError):
        FANUCStreamMotionRobot(measurement_joints(), data_style="spline")


@pytest.mark.wallclock
def test_yaskawa_dropped_increment_is_re_requested():
    """A dropped (late) increment is not lost: the next one is computed from the command pose."""
    r = YaskawaIncrementRobot(measurement_joints())
    T0 = r.get_tcp_pose()
    T1 = Pose(T0.R, T0.t + [0.0003, -0.0002, 0.0001], "base", "tool")

    def policy(t, q):
        if int(round(t / 0.004)) == 0:
            time.sleep(0.006)  # the first (only non-zero) increment is late: dropped
        return T1
    rep = r.stream(policy, 5)
    assert rep.late >= 1 and not rep.stopped
    assert_pose_close(r.get_tcp_pose(), T1, 1e-9)
    np.testing.assert_allclose(r.controller.last_reply["incr"], 0, atol=1e-9)  # nothing left to do


@pytest.mark.wallclock
@pytest.mark.parametrize("increment_from", ["command", "feedback"])
def test_yaskawa_increments_from_command_pose_do_not_overshoot_with_servo_lag(increment_from):
    """Feedback lags the command by 3 cycles. From cmd_pos: the command lands on the target once.
    From the feedback pose (wrong): the lag is re-asked every cycle -> overshoot, oscillation, stop."""
    r = YaskawaIncrementRobot(measurement_joints(), increment_from=increment_from, feedback_lag_cycles=3)
    T0 = r.get_tcp_pose()
    T1 = Pose(T0.R, T0.t + [0.001, 0, 0], "base", "tool")  # 1 mm step
    rep = r.stream(lambda t, q: T1, 60)
    x = (np.array(r.controller.cmd_log) - r.controller.cmd_log[0])[:, 0]  # command flange x (m)
    if increment_from == "command":
        assert not rep.stopped, rep.reason
        assert x.max() <= 0.001 + 1e-12            # never past the target
        assert_pose_close(r.get_tcp_pose(), T1, 1e-9)  # feedback arrives 3 cycles later
    else:
        assert x.max() > 0.003                     # the command ran 3x past the 1 mm target
        assert rep.stopped and "speed limit" in rep.reason  # oscillation grew into a stop


# --- URSim only: the robot's watchdog ---------------------------------------------------------

@pytest.mark.wallclock
def test_ursim_watchdog_stops_the_program_when_we_go_silent():
    if not ursim_reachable():
        pytest.skip(URSIM_SKIP)
    r = make("ursim")
    try:
        def silent(t, q):
            if 0.1 <= t < 0.1 + 0.0021:
                time.sleep(0.4)  # 400 ms without input: the 20 Hz RTDE watchdog must fire
            return q
        rep = r.stream(silent, 2000)
        assert rep.stopped and "watchdog" in rep.reason
        r.reset(unlock_protective_stop=True)  # test only: on a cell this is an operator action
        r.move_joints(measurement_joints(r.dh))  # the robot is usable again
    finally:
        r.close()


def test_ursim_pose_ignores_the_controller_tcp():
    """The installation TCP (URSim default: 400 mm) must not leak into T_base_tool: TCP applied once."""
    if not ursim_reachable():
        pytest.skip(URSIM_SKIP)
    from robots.ursim_rtde import send_script
    r = make("ursim")
    try:
        # Rotated AND translated offset: pins the composition order (T_base_ctcp @ T_flange_ctcp^-1).
        offset = [0.05, -0.02, 0.4, 0.3, -0.2, 0.5]
        send_script("def set_tcp_400():\n  set_tcp(p[%s])\n  sleep(0.2)\nend\n" % ", ".join(map(str, offset)))
        r._wait_program(True, 3.0)
        r._wait_program(False, 10.0)
        np.testing.assert_allclose(r.state()["tcp_offset"], offset, atol=1e-9)
        assert_pose_close(r.get_tcp_pose(), r.fk_tool(r.get_joints()), 1e-8)
    finally:
        r.move_joints(measurement_joints(r.dh))  # its script sets the controller TCP back to 0
        r.close()
