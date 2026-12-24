"""Step 7a: conveyor ground truth, robot pose history, delayed camera, capture-time pose."""

import numpy as np
import pytest

from control.tracking import PoseHistory
from core.transforms import Pose, pose_error, rotvec_to_matrix
from core.ur5e import fk
from sim.cell import Q_HOME, X_TRUE
from sim.conveyor import Conveyor, DelayedCamera, demo_conveyor
from sim.scene import MENAGERIE_UR5E_DH as DH

DT = 0.008


def test_conveyor_moves_at_constant_speed_along_its_x():
    conv = demo_conveyor(0.25)
    p0, p1 = conv.T_base_part(0.0), conv.T_base_part(2.0)
    np.testing.assert_allclose(p1.t - p0.t, [0.0, 0.5, 0.0], atol=1e-12)  # belt x = base +y
    np.testing.assert_allclose(p1.R, p0.R, atol=1e-12)                      # no rotation on a belt
    np.testing.assert_allclose(conv.velocity_base, [0.0, 0.25, 0.0], atol=1e-12)
    assert (p0.parent, p0.child) == ("base", "part")


def test_conveyor_rejects_wrong_frames():
    conv = demo_conveyor()
    with pytest.raises(ValueError):
        Conveyor(conv.T_base_conveyor.inv(), 0.1, conv.T_conveyor_part0)
    with pytest.raises(ValueError):
        Conveyor(conv.T_base_conveyor, 0.1, conv.T_conveyor_part0.inv())


def _pose(rv, t):
    return Pose(rotvec_to_matrix(rv), t, "base", "flange")


def test_pose_history_interpolates_lerp_and_slerp():
    h = PoseHistory(horizon=1.0)
    h.add(0.0, _pose([0, 0, 0.0], [0, 0, 0]))
    h.add(0.1, _pose([0, 0, 0.2], [0.1, 0, 0]))
    mid = h.at(0.025)
    np.testing.assert_allclose(mid.t, [0.025, 0, 0], atol=1e-12)
    np.testing.assert_allclose(mid.R, rotvec_to_matrix([0, 0, 0.05]), atol=1e-12)
    np.testing.assert_allclose(h.at(0.1).t, [0.1, 0, 0])  # exact sample, last one
    assert h.latest() is h._T[-1]


def test_pose_history_refuses_out_of_window_and_unordered():
    h = PoseHistory(horizon=0.05)
    for k in range(20):
        h.add(k * DT, _pose([0, 0, 0], [k, 0, 0]))
    assert h._t[-1] - h._t[0] <= 0.05  # trimmed to the horizon
    with pytest.raises(ValueError, match="outside"):
        h.at(0.0)                 # older than the buffer: a timing bug, not "use the oldest"
    with pytest.raises(ValueError, match="wait for the next sample"):
        h.at(1.0)                 # newer than the robot stream: wait, never extrapolate
    assert not h.covers(1.0) and h.covers(h._t[-1])
    with pytest.raises(ValueError, match="increase"):
        h.add(0.0, _pose([0, 0, 0], [0, 0, 0]))
    with pytest.raises(ValueError, match="T_base_flange"):
        h.add(1.0, Pose(np.eye(3), np.zeros(3), "flange", "base"))


class MovingRobot:
    """The robot turns joint 1 at w rad/s: exact flange pose at any t, plus a 125 Hz history."""

    def __init__(self, w=0.5):
        self.w, self.h = w, PoseHistory(1.0)

    def q(self, t):
        return Q_HOME + np.array([self.w * t, 0, 0, 0, 0, 0])

    def flange(self, t):
        return fk(self.q(t), DH)


def _run_camera(cam, conv, robot, t_end):
    out = []
    for k in range(int(round(t_end / DT)) + 1):
        t = k * DT
        robot.h.add(t, robot.flange(t))
        out += [(t, m) for m in cam.poll(t, conv, robot.flange, robot.h)]
    return out


def _part_under_camera(robot, t=0.0):
    """A part 0.4 m along the camera axis at time t (so the camera can see it)."""
    T_base_camera = robot.flange(t) @ X_TRUE
    return Pose(T_base_camera.R, T_base_camera.apply([0.0, 0.0, 0.4]), "base", "part")


def test_camera_delivers_after_latency_with_capture_stamp():
    robot = MovingRobot(w=0.0)
    T_base_part = _part_under_camera(robot)
    conv = Conveyor(Pose(np.eye(3), np.zeros(3), "base", "conveyor"), 0.0,
                    Pose(T_base_part.R, T_base_part.t, "conveyor", "part"))
    cam = DelayedCamera(X_TRUE, period=0.05, phase=0.003, latency=0.08, drop=frozenset({2}))
    got = _run_camera(cam, conv, robot, 0.5)
    t_caps = [m.t_capture for _, m in got]
    expected = [0.003 + 0.05 * k for k in range(9) if k != 2 and 0.003 + 0.05 * k + 0.08 <= 0.5]
    np.testing.assert_allclose(t_caps, expected)   # captures off the 8 ms grid, index 2 dropped
    for t_poll, m in got:
        assert m.t_arrival == pytest.approx(m.t_capture + 0.08)
        assert m.t_arrival <= t_poll < m.t_arrival + DT  # delivered at the first tick after arrival
        assert (m.T_camera_part.parent, m.T_camera_part.child) == ("camera", "part")


def test_same_seed_same_measurements():
    robot = MovingRobot(w=0.0)
    T = _part_under_camera(robot)
    conv = Conveyor(Pose(np.eye(3), np.zeros(3), "base", "conveyor"), 0.0, Pose(T.R, T.t, "conveyor", "part"))
    a = _run_camera(DelayedCamera(X_TRUE, rng=np.random.default_rng(3)), conv, MovingRobot(0.0), 0.3)
    b = _run_camera(DelayedCamera(X_TRUE, rng=np.random.default_rng(3)), conv, MovingRobot(0.0), 0.3)
    c = _run_camera(DelayedCamera(X_TRUE, rng=np.random.default_rng(4)), conv, MovingRobot(0.0), 0.3)
    assert all(np.array_equal(x.T_camera_part.t, y.T_camera_part.t) for (_, x), (_, y) in zip(a, b))
    assert not all(np.array_equal(x.T_camera_part.t, y.T_camera_part.t) for (_, x), (_, y) in zip(a, c))


def test_capture_time_robot_pose_matters_when_the_robot_moves():
    """Static part, robot turning joint 1 at 0.5 rad/s, noise-free camera, 80 ms latency.

    Composing the image with the flange pose AT CAPTURE gives the part back (only
    the 8 ms history interpolation error, sub-mm). Composing it with the flange
    pose at ARRIVAL ("now") is off by about the camera's travel in 80 ms.
    """
    robot = MovingRobot(w=0.5)
    T_true = _part_under_camera(robot, t=0.15)
    conv = Conveyor(Pose(np.eye(3), np.zeros(3), "base", "conveyor"), 0.0,
                    Pose(T_true.R, T_true.t, "conveyor", "part"))
    cam = DelayedCamera(X_TRUE, sigma_trans=0.0, sigma_rot=0.0)
    got = _run_camera(cam, conv, robot, 0.3)
    assert len(got) >= 3
    for t_now, m in got:
        T_capture = m.T_base_flange @ X_TRUE @ m.T_camera_part
        T_naive = robot.h.at(t_now) @ X_TRUE @ m.T_camera_part
        e_capture, _ = pose_error(T_capture, T_true)
        e_naive, _ = pose_error(T_naive, T_true)
        # camera speed: w x lever arm (~0.5 rad/s * ~0.85 m) -> ~0.4 m/s, x 80 ms ~ 34 mm
        v_cam = np.linalg.norm(robot.flange(m.t_capture + 1e-3).t - robot.flange(m.t_capture).t) / 1e-3
        assert e_capture < 0.5e-3
        assert e_naive > 0.5 * v_cam * (t_now - m.t_capture)
        assert e_naive > 20e-3


def test_camera_waits_for_the_robot_stream_to_cover_the_capture_time():
    """Robot samples lag the camera clock (transport delay): images are stamped one robot
    sample later, never with an extrapolated pose."""
    robot = MovingRobot(w=0.5)
    T = _part_under_camera(robot, t=0.1)
    conv = Conveyor(Pose(np.eye(3), np.zeros(3), "base", "conveyor"), 0.0, Pose(T.R, T.t, "conveyor", "part"))
    cam = DelayedCamera(X_TRUE, sigma_trans=0.0, sigma_rot=0.0, latency=0.0, phase=0.003)
    robot.h.add(0.0, robot.flange(0.0))
    assert cam.poll(0.004, conv, robot.flange, robot.h) == []     # capture at 3 ms, robot only up to 0 ms
    robot.h.add(DT, robot.flange(DT))
    (m,) = cam.poll(0.009, conv, robot.flange, robot.h)           # now covered: stamped by interpolation
    assert m.t_capture == pytest.approx(0.003)
    assert pose_error(m.T_base_flange, robot.flange(0.003))[0] < 1e-4
