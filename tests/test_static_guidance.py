"""Tests for control/static_guidance.py (step 4): correct a taught path for a moved part."""

import numpy as np
import pytest

from control.static_guidance import (T_FLANGE_TOOL_NONE, TaughtPath, correct_path, correct_waypoints,
                                     measure_part_pose, offset_in_base, teach_path)
from core.transforms import Pose, pose_error, rotvec_to_matrix
from core.ur5e import fk
from sim.camera import SimCamera
from sim.cell import (T_BASE_PARTREF, T_FLANGE_TOOL, T_PART_TOOL_TAUGHT, WAYPOINT_NAMES, X_TRUE,
                      measurement_joints, random_part_pose, taught_waypoints_in_base)
from sim.scene import MENAGERIE_JOINT_LIMITS as LIM
from sim.scene import MENAGERIE_UR5E_DH as DHM

TAUGHT = teach_path(T_BASE_PARTREF, taught_waypoints_in_base(), WAYPOINT_NAMES)
Q_MEAS = measurement_joints(DHM)
KW = dict(dh=DHM, joint_limits=LIM, T_flange_tool=T_FLANGE_TOOL)


def moved(dx=0.0, dy=0.0, yaw=0.0) -> Pose:
    """The reference part moved by (dx, dy) and turned by yaw, in the part's own frame."""
    return T_BASE_PARTREF @ Pose(rotvec_to_matrix([0, 0, yaw]), [dx, dy, 0], "part", "part")


def assert_pose_close(A: Pose, B: Pose, tol=1e-12):
    dt, dr = pose_error(A, B)
    assert dt < tol and dr < tol, (dt, dr)


# --- teach / correct: pure geometry ----------------------------------------------

def test_teach_stores_waypoints_in_part_frame_and_reference_reproduces_taught_path():
    for T_pt, T_ref in zip(TAUGHT.T_part_tool, T_PART_TOOL_TAUGHT):
        assert (T_pt.parent, T_pt.child) == ("part", "tool")
        assert_pose_close(T_pt, T_ref)
    for T_c, T_b in zip(correct_waypoints(T_BASE_PARTREF, TAUGHT), taught_waypoints_in_base()):
        assert_pose_close(T_c, T_b)


def test_pure_shift_moves_every_waypoint_by_the_same_vector_and_keeps_orientation():
    shift = np.array([0.03, -0.02, 0.0])
    T_part = Pose(T_BASE_PARTREF.R, T_BASE_PARTREF.t + shift, "base", "part")
    for T_c, T_b in zip(correct_waypoints(T_part, TAUGHT), taught_waypoints_in_base()):
        np.testing.assert_allclose(T_c.t - T_b.t, shift, atol=1e-12)
        np.testing.assert_allclose(T_c.R, T_b.R, atol=1e-12)


def test_rotation_turns_waypoints_about_the_part_not_the_base_origin():
    """The part origin is a fixed point of a pure part yaw: a waypoint on it does not move."""
    T_part = moved(yaw=np.radians(10))
    on_origin = TaughtPath(T_BASE_PARTREF, (Pose(np.eye(3), np.zeros(3), "part", "tool"),))
    np.testing.assert_allclose(correct_waypoints(T_part, on_origin)[0].t, T_BASE_PARTREF.t, atol=1e-12)


def test_offset_form_equals_part_frame_form_for_random_poses():
    rng = np.random.default_rng(0)
    for _ in range(50):
        T_part = random_part_pose(rng, xy=0.2, yaw=np.pi, tilt=0.3)
        D = offset_in_base(T_part, T_BASE_PARTREF)
        assert (D.parent, D.child) == ("base", "base")
        for T_c, T_b in zip(correct_waypoints(T_part, TAUGHT), taught_waypoints_in_base()):
            assert_pose_close(D @ T_b, T_c, tol=1e-12)


def test_offset_applied_in_the_wrong_frame_is_refused_or_wrong():
    """The classic bug: the correction applied on the wrong side / in the wrong frame."""
    T_part = moved(0.02, 0.01, np.radians(10))
    D_base = offset_in_base(T_part, T_BASE_PARTREF)
    T_b = taught_waypoints_in_base()[1]
    # 1) Right-multiplying the base offset (as if it were a tool-frame move): frame check refuses.
    with pytest.raises(ValueError, match="frame mismatch"):
        T_b @ D_base
    # 2) With raw matrices nothing stops you: the same 4x4 on the right gives a wrong target.
    wrong = Pose.from_matrix(T_b.as_matrix() @ D_base.as_matrix(), "base", "tool")
    assert pose_error(wrong, D_base @ T_b)[0] > 0.05
    # 3) The part-frame delta (T_partref_part) applied in BASE, as if it were a base move:
    #    it rotates about the base origin instead of about the part -> centimetres off.
    D_part = (T_BASE_PARTREF.inv() @ T_part).as_matrix()
    wrong = Pose.from_matrix(D_part @ T_b.as_matrix(), "base", "tool")
    assert pose_error(wrong, D_base @ T_b)[0] > 0.05
    # ... and the same delta applied correctly (on the right of the reference) is exact.
    right = Pose.from_matrix(T_BASE_PARTREF.as_matrix() @ D_part, "base", "part") @ TAUGHT.T_part_tool[1]
    assert_pose_close(right, D_base @ T_b)


def test_measure_part_pose_closes_the_chain_and_checks_frames():
    T_part = moved(0.03, -0.02, np.radians(12))
    T_bf = fk(Q_MEAS, DHM)
    cam = SimCamera(X_TRUE, T_part, sigma_trans=0.0, sigma_rot=0.0, target_frame="part")
    T_cp = cam.observe(T_bf)
    assert_pose_close(measure_part_pose(T_bf, X_TRUE, T_cp), T_part, tol=1e-12)
    with pytest.raises(ValueError, match="hand-eye"):
        measure_part_pose(T_bf, X_TRUE.inv(), T_cp)          # T_camera_flange by mistake
    with pytest.raises(ValueError, match="vision"):
        measure_part_pose(T_bf, X_TRUE, T_cp.inv())          # T_part_camera by mistake


def test_taught_path_validates_frames():
    with pytest.raises(ValueError, match="waypoint 0"):
        TaughtPath(T_BASE_PARTREF, (Pose(np.eye(3), np.zeros(3), "base", "tool"),))
    with pytest.raises(ValueError, match="at least one"):
        TaughtPath(T_BASE_PARTREF, ())


# --- correct_path: IK + checks --------------------------------------------------

def test_accepted_path_reaches_every_corrected_waypoint():
    T_part = moved(0.04, -0.03, np.radians(14))
    res = correct_path(T_part, TAUGHT, Q_MEAS, **KW)
    accepted, q_path, reason, transfer = res  # unpacks like the step-10 tuple
    assert accepted and reason == "ok" and q_path.shape == (len(WAYPOINT_NAMES), 6)
    for q, T_target in zip(q_path, correct_waypoints(T_part, TAUGHT)):
        assert_pose_close(fk(q, DHM, T_FLANGE_TOOL), T_target, tol=1e-9)
    assert np.all(q_path >= LIM[:, 0]) and np.all(q_path <= LIM[:, 1])
    assert np.max(np.abs(np.diff(q_path, axis=0))) < np.radians(20)  # chained IK: one branch


def test_all_realistic_placements_are_accepted():
    rng = np.random.default_rng(1)
    for _ in range(30):
        assert correct_path(random_part_pose(rng), TAUGHT, Q_MEAS, **KW).accepted


def test_reject_unreachable_returns_no_partial_path():
    res = correct_path(moved(1.5, 0.0, 0.0), TAUGHT, Q_MEAS, max_offset=None, **KW)
    assert not res.accepted and res.q_path is None
    assert "waypoint 0 (approach): unreachable" in res.reason


def test_reject_on_the_last_waypoint_still_returns_nothing():
    """Only the retract goes out of reach: no partial path even though 5 waypoints were fine."""
    far = Pose(np.eye(3), [0.0, 0.0, 2.0], "part", "tool")
    path = TaughtPath(T_BASE_PARTREF, TAUGHT.T_part_tool[:-1] + (far,), WAYPOINT_NAMES)
    res = correct_path(T_BASE_PARTREF, path, Q_MEAS, **KW)
    assert not res.accepted and res.q_path is None and res.reason.startswith("waypoint 5 (retract): unreachable")


def test_reject_joint_limit():
    lim = LIM.copy()
    lim[2] = [-0.5, 2.0]  # elbow restricted; the closest branch needs ~2.16 rad at the approach
    res = correct_path(T_BASE_PARTREF, TAUGHT, Q_MEAS, dh=DHM, joint_limits=lim, T_flange_tool=T_FLANGE_TOOL)
    assert not res.accepted and res.q_path is None and "joint limit on joint(s) [3]" in res.reason


def test_reject_current_joints_outside_limits():
    q = Q_MEAS.copy()
    q[2] = 3.5  # elbow beyond the model's ±pi
    res = correct_path(T_BASE_PARTREF, TAUGHT, q, **KW)
    assert not res.accepted and "current joints outside limits" in res.reason


def test_reject_wrist_singularity():
    """A waypoint taught exactly at a wrist singularity (theta5 = 0) is refused."""
    q_sing = Q_MEAS.copy()
    q_sing[4] = 0.0
    T_base_tool = fk(q_sing, DHM, T_FLANGE_TOOL)
    path = teach_path(T_BASE_PARTREF, [T_base_tool], ["singular"])
    res = correct_path(T_BASE_PARTREF, path, q_sing, **KW)
    assert not res.accepted and "wrist singularity" in res.reason


def test_reject_joint_jump_between_waypoints():
    """Tool turned 120 deg about its axis between two waypoints: wrist 3 swings 120 deg."""
    T0 = TAUGHT.T_part_tool[1]
    T1 = T0 @ Pose(rotvec_to_matrix([0, 0, np.radians(120)]), np.zeros(3), "tool", "tool")
    path = TaughtPath(T_BASE_PARTREF, (T0, T1))
    res = correct_path(T_BASE_PARTREF, path, Q_MEAS, **KW)
    assert not res.accepted and "waypoint 1 (wp1): joint 6 jumps 120 deg" in res.reason
    # A generous limit accepts the same path.
    assert correct_path(T_BASE_PARTREF, path, Q_MEAS, max_joint_step=np.radians(150), **KW).accepted


def test_kinematics_and_tcp_must_be_given_explicitly():
    with pytest.raises(TypeError):
        correct_path(T_BASE_PARTREF, TAUGHT, Q_MEAS)  # no dh / limits / TCP: no silent default
    with pytest.raises(ValueError, match="measured part pose"):
        correct_path(T_BASE_PARTREF.inv(), TAUGHT, Q_MEAS, **KW)
    with pytest.raises(ValueError, match="TCP"):
        correct_path(T_BASE_PARTREF, TAUGHT, Q_MEAS, dh=DHM, joint_limits=LIM, T_flange_tool=T_FLANGE_TOOL.inv())


def test_flange_as_tool_reaches_flange_targets():
    path = TaughtPath(T_BASE_PARTREF, (TAUGHT.T_part_tool[0] @ Pose(np.eye(3), [0, 0, -0.1], "tool", "tool"),))
    res = correct_path(T_BASE_PARTREF, path, Q_MEAS, dh=DHM, joint_limits=LIM, T_flange_tool=T_FLANGE_TOOL_NONE)
    assert res.accepted
    # Flange-as-tool at (waypoint - 10 cm along tool z) is the same flange pose as the 10 cm TCP at the waypoint.
    q_tcp = correct_path(T_BASE_PARTREF, TAUGHT, Q_MEAS, **KW).q_path[0]
    np.testing.assert_allclose(res.q_path[0], q_tcp, atol=1e-9)


# --- calibration error: where it goes -------------------------------------------

def test_camera_taught_reference_cancels_most_of_a_hand_eye_error():
    """X off by 2 mm / 0.3 deg. With a CAD reference the error lands on the part (~mm);
    with the reference MEASURED by the same camera at the same robot pose, it mostly cancels:
    what is left scales with how far the part moved from the reference (here 3.6 cm, 10 deg)."""
    X_bad = Pose(rotvec_to_matrix([0.0, np.radians(0.3), 0.0]) @ X_TRUE.R, X_TRUE.t + [0.002, 0, 0], "flange", "camera")
    T_bf = fk(Q_MEAS, DHM)

    def measure(T_base_part):
        cam = SimCamera(X_TRUE, T_base_part, sigma_trans=0.0, sigma_rot=0.0, target_frame="part")
        return measure_part_pose(T_bf, X_bad, cam.observe(T_bf))

    T_part = moved(0.03, -0.02, np.radians(10))
    truth = correct_waypoints(T_part, TAUGHT)
    cad = correct_waypoints(measure(T_part), TAUGHT)
    taught_by_camera = teach_path(measure(T_BASE_PARTREF), taught_waypoints_in_base())
    cam_ref = correct_waypoints(measure(T_part), taught_by_camera)
    err_cad = max(pose_error(a, b)[0] for a, b in zip(cad, truth))
    err_cam = max(pose_error(a, b)[0] for a, b in zip(cam_ref, truth))
    assert err_cad > 3e-3 and err_cam < 1e-3 and err_cam < err_cad / 4, (err_cad, err_cam)


def test_transfer_move_is_reported_and_optionally_limited():
    res = correct_path(moved(0.02, 0.0, 0.1), TAUGHT, Q_MEAS, **KW)
    assert res.accepted
    assert res.transfer_step == pytest.approx(np.max(np.abs(res.q_path[0] - Q_MEAS)), abs=1e-12)
    assert np.radians(20) < res.transfer_step < np.radians(60)  # measurement pose -> approach
    tight = correct_path(moved(0.02, 0.0, 0.1), TAUGHT, Q_MEAS, max_transfer_step=np.radians(10), **KW)
    assert not tight.accepted and tight.q_path is None
    assert "waypoint 0 (approach)" in tight.reason and "transfer move from q_current" in tight.reason
    assert tight.transfer_step == pytest.approx(res.transfer_step)


def test_implausible_offset_is_rejected_before_any_kinematics():
    """Reachable but 10 cm / 25 deg away: a wrong detection, not a part to follow."""
    for T_part in (moved(0.10, 0.0, 0.0), moved(0.0, 0.0, np.radians(25))):
        assert correct_path(T_part, TAUGHT, Q_MEAS, max_offset=None, **KW).accepted  # kinematically fine
        res = correct_path(T_part, TAUGHT, Q_MEAS, **KW)
        assert not res.accepted and res.q_path is None and res.reason.startswith("implausible offset")
    # Inside the default tolerance (8 cm / 20 deg): accepted; a tighter clamp rejects it.
    assert correct_path(moved(0.05, 0.05, np.radians(15)), TAUGHT, Q_MEAS, **KW).accepted
    res = correct_path(moved(0.05, 0.05, np.radians(15)), TAUGHT, Q_MEAS, max_offset=(0.03, np.radians(5)), **KW)
    assert not res.accepted and "implausible offset" in res.reason
