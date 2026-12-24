"""Tests for sim/scene.py: our FK must agree with MuJoCo's flange (2d)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from core.transforms import Pose, pose_error, rotvec_to_matrix  # noqa: E402
from core.ur5e import UR5E_DH, fk, ik_closest  # noqa: E402
from sim.scene import MENAGERIE_UR5E_DH, UR5eScene  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return UR5eScene()


def _offscreen_gl_available() -> bool:
    """Offscreen rendering needs an OpenGL context (headless Linux: MUJOCO_GL=egl or osmesa)."""
    try:
        with mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), height=8, width=8):
            return True
    except Exception:  # no display / no EGL / no OSMesa
        return False


needs_gl = pytest.mark.skipif(not _offscreen_gl_available(),
                              reason="no OpenGL context for offscreen rendering (headless: set MUJOCO_GL=egl)")


def test_dh_base_is_mujoco_world_and_base_link_is_turned_180(scene):
    T = scene.T_world_base()
    assert (T.parent, T.child) == ("world", "base")
    np.testing.assert_allclose(T.as_matrix(), np.eye(4), atol=1e-12)
    # The MuJoCo body "base" (ROS base_link) is Rz(180°) from the DH base.
    bid = scene.model.body("base").id
    np.testing.assert_allclose(scene.data.xmat[bid].reshape(3, 3),
                               rotvec_to_matrix([0, 0, np.pi]), atol=1e-12)


def test_fk_matches_mujoco_flange_over_random_configurations(scene):
    rng = np.random.default_rng(3)
    worst_t = worst_r = 0.0
    for _ in range(500):
        q = rng.uniform(-2 * np.pi, 2 * np.pi, 6)
        scene.set_joints(q)
        dt, dr = pose_error(fk(q, MENAGERIE_UR5E_DH), scene.T_base_flange())
        worst_t, worst_r = max(worst_t, dt), max(worst_r, dr)
    assert worst_t < 1e-6 and worst_r < 1e-6


def test_official_dh_differs_from_menagerie_model_by_millimetres(scene):
    """Documents the model-vs-datasheet gap: small, but far above 1e-6."""
    rng = np.random.default_rng(4)
    worst = 0.0
    for _ in range(200):
        q = rng.uniform(-np.pi, np.pi, 6)
        scene.set_joints(q)
        worst = max(worst, pose_error(fk(q, UR5E_DH), scene.T_base_flange())[0])
    assert 1e-4 < worst < 3e-3


def test_ik_target_reached_in_mujoco(scene):
    """Full loop: target pose -> our IK -> MuJoCo joints -> MuJoCo flange == target."""
    q_now = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
    T_target = Pose(np.diag([1.0, -1.0, -1.0]), [0.4, 0.2, 0.3], "base", "flange")
    q = ik_closest(T_target, q_now, dh=MENAGERIE_UR5E_DH)
    scene.set_joints(q)
    dt, dr = pose_error(scene.T_base_flange(), T_target)
    assert dt < 1e-9 and dr < 1e-9


def test_set_joints_round_trip_and_shape_check(scene):
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
    scene.set_joints(q)
    np.testing.assert_array_equal(scene.joints(), q)
    with pytest.raises(ValueError):
        scene.set_joints(np.zeros(5))


@needs_gl
def test_offscreen_render_gives_an_image(scene):
    img = scene.render(width=96, height=64)
    assert img.shape == (64, 96, 3) and img.dtype == np.uint8
    assert img.std() > 5  # not a blank frame


def test_menagerie_joint_limits_match_the_xml(scene):
    """The single source of the sim limits must equal the model (elbow ±π)."""
    from sim.scene import MENAGERIE_JOINT_LIMITS
    jnt = [scene.model.joint(n).id for n in ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]]
    np.testing.assert_allclose(scene.model.jnt_range[jnt], MENAGERIE_JOINT_LIMITS, atol=1e-4)
    assert scene.joint_limits is MENAGERIE_JOINT_LIMITS and scene.dh is MENAGERIE_UR5E_DH


@needs_gl
def test_render_draws_markers(scene):
    scene.set_joints(np.zeros(6))
    plain = scene.render(160, 120, show_frames=False)
    marked = scene.render(160, 120, show_frames=False,
                          markers=[{"type": "sphere", "size": [0.2, 0, 0], "pos": [0.0, 0.0, 0.4],
                                    "rgba": [1, 0, 0, 1]}])
    assert plain.shape == marked.shape and np.abs(marked.astype(int) - plain).sum() > 0
