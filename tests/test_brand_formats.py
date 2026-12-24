"""Tests for core/brand_formats.py — sub-step 1c (ABB, KUKA, FANUC, UR).

The known-pose table writes ONE physical pose in all four brand formats,
by hand. If any adapter mixes up order, units or convention, its row fails.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.brand_formats import (
    euler_zyx_to_matrix,
    from_abb,
    from_fanuc,
    from_kuka,
    from_ur,
    matrix_to_euler_zyx,
    to_abb,
    to_fanuc,
    to_kuka,
    to_ur,
)
from core.transforms import Pose, quat_multiply, quat_to_matrix

S = np.sqrt(0.5)
PI = np.pi
ATOL = 1e-9


def axis_quat(axis: str, deg: float) -> np.ndarray:
    """Quaternion of a turn about x, y or z, written from the definition."""
    h = np.deg2rad(deg) / 2
    q = np.array([np.cos(h), 0.0, 0.0, 0.0])
    q["xyz".index(axis) + 1] = np.sin(h)
    return q


# Mixed rotation built independently of the Euler code: Rz(30) Ry(20) Rx(10).
Q_MIXED = quat_multiply(quat_multiply(axis_quat("z", 30), axis_quat("y", 20)), axis_quat("x", 10))
RV_MIXED = Rotation.from_quat([*Q_MIXED[1:], Q_MIXED[0]]).as_rotvec()

# name: (ABB [mm, q], KUKA [mm, ABC], FANUC [mm, WPR], UR [m, rotvec])
KNOWN_POSES = {
    "identity": (
        [500, -200, 300, 1, 0, 0, 0],
        [500, -200, 300, 0, 0, 0],
        [500, -200, 300, 0, 0, 0],
        [0.5, -0.2, 0.3, 0, 0, 0],
    ),
    "90 deg about z": (
        [500, -200, 300, S, 0, 0, S],
        [500, -200, 300, 90, 0, 0],
        [500, -200, 300, 0, 0, 90],
        [0.5, -0.2, 0.3, 0, 0, PI / 2],
    ),
    "90 deg about x": (
        [500, -200, 300, S, S, 0, 0],
        [500, -200, 300, 0, 0, 90],
        [500, -200, 300, 90, 0, 0],
        [0.5, -0.2, 0.3, PI / 2, 0, 0],
    ),
    "tool down (180 about y)": (
        [500, -200, 300, 0, 0, 1, 0],
        [500, -200, 300, 180, 0, 180],
        [500, -200, 300, 180, 0, 180],
        [0.5, -0.2, 0.3, 0, PI, 0],
    ),
    "mixed Rz30 Ry20 Rx10": (
        [500, -200, 300, *Q_MIXED],
        [500, -200, 300, 30, 20, 10],
        [500, -200, 300, 10, 20, 30],
        [0.5, -0.2, 0.3, *RV_MIXED],
    ),
}


def assert_same_pose(T1: Pose, T2: Pose, atol=ATOL):
    assert np.allclose(T1.R, T2.R, atol=atol), f"\n{T1.R}\n{T2.R}"
    assert np.allclose(T1.t, T2.t, atol=atol), f"{T1.t} vs {T2.t}"


def angle_diff_deg(a, b):
    """a - b wrapped to (-180, 180]: 180 and -180 are the same angle."""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


# --- known-pose table ---------------------------------------------------------

@pytest.mark.parametrize("name", KNOWN_POSES)
def test_known_pose_all_brands_agree(name):
    abb, kuka, fanuc, ur = KNOWN_POSES[name]
    T = from_abb(abb, "base", "tool")
    assert_same_pose(from_kuka(kuka, "base", "tool"), T)
    assert_same_pose(from_fanuc(fanuc, "base", "tool"), T)
    assert_same_pose(from_ur(ur, "base", "tool"), T)


@pytest.mark.parametrize("name", KNOWN_POSES)
def test_known_pose_export(name):
    abb, kuka, fanuc, ur = KNOWN_POSES[name]
    T = from_abb(abb, "base", "tool")
    assert np.allclose(to_abb(T), abb, atol=ATOL)  # table quats have w >= 0
    assert np.allclose(to_kuka(T)[:3], kuka[:3], atol=ATOL)
    assert np.allclose(angle_diff_deg(to_kuka(T)[3:], kuka[3:]), 0, atol=1e-7)
    assert np.allclose(angle_diff_deg(to_fanuc(T)[3:], fanuc[3:]), 0, atol=1e-7)
    assert np.allclose(to_ur(T), ur, atol=ATOL)


def test_positions_are_converted_to_metres():
    T = from_kuka([1000, 0, 0, 0, 0, 0], "base", "tool")
    assert np.allclose(T.t, [1.0, 0.0, 0.0])
    T = from_ur([1.0, 0, 0, 0, 0, 0], "base", "tool")
    assert np.allclose(T.t, [1.0, 0.0, 0.0])


def test_kuka_and_fanuc_angle_order_differ():
    """Same numbers, different meaning: KUKA [.., 30, 0, 0] is yaw, FANUC is roll."""
    Tk = from_kuka([0, 0, 0, 30, 0, 0], "base", "tool")
    Tf = from_fanuc([0, 0, 0, 30, 0, 0], "base", "tool")
    assert not np.allclose(Tk.R, Tf.R)
    assert np.allclose(Tk.R, quat_to_matrix(axis_quat("z", 30)))
    assert np.allclose(Tf.R, quat_to_matrix(axis_quat("x", 30)))


# --- Euler ZYX core -------------------------------------------------------------

def test_euler_agrees_with_scipy():
    rng = np.random.default_rng(1)
    for yaw, pitch, roll in rng.uniform(-PI, PI, size=(500, 3)) * [1, 0.5, 1]:
        R_ref = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()  # intrinsic Z-Y-X
        assert np.allclose(euler_zyx_to_matrix(yaw, pitch, roll), R_ref, atol=1e-12)


def test_euler_round_trip_recovers_angles():
    rng = np.random.default_rng(2)
    for ang in rng.uniform(-PI, PI, size=(1000, 3)) * [1, 0.49, 1]:
        assert np.allclose(matrix_to_euler_zyx(euler_zyx_to_matrix(*ang)), ang, atol=1e-9)


# --- round trips through every brand ----------------------------------------

BRANDS = {"ABB": (from_abb, to_abb), "KUKA": (from_kuka, to_kuka),
          "FANUC": (from_fanuc, to_fanuc), "UR": (from_ur, to_ur)}


@pytest.mark.parametrize("brand", BRANDS)
def test_brand_round_trip_random(brand):
    from_b, to_b = BRANDS[brand]
    rng = np.random.default_rng(3)
    for _ in range(1000):
        R = Rotation.random(random_state=rng).as_matrix()
        T = Pose(R, rng.uniform(-2, 2, 3), "base", "tool")
        T2 = from_b(to_b(T), "base", "tool")
        assert_same_pose(T2, T, atol=1e-9)


# --- gimbal lock (B / P = ±90°) ---------------------------------------------

@pytest.mark.parametrize("b", [90.0, -90.0])
@pytest.mark.parametrize("a, c", [(0, 0), (30, 0), (0, 30), (40, -25), (170, 120)])
def test_kuka_gimbal_lock(a, b, c):
    T = from_kuka([100, 200, 300, a, b, c], "base", "tool")
    out = to_kuka(T)
    assert np.all(np.isfinite(out))
    assert out[5] == 0.0                       # convention: C = 0 at the lock
    assert abs(angle_diff_deg(out[4], b)) < 1e-9
    # Only A - C (B=+90) or A + C (B=-90) is defined; it must be kept.
    expected_a = a - c if b > 0 else a + c
    assert abs(angle_diff_deg(out[3], expected_a)) < 1e-9
    assert_same_pose(from_kuka(out, "base", "tool"), T)


@pytest.mark.parametrize("p", [90.0, -90.0])
def test_fanuc_gimbal_lock(p):
    T = from_fanuc([0, 0, 0, 20, p, 50], "base", "tool")
    out = to_fanuc(T)
    assert out[3] == 0.0                       # W = 0 at the lock
    assert_same_pose(from_fanuc(out, "base", "tool"), T)


@pytest.mark.parametrize("delta", [1e-3, 1e-6, 1e-8, 1e-10, 1e-12])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_near_gimbal_lock_round_trip(delta, sign):
    """Just off ±90°: angles may jump between equivalent solutions, the matrix must not."""
    T = from_kuka([0, 0, 0, 35, sign * (90.0 - delta), -60], "base", "tool")
    out = to_kuka(T)
    assert np.all(np.isfinite(out))
    assert_same_pose(from_kuka(out, "base", "tool"), T, atol=1e-8)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_near_gimbal_lock_from_quaternions(sign):
    """The real path: a quaternion (ABB / vision) near B = ±90° -> KUKA -> matrix.

    Matrices built from quaternions carry ~1e-16 noise in every entry. With
    separate yaw/roll formulas that noise was amplified by 1/cos(B) (up to 5e-7);
    the consistent extraction keeps the round trip at rounding level.
    """
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(2000):
        delta = 10 ** rng.uniform(-16, -2)          # deg away from the lock
        a, c = rng.uniform(-180, 180, 2)
        q = quat_multiply(quat_multiply(axis_quat("z", a), axis_quat("y", sign * (90 - delta))),
                          axis_quat("x", c))
        T = from_abb([0, 0, 0, *q], "base", "tool")
        err = np.abs(from_kuka(to_kuka(T), "base", "tool").R - T.R).max()
        worst = max(worst, err)
    assert worst < 1e-13, worst


def test_exact_lock_from_quaternion_gives_c_zero():
    q = quat_multiply(quat_multiply(axis_quat("z", 40), axis_quat("y", 90)), axis_quat("x", -25))
    out = to_kuka(from_abb([0, 0, 0, *q], "base", "tool"))
    assert out[5] == 0.0 and abs(angle_diff_deg(out[3], 65)) < 1e-9


# --- input validation -----------------------------------------------------------

@pytest.mark.parametrize("from_b, bad", [
    (from_abb, [0, 0, 0, 1, 0, 0]),             # 6 values, ABB needs 7
    (from_kuka, [0, 0, 0, 0, 0, 0, 0]),         # 7 values
    (from_fanuc, [0, 0, 0, np.nan, 0, 0]),
    (from_ur, [0, 0, np.inf, 0, 0, 0]),
    (from_abb, [0, 0, 0, 0, 0, 0, 0]),          # zero quaternion
    (from_abb, [0, 0, 0, 0.5, 0, 0, 0]),        # norm 0.5: typo / wrong field
    (from_abb, [0, 0, 0, 0.7071, 0, 0, 0.6]),   # half-edited value
])
def test_rejects_bad_input(from_b, bad):
    with pytest.raises(ValueError):
        from_b(bad, "base", "tool")


def test_abb_quaternion_is_renormalized():
    """ABB displays quaternions rounded to ~6 decimals: must still be accepted."""
    T = from_abb([0, 0, 0, 0.707107, 0, 0, 0.707107], "base", "tool")
    assert np.allclose(T.R, quat_to_matrix(axis_quat("z", 90)), atol=1e-6)


# =============================================================================
# Step 9b: Yaskawa and COMAU columns of the known-pose table (same physical poses).
# =============================================================================
from core.brand_formats import (  # noqa: E402
    euler_zyz_to_matrix,
    from_comau,
    from_yaskawa,
    from_yaskawa_increment,
    matrix_to_euler_zyz,
    to_comau,
    to_yaskawa,
    to_yaskawa_increment,
)

# COMAU e1 e2 e3 of the mixed pose, from SciPy's intrinsic "ZYZ" (independent of our code).
ZYZ_MIXED = Rotation.from_quat([*Q_MIXED[1:], Q_MIXED[0]]).as_euler("ZYZ", degrees=True)

# name: (YASKAWA [mm, Rx Ry Rz deg], COMAU [mm, e1 e2 e3 deg] -- COMAU is ASSUMED Z-Y-Z [A])
KNOWN_POSES_9B = {
    "identity": ([500, -200, 300, 0, 0, 0], [500, -200, 300, 0, 0, 0]),
    "90 deg about z": ([500, -200, 300, 0, 0, 90], [500, -200, 300, 90, 0, 0]),       # e2 = 0: lock, e3 = 0
    # Rx(90) = Rz(-90) Ry(90) Rz(90): the y axis turned by -90 about z IS the x axis.
    "90 deg about x": ([500, -200, 300, 90, 0, 0], [500, -200, 300, -90, 90, 90]),
    "tool down (180 about y)": ([500, -200, 300, 180, 0, 180], [500, -200, 300, 0, 180, 0]),  # e2 = 180: lock
    "mixed Rz30 Ry20 Rx10": ([500, -200, 300, 10, 20, 30], [500, -200, 300, *ZYZ_MIXED]),
}
BRANDS_9B = {"yaskawa": (from_yaskawa, to_yaskawa), "comau": (from_comau, to_comau)}


@pytest.mark.parametrize("name", KNOWN_POSES_9B)
def test_known_pose_yaskawa_and_comau_agree_with_abb(name):
    T = from_abb(KNOWN_POSES[name][0], "base", "tool")
    yaskawa, comau = KNOWN_POSES_9B[name]
    assert_same_pose(from_yaskawa(yaskawa, "base", "tool"), T)
    assert_same_pose(from_comau(comau, "base", "tool"), T)


@pytest.mark.parametrize("name", KNOWN_POSES_9B)
def test_known_pose_export_yaskawa_and_comau(name):
    T = from_abb(KNOWN_POSES[name][0], "base", "tool")
    for (from_b, to_b), row in zip(BRANDS_9B.values(), KNOWN_POSES_9B[name]):
        v = to_b(T)
        assert np.allclose(v[:3], row[:3], atol=ATOL)
        assert np.allclose(angle_diff_deg(v[3:], row[3:]), 0, atol=1e-7), (v, row)


def test_yaskawa_lists_x_angle_first_like_fanuc():
    T = from_fanuc([0, 0, 0, 10, 20, 30], "base", "tool")
    assert np.allclose(to_yaskawa(T), [0, 0, 0, 10, 20, 30], atol=1e-9)
    assert np.allclose(to_kuka(T), [0, 0, 0, 30, 20, 10], atol=1e-9)


def test_comau_zyz_assumption_is_pinned():
    """[A] COMAU = Z-Y-Z (NOT verified). If a real controller disagrees, THIS test must change.

    e1 = 0, e2 = 90 about y, e3 = 90 about the NEW z. Columns of R = Ry90 Rz90, by hand:
    x_tool = Ry90 (Rz90 x = y) = (0, 1, 0); y_tool = Ry90 (Rz90 y = -x) = (0, 0, 1); z_tool = Ry90 z = (1, 0, 0).
    """
    T = from_comau([0, 0, 0, 0, 90, 90], "base", "tool")
    R_hand = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    assert np.allclose(T.R, R_hand, atol=1e-12)
    # A Z-Y-X reading of the same numbers would be a different rotation: the order matters.
    assert not np.allclose(euler_zyx_to_matrix(*np.radians([0, 90, 90])), R_hand, atol=1e-3)


def test_zyz_agrees_with_scipy_and_round_trips():
    rng = np.random.default_rng(3)
    for R in Rotation.random(500, random_state=rng).as_matrix():
        a, b, c = matrix_to_euler_zyz(R)
        assert 0.0 <= b <= np.pi
        assert np.allclose(euler_zyz_to_matrix(a, b, c), R, atol=1e-12)
        assert np.allclose(Rotation.from_euler("ZYZ", [a, b, c]).as_matrix(), R, atol=1e-12)


@pytest.mark.parametrize("b_deg", [0.0, 180.0, 1e-9, 180 - 1e-9])
def test_zyz_gimbal_lock_reproduces_the_matrix(b_deg):
    R = Rotation.from_euler("ZYZ", [40, b_deg, -25], degrees=True).as_matrix()
    assert np.allclose(euler_zyz_to_matrix(*matrix_to_euler_zyz(R)), R, atol=1e-12)


def test_yaskawa_increment_round_trip_and_order():
    dR = euler_zyx_to_matrix(np.radians(0.3), np.radians(-0.2), np.radians(0.1))  # z, y, x
    v = to_yaskawa_increment([0.001, 0.0, -0.002], dR)
    assert np.allclose(v, [1, 0, -2, 0.1, -0.2, 0.3], atol=1e-12)  # Rx first
    dt, dR2 = from_yaskawa_increment(v)
    assert np.allclose(dt, [0.001, 0.0, -0.002], atol=1e-15) and np.allclose(dR2, dR, atol=1e-15)
    with pytest.raises(ValueError):
        to_yaskawa_increment([0, np.nan, 0], dR)
