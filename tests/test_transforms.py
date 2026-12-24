"""Tests for core/transforms.py — sub-step 1a (quaternions, matrices, Pose).

Quaternions are (w, x, y, z), Hamilton. Random tests use a fixed seed so a
failure is reproducible.
"""

import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from core.transforms import (
    Pose,
    matrix_to_quat,
    matrix_to_rotvec,
    quat_canonical,
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    quat_to_matrix,
    quat_to_rotvec,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    rotvec_to_matrix,
    rotvec_to_quat,
    validate_rotation,
)

# Basis quaternions, written out by hand (independent of the code under test).
ONE = np.array([1.0, 0.0, 0.0, 0.0])
I = np.array([0.0, 1.0, 0.0, 0.0])
J = np.array([0.0, 0.0, 1.0, 0.0])
K = np.array([0.0, 0.0, 0.0, 1.0])

N_RANDOM = 1000
ATOL = 1e-12


def random_unit_quats(rng: np.random.Generator, n: int) -> np.ndarray:
    """n unit quaternions uniformly distributed over rotations.

    Normalizing a 4-D standard Gaussian gives a uniform point on the 3-sphere
    (the Gaussian is rotation-invariant). Sampling in a box [-1, 1]^4 would
    over-represent the box corners, i.e. bias the rotations.
    """
    q = rng.standard_normal((n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# --- Test 1: Hamilton basis products ----------------------------------------

@pytest.mark.parametrize(
    "a, b, expected",
    [
        (I, J, K),      # i*j = k   (Hamilton; JPL would give -k)
        (J, K, I),      # j*k = i
        (K, I, J),      # k*i = j
        (I, I, -ONE),   # i² = -1
        (J, J, -ONE),
        (K, K, -ONE),
        (J, I, -K),     # reversed order flips the sign: catches a Hamilton/JPL mix-up
        (ONE, I, I),    # identity on the left
        (I, ONE, I),    # identity on the right
    ],
)
def test_hamilton_basis_products(a, b, expected):
    np.testing.assert_allclose(quat_multiply(a, b), expected, atol=ATOL)


# --- Test 2: q ⊗ conj(q) = identity -----------------------------------------

def test_q_times_conjugate_is_identity():
    rng = np.random.default_rng(0)
    for q in random_unit_quats(rng, N_RANDOM):
        np.testing.assert_allclose(quat_multiply(q, quat_conjugate(q)), ONE, atol=ATOL)
        # Inverse works on both sides.
        np.testing.assert_allclose(quat_multiply(quat_conjugate(q), q), ONE, atol=ATOL)


# --- Test 3: non-commutativity ----------------------------------------------

def test_multiply_is_not_commutative():
    # 90° about x then 90° about z is not the same as the reverse order.
    s = np.sqrt(0.5)
    qx = np.array([s, s, 0.0, 0.0])
    qz = np.array([s, 0.0, 0.0, s])
    assert not np.allclose(quat_multiply(qx, qz), quat_multiply(qz, qx))


# --- Test 4: product of unit quaternions stays unit -------------------------

def test_product_of_unit_quats_is_unit():
    rng = np.random.default_rng(1)
    q1s = random_unit_quats(rng, N_RANDOM)
    q2s = random_unit_quats(rng, N_RANDOM)
    for q1, q2 in zip(q1s, q2s):
        assert abs(np.linalg.norm(quat_multiply(q1, q2)) - 1.0) < ATOL


# --- Test 5: normalize, including the degenerate cases ----------------------

def test_normalize_gives_unit_and_keeps_direction():
    q = np.array([2.0, 0.0, 0.0, 2.0])
    qn = quat_normalize(q)
    np.testing.assert_allclose(qn, q / np.sqrt(8.0), atol=ATOL)
    # Normalizing must not flip the sign: -q stays -q (same rotation, but the
    # caller decides about canonical sign, not normalize).
    np.testing.assert_allclose(quat_normalize(-q), -qn, atol=ATOL)


@pytest.mark.parametrize("bad", [np.zeros(4), np.full(4, 1e-12)])
def test_normalize_near_zero_raises(bad):
    with pytest.raises(ValueError):
        quat_normalize(bad)


@pytest.mark.parametrize("bad", [[np.nan, 0, 0, 1], [1, np.inf, 0, 0]])
def test_non_finite_quaternion_raises(bad):
    with pytest.raises(ValueError):
        quat_normalize(bad)


@pytest.mark.parametrize("bad", [[1, 0, 0], np.eye(4)])
def test_wrong_shape_raises(bad):
    with pytest.raises(ValueError):
        quat_multiply(bad, ONE)


# =============================================================================
# Part 2: quaternion <-> matrix (README tests 5, 6)
# =============================================================================

def assert_same_rotation(q1, q2, atol=1e-9):
    """q and -q are the same rotation: compare up to sign."""
    assert np.allclose(q1, q2, atol=atol) or np.allclose(q1, -q2, atol=atol), f"{q1} vs {q2}"


S = np.sqrt(0.5)

# 180° turns have w = 0: the case where a naive w-first conversion divides by ~0.
HALF_TURNS = [
    np.array([0.0, 1.0, 0.0, 0.0]),                          # 180° about x
    np.array([0.0, 0.0, 1.0, 0.0]),                          # 180° about y
    np.array([0.0, 0.0, 0.0, 1.0]),                          # 180° about z
    np.array([0.0, S, S, 0.0]),                              # 180° about (1, 1, 0)/√2
    np.concatenate(([0.0], np.ones(3) / np.sqrt(3.0))),      # 180° about (1, 1, 1)/√3
    # Almost 180°: w tiny but not zero.
    np.array([np.cos((np.pi - 1e-9) / 2), np.sin((np.pi - 1e-9) / 2), 0.0, 0.0]),
]


def test_quat_to_matrix_known_value():
    # 90° about z, built by hand: x axis -> y axis, y axis -> -x axis.
    # Catches a transposed formula (which would be -90°).
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(quat_to_matrix([S, 0, 0, S]), expected, atol=ATOL)


def test_quat_matrix_round_trip_random():
    rng = np.random.default_rng(2)
    for q in random_unit_quats(rng, N_RANDOM):
        assert_same_rotation(matrix_to_quat(quat_to_matrix(q)), q)


@pytest.mark.parametrize("q", HALF_TURNS)
def test_quat_matrix_round_trip_half_turns(q):
    assert_same_rotation(matrix_to_quat(quat_to_matrix(q)), q)


def test_matrix_quat_matrix_round_trip_is_exact():
    # Going matrix -> quat -> matrix has no sign ambiguity at all.
    rng = np.random.default_rng(3)
    for q in random_unit_quats(rng, N_RANDOM):
        R = quat_to_matrix(q)
        np.testing.assert_allclose(quat_to_matrix(matrix_to_quat(R)), R, atol=1e-12)


def test_scipy_reorder_known_value():
    np.testing.assert_array_equal(quat_wxyz_to_xyzw([1, 2, 3, 4]), [2, 3, 4, 1])
    np.testing.assert_array_equal(quat_xyzw_to_wxyz([2, 3, 4, 1]), [1, 2, 3, 4])


def test_scipy_reorder_round_trip():
    q = np.array([0.1, 0.2, 0.3, 0.4])
    np.testing.assert_array_equal(quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(q)), q)


def test_agrees_with_scipy():
    """Independent reference: SciPy (scalar-LAST order) must agree with us."""
    rng = np.random.default_rng(4)
    for q in list(random_unit_quats(rng, N_RANDOM)) + HALF_TURNS:
        scipy_rot = Rotation.from_quat(quat_wxyz_to_xyzw(q))
        np.testing.assert_allclose(quat_to_matrix(q), scipy_rot.as_matrix(), atol=1e-12)
        assert_same_rotation(matrix_to_quat(scipy_rot.as_matrix()),
                             quat_xyzw_to_wxyz(scipy_rot.as_quat()))


# =============================================================================
# Part 3: Pose (README tests 1-4, 7)
# =============================================================================

def random_pose(rng, parent, child):
    q = random_unit_quats(rng, 1)[0]
    t = rng.uniform(-2.0, 2.0, 3)  # metres: workcell scale
    return Pose.from_quat(q, t, parent, child)


# --- README test 1: known pose ----------------------------------------------

def test_known_pose_maps_point():
    # T_a_b: frame b is turned 90° about z and shifted 1 m along x in frame a.
    T_a_b = Pose.from_quat([S, 0, 0, S], [1.0, 0.0, 0.0], "a", "b")
    # The point 1 m along b's x axis. b's x axis points along a's y axis,
    # so the point is at (1, 0, 0) + (0, 1, 0) = (1, 1, 0) in a.
    np.testing.assert_allclose(T_a_b.apply([1.0, 0.0, 0.0]), [1.0, 1.0, 0.0], atol=ATOL)


def test_apply_batch_matches_single_points():
    rng = np.random.default_rng(5)
    T = random_pose(rng, "a", "b")
    pts = rng.uniform(-1, 1, (50, 3))
    batch = T.apply(pts)
    assert batch.shape == (50, 3)
    for p, p_a in zip(pts, batch):
        np.testing.assert_allclose(T.apply(p), p_a, atol=ATOL)


@pytest.mark.parametrize("bad", [np.zeros(2), np.zeros((5, 2)), np.zeros((3, 3, 3))])
def test_apply_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        Pose.identity("a").apply(bad)


# --- README test 2: T @ T.inv() = identity ----------------------------------

def test_pose_times_inverse_is_identity():
    rng = np.random.default_rng(6)
    for _ in range(N_RANDOM):
        T_a_b = random_pose(rng, "a", "b")
        I_aa = T_a_b @ T_a_b.inv()
        assert (I_aa.parent, I_aa.child) == ("a", "a")
        np.testing.assert_allclose(I_aa.as_matrix(), np.eye(4), atol=1e-12)
        I_bb = T_a_b.inv() @ T_a_b
        assert (I_bb.parent, I_bb.child) == ("b", "b")
        np.testing.assert_allclose(I_bb.as_matrix(), np.eye(4), atol=1e-12)


def test_inverse_swaps_frames():
    T_b_a = Pose(np.eye(3), [1, 2, 3], "a", "b").inv()
    assert (T_b_a.parent, T_b_a.child) == ("b", "a")
    np.testing.assert_allclose(T_b_a.t, [-1, -2, -3])


# --- README test 3: associativity -------------------------------------------

def test_composition_is_associative():
    rng = np.random.default_rng(7)
    for _ in range(200):
        T_a_b = random_pose(rng, "a", "b")
        T_b_c = random_pose(rng, "b", "c")
        T_c_d = random_pose(rng, "c", "d")
        left = (T_a_b @ T_b_c) @ T_c_d
        right = T_a_b @ (T_b_c @ T_c_d)
        assert (left.parent, left.child) == (right.parent, right.child) == ("a", "d")
        np.testing.assert_allclose(left.as_matrix(), right.as_matrix(), atol=1e-12)


def test_composition_matches_4x4_matrices():
    rng = np.random.default_rng(8)
    T_a_b = random_pose(rng, "a", "b")
    T_b_c = random_pose(rng, "b", "c")
    np.testing.assert_allclose((T_a_b @ T_b_c).as_matrix(),
                               T_a_b.as_matrix() @ T_b_c.as_matrix(), atol=1e-12)


def test_composition_matches_applying_twice():
    # Point in c -> b -> a must equal one application of T_a_c.
    rng = np.random.default_rng(9)
    T_a_b = random_pose(rng, "a", "b")
    T_b_c = random_pose(rng, "b", "c")
    p_c = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose((T_a_b @ T_b_c).apply(p_c), T_a_b.apply(T_b_c.apply(p_c)), atol=1e-12)


# --- README test 4: frame mismatch ------------------------------------------

def test_frame_mismatch_raises():
    T_a_b = Pose(np.eye(3), np.zeros(3), "a", "b")
    T_c_d = Pose(np.eye(3), np.zeros(3), "c", "d")
    with pytest.raises(ValueError, match="frame mismatch"):
        T_a_b @ T_c_d


def test_wrong_order_raises():
    # The classic bug: right poses, wrong order.
    T_base_flange = Pose(np.eye(3), np.zeros(3), "base", "flange")
    T_flange_cam = Pose(np.eye(3), np.zeros(3), "flange", "cam")
    with pytest.raises(ValueError):
        T_flange_cam @ T_base_flange


def test_matmul_with_array_raises():
    with pytest.raises(TypeError):
        Pose.identity("a") @ np.zeros(3)


# --- README test 7: reject non-rotations ------------------------------------

@pytest.mark.parametrize(
    "bad_R",
    [
        2.0 * np.eye(3),                                        # scaled
        np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),  # sheared
        np.diag([1.0, 1.0, -1.0]),                              # reflection: orthonormal, det = -1
        -np.eye(3),                                             # point reflection, det = -1
        np.eye(3)[:2],                                          # wrong shape
        np.full((3, 3), np.nan),                                # NaN
    ],
)
def test_rejects_non_rotations(bad_R):
    with pytest.raises(ValueError):
        validate_rotation(bad_R)
    with pytest.raises(ValueError):
        Pose(bad_R, np.zeros(3), "a", "b")
    if np.shape(bad_R) == (3, 3):
        with pytest.raises(ValueError):
            matrix_to_quat(bad_R)


def test_from_matrix_round_trip_and_bad_bottom_row():
    rng = np.random.default_rng(10)
    T = random_pose(rng, "a", "b")
    np.testing.assert_allclose(Pose.from_matrix(T.as_matrix(), "a", "b").as_matrix(),
                               T.as_matrix(), atol=1e-12)
    M = T.as_matrix()
    M[3] = [0.0, 0.0, 1.0, 1.0]  # not a rigid transform
    with pytest.raises(ValueError):
        Pose.from_matrix(M, "a", "b")


@pytest.mark.parametrize("bad_t", [np.zeros(2), [0.0, np.nan, 0.0]])
def test_rejects_bad_translation(bad_t):
    with pytest.raises(ValueError):
        Pose(np.eye(3), bad_t, "a", "b")


def test_pose_is_immutable():
    R = np.eye(3)
    T = Pose(R, [1.0, 2.0, 3.0], "a", "b")
    R[0, 0] = 5.0  # changing the caller's array must not change the pose
    assert T.R[0, 0] == 1.0
    with pytest.raises(ValueError):
        T.t[0] = 9.0  # read-only


# =============================================================================
# Sub-step 1b: rotation vector (exp / log maps)
# =============================================================================

def random_rotvecs(rng, n, max_angle):
    """Random axes (uniform on the sphere) with angles uniform in [0, max_angle)."""
    axes = rng.standard_normal((n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    return axes * rng.uniform(0.0, max_angle, (n, 1))


def test_rotvec_known_value():
    # 90° about z, as UR would send it: (0, 0, π/2) rad.
    r = np.array([0.0, 0.0, np.pi / 2])
    np.testing.assert_allclose(rotvec_to_quat(r), [S, 0, 0, S], atol=ATOL)
    np.testing.assert_allclose(quat_to_rotvec([S, 0, 0, S]), r, atol=ATOL)


def test_rotvec_round_trip_random():
    rng = np.random.default_rng(11)
    # Stay just below π: at exactly π, r and -r are both correct (see below).
    for r in random_rotvecs(rng, N_RANDOM, np.pi - 1e-6):
        np.testing.assert_allclose(quat_to_rotvec(rotvec_to_quat(r)), r, atol=1e-12)


@pytest.mark.parametrize("theta", [0.0, 1e-15, 1e-10, 1e-7, 1e-6, 2e-6, 1e-5, 1e-3])
def test_rotvec_round_trip_small_angles(theta):
    # Covers both sides of the Taylor-series switch at 1e-6 rad. Uses a RELATIVE
    # tolerance: for tiny turns an absolute 1e-12 check would pass even if the
    # answer were completely wrong.
    r = theta * np.array([2.0, -1.0, 2.0]) / 3.0
    r_back = quat_to_rotvec(rotvec_to_quat(r))
    np.testing.assert_allclose(r_back, r, rtol=1e-12, atol=0.0)


def test_rotvec_zero_is_identity():
    np.testing.assert_array_equal(rotvec_to_quat(np.zeros(3)), ONE)
    np.testing.assert_array_equal(quat_to_rotvec(ONE), np.zeros(3))
    np.testing.assert_array_equal(quat_to_rotvec(-ONE), np.zeros(3))  # 360° = no turn


@pytest.mark.parametrize("theta", [np.pi - 1e-9, np.pi])
def test_rotvec_near_half_turn(theta):
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    r = theta * axis
    r_back = quat_to_rotvec(rotvec_to_quat(r))
    # Same rotation (compare matrices: no sign ambiguity there) ...
    np.testing.assert_allclose(rotvec_to_matrix(r_back), rotvec_to_matrix(r), atol=1e-12)
    # ... and same angle. At exactly π the axis may come back flipped: 180°
    # about u and 180° about -u are the same turn.
    assert abs(np.linalg.norm(r_back) - theta) < 1e-12


def test_log_returns_shortest_turn():
    # 270° about z is the same as -90° about z: the log must return the latter.
    np.testing.assert_allclose(quat_to_rotvec(rotvec_to_quat([0, 0, 1.5 * np.pi])),
                               [0, 0, -0.5 * np.pi], atol=1e-12)
    rng = np.random.default_rng(12)
    for q in random_unit_quats(rng, N_RANDOM):  # about half have w < 0
        assert np.linalg.norm(quat_to_rotvec(q)) <= np.pi + 1e-12
        assert_same_rotation(rotvec_to_quat(quat_to_rotvec(q)), q)


def test_rotvec_matrix_round_trip_random():
    rng = np.random.default_rng(13)
    for r in random_rotvecs(rng, N_RANDOM, np.pi - 1e-6):
        np.testing.assert_allclose(matrix_to_rotvec(rotvec_to_matrix(r)), r, atol=1e-12)


def test_rotvec_agrees_with_scipy():
    rng = np.random.default_rng(14)
    for r in random_rotvecs(rng, N_RANDOM, np.pi - 1e-6):
        np.testing.assert_allclose(rotvec_to_matrix(r), Rotation.from_rotvec(r).as_matrix(),
                                   atol=1e-12)
        R = Rotation.from_rotvec(r).as_matrix()
        np.testing.assert_allclose(matrix_to_rotvec(R), Rotation.from_matrix(R).as_rotvec(),
                                   atol=1e-12)


@pytest.mark.parametrize("bad", [np.zeros(4), [0.0, np.nan, 0.0], [np.inf, 0.0, 0.0]])
def test_rotvec_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        rotvec_to_quat(bad)


def test_quat_canonical_has_non_negative_w():
    q = np.array([-0.5, 0.5, -0.5, 0.5])
    assert np.allclose(quat_canonical(q), -q)
    assert np.allclose(quat_canonical(-q), -q)
