"""Tests for planning/collision.py (step 6): capsule model, clearances, segment checking."""

import mujoco
import numpy as np
import pytest

from core.transforms import Pose, rotvec_to_matrix
from core.ur5e import fk_frames
from planning.collision import (TOOL, UR5E_CAPSULES, Box, CollisionModel, box_signed_distance)
from sim.cell import FLOOR_Z, Q_PARK, T_FLANGE_TOOL, cell_obstacles, measurement_joints
from sim.scene import MENAGERIE_UR5E_DH as DHM
from sim.scene import UR5eScene, mesh_box_distances

MARGIN = 0.02
Q_MEAS = measurement_joints(DHM)


def model(boxes=(), **kw):
    kw.setdefault("T_flange_tool", T_FLANGE_TOOL)
    return CollisionModel(DHM, boxes, margin=kw.pop("margin", MARGIN), **kw)


def box_at(p, half, name="probe", yaw=0.0) -> Box:
    return Box(name, Pose(rotvec_to_matrix([0, 0, yaw]), p, "base", name), np.asarray(half, float))


def _seg_dist(p, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


# --- geometry vs the MuJoCo model ------------------------------------------------------

@pytest.mark.parametrize("q", [np.zeros(6), np.array([0.3, -1.0, 1.2, -0.5, 0.7, 0.2]), Q_PARK])
def test_capsules_contain_every_mesh_vertex_in_the_dh_link_frames(q):
    """Vertices come from MuJoCo (world), go into DH frame k with OUR fk_frames: this
    checks the capsule sizes AND that the DH frames line up with the MuJoCo bodies."""
    s = UR5eScene()
    s.set_joints(q)
    m, d = s.model, s.data
    F = fk_frames(q, s.dh)
    bodies = ["base", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
              "wrist_2_link", "wrist_3_link"]
    for k, name in enumerate(bodies):
        bid = m.body(name).id
        caps = [c for c in UR5E_CAPSULES if c.link == k]
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            V = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]       # world = base here
            V_k = (V - F[k][:3, 3]) @ F[k][:3, :3]                         # into DH frame k
            out = np.min([_seg_dist(V_k, c.p0, c.p1) - c.r for c in caps], axis=0)
            assert out.max() <= 0.0, f"{m.mesh(mid).name}: vertex {out.max() * 1e3:.1f} mm outside"


def test_no_mujoco_mesh_contact_is_missed_by_the_capsule_model():
    """MuJoCo's own distance (GJK on the mesh hulls) vs ours, near the fixture wall."""
    fixture = cell_obstacles()[:1]
    cm = model(fixture, floor_z=None, T_flange_tool=None, margin=0.0)
    rng = np.random.default_rng(0)
    qs = Q_PARK + rng.normal(0.0, 0.5, (60, 6))
    qs[:, 0] = rng.uniform(-3.2, -1.2, 60)  # sweep the arm through the wall
    d_mj = mesh_box_distances(fixture, qs)
    d_ours = np.array([(box_signed_distance(cm.spheres(q), fixture[0]) - cm.R).min() for q in qs])
    assert np.any(d_mj < 0) and np.any(d_mj > 0)          # the sample covers both cases
    assert np.all(d_ours[d_mj < 0] < 0)                     # every mesh contact is seen
    # Conservative where MuJoCo's hull is exact enough; hulls of the long non-convex
    # arm meshes can be fatter than the mesh itself (up to ~2 cm here).
    assert np.all(d_ours <= d_mj + 0.025)


# --- point clearances ------------------------------------------------------------------

def test_box_signed_distance_outside_inside_and_rotated():
    b = box_at([1.0, 0.0, 0.0], [0.1, 0.2, 0.3], yaw=np.pi / 2)  # x half 0.1 now along base y
    pts = np.array([[1.0, 0.0, 0.0],      # centre: -min half = -0.1
                    [1.5, 0.0, 0.0],      # +x face is the 0.2 half after the yaw
                    [1.0, 0.5, 0.0],      # +y face: the 0.1 half
                    [1.2 + 0.03, 0.1 + 0.04, 0.0]])  # beyond an edge: 3-4-5 corner distance
    np.testing.assert_allclose(box_signed_distance(pts, b), [-0.1, 0.3, 0.4, 0.05], atol=1e-12)
    with pytest.raises(ValueError):
        box_signed_distance(pts, Box("x", Pose(np.eye(3), [0, 0, 0], "world", "x"), np.ones(3)))


def test_known_configurations_free_colliding_and_near_miss_within_margin():
    cm = model(cell_obstacles())
    assert not cm.in_collision(Q_PARK) and not cm.in_collision(Q_MEAS)
    # Colliding: turn the base half-way to the measurement pose, the arm is in the wall.
    q_hit = Q_PARK.copy()
    q_hit[0] = -2.2
    c = cm.clearance(q_hit)
    assert cm.in_collision(q_hit) and c.distance < 0 and "fixture" in c.what
    # Near miss: a floor 12 mm below the lowest sphere at Q_PARK.
    p = cm.spheres(Q_PARK)
    low = np.min(p[:, 2] - cm.R + np.where(cm.link == 0, np.inf, 0.0))
    near = model(floor_z=low - 0.012)
    c = near.clearance(Q_PARK)
    assert c.distance == pytest.approx(0.012) and c.what.endswith("vs floor")
    assert near.in_collision(Q_PARK)                       # inside the 20 mm margin ...
    assert not model(floor_z=low - 0.012, margin=0.005).in_collision(Q_PARK)  # ... but not touching


def test_self_collision_folded_elbow_and_tool_into_the_arm():
    cm = model(floor_z=None)
    q = Q_PARK.copy()
    q[2] = np.pi - 0.05  # forearm folded back onto the upper arm
    assert "(self)" in cm.clearance(q).what and cm.in_collision(q)
    assert not cm.in_collision(Q_PARK)


def test_tool_may_touch_the_part_only_on_the_process_path():
    cm = model(cell_obstacles())
    tip = (fk_frames(Q_MEAS, DHM)[-1] @ np.r_[T_FLANGE_TOOL.t, 1.0])[:3]
    part_on_tip = Box("part", Pose(np.eye(3), tip, "base", "part"), np.full(3, 0.005), tool_may_touch=True)
    assert not model((part_on_tip,)).in_collision(Q_MEAS, process=True)   # seam: allowed
    assert model((part_on_tip,)).in_collision(Q_MEAS)                     # transfer: not allowed
    assert model((part_on_tip._replace(tool_may_touch=False),)).in_collision(Q_MEAS, process=True)
    assert cm.link.max() == TOOL


def test_upper_arm_vs_base_is_checked_even_without_the_floor():
    """Only the shoulder housing (on the q2 axis, constant distance) is excused vs the base."""
    cm = model(floor_z=None)
    assert not cm.in_collision(Q_PARK)
    q = Q_PARK.copy()
    q[1] = np.pi / 2  # upper arm pointing straight down past the base
    c = cm.clearance(q)
    assert cm.in_collision(q) and c.what == "base vs upper_arm (self)"


def test_floor_ignores_the_base_and_catches_a_low_wrist():
    cm = model(floor_z=FLOOR_Z)
    assert not cm.in_collision(Q_PARK)  # the base sphere reaches below z = 0: ignored
    q = Q_PARK.copy()
    q[1] = -0.2  # upper arm pointing down-forward: the wrist hits the floor
    assert "floor" in cm.clearance(q).what and cm.in_collision(q)


# --- segment checking ------------------------------------------------------------------

def test_edge_samples_bound_sphere_motion_to_the_resolution():
    """The documented bound: between two samples no sphere centre moves > resolution."""
    cm = model()
    rng = np.random.default_rng(3)
    for _ in range(20):
        q0, q1 = rng.uniform(-3, 3, 6), rng.uniform(-3, 3, 6)
        n = cm.edge_samples(q0, q1)
        s = np.linspace(0, 1, 20 * n + 1)  # 20 sub-steps per interval
        P = np.array([cm.spheres(q0 + t * (q1 - q0)) for t in s])
        per_interval = np.linalg.norm(np.diff(P, axis=0), axis=2).reshape(n, 20, -1).sum(axis=1)
        assert per_interval.max() <= cm.resolution + 1e-12


def test_segment_check_catches_a_thin_obstacle_that_endpoint_and_coarse_checks_miss():
    cm0 = model(floor_z=None)
    qa, qb = Q_PARK.copy(), Q_PARK.copy()
    qa[0], qb[0] = Q_PARK[0] - 0.4, Q_PARK[0] + 0.4   # base sweep: the tool tip travels ~0.4 m
    # A 1 mm "needle" exactly where the tool tip passes at s = 0.375.
    qm = qa + 0.375 * (qb - qa)
    tip = (fk_frames(qm, DHM)[-1] @ np.r_[T_FLANGE_TOOL.t, 1.0])[:3]
    cm = model((box_at(tip, [0.0005] * 3, "needle"),), floor_z=None)
    assert not cm.in_collision(qa) and not cm.in_collision(qb)            # endpoints: free
    coarse = [qa + s * (qb - qa) for s in np.linspace(0, 1, 5)]           # a fixed 0.2 rad joint step
    assert not any(cm.in_collision(q) for q in coarse)
    ok, s_hit = cm.segment_free(qa, qb)
    assert not ok and 0.25 < s_hit < 0.5
    assert cm0.segment_free(qa, qb)[0]


def test_path_free_reports_the_colliding_segment():
    cm = model(cell_obstacles())
    ok, why = cm.path_free([Q_MEAS, Q_PARK])
    assert not ok and why.startswith("segment 0->1") and "fixture" in why
    assert cm.path_free([Q_MEAS])[0]


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        model(margin=-0.01)
    with pytest.raises(ValueError):
        model(T_flange_tool=Pose(np.eye(3), [0, 0, 0.1], "base", "tool"))
