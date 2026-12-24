"""Tests for core/frame_graph.py — sub-step 1e."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.frame_graph import FrameGraph
from core.transforms import Pose


def rand_pose(rng, parent, child):
    return Pose(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-1, 1, 3), parent, child)


@pytest.fixture
def cell():
    """A guidance cell: world - base - flange - camera - part, plus base - user."""
    rng = np.random.default_rng(0)
    poses = {name: rand_pose(rng, *name.split("_"))
             for name in ["world_base", "base_flange", "flange_camera", "camera_part", "base_user"]}
    g = FrameGraph()
    for T in poses.values():
        g.add(T)
    return g, poses


def same(T1, T2):
    return (T1.parent, T1.child) == (T2.parent, T2.child) and np.allclose(T1.as_matrix(), T2.as_matrix())


def test_lookup_through_chain(cell):
    g, P = cell
    expected = P["base_flange"] @ P["flange_camera"] @ P["camera_part"]
    assert same(g.lookup("base", "part"), expected)


def test_lookup_backwards_and_across_branches(cell):
    g, P = cell
    assert same(g.lookup("part", "base"), g.lookup("base", "part").inv())
    # user and part are on different branches below base.
    expected = P["base_user"].inv() @ P["base_flange"] @ P["flange_camera"] @ P["camera_part"]
    assert same(g.lookup("user", "part"), expected)
    assert same(g.lookup("world", "camera"), P["world_base"] @ P["base_flange"] @ P["flange_camera"])


def test_lookup_direct_edge_and_identity(cell):
    g, P = cell
    assert same(g.lookup("flange", "camera"), P["flange_camera"])
    assert same(g.lookup("base", "base"), Pose.identity("base"))


def test_missing_link_raises():
    g = FrameGraph()
    g.add(Pose(np.eye(3), [0, 0, 1], "base", "flange"))
    g.add(Pose(np.eye(3), [0, 0, 1], "camera", "part"))  # not connected to base
    with pytest.raises(KeyError, match="no chain"):
        g.lookup("base", "part")


def test_unknown_frame_raises(cell):
    g, _ = cell
    with pytest.raises(KeyError, match="unknown frame"):
        g.lookup("base", "tool")


def test_update_replaces_edge(cell):
    """The robot moves: re-adding T_base_flange updates every lookup through it."""
    g, P = cell
    T_new = Pose(np.eye(3), [0.3, 0.0, 0.5], "base", "flange")
    g.add(T_new)
    assert same(g.lookup("base", "part"), T_new @ P["flange_camera"] @ P["camera_part"])
    # Updating from the other direction (T_flange_base) also works.
    g.add(T_new.inv())
    assert same(g.lookup("base", "flange"), T_new)


def test_loop_is_rejected(cell):
    """A second path base -> part would give two answers; refuse it."""
    g, _ = cell
    with pytest.raises(ValueError, match="loop"):
        g.add(Pose(np.eye(3), np.zeros(3), "base", "part"))


def test_self_edge_is_rejected():
    with pytest.raises(ValueError):
        FrameGraph().add(Pose.identity("base"))
