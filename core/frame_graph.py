"""Minimal frame graph: store named poses, look up T_a_b through a chain.

    g = FrameGraph()
    g.add(T_world_base); g.add(T_base_flange); g.add(T_flange_camera); g.add(T_camera_part)
    T_base_part = g.lookup("base", "part")   # = T_base_flange @ T_flange_camera @ T_camera_part

Frames form a TREE (like ROS tf): every frame has exactly one path to every
other frame. Adding an edge that would close a loop raises, because two paths
would mean two possibly different answers for the same T_a_b. Re-adding an
existing edge (e.g. the new T_base_flange each control cycle) just updates it.
"""

from collections import deque

from core.transforms import Pose


class FrameGraph:
    def __init__(self):
        # _edges[a][b] = T_a_b. Each add stores both directions (T and T.inv()),
        # so lookup can walk the tree either way.
        self._edges: dict[str, dict[str, Pose]] = {}

    @property
    def frames(self) -> set[str]:
        return set(self._edges)

    def add(self, T: Pose) -> None:
        a, b = T.parent, T.child
        if a == b:
            raise ValueError(f"T_{a}_{b} links a frame to itself")
        is_update = b in self._edges.get(a, {})
        if not is_update and self._path(a, b) is not None:
            raise ValueError(f"T_{a}_{b} would close a loop: '{a}' and '{b}' are already connected")
        self._edges.setdefault(a, {})[b] = T
        self._edges.setdefault(b, {})[a] = T.inv()

    def lookup(self, a: str, b: str) -> Pose:
        """Return T_a_b by composing the poses along the unique path a -> b."""
        for f in (a, b):
            if f not in self._edges:
                raise KeyError(f"unknown frame '{f}' (known: {sorted(self._edges)})")
        if a == b:
            return Pose.identity(a)
        path = self._path(a, b)
        if path is None:
            raise KeyError(f"no chain of poses links '{a}' to '{b}'")
        T = self._edges[path[0]][path[1]]
        for f, g in zip(path[1:], path[2:]):
            T = T @ self._edges[f][g]  # frame check in Pose.@ guards the order
        return T

    def _path(self, a: str, b: str) -> list[str] | None:
        """Frames on the path a -> b (breadth-first search), or None."""
        if a not in self._edges or b not in self._edges:
            return None
        prev = {a: None}
        queue = deque([a])
        while queue:
            f = queue.popleft()
            if f == b:
                path = [b]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            for g in self._edges[f]:
                if g not in prev:
                    prev[g] = f
                    queue.append(g)
        return None
