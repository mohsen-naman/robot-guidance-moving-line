"""RRT-Connect in joint space + shortcutting. Deterministic for a given seed.

RRT-Connect (Kuffner & LaValle, 2000): grow one tree from the start and one
from the goal. Each iteration:
  1. sample q_rand uniformly inside the joint limits,
  2. EXTEND tree A one step (<= step rad) towards q_rand,
  3. if that worked, CONNECT tree B greedily towards the new node (repeat
     EXTEND until blocked or reached); reached = the trees touch = a path,
  4. swap the roles of A and B.
Every new edge is a straight joint-space segment checked with
CollisionModel.segment_free (sampled so no point of the arm moves more than
the resolution between samples). Straight segments between in-limit nodes stay
inside the (box-shaped) joint limits, so limits only need checking at nodes.

Determinism: all randomness comes from ONE np.random.Generator. With the same
seed and an iteration budget the result is bit-identical. A wall-clock budget
(max_time) can cut a run at a different iteration on a slower machine: use it
as a safety net, and max_iters as the budget that defines the result.
"""

import time
from typing import NamedTuple

import numpy as np

from planning.collision import CollisionModel


class PlanResult(NamedTuple):
    ok: bool
    path: np.ndarray | None  # (m, 6) rad, path[0] = start, path[-1] = goal; None on failure
    reason: str
    iterations: int = 0
    time_s: float = 0.0


def path_length(path) -> float:
    """Joint-space length sum_k |q_{k+1} - q_k|_2 (rad)."""
    path = np.asarray(path, float)
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def _in_limits(q, lim) -> bool:
    return bool(np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1]))


class _Tree:
    def __init__(self, root, capacity):
        self.q = np.empty((capacity, 6))
        self.parent = np.empty(capacity, dtype=int)
        self.q[0], self.parent[0], self.n = root, -1, 1

    def add(self, q, parent) -> int:
        if self.n == len(self.q):  # grow (rare): double the storage
            self.q = np.vstack([self.q, np.empty_like(self.q)])
            self.parent = np.concatenate([self.parent, np.empty_like(self.parent)])
        self.q[self.n], self.parent[self.n] = q, parent
        self.n += 1
        return self.n - 1

    def nearest(self, q) -> int:
        return int(np.argmin(np.sum((self.q[:self.n] - q) ** 2, axis=1)))

    def branch(self, i) -> list:
        """Nodes from the root to node i."""
        out = []
        while i >= 0:
            out.append(self.q[i])
            i = self.parent[i]
        return out[::-1]


_TRAPPED, _ADVANCED, _REACHED = 0, 1, 2


def _extend(cm, tree, q_target, step):
    i = tree.nearest(q_target)
    d = q_target - tree.q[i]
    dist = np.linalg.norm(d)
    q_new = q_target if dist <= step else tree.q[i] + d * (step / dist)
    if not cm.segment_free(tree.q[i], q_new)[0]:
        return _TRAPPED, -1
    return (_REACHED if dist <= step else _ADVANCED), tree.add(q_new.copy(), i)


def rrt_connect(cm: CollisionModel, q_start, q_goal, joint_limits, rng: np.random.Generator, *,
                step: float = 0.3, max_iters: int = 3000, max_time: float | None = None) -> PlanResult:
    """Collision-free joint path from q_start to q_goal, or a failure with the reason.

    step: max joint-space (L2, rad) length of one tree edge.
    max_iters: iteration budget (defines the result); max_time: wall-clock safety net (s).
    """
    t0 = time.perf_counter()
    qs, qg = np.asarray(q_start, float), np.asarray(q_goal, float)
    lim = np.asarray(joint_limits, float)
    if qs.shape != (6,) or qg.shape != (6,) or lim.shape != (6, 2):
        raise ValueError("q_start, q_goal must be (6,), joint_limits (6, 2)")
    for name, q in (("start", qs), ("goal", qg)):
        if not _in_limits(q, lim):
            return PlanResult(False, None, f"{name} outside joint limits: {np.round(q, 3).tolist()}")
        c = cm.clearance(q)
        if c.distance < cm.margin:
            return PlanResult(False, None, f"{name} in collision: {c.what} (clearance "
                                           f"{c.distance * 1e3:.0f} mm < margin {cm.margin * 1e3:.0f} mm)")
    if cm.segment_free(qs, qg)[0]:
        return PlanResult(True, np.array([qs, qg]), "direct segment is free", 0, time.perf_counter() - t0)

    ta, tb = _Tree(qs, 1024), _Tree(qg, 1024)  # ta grows from the start at even iterations
    a, b = ta, tb
    for it in range(1, max_iters + 1):
        if max_time is not None and time.perf_counter() - t0 > max_time:
            return PlanResult(False, None, f"time budget {max_time:.2f} s exceeded after {it - 1} iterations "
                                           f"(trees {ta.n}/{tb.n} nodes)", it - 1, time.perf_counter() - t0)
        q_rand = rng.uniform(lim[:, 0], lim[:, 1])
        status, i_new = _extend(cm, a, q_rand, step)
        if status != _TRAPPED:
            q_new = a.q[i_new]
            status_b, j = _ADVANCED, -1
            while status_b == _ADVANCED:
                status_b, j_new = _extend(cm, b, q_new, step)
                j = j_new if status_b != _TRAPPED else j
            if status_b == _REACHED:  # b's last node == q_new: join the two branches
                half_a, half_b = a.branch(i_new), b.branch(j)[::-1][1:]
                path = half_a + half_b
                if a is tb:
                    path = path[::-1]
                return PlanResult(True, np.array(path), "ok", it, time.perf_counter() - t0)
        a, b = b, a
    return PlanResult(False, None, f"no path within {max_iters} iterations (trees {ta.n}/{tb.n} nodes)",
                      max_iters, time.perf_counter() - t0)


def shortcut(cm: CollisionModel, path, rng: np.random.Generator, n_tries: int = 100) -> np.ndarray:
    """Random shortcutting, then a greedy pass that drops redundant waypoints.

    Random: pick two waypoints i < j; if the straight segment between them is
    free, delete everything in between. Greedy: from each kept waypoint jump to
    the farthest one still reachable in a straight free line. Every kept
    segment was checked with segment_free, so no collision can be introduced.
    """
    path = [np.asarray(q, float) for q in path]
    for _ in range(n_tries):
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), size=2, replace=False))
        if j - i >= 2 and cm.segment_free(path[i], path[j])[0]:
            path = path[:i + 1] + path[j:]
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not cm.segment_free(path[i], path[j])[0]:
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)
