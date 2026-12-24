"""Step-10 helper: make a guided cycle collision-free before it is timed and sent.

    res  = correct_path(...)                                   # step 4: q_path (n, 6)
    plan = plan_motion(cm, q_now, res.q_path, scene.joint_limits, seed=cycle)
    if plan.ok:
        traj = waypoints(q_now, plan.waypoints, UR5E_LIMITS)  # step 5 times it

- The process path (q_path, e.g. the seam) is NOT re-planned: it must be
  followed as taught. Each of its segments is collision-checked; one collision
  rejects the cycle (with the reason).
- The transfer q_now -> q_path[0] is free to change: a straight joint line if
  that is collision-free, otherwise RRT-Connect + shortcutting. On the transfer
  the tool must stay clear of the part too (process=False).
- The check covers the executed motion only if it follows the straight joint
  lines between these waypoints (trajectories.joint.line / waypoints).
  retarget() and any blending leave those lines: re-check their setpoints.
- max_time is a wall-clock safety net: when it binds, success depends on the
  machine. max_iters is the budget that makes the result reproducible.
"""

from typing import NamedTuple

import numpy as np

from planning.collision import CollisionModel
from planning.rrt import rrt_connect, shortcut


class MotionPlan(NamedTuple):
    ok: bool
    waypoints: np.ndarray | None  # (m, 6) rad, WITHOUT q_now: feed to trajectories.joint.waypoints
    reason: str
    transfer: str = ""            # "direct" or "rrt" (how the transfer was made)


def plan_motion(cm: CollisionModel, q_now, q_path, joint_limits, *, seed: int = 0,
                step: float = 0.3, max_iters: int = 3000, max_time: float | None = 2.0,
                shortcut_tries: int = 100) -> MotionPlan:
    """Collision-checked waypoints q_now -> q_path[0] (transfer) -> ... -> q_path[-1]."""
    q_path = np.asarray(q_path, float).reshape(-1, 6)
    if len(q_path) == 0:
        return MotionPlan(False, None, "empty q_path: nothing to plan to")
    q_now = np.asarray(q_now, float)
    lim = np.asarray(joint_limits, float)
    # Straight segments between in-limit points stay in the (box) limits: endpoints suffice.
    for name, q in [("q_now", q_now)] + [(f"q_path[{k}]", q) for k, q in enumerate(q_path)]:
        if np.any(q < lim[:, 0]) or np.any(q > lim[:, 1]):
            return MotionPlan(False, None, f"{name} outside joint limits: {np.round(q, 3).tolist()}")
    ok, why = cm.path_free(q_path, process=True)  # the only place the tool may touch the part
    if not ok:
        return MotionPlan(False, None, f"process path: {why}")
    if cm.segment_free(q_now, q_path[0])[0]:
        return MotionPlan(True, q_path.copy(), "ok", "direct")
    rng = np.random.default_rng(seed)
    res = rrt_connect(cm, q_now, q_path[0], joint_limits, rng, step=step, max_iters=max_iters, max_time=max_time)
    if not res.ok:
        return MotionPlan(False, None, f"transfer: {res.reason}")
    transfer = shortcut(cm, res.path, rng, shortcut_tries)
    return MotionPlan(True, np.vstack([transfer[1:], q_path[1:]]), "ok", "rrt")
