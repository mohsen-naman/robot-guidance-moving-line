"""Write steps/06_planning/results/: numbers.txt, capsules_vs_meshes.png, park_to_seam_mujoco.png.

Run from the repo root:  python steps/06_planning/make_results.py   (~1 min)
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from control.static_guidance import correct_path, teach_path  # noqa: E402
from core.ur5e import fk_frames  # noqa: E402
from planning.collision import UR5E_CAPSULES, CollisionModel, box_signed_distance  # noqa: E402
from planning.motion import plan_motion  # noqa: E402
from planning.rrt import path_length, rrt_connect, shortcut  # noqa: E402
from sim.cell import (Q_PARK, T_BASE_PARTREF, T_FLANGE_TOOL, WAYPOINT_NAMES, cell_obstacles,  # noqa: E402
                      measurement_joints, taught_waypoints_in_base)
from sim.scene import UR5eScene, mesh_box_distances  # noqa: E402
from trajectories.joint import UR5E_LIMITS, sample_fixed_rate, waypoints  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
scene = UR5eScene()
DH, LIM = scene.dh, scene.joint_limits
MARGIN = 0.02
BOXES = cell_obstacles()
CM = CollisionModel(DH, BOXES, margin=MARGIN, T_flange_tool=T_FLANGE_TOOL)
Q_MEAS = measurement_joints(DH)
lines = [f"Step 06 planning: margin {MARGIN * 1e3:.0f} mm, {len(CM.R)} spheres from {len(UR5E_CAPSULES)} link "
         f"capsules + tool, {len(CM.pair_i)} self-collision sphere pairs",
         f"lever arms rho_i (m) for edge sampling: {np.round(CM.rho, 3).tolist()}"]

# --- 1. capsule model vs the MuJoCo meshes ----------------------------------------------
m, d = scene.model, scene.data
bodies = ["base", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"]
q = np.array([0.3, -1.0, 1.2, -0.5, 0.7, 0.2])
scene.set_joints(q)
F = fk_frames(q, DH)


def seg_dist(p, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.clip(((p - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)


worst = []
for k, name in enumerate(bodies):
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == m.body(name).id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            V_k = (V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - F[k][:3, 3]) @ F[k][:3, :3]
            out.append(np.min([seg_dist(V_k, c.p0, c.p1) - c.r for c in UR5E_CAPSULES if c.link == k], axis=0))
    worst.append(np.concatenate(out).max())
lines += ["", "== Capsule model vs MuJoCo meshes ==",
          "mesh vertex farthest from its capsule surface (mm, < 0 = inside), per link: "
          + ", ".join(f"{b.split('_link')[0]} {w * 1e3:+.1f}" for b, w in zip(bodies, worst))]

rng = np.random.default_rng(0)
qs = Q_PARK + rng.normal(0.0, 0.5, (300, 6))
qs[:, 0] = rng.uniform(-3.2, -1.2, 300)
fixture = BOXES[:1]
t0 = time.perf_counter()
d_mj = mesh_box_distances(fixture, qs)
t_mj = time.perf_counter() - t0
cm_box = CollisionModel(DH, fixture, margin=0.0, floor_z=None)
d_ours = np.array([(box_signed_distance(cm_box.spheres(q), fixture[0]) - cm_box.R).min() for q in qs])
both = (d_mj >= 0) & (d_mj < 1.0)
gap = d_mj[both] - d_ours[both]
lines += [f"{len(qs)} configs swept through the fixture wall, MuJoCo mj_geomDistance (GJK on mesh hulls) vs ours:",
          f"  mesh contacts {int((d_mj < 0).sum())}, missed by ours {int(((d_mj < 0) & (d_ours >= 0)).sum())}; "
          f"ours reports {int((d_ours < 0).sum())} contacts (conservative)",
          f"  free configs: conservatism (MuJoCo - ours) median {np.median(gap) * 1e3:.1f} mm, "
          f"5th percentile {np.percentile(gap, 5) * 1e3:.1f} mm, max {gap.max() * 1e3:.0f} mm; ours > MuJoCo in "
          f"{int((gap < 0).sum())}/{both.sum()} (by {-gap.min() * 1e3:.1f} mm): MuJoCo's convex HULL of a long "
          "non-convex arm mesh is fatter than the mesh itself",
          f"  MuJoCo check {t_mj / len(qs) * 1e3:.1f} ms/config (20 meshes), ours "
          f"{np.mean([(lambda t: (CM.clearance(q), time.perf_counter() - t)[1])(time.perf_counter()) for q in qs[:100]]) * 1e6:.0f} us/config"]

# --- 2. benchmark: random start/goal pairs whose direct segment is blocked -----------------
# Working window: every joint in +-pi, shoulder lift in [-pi, 0] (upper arm at or above
# horizontal, as in a real cell). Unrestricted q2 is run separately below: the floor
# splits q2 into two disconnected regions (see LEARN.md), so some pairs have no path.
def sample_pairs(win, n):
    out = []
    while len(out) < n:
        qa, qb = rng.uniform(win[:, 0], win[:, 1]), rng.uniform(win[:, 0], win[:, 1])
        if not CM.in_collision(qa) and not CM.in_collision(qb) and not CM.segment_free(qa, qb)[0]:
            out.append((qa, qb))
    return out


def q2_region(q2):
    """For q2 in +-pi: 0 or 1 = which side of the floor band (upper arm pointing down,
    q2 in ~(0.2, 2.9) rad) the configuration is on. A HEURISTIC label (threshold pi/2),
    not a proof: the argument is that the upper arm pointing down always hits the floor."""
    return int(q2 > np.pi / 2)


N = 50
win = np.column_stack([np.full(6, -np.pi), np.full(6, np.pi)])
win[1] = [-np.pi, 0.0]
ok, t_plan, t_short, L0, L1, n0, n1, iters, fails = [], [], [], [], [], [], [], [], []
for k, (qa, qb) in enumerate(sample_pairs(win, N)):
    r = np.random.default_rng(k)
    res = rrt_connect(CM, qa, qb, LIM, r, step=0.3, max_iters=3000, max_time=10.0)
    ok.append(res.ok)
    if not res.ok:
        fails.append(res.reason)
        continue
    t0 = time.perf_counter()
    s = shortcut(CM, res.path, r)
    t_short.append(time.perf_counter() - t0)
    t_plan.append(res.time_s)
    iters.append(res.iterations)
    L0.append(path_length(res.path)), L1.append(path_length(s)), n0.append(len(res.path)), n1.append(len(s))
t_plan, t_short, L0, L1 = map(np.array, (t_plan, t_short, L0, L1))
t_total = t_plan + t_short
lines += ["", f"== RRT-Connect benchmark: {N} random collision-free start/goal pairs, direct segment blocked; "
              "joints in +-pi, shoulder lift in [-pi, 0]; step 0.3 rad, budget 3000 iterations, seed = pair index ==",
          f"success {sum(ok)}/{N} ({100 * np.mean(ok):.0f} %)" + (f"; failures: {fails}" if fails else ""),
          f"planning time RRT (s): median {np.median(t_plan):.3f}, p95 {np.percentile(t_plan, 95):.3f}, "
          f"max {t_plan.max():.3f}; iterations median {np.median(iters):.0f}, max {max(iters)}",
          f"shortcutting time (s): median {np.median(t_short):.3f}, p95 {np.percentile(t_short, 95):.3f}; "
          f"RRT + shortcut: median {np.median(t_total):.3f}, p95 {np.percentile(t_total, 95):.3f}",
          f"path length (rad, joint-space L2): before median {np.median(L0):.2f} / mean {L0.mean():.2f}, "
          f"after median {np.median(L1):.2f} / mean {L1.mean():.2f}; ratio after/before median "
          f"{np.median(L1 / L0):.2f}, min {np.min(L1 / L0):.2f}",
          f"waypoints: before median {np.median(n0):.0f}, after median {np.median(n1):.0f}"]

M = 16
win_all = np.column_stack([np.full(6, -np.pi), np.full(6, np.pi)])
res_all = []
for k, (qa, qb) in enumerate(sample_pairs(win_all, M)):
    res = rrt_connect(CM, qa, qb, LIM, np.random.default_rng(1000 + k), step=0.3, max_iters=1000)
    res_all.append((res.ok, q2_region(qa[1]) != q2_region(qb[1]), res.time_s))
cross = [c for _, c, _ in res_all]
fail_t = [t for o, _, t in res_all if not o]
lines += [f"unrestricted q2 in +-pi, {M} pairs, budget 1000 iterations: success {sum(o for o, _, _ in res_all)}/{M}; "
          f"{sum(cross)} pairs have start and goal on opposite sides of the floor band (heuristic label q2 > pi/2: "
          f"no path expected within +-2 pi), failures among them {sum(1 for o, c, _ in res_all if c and not o)}/{sum(cross)}, "
          f"failures elsewhere {sum(1 for o, c, _ in res_all if not c and not o)}"
          + (f"; a failure returns after {np.median(fail_t):.1f} s (median)" if fail_t else "")]

# --- 3. the demo cycle: park -> measurement (around the wall) -> seam --------------------
taught = teach_path(T_BASE_PARTREF, taught_waypoints_in_base(), WAYPOINT_NAMES)
res = correct_path(T_BASE_PARTREF, taught, Q_MEAS, dh=DH, joint_limits=LIM, T_flange_tool=T_FLANGE_TOOL)
transfer = rrt_connect(CM, Q_PARK, Q_MEAS, LIM, np.random.default_rng(0))
short = shortcut(CM, transfer.path, np.random.default_rng(0))
plan_meas = plan_motion(CM, Q_PARK, [Q_MEAS], LIM, seed=0)
plan_seam = plan_motion(CM, Q_MEAS, res.q_path, LIM, seed=0)
traj1 = waypoints(Q_PARK, plan_meas.waypoints, UR5E_LIMITS)
traj2 = waypoints(Q_MEAS, plan_seam.waypoints, UR5E_LIMITS)
_, q1, _, _ = sample_fixed_rate(traj1, 0.008)
t2, q2, _, _ = sample_fixed_rate(traj2, 0.008)
on_seam = t2 > traj2.parts[0].duration  # after measurement -> approach: the process path (tool may touch)
clear = np.array([CM.clearance(q).distance for q in np.vstack([q1, q2[~on_seam]])]
                 + [CM.clearance(q, process=True).distance for q in q2[on_seam]])
lines += ["", "== Demo cycle: park -> measurement pose (direct line blocked by the fixture) -> seam ==",
          f"direct park->measurement: {CM.path_free([Q_PARK, Q_MEAS])[1]}",
          f"RRT: {transfer.iterations} iterations, {transfer.time_s * 1e3:.0f} ms, {len(transfer.path)} waypoints, "
          f"{path_length(transfer.path):.2f} rad -> shortcut {len(short)} waypoints, {path_length(short):.2f} rad "
          f"(straight line would be {path_length([Q_PARK, Q_MEAS]):.2f} rad)",
          f"plan_motion: park->measurement transfer = {plan_meas.transfer}, measurement->approach = {plan_seam.transfer}; "
          f"timed (S-curve, stop at waypoints): {traj1.duration:.2f} s + {traj2.duration:.2f} s",
          f"min clearance over all {len(clear)} 8-ms setpoints: {clear.min() * 1e3:.1f} mm (margin {MARGIN * 1e3:.0f} mm)"]

# --- 4. images ------------------------------------------------------------------------------
def box_marker(b, rgba):
    return dict(type="box", size=b.half, pos=b.T_base_box.t, mat=b.T_base_box.R, rgba=rgba)


def capsule_markers(q, rgba=(1.0, 0.2, 0.2, 0.35)):
    Fq = fk_frames(q, DH)
    out = []
    for c in UR5E_CAPSULES:
        p0 = Fq[c.link][:3, :3] @ c.p0 + Fq[c.link][:3, 3]
        p1 = Fq[c.link][:3, :3] @ c.p1 + Fq[c.link][:3, 3]
        ax = p1 - p0
        L = np.linalg.norm(ax)
        z = ax / L if L > 1e-9 else np.array([0.0, 0.0, 1.0])
        x = np.cross(z, [1.0, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1.0, 0])
        x /= np.linalg.norm(x)
        out.append(dict(type="capsule", size=[c.r, L / 2, 0], pos=(p0 + p1) / 2,
                        mat=np.column_stack([x, np.cross(z, x), z]), rgba=rgba))
    return out


obst = [box_marker(BOXES[0], (0.6, 0.6, 0.65, 1)), box_marker(BOXES[1], (0.9, 0.6, 0.2, 1))]
imgs = []
for qq in (Q_PARK, np.array([0.3, -1.0, 1.2, -0.5, 0.7, 0.2])):
    scene.set_joints(qq)
    imgs.append(scene.render(480, 400, azimuth=200, elevation=-20, distance=1.6, lookat=(0, 0.1, 0.35),
                             show_frames=False))
    imgs.append(scene.render(480, 400, azimuth=200, elevation=-20, distance=1.6, lookat=(0, 0.1, 0.35),
                             show_frames=False, markers=capsule_markers(qq)))
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, img, title in zip(axs, imgs, ["park: meshes", "park: + capsules", "random q: meshes", "random q: + capsules"]):
    ax.imshow(img), ax.set_title(title, fontsize=9), ax.axis("off")
fig.suptitle("Collision capsules (red, translucent) fitted around the Menagerie UR5e meshes", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "capsules_vs_meshes.png", dpi=100)
plt.close(fig)

def tool_marker(q):
    F6 = fk_frames(q, DH)[-1]
    tip = F6[:3, :3] @ T_FLANGE_TOOL.t + F6[:3, 3]
    return dict(type="capsule", size=[0.01, np.linalg.norm(T_FLANGE_TOOL.t) / 2, 0], pos=(F6[:3, 3] + tip) / 2,
                mat=F6[:3, :3], rgba=(0.2, 0.8, 0.4, 1))


frames, ts = [], []
for traj, tag, tfs in ((traj1, "park -> meas", np.linspace(0, traj1.duration, 5)),
                       (traj2, "meas -> seam", np.linspace(0, traj2.duration, 3)[1:])):
    for tf in tfs:
        qf = traj.sample(tf)[0][0]
        scene.set_joints(qf)
        frames.append(scene.render(400, 340, azimuth=155, elevation=-8, distance=2.0, lookat=(0.15, 0.3, 0.3),
                                   show_frames=False, markers=obst + [tool_marker(qf)]))
        ts.append(f"{tag}  t = {tf:.2f} s, clearance {CM.clearance(qf, process=tag.startswith("meas")).distance * 1e3:.0f} mm")
fig, axs = plt.subplots(1, len(frames), figsize=(3.2 * len(frames), 3.0))
for ax, img, title in zip(axs, frames, ts):
    ax.imshow(img), ax.set_title(title, fontsize=8), ax.axis("off")
fig.suptitle("Over the fixture wall (grey, 0.5 m): park -> measurement pose (RRT-Connect + shortcut), "
             "then the guided seam on the part (orange); green = 10 cm tool", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "park_to_seam_mujoco.png", dpi=100)
plt.close(fig)

(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
