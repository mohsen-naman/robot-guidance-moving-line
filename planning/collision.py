"""Collision model of the UR5e: capsules on the links, boxes + a floor plane as obstacles.

Geometry
- Each link is 1 to 3 capsules (segment p0-p1 + radius r) fixed in its DH link frame
  (frame k = output of fk_frames, k = 0 base .. 6 flange). The capsules were
  fitted to the MuJoCo Menagerie meshes in those frames: every mesh vertex lies
  inside its link's capsule (tests/test_collision.py re-checks this against the
  meshes). They are conservative: a capsule is never thinner than the mesh,
  and is up to a few cm fatter where it must also swallow a housing.
- A tool (from T_flange_tool) is one more thin capsule on frame 6.
- At run time each capsule is covered by a chain of spheres: spacing h <= r/2,
  radius R = sqrt(r^2 + (h/2)^2) <= 1.031 r, which contains the whole capsule (a
  superset, so the check stays conservative). Spheres make every test a point distance.

Checks (all in the "base" frame, metres)
- obstacles: signed distance from each sphere centre to each box, minus R;
- floor: z - R (every link except the base, which stands on it);
- self: sphere pairs of non-adjacent links (|i - j| >= 2), minus pairs that the
  UR geometry keeps apart (see SELF_PAIRS_SKIPPED).
A configuration is in collision if the smallest clearance is < margin.

Edge (segment) checking: the classic bug is checking a joint-space segment at
a fixed joint step. We sample so that NO sphere centre moves more than
`resolution` (default = margin) between two samples:
    |dp| <= sum_i rho_i |dq_i| / n,  rho_i = max distance of any sphere centre
    distal to joint i from the joint-i axis (bounded with the DH lengths).
Every configuration between two checked samples is then within resolution/2 of
one of them, so the true clearance stays >= margin - resolution/2 = margin/2 > 0.
"""

from typing import NamedTuple

import numpy as np

from core.transforms import Pose
from core.ur5e import DH, fk_frames

LINK_NAMES = ("base", "shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3", "tool")
TOOL = 7  # index of the tool in LINK_NAMES (rigid on DH frame 6)


class Capsule(NamedTuple):
    link: int        # DH frame index the capsule is fixed in (0 = base .. 6 = flange)
    p0: tuple        # segment end points in that frame (m)
    p1: tuple
    r: float         # radius (m)


# Fitted to the Menagerie UR5e meshes in the frames of MENAGERIE_UR5E_DH: a
# small search over segment end points minimising the radii, each vertex
# assigned to one capsule of its link; radii rounded up + 1 mm. Upper arm and
# forearm get 3 capsules (housing, tube, housing): one fat capsule (r = 9 cm)
# made the forearm "touch" wrist 2 in every configuration.
UR5E_CAPSULES = (
    Capsule(0, (0.0, 0.0, 0.040), (0.0, 0.0, 0.040), 0.087),        # base (a sphere)
    Capsule(1, (0.0, -0.001, 0.002), (0.0, -0.001, 0.013), 0.088),  # shoulder housing
    Capsule(2, (0.426, 0.0, 0.059), (0.424, 0.0, 0.199), 0.062),    # upper arm: shoulder housing
    Capsule(2, (0.033, 0.0, 0.138), (0.399, 0.0, 0.138), 0.060),    # upper arm: tube
    Capsule(2, (0.0, 0.0, 0.081), (0.003, 0.0, 0.209), 0.063),      # upper arm: elbow housing
    Capsule(3, (0.371, 0.002, 0.007), (0.392, 0.0, 0.054), 0.061),  # forearm: elbow housing
    Capsule(3, (0.050, 0.0, 0.008), (0.360, 0.0, 0.007), 0.050),    # forearm: tube
    Capsule(3, (0.002, 0.0, -0.024), (0.005, -0.002, 0.106), 0.043),  # forearm: wrist-1 housing
    Capsule(4, (0.0, -0.031, 0.004), (0.0, -0.003, 0.004), 0.068),  # wrist 1
    Capsule(5, (0.0, 0.004, -0.016), (0.0, 0.004, 0.012), 0.059),   # wrist 2
    Capsule(6, (0.0, -0.006, -0.029), (0.0, 0.001, -0.029), 0.044),  # wrist 3 (flange)
)

# Non-adjacent link pairs NOT checked (MoveIt's setup assistant builds the same
# kind of "allowed collision matrix"): forearm / wrist 2 and wrist 1 / wrist 3,
# each joined through one 0.1 m wrist link. The real meshes do not meet (UR
# wrists turn freely), but our padded capsules overlap by 1-2 cm in some
# configurations, which would block legal motion. Wrist folding back onto the
# arm is still caught: forearm vs wrist 3 and tool, upper arm vs wrists,
# shoulder/base vs everything distal.
SELF_PAIRS_SKIPPED = frozenset({(3, 5), (4, 6)})
# One CAPSULE pair (indices in UR5E_CAPSULES): the base sphere vs the upper arm's
# shoulder housing. The housing lies on the q2 axis and the base sphere on the q1
# axis, so their distance is constant (padded overlap ~14 mm) for every q. The rest
# of the upper arm IS checked against the base (it meets it pointing down, q2 ~ pi/2),
# so this does not depend on the floor check being on.
SELF_CAPSULES_SKIPPED = frozenset({(0, 2)})


class Box(NamedTuple):
    """Oriented box obstacle: T_base_box (frames "base" -> name), half sizes (m)."""
    name: str
    T_base_box: Pose
    half: np.ndarray
    tool_may_touch: bool = False  # the workpiece: the TCP touches it, but ONLY on the process path


class Clearance(NamedTuple):
    distance: float  # smallest surface-to-surface distance (m), negative = penetration
    what: str        # e.g. "forearm vs fixture"


def _sphere_chain(p0, p1, r, h):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / h)) + 1)
    step = np.linalg.norm(p1 - p0) / max(n - 1, 1)
    R = np.sqrt(r * r + (step / 2) ** 2)  # covers the capsule between two centres
    return np.linspace(p0, p1, n), np.full(n, R)


def box_signed_distance(points, box: Box) -> np.ndarray:
    """Signed distance (m) from base-frame points (n, 3) to the box; < 0 inside."""
    T = box.T_base_box
    if T.parent != "base":
        raise ValueError(f"box pose must be T_base_{box.name}, got T_{T.parent}_{T.child}")
    p = (np.asarray(points, float) - T.t) @ T.R  # into the box frame: R^T (p - t)
    d = np.abs(p) - box.half
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(d.max(axis=1), 0.0)
    return outside + inside


class CollisionModel:
    """Clearance of a UR5e configuration to boxes, the floor and itself."""

    def __init__(self, dh: DH, boxes=(), *, margin: float = 0.02, floor_z: float | None = 0.0,
                 T_flange_tool: Pose | None = None, tool_radius: float = 0.01,
                 capsules=UR5E_CAPSULES, resolution: float | None = None):
        if margin < 0:
            raise ValueError("margin must be >= 0")
        self.dh, self.boxes, self.margin, self.floor_z = dh, tuple(boxes), float(margin), floor_z
        # Max sphere-centre motion between two edge samples; default = margin.
        self.resolution = float(resolution if resolution is not None else max(margin, 1e-3))
        caps = list(capsules)
        if T_flange_tool is not None:
            if (T_flange_tool.parent, T_flange_tool.child) != ("flange", "tool"):
                raise ValueError("T_flange_tool must be T_flange_tool")
            caps.append(Capsule(TOOL, (0.0, 0.0, 0.0), tuple(T_flange_tool.t), tool_radius))
        c, R, link, cap_id = [], [], [], []
        for k, cap in enumerate(caps):
            ci, Ri = _sphere_chain(cap.p0, cap.p1, cap.r, h=cap.r / 2)  # R <= 1.031 r
            c.append(ci), R.append(Ri), link.extend([cap.link] * len(ci)), cap_id.extend([k] * len(ci))
        self.c_local = np.vstack(c)            # (n, 3) centres in their link frame
        self.R = np.concatenate(R)             # (n,) sphere radii
        self.link = np.array(link)             # (n,) link index, TOOL for the tool
        self.frame = np.minimum(self.link, 6)  # DH frame each sphere rides on
        i, j = np.triu_indices(len(self.R), k=1)
        li, lj = np.minimum(self.link[i], self.link[j]), np.maximum(self.link[i], self.link[j])
        keep = np.abs(self.frame[i] - self.frame[j]) >= 2  # non-adjacent (tool = frame 6)
        keep &= ~np.array([(a, b) in SELF_PAIRS_SKIPPED for a, b in zip(li, lj)], dtype=bool)
        if capsules is UR5E_CAPSULES:
            ci, cj = np.array(cap_id)[i], np.array(cap_id)[j]
            keep &= ~np.array([(a, b) in SELF_CAPSULES_SKIPPED for a, b in zip(ci, cj)], dtype=bool)
        self.pair_i, self.pair_j = i[keep], j[keep]
        self.rho = self._lever_arms()

    def _lever_arms(self) -> np.ndarray:
        """rho_i (m): upper bound of the distance of any sphere centre moved by joint i
        from the joint-i axis (through the origin of frame i-1), for ALL q.
        |o_k - o_{k-1}| = sqrt(a_k^2 + d_k^2) (z_{k-1} is perpendicular to x_k)."""
        seg = np.hypot(self.dh.a, self.dh.d)  # length between frame origins k-1 -> k
        rho = np.zeros(6)
        for i in range(1, 7):  # joint i moves frames i..6
            m = self.frame >= i
            reach = np.cumsum(seg[i - 1:])[self.frame[m] - i]  # |o_k - o_{i-1}| bound
            rho[i - 1] = np.max(reach + np.linalg.norm(self.c_local[m], axis=1))
        return rho

    def spheres(self, q) -> np.ndarray:
        """Sphere centres (n, 3) in the base frame for joints q."""
        F = np.array(fk_frames(q, self.dh))[self.frame]  # (n, 4, 4)
        return np.einsum("nij,nj->ni", F[:, :3, :3], self.c_local) + F[:, :3, 3]

    def clearance(self, q, process: bool = False) -> Clearance:
        """Smallest clearance (m) and the pair that sets it.

        process=True: the tool may touch boxes marked tool_may_touch (the seam on
        the part). Every other motion (transfer, RRT) must keep the tool clear too.
        """
        p = self.spheres(q)
        best = Clearance(np.inf, "")
        for box in self.boxes:
            d = box_signed_distance(p, box) - self.R
            if process and box.tool_may_touch:
                d[self.link == TOOL] = np.inf
            k = int(np.argmin(d))
            if d[k] < best.distance:
                best = Clearance(float(d[k]), f"{LINK_NAMES[self.link[k]]} vs {box.name}")
        if self.floor_z is not None:
            d = p[:, 2] - self.floor_z - self.R
            d[self.link == 0] = np.inf  # the base stands on the floor
            k = int(np.argmin(d))
            if d[k] < best.distance:
                best = Clearance(float(d[k]), f"{LINK_NAMES[self.link[k]]} vs floor")
        if len(self.pair_i):
            d = (np.linalg.norm(p[self.pair_i] - p[self.pair_j], axis=1)
                 - self.R[self.pair_i] - self.R[self.pair_j])
            k = int(np.argmin(d))
            if d[k] < best.distance:
                a, b = self.link[self.pair_i[k]], self.link[self.pair_j[k]]
                best = Clearance(float(d[k]), f"{LINK_NAMES[a]} vs {LINK_NAMES[b]} (self)")
        return best

    def in_collision(self, q, process: bool = False) -> bool:
        return self.clearance(q, process).distance < self.margin

    def edge_samples(self, q0, q1) -> int:
        """Number of intervals n so that no sphere centre moves more than resolution per interval."""
        sweep = float(self.rho @ np.abs(np.asarray(q1, float) - np.asarray(q0, float)))
        return max(1, int(np.ceil(sweep / self.resolution)))

    def segment_free(self, q0, q1, process: bool = False) -> tuple[bool, float | None]:
        """Check the straight joint-space segment q0 -> q1 (both ends included).

        Samples k/n, k = 0..n, n = edge_samples(q0, q1), visited coarse to fine
        (k = 0, then strides n/2, n/4, ... by the lowest set bit of k) so a blocked
        segment is usually rejected after a few samples, not after a scan.
        Returns (free, s_hit): s_hit in [0, 1] is a colliding sample, None if free.
        """
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = self.edge_samples(q0, q1)
        for k in sorted(range(n + 1), key=lambda k: -(k & -k) if k else -(1 << 62)):
            s = k / n
            if self.in_collision(q0 + s * (q1 - q0), process):
                return False, s
        return True, None

    def path_free(self, path, process: bool = False) -> tuple[bool, str]:
        """Check every segment of a joint path (m, 6). Returns (free, reason).
        process=True for the process (seam) path only: see clearance()."""
        path = np.atleast_2d(np.asarray(path, float))
        if len(path) == 0:
            return False, "empty path"
        if len(path) == 1:
            c = self.clearance(path[0], process)
            return (False, f"waypoint 0 in collision: {c.what}") if c.distance < self.margin else (True, "ok")
        for k in range(len(path) - 1):
            ok, s = self.segment_free(path[k], path[k + 1], process)
            if not ok:
                q = path[k] + s * (path[k + 1] - path[k])
                c = self.clearance(q, process)
                return False, (f"segment {k}->{k + 1}: a sample at s={s:.2f} is in collision: {c.what} "
                               f"(clearance {c.distance * 1e3:.0f} mm < margin {self.margin * 1e3:.0f} mm)")
        return True, "ok"
