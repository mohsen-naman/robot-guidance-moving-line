"""UR5e in MuJoCo, kinematic mode: set joint angles, read frames, render.

No dynamics here (no mj_step): we write qpos and let MuJoCo compute the link
poses (mj_forward), so the picture always shows exactly the commanded joints.
Step 10 adds the camera, the part and the control loop on top of this class.

Frames (see steps/02_kinematics/LEARN.md):
- "world"     : MuJoCo world frame.
- "base"      : our DH base frame (core.ur5e). In the Menagerie scene it equals world.
- "base_link" : the MuJoCo body named "base" (the ROS base_link convention, used
                for the meshes). It is turned 180° about z from the DH base: the
                classic ROS `base_link` vs UR `base` trap.
- "flange"    : DH flange = MuJoCo site "attachment_site" (ROS tool0), no offset.

The Menagerie model uses rounded link lengths (d1 = 0.163 instead of 0.1625,
...). FK with those lengths matches MuJoCo to ~1e-15; the official UR5e table
differs from the model by up to ~1.5 mm, which is the size of difference a
real robot's per-unit calibration (calibration.conf) also makes.
"""

from pathlib import Path

import mujoco
import numpy as np

from core.transforms import Pose, rotvec_to_matrix
from core.ur5e import DH, UR5E_DH

REPO = Path(__file__).resolve().parents[1]
SCENE_XML = REPO / "robots" / "ur5e" / "scene.xml"

# DH table of the Menagerie model (read off ur5e.xml body offsets):
#   d1 = 0.163 (shoulder z), a2 = -0.425, a3 = -0.392,
#   d4 = 0.138 - 0.131 + 0.127 = 0.134 (the three y offsets), d5 = d6 = 0.1.
MENAGERIE_UR5E_DH = DH(
    d=(0.163, 0.0, 0.0, 0.134, 0.1, 0.1),
    a=(0.0, -0.425, -0.392, 0.0, 0.0, 0.0),
    alpha=UR5E_DH.alpha,
)

# Joint limits of the Menagerie model (rad), rows in UR joint order. Same as the
# controller (±2π) except the ELBOW: ±π in the model (self-collision). This is
# the one place the sim limits live; tests/test_scene.py pins it to the XML.
# Pass it (with MENAGERIE_UR5E_DH) to every check that runs against the sim.
MENAGERIE_JOINT_LIMITS = np.array([[-2 * np.pi, 2 * np.pi]] * 2 + [[-np.pi, np.pi]]
                                  + [[-2 * np.pi, 2 * np.pi]] * 3)

# Fixed offsets between our frames and the model's (found by comparing FK with
# MuJoCo, then pinned by tests/test_scene.py).
T_BASELINK_BASE = Pose(rotvec_to_matrix([0.0, 0.0, np.pi]), np.zeros(3), "base_link", "base")
# attachment_site IS the flange (identity), kept as an explicit named pose so a
# future model with an offset site only changes this line.
T_FLANGE_SITE = Pose(np.eye(3), np.zeros(3), "flange", "attachment_site")

FLANGE_SITE = "attachment_site"
BASE_BODY = "base"


class UR5eScene:
    """Load the UR5e scene, set joints, read named poses, render images."""

    def __init__(self, xml_path: Path | str = SCENE_XML):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        # Bigger offscreen framebuffer than the 640x480 default, set here so the
        # vendored Menagerie XML stays unmodified.
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, 1280)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, 960)
        self.data = mujoco.MjData(self.model)
        # The kinematic model of THIS scene: use these, not core.ur5e's defaults.
        self.dh = MENAGERIE_UR5E_DH
        self.joint_limits = MENAGERIE_JOINT_LIMITS
        self._site = self.model.site(FLANGE_SITE).id
        self._base = self.model.body(BASE_BODY).id
        # qpos addresses of the 6 arm joints, in UR order (robust if step 10
        # adds free bodies, e.g. a part, before the robot in the qpos vector).
        names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                 "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
        self._qadr = np.array([self.model.joint(n).qposadr[0] for n in names])
        self.set_joints(np.zeros(6))

    def set_joints(self, q) -> None:
        """Kinematic update: write joint angles (rad) and recompute all poses."""
        q = np.asarray(q, dtype=float)
        if q.shape != (6,):
            raise ValueError(f"joint vector must have shape (6,), got {q.shape}")
        self.data.qpos[self._qadr] = q
        mujoco.mj_forward(self.model, self.data)

    def joints(self) -> np.ndarray:
        return self.data.qpos[self._qadr].copy()

    def T_world_base(self) -> Pose:
        """Pose of our DH base in the MuJoCo world (follows the robot if it is moved)."""
        T_world_baselink = Pose(self.data.xmat[self._base].reshape(3, 3),
                                self.data.xpos[self._base], "world", "base_link")
        return T_world_baselink @ T_BASELINK_BASE

    def T_world_flange(self) -> Pose:
        T_world_site = Pose(self.data.site_xmat[self._site].reshape(3, 3),
                            self.data.site_xpos[self._site], "world", "attachment_site")
        return T_world_site @ T_FLANGE_SITE.inv()  # T_world_site @ T_site_flange

    def T_base_flange(self) -> Pose:
        """What the robot controller would report: flange in the DH base frame."""
        return self.T_world_base().inv() @ self.T_world_flange()

    def render(self, width: int = 640, height: int = 480, azimuth: float = 135.0,
               elevation: float = -25.0, distance: float = 2.0,
               lookat=(0.0, 0.0, 0.4), show_frames: bool = True,
               markers=()) -> np.ndarray:
        """Offscreen RGB image (height, width, 3) uint8 of the current state.

        markers: extra visual-only geoms, each a dict with keys type ("sphere",
        "box", "capsule"), size (3,), pos (3,) in WORLD, optional mat (3, 3) and
        rgba (4,). Used to draw parts and waypoints without editing the XML.
        """
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
        cam.lookat[:] = lookat
        opt = mujoco.MjvOption()
        if show_frames:
            # Draw the flange site axes (red x, green y, blue z); the site sits
            # in geom group 4, hidden by default.
            opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            opt.sitegroup[4] = 1
        with mujoco.Renderer(self.model, height=height, width=width) as r:
            r.update_scene(self.data, camera=cam, scene_option=opt)
            for m in markers:
                if r.scene.ngeom >= r.scene.maxgeom:
                    raise ValueError("too many markers for the render scene")
                gtype = getattr(mujoco.mjtGeom, "mjGEOM_" + m["type"].upper())
                mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], gtype, np.asarray(m["size"], float),
                                    np.asarray(m["pos"], float),
                                    np.asarray(m.get("mat", np.eye(3)), float).ravel(),
                                    np.asarray(m.get("rgba", (1, 0, 0, 1)), np.float32))
                r.scene.ngeom += 1
            return r.render()


def mesh_box_distances(boxes, qs, xml_path: Path | str = SCENE_XML) -> np.ndarray:
    """Ground-truth check for planning.collision: per q, the smallest distance (m)
    from any robot MESH to any box, computed by MuJoCo (mj_geomDistance, GJK on
    the convex hull of each mesh piece; < 0 = penetration, capped at 2 m).

    boxes: objects with T_base_box (Pose "base" -> box) and half (3,), e.g.
    planning.collision.Box. In this scene the DH base is the MuJoCo world.
    Convex hulls are a slight over-approximation of a non-convex mesh, so the
    hull distance is <= the true mesh distance.
    """
    spec = mujoco.MjSpec.from_file(str(xml_path))
    for k, b in enumerate(boxes):
        if b.T_base_box.parent != "base":
            raise ValueError("box pose must be T_base_box")
        g = spec.worldbody.add_geom()
        g.name, g.type = f"obstacle_{k}", mujoco.mjtGeom.mjGEOM_BOX
        g.size, g.pos, g.quat = np.asarray(b.half, float), b.T_base_box.t, b.T_base_box.quat  # (w,x,y,z)
    model = spec.compile()
    data = mujoco.MjData(model)
    names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
             "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    qadr = np.array([model.joint(n).qposadr[0] for n in names])
    meshes = [i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
    obst = [model.geom(f"obstacle_{k}").id for k in range(len(boxes))]
    out, fromto = [], np.zeros(6)
    for q in np.atleast_2d(qs):
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        out.append(min(mujoco.mj_geomDistance(model, data, i, j, 2.0, fromto) for i in meshes for j in obst))
    return np.array(out)
