"""The demo cell used from step 4 on: camera mount, part, taught path, measurement pose.

All values are GROUND TRUTH of the simulation. Guidance code only sees what a
real line would give it: robot joints/FK, camera measurements, a calibrated X.

Frames: "base" (DH base = MuJoCo world here), "flange", "camera", "part"
(origin at the centre of the part's top face, z up), "tool" (TCP).
"""

import numpy as np

from core.transforms import Pose, rotvec_to_matrix
from core.ur5e import ik_closest
from sim.scene import MENAGERIE_UR5E_DH

# Same camera bracket as step 3: 7 cm off the flange axis, 5 cm out, ~86 deg yaw.
X_TRUE = Pose(rotvec_to_matrix([0.05, -0.1, 1.5]), [0.03, -0.07, 0.05], "flange", "camera")
# A 10 cm straight tool (probe / dispenser nozzle) along flange z.
T_FLANGE_TOOL = Pose(np.eye(3), [0.0, 0.0, 0.10], "flange", "tool")

PART_SIZE = np.array([0.20, 0.12, 0.04])  # m, box x/y/z; part frame on the top face centre
# Reference placement when the path was taught: on the floor plane, yawed 0.3 rad.
T_BASE_PARTREF = Pose(rotvec_to_matrix([0.0, 0.0, 0.3]), [0.5, 0.15, PART_SIZE[2]], "base", "part")

# Taught waypoints, given in the part frame (tool z pointing down into the part):
# approach above the seam, 4 points along a seam on the top face, retract.
_DOWN = rotvec_to_matrix([np.pi, 0.0, 0.0])
WAYPOINT_NAMES = ("approach", "seam1", "seam2", "seam3", "seam4", "retract")
_WAYPOINT_XYZ = ([-0.06, 0.03, 0.10], [-0.06, 0.03, 0.0], [-0.02, 0.03, 0.0],
                 [0.02, 0.03, 0.0], [0.06, 0.03, 0.0], [0.06, 0.03, 0.10])
T_PART_TOOL_TAUGHT = tuple(Pose(_DOWN, p, "part", "tool") for p in _WAYPOINT_XYZ)

# Classic UR "home" (elbow up, wrist down) used to seed the measurement pose IK.
Q_HOME = np.radians([-180.0, -90.0, 90.0, -90.0, -90.0, 0.0])
# Measurement pose: flange 0.45 m above the reference part, pointing down, so the
# (slightly tilted, offset) camera looks at the part from ~0.4 m.
T_BASE_FLANGE_MEASURE = Pose(_DOWN, T_BASE_PARTREF.t + [0.0, 0.0, 0.45], "base", "flange")


def measurement_joints(dh=MENAGERIE_UR5E_DH) -> np.ndarray:
    """Joints of the measurement pose (closest IK solution to Q_HOME)."""
    return ik_closest(T_BASE_FLANGE_MEASURE, Q_HOME, dh)


def taught_waypoints_in_base() -> list[Pose]:
    """What the operator jogged to at teach time: T_base_tool_k = T_base_partref @ T_part_tool_k."""
    return [T_BASE_PARTREF @ T for T in T_PART_TOOL_TAUGHT]


def random_part_pose(rng: np.random.Generator, T_base_partref: Pose = T_BASE_PARTREF, xy: float = 0.05,
                     yaw: float = np.radians(15.0), tilt: float = np.radians(2.0)) -> Pose:
    """Where the part lands this cycle: a uniform shift/yaw/tilt in the part frame of the reference."""
    r = [rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(-yaw, yaw)]
    d = Pose(rotvec_to_matrix(r), [rng.uniform(-xy, xy), rng.uniform(-xy, xy), 0.0], "part", "part")
    return T_base_partref @ d


# --- Step 6: obstacles of the cell (ground truth; step 10 reuses them) ---------------
# Where the robot waits between cycles: the home pose turned 90 deg about the base,
# so the arm is out of the camera's way and on the far side of the fixture wall.
Q_PARK = Q_HOME + np.radians([90.0, 0.0, 0.0, 0.0, 0.0, 0.0])
# A fixture wall standing on the floor between the park pose and the part: 0.50 m
# tall, 0.30 m long, 4 cm thick, its long side pointing away from the base.
FIXTURE_HALF = np.array([0.15, 0.02, 0.25])
FIXTURE_YAW = np.radians(65.0)
T_BASE_FIXTURE = Pose(rotvec_to_matrix([0.0, 0.0, FIXTURE_YAW]),
                      [0.55 * np.cos(FIXTURE_YAW), 0.55 * np.sin(FIXTURE_YAW), FIXTURE_HALF[2]], "base", "fixture")
FLOOR_Z = 0.0  # the table/floor plane the robot and the part stand on (base frame)


def cell_obstacles(T_base_part: Pose = T_BASE_PARTREF):
    """Boxes for planning.collision: the fixture wall and the part (at its MEASURED pose).

    The part frame sits on the top-face centre, so the box centre is half a height
    below it. The tool may touch the part (that is the process); the arm may not.
    """
    from planning.collision import Box  # local import: sim/ does not depend on planning/ otherwise
    T_part_partbox = Pose(np.eye(3), [0.0, 0.0, -PART_SIZE[2] / 2], "part", "part_box")
    return (Box("fixture", T_BASE_FIXTURE, FIXTURE_HALF),
            Box("part", T_base_part @ T_part_partbox, PART_SIZE / 2, tool_may_touch=True))


# The hand-eye calibration target lying on the floor (steps 4, 7, 10).
T_BASE_CALTARGET = Pose(rotvec_to_matrix([0.0, 0.0, 0.3]), [0.5, -0.1, 0.0], "base", "target")


def calibrated_mount(seed: int = 0, n: int = 15, spread: float = np.radians(45.0), dh=MENAGERIE_UR5E_DH) -> Pose:
    """A step-3 hand-eye estimate of X (T_flange_camera), as the guidance code would get it.

    Same recipe as steps/04 make_results: n views of a target with a `spread` cone, the
    SimCamera noise, Park-Martin AX = XB. Seeded, so step 7/10 runs are reproducible.
    """
    from calib.hand_eye import calibrate_eye_in_hand, plan_calibration_joints, robot_poses
    from sim.camera import SimCamera
    rng = np.random.default_rng(seed)
    T_bf = robot_poses(plan_calibration_joints(T_BASE_CALTARGET, X_TRUE, n, spread, rng, Q_HOME, dh=dh), dh)
    cam = SimCamera(X_TRUE, T_BASE_CALTARGET, rng=rng)
    return calibrate_eye_in_hand(T_bf, [cam.observe(T) for T in T_bf])
