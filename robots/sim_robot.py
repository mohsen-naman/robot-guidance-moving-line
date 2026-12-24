"""Adapter (a): the MuJoCo UR5e of sim/scene.py behind the Robot interface.

Kinematic mode, as in step 2: a target is written straight into qpos (the sim
robot is a perfect position-controlled robot). Time is simulated in lockstep:
our loop sets the pace (clock_owner = "pc"), at the step-7 rate of 8 ms, so the
step-7 TrackingController (cfg.dt = 0.008) runs on it unchanged.

Boundary units are already SI (UR speaks m, rad, rotation vector), so no
brand conversion is needed; the robot's flange pose comes from MuJoCo itself,
not from our FK, so get_tcp_pose is an independent check of fk().
"""

import numpy as np

from control.static_guidance import T_FLANGE_TOOL_NONE
from core.transforms import Pose
from robots.interface import CLOCK_PC, Capabilities, Robot, StreamReport, run_lockstep
from sim.scene import UR5eScene
from trajectories.joint import line

SIM_PERIOD = 0.008  # s, same as control.tracking.DT


class SimRobot(Robot):
    capabilities = Capabilities(
        brand="MuJoCo UR5e (sim)", interface="kinematic qpos write, lockstep",
        boundary_units="m, rad (SI); rotation vector", streaming=True, period_s=SIM_PERIOD,
        clock_owner=CLOCK_PC, stream_target="joints", has_controller_timestamp=False,
        on_miss="wait", miss_note="lockstep: the simulated robot waits for the policy; a cycle slower than the "
                                  "period is counted (a real robot would have missed it)",
        source="simulation (UR5e, kinematic)", moving_line="simulation", moving_line_status="simulation")

    def __init__(self, q0=None, T_flange_tool: Pose = T_FLANGE_TOOL_NONE, scene: UR5eScene | None = None):
        super().__init__()
        self.scene = scene or UR5eScene()
        self.dh, self.joint_limits = self.scene.dh, self.scene.joint_limits
        self.T_flange_tool = T_flange_tool
        self.trace: list[np.ndarray] = []  # every joint vector written (for renders / step 10)
        if q0 is not None:
            self._write(self.check_joints(q0))

    def _write(self, q) -> None:
        self.scene.set_joints(q)
        self.trace.append(np.asarray(q, float).copy())

    def get_joints(self) -> np.ndarray:
        return self.scene.joints()

    def _get_base_flange(self) -> Pose:
        return self.scene.T_base_flange()

    def _send_joints(self, q) -> None:
        # Kinematic sim: play the step-5 S-curve at the stream rate, then land exactly.
        # The move is complete when this returns (so _moving() stays False).
        traj = line(self.get_joints(), q)
        ts = np.arange(SIM_PERIOD, traj.duration, SIM_PERIOD)
        for q_k in (traj.sample(ts)[0] if ts.size else ()):
            self._write(q_k)
        self._write(q)

    def _stream(self, policy, n_cycles: int, resume: bool = False) -> StreamReport:  # lockstep: nothing to carry
        return run_lockstep(self, policy, n_cycles, SIM_PERIOD, self._write)
