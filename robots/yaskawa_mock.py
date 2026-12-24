"""Yaskawa-like mocks (step 9b), on the shared mock base. Facts: public sources, tagged as in robots/brand_mock.py.

Pose format: [X Y Z mm, Rx Ry Rz deg], R = Rz(Rz) Ry(Ry) Rx(Rx) (S-3p, Basler):
the same Z-Y-X product as FANUC WPR, in the same order (core.brand_formats.to_yaskawa).
Joints: deg on our wire [A] (a real YRC1000 speaks encoder PULSES per axis).

1. YaskawaMessagingRobot, static: MotoPlus and Ethernet messaging (S).
   MOVJ to joints or MOVL to a pose, one message each, PC-paced.
2. YaskawaIncrementRobot, streaming. MotoPlus runs inside the controller's
   4 ms interpolation cycle (S: Yaskawa KB, 4 ms default; "inside the cycle" [A]).
   The remote-motion API production systems use is NOT public: candidates are
   mpExRcsIncrementMove and mpMeiPutCorrPath (S: Yaskawa KB). We model an
   IncrementMove-like mode [A]: every cycle we send a small Cartesian INCREMENT
   that the robot adds to its COMMAND pose. A late increment is not applied (the
   robot holds) [A]; our adapter stops after 25 misses in a row (100 ms) [A].
   THE RULE: compute each increment from the controller's COMMAND pose
   (`cmd_pos`), never from the feedback pose (`pos`) and never from our own
   running sum. Feedback lags the command by a few cycles (servo lag): an
   increment built from feedback re-asks for the lag every cycle, so the command
   runs past the target (integral action on a delayed signal: overshoot,
   oscillation). A running sum would keep a dropped increment lost for ever.
   `feedback_lag_cycles` (default 0) makes the feedback lag, to show it.
   Moving-line status: candidate [A] (the remote-motion API is not public), not a
   validated moving-line route.
"""

from collections import deque

import numpy as np

from core.brand_formats import from_yaskawa, from_yaskawa_increment, to_yaskawa, to_yaskawa_increment
from core.transforms import Pose
from core.ur5e import fk, ik_closest
from robots.interface import CLOCK_PC, CLOCK_ROBOT, Capabilities
from robots.mock_base import FakeController, MockRobot, StreamingMockRobot, hold_limit

YASKAWA_PERIOD = 0.004  # s, default interpolation clock (S: Yaskawa KB)
YASKAWA_SOURCE = ("S: Yaskawa docs (YRC1000, MotoPlus + Ethernet), Yaskawa KB (4 ms, remote motion APIs); "
                  "S-3p: Basler (Rx Ry Rz); [A] increment mode and API, joints in deg")
YASKAWA_MOVING = "candidate [A]: remote-motion API not public (S: Yaskawa KB), not a validated moving-line route"


class FakeYaskawaController(FakeController):
    """{"type": "MOVJ", "deg": [deg]} or {"type": "MOVL", "pos": [X Y Z mm, Rx Ry Rz deg]}."""

    NAME = "Yaskawa"
    JOINT_MSG, JOINT_KEY = "MOVJ", "deg"
    POSE_MSG, POSE_KEY = "MOVL", "pos"
    pose_to_wire, pose_from_wire = staticmethod(to_yaskawa), staticmethod(from_yaskawa)


class FakeYaskawaIncrementController(FakeYaskawaController):
    NAME = "MotoPlus increment"
    PERIOD_S = YASKAWA_PERIOD
    STAMP, STAMP_TO_S = "tick", YASKAWA_PERIOD
    STATE_JOINTS, STATE_POSE = "deg", "pos"   # FEEDBACK joints and pose; the command pose is "cmd_pos"

    def __init__(self, q0_deg, limits_deg, dh, feedback_lag_cycles: int = 0):
        super().__init__(q0_deg, limits_deg, dh)
        if feedback_lag_cycles < 0:
            raise ValueError("feedback_lag_cycles must be >= 0")
        self.lag = int(feedback_lag_cycles)
        self.cmd_log: list[np.ndarray] = []   # command flange position (m) after every cycle

    def stream_start(self) -> None:
        self._pipe = deque([self.cmd_deg.copy()] * self.lag)  # servo lag: feedback = command `lag` cycles ago
        self.cmd_log = [fk(np.deg2rad(self.cmd_deg), self.dh).t]

    def state_msg(self) -> dict:
        return {**super().state_msg(), "cmd_pos": to_yaskawa(fk(np.deg2rad(self.cmd_deg), self.dh))}

    def command(self, q_deg) -> None:
        if q_deg is not None:
            self.cmd_deg = self.target_deg = np.asarray(q_deg, float).copy()
        self._pipe.append(self.cmd_deg.copy())
        self.joints_deg = self._pipe.popleft()
        self.cmd_log.append(fk(np.deg2rad(self.cmd_deg), self.dh).t)

    def apply(self, reply: dict, log: dict):
        d_t, d_R = from_yaskawa_increment(reply["incr"])
        T_cmd = fk(np.deg2rad(self.cmd_deg), self.dh)  # the increment is added to the COMMAND pose
        return np.rad2deg(ik_closest(Pose(d_R @ T_cmd.R, T_cmd.t + d_t, "base", "flange"),
                                     np.deg2rad(self.cmd_deg), self.dh))


class YaskawaMessagingRobot(MockRobot):
    controller_cls = FakeYaskawaController
    capabilities = Capabilities(
        brand="Yaskawa-MotoPlus-like mock", interface="MotoPlus/Ethernet-like messages (MOVJ / MOVL)",
        boundary_units="mm; Rx Ry Rz deg, R = Rz Ry Rx; joints deg [A] (real: pulses)", streaming=False,
        period_s=None, clock_owner=CLOCK_PC, stream_target=None, source=YASKAWA_SOURCE,
        moving_line=YASKAWA_MOVING, moving_line_status="candidate")


class YaskawaIncrementRobot(StreamingMockRobot):
    """increment_from="command" (right) or "feedback" (WRONG, kept only to show the overshoot in a test)."""

    controller_cls = FakeYaskawaIncrementController

    def __init__(self, q0, *args, increment_from: str = "command", **kw):
        if increment_from not in ("command", "feedback"):
            raise ValueError(f"increment_from must be 'command' or 'feedback', got {increment_from!r}")
        super().__init__(q0, *args, **kw)
        self.increment_from = increment_from

    capabilities = Capabilities(
        brand="Yaskawa-increment-like mock", interface="IncrementMove-like 4 ms Cartesian increments [A]",
        boundary_units="mm; Rx Ry Rz deg, R = Rz Ry Rx; joints deg [A] (real: pulses)", streaming=True,
        period_s=YASKAWA_PERIOD, clock_owner=CLOCK_ROBOT, stream_target="pose_increment", on_miss="hold",
        max_consecutive_misses=hold_limit(YASKAWA_PERIOD),
        miss_note="a late increment is not applied: the robot holds its command pose [A]; the next increment "
                  "is computed from the controller's COMMAND pose, so nothing is lost; our adapter stops after "
                  "25 (100 ms) [A]",
        has_controller_timestamp=False, source=YASKAWA_SOURCE, moving_line=YASKAWA_MOVING,
        moving_line_status="candidate")

    def encode(self, target, msg: dict, q_measured) -> dict:
        T_want = self.target_flange(target)
        # Increment from the controller's COMMAND pose: not from feedback (lags the command:
        # re-asks for the lag every cycle -> overshoot), not from our own running sum (a dropped
        # increment would leave a permanent offset).
        T_cmd = from_yaskawa(msg["cmd_pos" if self.increment_from == "command" else "pos"], "base", "flange")
        return {"incr": to_yaskawa_increment(T_want.t - T_cmd.t, T_want.R @ T_cmd.R.T)}
