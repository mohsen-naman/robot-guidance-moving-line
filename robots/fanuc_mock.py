"""FANUC-like mocks (step 9b), on the shared mock base. Facts: public sources, tagged as in robots/brand_mock.py.

1. FANUCMessagingRobot, static: User Socket Messaging (R648) (S). One
   position register per message: [X Y Z mm, W P R deg] with R = Rz(R) Ry(P) Rx(W)
   (S-3p, Basler), or joints in deg. Asynchronous, the PC sets the pace.
2. FANUCStreamMotionRobot, streaming: Stream Motion (J519) (S).
   - the ROBOT owns an 8 ms clock (125 Hz) (S: FANUC article);
   - every cycle the robot sends a status packet (sequence number, joints,
     XYZWPR) and takes ONE absolute target, joint OR Cartesian; the format is
     fixed for the session (S-3p, UnderAutomation): a packet in the other
     format is refused and stops the robot;
   - if the position queue underruns (our target is late), the robot stops
     smoothly (S-3p, Phase 6). [A]: we do not model the queue depth, so ONE
     late reply underruns it (max_consecutive_misses = 0), and the smooth stop
     is a linear ramp of the last joint velocity to zero over DECEL_CYCLES.
   The 1 kHz mode (R-50iA with S647) is not modelled.
"""

import numpy as np

from core.brand_formats import from_fanuc, to_fanuc
from robots.interface import CLOCK_PC, CLOCK_ROBOT, Capabilities
from robots.mock_base import FakeController, MockRobot, StreamingMockRobot

STREAM_MOTION_PERIOD = 0.008  # s (S: FANUC article)
DATA_STYLES = ("joint", "cartesian")
FANUC_SOURCE = ("S: FANUC docs (R648 socket messaging; Stream Motion J519 + R632), FANUC article (8 ms); "
                "S-3p: UnderAutomation (absolute joint/Cartesian, fixed per session), Basler (WPR)")


class FakeFANUCController(FakeController):
    """Socket-messaging-like: {"type": "JPOS", "jnt": [deg]} or {"type": "XYZWPR", "pos": [mm, W P R deg]}."""

    NAME = "FANUC"
    JOINT_MSG, JOINT_KEY = "JPOS", "jnt"
    POSE_MSG, POSE_KEY = "XYZWPR", "pos"
    pose_to_wire, pose_from_wire = staticmethod(to_fanuc), staticmethod(from_fanuc)


class FakeFANUCStreamController(FakeFANUCController):
    NAME = "Stream Motion"
    PERIOD_S = STREAM_MOTION_PERIOD
    STAMP, STAMP_TO_S = "seq", STREAM_MOTION_PERIOD
    STATE_JOINTS, STATE_POSE = "jnt", "xyzwpr"
    DECEL_CYCLES = 5                  # [A] length of the smooth stop ramp

    def __init__(self, q0_deg, limits_deg, dh, data_style: str = "joint"):
        super().__init__(q0_deg, limits_deg, dh)
        if data_style not in DATA_STYLES:
            raise ValueError(f"data_style must be one of {DATA_STYLES}, got {data_style!r}")
        self.data_style = data_style  # fixed for the whole session

    def apply(self, reply: dict, log: dict) -> np.ndarray:
        if reply["data_style"] != self.data_style:
            raise ValueError(f"packet data style {reply['data_style']!r}, but this session streams "
                             f"{self.data_style!r} targets (fixed per session)")
        if self.data_style == "joint":
            return self.joints_from_wire(reply["data"])
        return self.ik_deg(from_fanuc(reply["data"], "base", "flange"))

    def miss_stop_reason(self, in_row: int, dt: float, max_misses: int) -> str:
        return (f"Stream Motion: target late ({1e3 * dt:.1f} ms > {1e3 * self.PERIOD_S:g} ms): position queue "
                f"underrun, controlled stop ({in_row} missed > {max_misses} allowed)")

    def controlled_stop(self, log: dict) -> None:
        """Smooth stop: the last joint velocity ramps linearly to zero (the robot does not freeze)."""
        v = self._last_step
        for i in range(1, self.DECEL_CYCLES + 1):
            q = self.joints_deg + v * (self.DECEL_CYCLES - i) / self.DECEL_CYCLES
            self.joints_deg = self.target_deg = np.clip(q, self.limits_deg[:, 0], self.limits_deg[:, 1])
            self.q_log.append(self.joints_deg.copy())


class FANUCMessagingRobot(MockRobot):
    controller_cls = FakeFANUCController
    capabilities = Capabilities(
        brand="FANUC-messaging-like mock", interface="socket messaging (R648-like), one position register per message",
        boundary_units="mm; W P R deg, R = Rz(R) Ry(P) Rx(W); joints deg", streaming=False, period_s=None,
        clock_owner=CLOCK_PC, stream_target=None, source=FANUC_SOURCE, moving_line="documented: Stream Motion streaming, S",
        moving_line_status="documented")


class FANUCStreamMotionRobot(StreamingMockRobot):
    """Stream Motion-like: one absolute target per 8 ms robot cycle, joint or Cartesian for the whole session."""

    controller_cls = FakeFANUCStreamController

    def __init__(self, q0, *args, data_style: str = "joint", **kw):
        super().__init__(q0, *args, data_style=data_style, **kw)
        self.data_style = data_style
        self.capabilities = Capabilities(
            brand=f"FANUC-Stream-Motion-like mock ({data_style})",
            interface=f"Stream Motion-like 8 ms absolute {data_style} targets (+ messages)",
            boundary_units="mm; W P R deg, R = Rz(R) Ry(P) Rx(W); joints deg", streaming=True,
            period_s=STREAM_MOTION_PERIOD, clock_owner=CLOCK_ROBOT,
            stream_target="joints" if data_style == "joint" else "pose",
            on_miss="stop", max_consecutive_misses=0,  # [A] queue depth not modelled: one miss underruns
            miss_note="a late target underruns the position queue: the robot stops smoothly (S-3p); "
                      "queue depth not modelled, one miss underruns it [A]",
            has_controller_timestamp=False, source=FANUC_SOURCE, moving_line="documented: Stream Motion streaming, S",
            moving_line_status="documented")

    def encode(self, target, msg: dict, q_measured) -> dict:
        if self.data_style == "joint":
            return {"data_style": "joint", "data": np.rad2deg(self.target_joints(target, q_measured))}
        return {"data_style": "cartesian", "data": to_fanuc(self.target_flange(target))}
