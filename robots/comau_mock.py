"""COMAU-like mocks (step 9b), on the shared mock base. Facts: public sources, tagged as in robots/brand_mock.py.

!!! The COMAU pose convention is an ASSUMPTION [A]: [X Y Z mm, e1 e2 e3 deg] with
R = Rz(e1) Ry(e2) Rz(e3) (Z-Y-Z). It was NOT verified against a COMAU document,
see core.brand_formats.from_comau and the pinning test. Joints in deg [A].

1. COMAUPDL2Robot, static: "all controllers with PDL2, Read/Write on TCP/IP"
   (S). A PDL2 program reads one POS or JNTP per message, PC-paced.
2. COMAUOpenControllerRobot, streaming: Open Controller is our
   CANDIDATE for moving lines [A], not a validated moving-line route. UDP at 0.4 ms, the external PC needs a
   Linux RTOS (S: Comau OC brochure). Unknown, so ASSUMED [A]: the robot owns
   the clock, we send absolute joint targets, and a late target is not applied
   (the robot holds the last one); our adapter stops after 250 misses (100 ms).
   Our Python loop (p99 ~1.1 ms) cannot serve a 0.4 ms cycle: select_route refuses
   tracking on it unless the loop budget is the step-8 C++ loop.
"""

import numpy as np

from core.brand_formats import from_comau, to_comau
from robots.interface import CLOCK_PC, CLOCK_ROBOT, Capabilities
from robots.mock_base import FakeController, MockRobot, StreamingMockRobot, hold_limit

OC_PERIOD = 0.0004  # s, Open Controller UDP cycle (S: Comau OC brochure)
COMAU_SOURCE = ("S: Comau docs (PDL2 sockets), Comau OC brochure (0.4 ms UDP, Linux RTOS); "
                "[A] Z-Y-Z pose convention NOT verified, joints deg, OC as candidate, clock owner and miss rule")
COMAU_MOVING = "candidate [A]: Open Controller-like stream, not a validated moving-line route"


class FakeCOMAUController(FakeController):
    """PDL2-like: {"type": "JNTP", "deg": [deg]} or {"type": "POS", "pos": [X Y Z mm, e1 e2 e3 deg]}."""

    NAME = "PDL2"
    JOINT_MSG, JOINT_KEY = "JNTP", "deg"
    POSE_MSG, POSE_KEY = "POS", "pos"
    pose_to_wire, pose_from_wire = staticmethod(to_comau), staticmethod(from_comau)


class FakeCOMAUOCController(FakeCOMAUController):
    NAME = "Open Controller"
    PERIOD_S = OC_PERIOD
    STAMP, STAMP_TO_S = "cycle", OC_PERIOD
    STATE_JOINTS, STATE_POSE = "jnt", "pos"

    def apply(self, reply: dict, log: dict) -> np.ndarray:
        return self.joints_from_wire(reply["jnt_target"])


class COMAUPDL2Robot(MockRobot):
    controller_cls = FakeCOMAUController
    capabilities = Capabilities(
        brand="COMAU-PDL2-like mock", interface="PDL2 socket messages (POS / JNTP)",
        boundary_units="mm; e1 e2 e3 deg, ASSUMED R = Rz Ry Rz [A]; joints deg", streaming=False, period_s=None,
        clock_owner=CLOCK_PC, stream_target=None, source=COMAU_SOURCE, moving_line=COMAU_MOVING,
        moving_line_status="candidate")


class COMAUOpenControllerRobot(StreamingMockRobot):
    controller_cls = FakeCOMAUOCController
    capabilities = Capabilities(
        brand="COMAU-Open-Controller-like mock", interface="Open Controller-like 0.4 ms joint targets [A] candidate",
        boundary_units="mm; e1 e2 e3 deg, ASSUMED R = Rz Ry Rz [A]; joints deg", streaming=True, period_s=OC_PERIOD,
        clock_owner=CLOCK_ROBOT, stream_target="joints", on_miss="hold", max_consecutive_misses=hold_limit(OC_PERIOD),
        miss_note="unknown (not public); ASSUMED: a late target is not applied, the robot holds the last one; "
                  "our adapter stops after 250 (100 ms) [A]",
        has_controller_timestamp=False, source=COMAU_SOURCE, moving_line=COMAU_MOVING,
        moving_line_status="candidate")

    def encode(self, target, msg: dict, q_measured) -> dict:
        return {"jnt_target": np.rad2deg(self.target_joints(target, q_measured))}
