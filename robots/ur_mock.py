"""UR-like mock (step 9b): what "ur" gives when URSim is not running. Facts: public sources, tagged as in robots/brand_mock.py.

RTDE + URScript (S), already SI at the boundary: m, rad, rotation
vector (S: UR article). One adapter does both static moves (movej) and
streaming (servoj): the ROBOT owns a 2 ms clock (e-Series, S: RTDE guide) and
stamps every package with controller time in s. Behaviour copied from our
URSim adapter (robots/ursim_rtde.py): servoj holds the last target on a missed
cycle, and the adapter stops after more than 5 misses in a row (the robot's own
watchdog would protective-stop after 50 ms without input, S).

Setpoint period (step 10). The controller clock is 2 ms, but servoj(q, t, lookahead_time) accepts a
new setpoint every t = 2, 4 or 8 ms and interpolates between them (S: URScript manual, servoj).
URLikeRobot(setpoint_period_s=0.004) streams at 4 ms; with a period above 2 ms the lookahead smoothing
(default 0.05 s) is modelled [A] as a PURE DELAY of round(lookahead / period) setpoints: the measured
joints are the command of that many setpoints ago. capabilities.setpoint_lag_s states the exact delay,
so the caller can predict that far ahead. The 2 ms interpolation between setpoints is not simulated
(kinematic mock; the robot is sampled at the setpoint period). At the default 2 ms: no lag (as in 9b).
"""

from collections import deque
from dataclasses import replace

import numpy as np

from core.brand_formats import from_ur, to_ur
from robots.interface import CLOCK_ROBOT, Capabilities
from robots.mock_base import FakeController, StreamingMockRobot

UR_PERIOD = 0.002      # s, e-Series (S: RTDE guide)
UR_MAX_MISSES = 5      # same as robots.ursim_rtde.MAX_MISSED_CYCLES
UR_SETPOINT_PERIODS = (0.002, 0.004, 0.008)  # s, servoj t (S: URScript manual; 8 ms = the classic 125 Hz)
SERVOJ_LOOKAHEAD_S = 0.05                     # s, servoj lookahead_time in 0.03..0.2 (S); delay model [A]


class FakeURController(FakeController):
    """{"type": "movej", "q": [rad]} or {"type": "movej_p", "pose": [m, rotvec]}; 2 ms servoj loop."""

    NAME = "UR"
    JOINT_MSG, JOINT_KEY = "movej", "q"
    POSE_MSG, POSE_KEY = "movej_p", "pose"
    JOINTS_IN_DEG = False
    pose_to_wire, pose_from_wire = staticmethod(to_ur), staticmethod(from_ur)
    PERIOD_S = UR_PERIOD
    STAMP, STAMP_TO_S = "timestamp", 1.0
    STATE_JOINTS, STATE_POSE = "actual_q", "actual_TCP_pose"

    def __init__(self, q0_deg, limits_deg, dh, setpoint_period_s: float = UR_PERIOD, lag_setpoints: int = 0):
        super().__init__(q0_deg, limits_deg, dh)
        self.PERIOD_S, self.lag = float(setpoint_period_s), int(lag_setpoints)  # exchange every setpoint

    def stamp(self, k: int) -> float:
        return k * self.PERIOD_S  # s, controller time (sampled at the setpoint period)

    def stream_start(self) -> None:
        self._pipe = deque([self.cmd_deg.copy()] * self.lag)

    def command(self, q_deg) -> None:
        """Lookahead modelled as a pure delay [A]: the robot is where we commanded `lag` setpoints ago."""
        if q_deg is not None:
            self.cmd_deg = self.target_deg = np.asarray(q_deg, float).copy()
        self._pipe.append(self.cmd_deg.copy())
        self.joints_deg = self._pipe.popleft()

    def apply(self, reply: dict, log: dict) -> np.ndarray:
        return self.joints_from_wire(reply["servoj_q"])


class URLikeRobot(StreamingMockRobot):
    controller_cls = FakeURController
    capabilities = Capabilities(
        brand="UR-like mock (RTDE)", interface="RTDE-like 2 ms servoj + movej",
        boundary_units="m, rad; rotation vector (rx, ry, rz)", streaming=True, period_s=UR_PERIOD,
        clock_owner=CLOCK_ROBOT, stream_target="joints", on_miss="hold", max_consecutive_misses=UR_MAX_MISSES,
        miss_note="a miss = a reply after the 2 ms deadline; servoj holds the last target, the adapter stops "
                  "after 5 in a row (robot watchdog: 50 ms, S)",
        has_controller_timestamp=True, source="S: RTDE guide (2 ms, watchdog), UR article (rotvec); S: URScript manual, "
               "servoj(t = 2..8 ms setpoints, lookahead_time 0.03..0.2 s); [A] lookahead modelled as a pure delay",
        moving_line="documented: RTDE servoj streaming (e-Series, UR Series), S", moving_line_status="documented",
        setpoint_periods_s=UR_SETPOINT_PERIODS)

    def __init__(self, q0, *args, setpoint_period_s: float = UR_PERIOD, lookahead_s: float | None = None, **kw):
        if not any(abs(setpoint_period_s - p) < 1e-12 for p in UR_SETPOINT_PERIODS):
            raise ValueError(f"setpoint_period_s must be one of {UR_SETPOINT_PERIODS}, got {setpoint_period_s}")
        if lookahead_s is None:
            lookahead_s = 0.0 if setpoint_period_s == UR_PERIOD else SERVOJ_LOOKAHEAD_S
        lag = int(round(lookahead_s / setpoint_period_s))
        super().__init__(q0, *args, setpoint_period_s=setpoint_period_s, lag_setpoints=lag, **kw)
        self._stream_period_s = setpoint_period_s
        if setpoint_period_s != UR_PERIOD:
            self.capabilities = replace(
                URLikeRobot.capabilities, setpoint_lag_s=lag * setpoint_period_s,
                interface=f"RTDE-like 2 ms clock, servoj t = {1e3 * setpoint_period_s:g} ms setpoints, lookahead "
                          f"{1e3 * lag * setpoint_period_s:g} ms (modelled as a delay [A]) + movej",
                miss_note=f"a miss = a reply after the {1e3 * setpoint_period_s:g} ms setpoint deadline; servoj holds "
                          f"the last target, the adapter stops after 5 in a row (robot watchdog: 50 ms, S)")

    def _stream(self, policy, n_cycles: int, resume: bool = False):
        rep = super()._stream(policy, n_cycles, resume=resume)
        c = self.controller
        if c.lag and (rep.cycles < n_cycles or rep.stopped):  # stream ended (not a chunk that will resume):
            c.joints_deg = c.cmd_deg.copy()                    # the robot completes its in-flight lookahead
            c._pipe = deque([c.cmd_deg.copy()] * c.lag)
        return rep

    def encode(self, target, msg: dict, q_measured) -> dict:
        return {"servoj_q": self.target_joints(target, q_measured)}
