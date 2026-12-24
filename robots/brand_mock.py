"""ABB-like and KUKA-like mocks, on the shared mock base (robots/mock_base.py).

Every behaviour comes from public sources (step 9 fact sheet) and is tagged
S public source (vendor manuals, S-3p third-party copy), [A] assumption.

ABB
1. ABBLikeRobot, static ("socket messaging", S): robtarget [x y z mm,
   q1..q4] with q1 = w, jointtarget in deg. One target per message,
   asynchronous; a bad message is rejected and the robot KEEPS THE LAST TARGET.
2. ABBEGMLikeRobot, streaming ("EGM", S: ABB EGM manual): the ROBOT
   owns a 4 ms clock; every cycle we send an absolute pose (mm, quaternion
   u0..u3, w first). A late message is a miss: the robot keeps the last target,
   and lost messages are not supervised (S). Whether EGM has its own
   communication timeout (a CommTimeout argument) could NOT be verified on 2026-12-07
   (the ABB manual URL answered 403; the forum documents only CondTime, a
   convergence timeout). So OUR ADAPTER stops after 25 misses in a row
   (100 ms) [A]: a stalled policy becomes a reasoned stop, not a silent hold.

KUKA
3. KUKAEKILikeRobot, static ("EKI", S; asynchronous, not real-time, S):
   PTP to axes (deg) or to a frame [X Y Z mm, A B C deg].
4. KUKARSILikeRobot, streaming. RSI is our CANDIDATE for moving lines [A],
   not a validated moving-line route. The robot owns a 4 ms
   clock (IPOC stamp). Our reply (IPOC echo + RKorr correction, mm/deg) must
   arrive within the cycle; a late reply keeps the previous correction, more
   than `max_late` in a row stop the robot. The correction limits are
   PARAMETERS OF THE CONFIGURED RSI OBJECT (POSCORR), not interface constants:
   - profile "default": each component clamped to +-5 mm / +-5 deg, a total
     translation beyond 6 mm stops (S-3p, RSI 3.2 manual copy, example values);
   - profile "engineered" [A]: widened to +-1000 mm / +-30 deg (stop > 1000 mm).
     This is the K2-ABS-like design of an earlier study of mine (not published
     here): absolute targets streamed as offsets from the START pose, so the
     correction grows to the full belt travel (600 mm here). That study FLAGGED
     this as not validated and not shown to be configurable on a real KUKA. It
     is here to show the limit, not as a proposal.
     That study's validated-in-sim alternative is K2-WIDE [A]: a programmed path at
     nominal line speed + a +-100 mm correction that only absorbs the speed
     mismatch (~20-60 mm p95). That is the hybrid route, not implemented here.
     Either way: risk assessment, the vendor safety layer stays active. Our own
     tracking side has only the step-7 IK goal-jump check, no travel envelope.
   OUR INTERPRETATIONS [A]: the total limit = Euclidean length of the CLAMPED
   translation (rotation not counted); the deg clamp acts on A, B, C.
   The correction is a split (dt, dR), see core.brand_formats.to_kuka_correction.
"""

import numpy as np

from core.brand_formats import from_abb, from_kuka, from_kuka_correction, to_abb, to_kuka, to_kuka_correction
from core.transforms import Pose
from core.ur5e import fk
from robots.interface import CLOCK_PC, CLOCK_ROBOT, Capabilities
from robots.mock_base import TICK_S, V_MAX_DEG, FakeController, MockRobot, StreamingMockRobot, hold_limit  # noqa: F401

EGM_PERIOD = 0.004   # s, ABB EGM (4.032 ms measured, multiples of 4 ms) (S: ABB EGM manual)
RSI_PERIOD = 0.004   # s, KUKA RSI IPO_FAST (S-3p)
# Correction limits = parameters of the configured RSI object, per profile (see the module docstring).
RSI_PROFILES = {
    "default": dict(mm=5.0, deg=5.0, total_mm=6.0),           # S-3p, RSI 3.2 manual copy
    "engineered": dict(mm=1000.0, deg=30.0, total_mm=1000.0),  # [A] K2-ABS-like: covers the full 600 mm travel
}


# =============================================================================
# ABB
# =============================================================================

class FakeABBController(FakeController):
    """Accepts {"type": "jointtarget", "robax": [deg x6]} or {"type": "robtarget", "pose": [mm, q1=w..]}."""

    NAME = "ABB"
    JOINT_MSG, JOINT_KEY = "jointtarget", "robax"
    POSE_MSG, POSE_KEY = "robtarget", "pose"
    pose_to_wire, pose_from_wire = staticmethod(to_abb), staticmethod(from_abb)

    def read_jointtarget(self) -> np.ndarray:
        return self.read_joints()

    def read_robtarget(self) -> np.ndarray:
        """Current flange pose as ABB writes it: [x y z mm, q1..q4], q1 = w."""
        return self.read_pose()


class FakeABBEGMController(FakeABBController):
    """EGM-like: 4 ms robot clock, header stamp tm [ms], absolute pose target per cycle."""

    NAME = "EGM"
    PERIOD_S = EGM_PERIOD
    STAMP, STAMP_TO_S = "tm", 1e-3
    STATE_JOINTS, STATE_POSE = "joints", "cartesian"

    def stamp(self, k: int) -> int:
        return 4 * k     # ms

    def apply(self, reply: dict, log: dict) -> np.ndarray:
        return self.ik_deg(from_abb(reply["cartesian"], "base", "flange"))


ABB_SOURCE = "S: ABB docs (socket messaging, EGM), ABB EGM manual, egm.proto; S-3p: Basler (q1 = w)"


class ABBLikeRobot(MockRobot):
    controller_cls = FakeABBController
    capabilities = Capabilities(
        brand="ABB-like mock", interface="socket messages, one target per message",
        boundary_units="mm; quaternion q1..q4 = (w, x, y, z); joints deg", streaming=False, period_s=None,
        clock_owner=CLOCK_PC, stream_target=None, has_controller_timestamp=False,
        source=ABB_SOURCE + "; [A] the RAPID program polls", moving_line="documented: EGM streaming, S",
        moving_line_status="documented")


class ABBEGMLikeRobot(StreamingMockRobot):
    controller_cls = FakeABBEGMController
    capabilities = Capabilities(
        brand="ABB-EGM-like mock", interface="EGM-like 4 ms position guidance (+ messages)",
        boundary_units="mm; quaternion u0..u3 = (w, x, y, z); joints deg", streaming=True, period_s=EGM_PERIOD,
        clock_owner=CLOCK_ROBOT, stream_target="pose", on_miss="hold", max_consecutive_misses=hold_limit(EGM_PERIOD),
        miss_note="late message: the robot keeps the last target, lost messages are not supervised (S); an EGM "
                  "communication timeout could not be verified, so our adapter stops after 25 (100 ms) [A]",
        has_controller_timestamp=True, source=ABB_SOURCE, moving_line="documented: EGM streaming, S",
        moving_line_status="documented")

    def encode(self, target, msg: dict, q_measured) -> dict:
        return {"cartesian": to_abb(self.target_flange(target))}


# =============================================================================
# KUKA
# =============================================================================

class FakeKUKAEKIController(FakeController):
    """EKI-like messages: {"type": "PTP", "axes": [deg]} or {"type": "PTP_FRAME", "frame": [X Y Z mm, A B C deg]}."""

    NAME = "EKI"
    JOINT_MSG, JOINT_KEY = "PTP", "axes"
    POSE_MSG, POSE_KEY = "PTP_FRAME", "frame"
    pose_to_wire, pose_from_wire = staticmethod(to_kuka), staticmethod(from_kuka)

    def read_axes(self) -> np.ndarray:
        return self.read_joints()

    def read_pos(self) -> np.ndarray:
        """$POS_ACT of the flange: [X Y Z mm, A B C deg]."""
        return self.read_pose()


class FakeKUKAController(FakeKUKAEKIController):
    """EKI-like PTP messages + an RSI-like 4 ms correction loop."""

    NAME = "RSI"
    PERIOD_S = RSI_PERIOD
    STAMP, STAMP_TO_S = "IPOC", 1e-3
    STATE_JOINTS, STATE_POSE = "AIPos", "RIst"

    def __init__(self, q0_deg, limits_deg, dh, limits: str = "default"):
        super().__init__(q0_deg, limits_deg, dh)
        p = RSI_PROFILES[limits]   # configured RSI object parameters
        self.CORR_LIMIT_MM, self.CORR_LIMIT_DEG, self.TOTAL_LIMIT_MM = p["mm"], p["deg"], p["total_mm"]

    def stamp(self, k: int) -> int:
        return 4 * k  # ms

    def stream_start(self) -> None:
        self.T_nom = fk(self._q_rad(), self.dh)  # the programmed point when RSI starts

    def apply(self, reply: dict, log: dict) -> np.ndarray:
        raw = np.asarray(reply["RKorr"], float)
        if raw.shape != (6,) or not np.all(np.isfinite(raw)):
            raise ValueError("RKorr must be 6 finite values")
        lim = np.r_[np.full(3, self.CORR_LIMIT_MM), np.full(3, self.CORR_LIMIT_DEG)]
        corr = np.clip(raw, -lim, lim)
        log["clamped"] += int(np.any(corr != raw))
        if np.linalg.norm(corr[:3]) > self.TOTAL_LIMIT_MM:
            raise ValueError(f"total correction {np.linalg.norm(corr[:3]):.2f} mm > {self.TOTAL_LIMIT_MM:g} mm limit")
        # Apply the split correction in BASE: t = t_nom + dt, R = dR @ R_nom (not a Pose product).
        d_t, d_R = from_kuka_correction(corr)
        return self.ik_deg(Pose(d_R @ self.T_nom.R, self.T_nom.t + d_t, "base", "flange"))


KUKA_SOURCE = "S: KUKA EKI page (EKI static); S-3p: Basler (ABC); [A] RSI as the moving-line candidate"


class KUKAEKILikeRobot(MockRobot):
    controller_cls = FakeKUKAEKIController
    capabilities = Capabilities(
        brand="KUKA-EKI-like mock", interface="EKI-like XML messages (asynchronous, not real-time)",
        boundary_units="mm; A B C deg, R = Rz(A) Ry(B) Rx(C); joints deg", streaming=False, period_s=None,
        clock_owner=CLOCK_PC, stream_target=None, source=KUKA_SOURCE + "; [A] event-driven",
        moving_line="candidate [A]: RSI-like corrections, not a validated moving-line route", moving_line_status="candidate")


class KUKARSILikeRobot(StreamingMockRobot):
    """Streams absolute targets as RSI corrections relative to the pose where stream() started."""

    controller_cls = FakeKUKAController

    def __init__(self, q0, *args, max_late: int = 3, limits: str = "default", **kw):
        if limits not in RSI_PROFILES:
            raise ValueError(f"limits must be one of {tuple(RSI_PROFILES)}, got {limits!r}")
        super().__init__(q0, *args, limits=limits, **kw)
        p = RSI_PROFILES[limits]
        self.capabilities = Capabilities(
            brand="KUKA-RSI-like mock" + ("" if limits == "default" else f" ({limits} limits)"),
            interface=f"RSI-like 4 ms correction loop, {limits} object limits (+ PTP messages) [A] candidate",
            boundary_units="mm; A B C deg, R = Rz(A) Ry(B) Rx(C); joints deg", streaming=True,
            period_s=RSI_PERIOD, clock_owner=CLOCK_ROBOT, stream_target="pose_correction",
            max_correction_m=p["mm"] * 1e-3, max_correction_rad=np.deg2rad(p["deg"]),
            max_total_correction_m=p["total_mm"] * 1e-3, correction_profile=limits,
            on_miss="stop", max_consecutive_misses=max_late,
            miss_note="a miss = a reply after the 4 ms deadline or with a wrong IPOC echo; the robot keeps the "
                      "previous correction, too many in a row stop it (S-3p; the count is [A])",
            has_controller_timestamp=True,
            source=KUKA_SOURCE + "; S-3p: RSI 3.2 manual copy (4 ms; ±5 mm/5°, 6 mm as configured object "
                                 "parameters); [A] RSI as the candidate" + ("" if limits == "default" else
                                 "; [A] engineered = the K2-ABS case of an earlier (unpublished) study "
                                 "(not validated, not shown configurable on KUKA)"),
            moving_line="candidate [A]: RSI-like corrections, not a validated moving-line route", moving_line_status="candidate")

    def _stream(self, policy, n_cycles: int, resume: bool = False):
        if not resume or not hasattr(self, "_T_nom"):
            self._T_nom = self._get_base_flange()  # same point the controller takes as nominal
        return super()._stream(policy, n_cycles, resume=resume)

    def encode(self, target, msg: dict, q_measured) -> dict:
        T_base_flange = self.target_flange(target)
        # Split correction in base (translation added, rotation pre-multiplied) -> mm / ABC deg.
        return {"RKorr": to_kuka_correction(T_base_flange.t - self._T_nom.t, T_base_flange.R @ self._T_nom.R.T)}
