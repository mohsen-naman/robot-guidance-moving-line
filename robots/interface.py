"""One robot interface for every brand (step 9).

The layer above (step-4 static guidance, step-7 tracking, step-10 demo) talks
ONLY to `Robot`. Inside the interface everything is SI (m, rad, s) and every
pose is a named `Pose` (T_base_tool). Brand units (mm, deg, quaternion order,
Euler letters) exist only inside an adapter, through core/brand_formats.py.

Two ways to command a robot, chosen by the adapter's `capabilities`:
- move_joints / move_pose: one target, robot plans the motion (PTP / movej /
  MoveAbsJ). `wait=False` returns at once (asynchronous message).
- stream(policy, n_cycles): a per-cycle loop. THE ADAPTER DRIVES THE CYCLE:
  every period it hands the policy the robot's time stamp and measured joints
  and sends back whatever the policy returns. On a real streaming interface
  (UR RTDE, ABB EGM, KUKA RSI, FANUC Stream Motion) the ROBOT owns this clock:
  our code is a callback with a deadline, it never sets the pace.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from core.transforms import Pose, pose_error
from core.ur5e import DH, UnreachableError, fk, ik_closest

CLOCK_ROBOT, CLOCK_PC = "robot", "pc"
# Max joint change per streamed cycle: the UR5e datasheet speed (pi rad/s, all
# joints) x period. A bigger jump is a bug upstream (IK branch flip, wrong
# units); a real controller would protective-stop, so we stop first.
V_JOINT_MAX = np.full(6, np.pi)
# A finished move must END at its target: |q - q_target| <= this (rad), or the
# TCP within ARRIVAL_TOL_M of a pose target. A move that "finished" elsewhere
# (drives off, brakes on, script refused, program paused) is a failure, never a success.
ARRIVAL_TOL_RAD = 1e-4
ARRIVAL_TOL_M = 1e-5


# What a stream cycle sends on the wire (the policy always returns joints or T_base_tool;
# the adapter converts): absolute joints, absolute pose, a correction relative to the pose at
# stream start (KUKA RSI-like), or an increment relative to the robot's current command (Yaskawa-like).
STREAM_TARGETS = ("joints", "pose", "pose_correction", "pose_increment")
# What happens on a MISS (see Capabilities.max_consecutive_misses):
#   "stop": the ROBOT stops by itself after more than max_consecutive_misses misses in a row;
#   "hold": the robot keeps its last target and never stops by itself; OUR ADAPTER stops it
#           after more than max_consecutive_misses misses in a row (a stalled policy = a reasoned stop);
#   "wait": lockstep simulation, the robot waits for us (a miss is counted, nothing else).
ON_MISS = ("stop", "hold", "wait")
# Moving-line status of a brand's streaming interface (decisions read this; `moving_line` is the text):
#   "documented": a full-target streaming interface documented in vendor sources (S);
#   "candidate": our candidate [A], not a validated moving-line route (the route warns);
#   "simulation": the MuJoCo sim.
MOVING_LINE_STATUS = ("documented", "candidate", "simulation")
# Correction-limit profiles of a correction-type interface (KUKA RSI-like).
CORRECTION_PROFILES = ("default", "engineered")


@dataclass(frozen=True)
class Capabilities:
    """What a robot interface can do. Data, not code paths: the caller reads it."""
    brand: str                       # e.g. "ABB-like mock"
    interface: str                   # e.g. "EGM-like messages", "RTDE + URScript servoj"
    boundary_units: str              # units/rotation format ON THE WIRE, e.g. "mm, quaternion q1=w"
    streaming: bool                  # supports stream()
    period_s: float | None           # streaming cycle (None if not streaming)
    clock_owner: str                 # who sets the pace of the exchange: "robot" | "pc"
    stream_target: str | None        # what one cycle sends: one of STREAM_TARGETS, or None
    move_targets: tuple = ("joints", "pose")
    max_correction_m: float | None = None      # per-axis correction clamp (per object)
    max_correction_rad: float | None = None
    max_total_correction_m: float | None = None  # stop beyond this |correction|
    correction_profile: str | None = None      # "default" | "engineered" (widened, needs a risk assessment)
    # A MISS = one robot cycle in which no fresh, valid, on-time reply of ours was used: the reply
    # came after the cycle deadline, echoed the wrong stamp, or we skipped the cycle entirely.
    # max_consecutive_misses = how many misses IN A ROW are tolerated; one more stops the robot
    # (on_miss "stop": the robot does it; "hold": our adapter does it). None only with "wait".
    # The brand-specific meaning of a miss (late RSI reply, skipped RTDE cycle, queue underrun, ...)
    # is in miss_note.
    on_miss: str | None = None
    max_consecutive_misses: int | None = None
    miss_note: str = ""
    has_controller_timestamp: bool = False
    source: str = ""                 # source tags for the values above (S / S-3p / [A])
    moving_line: str = ""            # moving-line status of the streaming interface, for humans (S / [A])
    moving_line_status: str = "documented"  # the same, for code: one of MOVING_LINE_STATUS
    # Setpoint periods the robot ACCEPTS, if they differ from its controller clock (period_s). Example: a UR
    # e-Series controller runs at 2 ms but servoj(t=0.008, lookahead_time) accepts a setpoint every 8 ms and
    # interpolates in between (S: URScript manual, servoj). () = only period_s. select_route picks one.
    setpoint_periods_s: tuple = ()
    setpoint_lag_s: float = 0.0      # s, delay from our setpoint to the motion (e.g. servoj lookahead) [A]

    def __post_init__(self):
        if self.clock_owner not in (CLOCK_ROBOT, CLOCK_PC):
            raise ValueError(f"clock_owner must be 'robot' or 'pc', got {self.clock_owner!r}")
        if self.streaming != (self.period_s is not None) or self.streaming != (self.stream_target is not None):
            raise ValueError("a streaming interface needs period_s and stream_target, a non-streaming one neither")
        if self.stream_target is not None and self.stream_target not in STREAM_TARGETS:
            raise ValueError(f"stream_target must be one of {STREAM_TARGETS}, got {self.stream_target!r}")
        if self.streaming != (self.on_miss is not None):
            raise ValueError("a streaming interface must declare on_miss, a non-streaming one must not")
        if self.on_miss is not None and self.on_miss not in ON_MISS:
            raise ValueError(f"on_miss must be one of {ON_MISS}, got {self.on_miss!r}")
        if (self.on_miss in ("stop", "hold")) != (self.max_consecutive_misses is not None):
            raise ValueError("max_consecutive_misses is required with on_miss 'stop' or 'hold', forbidden otherwise")
        if self.max_consecutive_misses is not None and self.max_consecutive_misses < 0:
            raise ValueError("max_consecutive_misses must be >= 0")
        if self.moving_line_status not in MOVING_LINE_STATUS:
            raise ValueError(f"moving_line_status must be one of {MOVING_LINE_STATUS}, got {self.moving_line_status!r}")
        if self.correction_profile is not None and self.correction_profile not in CORRECTION_PROFILES:
            raise ValueError(f"correction_profile must be one of {CORRECTION_PROFILES}")
        if (self.correction_profile is not None) != (self.max_correction_m is not None):
            raise ValueError("a correction limit needs a correction_profile, and only then")
        if self.setpoint_periods_s and (not self.streaming or min(self.setpoint_periods_s) < self.period_s):
            raise ValueError("setpoint_periods_s needs a streaming interface and periods >= period_s")
        if self.setpoint_lag_s < 0:
            raise ValueError("setpoint_lag_s must be >= 0")

    @property
    def accepted_periods_s(self) -> tuple:
        """Setpoint periods we may stream at, fastest first."""
        return tuple(sorted(self.setpoint_periods_s)) if self.setpoint_periods_s else (self.period_s,)


class RobotStopped(RuntimeError):
    """The robot is stopped (late replies, limit, protective stop). Call reset() to continue."""


class MoveFailed(RuntimeError):
    """The controller did not execute the move (rejected, drives off, did not arrive)."""


class RobotBusy(RuntimeError):
    """A move is still queued or running: wait() for it before streaming."""


@dataclass
class StreamReport:
    """What happened during stream(): per-cycle robot and PC time stamps, stop reason."""
    cycles: int = 0
    stopped: bool = False
    reason: str = ""
    late: int = 0          # misses (see Capabilities): late replies + robot cycles we skipped
    clamped: int = 0       # cycles where the correction clamp was active
    t_robot: list = field(default_factory=list)   # s, robot clock per cycle (simulated or controller stamp)
    t_wall: list = field(default_factory=list)    # s, PC perf_counter when the cycle's data arrived
    compute: list = field(default_factory=list)   # s, time spent in policy + encoding (our reply time)

    def period_stats(self, which: str = "t_robot") -> dict:
        d = np.diff(np.asarray(getattr(self, which)))
        if d.size == 0:
            return dict(mean=np.nan, std=np.nan, max=np.nan, min=np.nan)
        return dict(mean=float(d.mean()), std=float(d.std()), max=float(d.max()), min=float(d.min()))


class Robot(ABC):
    """Abstract robot. Subclasses set capabilities, dh, joint_limits, T_flange_tool."""

    capabilities: Capabilities
    dh: DH                      # kinematic model the controller uses (for IK on the PC side)
    joint_limits: np.ndarray    # (6, 2) rad
    T_flange_tool: Pose         # TCP, kept on the PC side (controller tool = flange)

    def __init__(self):
        self._status, self.reason = "idle", ""
        self._target = None  # last move target: joints (6,) or a Pose T_base_tool (for the arrival check)
        # True while the policy runs if the robot did NOT use our previous reply (late / skipped cycle): the
        # robot held its last target. Set by the adapter from ITS miss detection (deadline / controller
        # stamps), never guessed from joint positions (measured joints lag the command on a real robot).
        self.last_cycle_missed = False

    @property
    def stream_period_s(self) -> float | None:
        """Period at which stream() calls the policy (= capabilities.period_s unless configured slower)."""
        return getattr(self, "_stream_period_s", None) or self.capabilities.period_s

    @property
    def status(self) -> str:
        """'idle' | 'moving' | 'stopped'. An asynchronous move turns 'idle' when the robot is done."""
        if self._status == "moving" and not self._moving():
            self._status = "idle"
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        self._status = value

    # -- state -------------------------------------------------------------------------
    @abstractmethod
    def get_joints(self) -> np.ndarray:
        """Measured joints, (6,) rad."""

    @abstractmethod
    def _get_base_flange(self) -> Pose:
        """Flange pose as the controller reports it, decoded to SI (T_base_flange)."""

    def get_tcp_pose(self) -> Pose:
        """T_base_tool in SI: the controller's flange pose composed with our TCP."""
        return self._get_base_flange() @ self.T_flange_tool

    # -- point-to-point ----------------------------------------------------------------
    @abstractmethod
    def _send_joints(self, q: np.ndarray) -> None:
        """Send one validated joint target (rad) and return (asynchronous)."""

    def _moving(self) -> bool:
        """True while the controller is still executing the last move."""
        return False

    def _wait_done(self, timeout_s: float) -> None:
        """Block until the last move is done; raise MoveFailed if the controller rejected it."""

    def move_joints(self, q, wait: bool = True) -> None:
        """Joint target (rad). Refused (ValueError) before anything is sent if it is out of limits.

        wait=False returns once the target is sent; poll `status` or call wait().
        """
        self._require_running()
        q = self.check_joints(q)
        self._target = q
        self._send_joints(q)
        self.status = "moving"
        if wait:
            self.wait()

    def wait(self, timeout_s: float = 120.0) -> None:
        """Block until the last move finished, then VERIFY it arrived.

        Raises MoveFailed if the controller rejected the move or the robot is not at
        the target afterwards: a move is never reported done from "the program ended" alone.
        """
        if self._status != "moving":
            return
        try:
            self._wait_done(timeout_s)
        finally:
            if self._status == "moving":
                self._status = "idle"
        reason = self._arrival_error()
        if reason:
            raise MoveFailed(f"{self.capabilities.brand}: {reason}")

    def _arrival_error(self) -> str:
        if self._target is None:
            return ""
        if isinstance(self._target, Pose):
            d_t, d_r = pose_error(self.get_tcp_pose(), self._target)
            if d_t > ARRIVAL_TOL_M or d_r > ARRIVAL_TOL_RAD:
                return f"move ended {1e3 * d_t:.3f} mm / {np.degrees(d_r):.3f} deg away from the pose target"
            return ""
        err = np.abs(self.get_joints() - self._target)
        if err.max() > ARRIVAL_TOL_RAD:
            j = int(np.argmax(err))
            return f"move ended {err[j]:.4f} rad away from the target on joint {j + 1} (did not execute?)"
        return ""

    def move_pose(self, T_base_tool: Pose, wait: bool = True) -> None:
        """Pose target. Default: IK on the PC (closest to now), then move_joints."""
        self._require_running()
        if (T_base_tool.parent, T_base_tool.child) != ("base", "tool"):
            raise ValueError(f"expected T_base_tool, got T_{T_base_tool.parent}_{T_base_tool.child}")
        self.move_joints(self.ik(T_base_tool, self.get_joints()), wait)

    # -- streaming ---------------------------------------------------------------------
    def stream(self, policy, n_cycles: int, resume: bool = False) -> StreamReport:
        """Run up to n_cycles of the robot's cycle. policy(t_robot, q_measured) -> target.

        target: (6,) joints [rad] or a Pose T_base_tool; None ends the stream early.
        The adapter converts it to what the wire takes (capabilities.stream_target).
        Returns a StreamReport; a stop sets status 'stopped' with the reason.
        resume=True continues the previous stream in pieces (e.g. a viewer pulling N cycles per frame): the
        consecutive-miss count, the correction reference (RSI) and any servo lag carry over. t restarts at 0.
        """
        if not self.capabilities.streaming:
            raise NotImplementedError(f"{self.capabilities.brand}: no streaming interface "
                                      f"({self.capabilities.interface}); use move_joints/move_pose")
        self._require_running()
        if self.status == "moving":  # status polls the controller: a queued or running move counts
            raise RobotBusy(f"{self.capabilities.brand}: a move is still queued or running; "
                            f"call wait() before stream()")
        return self._stream(policy, int(n_cycles), resume=resume)

    def _stream(self, policy, n_cycles: int, resume: bool = False) -> StreamReport:
        raise NotImplementedError

    # -- stop / reset ------------------------------------------------------------------
    def stop(self, reason: str) -> None:
        """Idempotent: the first reason is kept."""
        if self._status != "stopped":
            self._status, self.reason = "stopped", reason

    def reset(self) -> None:
        """Operator acknowledges the stop."""
        self._status, self.reason = "idle", ""

    # -- shared checks (every adapter uses the same ones) ------------------------------
    def check_joints(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (6,):
            raise ValueError(f"joint target must have shape (6,), got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError(f"joint target contains NaN or inf: {q}")
        lo, hi = self.joint_limits[:, 0], self.joint_limits[:, 1]
        bad = np.flatnonzero((q < lo) | (q > hi))
        if bad.size:
            j = bad[0]
            raise ValueError(f"joint {j + 1} target {q[j]:.4f} rad outside [{lo[j]:.4f}, {hi[j]:.4f}]")
        return q

    def check_stream_step(self, q_new, q_prev, period_s: float) -> str:
        """'' if the streamed target is OK, else the stop reason."""
        try:
            q_new = self.check_joints(q_new)
        except ValueError as e:
            return f"streamed target refused: {e}"
        step = np.abs(q_new - q_prev)
        if np.any(step > V_JOINT_MAX * period_s * 1.0001):
            j = int(np.argmax(step / V_JOINT_MAX))
            return (f"streamed target jump on joint {j + 1}: {step[j]:.4f} rad in one {1e3 * period_s:g} ms "
                    f"cycle (> {V_JOINT_MAX[j] * period_s:.4f})")
        return ""

    def ik(self, T_base_tool: Pose, q_seed) -> np.ndarray:
        return ik_closest(T_base_tool, q_seed, self.dh, T_flange_tool=self.T_flange_tool)

    def target_to_joints(self, target, q_seed) -> np.ndarray:
        """Policy output (joints or T_base_tool) -> joints (rad). Raises UnreachableError/ValueError."""
        if isinstance(target, Pose):
            if (target.parent, target.child) != ("base", "tool"):
                raise ValueError(f"expected T_base_tool, got T_{target.parent}_{target.child}")
            return self.ik(target, q_seed)
        return np.asarray(target, dtype=float)

    def fk_tool(self, q) -> Pose:
        return fk(q, self.dh, T_flange_tool=self.T_flange_tool)

    def _require_running(self) -> None:
        if self._status == "stopped":
            raise RobotStopped(f"{self.capabilities.brand} is stopped: {self.reason}")


def run_lockstep(robot: Robot, policy, n_cycles: int, period_s: float, send) -> StreamReport:
    """Shared loop for joint-streaming adapters whose clock is simulated (sim).

    send(q) writes one joint target. Every cycle: read q, call policy, check, send.
    """
    rep = StreamReport()
    q_prev = robot.get_joints()
    robot.status = "moving"
    robot.last_cycle_missed = False  # lockstep: the robot waits for every reply
    for k in range(n_cycles):
        t = k * period_s
        rep.t_robot.append(t)
        rep.t_wall.append(time.perf_counter())
        t0 = time.perf_counter()
        target = policy(t, q_prev.copy())
        if target is None:
            break
        try:
            q = robot.target_to_joints(target, q_prev)
            reason = robot.check_stream_step(q, q_prev, period_s)
        except (UnreachableError, ValueError) as e:
            reason = f"streamed target refused: {e}"
        rep.compute.append(time.perf_counter() - t0)
        # Lockstep: the simulated robot waits for us, so a slow policy cannot fall behind
        # here, but on a real robot this cycle would have been missed: count it.
        rep.late += int(rep.compute[-1] > period_s)
        if reason:
            robot.stop(reason)
            break
        send(q)
        q_prev = robot.get_joints()
        rep.cycles += 1
    if robot.status != "stopped":
        robot.status = "idle"
    rep.stopped, rep.reason = robot.status == "stopped", robot.reason
    return rep
