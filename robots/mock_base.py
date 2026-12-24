"""Shared base for every brand mock (step 9, extended in 9b).

A mock has two halves that share one PROTOCOL definition (message names, stamp
key, pose codec), like a real driver and controller share a message spec:

- FakeController (the ROBOT side). It speaks only its brand's units: joints in
  degrees (UR: rad), poses in the brand format of core/brand_formats.py. It has
  its own clock and its own rules (reject, keep the last target, stop).
  * messages: move_joints / move_pose are queued and executed on 4 ms ticks.
  * streaming (subclasses that set PERIOD_S): run_stream() is the ROBOT's loop.
    Every cycle it sends a state message, our reply must arrive within the cycle
    and echo the cycle stamp. A late or wrong-stamp reply is a MISS: the robot
    keeps its last target. The miss rule (who stops after how many in a row)
    is declared ONCE, in the adapter's Capabilities, and passed to run_stream().
- MockRobot / StreamingMockRobot (OUR side, a `Robot`). Converts SI <-> brand
  ONLY through core/brand_formats.py; it is the only code that sees mm or deg.

Every mock uses UR5e kinematics (core.ur5e), so the same step-4/7 cell runs on
all of them: only the BOUNDARY is brand-like. Controller tool = flange; the TCP
lives on the PC side (Robot.T_flange_tool), so it is applied exactly once.
Robot time is simulated (k x period) unless realtime=True; OUR reply time is
always measured on the wall clock and checked against the period.
"""

import time

import numpy as np

from control.static_guidance import T_FLANGE_TOOL_NONE
from core.transforms import Pose
from core.ur5e import JOINT_LIMITS, UR5E_DH, UnreachableError, fk, ik_closest
from robots.interface import MoveFailed, Robot, StreamReport

TICK_S = 0.004             # controller tick for point-to-point moves (message mocks)
# How long a "hold" robot may hold its last target while our policy misses, before OUR adapter
# stops the stream [A]: 100 ms, the same TIME for every hold adapter (ABB EGM, Yaskawa, COMAU).
# UR keeps m09's "> 5 misses" (10 ms): servoj holds, and the robot's own RTDE watchdog fires at
# 50 ms, so our stop must come well before it (robots/ursim_rtde.MAX_MISSED_CYCLES).
MAX_HOLD_S = 0.1


def hold_limit(period_s: float, max_hold_s: float = MAX_HOLD_S) -> int:
    """Misses in a row allowed before our adapter stops a holding robot: round(max_hold_s / period)."""
    return int(round(max_hold_s / period_s))
V_MAX_DEG = 180.0          # deg/s, controller joint speed (UR5e datasheet value), PTP and stream steps


class FakeController:
    """Robot side. Joints stored in DEGREES; everything on the wire in the brand's format."""

    NAME = "controller"
    # --- protocol (shared with the adapter) ---
    JOINT_MSG, JOINT_KEY = "joints", "deg"   # point-to-point joint target message
    POSE_MSG, POSE_KEY = "pose", "pose"      # point-to-point Cartesian (flange) target message
    JOINTS_IN_DEG = True                     # False: joints are rad on the wire (UR)
    pose_to_wire = None                      # staticmethod(core.brand_formats.to_<brand>)
    pose_from_wire = None                    # staticmethod(core.brand_formats.from_<brand>)
    # --- streaming (None: messages only) ---
    PERIOD_S: float | None = None
    STAMP, STAMP_TO_S = "stamp", 1.0         # key of the cycle stamp, and its unit in s
    STATE_JOINTS, STATE_POSE = "joints", "pose"

    def __init__(self, q0_deg, limits_deg, dh=UR5E_DH):
        self.dh = dh
        self.limits_deg = np.asarray(limits_deg, float)
        self.joints_deg = np.asarray(q0_deg, float).copy()
        self.target_deg = self.joints_deg.copy()
        self.inbox: list[dict] = []
        self.wire: list[dict] = []        # every message received, as sent (for tests / debugging)
        self.rejected: list[str] = []     # reasons of rejected messages
        self.ticks = 0
        self.motors_on = True             # False: motion messages are rejected ("motors off")
        self.last_reply: dict | None = None
        self.q_log: list[np.ndarray] = []  # joints (deg) after every stream cycle, incl. a stop ramp
        self.cmd_deg = self.joints_deg.copy()  # command joints; = actual unless a subclass models servo lag

    # -- wire helpers ------------------------------------------------------------------
    def joints_to_wire(self, q_deg) -> np.ndarray:
        return np.asarray(q_deg, float).copy() if self.JOINTS_IN_DEG else np.deg2rad(q_deg)

    def joints_from_wire(self, v) -> np.ndarray:
        v = np.asarray(v, float)
        if v.shape != (6,) or not np.all(np.isfinite(v)):
            raise ValueError(f"{self.JOINT_MSG} needs 6 finite values")
        return v.copy() if self.JOINTS_IN_DEG else np.rad2deg(v)

    def _q_rad(self) -> np.ndarray:
        return np.deg2rad(self.joints_deg)

    def _in_limits(self, q_deg) -> bool:
        return bool(np.all(q_deg >= self.limits_deg[:, 0]) and np.all(q_deg <= self.limits_deg[:, 1]))

    def read_joints(self) -> np.ndarray:
        return self.joints_to_wire(self.joints_deg)

    def read_pose(self) -> np.ndarray:
        """Current FLANGE pose, written in the brand's format."""
        return self.pose_to_wire(fk(self._q_rad(), self.dh))

    def ik_deg(self, T_base_flange: Pose) -> np.ndarray:
        return np.rad2deg(ik_closest(T_base_flange, self._q_rad(), self.dh))

    # -- messages (point to point) -----------------------------------------------------
    def send(self, msg: dict) -> None:
        """Asynchronous: the message is queued; it is handled on a later tick."""
        self.wire.append(msg)
        self.inbox.append(msg)

    def _decode(self, msg: dict) -> np.ndarray:
        if msg.get("type") == self.JOINT_MSG:
            return self.joints_from_wire(msg[self.JOINT_KEY])
        if msg.get("type") == self.POSE_MSG:
            return self.ik_deg(self.pose_from_wire(msg[self.POSE_KEY], "base", "flange"))  # validates
        raise ValueError(f"unknown message type {msg.get('type')!r}")

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            self.ticks += 1
            if self.inbox:  # one message per tick
                msg = self.inbox.pop(0)
                try:
                    if not self.motors_on:
                        raise ValueError("motors off: motion refused")
                    q_deg = self._decode(msg)
                    if not self._in_limits(q_deg):
                        raise ValueError(f"target {np.round(q_deg, 3)} deg outside the axis limits")
                    self.target_deg = q_deg
                except (ValueError, KeyError, UnreachableError) as e:
                    self.rejected.append(f"{msg.get('type')}: {e}")  # keep the last target
            step = np.clip(self.target_deg - self.joints_deg, -V_MAX_DEG * TICK_S, V_MAX_DEG * TICK_S)
            self.joints_deg = self.joints_deg + step
            if np.all(np.abs(self.target_deg - self.joints_deg) < 1e-9):
                self.joints_deg = self.target_deg.copy()  # land exactly

    @property
    def moving(self) -> bool:
        return bool(self.inbox) or not np.array_equal(self.joints_deg, self.target_deg)

    # -- streaming: the ROBOT's loop ---------------------------------------------------
    def stamp(self, k: int):
        """Cycle stamp in the brand's unit (counter, ms, s)."""
        return k

    def stream_start(self) -> None:
        """Called once before the first cycle (e.g. KUKA RSI fixes its nominal pose)."""

    def state_msg(self) -> dict:
        return {self.STATE_JOINTS: self.read_joints(), self.STATE_POSE: self.read_pose()}

    def apply(self, reply: dict, log: dict) -> np.ndarray:
        """Decode one on-time reply -> joint target (deg). Raise ValueError to stop the robot."""
        raise NotImplementedError

    def command(self, q_deg) -> None:
        """End of a cycle: q_deg = new command (deg), or None after a miss (keep the command).
        Default: a perfect servo, actual = command at once. A subclass may model servo lag."""
        if q_deg is not None:
            self.cmd_deg = self.joints_deg = self.target_deg = np.asarray(q_deg, float).copy()

    def miss_stop_reason(self, in_row: int, dt: float, max_misses: int) -> str:
        return (f"{self.NAME}: {in_row} late replies in a row (> {max_misses} allowed, deadline "
                f"{1e3 * self.PERIOD_S:g} ms, last {1e3 * dt:.1f} ms)")

    def controlled_stop(self, log: dict) -> None:
        """What the robot does when it stops on misses. Default: stands still."""

    def run_stream(self, callback, n_cycles: int, realtime: bool = False, on_miss: str = "hold",
                   max_misses: int | None = None, resume: bool = False) -> dict:
        """callback(state msg) -> reply dict (must echo msg[STAMP]), or None to end normally.

        on_miss / max_misses come from the adapter's Capabilities (declared once):
        "stop" = the robot stops itself (brand reason, maybe a controlled stop ramp);
        "hold" = the robot holds, the ADAPTER stops after more than max_misses in a row.

        realtime=False: robot time is simulated (k x period), our reply time is still
        measured on the wall clock and checked against the deadline. realtime=True:
        the robot also waits for its absolute ticks (real period and jitter, macOS).
        resume=True continues the previous stream: the misses-in-a-row count, the command, any servo
        lag and the stream reference (stream_start, e.g. RSI's nominal pose) carry over.
        """
        period = self.PERIOD_S
        log = dict(cycles=0, late=0, clamped=0, stop="", t_robot=[], t_wall=[], compute=[])
        if not resume or not hasattr(self, "_in_row"):
            self.cmd_deg = self.joints_deg.copy()
            self.stream_start()
            self.q_log = [self.joints_deg.copy()]
            self._last_step = np.zeros(6)
            self._in_row, self.last_missed = 0, False
        in_row = self._in_row
        t_start = time.perf_counter()
        for k in range(n_cycles):
            if realtime:
                while time.perf_counter() < t_start + k * period:
                    pass  # spin to the absolute tick (sleep() overshoots ~1 ms on macOS)
            stamp = self.stamp(k)
            msg = {self.STAMP: stamp, **self.state_msg()}
            t0 = time.perf_counter()
            log["t_robot"].append(k * period)
            log["t_wall"].append(t0)
            reply = callback(msg)
            dt = time.perf_counter() - t0
            log["compute"].append(dt)
            self.last_reply = reply
            if reply is None:
                break
            if dt > period or reply.get(self.STAMP) != stamp:
                # MISS: the robot never waits for us. It keeps its last target (nothing to do in a
                # kinematic mock: it is already there), and stops if too many come in a row.
                log["late"] += 1
                in_row += 1
                self._in_row, self.last_missed = in_row, True
                if max_misses is not None and in_row > max_misses:
                    if on_miss == "stop":  # the robot's own rule
                        log["stop"] = self.miss_stop_reason(in_row, dt, max_misses)
                        self.controlled_stop(log)
                    else:
                        # The robot would hold for ever: OUR ADAPTER stops it. NOTE: this is our-side
                        # logic placed inside the robot-side mock loop only for simplicity. In a real
                        # driver it belongs in the adapter, as robots/ursim_rtde._stream_loop does it.
                        log["stop"] = (f"adapter: {in_row} missed cycles in a row (> {max_misses} allowed, "
                                       f"{1e3 * period:g} ms cycle): policy too slow, stream stopped")
                    break
                self._last_step = np.zeros(6)
                self.command(None)
            else:
                in_row = self._in_row = 0
                self.last_missed = False
                try:
                    q_deg = self.apply(reply, log)
                except (ValueError, KeyError, UnreachableError) as e:
                    log["stop"] = f"{self.NAME}: {e}"
                    break
                step = q_deg - self.cmd_deg
                if not self._in_limits(q_deg) or np.any(np.abs(step) > V_MAX_DEG * period * 1.0001):
                    log["stop"] = (f"{self.NAME}: target needs a joint step above the speed limit / "
                                   f"outside the limits")
                    break
                self.command(q_deg)
                self._last_step = step
            self.q_log.append(self.joints_deg.copy())
            log["cycles"] += 1
        return log


class MockRobot(Robot):
    """Our side of a message mock: send a message, let the controller tick until done.

    Subclasses set `controller_cls` and `capabilities`.
    """

    controller_cls = FakeController

    def __init__(self, q0, T_flange_tool: Pose = T_FLANGE_TOOL_NONE, dh=UR5E_DH, joint_limits=JOINT_LIMITS,
                 **controller_kw):
        super().__init__()
        self.dh, self.joint_limits, self.T_flange_tool = dh, np.asarray(joint_limits, float), T_flange_tool
        self.controller = self.controller_cls(np.rad2deg(self.check_joints(q0)), np.rad2deg(self.joint_limits),
                                              dh, **controller_kw)

    # brand -> SI (the only place the adapter reads brand units)
    def get_joints(self) -> np.ndarray:
        c = self.controller
        v = c.read_joints()
        return np.deg2rad(v) if c.JOINTS_IN_DEG else np.asarray(v, float).copy()

    def _get_base_flange(self) -> Pose:
        return self.controller.pose_from_wire(self.controller.read_pose(), "base", "flange")

    # SI -> brand
    def _joints_to_wire(self, q) -> np.ndarray:
        return np.rad2deg(q) if self.controller.JOINTS_IN_DEG else np.asarray(q, float).copy()

    def _send(self, msg: dict) -> None:
        self._n_rejected = len(self.controller.rejected)
        self.controller.send(msg)

    def _send_joints(self, q) -> None:
        c = self.controller
        self._send({"type": c.JOINT_MSG, c.JOINT_KEY: self._joints_to_wire(q)})

    def move_pose(self, T_base_tool: Pose, wait: bool = True) -> None:
        """Native pose target: the FLANGE pose goes on the wire in brand format; the controller solves IK."""
        self._require_running()
        if (T_base_tool.parent, T_base_tool.child) != ("base", "tool"):
            raise ValueError(f"expected T_base_tool, got T_{T_base_tool.parent}_{T_base_tool.child}")
        c = self.controller
        self._target = T_base_tool  # wait() checks the pose (the controller chose the joints)
        self._send({"type": c.POSE_MSG, c.POSE_KEY: c.pose_to_wire(T_base_tool @ self.T_flange_tool.inv())})
        self.status = "moving"
        if wait:
            self.wait()

    def _moving(self) -> bool:
        return self.controller.moving

    def _wait_done(self, timeout_s: float) -> None:
        # The mock robot's clock only advances when ticked: waiting = ticking (simulated time).
        for _ in range(int(timeout_s / TICK_S)):
            if not self.controller.moving:
                break
            self.controller.tick()
        else:
            raise TimeoutError(f"{self.capabilities.brand}: move did not finish in {timeout_s:g} s")
        if len(self.controller.rejected) > self._n_rejected:
            self.status = "idle"
            raise MoveFailed(f"controller rejected the target: {self.controller.rejected[-1]}")


class StreamingMockRobot(MockRobot):
    """Our side of a streaming mock. Subclasses implement encode(target, msg, q) -> reply.

    The policy always returns joints (rad) or T_base_tool; encode() turns it into
    whatever the wire takes (capabilities.stream_target), in brand units.
    """

    def __init__(self, q0, T_flange_tool: Pose = T_FLANGE_TOOL_NONE, dh=UR5E_DH, joint_limits=JOINT_LIMITS,
                 realtime: bool = False, **controller_kw):
        super().__init__(q0, T_flange_tool, dh, joint_limits, **controller_kw)
        self.realtime = realtime
        self._q_sent = None  # last joint target we streamed (rad), reset at each new stream

    # helpers for encode(): policy output -> what the wire needs
    def target_flange(self, target) -> Pose:
        """Policy output -> T_base_flange (a joint target is checked, then FK'd)."""
        if isinstance(target, Pose):
            if (target.parent, target.child) != ("base", "tool"):
                raise ValueError(f"expected T_base_tool, got T_{target.parent}_{target.child}")
            return target @ self.T_flange_tool.inv()
        return fk(self.check_joints(target), self.dh)

    def target_joints(self, target, q_measured) -> np.ndarray:
        """Policy output -> checked joint target (rad); a jump above pi rad/s x period is refused.

        The jump is checked against OUR LAST COMMAND, not the measured joints: on a robot with servo lag
        (UR servoj lookahead) the measured joints trail the command by many periods."""
        q_ref = q_measured if self._q_sent is None else self._q_sent
        q = self.target_to_joints(target, q_ref)
        reason = self.check_stream_step(q, q_ref, self.stream_period_s)
        if reason:
            raise ValueError(reason.removeprefix("streamed target refused: "))
        self._q_sent = q
        return q

    def encode(self, target, msg: dict, q_measured: np.ndarray) -> dict:
        """Policy output -> reply dict in brand units (the stamp echo is added by the caller)."""
        raise NotImplementedError

    def _stream(self, policy, n_cycles: int, resume: bool = False) -> StreamReport:
        c = self.controller
        refused = []
        if not resume:
            self._q_sent = None

        def callback(msg: dict):
            v = msg[c.STATE_JOINTS]  # brand -> SI
            q = np.deg2rad(v) if c.JOINTS_IN_DEG else np.asarray(v, float).copy()
            self.last_cycle_missed = bool(getattr(c, "last_missed", False))  # robot held our last target
            target = policy(msg[c.STAMP] * c.STAMP_TO_S, q)
            if target is None:
                return None
            try:
                reply = self.encode(target, msg, q)
            except (ValueError, UnreachableError) as e:
                refused.append(f"streamed target refused: {e}")
                return None  # end the stream; the adapter stops the robot below
            reply[c.STAMP] = msg[c.STAMP]  # echo the cycle stamp
            return reply

        self.status = "moving"
        caps = self.capabilities
        try:
            log = c.run_stream(callback, n_cycles, self.realtime, caps.on_miss, caps.max_consecutive_misses,
                               resume=resume)
        except BaseException:
            self.stop("stream aborted by an exception")
            raise
        rep = StreamReport(cycles=log["cycles"], late=log["late"], clamped=log["clamped"],
                           t_robot=log["t_robot"], t_wall=log["t_wall"], compute=log["compute"])
        if log["stop"] or refused:
            self.stop(log["stop"] or refused[0])
        else:
            self.status = "idle"
        rep.stopped, rep.reason = self.status == "stopped", self.reason
        return rep
