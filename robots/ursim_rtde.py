"""Adapter (c): a UR e-Series (URSim in Docker) over RTDE + URScript.

Why our own ~100-line RTDE client: the `ur_rtde` wheel installs on macOS arm64
and its RTDEReceiveInterface works against URSim 5.26, but its control
interface times out ("Failed to start RTDE data synchronization") under x86
emulation. The RTDE protocol is small and documented (UR "RTDE guide"), and
writing it shows exactly what "the robot owns the clock" means: our loop
BLOCKS on the controller's data package (500 Hz, stamped with controller time)
and answers with input registers. Commands go as URScript over the secondary
interface (port 30002): movej for point-to-point, and a servoj loop that reads
the target from input_double_register_24..29 for streaming. An RTDE watchdog
in that script stops the program if our input stops arriving.

Units at the boundary: m, rad, rotation vector (already SI: brand_formats.from_ur).
Frames: actual_TCP_pose is the controller's TCP in the UR "Base" frame (= our DH
base). We read tcp_offset too and strip it, so the flange pose is right whatever
TCP the installation holds; our scripts also set_tcp(0), and the TCP lives on
the PC side (Robot.T_flange_tool), as for the other adapters.
URSim uses the nominal UR5e DH table (core.ur5e.UR5E_DH).

Start URSim with steps/09_cross_brand/ursim.sh start && ./ursim.sh power.
"""

import select
import socket
import struct
import time

import numpy as np

from control.static_guidance import T_FLANGE_TOOL_NONE
from core.brand_formats import from_ur
from core.transforms import Pose
from core.ur5e import JOINT_LIMITS, UR5E_DH, UnreachableError
from robots.interface import (ARRIVAL_TOL_RAD, CLOCK_ROBOT, Capabilities, MoveFailed, Robot, RobotStopped,
                              StreamReport)

HOST = "127.0.0.1"
RTDE_PORT, SECONDARY_PORT, DASHBOARD_PORT = 30004, 30002, 29999
RTDE_PERIOD = 0.002  # s, e-Series controller cycle (500 Hz)

_FMT = {"DOUBLE": "d", "UINT64": "Q", "UINT32": "I", "INT32": "i", "BOOL": "?", "UINT8": "B",
        "VECTOR6D": "6d", "VECTOR3D": "3d", "VECTOR6INT32": "6i", "VECTOR6UINT32": "6I"}
_V, _O, _I, _S, _P, _U, _M = (ord(c) for c in "VOISPUM")  # RTDE package types
RUNTIME_PLAYING = 2
SAFETY_NORMAL, SAFETY_PROTECTIVE_STOP = 1, 3
ROBOT_MODE_RUNNING = 7
ROBOT_MODE_NAMES = {-1: "NO_CONTROLLER", 0: "DISCONNECTED", 1: "CONFIRM_SAFETY", 2: "BOOTING", 3: "POWER_OFF",
                    4: "POWER_ON", 5: "IDLE (brakes on)", 6: "BACKDRIVE", 7: "RUNNING", 8: "UPDATING_FIRMWARE"}
# Consecutive controller cycles we may miss (our reply not in before the next package)
# before we stop streaming: 5 x 2 ms = 10 ms, well inside the 50 ms RTDE watchdog.
MAX_MISSED_CYCLES = 5
V_MOVEJ_MAX, A_MOVEJ_MAX = np.pi, 15.0  # rad/s, rad/s^2: sanity bounds for movej v, a
SAFETY_NAMES = {1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY", 5: "SAFEGUARD_STOP",
                6: "SYSTEM_EMERGENCY_STOP", 7: "ROBOT_EMERGENCY_STOP", 8: "VIOLATION", 9: "FAULT"}

OUTPUTS = ["timestamp", "actual_q", "actual_TCP_pose", "tcp_offset", "robot_mode", "runtime_state", "safety_mode"]
INPUTS = [f"input_double_register_{24 + i}" for i in range(6)] + ["input_int_register_24", "input_int_register_25"]

# Streaming program: servoj to the 6 registers every controller cycle while int25 == 1.
# int24 is our heartbeat counter; the watchdog stops the program if it is not
# updated at >= 20 Hz (50 ms without our input).
SERVO_SCRIPT = """def guide_servo():
  set_tcp(p[0, 0, 0, 0, 0, 0])
  rtde_set_watchdog("input_int_register_24", 20, "stop")
  while read_input_integer_register(25) == 1:
    q = [read_input_float_register(24), read_input_float_register(25), read_input_float_register(26),
         read_input_float_register(27), read_input_float_register(28), read_input_float_register(29)]
    servoj(q, t=0.002, lookahead_time=0.1, gain=300)
  end
  stopj(4.0)
end
"""


def ursim_reachable(host: str = HOST, timeout: float = 0.5) -> bool:
    try:
        socket.create_connection((host, RTDE_PORT), timeout=timeout).close()
        return True
    except OSError:
        return False


class RTDEClient:
    """Minimal RTDE protocol v2 client: one output recipe, one input recipe."""

    def __init__(self, host: str = HOST, frequency: float = 500.0):
        self.sock = socket.create_connection((host, RTDE_PORT), timeout=5.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self._request(_V, struct.pack(">H", 2))[0] != 1:
            raise ConnectionError("RTDE protocol v2 refused")
        reply = self._request(_O, struct.pack(">d", frequency) + ",".join(OUTPUTS).encode())
        self.out_types = reply[1:].decode().split(",")
        if "NOT_FOUND" in self.out_types:
            raise ConnectionError(f"RTDE output recipe not accepted: {self.out_types}")
        self.out_fmt = ">B" + "".join(_FMT[t] for t in self.out_types)
        reply = self._request(_I, ",".join(INPUTS).encode())
        self.in_id, self.in_types = reply[0], reply[1:].decode().split(",")
        if "IN_USE" in self.in_types or "NOT_FOUND" in self.in_types:
            raise ConnectionError(f"RTDE input recipe not accepted: {self.in_types}")
        self.in_fmt = ">B" + "".join(_FMT[t] for t in self.in_types)
        if self._request(_S)[0] != 1:
            raise ConnectionError("RTDE start refused")

    def _send(self, kind: int, payload: bytes = b"") -> None:
        self.sock.sendall(struct.pack(">HB", 3 + len(payload), kind) + payload)

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("RTDE connection closed")
            buf += chunk
        return buf

    def _read_package(self) -> tuple[int, bytes]:
        size, kind = struct.unpack(">HB", self._read_exact(3))
        return kind, self._read_exact(size - 3)

    def _request(self, kind: int, payload: bytes = b"") -> bytes:
        self._send(kind, payload)
        while True:
            k, body = self._read_package()
            if k == kind:
                return body

    def receive(self, latest: bool = False) -> dict:
        """Block until the next data package (the robot's clock). latest=True drops older buffered ones."""
        state = None
        while True:
            if state is not None and not (latest and select.select([self.sock], [], [], 0)[0]):
                return state
            kind, body = self._read_package()
            if kind == _U:
                vals = struct.unpack(self.out_fmt, body)[1:]
                state, i = {}, 0
                for name, t in zip(OUTPUTS, self.out_types):
                    n = 6 if t.startswith("VECTOR6") else 3 if t.startswith("VECTOR3") else 1
                    state[name] = np.array(vals[i:i + n]) if n > 1 else vals[i]
                    i += n

    def send_inputs(self, q, heartbeat: int, run: int) -> None:
        self._send(_U, struct.pack(self.in_fmt, self.in_id, *q, heartbeat, run))

    def close(self) -> None:
        try:
            self._send(_P)
        finally:
            self.sock.close()


def send_script(script: str, host: str = HOST) -> None:
    with socket.create_connection((host, SECONDARY_PORT), timeout=5.0) as s:
        s.sendall(script.encode())


def dashboard(cmd: str, host: str = HOST) -> str:
    with socket.create_connection((host, DASHBOARD_PORT), timeout=5.0) as s:
        s.recv(1024)
        s.sendall((cmd + "\n").encode())
        return s.recv(1024).decode().strip()


class URSimRobot(Robot):
    capabilities = Capabilities(
        brand="UR e-Series (URSim 5.26, emulated)", interface="RTDE 500 Hz + URScript servoj / movej",
        boundary_units="m, rad; rotation vector (rx, ry, rz)", streaming=True, period_s=RTDE_PERIOD,
        clock_owner=CLOCK_ROBOT, stream_target="joints", on_miss="hold", max_consecutive_misses=MAX_MISSED_CYCLES,
        miss_note="a miss = a 2 ms controller cycle with no new input from us (gap in the RTDE timestamps); "
                  "servoj holds the last target, OUR adapter stops after 5 in a row, the robot's own RTDE "
                  "watchdog protective-stops after 50 ms without input",
        has_controller_timestamp=True, source="S: RTDE guide (2 ms e-Series, watchdog)",
        moving_line="documented: RTDE servoj streaming (e-Series, UR Series), S", moving_line_status="documented")

    def __init__(self, host: str = HOST, T_flange_tool: Pose = T_FLANGE_TOOL_NONE,
                 v: float = 1.05, a: float = 1.4):
        super().__init__()
        if not (0.0 < v <= V_MOVEJ_MAX and 0.0 < a <= A_MOVEJ_MAX):
            raise ValueError(f"movej v must be in (0, {V_MOVEJ_MAX:.4f}] rad/s and a in (0, {A_MOVEJ_MAX:g}] rad/s^2, "
                             f"got v={v}, a={a}")
        self.host, self.v, self.a = host, float(v), float(a)
        self.dh, self.joint_limits, self.T_flange_tool = UR5E_DH, JOINT_LIMITS.copy(), T_flange_tool
        self.rtde = RTDEClient(host)
        self._heartbeat = 0

    def close(self) -> None:
        self.rtde.close()

    def reset(self, unlock_protective_stop: bool = False) -> None:
        """Acknowledge our stop. unlock_protective_stop=True also unlocks a CONTROLLER
        protective stop through the dashboard server.

        TEST / SIMULATION ONLY. On a real cell, unlocking a protective stop is an
        operator action on the pendant, after someone has looked at why it happened;
        software must never do it on its own. UR refuses to unlock within 5 s of the
        stop, hence the retry loop.
        """
        if not unlock_protective_stop:
            if self.state()["safety_mode"] != SAFETY_NORMAL:
                raise RobotStopped("URSim controller is not in NORMAL safety mode: the operator must unlock it")
            super().reset()
            return
        t_end = time.perf_counter() + 15.0
        while self.state()["safety_mode"] == SAFETY_PROTECTIVE_STOP and time.perf_counter() < t_end:
            dashboard("close safety popup", self.host)
            dashboard("unlock protective stop", self.host)
            time.sleep(0.5)
        if self.state()["safety_mode"] != SAFETY_NORMAL:
            raise RobotStopped(f"URSim safety mode {self.state()['safety_mode']} after reset")
        super().reset()

    def state(self) -> dict:
        return self.rtde.receive(latest=True)

    def get_joints(self) -> np.ndarray:
        return self.state()["actual_q"].copy()

    def _get_base_flange(self) -> Pose:
        # actual_TCP_pose is the CONTROLLER's TCP, whatever the installation or the last
        # set_tcp() made it (URSim's default installation has one 400 mm out). Remove it
        # explicitly, so our TCP (T_flange_tool) is applied exactly once.
        st = self.state()
        T_base_ctcp = from_ur(st["actual_TCP_pose"], "base", "controller_tcp")
        T_flange_ctcp = from_ur(st["tcp_offset"], "flange", "controller_tcp")
        return T_base_ctcp @ T_flange_ctcp.inv()

    def _write_target(self, q, run: int) -> None:
        self._heartbeat += 1
        self.rtde.send_inputs(q, self._heartbeat, run)

    def _wait_program(self, playing: bool, timeout: float) -> bool:
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if (self.rtde.receive()["runtime_state"] == RUNTIME_PLAYING) == playing:
                return True
        return False

    def _send_joints(self, q) -> None:
        st = self.state()
        if st["robot_mode"] != ROBOT_MODE_RUNNING:  # powered off / brakes on: movej cannot run
            raise MoveFailed(f"URSim robot mode {ROBOT_MODE_NAMES.get(st['robot_mode'], st['robot_mode'])}, "
                             f"not RUNNING: move not sent")
        self._write_target(st["actual_q"], run=0)  # make sure no servo loop is waiting on us
        qs = ", ".join(f"{x:.9f}" for x in q)
        send_script(f"def guide_move():\n  set_tcp(p[0, 0, 0, 0, 0, 0])\n"
                    f"  movej([{qs}], a={self.a:.6f}, v={self.v:.6f})\nend\n", self.host)
        # Accepted = running. A tiny move may finish before we look, so "never saw it
        # run" alone is not a failure: wait() then checks that the robot ARRIVED.
        self._started = self._wait_program(True, 3.0)

    def _moving(self) -> bool:
        return self.state()["runtime_state"] == RUNTIME_PLAYING

    def _wait_done(self, timeout_s: float) -> None:
        if not self._wait_program(False, timeout_s):
            raise TimeoutError("URSim: movej did not finish")
        st = self.state()
        if st["safety_mode"] != SAFETY_NORMAL:
            self.stop(f"URSim safety mode {SAFETY_NAMES.get(st['safety_mode'], st['safety_mode'])} after movej")
            raise RobotStopped(self.reason)
        if not self._started and np.abs(st["actual_q"] - self._target).max() > ARRIVAL_TOL_RAD:
            raise MoveFailed(f"URSim: movej program never started (robot mode "
                             f"{ROBOT_MODE_NAMES.get(st['robot_mode'], st['robot_mode'])}) and the robot is not at the target")

    def _stream(self, policy, n_cycles: int, resume: bool = False) -> StreamReport:
        if resume:
            raise NotImplementedError("URSim adapter: resume not supported (each stream starts the servo program)")
        rep = StreamReport()
        st = self.rtde.receive(latest=True)
        q_cmd = st["actual_q"].copy()
        self._write_target(q_cmd, run=1)  # registers hold "stay here" BEFORE the program starts
        send_script(SERVO_SCRIPT, self.host)
        try:
            if not self._wait_program(True, 5.0):
                self.stop("URSim: servo program did not start")
            else:
                self.status = "moving"
                q_cmd = self._stream_loop(policy, n_cycles, rep, q_cmd)
        finally:
            self._write_target(q_cmd, run=0)    # leave the servo loop (stopj), on ANY exit
            self._wait_program(False, 5.0)
            if self._status != "stopped":
                self._status = "idle"
        rep.stopped, rep.reason = self._status == "stopped", self.reason
        return rep

    def _stream_loop(self, policy, n_cycles: int, rep: StreamReport, q_cmd):
        self.rtde.receive(latest=True)          # drop packets buffered while the program started
        t0 = ts_prev = None
        missed_in_row = 0
        for _ in range(n_cycles):
            # The robot's clock: block until a package is there, and take the NEWEST one.
            # Older buffered packages are stale; feeding them to the policy would let a
            # slow policy run further and further behind the robot (a growing backlog).
            st = self.rtde.receive(latest=True)
            t_arrival = time.perf_counter()
            if st["runtime_state"] != RUNTIME_PLAYING or st["safety_mode"] != SAFETY_NORMAL:
                self.stop(f"URSim: servo program stopped by the controller (safety mode "
                          f"{SAFETY_NAMES.get(st['safety_mode'], st['safety_mode'])}): RTDE watchdog "
                          f"(no input for > 50 ms) or protective stop")
                break
            ts = st["timestamp"]
            if ts_prev is not None:
                # Controller cycles that passed without a reply from us (we were too slow).
                missed = max(int(round((ts - ts_prev) / RTDE_PERIOD)) - 1, 0)
                self.last_cycle_missed = missed > 0
                rep.late += missed
                missed_in_row = missed_in_row + missed if missed else 0
                if missed_in_row > MAX_MISSED_CYCLES:
                    self.stop(f"URSim: {missed_in_row} controller cycles missed in a row "
                              f"(> {MAX_MISSED_CYCLES} allowed): policy too slow for the "
                              f"{1e3 * RTDE_PERIOD:g} ms clock")
                    break
            ts_prev = ts
            t0 = ts if t0 is None else t0  # stream time starts at 0, like the other adapters
            rep.t_robot.append(ts)
            rep.t_wall.append(t_arrival)
            target = policy(ts - t0, st["actual_q"].copy())
            if target is None:
                break
            try:
                q = self.target_to_joints(target, q_cmd)
                reason = self.check_stream_step(q, q_cmd, RTDE_PERIOD)
            except (UnreachableError, ValueError) as e:
                reason = f"streamed target refused: {e}"
            if reason:
                self.stop(reason)
                break
            self._write_target(q, run=1)
            rep.compute.append(time.perf_counter() - t_arrival)
            q_cmd = q
            rep.cycles += 1
        return q_cmd
