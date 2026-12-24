"""Step 10 capstone: a guided UR5e calibrates, follows a part on a moving conveyor and reaches it.

Only wiring, no new algorithm. Pipeline (the step that owns each piece in brackets):
  route check from capabilities [9b] -> hand-eye calibration through the robot interface [3]
  -> part at a random pose on the moving belt [7] -> noisy, delayed camera [7]
  -> part pose from the flange pose AT CAPTURE [4] -> Kalman filter + prediction [7]
  -> corrected target + plausibility/IK/limit checks (correct_path) [4]
  -> collision-checked approach [6], timed as an S-curve [5] -> tracking + descent [7]
  -> every motion through `make_robot(brand)` [9/9b]. Kinematic sim: "reached" = the tool is
  within TOL of the touch point on the TRUE moving part (no grasp physics).

Frames: base, flange, camera, tool, part, conveyor (sim/conveyor.py). Units: m, rad, s.

    python sim/demo.py --trials 20 --seed 0 [--brand fanuc] [--rsi engineered] [--out DIR]
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calib.hand_eye import calibrate_eye_in_hand, plan_calibration_joints  # noqa: E402
from control.static_guidance import TaughtPath, correct_path, measure_part_pose  # noqa: E402
from control.tracking import ConstantVelocityKF, PoseHistory, TrackingConfig, TrackingController  # noqa: E402
from core.transforms import Pose, pose_error, rotvec_to_matrix  # noqa: E402
from core.ur5e import ik_closest  # noqa: E402
from planning.collision import CollisionModel  # noqa: E402
from planning.motion import plan_motion  # noqa: E402
from robots.factory import make_robot, select_route  # noqa: E402
from sim.camera import SimCamera  # noqa: E402
from sim.cell import (PART_SIZE, Q_HOME, T_BASE_CALTARGET, T_FLANGE_TOOL, T_PART_TOOL_TAUGHT, X_TRUE, cell_obstacles,  # noqa: E402
                      random_part_pose)
from sim.conveyor import T_BASE_CONVEYOR, T_CONVEYOR_PART0, Conveyor, DelayedCamera  # noqa: E402
from sim.scene import MENAGERIE_JOINT_LIMITS, MENAGERIE_UR5E_DH  # noqa: E402
from trajectories.joint import sample_fixed_rate, waypoints  # noqa: E402

SPEED = 0.2                        # m/s belt speed (as step 7)
T_LOOK, T_SETTLE, T_DESCEND, T_HOLD = 0.3, 0.8, 1.0, 0.8  # s, phases of one cycle
TOL_M, TOL_RAD = 3e-3, np.radians(1.0)    # "reached": tool within this of the touch point
T_PART_HOVER, T_PART_TOUCH = T_PART_TOOL_TAUGHT[0], T_PART_TOOL_TAUGHT[1]  # taught approach / seam start
# Look pose: flange 0.45 m above the belt, upstream, yawed like the nominal part (keeps RSI rotations small).
T_BASE_FLANGE_LOOK = Pose(rotvec_to_matrix([0, 0, 0.3]) @ rotvec_to_matrix([np.pi, 0, 0]), [0.5, -0.25, 0.45],
                          "base", "flange")
Q_LOOK = ik_closest(T_BASE_FLANGE_LOOK, Q_HOME, MENAGERIE_UR5E_DH)
ENTRY_SHIFT = Pose(np.eye(3), [-0.10, 0, 0], "conveyor", "conveyor")
RETREAT_M = 0.05                   # lift when a move starts inside the collision margin
MAX_STREAM_S = 15.0
# OUR loop time per tick, measured on THIS demo's policy, PER SETPOINT PERIOD: the step-7 brake check simulates
# the stop over a 2 s horizon = 2 s / period ticks, so a faster robot costs us more per tick. GC off, Python,
# macOS arm64, measured with another process at 100 % CPU (make_results re-measures and WARNS if exceeded).
# The step-9b constant PYTHON_LOOP_BUDGET_S (1.1 ms) was measured WITHOUT collision checks.
#   period: (p99, worst) in s
DEMO_LOOP_S = {0.008: (0.0022, 0.0065), 0.004: (0.0031, 0.0065), 0.002: (0.0055, 0.0070)}


def loop_time(period: float, stat: str = "p99") -> float:
    """Measured loop time for a setpoint period; a period faster than the table costs at least the 2 ms entry."""
    key = min((p for p in DEMO_LOOP_S if p >= period - 1e-12), default=max(DEMO_LOOP_S))
    return DEMO_LOOP_S[key][0 if stat == "p99" else 1]


def zero_miss(caps) -> bool:
    """The interface stops on ONE late reply (FANUC-like)."""
    return caps.on_miss == "stop" and caps.max_consecutive_misses == 0


def loop_budget(caps):
    """period -> budget for select_route, with margin 1 (the statistic IS the margin):
    - interfaces that tolerate misses (hold / stop after > n in a row): p99 <= period. An isolated late reply
      costs one resent setpoint (time-elastic); a stop needs n+1 in a row.
    - interfaces that stop on ONE late reply (FANUC-like, 0 misses): the WORST tick must fit in the period.
      A wall-clock worst case on a desktop OS is a measured bound, not a guarantee (the step-8 RT loop is)."""
    stat = "worst" if zero_miss(caps) else "p99"
    return lambda period: loop_time(period, stat)


def routed_robot(brand="sim", mode=None, rsi="default", speed=SPEED, travel=None, **kw):
    """(robot, route): route from capabilities + our budget; the robot streams at the route's setpoint period
    (e.g. UR: servoj at 4 ms on its 2 ms clock, with the lookahead lag in capabilities.setpoint_lag_s)."""
    robot = make_cell_robot(brand, mode, rsi, **kw)
    route = select_route(robot.capabilities, "tracking", travel_m(speed) if travel is None else travel,
                         loop_budget(robot.capabilities), margin=1.0)
    if route.ok and route.period_s != robot.stream_period_s:
        robot = make_cell_robot(brand, mode, rsi, setpoint_period_s=route.period_s, **kw)
    return robot, route


def make_cell_robot(brand="sim", mode=None, rsi="default", **kw):
    """The brand's adapter on the SCENE's kinematics (Menagerie DH + limits), the cell's TCP."""
    mode = mode or "stream"
    if (brand, mode) == ("kuka", "stream"):
        kw["limits"] = rsi
    if brand not in ("sim",):
        kw.update(dh=MENAGERIE_UR5E_DH, joint_limits=MENAGERIE_JOINT_LIMITS)
    return make_robot(brand, mode, q0=Q_LOOK, T_flange_tool=T_FLANGE_TOOL, **kw)


def collision_model(robot):
    """Static obstacles only: the fixture wall (+ floor). The moving part is NOT an obstacle (step-7 carry-over)."""
    return CollisionModel(robot.dh, [cell_obstacles()[0]], margin=0.02, T_flange_tool=robot.T_flange_tool)


def travel_m(speed):
    """select_route input: how far the TCP gets from the pose where the guided stream starts (look pose).

    End point = the touch point on the nominal part after the whole cycle (approach <= 1.2 s); the farthest
    point of a straight-ish path from the look pose, so the Euclidean distance bounds every per-axis offset.
    """
    t_end = T_LOOK + 1.2 + T_SETTLE + T_DESCEND + T_HOLD
    belt = Pose(np.eye(3), [speed * t_end, 0, 0], "conveyor", "conveyor")
    p_end = (T_BASE_CONVEYOR @ belt @ ENTRY_SHIFT @ T_CONVEYOR_PART0 @ T_PART_TOUCH).t
    return float(np.linalg.norm(p_end - (T_BASE_FLANGE_LOOK @ T_FLANGE_TOOL).t))


def move_to(robot, cm, q_goal, stream=True):
    """Collision-checked move (step 6) executed as straight joint lines (step 5): "" or the refusal reason."""
    q = robot.get_joints()
    if cm.clearance(q).distance < cm.margin:  # plan_motion refuses a start inside the margin: lift first
        T = robot.fk_tool(q)
        _go(robot, [robot.ik(Pose(T.R, T.t + [0, 0, RETREAT_M], "base", "tool"), q)], stream)
        q = robot.get_joints()
    plan = plan_motion(cm, q, [q_goal], robot.joint_limits)
    if not plan.ok:
        return f"approach plan: {plan.reason}"
    return _go(robot, plan.waypoints, stream)


def _go(robot, wps, stream):
    if not stream:  # point-to-point messages (calibration): the controller interpolates
        for w in wps:
            robot.move_joints(w)
        return ""
    _, qs, _, _ = sample_fixed_rate(waypoints(robot.get_joints(), wps), robot.stream_period_s)
    rep = robot.stream(Replay(robot, qs[1:]), int(MAX_STREAM_S / robot.stream_period_s))
    return rep.reason if rep.stopped else ""


class Replay:
    """Stream a sampled trajectory, TIME-ELASTIC: after a missed cycle the robot held its last target, so
    resend the sample it missed instead of the next one. Skipping ahead would ask for 2+ steps in one cycle,
    which a fast move turns into a joint-speed stop (found on the 4 ms "hold" brands). A miss = 1 cycle late.
    The miss comes from the ADAPTER (robot.last_cycle_missed: deadline / controller stamps), not from comparing
    joints: measured joints trail the command on a real robot (servo lag), so that test would fire every cycle.
    Note: hold-then-resend is a velocity 0 -> v step in one cycle (no position jump, an acceleration spike that
    the robot's own filter must absorb)."""

    def __init__(self, robot, qs):
        self.robot, self.qs, self.k = robot, list(qs), 0

    def __call__(self, _t, q):
        if self.k > 0 and self.robot.last_cycle_missed:
            return self.qs[self.k - 1]                          # last sample not applied: send it again
        if self.k == len(self.qs):
            return None
        self.k += 1
        return self.qs[self.k - 1]


def calibrate(robot, cm, rng, n=12):
    """Step 3 through the interface: PTP to n views of a fixed target, read the flange pose, AX = XB."""
    Q = plan_calibration_joints(T_BASE_CALTARGET, X_TRUE, 2 * n, np.radians(45.0), rng, Q_HOME, dh=robot.dh)
    cam, T_bf, T_ct = SimCamera(X_TRUE, T_BASE_CALTARGET, rng=rng), [], []
    for q in Q:
        if len(T_bf) == n:
            break
        if cm.clearance(q).distance < cm.margin or move_to(robot, cm, q, stream=False):
            continue                                                    # view hits floor/wall, or no free path
        T_bf.append(robot.get_tcp_pose() @ robot.T_flange_tool.inv())   # the robot's report
        T_ct.append(cam.observe(T_bf[-1]))                               # kinematic: report = truth
    if len(T_bf) < n // 2:
        raise RuntimeError(f"calibration: only {len(T_bf)} reachable views")
    move_to(robot, cm, Q_LOOK, stream=False)
    return calibrate_eye_in_hand(T_bf, T_ct)


def random_conveyor(rng, speed=SPEED):
    """Part enters 10 cm upstream of the step-7 entry, at a random shift (±4 cm), yaw (±15°), tilt (±2°)."""
    T_base_part0 = random_part_pose(rng, T_BASE_CONVEYOR @ ENTRY_SHIFT @ T_CONVEYOR_PART0, xy=0.04)
    return Conveyor(T_BASE_CONVEYOR, speed, T_BASE_CONVEYOR.inv() @ T_base_part0)


class GuidedCycle:
    """One part, one robot. `policy(t, q)` goes to robot.stream(); planning runs BETWEEN streams.

    phase: look -> plan -> approach -> track (settle, descend, hold) -> done | failed.
    touch=False (playground): hover above the part and follow it until stopped.
    """

    def __init__(self, robot, X_cal, conv, rng, cm, touch=True, seed=0):
        self.robot, self.X_cal, self.conv, self.cm, self.touch, self.seed = robot, X_cal, conv, cm, touch, seed
        self.dt = robot.stream_period_s                         # setpoint period (UR: 4 ms on a 2 ms clock)
        self.lag = robot.capabilities.setpoint_lag_s            # servo lookahead: predict this much further
        self.camera = DelayedCamera(X_TRUE, rng=rng)           # images with the TRUE mount
        self.history = PoseHistory(horizon=1.0)
        self.kf = ConstantVelocityKF()                          # look-phase estimate, for the intercept
        self.pending, self.R_part = [], None
        self.t, self.phase, self.reason, self.queue, self.ctrl = 0.0, "look", "", [], None
        self.log = []                                           # per tick: dict (see replay_json)
        self.t_track, self.q_sent = None, None                  # q_sent: last tracking setpoint (for a resend)
        self.compute = []                                       # wall time of every policy call (s)

    def set_part(self, T_base_part_now: Pose, speed: float) -> None:
        """Playground: the part is HERE now and moves at `speed` from now on."""
        shift = Pose(np.eye(3), [-speed * self.t, 0, 0], "conveyor", "conveyor")
        self.conv = Conveyor(T_BASE_CONVEYOR, speed, shift @ T_BASE_CONVEYOR.inv() @ T_base_part_now)

    def T_part_tool(self) -> Pose:
        if not self.touch or self.t_track is None:
            return T_PART_HOVER
        s = np.clip((self.t - self.t_track - T_SETTLE) / T_DESCEND, 0.0, 1.0)
        s = s * s * (3 - 2 * s)                                 # smoothstep: no velocity step at the ends
        return Pose(T_PART_HOVER.R, (1 - s) * T_PART_HOVER.t + s * T_PART_TOUCH.t, "part", "tool")

    def sub_phase(self) -> str:
        if self.phase != "track" or not self.touch:
            return self.phase
        dt = self.t - self.t_track
        return "settle" if dt < T_SETTLE else "descend" if dt < T_SETTLE + T_DESCEND else "hold"

    def policy(self, _t_stream, q):
        """One robot cycle: joints in, next joint target out (None ends this stream)."""
        t, r = self.t, self.robot
        T_bt = r.fk_tool(q)
        self.history.add(t, T_bt @ r.T_flange_tool.inv())
        new = self.camera.poll(t, self.conv, self.history.at, self.history)
        T_goal = self.conv.T_base_part(t) @ self.T_part_tool()
        e_t, e_r = pose_error(T_bt, T_goal)
        self.log.append(dict(t=t, q=np.asarray(q).copy(), T_part=self.conv.T_base_part(t), T_tool=T_bt,
                             err_m=e_t, err_rad=e_r, phase=self.sub_phase()))
        self.t = t + self.dt
        if self.phase == "look":
            self.pending += new                                 # fused into the controller in plan()
            for m in new:
                T_bp = measure_part_pose(m.T_base_flange, self.X_cal, m.T_camera_part)
                self.kf.update(m.t_capture, T_bp.t)
                self.R_part = T_bp.R
            if t >= T_LOOK and self.kf.n_updates >= 3:
                self.phase = "plan"
                return None                                     # plan outside the robot's cycle
            return q
        if self.phase == "approach":
            self.ctrl.ingest(new)                               # ~1 image per tick: no backlog at hand-over
            target = self.queue(t, q)
            if target is not None:
                return target
            self.phase, self.t_track = "track", t
        if self.phase == "track":
            if self.q_sent is not None and r.last_cycle_missed:
                self.ctrl.ingest(new)
                return self.q_sent                              # missed cycle: resend, never ask for 2 steps
            self.ctrl.cfg.T_part_tool = self.T_part_tool()
            sp = self.ctrl.step(t, new)
            if sp.status == "stopped":
                self.reason = self.reason or f"tracking stopped: {sp.reason}"
                if np.max(np.abs(sp.qd)) < 1e-4:                # braked to standstill
                    self.phase = "failed"
                    return None
            elif self.touch and t >= self.t_track + T_SETTLE + T_DESCEND + T_HOLD:
                self.phase = "done"
                return None
            self.q_sent = sp.q
            return sp.q
        return None

    def plan(self) -> None:
        """Intercept: predict where the part will be when the approach ends, correct, check, plan, time."""
        r, q_now, t_meet = self.robot, self.robot.get_joints(), self.t + 1.0
        for _ in range(3):                                      # approach duration <-> meeting point
            p, _, _ = self.kf.predict(t_meet)
            T_pred = Pose(self.R_part, p, "base", "part")
            # Reference = the nominal part at the measured belt position: the step-4 plausibility clamp
            # then checks the lateral/yaw offset on the belt (8 cm / 20 deg), not the belt travel.
            x = (T_BASE_CONVEYOR.inv() @ T_pred).t[0]
            T_ref = T_BASE_CONVEYOR @ Pose(np.eye(3), [x, 0, 0], "conveyor", "conveyor") @ T_CONVEYOR_PART0
            res = correct_path(T_pred, TaughtPath(T_ref, (T_PART_HOVER, T_PART_TOUCH), ("hover", "touch")),
                               q_now, dh=r.dh, joint_limits=r.joint_limits, T_flange_tool=r.T_flange_tool)
            if not res.accepted:
                return self._fail(f"corrected target refused: {res.reason}")
            plan = plan_motion(self.cm, q_now, res.q_path[:1], r.joint_limits, seed=self.seed)
            if not plan.ok:
                return self._fail(f"approach plan: {plan.reason}")
            traj = waypoints(q_now, plan.waypoints)
            t_meet = self.t + traj.duration + self.lag          # the robot arrives `lag` after the command
        _, qs, _, _ = sample_fixed_rate(traj, self.dt)
        self.queue = Replay(r, qs[1:])
        cfg = TrackingConfig(T_PART_HOVER, self.X_cal, r.T_flange_tool, r.dh, r.joint_limits, dt=self.dt,
                             collision_model=self.cm, command_latency=self.lag)
        self.ctrl = TrackingController(cfg, qs[-1])             # built here: ~ms, not inside a robot cycle
        self.ctrl.ingest(self.pending)                          # the look-phase backlog, OUTSIDE the cycle
        self.pending = []
        self.phase = "approach"

    def _fail(self, reason):
        self.phase, self.reason = "failed", reason

    def run(self, max_s=MAX_STREAM_S) -> dict:
        """Demo driver: stream until done/failed. Returns misses and the robot's stop reason."""
        late = 0
        while self.phase not in ("done", "failed"):
            if self.phase == "plan":
                self.plan()
                continue
            gc.collect()
            gc.disable()                                        # no GC pause inside the robot's cycle
            try:
                rep = self.robot.stream(self.policy, int(max_s / self.dt))
            finally:
                gc.enable()
            late += rep.late
            self.compute += rep.compute
            if rep.stopped:
                self._fail(f"robot stopped: {rep.reason}")
            elif self.phase in ("look", "approach", "track"):
                self._fail("stream ended early (max time)")
        return dict(late=late)


def run_trials(brand="sim", mode=None, rsi="default", trials=20, seed=0, speed=SPEED, keep_logs=False):
    """Route check -> calibrate once (commissioning) -> `trials` part cycles. Returns a summary dict."""
    robot, route = routed_robot(brand, mode, rsi, speed)
    out = dict(brand=brand, mode=mode or "stream", rsi=rsi, interface=robot.capabilities.interface,
               route=route.route, refused=route.reason, warning=route.warning, trials=[], compute=[],
               period=robot.stream_period_s,
               zero_miss=zero_miss(robot.capabilities))
    if not route.ok:                                            # refuse BEFORE moving
        return out
    rng = np.random.default_rng(seed)
    cm = collision_model(robot)
    X_cal = calibrate(robot, cm, rng)
    out["X_cal_err"] = pose_error(X_cal, X_TRUE)
    for k in range(trials):
        trial_rng = np.random.default_rng([seed, k])
        if robot.status == "stopped":
            robot.reset()                                       # operator acknowledges a stop
        reason = move_to(robot, cm, Q_LOOK)
        cyc = GuidedCycle(robot, X_cal, random_conveyor(trial_rng, speed), trial_rng, cm, seed=k)
        info = cyc.run() if not reason else dict(late=0)
        out["compute"] += cyc.compute
        last = cyc.log[-1] if cyc.log else None
        ok = cyc.phase == "done" and last["err_m"] <= TOL_M and last["err_rad"] <= TOL_RAD
        why = reason or cyc.reason or ("" if ok else f"not within tolerance ({1e3 * last['err_m']:.1f} mm; "
                                                    f"{info['late']} missed cycles in this trial)")
        out["trials"].append(dict(ok=ok, reason=why, err_mm=1e3 * last["err_m"] if last else np.nan,
                                  err_deg=np.degrees(last["err_rad"]) if last else np.nan, late=info["late"],
                                  log=cyc.log if keep_logs else None))
    return out


def summary_line(res) -> str:
    if res["refused"]:
        return f"REFUSED: {res['refused']}"
    tr = res["trials"]
    e = np.array([x["err_mm"] for x in tr if x["ok"]])
    d = np.array([x["err_deg"] for x in tr if x["ok"]])
    fails = sorted({x["reason"] for x in tr if not x["ok"]})
    s = f"{sum(x['ok'] for x in tr)}/{len(tr)} reached"
    if e.size:
        s += f"; final error mean {e.mean():.2f} / max {e.max():.2f} mm, mean {d.mean():.3f} / max {d.max():.3f} deg"
    s += f"; misses {sum(x['late'] for x in tr)}"
    return s + (f"; failures: {fails}" if fails else "")


def replay_json(log, path, dt):
    """Blender replay: one frame per robot cycle. Poses as position (m) + quaternion (w, x, y, z), base frame."""
    def pose(T):
        return dict(p=np.round(T.t, 6).tolist(), q_wxyz=np.round(T.quat, 6).tolist())
    fix = cell_obstacles()[0]
    doc = dict(format="step10-replay-v1", units="m, rad, s (except err_mm: mm); quaternion w,x,y,z (Hamilton); "
               "frame = robot base = MuJoCo world", robot="UR5e (MuJoCo Menagerie joint order)", dt=dt,
               part_size=PART_SIZE.tolist(), part_frame="top-face centre (box centre is part_size[2]/2 below)",
               fixture=dict(**pose(fix.T_base_box), half=fix.half.tolist()), conveyor=pose(T_BASE_CONVEYOR),
               frames=[dict(t=round(f["t"], 6), q=np.round(f["q"], 6).tolist(), part=pose(f["T_part"]),
                            tool=pose(f["T_tool"]), err_mm=round(1e3 * f["err_m"], 4), phase=f["phase"])
                       for f in log])
    Path(path).write_text(json.dumps(doc))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--brand", default="sim", choices=["sim", "fanuc", "abb", "ur", "kuka", "yaskawa", "comau"])
    ap.add_argument("--mode", default=None, choices=[None, "static", "stream"])
    ap.add_argument("--rsi", default="default", choices=["default", "engineered"])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=SPEED)
    ap.add_argument("--json", default=None, help="write the first trial as a Blender replay JSON")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    res = run_trials(a.brand, a.mode, a.rsi, a.trials, a.seed, a.speed, keep_logs=bool(a.json))
    print(f"{a.brand} ({res['interface']}): {summary_line(res)}  [{time.perf_counter() - t0:.1f} s wall]")
    if res.get("warning"):
        print(f"  warning: {res['warning']}")
    for k, x in enumerate(res["trials"]):
        print(f"  trial {k:2d}: {'OK  ' if x['ok'] else 'FAIL'} {x['err_mm']:7.3f} mm {x['err_deg']:6.3f} deg "
              f"misses {x['late']} {x['reason']}")
    if a.json and res["trials"]:
        replay_json(res["trials"][0]["log"], a.json, res["period"])
    return res


if __name__ == "__main__":
    main()
