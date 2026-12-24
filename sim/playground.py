"""Step 10 playground: the guided cell live in the MuJoCo viewer, any brand's interface.

    bash steps/10_full_sim_demo/play.sh --brand fanuc        (macOS: runs `python .venv/bin/mjpython`)

The arm is always the UR5e; --brand picks which controller INTERFACE (mock) drives it. The on-screen
panel shows the route (or the refusal), what that controller receives each cycle, in its own units,
the miss counters, the tracking error and the status. Keys (viewer window focused):
    arrows      nudge the part 1 cm (up/down = along the belt, left/right = across)
    = / -       belt faster / slower (0.05 m/s steps);  0  stop the belt
    R           new part at the belt entry (also after a stop)
Ctrl + right-drag on the part (after a double-click) may also move it: the pose is read back each frame.

`Playground.step()` is the whole live logic without a viewer (tests call it headless).
"""

from __future__ import annotations

import argparse
import gc
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.transforms import Pose, pose_error  # noqa: E402
from sim import demo  # noqa: E402
from sim.cell import PART_SIZE, X_TRUE, cell_obstacles  # noqa: E402
from sim.conveyor import T_BASE_CONVEYOR, T_CONVEYOR_PART0  # noqa: E402
from sim.scene import SCENE_XML  # noqa: E402
from trajectories.joint import sample_fixed_rate, waypoints  # noqa: E402

# Wire field labels, per reply key of the brand mocks (display only).
WIRE_LABELS = {"data": "X Y Z W P R", "cartesian": "x y z q1 q2 q3 q4", "servoj_q": "q1 q2 q3 q4 q5 q6",
               "RKorr": "X Y Z A B C", "incr": "X Y Z Rx Ry Rz", "jnt_target": "J1 J2 J3 J4 J5 J6"}
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262   # GLFW key codes
# The guided zone ends at y = 0.70 m: the part leaves the cell there (route travel 0.99 m, inside the KUKA
# engineered 1 m total-correction limit; the visible belt runs on).
NUDGE_M, SPEED_STEP, BELT_END_Y = 0.01, 0.05, 0.70
FRAME_S = 1 / 30                                             # viewer frame = this much robot time


def travel_to_belt_end() -> float:
    """select_route input: the playground follows the part (hover, no touch) until it leaves at BELT_END_Y."""
    x_end = (T_BASE_CONVEYOR.inv() @ Pose(np.eye(3), [0.0, BELT_END_Y, 0.0], "base", "p")).t[0]
    belt = Pose(np.eye(3), [x_end, 0, 0], "conveyor", "conveyor")
    p_end = (T_BASE_CONVEYOR @ belt @ T_CONVEYOR_PART0 @ demo.T_PART_HOVER).t
    return float(np.linalg.norm(p_end - (demo.T_BASE_FLANGE_LOOK @ demo.T_FLANGE_TOOL).t))


class Playground:
    def __init__(self, brand="sim", rsi="default", mode="stream", seed=0, speed=demo.SPEED):
        kw = {"data_style": "cartesian"} if (brand, mode) == ("fanuc", "stream") else {}
        self.args = (brand, mode, rsi, kw)
        self.robot, self.route = demo.routed_robot(brand, mode, rsi, speed, travel=travel_to_belt_end(), **kw)
        self.brand, self.caps, self.speed, self.rng = brand, self.robot.capabilities, speed, np.random.default_rng(seed)
        self.dt = self.robot.stream_period_s or 0.008
        self.cm = demo.collision_model(self.robot)
        self.misses = self.misses_frame = 0
        self.resume, self.rt_ratio = False, 1.0   # resume: the next chunk continues the running stream
        self.stop_reason, self.queue, self.t_stopped = "", None, None
        self.X_cal = demo.calibrate(self.robot, self.cm, self.rng) if self.route.ok else None
        self.new_part()

    # -- user actions -------------------------------------------------------------------
    def new_part(self):
        """Fresh part at the belt entry; the robot goes back to the look pose (streamed, collision-checked)."""
        if self.robot.status == "stopped":
            self.robot.reset()                                  # operator acknowledges the stop
        self.resume = False
        self.cycle = demo.GuidedCycle(self.robot, self.X_cal, demo.random_conveyor(self.rng, self.speed),
                                      self.rng, self.cm, touch=False)
        self.stop_reason, self.t_stopped, self.queue = "", None, None
        if self.route.ok and self.cm.clearance(self.robot.get_joints()).distance >= self.cm.margin:
            plan = demo.plan_motion(self.cm, self.robot.get_joints(), [demo.Q_LOOK], self.robot.joint_limits)
            if plan.ok and not np.allclose(self.robot.get_joints(), demo.Q_LOOK):
                _, qs, _, _ = sample_fixed_rate(waypoints(self.robot.get_joints(), plan.waypoints), self.dt)
                self.queue = demo.Replay(self.robot, qs[1:])
        elif self.route.ok:
            demo.move_to(self.robot, self.cm, demo.Q_LOOK)       # start inside the margin: retreat first

    def T_part_now(self) -> Pose:
        return self.cycle.conv.T_base_part(self.cycle.t)

    def move_part(self, T_base_part: Pose):
        self.cycle.set_part(T_base_part, self.speed)

    def nudge(self, along=0.0, across=0.0):
        d = Pose(np.eye(3), [along, across, 0.0], "conveyor", "conveyor")
        T_cp = T_BASE_CONVEYOR.inv() @ self.T_part_now()
        self.move_part(T_BASE_CONVEYOR @ d @ T_cp)

    def set_speed(self, v):
        T_now = self.T_part_now()
        self.speed = float(np.clip(v, 0.0, 0.5))
        self.cycle.set_part(T_now, self.speed)
        # Re-check the route for the new belt: same brand rules and loop budget, travel to the belt end.
        brand, mode, rsi, kw = self.args
        route = demo.select_route(self.caps, "tracking", travel_to_belt_end(), demo.loop_budget(self.caps), margin=1.0)
        if not route.ok and self.route.ok:
            self.robot.stop(f"route re-check at {self.speed:.2f} m/s: {route.reason}")
            self.stop_reason = f"robot stopped: {self.robot.reason}"
        self.route = route

    def key(self, k: int):
        acts = {KEY_UP: lambda: self.nudge(along=NUDGE_M), KEY_DOWN: lambda: self.nudge(along=-NUDGE_M),
                KEY_LEFT: lambda: self.nudge(across=NUDGE_M), KEY_RIGHT: lambda: self.nudge(across=-NUDGE_M),
                ord("="): lambda: self.set_speed(self.speed + SPEED_STEP), 334: lambda: self.set_speed(self.speed + SPEED_STEP),
                ord("-"): lambda: self.set_speed(self.speed - SPEED_STEP), 333: lambda: self.set_speed(self.speed - SPEED_STEP),
                ord("0"): lambda: self.set_speed(0.0), ord("R"): self.new_part}
        if k in acts:
            acts[k]()

    # -- one viewer frame of robot time ---------------------------------------------------
    def step(self, frame_s: float = FRAME_S):
        """Advance ~frame_s of robot time: return move, or the guided cycle (look/plan/approach/track)."""
        n, c = max(1, int(round(frame_s / self.dt))), self.cycle
        self.misses_frame = 0
        t_wall = time.perf_counter()
        gc.disable()                                            # no GC pause inside the robot's cycles
        try:
            self._step(n, c)
        finally:
            gc.enable()
        self.rt_ratio = (n * self.dt) / max(time.perf_counter() - t_wall, 1e-9)  # < 1: slower than real time

    def _stream(self, policy, n):
        """One chunk of n cycles. A chunk that ran out of cycles is CONTINUED by the next one (resume): the
        miss-in-a-row count and the RSI correction reference persist; a policy that ended (None) or a stop
        starts a fresh stream next time."""
        rep = self.robot.stream(policy, n, resume=self.resume)
        self.resume = rep.cycles == n and not rep.stopped
        return rep

    def _step(self, n, c):
        if not self.route.ok:                                   # refused: the robot never moves
            c.t += n * self.dt
        elif self.robot.status == "stopped":                    # stopped (e.g. a missed deadline): never stream
            c.t += n * self.dt                                  # again; the belt runs on, new_part() resets
            self.stop_reason = self.stop_reason or f"robot stopped: {self.robot.reason}"
        elif self.queue:                                        # going back to the look pose
            self._count(self._stream(self.queue, n))
            if self.queue.k == len(self.queue.qs) and np.allclose(self.robot.get_joints(), self.queue.qs[-1], atol=1e-6):
                self.queue = None                               # arrived
        elif c.phase == "plan":
            self.resume = False
            c.plan()
        elif c.phase in ("look", "approach", "track"):
            self._count(self._stream(c.policy, n))
            if c.reason or self.robot.status == "stopped":
                self.stop_reason = c.reason or f"robot stopped: {self.robot.reason}"
        else:                                                   # failed (braked) or done: the belt runs on
            c.t += n * self.dt
            self.stop_reason = self.stop_reason or c.reason
        if self.stop_reason and self.t_stopped is None:
            self.t_stopped = c.t
        if self.T_part_now().t[1] > BELT_END_Y or (self.t_stopped is not None and c.t - self.t_stopped > 2.0):
            self.new_part()                                     # part left the cell / 2 s after a stop

    def _count(self, rep):
        self.misses_frame = rep.late
        self.misses += rep.late
        if rep.stopped:
            self.stop_reason = f"robot stopped: {rep.reason}"

    # -- what the panel shows -----------------------------------------------------------
    def wire_text(self) -> str:
        c = self.caps
        if not c.streaming:
            return f"{c.boundary_units} (messages only)"
        head = f"{c.boundary_units} @ {1e3 * self.robot.stream_period_s:g} ms, {c.stream_target}"
        ctl = getattr(self.robot, "controller", None)
        if ctl is None:     # the sim robot: joints straight into MuJoCo qpos
            return f"{head}: q = " + " ".join(f"{v:.3f}" for v in self.robot.get_joints()) + " rad"
        reply = ctl.last_reply
        if reply is None:
            return f"{head}: nothing sent yet"
        for key, labels in WIRE_LABELS.items():
            if key in reply:
                return f"{head}: " + ", ".join(f"{n}={v:.2f}" for n, v in zip(labels.split(), reply[key]))
        return head

    def overlay(self) -> tuple[str, str]:
        c, cy = self.caps, self.cycle
        arm = ("UR5e arm, MuJoCo kinematic sim (no brand)" if self.brand == "sim"
               else f"UR5e arm, {self.brand.upper()} controller interface (mock)")
        route = self.route.route if self.route.ok else f"REFUSED: {self.route.reason}"
        err = f"{1e3 * cy.log[-1]['err_m']:.2f} mm (tool vs true hover point)" if cy.log else "-"
        if not self.route.ok:
            status = "refused: robot not moved (safe)"
        elif self.stop_reason:
            status = f"STOPPED: {self.stop_reason}"
        else:
            status = "returning to look pose" if self.queue else cy.phase
        miss = f"{self.misses_frame} this frame, {self.misses} total; on miss: {c.on_miss or '-'}"
        if c.max_consecutive_misses is not None:
            miss += f", stop after > {c.max_consecutive_misses} in a row"
        cal = "-" if self.X_cal is None else "{:.2f} mm / {:.3f} deg".format(
            1e3 * pose_error(self.X_cal, X_TRUE)[0], np.degrees(pose_error(self.X_cal, X_TRUE)[1]))
        rows = [("Arm", arm), ("Interface", f"{c.brand}: {c.interface}"), ("Route", route),
                ("Controller gets", self.wire_text()), ("Misses", miss), ("Tracking error", err),
                ("Status", status), ("Belt", f"{self.speed:.2f} m/s, part y = {self.T_part_now().t[1]:+.3f} m"),
                ("Hand-eye X error", cal),
                ("Sim time", f"{cy.t:.2f} s" + ("" if self.rt_ratio >= 1.0 else
                                                f"  SLOWER THAN REAL TIME (x{self.rt_ratio:.2f})"))]
        left, right = [], []
        for name, val in rows:
            lines = textwrap.wrap(val, 70) or [""]
            left += [name] + [""] * (len(lines) - 1)
            right += lines
        return "\n".join(left), "\n".join(right)


# --------------------------------------------------------------------------------------
# Viewer (macOS: needs mjpython for launch_passive)
# --------------------------------------------------------------------------------------
def build_model():
    """Menagerie scene + belt, fixture wall and a mocap part (visual only, no physics is stepped)."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    wb = spec.worldbody

    def box(body, name, half, pos, quat, rgba):
        g = body.add_geom()
        g.name, g.type, g.size, g.pos, g.quat, g.rgba = name, mujoco.mjtGeom.mjGEOM_BOX, half, pos, quat, rgba
        g.contype = g.conaffinity = 0
    belt_c = T_BASE_CONVEYOR @ Pose(np.eye(3), [0.4, 0, -0.005], "conveyor", "belt")
    box(wb, "belt", [0.9, 0.12, 0.005], belt_c.t, belt_c.quat, [0.2, 0.2, 0.22, 1])
    fix = cell_obstacles()[0]
    box(wb, "fixture", fix.half, fix.T_base_box.t, fix.T_base_box.quat, [0.6, 0.6, 0.65, 0.6])
    part = wb.add_body()
    part.name, part.mocap = "part", True
    box(part, "part_box", PART_SIZE / 2, [0, 0, -PART_SIZE[2] / 2], [1, 0, 0, 0], [0.9, 0.5, 0.1, 1])
    model = spec.compile()
    return model, mujoco.MjData(model)


def run_viewer(pg: Playground, seconds: float | None = None):
    import mujoco
    import mujoco.viewer
    m, d = build_model()
    names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
             "wrist_3_joint"]
    qadr = [m.joint(n).qposadr[0] for n in names]
    mocap = m.body("part").mocapid[0]
    keys, frames = [], 0
    t0, written = time.perf_counter(), None
    with mujoco.viewer.launch_passive(m, d, key_callback=keys.append) as v:
        while v.is_running() and (seconds is None or time.perf_counter() - t0 < seconds):
            t_frame = time.perf_counter()
            with v.lock():
                if written is not None and np.linalg.norm(d.mocap_pos[mocap] - written) > 1e-3:  # user drag
                    T = pg.T_part_now()
                    pg.move_part(Pose(T.R, [*d.mocap_pos[mocap][:2], T.t[2]], "base", "part"))
            while keys:
                pg.key(keys.pop(0))
            pg.step()
            T = pg.T_part_now()
            with v.lock():
                d.qpos[qadr] = pg.robot.get_joints()
                d.mocap_pos[mocap], d.mocap_quat[mocap] = T.t, T.quat
                written = T.t.copy()
                mujoco.mj_forward(m, d)
            # set_texts takes the viewer lock itself: calling it inside `with v.lock()` deadlocks.
            v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, *pg.overlay()),
                         (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "Keys",
                          "arrows: nudge part | = / -: belt speed | 0: stop belt | R: new part")])
            v.sync()
            frames += 1
            time.sleep(max(0.0, FRAME_S - (time.perf_counter() - t_frame)))
    return frames


def main(argv=None):
    ap = argparse.ArgumentParser(description="Step 10 playground (MuJoCo viewer)")
    ap.add_argument("--brand", default="sim", choices=["fanuc", "abb", "ur", "kuka", "yaskawa", "comau", "sim"])
    ap.add_argument("--mode", default="stream", choices=["stream", "static"])
    ap.add_argument("--rsi", default="default", choices=["default", "engineered"], help="KUKA RSI limit profile")
    ap.add_argument("--seconds", type=float, default=None, help="close after this many seconds (for checks)")
    a = ap.parse_args(argv)
    pg = Playground(a.brand, a.rsi, a.mode)
    frames = run_viewer(pg, a.seconds)
    print(f"viewer closed after {frames} frames; last panel:")
    print("\n".join(f"{x:16s} {y}" for x, y in zip(*(s.split("\n") for s in pg.overlay()))))


if __name__ == "__main__":
    main()
