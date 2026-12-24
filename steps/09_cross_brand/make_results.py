"""Step 9 results: capabilities table, round-trip errors, stream period/jitter, late-reply behaviour.

Run from the repo root:  python steps/09_cross_brand/make_results.py
URSim rows are measured only if URSim is running (ursim.sh start && ursim.sh power).
Writes results/capabilities.md, results/numbers.txt, results/sim_step4.png.
"""

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from control.static_guidance import T_FLANGE_TOOL_NONE, correct_path, correct_waypoints, teach_path  # noqa: E402
from core.transforms import Pose, pose_error, rotvec_to_matrix  # noqa: E402
from robots.brand_mock import ABBLikeRobot, KUKARSILikeRobot  # noqa: E402
from robots.sim_robot import SimRobot  # noqa: E402
from robots.ursim_rtde import URSimRobot, ursim_reachable  # noqa: E402
from sim.cell import (T_BASE_PARTREF, T_FLANGE_TOOL, WAYPOINT_NAMES, measurement_joints,  # noqa: E402
                      taught_waypoints_in_base)

OUT = Path(__file__).resolve().parent / "results"
DELTA = np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1])
TAUGHT = teach_path(T_BASE_PARTREF, taught_waypoints_in_base(), WAYPOINT_NAMES)
T_PART = T_BASE_PARTREF @ Pose(rotvec_to_matrix([0, 0, np.radians(5)]), [0.02, -0.01, 0], "part", "part")


def make(name, tool=T_FLANGE_TOOL_NONE, **kw):
    r = {"sim": lambda: SimRobot(None, tool), "abb": lambda: ABBLikeRobot(measurement_joints(), tool),
         "kuka": lambda: KUKARSILikeRobot(measurement_joints(), tool, **kw),
         "ursim": lambda: URSimRobot(T_flange_tool=tool)}[name]()
    if name == "ursim":
        r.reset(unlock_protective_stop=True)  # test/sim only: on a cell this is an operator action
    r.move_joints(measurement_joints(r.dh))
    return r


def round_trip(r) -> tuple[float, float]:
    q1 = r.get_joints() + DELTA
    r.move_joints(q1)
    e_q = float(np.abs(r.get_joints() - q1).max())
    T = r.fk_tool(r.get_joints() - DELTA)
    r.move_pose(T)
    return e_q, pose_error(r.get_tcp_pose(), T)[0]


def step4(r) -> float:
    res = correct_path(T_PART, TAUGHT, r.get_joints(), dh=r.dh, joint_limits=r.joint_limits,
                       T_flange_tool=r.T_flange_tool)
    assert res.accepted, res.reason
    err = 0.0
    for q, T in zip(res.q_path, correct_waypoints(T_PART, TAUGHT)):
        r.move_joints(q)
        err = max(err, pose_error(r.get_tcp_pose(), T)[0])
    return err


def ramp_stream(r, seconds):
    T0 = r.get_tcp_pose()
    n = int(round(seconds / r.capabilities.period_s))
    rep = r.stream(lambda t, q: Pose(T0.R, T0.t + [0.002 * min(t / (seconds / 2), 1), 0, 0], "base", "tool"), n)
    if r.capabilities.clock_owner == "robot" and hasattr(r, "rtde"):
        time.sleep(0.3)  # servoj lookahead: let URSim settle on the last target
    return rep, pose_error(r.get_tcp_pose(), Pose(T0.R, T0.t + [0.002, 0, 0], "base", "tool"))[0]


def fmt_stats(s, unit=1e3):
    return f"mean {s['mean'] * unit:.3f} ms, std {s['std'] * unit:.3f} ms, min {s['min'] * unit:.3f}, max {s['max'] * unit:.3f}"


def main():
    names = ["sim", "abb", "kuka"] + (["ursim"] if ursim_reachable() else [])
    lines, caps_rows = [], []
    lines.append(f"Step 9 numbers, {time.strftime('%Y-%m-%d %H:%M')} (macOS arm64, Python; URSim 5.26 x86 under emulation)")
    lines.append("URSim measured: " + ("yes" if "ursim" in names else "NO (not reachable)"))
    for name in names:
        r = make(name)
        c = r.capabilities
        caps_rows.append(f"| {c.brand} | {c.interface} | {c.boundary_units} | {'yes' if c.streaming else 'no'} | "
                         f"{'-' if c.period_s is None else f'{1e3 * c.period_s:g} ms'} | {c.clock_owner} | "
                         f"{c.stream_target or '-'} | "
                         f"{'-' if c.max_correction_m is None else f'±{1e3 * c.max_correction_m:g} mm / ±{np.degrees(c.max_correction_rad):g}°, stop > {1e3 * c.max_total_correction_m:g} mm'} | "
                         f"{'-' if c.max_consecutive_misses is None else c.max_consecutive_misses} | "
                         f"{'yes' if c.has_controller_timestamp else 'no'} |")
        lines.append(f"\n== {c.brand} ==")
        e_q, e_T = round_trip(r)
        lines.append(f"round trip: move_joints max joint error {e_q:.2e} rad; move_pose TCP error {e_T:.2e} m")
        lines.append(f"FK vs controller-reported pose: {pose_error(r.get_tcp_pose(), r.fk_tool(r.get_joints()))[0]:.2e} m")
        if name == "ursim":
            r.close()
        r = make(name, T_FLANGE_TOOL)
        lines.append(f"step-4 correct_path executed through the interface: max waypoint error {step4(r):.2e} m (6 waypoints)")
        if c.streaming:
            r.move_joints(measurement_joints(r.dh))
            seconds = 2.0 if name == "ursim" else 1.0
            rep, err = ramp_stream(r, seconds)
            lines.append(f"stream {rep.cycles} cycles ({seconds:g} s, 2 mm ramp): stopped={rep.stopped} late={rep.late} "
                         f"final error {err:.2e} m")
            lines.append(f"  period, robot clock : {fmt_stats(rep.period_stats('t_robot'))}")
            lines.append(f"  period, PC wall     : {fmt_stats(rep.period_stats('t_wall'))}")
            comp = np.asarray(rep.compute)
            lines.append(f"  our reply time      : median {1e3 * np.median(comp):.3f} ms, p99 {1e3 * np.percentile(comp, 99):.3f} ms, "
                         f"max {1e3 * comp.max():.3f} ms (deadline {1e3 * c.period_s:g} ms)")
        if name == "ursim":
            r.close()

    # KUKA mock in real-time mode: the robot side spins to absolute 4 ms ticks on macOS.
    r = make("kuka", realtime=True)
    rep = r.stream(lambda t, q: q, 500)
    lines.append("\n== KUKA-RSI-like mock, realtime=True (robot side waits for absolute 4 ms ticks, 2 s) ==")
    lines.append(f"  period, PC wall: {fmt_stats(rep.period_stats('t_wall'))}; late={rep.late}")

    # Late-reply behaviour.
    lines.append("\n== late-reply / lost-message behaviour ==")
    r = make("kuka")

    def slow(t, q):
        if t >= 0.020 - 1e-9:
            time.sleep(0.005)
        return q
    rep = r.stream(slow, 50)
    lines.append(f"KUKA-RSI mock, every reply 5 ms late from t = 20 ms: cycles={rep.cycles} late={rep.late} -> {rep.reason!r}")
    r = make("kuka")
    T0 = r.get_tcp_pose()
    rep = r.stream(lambda t, q: Pose(T0.R, T0.t + [0.008, 0, 0], "base", "tool"), 10)
    lines.append(f"KUKA-RSI mock, asks +8 mm: clamped={rep.clamped}, moved {1e3 * (r.get_tcp_pose().t - T0.t)[0]:.3f} mm")
    rep = make("kuka").stream(lambda t, q: Pose(T0.R, T0.t + [0.005, 0.005, 0], "base", "tool"), 10)
    lines.append(f"KUKA-RSI mock, asks (5, 5, 0) mm = 7.07 mm: {rep.reason!r}")
    r = make("abb")
    T_a = r.fk_tool(r.get_joints() + DELTA)
    r.move_pose(T_a, wait=False)
    r.controller.tick(500)
    r.controller.tick(1000)
    r.controller.send({"type": "robtarget", "pose": [400, 0, 400, 2, 0, 0, 0]})
    r.controller.tick(100)
    lines.append(f"ABB-like mock, 1000 ticks (4 s) without messages + one corrupt message: pose error vs last target "
                 f"{pose_error(r.get_tcp_pose(), T_a)[0]:.2e} m, status {r.status!r}, rejected: {r.controller.rejected[-1]!r}")
    if "ursim" in names:
        r = make("ursim")

        def silent(t, q):
            if 0.1 <= t < 0.1021:
                time.sleep(0.4)
            return q
        rep = r.stream(silent, 2000)
        lines.append(f"URSim, PC silent for 400 ms (RTDE watchdog 20 Hz): {rep.reason!r}")
        r.reset(unlock_protective_stop=True)
        r.close()

    # Slow policy (6 ms per cycle) on every streaming adapter: what each one declares and does.
    lines.append("\n== slow policy: 6 ms per cycle ==")
    for name in [n for n in names if n != "abb"]:
        r = make(name)

        def slow6(t, q):
            time.sleep(0.006)
            return q
        rep = r.stream(slow6, 300)
        span = (rep.t_robot[-1] - rep.t_robot[0], rep.t_wall[-1] - rep.t_wall[0]) if len(rep.t_robot) > 1 else (0, 0)
        lines.append(f"{r.capabilities.brand}: cycles={rep.cycles} late/missed={rep.late} stopped={rep.stopped} "
                     f"robot-time span {span[0]:.3f} s vs wall {span[1]:.3f} s; reason {rep.reason!r}")
        if name == "ursim":
            r.close()

    # A move that cannot execute (drives off) must fail, not report success.
    lines.append("\n== move that cannot execute ==")
    for name in [n for n in names if n != "sim"]:
        r = make(name)
        if name == "ursim":
            from robots.ursim_rtde import dashboard
            dashboard("power off")
            time.sleep(1.0)
        else:
            r.controller.motors_on = False
        try:
            r.move_joints(r.get_joints() + DELTA)
            lines.append(f"{r.capabilities.brand}: REPORTED SUCCESS (bug)")
        except Exception as e:  # noqa: BLE001 - we report the type
            lines.append(f"{r.capabilities.brand}: {type(e).__name__}: {e}")
        if name == "ursim":
            dashboard("power on")
            time.sleep(3.0)
            dashboard("brake release")
            while r.state()["robot_mode"] != 7:
                time.sleep(0.5)
            r.close()

    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
    head = ("| Adapter | Interface | Units / rotation at the boundary | Streaming | Period | Clock owner | "
            "Stream target | Correction limits | Late replies allowed | Controller timestamp |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n")
    (OUT / "capabilities.md").write_text(head + "\n".join(caps_rows) + "\n")
    print("\n".join(lines))

    # One picture: the sim robot at the last corrected waypoint, driven through the interface.
    import matplotlib.pyplot as plt
    r = make("sim", T_FLANGE_TOOL)
    step4(r)
    marks = [dict(type="sphere", size=[0.008] * 3, pos=T.t, rgba=(0.1, 0.8, 0.2, 1))
             for T in correct_waypoints(T_PART, TAUGHT)]
    marks.append(dict(type="box", size=[0.10, 0.06, 0.02], pos=(T_PART @ Pose(np.eye(3), [0, 0, -0.02], "part", "c")).t,
                      mat=T_PART.R, rgba=(0.9, 0.5, 0.1, 0.8)))
    plt.imsave(OUT / "sim_step4.png", r.scene.render(800, 600, lookat=(0.45, 0.1, 0.2), distance=1.6, markers=marks))


if __name__ == "__main__":
    main()
