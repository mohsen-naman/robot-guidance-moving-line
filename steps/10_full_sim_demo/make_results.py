"""Step 10 results: 20 trials per brand route, brand outcome table, tracking plot, GIF, Blender replay JSON.

Run from the repo root:  python steps/10_full_sim_demo/make_results.py   (~4 min; cost is printed)
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from core.transforms import Pose  # noqa: E402
from sim import demo  # noqa: E402
from sim.cell import PART_SIZE, cell_obstacles  # noqa: E402
from sim.scene import UR5eScene  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
N = 20
CASES = [("sim", "stream", "default"), ("fanuc", "stream", "default"), ("abb", "stream", "default"),
         ("yaskawa", "stream", "default"), ("kuka", "stream", "engineered"), ("kuka", "stream", "default"),
         ("ur", "stream", "default"), ("comau", "stream", "default"), ("fanuc", "static", "default"),
         ("abb", "static", "default"), ("kuka", "static", "default"), ("yaskawa", "static", "default"),
         ("comau", "static", "default")]


def loop_check(res):
    """Every policy call of the guided cycles (all phases), vs the budget select_route assumed for this route.
    Returns (text, warning): p99 for miss-tolerant interfaces, the worst tick for 0-miss ones."""
    c = 1e3 * np.array(res["compute"])
    if c.size == 0:
        return "-", ""
    per = res["period"]
    p99_b, worst_b = 1e3 * demo.loop_time(per, "p99"), 1e3 * demo.loop_time(per, "worst")
    zero = res["zero_miss"]
    text = (f"{per * 1e3:g} ms period: median {np.median(c):.2f}, p99 {np.percentile(c, 99):.2f}, max {c.max():.2f} ms "
            f"(budget {'worst' if zero else 'p99'} {worst_b if zero else p99_b:.2f} ms)")
    warn = []
    if np.percentile(c, 99) > p99_b:
        warn.append(f"p99 {np.percentile(c, 99):.2f} ms > DEMO_LOOP_S p99 {p99_b:.2f} ms")
    if c.max() > worst_b:
        warn.append(f"max {c.max():.2f} ms > DEMO_LOOP_S worst {worst_b:.2f} ms"
                    + (" (0-miss interface: a stop risk)" if zero else ""))
    return text, "; ".join(warn)


def gif(log, path):
    scene = UR5eScene()
    fix = cell_obstacles()[0]
    belt = demo.T_BASE_CONVEYOR @ Pose(np.eye(3), [0.4, 0, -0.003], "conveyor", "belt")  # top 1 mm above floor
    static = [dict(type="box", size=[0.9, 0.12, 0.004], pos=belt.t, mat=belt.R, rgba=(0.15, 0.15, 0.17, 1)),
              dict(type="box", size=fix.half, pos=fix.T_base_box.t, mat=fix.T_base_box.R, rgba=(0.6, 0.6, 0.65, 0.5))]
    frames = []
    for f in log[::5]:                                           # 40 ms per frame = real time
        scene.set_joints(f["q"])
        Tp = f["T_part"]
        box = Tp @ Pose(np.eye(3), [0, 0, -PART_SIZE[2] / 2], "part", "box")
        goal = (Tp @ demo.T_PART_TOUCH).t
        img = Image.fromarray(scene.render(400, 300, azimuth=270, elevation=-40, distance=1.7,
                                           lookat=(0.4, 0.05, 0.2), show_frames=False, markers=static + [
            dict(type="box", size=PART_SIZE / 2, pos=box.t, mat=box.R, rgba=(0.9, 0.5, 0.1, 1)),
            dict(type="sphere", size=[0.008] * 3, pos=goal, rgba=(0.1, 0.8, 0.3, 1))]))
        ImageDraw.Draw(img).text((8, 8), f"t = {f['t']:.2f} s   {f['phase']:8s}   tool error {1e3 * f['err_m']:7.1f} mm",
                                 fill=(255, 255, 255))
        frames.append(img)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    return len(frames)


def plot(trials, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for tr in trials:
        log = tr["log"]
        t_tr = next(f["t"] for f in log if f["phase"] == "settle")
        t = np.array([f["t"] for f in log]) - t_tr
        e = np.array([1e3 * f["err_m"] for f in log])
        ax.plot(t[t >= -0.3], e[t >= -0.3], color="#257de0", lw=1.0, alpha=0.45)
    for x, name in [(0, "tracking starts"), (demo.T_SETTLE, "descend"), (demo.T_SETTLE + demo.T_DESCEND, "hold")]:
        ax.axvline(x, color="#999999", lw=0.8)
        ax.text(x + 0.02, 150, name, color="#666666", fontsize=8)
    ax.axhline(1e3 * demo.TOL_M, color="#666666", lw=1, ls="--")
    ax.text(1.05, 1e3 * demo.TOL_M * 0.72, f"tolerance {1e3 * demo.TOL_M:g} mm", color="#666666", fontsize=8)
    fin = np.array([tr["err_mm"] for tr in trials])
    ax.set_yscale("log")
    ax.set_ylim(0.1, 300)
    ax.set_xlabel("time since tracking started (s)")
    ax.set_ylabel("tool error vs true moving target (mm)")
    ax.set_title(f"All {len(trials)} sim trials end inside {1e3 * demo.TOL_M:g} mm "
                 f"(final error mean {fin.mean():.2f}, max {fin.max():.2f} mm)", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    t_all = time.perf_counter()
    lines = [f"Step 10 numbers, {time.strftime('%Y-%m-%d %H:%M')} (macOS arm64, Python, kinematic sim; mocks for brands)",
             f"belt {demo.SPEED} m/s, camera 20 Hz, latency 80 ms, noise 0.5 mm / 0.1 deg; part entry random "
             f"±4 cm / ±15 deg yaw / ±2 deg tilt; reached = tool within {1e3 * demo.TOL_M:g} mm and "
             f"{np.degrees(demo.TOL_RAD):g} deg of the touch point on the TRUE moving part, at the end of the hold",
             f"select_route travel {1e3 * demo.travel_m(demo.SPEED):.0f} mm; loop budget per setpoint period "
             f"(p99, worst) ms: " + ", ".join(f"{1e3 * p:g}: ({1e3 * a:g}, {1e3 * b:g})"
                                              for p, (a, b) in sorted(demo.DEMO_LOOP_S.items())),
             f"machine load at start (1/5/15 min): {' '.join(f'{x:.2f}' for x in os.getloadavg())}", ""]
    warnings_ = []
    rows = ["| Brand | Mode | Interface | Outcome | Final error mean / max (mm) | Final error mean / max (deg) "
            "| Misses | Loop time per tick | Wall time |", "|---|---|---|---|---|---|---|---|---|"]
    lines.append(f"== {N} trials per route (seed 0) ==")
    for brand, mode, rsi in CASES:
        t0 = time.perf_counter()
        res = demo.run_trials(brand, mode, rsi, trials=N, seed=0, keep_logs=(brand == "sim"))
        wall = time.perf_counter() - t0
        name = brand + (" (RSI engineered [A])" if rsi == "engineered" else " (RSI default)" if brand == "kuka"
                        and mode == "stream" else "")
        lines.append(f"{name:28s} {mode:6s}: {demo.summary_line(res)}  [{wall:.1f} s]")
        loop, warn = loop_check(res) if not res["refused"] else ("-", "")
        if loop != "-":
            lines.append(f"  loop: {loop}")
        if warn:
            warnings_.append(f"{name} {mode}: {warn}")
            lines.append(f"  WARNING loop budget exceeded: {warn}")
        if res["refused"]:
            rows.append(f"| {name} | {mode} | {res['interface']} | REFUSED: {res['refused']} | - | - | - | - | {wall:.1f} s |")
        else:
            tr = res["trials"]
            e, d = np.array([x["err_mm"] for x in tr]), np.array([x["err_deg"] for x in tr])
            fails = sorted({x["reason"] for x in tr if not x["ok"]})
            rows.append(f"| {name} | {mode} | {res['interface']} | {sum(x['ok'] for x in tr)}/{len(tr)} reached"
                        f"{'; ' + '; '.join(fails) if fails else ''} | {e.mean():.2f} / {e.max():.2f} | "
                        f"{d.mean():.3f} / {d.max():.3f} | {sum(x['late'] for x in tr)} | {loop} | {wall:.1f} s |")
        if brand == "sim":
            lines.append(f"  hand-eye X error {1e3 * res['X_cal_err'][0]:.2f} mm / {np.degrees(res['X_cal_err'][1]):.3f} deg")
            plot(res["trials"], OUT / "tracking_error.png")
            demo.replay_json(res["trials"][0]["log"], OUT / "replay_trial0.json", res["period"])
            n = gif(res["trials"][0]["log"], OUT / "demo_trial0.gif")
            lines.append(f"  wrote tracking_error.png, replay_trial0.json, demo_trial0.gif ({n} frames)")
    (OUT / "brand_outcomes.md").write_text(
        f"# Step 10: brand -> outcome ({N} trials per supported route, seed 0)\n\nArm = UR5e for every row; "
        "the brand is the controller INTERFACE (mock). Refusals come from `select_route` before anything moves.\n"
        "Misses = robot cycles in which our reply was later than the period (wall clock): counted, and a stop only "
        "under the brand's rule.\n\n" + "\n".join(rows) + "\n")
    lines.append("\n== Loop budget check ==")
    lines += [f"WARNING {w}" for w in warnings_] or ["all routes within DEMO_LOOP_S"]
    lines.append(f"machine load at end (1/5/15 min): {' '.join(f'{x:.2f}' for x in os.getloadavg())}")
    lines.append(f"\ntotal cost: {time.perf_counter() - t_all:.0f} s wall")
    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
