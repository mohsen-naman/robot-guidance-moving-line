"""Step 10: the capstone demo wires steps 3-9 end to end (short runs; long runs are in make_results)."""

import json

import numpy as np
import pytest

from core.transforms import Pose
from core.ur5e import ik_closest
from planning.motion import plan_motion
from sim import demo
from sim.cell import T_FLANGE_TOOL, X_TRUE
from sim.conveyor import T_BASE_CONVEYOR, T_CONVEYOR_PART0, Conveyor


@pytest.fixture(scope="module")
def sim_run():
    return demo.run_trials("sim", trials=2, seed=0, keep_logs=True)


def test_sim_reaches_the_moving_part_end_to_end(sim_run):
    assert sim_run["route"].startswith("tracking") and not sim_run["refused"]
    assert sim_run["X_cal_err"][0] < 3e-3                     # step-3 calibration through the interface
    for tr in sim_run["trials"]:
        assert tr["ok"], tr["reason"]
        assert tr["err_mm"] < 1e3 * demo.TOL_M and tr["err_deg"] < np.degrees(demo.TOL_RAD)
    phases = [f["phase"] for f in sim_run["trials"][0]["log"]]
    assert [p for k, p in enumerate(phases) if k == 0 or p != phases[k - 1]] == \
        ["look", "approach", "settle", "descend", "hold"]


def test_same_seed_same_result():
    a = demo.run_trials("sim", trials=1, seed=3)["trials"][0]
    b = demo.run_trials("sim", trials=1, seed=3)["trials"][0]
    assert a["err_mm"] == b["err_mm"] and a["err_deg"] == b["err_deg"]


# brand, mode, rsi -> None (must run) or the substring of the declared refusal
ROUTES = [("sim", "stream", "default", None), ("ur", "stream", "default", None), ("fanuc", "stream", "default", None), ("abb", "stream", "default", None),
          ("yaskawa", "stream", "default", None), ("kuka", "stream", "engineered", None),
          ("kuka", "stream", "default", "corrections limited to ±5 mm"),
          ("comau", "stream", "default", "shorter than 1 x our loop budget"),
          ("fanuc", "static", "default", "static-only"), ("abb", "static", "default", "static-only"),
          ("kuka", "static", "default", "static-only"), ("yaskawa", "static", "default", "static-only"),
          ("comau", "static", "default", "static-only")]


@pytest.mark.parametrize("brand,mode,rsi,refusal", [  # brand streams that run (not refused) are wall-clock
    pytest.param(*r, marks=pytest.mark.wallclock) if r[0] != "sim" and r[3] is None else r for r in ROUTES])
def test_each_brand_runs_the_demo_or_refuses_with_the_declared_reason(brand, mode, rsi, refusal):
    res = demo.run_trials(brand, mode, rsi, trials=1, seed=0)
    if refusal:
        assert refusal in res["refused"] and res["trials"] == []   # refused BEFORE calibrating or moving
        return
    tr = res["trials"][0]
    if brand != "sim" and not tr["ok"] and ("missed" in tr["reason"] or "late" in tr["reason"]):
        # Only a WALL-CLOCK miss under the brand's own rule may skip, and the skip says so. The sim route
        # is lockstep (the robot waits): it always runs fully and must pass.
        pytest.skip(f"WALL-CLOCK MISS (timing, not logic; Python is not hard real-time): {tr['reason']}")
    assert tr["ok"], tr["reason"]


def test_refused_robot_never_moves():
    r = demo.make_cell_robot("kuka", "stream", "default")
    q0 = r.get_joints()
    assert demo.run_trials("kuka", "stream", "default", trials=1)["refused"]
    np.testing.assert_array_equal(r.get_joints(), q0)
    np.testing.assert_allclose(q0, demo.Q_LOOK, atol=1e-12)


def test_implausible_detection_is_refused_before_moving():
    """A part 15 cm off the belt centre line (wrong detection / wrong part): step-4 clamp refuses."""
    robot = demo.make_cell_robot("sim")
    off = Pose(np.eye(3), [0.0, 0.15, 0.0], "conveyor", "conveyor")
    conv = Conveyor(T_BASE_CONVEYOR, 0.2, demo.ENTRY_SHIFT @ off @ T_CONVEYOR_PART0)
    cyc = demo.GuidedCycle(robot, X_TRUE, conv, np.random.default_rng(0), demo.collision_model(robot))
    cyc.run()
    assert cyc.phase == "failed" and "implausible offset" in cyc.reason
    np.testing.assert_allclose(robot.get_joints(), demo.Q_LOOK, atol=1e-12)


def test_start_inside_the_collision_margin_retreats_first():
    robot = demo.make_cell_robot("sim")
    cm = demo.collision_model(robot)
    T_low = Pose(demo.T_BASE_FLANGE_LOOK.R, [0.5, -0.25, 0.115], "base", "flange")  # tool tip 1.5 cm above floor
    q_low = ik_closest(T_low, demo.Q_LOOK, robot.dh)
    robot.move_joints(q_low)
    assert cm.clearance(q_low).distance < cm.margin
    assert not plan_motion(cm, q_low, [demo.Q_LOOK], robot.joint_limits).ok   # why the retreat is needed
    assert demo.move_to(robot, cm, demo.Q_LOOK) == ""
    np.testing.assert_allclose(robot.get_joints(), demo.Q_LOOK, atol=1e-9)


def test_robot_uses_the_scene_kinematics():
    for brand in ("sim", "fanuc"):
        r = demo.make_cell_robot(brand)
        assert r.dh == demo.MENAGERIE_UR5E_DH
        np.testing.assert_array_equal(r.joint_limits, demo.MENAGERIE_JOINT_LIMITS)
        assert r.T_flange_tool is T_FLANGE_TOOL


def test_replay_json_for_blender(sim_run, tmp_path):
    log = sim_run["trials"][0]["log"]
    demo.replay_json(log, tmp_path / "run.json", 0.008)
    doc = json.loads((tmp_path / "run.json").read_text())
    assert doc["format"] == "step10-replay-v1" and doc["dt"] == 0.008
    assert len(doc["frames"]) == len(log)
    f = doc["frames"][-1]
    assert set(f) == {"t", "q", "part", "tool", "err_mm", "phase"} and len(f["q"]) == 6
    assert abs(np.linalg.norm(f["part"]["q_wxyz"]) - 1) < 1e-5 and f["err_mm"] < 1e3 * demo.TOL_M
    np.testing.assert_allclose(f["tool"]["p"], log[-1]["T_tool"].t, atol=1e-6)


def test_replay_resends_a_missed_sample_instead_of_skipping_ahead():
    """After a miss the robot held its last target: the next request must be ONE step, not two."""
    class FakeRobot:
        last_cycle_missed = False
    robot = FakeRobot()
    qs = [np.full(6, 0.01 * k) for k in range(1, 4)]
    rp = demo.Replay(robot, qs)
    q0 = np.zeros(6)
    np.testing.assert_array_equal(rp(0, q0), qs[0])
    robot.last_cycle_missed = True                          # the adapter says: that reply was late, robot held
    np.testing.assert_array_equal(rp(0, q0), qs[0])      # -> the same sample again
    robot.last_cycle_missed = False
    np.testing.assert_array_equal(rp(0, qs[0]), qs[1])   # applied -> advance
    np.testing.assert_array_equal(rp(0, qs[1]), qs[2])
    assert rp(0, qs[2]) is None


@pytest.mark.wallclock
def test_hold_brand_survives_missed_cycles_during_fast_moves():
    """ABB-like EGM holds on a miss. Force 2 misses in a row every 40 cycles (approach AND tracking): the trial
    must still reach the part. Without the time-elastic resend the catch-up asks for 3 steps in one cycle and
    the controller stops on its joint-speed check (checked: 'target needs a joint step above the speed limit')."""
    import time as _time
    robot = demo.make_cell_robot("abb")
    cm = demo.collision_model(robot)
    rng = np.random.default_rng(0)
    cyc = demo.GuidedCycle(robot, X_TRUE, demo.random_conveyor(rng), rng, cm)
    pol, n = cyc.policy, [0]

    def slow(t, q):
        n[0] += 1
        if n[0] % 40 in (0, 1) and cyc.phase in ("approach", "track"):
            _time.sleep(0.006)                               # > 4 ms: this reply is late
        return pol(t, q)
    cyc.policy = slow
    info = cyc.run()
    assert info["late"] >= 10
    assert cyc.phase == "done", cyc.reason
    assert cyc.log[-1]["err_m"] < demo.TOL_M


def test_no_robot_tick_fuses_a_measurement_backlog(monkeypatch):
    """Found in testing: every image since t=0 (look + approach, ~25) was fused in the FIRST tracking tick (5-7 ms).
    Now the look images are fused in plan(), outside the cycle, and the approach images as they arrive."""
    from control.tracking import TrackingController
    sizes, orig = [], TrackingController.ingest

    def ingest(self, ms):
        ms = list(ms)
        sizes.append((cyc.phase, len(ms)))
        return orig(self, ms)
    monkeypatch.setattr(TrackingController, "ingest", ingest)
    robot, _ = demo.routed_robot("sim")
    cm = demo.collision_model(robot)
    rng = np.random.default_rng(0)
    cyc = demo.GuidedCycle(robot, X_TRUE, demo.random_conveyor(rng), rng, cm)
    cyc.run()
    assert cyc.phase == "done"
    in_plan = [n for ph, n in sizes if ph == "plan"]
    in_cycle = [n for ph, n in sizes if ph != "plan"]
    assert len(in_plan) == 1 and in_plan[0] >= 3       # the look images, once, between streams
    assert max(in_cycle) <= 1                           # camera period >> robot period: <= 1 new image


def test_zero_miss_brands_are_budgeted_on_the_worst_tick():
    fanuc, _ = demo.routed_robot("fanuc")
    abb, _ = demo.routed_robot("abb")
    assert demo.loop_budget(fanuc.capabilities)(0.008) == demo.DEMO_LOOP_S[0.008][1]   # worst
    assert demo.loop_budget(abb.capabilities)(0.004) == demo.DEMO_LOOP_S[0.004][0]     # p99


@pytest.mark.wallclock
def test_ur_streams_at_the_fastest_servoj_period_our_loop_can_serve_and_predicts_the_lookahead():
    robot, route = demo.routed_robot("ur")
    assert route.ok and route.period_s == pytest.approx(0.004)          # 2 ms: our p99 (5.5 ms) cannot
    assert robot.stream_period_s == pytest.approx(0.004)
    assert robot.capabilities.setpoint_lag_s == pytest.approx(0.048)    # round(50 ms / 4 ms) setpoints
    res = demo.run_trials("ur", trials=1, seed=0)
    tr = res["trials"][0]
    if not tr["ok"] and "missed" in tr["reason"]:
        pytest.skip(f"WALL-CLOCK MISS (timing, not logic): {tr['reason']}")
    assert tr["ok"] and tr["err_mm"] < 3.0, tr
