"""Step 7c: the 125 Hz tracking loop: accuracy, limits, safety stops, determinism."""

import numpy as np
import pytest

from control.tracking import JointSmoother, Measurement, TrackingConfig, TrackingController
from core.transforms import Pose
from core.ur5e import fk, ik_closest
from planning.collision import Box, CollisionModel
from sim.cell import Q_HOME, T_FLANGE_TOOL, T_PART_TOOL_TAUGHT, X_TRUE
from sim.conveyor import DelayedCamera, demo_conveyor, simulate
from sim.scene import MENAGERIE_JOINT_LIMITS as LIM, MENAGERIE_UR5E_DH as DH
from trajectories.joint import UR5E_LIMITS as L

T_PART_TOOL = T_PART_TOOL_TAUGHT[0]  # hover 10 cm above the seam start
SPEED = 0.2
DT = 0.008


def q_start(conv):
    return ik_closest(conv.T_base_part(0.0) @ T_PART_TOOL, Q_HOME, DH, T_flange_tool=T_FLANGE_TOOL)


def run(duration=3.0, seed=1, speed=SPEED, cam=None, T_flange_camera=X_TRUE, **cfg_kw):
    conv = demo_conveyor(speed)
    cfg = TrackingConfig(T_PART_TOOL, T_flange_camera, T_FLANGE_TOOL, DH, LIM, **cfg_kw)
    ctrl = TrackingController(cfg, q_start(conv))
    cam = cam or {}
    camera = DelayedCamera(X_TRUE, rng=np.random.default_rng(seed), **cam)
    return simulate(ctrl, conv, camera, duration), ctrl


def assert_within_limits(log):
    tol = 1 + 1e-9
    assert np.all(np.abs(log.qd) <= L.v * tol), "joint speed limit"
    assert np.all(np.abs(log.qdd) <= L.a * tol), "joint acceleration limit"
    jerk = np.abs(np.diff(log.qdd, axis=0)) / DT
    assert np.all(jerk <= L.j * tol), "jerk limit (no re-plan spike)"
    assert np.all(log.q >= LIM[:, 0]) and np.all(log.q <= LIM[:, 1]), "joint position limit"


def steady(log, t0=2.0):
    return log.err[log.t >= t0]


def test_full_mode_tracks_to_sub_mm_and_respects_limits():
    log, ctrl = run()
    assert log.reason == "" and log.status[-1] == "tracking"
    e = steady(log)
    assert e.mean() < 1.0e-3 and e.max() < 2.5e-3
    assert_within_limits(log)


def test_noise_free_full_mode_is_exact():
    log, _ = run(cam=dict(sigma_trans=0.0, sigma_rot=0.0))
    assert steady(log).max() < 1e-5


def test_latency_compensation_order_and_v_times_delay():
    """(c) full << (b) capture-time pose without prediction; with encoder feedforward,
    (b)'s error is just the part's travel during the image age: v x (80 ms + mean 25 ms)."""
    full = steady(run(mode="full")[0]).mean()
    capture = steady(run(mode="capture")[0]).mean()
    conv = demo_conveyor(SPEED)
    capture_ff = steady(run(mode="capture", belt_velocity=conv.velocity_base)[0]).mean()
    assert full < 0.1 * capture_ff < 0.1 * capture
    assert capture_ff == pytest.approx(SPEED * (0.080 + 0.050 / 2), rel=0.15)


def test_waits_still_until_enough_images():
    log, _ = run(duration=0.3)
    first_tracking = log.status.index("tracking")
    # 3rd image: captured at 0.103 s, arrives 0.183 s -> first tick at 0.184 s
    assert log.t[first_tracking] == pytest.approx(0.184)
    np.testing.assert_array_equal(log.q[:first_tracking + 1], np.tile(log.q[0], (first_tracking + 1, 1)))


def test_dropped_images_are_bridged_by_prediction():
    log, _ = run(cam=dict(drop=frozenset({30, 31, 32})))  # 150 ms without images around t = 1.5 s
    assert log.reason == ""
    assert steady(log, 1.0).max() < 3e-3
    assert_within_limits(log)


def test_lost_vision_stops_and_brakes_within_limits():
    log, _ = run(cam=dict(drop=frozenset(range(25, 1000))))  # camera loses the part after ~1.25 s
    assert "vision lost" in log.reason
    assert log.status[-1] == "stopped"
    np.testing.assert_allclose(log.qd[-1], 0.0, atol=1e-6)    # braked to standstill
    assert_within_limits(log)


def test_out_of_order_images_from_jitter_are_dropped_not_fused():
    log, ctrl = run(cam=dict(jitter=0.08))                    # jitter > period: arrivals overtake
    assert log.reason == ""
    assert steady(log).max() < 3e-3
    assert ctrl.kf.n_updates < log.n_meas                    # some arrived stale and were dropped


def test_same_seed_same_run():
    a, _ = run(seed=7, duration=1.5)
    b, _ = run(seed=7, duration=1.5)
    c, _ = run(seed=8, duration=1.5)
    np.testing.assert_array_equal(a.q, b.q)
    np.testing.assert_array_equal(a.err, b.err)
    assert not np.array_equal(a.q, c.q)


def test_part_leaving_the_workspace_stops_cleanly_with_a_reason():
    log, _ = run(duration=8.0)  # part reaches y = 1.3 m: far beyond the UR5e's 0.85 m reach
    assert log.status[-1] == "stopped" and log.reason
    assert any(w in log.reason for w in ("reach", "singularity", "limit", "speed"))
    np.testing.assert_allclose(log.qd[-1], 0.0, atol=1e-6)
    assert_within_limits(log)


def test_outlier_jump_is_refused():
    """In capture mode a wrong detection (part 'jumps' 30 cm) makes the IK goal jump: stop."""
    conv = demo_conveyor(SPEED)
    cfg = TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, LIM, mode="capture")
    ctrl = TrackingController(cfg, q_start(conv))
    log = simulate(ctrl, conv, DelayedCamera(X_TRUE, rng=np.random.default_rng(1)), 1.0)
    assert log.reason == ""
    t = log.t[-1] + DT
    T_base_flange = fk(ctrl.q, DH)
    T_camera_part = (T_base_flange @ X_TRUE).inv() @ conv.T_base_part(t)
    bad = Pose(T_camera_part.R, T_camera_part.t + [0.3, 0.0, 0.0], "camera", "part")
    sp = ctrl.step(t, [Measurement(t - 0.001, t, bad, T_base_flange)])
    assert sp.status == "stopped" and "jumped" in ctrl.reason


def test_collision_model_checks_every_setpoint():
    conv = demo_conveyor(SPEED)
    # a 4 cm cube hanging where the tool will pass at t ~ 1.5 s
    T_box = Pose(np.eye(3), (conv.T_base_part(1.5) @ T_PART_TOOL).t + [0.0, 0.0, 0.03], "base", "box")
    cm = CollisionModel(DH, [Box("probe_obstacle", T_box, np.full(3, 0.02))], margin=0.01,
                        T_flange_tool=T_FLANGE_TOOL)
    log, _ = run(duration=2.5, collision_model=cm)
    assert "collision" in log.reason
    assert_within_limits(log)


def test_config_rejects_wrong_frames_and_mode():
    with pytest.raises(ValueError, match="T_part_tool"):
        TrackingConfig(T_PART_TOOL.inv(), X_TRUE, T_FLANGE_TOOL, DH, LIM)
    with pytest.raises(ValueError, match="T_flange_camera"):
        TrackingConfig(T_PART_TOOL, X_TRUE.inv(), T_FLANGE_TOOL, DH, LIM)
    with pytest.raises(ValueError, match="mode"):
        TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, LIM, mode="magic")


# ---------------------------------------------------------------------- smoother alone
def _drive(sm, q_goal, n=400):
    q, qd, qdd = np.zeros(6), np.zeros(6), np.zeros(6)
    out = []
    for _ in range(n):
        q, qd, qdd = sm.step(q, qd, qdd, q_goal, np.zeros(6))
        out.append((q, qd, qdd))
    return [np.array(x) for x in zip(*out)]


@pytest.mark.parametrize("backend", ["simple", "ruckig"])
def test_smoother_big_step_respects_limits_and_arrives(backend):
    if backend == "ruckig":
        pytest.importorskip("ruckig")
    sm = JointSmoother(L, DT, backend)
    goal = np.array([1.0, -0.5, 0.3, 0.8, -1.0, 0.2])
    q, qd, qdd = _drive(sm, goal, n=500)
    tol = 1 + 1e-9
    assert np.all(np.abs(qd) <= L.v * tol) and np.all(np.abs(qdd) <= L.a * tol)
    assert np.all(np.abs(np.diff(qdd, axis=0)) / DT <= L.j * tol)
    np.testing.assert_allclose(q[-1], goal, atol=1e-3)


def test_simple_smoother_small_step_does_not_overshoot():
    """Tracking goals move a few mrad per tick: there the critically damped PD does not
    overshoot. (On a 0.5 rad step it overshoots ~12 % once a_max saturates: big moves
    belong to trajectories.line / plan_motion, not to the tracker.)"""
    goal = np.array([0.05, -0.05, 0.02, 0.05, -0.05, 0.02])
    q, _, _ = _drive(JointSmoother(L, DT), goal)
    assert np.all(q * np.sign(goal) <= np.abs(goal) * 1.01 + 1e-12)


def test_smoother_brake_stops():
    sm = JointSmoother(L, DT)
    q, qd, qdd = np.zeros(6), np.full(6, 1.0), np.zeros(6)
    for _ in range(300):
        q, qd, qdd = sm.step(q, qd, qdd)
    np.testing.assert_allclose(qd, 0.0, atol=1e-6)


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        JointSmoother(L, DT, "magic")


def test_joint_limit_stop_brakes_inside_the_limit():
    """Joint-1 upper limit set to its value at t = 2 s, while joint 1 turns at ~0.45 rad/s.
    The stop must come early enough that the BRAKING path stays inside (before the fix it
    went 0.052 rad past the limit)."""
    ref, _ = run(duration=2.0)
    lim = LIM.copy()
    lim[0, 1] = ref.q[-1, 0]
    conv = demo_conveyor(SPEED)
    cfg = TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, lim)
    log = simulate(TrackingController(cfg, q_start(conv)), conv,
                   DelayedCamera(X_TRUE, rng=np.random.default_rng(1)), 3.0)
    assert "joint limit ahead" in log.reason
    assert np.all(log.q[:, 0] <= lim[0, 1])
    assert np.all(log.q >= lim[:, 0]) and np.all(log.q <= lim[:, 1])
    np.testing.assert_allclose(log.qd[-1], 0.0, atol=1e-6)


def test_calibrated_mount_from_step3_flows_through():
    """Controller uses the step-3 estimate of X; the camera images with the true one."""
    from sim.cell import calibrated_mount
    X_cal = calibrated_mount(seed=0)
    log, _ = run(T_flange_camera=X_cal)
    assert log.reason == ""
    e = steady(log)
    assert e.mean() < 3e-3  # calibration bias (~1 mm-level) + noise


def test_brake_table_bounds_every_brake():
    """The fast paths rely on: braking distance from (q̇, q̈) <= table value at the next grid speed
    above |q̇| (worst q̈ = +a_max in the direction of motion). Random start states, simple smoother."""
    conv = demo_conveyor(SPEED)
    ctrl = TrackingController(TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, LIM), q_start(conv))
    assert np.all(ctrl.brake_dist_max > 0.05) and np.all(ctrl.brake_dist_max < 1.0)  # ~0.64 rad from 90 deg/s
    rng = np.random.default_rng(0)
    for _ in range(300):
        qd, qdd = rng.uniform(-1, 1, 6) * L.v, rng.uniform(-1, 1, 6) * L.a
        bound = ctrl._brake_bound(qd)
        path = ctrl._brake_path(np.zeros(6), qd, qdd)
        assert np.all(np.max(np.abs(path), axis=0) <= bound)


@pytest.mark.parametrize("speed", [0.2, 0.4])
def test_braking_path_never_enters_an_obstacle_straight_ahead(speed):
    """Review round 2: a 4 cm box straight ahead on the tool path. Before the fix braking
    reached -3.6 mm (0.2 m/s) and -25.9 mm (0.4 m/s) of clearance. Now every setpoint's whole
    brake is checked, so clearance stays >= margin/2 through the stop."""
    conv = demo_conveyor(speed)
    p = (demo_conveyor(SPEED).T_base_part(1.5) @ T_PART_TOOL).t  # on the tool path, at tool height
    cm = CollisionModel(DH, [Box("ahead", Pose(np.eye(3), p, "base", "box"), np.full(3, 0.02))], margin=0.02,
                        T_flange_tool=T_FLANGE_TOOL)
    cfg = TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, LIM, collision_model=cm)
    log = simulate(TrackingController(cfg, q_start(conv)), conv, DelayedCamera(X_TRUE, rng=np.random.default_rng(1)),
                   3.0)
    assert "collision" in log.reason
    clear = min(cm.clearance(q).distance for q in log.q)
    assert clear >= cm.margin / 2
    np.testing.assert_allclose(log.qd[-1], 0.0, atol=1e-6)
    assert_within_limits(log)


def test_braking_path_stays_clear_of_the_angled_fixture():
    """The step-6 fixture wall (angled to the tool path): stop with >= margin/2 through braking."""
    from sim.cell import cell_obstacles
    cm = CollisionModel(DH, [cell_obstacles()[0]], margin=0.02, T_flange_tool=T_FLANGE_TOOL)
    log, _ = run(duration=5.0, collision_model=cm)
    assert "collision" in log.reason
    assert min(cm.clearance(q).distance for q in log.q) >= cm.margin / 2
    assert_within_limits(log)


@pytest.mark.parametrize("dt", [0.002, 0.004, 0.008])
def test_brake_horizon_is_a_time_so_the_table_covers_a_full_stop_at_any_period(dt):
    """Step-10 review: a step-count horizon (250) was 2 s only at 8 ms. At 2 ms the table stopped after 0.5 s
    and UNDER-estimated the stop by ~22 mrad (an unsafe fast path); at 4 ms _brake_path gave up (spurious stop)."""
    ctrl = TrackingController(TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, LIM, dt=dt), Q_HOME)
    assert ctrl.brake_steps * dt == pytest.approx(2.0, abs=dt)
    q, qd, qdd = np.zeros(6), L.v.copy(), L.a.copy()       # worst case: top speed, accelerating
    for _ in range(int(5.0 / dt)):                          # true stop, generous horizon
        q, qd, qdd = ctrl.smoother.step(q, qd, qdd)
    assert np.max(np.abs(qd)) < 1e-6
    assert np.all(ctrl.brake_table[-1] >= np.abs(q))        # the bound really bounds the stop
    path = ctrl._brake_path(np.zeros(6), L.v.copy(), L.a.copy())
    assert path is not None                                 # converges within the horizon
    assert np.all(np.abs(path[-1]) <= ctrl.brake_table[-1])


def test_inlined_brake_path_is_bit_identical_to_stepping_the_smoother():
    """_brake_path inlines the smoother's brake arithmetic for speed: it must not change a single bit."""
    ctrl = TrackingController(TrackingConfig(T_PART_TOOL, X_TRUE, T_FLANGE_TOOL, DH, LIM, dt=0.004), Q_HOME)
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = rng.uniform(-1, 1, 6)
        qd = rng.uniform(-1, 1, 6) * ctrl.cfg.limits.v
        qdd = rng.uniform(-1, 1, 6) * ctrl.cfg.limits.a
        fast = ctrl._brake_path(q, qd, qdd)
        ref, (x, xd, xdd) = [q], (q, qd, qdd)
        for _ in range(ctrl.brake_steps):
            if np.max(np.abs(xd)) < 1e-4 and np.max(np.abs(xdd)) < 1e-3:
                break
            x, xd, xdd = ctrl.smoother.step(x, xd, xdd)
            ref.append(x)
        np.testing.assert_array_equal(fast, np.array(ref))
