"""One entry point for every brand (step 9b), and the static / moving-line route decision.

    robot = make_robot("fanuc", mode="stream")          # a Robot, whatever the brand
    route = select_route(robot.capabilities, "tracking", travel_m=0.6)
    if not route.ok: print(route.reason)                 # refuse, with the reason, before moving

The guidance code (steps 4 and 7, the step-10 demo) never asks WHICH brand it
drives: it reads `capabilities` and talks to `Robot`. Adding a brand = one mock
or driver file + one line in ADAPTERS below; the contract tests then run on it.

mode = which interface of the brand you want:
- "static": the messaging interface every brand has (socket messaging, EKI, PDL2, ...).
- "stream": the per-cycle streaming interface (Stream Motion, EGM, RTDE, ...).
  For KUKA, Yaskawa and COMAU it is our CANDIDATE [A], not a validated moving-line
  route, which capabilities.moving_line says.
UR has one interface (RTDE) for both modes.
backend = "mock" (default), "sim" (MuJoCo UR5e: brands "sim"/"ur"), "ursim" (UR only;
falls back to the UR-like mock with a warning when URSim is not reachable).
"""

import warnings
from dataclasses import dataclass

from robots.brand_mock import ABBEGMLikeRobot, ABBLikeRobot, KUKAEKILikeRobot, KUKARSILikeRobot
from robots.comau_mock import COMAUOpenControllerRobot, COMAUPDL2Robot
from robots.fanuc_mock import FANUCMessagingRobot, FANUCStreamMotionRobot
from robots.interface import Capabilities, Robot
from robots.ur_mock import URLikeRobot
from robots.yaskawa_mock import YaskawaIncrementRobot, YaskawaMessagingRobot

BRANDS = ("fanuc", "abb", "ur", "kuka", "yaskawa", "comau", "sim")
MODES = ("static", "stream")
BACKENDS = ("mock", "sim", "ursim")
URSIM_ONLY_KWARGS = {"host", "v", "a"}  # URSimRobot arguments the UR-like mock does not take

# (brand, mode) -> mock adapter class. The only brand table in the code base.
ADAPTERS = {
    ("fanuc", "static"): FANUCMessagingRobot, ("fanuc", "stream"): FANUCStreamMotionRobot,
    ("abb", "static"): ABBLikeRobot, ("abb", "stream"): ABBEGMLikeRobot,
    ("ur", "static"): URLikeRobot, ("ur", "stream"): URLikeRobot,
    ("kuka", "static"): KUKAEKILikeRobot, ("kuka", "stream"): KUKARSILikeRobot,
    ("yaskawa", "static"): YaskawaMessagingRobot, ("yaskawa", "stream"): YaskawaIncrementRobot,
    ("comau", "static"): COMAUPDL2Robot, ("comau", "stream"): COMAUOpenControllerRobot,
}


def make_robot(brand: str, mode: str = "static", backend: str = "mock", q0=None, T_flange_tool=None,
               **kw) -> Robot:
    """Return a Robot for this brand and interface. kw goes to the adapter (e.g. data_style for FANUC)."""
    brand, mode, backend = brand.lower(), mode.lower(), backend.lower()
    if brand not in BRANDS:
        raise ValueError(f"unknown brand {brand!r}; known: {BRANDS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    from control.static_guidance import T_FLANGE_TOOL_NONE
    from sim.cell import measurement_joints
    tool = T_FLANGE_TOOL_NONE if T_flange_tool is None else T_flange_tool

    if brand == "sim" or backend == "sim":
        if brand not in ("sim", "ur"):
            raise ValueError(f"backend 'sim' is a UR5e: brand must be 'sim' or 'ur', got {brand!r}")
        from robots.sim_robot import SimRobot  # MuJoCo is imported only when asked for
        return SimRobot(measurement_joints() if q0 is None else q0, tool, **kw)

    if backend == "ursim":
        if brand != "ur":
            raise ValueError(f"backend 'ursim' is UR only, got brand {brand!r}")
        from robots.ursim_rtde import URSimRobot, ursim_reachable
        if ursim_reachable():
            r = URSimRobot(T_flange_tool=tool, **kw)
            if q0 is not None:
                r.move_joints(q0)
            return r
        warnings.warn("URSim not reachable on 127.0.0.1:30004: using the UR-like mock instead", stacklevel=2)
        dropped = sorted(set(kw) & URSIM_ONLY_KWARGS)
        if dropped:
            warnings.warn(f"URSim-only arguments {dropped} ignored by the UR-like mock", stacklevel=2)
            kw = {k: v for k, v in kw.items() if k not in URSIM_ONLY_KWARGS}

    cls = ADAPTERS[(brand, mode)]
    return cls(measurement_joints() if q0 is None else q0, tool, **kw)


# Our control loop's cycle budget (s): a streaming interface whose period is SHORTER cannot be
# served (every cycle would miss). Measured p99 of one step-7 tracking cycle incl. IK and the brand
# encoding, Python on macOS arm64: ~1.1 ms (median ~0.7 ms; steps/09b_all_brands/results/numbers.txt).
# The step-8 C++ loop: compute p99 ~37 us, wake-up p99 ~50 us with an RT policy
# (steps/08_realtime_cpp/results/numbers.txt) -> CPP_LOOP_BUDGET_S.
PYTHON_LOOP_BUDGET_S = 0.0011
CPP_LOOP_BUDGET_S = 0.0001
# The budgets are compute p99 over ~375 cycles, without OS wake-up jitter: a p99 with no margin
# would mean ~1 miss in 100 by design. So a route needs period >= LOOP_BUDGET_MARGIN x budget.
LOOP_BUDGET_MARGIN = 1.5


@dataclass(frozen=True)
class Route:
    ok: bool
    need: str
    route: str        # what to run, if ok
    reason: str       # why not, if refused
    warning: str = ""  # ok, but e.g. a candidate (not validated) route, or widened limits
    period_s: float | None = None  # tracking: the setpoint period to stream at (one of caps.accepted_periods_s)


def select_route(caps: Capabilities, need: str = "static", travel_m: float | None = None,
                 loop_period_min_s=PYTHON_LOOP_BUDGET_S, margin: float = LOOP_BUDGET_MARGIN) -> Route:
    """Decide from CAPABILITIES (and our loop budget) how to serve a need, or refuse with the reason.

    need = "static" (part still while measured and processed) or "tracking" (moving line).
    travel_m (REQUIRED for tracking) = how far the TCP must move away from the pose where
    streaming starts while it follows the part: an interface that only accepts bounded
    corrections cannot follow a longer travel.
    loop_period_min_s = the shortest robot period OUR loop can serve (PYTHON_LOOP_BUDGET_S, or
    CPP_LOOP_BUDGET_S for the step-8 loop): a shorter period means every cycle misses. It may also be a
    function period -> budget, when our loop's cost depends on the period (step 10: the 2 s brake horizon
    is 2 s / period steps). A period is served if period >= margin x budget(period).
    """
    if need == "static":
        return Route(True, need, f"static: measure once, correct the path, move_pose/move_joints over "
                                 f"{caps.interface}", "")
    if need != "tracking":
        raise ValueError(f"need must be 'static' or 'tracking', got {need!r}")
    if travel_m is None or not travel_m >= 0.0:
        raise ValueError(f"tracking needs travel_m >= 0 (how far the part moves while followed), got {travel_m!r}")
    if not caps.streaming:
        return Route(False, need, "", f"{caps.brand} static-only ({caps.interface}): moving-line tracking "
                                      f"needs a streaming interface")
    # The tighter limit decides: the per-axis clamp (a travel along one axis hits it first).
    limit = caps.max_correction_m if caps.max_correction_m is not None else caps.max_total_correction_m
    if limit is not None and travel_m > limit:
        return Route(False, need, "", f"{caps.brand}: corrections limited to ±{1e3 * limit:g} mm per axis "
                                      f"(configured {caps.correction_profile} limits, {caps.interface}); the part "
                                      f"travels {1e3 * travel_m:g} mm: tracking needs absolute targets")
    # The fastest setpoint period the robot accepts AND our loop can serve (a UR servoj takes 2, 4 or 8 ms).
    budget = loop_period_min_s if callable(loop_period_min_s) else (lambda _p: loop_period_min_s)
    ok_periods = [p for p in caps.accepted_periods_s if p >= margin * budget(p)]
    if not ok_periods:
        slowest = caps.accepted_periods_s[-1]
        loop_period_min_s = budget(slowest)
        return Route(False, need, "", f"{caps.brand}: {1e3 * slowest:g} ms cycle is shorter than "
                                      f"{margin:g} x our loop budget ({1e3 * loop_period_min_s:.3g} ms): "
                                      f"cycles would miss; needs a faster loop (the step-8 C++ loop: "
                                      f"{1e3 * CPP_LOOP_BUDGET_S:g} ms)")
    miss = {"stop": f"the robot stops after > {caps.max_consecutive_misses} misses",
            "hold": f"the robot holds, our adapter stops after > {caps.max_consecutive_misses} misses",
            "wait": "the robot waits"}[caps.on_miss]
    period = ok_periods[0]
    route = (f"tracking: stream {caps.stream_target} every {1e3 * period:g} ms "
             f"({caps.clock_owner} clock); on a miss {miss}")
    if period != caps.period_s:
        route += (f"; setpoints every {1e3 * period:g} ms on a {1e3 * caps.period_s:g} ms controller clock "
                  f"(the controller interpolates; its lookahead delays the motion: predict that far ahead)")
    warnings_ = []
    if caps.moving_line_status not in ("documented", "simulation"):
        warnings_.append(f"not a validated moving-line route: {caps.moving_line}")
    if caps.correction_profile == "engineered":
        warnings_.append("engineered RSI limits [A] = the K2-ABS case of an earlier (unpublished) study "
                         "(offset from the start pose = the "
                         "full travel): not validated, not shown configurable on a real KUKA; needs a risk "
                         "assessment, the vendor safety layer stays active; our tracking side has only the "
                         "step-7 goal-jump check, no travel envelope. That study's validated-in-sim option is "
                         "K2-WIDE (programmed nominal-speed path + ±100 mm correction, the hybrid route)")
    return Route(True, need, route, "", "; ".join(warnings_), period)
