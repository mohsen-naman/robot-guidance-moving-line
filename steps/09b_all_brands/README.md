# Step 09b — One layer for every brand

**Status:** done — independent review APPROVED (round 3, extra round).
- 458 contract tests over 14 adapter ids, plus 69 brand-format tests.
- **URSim live:**
  - full suite: 805 passed, 63 skipped;
  - contract + formats: 464 passed, 63 skipped.
  - Every live run now keeps its `-rf` output in `results/pytest_ursim_live_<n>.txt`, so a failure names its test.
- **Live flake record:** 28 full live runs (14 during the build, 14 in independent review) had 1 unidentified failure. It was not reproduced in 65 targeted reruns, and is treated as an emulation timing artefact until it recurs with a name.
  - The review's suspect, the 20-cycle clock-rate probe in the late-reply test, is now bounded to [0.5, 1.0].
- **Without URSim:** full suite 783 passed, 85 skipped (URSim tests skip cleanly).

This is an extension of step 9. Step 9 had one interface, a sim, ABB-like and KUKA-RSI-like mocks, and URSim. Step 9b gives **every brand** (FANUC, ABB, UR, KUKA, Yaskawa, COMAU) a static adapter and a streaming adapter behind **one entry point**. It also decides **static vs moving line from capabilities only**.

This step shows how to design one robot abstraction across six brands, with sourced brand behaviour, a route decision that refuses with a reason, and one contract test suite that proves the adapters are equivalent.

## Where the code lives
- `robots/factory.py`: `make_robot(brand, mode="static"|"stream", backend="mock"|"sim"|"ursim")`, `select_route(capabilities, need, travel_m)` → `Route(ok, route, reason, warning)`. `ADAPTERS` is the only brand table in the code base.
- `robots/mock_base.py`: shared base for every mock.
  - `FakeController` is the robot side. It handles PTP messages, and `run_stream()`, the robot-clocked loop: stamp echo, deadline, miss counting, hold or stop.
  - `MockRobot` and `StreamingMockRobot` are our side.
- One file per brand, each holding a fake controller and an adapter:

  | File | Static adapter | Streaming adapter |
  |---|---|---|
  | `robots/brand_mock.py` | ABB (messages) | ABB EGM-like (new) |
  | `robots/brand_mock.py` | KUKA EKI-like (new) | KUKA RSI-like |
  | `robots/fanuc_mock.py` | socket messaging | Stream Motion-like |
  | `robots/yaskawa_mock.py` | MotoPlus messages | increment mode [A] |
  | `robots/comau_mock.py` | PDL2 | Open Controller [A] |
  | `robots/ur_mock.py` | UR-like RTDE mock (one adapter for both modes) | same adapter |

- `core/brand_formats.py`: new `to/from_yaskawa` (reuses Z·Y·X), `to/from_comau` + `euler_zyz_*` (**[A]**, see below), `to/from_yaskawa_increment`.
- `robots/interface.py`: `Capabilities` gains `on_miss`, `max_consecutive_misses`, `miss_note`, `source` and `moving_line`. `late_replies_allowed` is gone.
- Tests:
  - `tests/test_robot_contract.py`: 14 adapter ids × the shared contract, plus protocol pins.
  - `tests/test_brand_formats.py`: Yaskawa and COMAU columns of the known-pose table, plus the pinned COMAU assumption.
- Results: `python steps/09b_all_brands/make_results.py` → `results/`.

## Design choices
- **One generic miss field.** A *miss* is a robot cycle in which no fresh, valid, on-time reply of ours was used: the reply was late, echoed the wrong stamp, or we skipped the cycle. Two fields describe what happens:
  - `on_miss` is one of:
    - `stop`: the robot stops itself after more than N;
    - `hold`: the robot keeps its last target, and **our adapter** stops after more than N;
    - `wait`: the lockstep sim.
  - `max_consecutive_misses` = N. It is required with `stop` and `hold` and forbidden with `wait`; `__post_init__` validates it.
  - The rule is declared **once**: the fake controllers receive it from `Capabilities` (`run_stream(..., on_miss, max_misses)`), they do not declare their own.
  - Hold adapters derive N from a time: `hold_limit(period) = round(MAX_HOLD_S / period)` with `MAX_HOLD_S = 0.1` s [A]:
    - ABB EGM and Yaskawa: 25 misses;
    - COMAU: 250 misses.
  - UR keeps m09's 5 misses (10 ms), on purpose. Servoj holds the last target, and the robot's own RTDE watchdog protective-stops at 50 ms, so our stop must come well before it.
  - The hold-adapter stop sits in the fake controller's loop (`mock_base.run_stream`) only to keep the mocks simple. In a real driver it belongs in the adapter, as `ursim_rtde._stream_loop` does it.
  - EGM: whether EGM has its own communication timeout could not be verified on 2026-12-07. The ABB manual URL returned 403, and the forum only documents `CondTime`, a convergence timeout. So our adapter supervises.

  `miss_note` says what a miss is on that brand: a late RSI reply, a skipped RTDE cycle, a Stream Motion queue underrun. This replaces `late_replies_allowed`, which meant two different things (review carry-over).
- **Mode = which interface, not which behaviour.** `static` is the messaging interface every brand has (S). `stream` is the per-cycle interface. For KUKA, Yaskawa and COMAU the streaming interface is our *candidate* [A], not a validated moving-line route. The adapter carries that fact in `capabilities.moving_line`. `select_route` returns OK plus a warning for those brands, and never hides the fact.
- **Routes from capabilities and our loop budget.** `select_route(caps, need, travel_m, loop_period_min_s=PYTHON_LOOP_BUDGET_S)`:
  - `travel_m` is required for tracking.
  - Tracking is refused in three cases:
    - the adapter is static-only;
    - it accepts only bounded corrections and the travel exceeds the tighter **per-axis** clamp (KUKA RSI-like default: ±5 mm against 600 mm of belt);
    - the robot period is shorter than **1.5 ×** our loop budget. `PYTHON_LOOP_BUDGET_S` = 1.1 ms, the measured compute p99 of the step-7 cycle, without OS wake-up jitter; hence the margin. `CPP_LOOP_BUDGET_S` = 0.1 ms for the step-8 loop, whose compute p99 is about 37 µs. So COMAU-like 0.4 ms is refused with Python and OK with C++, and UR's 2 ms passes (≥ 1.65 ms).
  - Moving-line status is an enum, `moving_line_status` ∈ {documented, candidate, simulation}, not parsed text.
- **KUKA RSI limit profiles** (`make_robot("kuka", "stream", limits=...)`). The limits are configured RSI object parameters:
  - `default`: ±5 mm / 5° per axis, stop beyond 6 mm (S-3p);
  - `engineered` [A]: ±1000 mm / 30°, stop beyond 1000 mm. This is the **K2-ABS** case of an earlier study of mine (not published here). Our adapter streams "target − start pose", so the correction equals the full 600 mm of travel. That study flagged this as **not validated and not shown to be configurable on a real KUKA**.

  The route says OK only with that warning, plus: risk assessment, and the vendor safety layer stays active. Our tracking side has no travel envelope; step 7 has only the IK goal-jump check, and the offset-plausibility clamp is step-4 only.

  That study's validated-in-sim FAIL → PASS was **K2-WIDE** [A]: a programmed path at nominal line speed, plus a ±100 mm correction that absorbs only the speed mismatch (about 20–60 mm p95). The **hybrid route** [A] is noted, not implemented, in two versions (see `results/routes.md`):
  - controller conveyor tracking from an encoder;
  - K2-WIDE's programmed nominal-speed path, with no encoder.

  That the brands with a documented moving-line interface (FANUC, ABB, UR) all stream full targets falls out of the data.
- **Shared base, brand hooks.** A brand supplies the protocol constants (message names, stamp key and unit, pose codec), `apply(reply)` on the robot side and `encode(target)` on our side. The loop, deadline, miss rule, speed and limit checks are shared, so a new brand is about 60 lines.
- **Brand details, each tagged:**
  - **FANUC Stream Motion:**
    - 8 ms robot clock (S);
    - absolute targets, joint or Cartesian, fixed per session (S-3p). A packet in the other format stops the robot;
    - queue underrun → smooth stop (S-3p). The queue depth is not modelled, so one miss underruns it [A]. The stop is a linear ramp of the last joint velocity over 5 cycles [A].
  - **ABB EGM:** 4 ms robot clock. On a miss the robot keeps the last target, unsupervised (S).
  - **Yaskawa:**
    - XYZ mm, Rx Ry Rz deg with R = Rz·Ry·Rx (S-3p), the same as FANUC WPR;
    - 4 ms interpolation clock (S);
    - IncrementMove-like increments [A]. Each increment is computed from the controller's **command** pose (`cmd_pos`), not from the feedback pose (`pos`). With `feedback_lag_cycles=3`, the feedback-based rule overshoots a 1 mm step to 4 mm and oscillates into a speed stop. The command-based rule lands exactly. A dropped increment is re-requested next cycle;
    - joints in deg [A] (a real controller uses pulses);
    - moving-line status `candidate` [A]: the remote-motion API is not public, so the route warns.
  - **COMAU:**
    - PDL2 static (S);
    - Open Controller candidate at 0.4 ms (S, Comau Open Controller brochure). The robot clock, absolute joints and hold-on-miss are all [A];
    - **pose convention [A]**: Z-Y-Z (`R = Rz(e1) Ry(e2) Rz(e3)`). No public COMAU document confirming it was found on 2026-12-07. Tried: a web search for the PDL2 POSITION definition, and robodk.com/blog/robot-euler-angles, which has no COMAU entry. The official MyCo manual PDF (a.storyblok.com/f/298593/x/6f351acf38/comau_myco_software_manual_en_21-20-26.pdf) could not be text-searched without new tools, and the download was deleted. A loud docstring and `test_comau_zyz_assumption_is_pinned` mark the assumption.
  - **UR:** `backend="ursim"` uses URSim when it is reachable. Otherwise the factory warns and returns the UR-like mock (2 ms, m/rad, rotation vector, same miss rule as the URSim adapter: stop after > 5).
- **No brand special cases in the shared tests.** Expectations come from declared capabilities. The backend (sim / mock / real controller) only sets the tolerance and how to cut the drives. Protocol details (RKorr order, the FANUC smooth stop, Yaskawa re-request, URSim watchdog) are pinned in a separate section. One test greps `control/`, `planning/`, `trajectories/` and `calib/` for brand names and finds none.
- **URSim-robust contract.** Live URSim runs at about 0.67× real time and has servo lag (servoj lookahead 0.1 s).
  - Pose and correction targets are streamed in ONE stream until the robot stands still. One stream matters: RSI corrections are relative to the stream start.
  - An injected late reply is at least 3 periods of **robot** time; the controller clock rate is measured first.
  - **Step-7 tracking was not run on URSim.** The "UR" tracking figure below is the UR *mock*.

## Results
Saved in `results/`:
- `capabilities.md`: all 14 mock/sim adapters, with units, rotation format, period, clock owner, target kind, correction limit, miss rule and its brand meaning, moving-line status and sources;
- `routes.md`: includes the KUKA engineered profile, COMAU with the C++ loop, and the hybrid-route note;
- `numbers.txt`;
- `pytest_all.txt` and `pytest_contract.txt` (URSim down);
- `pytest_all_ursim_live.txt` and `pytest_ursim_live_<n>.txt` (URSim live, with `-rf` so a failure names its test).

Step-10 notes on the two generated tables (kept here, because `make_results.py` rewrites both files):
- `capabilities.md`: step 10 (10e) changed the `ur` row only: the UR controller clock stays 2 ms, and the adapter now also declares the servoj setpoint periods it accepts (2 / 4 / 8 ms, S: URScript manual) and a lookahead lag (0 at 2 ms; [A] a pure delay of round(lookahead / period) setpoints at 4 / 8 ms). Every other row is unchanged.
- `routes.md`, `ur` row: unchanged at this step's 1.1 ms budget (2 ms passes, `Route.period_s` = 2 ms). `select_route` now picks the fastest ACCEPTED setpoint period our loop can serve; with the step-10 loop (collision-checked braking, ~5.5 ms p99 at 2 ms) it picks UR's 4 ms servoj period. Other rows unchanged.

| Metric | FANUC (msg / Stream Motion) | ABB (msg / EGM) | UR mock | KUKA (EKI / RSI) | Yaskawa (msg / incr.) | COMAU (PDL2 / OC) |
|---|---|---|---|---|---|---|
| Known-pose table: wire encode, max \|wire − hand row\| | 0 | 1.1e-16 | 2.2e-16 | 0 | 0 | 0 |
| Known-pose table: decode error | 2.1e-16 | 1.2e-16 | 0 | 2.1e-16 | 2.1e-16 | 8.7e-17 (self-consistency only, [A]: a wrong convention would not be caught) |
| Step-4 correct_path, max waypoint error | 5.4e-16 m | 5.7e-16 m | 5.2e-16 m | 5.4e-16 m | 5.4e-16 m | 5.6e-16 m |
| Stream period, realtime=True (mean / std / max) | 8.000 / 0.015 / 8.07 ms | 4.000 / 0.017 / 4.08 ms | 2.000 / 0.019 / 2.11 ms | 4.000 / 0.009 / 4.07 ms | 4.000 / 0.008 / 4.05 ms | 0.400 / 0.025 / 1.41 ms (an earlier run: 0.164 / **8.13** ms) |
| One late reply mid-ramp | robot stops (underrun), 5 cycles | held, continues | held, continues | held, continues | held, continues | held, continues |
| Policy 3× slower than the cycle | robot stops at once (> 0) | robot holds, adapter stops after 26 (> 25); the robot never moved | adapter stops after 6 (> 5) | robot stops after 4 (> 3) | adapter stops after 26 (> 25) | adapter stops after 251 (> 250) |
| Ask 8 mm (ramped) | 8.000 mm | 8.000 mm | 8.000 mm | default 5.000 mm (clamped); engineered 8.000 mm | 8.000 mm | 8.000 mm |
| Tracking route (0.6 m travel, Python loop 1.1 ms × 1.5) | OK | OK | OK | default **refused** (±5 mm per axis); engineered (K2-ABS, not validated) OK + warning | OK + warning (candidate) | **refused** (0.4 ms < 1.65 ms = 1.5 × 1.1 ms loop budget); OK with the C++ loop |
| Step-7 tracking, steady error mean / max (mocks; not run on URSim) | 0.70 / 0.94 mm | 0.69 / 0.92 mm | 0.69 / 0.93 mm (UR **mock**) | engineered (mock only, K2-ABS): 0.69 / 0.92 mm | 0.69 / 0.92 mm | refused |
| Yaskawa 1 mm step, feedback lags 3 cycles | | | | | command-pose rule: max 1.000 mm; feedback rule: 4.000 mm, then a speed stop | |

macOS is not a real-time OS. At 0.4 ms the spin-waiting mock robot itself stalled for up to 8 ms in one run (std 0.16 ms; 1.4 ms in the latest run, with 1 miss in 2500), which is the practical reason Open Controller needs a Linux RTOS on the PC (S).

## Pitfalls hit
- **Review round 1, found on live URSim:**
  - A correction test read the pose before servoj had settled (6.41 mm of 8).
  - A "late" reply was timed in wall time, while URSim (0.67× real time) counts misses in robot time.
  - Fixed: settle inside ONE stream (a second stream would restart the RSI nominal and add 3 mm more), and measure the controller clock rate before injecting a delay of ≥ 3 robot periods.
- **Z-Y-Z yaw sign:** the first `matrix_to_euler_zyz` used `-sin c` where `R @ Rz(c)ᵀ` needs `+sin c`. The 5000-sample random round trip gave an error of 2.0 and caught it at once. Rx(90) must read (−90, 90, 90).
- **Pinned-test trap:** the first COMAU pin used e3 = 0, where Z-Y-Z and Z-Y-X give the same matrix. The test could not tell the conventions apart. It now uses (0, 90, 90).
- **`np.allclose` default rtol (1e-5)** made "the robot moved" look like "it did not". Movement checks now use an absolute max difference.

## Review notes
- **Round 1 — CHANGES REQUESTED:** 2 contract tests failed on live URSim (read before servo settled; misses counted in wall time vs robot time); `select_route` said OK for COMAU 0.4 ms tracking that the Python loop can't meet; Yaskawa increments computed from lagging feedback (overshoot/oscillation on real hardware). Fixed, and KUKA RSI limit profiles added.
- **Round 2 — CHANGES REQUESTED:** code fixes verified live (14 full + 65 targeted runs). Blockers: the engineered KUKA profile was credited with the earlier study's PASS, which was a different design (K2-WIDE, ±100 mm on a line-speed path) — ours is the unvalidated K2-ABS case; one unexplained live failure in 28 runs. A third round was added.
- **Round 3 — APPROVED:** docs now honest (K2-ABS vs K2-WIDE, no tracking plausibility clamp claimed), flake recorded with `-rf` per run, hold limits from 100 ms, 1.5× loop-budget margin.
- **Carry to step 10:** step 7 tracking has only a goal-jump check (no offset plausibility clamp); COMAU Z-Y-Z is self-consistent only; tracking not run on URSim (UR result = mock); `miss_note` strings hard-code 25/250.
