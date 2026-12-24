# Step 10 — Capstone: guided robot in simulation (simple version)

**Status:** done — independent review APPROVED (round 2).

## Try it yourself
From the repo root, after `make setup` (see the top-level README):
```bash
bash steps/10_full_sim_demo/play.sh                                 # sim (no brand)
bash steps/10_full_sim_demo/play.sh --brand fanuc                   # fanuc | abb | ur | kuka | yaskawa | comau | sim
bash steps/10_full_sim_demo/play.sh --brand kuka --rsi engineered   # KUKA RSI profile: default | engineered
bash steps/10_full_sim_demo/play.sh --brand abb --mode static       # a static-only interface: refused on screen
```
The MuJoCo viewer opens with the whole pipeline running live: calibrate → measure → correct → track (the tool hovers 10 cm above the moving part).
`play.sh` runs `python .venv/bin/mjpython sim/playground.py`. The passive viewer needs mjpython on macOS. Calling it through `python` also works when the repo path contains a space, where `.venv/bin/mjpython` alone fails with "bad interpreter".

| Key (viewer window focused) | Does |
|---|---|
| ↑ / ↓ | nudge the part 1 cm along the belt |
| ← / → | nudge the part 1 cm across the belt |
| `=` / `-` | belt faster / slower (0.05 m/s steps, 0 to 0.5 m/s) |
| `0` | stop the belt |
| `R` | new part at the belt entry (also automatic 2 s after a stop, or when the part leaves the cell) |
| Ctrl + right-drag on the part (double-click it first) | may move it too: the mocap pose is read back each frame (not tested by hand) |

The panel (top left) shows each frame:
- the arm: "UR5e arm, FANUC controller interface (mock)";
- the interface;
- the route, or `REFUSED: <reason>`;
- what that controller receives, in its units, e.g. `mm; W P R deg … @ 8 ms, pose: X=…, W=…` or `mm; quaternion u0..u3 = (w, x, y, z) … @ 4 ms: x=…, q1=…`;
- the miss counters and the brand's miss rule;
- the tracking error (mm);
- the status (look / approach / track / STOPPED + reason / refused: robot not moved);
- the belt speed and the hand-eye error.

Headless demo (`--json` writes a Blender replay of trial 0):
```bash
python sim/demo.py --trials 20 --seed 0                  # --brand sim (default)
python sim/demo.py --brand kuka --rsi engineered --trials 5
python steps/10_full_sim_demo/make_results.py           # everything in results/ (~3.5 min)
```

## Goal
One short script, `sim/demo.py`, that wires the earlier modules together, with no new algorithms:

> A UR5e in MuJoCo (kinematic mode: we set joint positions, no physics) calibrates its wrist camera, sees a part moving on a conveyor through a noisy, delayed simulated camera, predicts where the part is now, corrects its target and reaches the part with a smooth move — all through the robot interface.

## Kept simple on purpose
- Kinematic simulation only, with no contacts and no grasp physics. "Reached" means the tool is within 3 mm and 1° of the touch point on the TRUE moving part, at the end of the hold.
- The camera returns a noisy pose, not images or point clouds.
- One part, one obstacle (the fixture wall) plus the floor, and a constant belt speed.
- Python only; the C++ loop from step 8 is not used.

## Pipeline
route check (9b) → calibration (3) → camera measurement (7) → part pose at capture (1, 4) → Kalman filter + prediction (7) → corrected target + plausibility (4) → IK (2) → collision-checked approach (6) timed as an S-curve (5) → tracking + descent (7) → robot interface (9)

## Where the code lives
- `sim/demo.py` (365 lines; the target was 200–300, the extra is the Blender export, the CLI and the miss handling):
  - `run_trials`;
  - `calibrate`;
  - `move_to` (with the retreat);
  - `Replay`;
  - `GuidedCycle` (the per-cycle policy plus `plan()`);
  - `replay_json`.
- `sim/playground.py`: `Playground.step / key / overlay` (headless) + `run_viewer` (MuJoCo passive viewer).
- `steps/10_full_sim_demo/play.sh` (the one-command launcher) and `make_results.py`.
- Tests: `tests/test_demo.py` (25), `tests/test_playground.py` (13); `tests/test_tracking.py` +2 (brake horizon, inlined brake path).
- Changed in earlier modules (10e review fixes, all tested):
  - `control/tracking.py`: brake horizon `BRAKE_HORIZON_S = 2.0` s (was 250 steps); public `ingest()`; inlined brake path (bit-identical);
  - `robots/interface.py`: `Capabilities.setpoint_periods_s / setpoint_lag_s`, `Robot.stream_period_s`, `Robot.last_cycle_missed`, `stream(..., resume=)`;
  - `robots/factory.py`: `select_route` picks the setpoint period (`Route.period_s`), budget may depend on the period, `margin=`;
  - `robots/ur_mock.py`: servoj at 2/4/8 ms, lookahead as a delay; `robots/mock_base.py`: resume, miss flag, jump check vs the last command;
  - `core/transforms.py`: `validate_rotation` written out (same tolerances, ~0.7 ms per tick faster).

## Design choices
- **Route first.** `demo.routed_robot()` calls `select_route(caps, "tracking", travel_m, loop_budget(caps), margin=1)` before calibration or any motion. A refusal prints the declared reason, and the robot never moves (tested).
- **Loop budget per setpoint period, measured** (`DEMO_LOOP_S`, ms; p99 / worst): 8 ms: 2.2 / 6.5; 4 ms: 3.1 / 6.5; 2 ms: 5.5 / 7.0.
  - It depends on the period: the step-7 brake check simulates the stop over 2 s, i.e. 2 s / period ticks.
  - The statistic is the margin. A miss-tolerant interface (hold, or stop after > n in a row) needs p99 ≤ period: an isolated late reply costs one resent setpoint. A 0-miss interface (FANUC-like) needs the **worst** tick ≤ period.
  - `make_results` re-measures every route's ticks (all phases) and prints a WARNING when p99 or max exceeds the table.
  - The step-9b constant (1.1 ms) had no collision checks.
- **UR: servoj at 4 ms on its 2 ms clock.** The UR controller clock is 2 ms, but servoj accepts a setpoint every 2, 4 or 8 ms and interpolates (S: URScript manual). `Capabilities.setpoint_periods_s = (2, 4, 8 ms)`, separate from `period_s`. `select_route` picks the fastest period our loop can serve: 2 ms needs 5.5 ms, 4 ms fits. servoj's lookahead (0.05 s) is modelled as a pure delay of round(0.05 / 0.004) = 12 setpoints = 48 ms [A]. The demo adds it to the intercept time and to the tracker's `command_latency`. Before this, UR was refused, and with the 1.1 ms budget it had failed on "brake does not converge" (250-step horizon = 0.5 s at 2 ms), not on misses.
- **Travel for the route** = the distance from the look-pose TCP to the touch point at the end of the cycle: 751 mm at 0.2 m/s. Every per-axis offset of the stream is below it.
- **Calibrate once per run, through the interface** (commissioning). 12 PTP views (`move_joints`) of a fixed target, the flange pose read back with `get_tcp_pose`, then `calibrate_eye_in_hand`. Views that hit the floor or wall, or have no collision-free path, are skipped.
- **One part = one `GuidedCycle`.** Its `policy(t, q)` goes to `robot.stream()`. Phases:
  - look: the robot holds, the images go into a Kalman filter;
  - plan;
  - approach: replay the planned S-curve;
  - track: settle 0.8 s, descend 1.0 s, hold 0.8 s.
- **Planning runs between two streams**, never inside a robot cycle. `plan_motion`, building the `TrackingController` and fusing the look-phase images (`ctrl.ingest`) take ms, and RRT can take up to seconds. Sim time does not advance during planning (lockstep). During the approach each new image is fused as it arrives, so no tick ever handles a backlog (tested: ≤ 1 image per tick). Before the review, every image since t = 0 (~25) was fused in the first tracking tick (5–7 ms), a deterministic miss on every trial.
- **Meeting point by iteration:** predict at `t + D`, plan, take the new duration `D`; 3 rounds.
- **Plausibility on a moving belt:** `correct_path` compares against the nominal part *at the measured belt position*. So the step-4 8 cm / 20° clamp checks the side shift and yaw, not the belt travel. A part 15 cm off the belt centre line is refused before moving (tested).
- **Descent = a sliding `T_part_tool`** (smoothstep from the taught approach point to the seam start), inside the step-7 tracker. The tracker has no feedforward for this motion, so it lags up to ~33 mm mid-descent and converges during the hold (see the plot).
- **Time-elastic streaming after a miss.** If the robot did not apply our last target (it missed a cycle and held), resend that target instead of the next one. The miss comes from the adapter (`robot.last_cycle_missed`: deadline or controller stamps), not from comparing measured joints, which trail the command on a real robot. Hold-then-resend is a velocity step 0 → v in one cycle (no position jump); the robot's own filter must absorb it. This applies to approach and return moves (`Replay`) and to tracking. Without it, 1 of 20 ABB-like trials stopped: two misses in a row in a fast move asked for a 3-step jump, which hit the controller's joint-speed check. `test_hold_brand_survives_missed_cycles_during_fast_moves` injects double misses; without the rule it stops.
- **Scene kinematics for every brand:** the mocks get `dh=MENAGERIE_UR5E_DH` and `joint_limits=MENAGERIE_JOINT_LIMITS` (step-2 carry-over), so every brand drives the arm in the MuJoCo picture.
- **Retreat:** a move that starts inside the collision margin first lifts the tool 5 cm (the only unchecked move), then plans (step-7 carry-over, tested from 1.5 cm above the floor).
- **Look pose** upstream, yawed like the nominal part. This keeps the approach's orientation change to ≤ ~17°, inside the engineered RSI 30° clamp. The part enters 10 cm upstream of the step-7 entry, so the whole cycle stays where step 7 showed tracking is safe (it stops near y = 0.57 m).
- **GC off during a stream** (`gc.collect()` then `gc.disable()`): a GC pause inside the robot's cycle is a miss. Also in the playground's chunks.
- **Playground = the same `GuidedCycle`,** in 33 ms chunks (one `stream()` per viewer frame), with `touch=False` (hover and follow). Refused routes never move the robot; the belt still runs. FANUC uses its Cartesian data style there, so the panel shows mm + WPR.
  - The chunks are ONE stream for the robot (`stream(..., resume=True)`): the misses-in-a-row count and the KUKA RSI correction reference persist (tested).
  - The route is computed with the travel to the end of the guided zone (y = 0.70 m, 986 mm) and re-checked when the belt speed changes.
  - The panel shows "SLOWER THAN REAL TIME (x…)" when a frame's robot time took longer on the wall clock.
- **Viewer on macOS:** `launch_passive` under `python .venv/bin/mjpython`. Checked by launching for 4–8 s and closing:
  - sim: 149 frames in 8 s, tracking at 0.58 mm;
  - FANUC and ABB: tracking;
  - KUKA default: refusal on screen.

  `set_texts` takes the viewer lock itself, so calling it inside `with v.lock()` froze the viewer at 100 % CPU; now it is called outside.
- **GIF with Pillow** (no new install); the view was chosen so the fixture wall does not hide the part.

## Blender replay format (`results/replay_trial0.json`, 155 kB)
`format = "step10-replay-v1"`. Units: m, rad, s; quaternions `(w, x, y, z)` Hamilton; every pose is in the robot base frame, which is the MuJoCo world.
- Top level:
  - `dt` (robot period, 0.008 s);
  - `robot` (UR5e, Menagerie joint order);
  - `part_size` (box, m);
  - `part_frame` (top-face centre; the box centre is `part_size[2]/2` below it);
  - `fixture` (`p`, `q_wxyz`, `half`);
  - `conveyor` (belt frame, x = direction of travel).
- `frames[]`, one per robot cycle:
  - `t`;
  - `q` (6 joint angles);
  - `part` and `tool` (`p`, `q_wxyz`);
  - `err_mm` (tool vs the current target point);
  - `phase` ∈ look, approach, settle, descend, hold.

## Results
In `results/`:
- `numbers.txt`;
- `brand_outcomes.md` (the brand table);
- `tracking_error.png`;
- `demo_trial0.gif` (98 frames, real time, 3.7 MB);
- `replay_trial0.json`;
- `pytest_all.txt`.

Belt 0.2 m/s; camera 20 Hz, 80 ms latency, 0.5 mm / 0.1° noise. The part enters randomly: ±4 cm, ±15° yaw, ±2° tilt. Seed 0, 20 trials per supported route.

| Brand (controller interface, mock; arm = UR5e) | Outcome | Final error mean / max | Misses (20 trials) | Loop tick p99 / max |
|---|---|---|---|---|
| sim (MuJoCo, lockstep 8 ms) | 20/20 reached | 1.11 / 1.74 mm, 0.166 / 0.215° | 0 | 1.94 / 2.19 ms |
| FANUC Stream Motion-like, 8 ms joints (0-miss: budget = worst tick) | 20/20 reached | 1.11 / 1.74 mm, 0.166 / 0.215° | 0 | 1.85 / 5.97 ms |
| ABB EGM-like, 4 ms pose | 20/20 reached | 1.11 / 1.78 mm, 0.166 / 0.213° | 2 | 2.60 / 4.18 ms |
| Yaskawa increment-like, 4 ms | 20/20 reached | 1.12 / 1.78 mm, 0.166 / 0.213° | 4 | 2.76 / 6.52 ms |
| KUKA RSI-like, **engineered** limits [A] | 20/20 reached (with the K2-ABS warning) | 1.13 / 1.78 mm, 0.166 / 0.213° | 16 | 2.77 / 13.06 ms |
| UR RTDE-like: 2 ms clock, **servoj 4 ms** setpoints, 48 ms lookahead delay [A] | 20/20 reached | 1.16 / 1.87 mm, 0.165 / 0.211° | 5 | 2.75 / 5.83 ms |
| KUKA RSI-like, default limits | REFUSED: corrections limited to ±5 mm per axis; the part travels 751 mm | – | – | – |
| COMAU Open Controller-like, 0.4 ms | REFUSED: 0.4 ms cycle < our loop budget (5.5 ms) | – | – | – |
| FANUC / ABB / KUKA / Yaskawa / COMAU static (messaging) | REFUSED: static-only, moving-line tracking needs a streaming interface | – | – | – |

| Other numbers | Value |
|---|---|
| Hand-eye X error (12 views, through the interface) | 1.25 mm / 0.158° |
| Loop budget table `DEMO_LOOP_S` (p99 / worst, ms) | 8 ms: 2.2 / 6.5; 4 ms: 3.1 / 6.5; 2 ms: 5.5 / 7.0 |
| Peak error mid-descent (PD lag, no descent feedforward) | ~33 mm, back under 3 mm ~0.4 s into the hold |
| Cost of `make_results.py` (20 trials × 6 routes + table, plot, GIF) | 194 s wall |
| Tests | 38 in step 10 (25 demo + 13 playground) + 2 tracking; full suite 825 passed, 85 skipped (URSim down / not-applicable contract cases; no timing skips), 72 s |

**Loop budget check (honest).** All p99 values are inside the table. `make_results` warns on two max ticks: Yaskawa 6.52 ms and KUKA-engineered 13.06 ms. Both interfaces tolerate misses (they are budgeted on p99), and both runs still reached 20/20. These are isolated OS preemptions: another process (an unrelated benchmark) used a full core for the whole run, with load 2.7–3.4. The machine was never idle, so these are loaded-machine numbers. The FANUC-like 0-miss route stayed inside its worst-tick budget (5.97 < 6.5 ms), but that is a measurement on a desktop OS, not a guarantee.
- Before the review fixes: misses ABB 34, Yaskawa 31, KUKA 29, and max tick 7.1 ms. The deterministic part was the backlog tick at the start of tracking; it is now gone.
- UR's adapter stop is still "> 5 in a row". At 4 ms that is 20 ms, still well under the robot's 50 ms RTDE watchdog.

## Open (known simplifications)
- No per-tick plausibility envelope while tracking (only the step-7 goal-jump check); the step-4 clamp runs once, before the approach.
- The moving part is not a collision obstacle (the tool may touch it; the arm could too, unseen).
- On the mocks, the PTP calibration moves are executed by the mock controller joint by joint, not on the straight joint line that `plan_motion` checked. The sim robot follows the checked line, and the streamed approach and tracking are exact.
- Planning time is not simulated. There are no missed detections in the demo runs (step 7 tests dropouts).
- The belt speed is constant. In the playground you can change it live, and the filter then lags for a while.
- UR's lookahead is a pure delay in the mock [A]; the real servoj smooths (a filter, not a delay), and the 2 ms interpolation between 4 ms setpoints is not simulated.
- The worst-case loop time is measured on a desktop OS, not guaranteed: a 0-miss interface on a real cell needs the step-8 RT loop.
- No miss-rate supervision on our side beyond the brand rule. A "hold" brand under heavy load degrades into a tracking error instead of a stop.

- **UR tracking is mock-only:** `ursim_rtde` still runs `servoj(t=0.002)`, ignores `Route.period_s` and does not support `resume`. URSim tracking needs servoj t = route period + lookahead. 8 ms would be the more robust UR choice (same ~48 ms lag, more headroom).
- **No-miss routes (FANUC) on the Python loop:** the worst tick is a desktop sample maximum, not a bound (a 13 ms tick was seen on another route).

## Review notes
- **Round 1 — CHANGES REQUESTED:** a ~6 ms measurement-backlog tick ran inside the robot cycle on every trial (docs blamed load); the step-7 brake horizon was a step count (250 steps = 2 s only at 8 ms; unsafe bound at 2 ms). Also: UR refused although it accepts slower setpoints; resend detection only worked in kinematic mocks; playground chunks reset miss counters/RSI reference.
- **Round 2 — APPROVED:** first tick now ~1 ms; brake horizon `ceil(2 s / dt)`, tested at 2/4/8 ms; UR declares accepted setpoint periods and tracks (mock) with 48 ms lookahead in the prediction; `validate_rotation` speed-up verified identical on 36k matrices.
- **Carry-overs (non-blocking):** UR tracking mock-only (see Open); margin 1.0 for this loop is deliberate, FANUC budget is circular (sample max vs sample max); playground belt-speed route re-check is a no-op and the "slower than real time" flag times only `step()`; 09b test `test_one_late_reply_behaves_as_declared[comau/stream]` flaked 1 in 3 full runs under load (a natural miss next to the injected one) — make it tolerate that.
