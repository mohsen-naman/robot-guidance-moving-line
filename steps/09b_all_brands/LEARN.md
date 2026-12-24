# Step 09b — One layer for every brand: what you need to know

## 1. The idea in plain language
Six robot brands, six ways of talking: different units, different angle orders, different clocks.
Our guidance code should not care. So:

- **One door in.** `make_robot("fanuc", mode="stream")` gives you a `Robot`. So does `make_robot("comau")`. The rest of the code only ever sees a `Robot`.
- **Each robot says what it can do**, as plain data (`capabilities`):
  - Can it stream?
  - How fast is its clock?
  - Does it want absolute targets or small corrections?
  - What happens if we are late?
- **The code reads that data to decide.** On a moving conveyor it needs a robot that can stream full targets. If the robot can't, the code says *no* and explains why, before anything moves.
- **"Late" now means one thing everywhere.** A *miss* is a robot cycle where our answer was not used. Each brand writes down what happens next:
  - the robot stops by itself after too many misses in a row (`stop`);
  - or the robot just holds its last target for ever (`hold`), and then **our adapter** stops it after too many misses. A stuck program must become a stop with a reason, never a robot that silently waits.
- **"Can it stream?" is not enough.** We also ask whether *our* loop is fast enough for the robot's clock. A 0.4 ms robot cycle needs a loop that answers in under 0.4 ms. Our Python loop needs about 1.1 ms, so that route is refused. The step-8 C++ loop would be fast enough.
- **One test list for all.** The same tests run on all 14 adapter setups (13 mocks/sim + URSim). A brand that behaves differently must say so in its capabilities, or the tests fail.

**Key math.**
- **Angle orders:**
  - FANUC W P R, KUKA A B C and Yaskawa Rx Ry Rz are all the same product `R = Rz·Ry·Rx`. Only the listing order differs: KUKA lists z first, FANUC and Yaskawa list x first.
  - COMAU (assumed) is `R = Rz(e1)·Ry(e2)·Rz(e3)`, a different family. It locks at e2 = 0 and at e2 = 180°, where only e1 ± e3 is defined; we set e3 = 0 there.
- **Corrections are not poses:**
  - KUKA RSI-like: `t = t_nom + Δt`, `R = ΔR·R_nom`, relative to the pose where streaming started.
  - Yaskawa-like increment: the same split, but added every cycle to the robot's **command** pose: `increment = target − command pose`.
- **Speed sanity:** a streamed joint step above `π rad/s × period` stops the robot. That is 25 mrad at 8 ms, and 1.3 mrad at 0.4 ms.

## 2. File map and data flow
```
make_robot(brand, mode, backend)            robots/factory.py  (ADAPTERS: the only brand table)
   │
   ├── static  → MockRobot subclass         one PTP message per move, robot ticks until done
   └── stream  → StreamingMockRobot subcl.  the ROBOT's loop calls us every period
                     │
policy(t, q) ──► encode(target) ──► reply (brand units + stamp echo) ──► FakeController.apply()
 (step 4/7,        robots/<brand>_mock.py      core/brand_formats.py          robots/mock_base.run_stream:
  SI only)                                     (mm, deg, quaternion,          deadline, stamp check,
                                                Euler order)                  miss → hold / stop,
                                                                              speed + limit check
select_route(caps, need, travel_m) → Route(ok, route, reason, warning)   reads capabilities only
```
| File | What it holds |
|---|---|
| `robots/interface.py` | `Capabilities` (+ `on_miss`, `max_consecutive_misses`, `miss_note`, `source`, `moving_line`), `Robot` |
| `robots/mock_base.py` | `FakeController` (robot side: messages + `run_stream`), `MockRobot`, `StreamingMockRobot` |
| `robots/brand_mock.py` | ABB (messages, EGM-like), KUKA (EKI-like, RSI-like) |
| `robots/fanuc_mock.py` | messaging + Stream Motion-like, smooth stop on underrun |
| `robots/yaskawa_mock.py` | MotoPlus messages + increment mode [A] |
| `robots/comau_mock.py` | PDL2 + Open Controller-like [A] |
| `robots/ur_mock.py` | RTDE-like (one adapter for both modes) |
| `core/brand_formats.py` | `to/from_yaskawa`, `to/from_comau` [A], `euler_zyz_*`, `to/from_yaskawa_increment` |
| `tests/test_robot_contract.py` | the shared contract over 14 ids, plus protocol pins |
| `steps/09b_all_brands/make_results.py` | writes `results/` |

## 3. The 5 lines that matter (and the bug each prevents)
1. **`if (self.on_miss in ("stop", "hold")) != (self.max_consecutive_misses is not None): raise ValueError(...)`** (`interface.py`)
   - The old field `late_replies_allowed` meant "late replies" on KUKA and "skipped cycles" on UR, and `None` silently meant "never stops".
   - Now the miss rule is declared once, in the capabilities, and the mock controller reads it from there. It is checked when the capabilities are built. Every streaming robot that is not a lockstep sim must say after how many misses it stops: by itself (`stop`), or by our adapter (`hold`).
2. **`if dt > period or reply.get(self.STAMP) != stamp:`** (`mock_base.run_stream`)
   - A reply counts only if it is on time and answers this cycle.
   - Without the stamp echo, a reply delayed into the next cycle would be applied as if it were fresh. The robot would then follow a target one cycle old, without anyone noticing.
3. **`T_cmd = from_yaskawa(msg["cmd_pos"], "base", "flange")`** (`yaskawa_mock.encode`)
   - The increment is computed from the controller's **command** pose: where the robot has been told to be. It is not computed from the feedback pose (where the motors are now), and not from our own sum of what we sent.
   - **In simple words:**
     - The motors always trail the command by a few cycles.
     - If you ask "how far am I from the target?" using where the motors *are*, you keep asking again for distance the robot is already about to cover. Every cycle adds it on top.
     - Ask for 1 mm with a 3-cycle lag: the command runs to 4 mm, swings back, and the swinging grows until a speed stop. That is the measured result in `results/numbers.txt`.
     - From the command pose, the command lands exactly on 1 mm and the motors arrive 3 cycles later.
   - A running sum of our own has the opposite problem: one dropped increment is a permanent offset.
   - Tests: `test_yaskawa_increments_from_command_pose_do_not_overshoot_with_servo_lag` (both rules, with lagging feedback) and `test_yaskawa_dropped_increment_is_re_requested`.
4. **`if caps.period_s < loop_period_min_s: return Route(False, ...)`** and **`limit is not None and travel_m > limit → Route(False, ...)`** (`factory.select_route`)
   - Two ways a "streaming" robot still cannot track:
     - **Our loop is too slow for its clock.** COMAU-like is 0.4 ms against our Python ~1.1 ms. Without the check, every cycle misses, the robot holds, and the part leaves while nothing reports an error. The rule keeps a margin: period ≥ 1.5 × budget. The budget is a p99 without OS wake-up jitter, so with no margin about 1 cycle in 100 would miss by design.
     - **The interface takes only small corrections.** RSI-like with the default ±5 mm per-axis clamp cannot follow a part that moves 600 mm. The robot would hit its clamp after a few millimetres of belt, mid-cycle.
   - `travel_m` is required for tracking. A forgotten travel must not default to 0 and pass.
5. **`m01 = R[0, 0] * sc + R[0, 1] * cc`** (`brand_formats.matrix_to_euler_zyz`)
   - This reads e1 consistently with e3, so the matrix is exact even at the lock (e2 = 0 or 180°).
   - With the wrong sign (our first version), random round trips were off by 2.0. A 5000-sample test caught it.

## 4. How production systems do it (and what we simplified)
- **Real brand drivers, not mocks.** The guidance computer speaks each brand's own interface option (S, vendor docs):
  - FANUC: Stream Motion J519, plus socket messaging R648;
  - ABB: EGM and Socket Messaging;
  - UR: RTDE plus a URCap;
  - KUKA: EKI;
  - Yaskawa: MotoPlus;
  - COMAU: PDL2.
- **Moving line only where a full-target streaming interface is documented:** FANUC Stream Motion, ABB EGM and UR RTDE (S). For KUKA, Yaskawa and COMAU, the streaming interfaces we modelled (RSI corrections, MotoPlus increments, Open Controller) are candidates [A], not a validated moving-line route. We built candidate streaming mocks for these brands to learn the patterns, and the route table flags them.
- **Simplified:**
  - every mock uses UR5e kinematics; only the boundary is brand-like;
  - Yaskawa joints are in deg (real: pulses);
  - the FANUC queue depth and the 1 kHz mode are not modelled;
  - COMAU's pose convention is an **assumption** (Z-Y-Z, not verified), and the Open Controller details are [A];
  - robot time is simulated, except in `realtime=True` runs;
  - no vendor safety layer (DCS, SafeMove). In production those are the final authority. The RSI correction limits are *configured* parameters of the RSI object: we model a default profile (±5 mm / 5° per axis, stop beyond 6 mm, S-3p) and an engineered one (±1000 mm / 30° [A]).
- **What an earlier study of mine showed (not published here), and what our engineered profile is:**
  - Our engineered profile (±1000 mm [A]) is the study's **K2-ABS** case. We stream "target − start pose", so the correction grows to the full 600 mm of travel. The study **flagged this as not validated, and not shown to be configurable on a real KUKA**. It is here to show why a correction interface fails a moving line, not as a proposal.
  - The study's validated-in-sim result (FAIL → PASS) was **K2-WIDE** [A]: a programmed path at nominal line speed, plus an RSI correction widened to ±100 mm. That correction only absorbs the speed mismatch, about 20–60 mm p95. This is a form of the hybrid route below; we did not implement it.
  - Both need a risk assessment, and the vendor safety layer stays active.
  - Our tracking side has **no travel envelope**. Step 7 has only an IK goal-jump check; the offset-plausibility clamp exists only in step-4 static guidance. Adding one is open work.
- **Hybrid route [A] (not implemented):** the usual way to use small-correction interfaces on moving lines. The big motion comes from the controller, and RSI or streaming adds only the small correction on top, inside a small clamp. Two versions:
  - **with an encoder:** the controller's own conveyor-tracking option follows the belt;
  - **without an encoder (the study's K2-WIDE):** a programmed path at nominal line speed; the correction (±100 mm) absorbs the speed mismatch and the vision error.

**What this looks like on a real line (adding a new brand).**
- A customer line uses a robot brand the guidance system does not support yet.
- First, the engineer writes the brand's facts down with sources: pose format and angle order, units, interface, cycle time, who owns the clock, what happens on a late or lost message, and correction limits.
- Then they pin one known pose by hand in that format and check it on the real controller. Teach a point, read it on the pendant, compare.
- Next comes a thin adapter: protocol constants, `encode` and `apply`. Its capabilities say honestly what it can do.
- The shared contract suite runs against it, first on a simulator or a mock, then on a robot in the lab.
- The route decision follows from the capabilities. If the interface only takes small corrections, the moving-line feature is refused for that brand with a clear reason, rather than shipped and failing on the line.

## 5. Key questions
1. **Your guidance code supports six brands. Where are the brand names?**
   - Only in the adapters and `brand_formats.py`. The factory has one table `(brand, mode) → adapter`.
   - Guidance reads `capabilities`: period, stream target, miss rule, correction limits.
   - A test greps the guidance packages for brand names and finds none. So a seventh brand is an adapter plus a row, with no change to step 4 or step 7.
2. **What is a "miss", and why one definition?**
   - A miss is a robot cycle in which no fresh, valid, on-time reply of ours was used: it was late, had the wrong stamp, or the cycle was skipped.
   - Each brand then declares one of two rules:
     - `stop`: the robot stops itself after N misses in a row (KUKA RSI 3 [A]; FANUC 0 [A], a queue underrun);
     - `hold`: the robot keeps its last target, and our adapter stops after N. N comes from a time: `round(0.1 s / period)`, so 25 for ABB EGM and Yaskawa and 250 for COMAU [A]. UR keeps 5 (10 ms) from m09: servoj holds, and the robot's own watchdog fires at 50 ms, so our stop must come well before.
   - We could not verify whether EGM has its own communication timeout, so our side supervises.
   - With one definition, a generic watchdog or report can compare brands. Before, the same field counted different things.
3. **Why refuse moving-line tracking on an interface that streams at 4 ms?**
   - Streaming is necessary but not enough. RSI-style corrections are clamped by the configured object limits (typically ±5 mm per axis, and the robot stops beyond 6 mm).
   - A part on a 0.2 m/s belt moves 600 mm in 3 s. You need absolute targets (what FANUC, ABB and UR stream), or the hybrid route: the big motion from the controller (conveyor tracking with an encoder, or a programmed nominal-speed path as in the study's K2-WIDE, ±100 mm), plus small corrections on top. Widening the limits to the full travel (K2-ABS, ±1000 mm) was not validated.
   - `select_route` checks it before anything moves, and returns the reason. It also refuses a robot clock faster than 1.5 × our loop budget.
4. **How do you handle a brand whose rotation convention you can't verify?**
   - Implement the most likely one as an explicit assumption, with a loud docstring and a test that pins one non-degenerate pose. The pose must be one where the candidate conventions give different matrices: our first COMAU pin, with e3 = 0, could not tell Z-Y-Z from Z-Y-X.
   - Then verify on the real controller with a hand-taught point before production.
5. **Incremental versus absolute streaming: what can go wrong?**
   - Increments add up. If you compute each one from your own running sum, a single dropped packet leaves a permanent offset.
   - Compute each from the *feedback* pose and you re-request the servo lag every cycle. With a 3-cycle lag, a 1 mm step overshoots to 4 mm and oscillates into a stop.
   - Compute each from the controller's *command* pose. A dropped increment is re-requested next cycle, and nothing is counted twice.
   - Also bound the increment by the joint speed × period, so a bug becomes a stop, not a jump.
