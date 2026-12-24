# Step 09 — Cross-brand robot layer: what you need to know

## 1. The idea in plain language

Every robot brand says the same thing in a different language. ABB says "500 mm, and the rotation as a quaternion
with w first". KUKA says "500 mm, and three angles A, B, C in degrees, z first". UR says "0.5 m, and a rotation
vector in radians". The joints are degrees on ABB and KUKA, radians on UR.

Our guidance code (step 4, step 7) should not care. So we do three things:
- **One internal language.** Inside our code everything is SI (m, rad, s), and every pose has named frames
  (`T_base_tool`). Nobody above the adapter ever sees mm or degrees.
- **One adapter per brand.** It is a small class with the same methods for every robot: `get_joints()`,
  `get_tcp_pose()`, `move_joints()`, `move_pose()`, `stream()`. It is the only place that translates, and it
  translates only through the tested functions in `core/brand_formats.py` (step 1c).
- **The same contract tests for every brand.** One test file runs the same checks on the MuJoCo sim, an ABB-like
  mock, a KUKA-RSI-like mock and a real UR controller (URSim in Docker). If ABB passes and KUKA fails, the bug is
  in the KUKA adapter, by construction.

**"The robot owns the clock."** On every moving-line interface we sourced (FANUC Stream Motion 8 ms, ABB EGM 4 ms,
UR RTDE 2 ms, KUKA RSI 4 ms), the **robot controller** sets the beat, not our PC. Every cycle it sends its state,
and we must answer before the next beat. It never waits for us. If we are late, ABB keeps the last target, KUKA
counts the late replies and stops after too many, and UR's watchdog stops the program. So our loop is not
"sleep 2 ms, then send". It is "wait for the robot's packet, compute fast, reply". That is why `stream()` takes a
**policy** (a callback) and the adapter drives the cycle.

Each adapter also declares what it can do as **data** (`Capabilities`): units on the wire, streaming yes or no,
period, clock owner, what one cycle sends (joints or a pose correction), correction limits, and how many late
replies are allowed. Step 10 reads these values. It does not branch on the brand name.

**Key math**
- ABB robtarget: `t = [x, y, z] mm × 1e-3`, `R = R(q)` with `q = (q1, q2, q3, q4) = (w, x, y, z)`. Quaternion
  norm off by more than 1e-3 means "reject": it is a typo or the wrong field.
- KUKA: `R = Rz(A) · Ry(B) · Rx(C)` (deg). FANUC WPR is the same product, but the letters are listed x first:
  `R = Rz(R) · Ry(P) · Rx(W)`.
- UR: `R = exp([r]×)`, angle = |r| (rad), already SI.
- RSI correction (base frame) relative to the nominal pose N at stream start: `Δt = t_target − t_N`,
  `ΔR = R_target · R_Nᵀ`, sent as `[Δx Δy Δz mm, A B C deg]`. This is a **split correction, not a pose**:
  `t = t_N + Δt`, `R = ΔR · R_N` (rotation about the TCP). Composing it as `D · T_N` would also swing `t_N`
  about the base origin (2° at 0.54 m ≈ 19 mm off), so it lives in plain arrays
  (`core.brand_formats.to_kuka_correction` / `from_kuka_correction`). The robot clamps each component to
  ±5 mm / ±5° and stops if `|Δt| > 6 mm`. Two of these are **our interpretations [A]**, not sourced facts:
  "6 mm" is the Euclidean length of the *clamped* translation (rotation not counted), and the 5° clamp acts on the
  A, B, C Euler components (a true 5° angle limit only for small angles).
- Per-cycle joint step check for streamed targets: `|q_k − q_{k−1}| ≤ v_max · period` (v_max = π rad/s, UR5e
  datasheet). At 2 ms that is 6.3 mrad per cycle.
- The controller TCP is removed exactly once: `T_base_flange = T_base_ctcp · (T_flange_ctcp)⁻¹`, then
  `T_base_tool = T_base_flange · T_flange_tool` (our TCP).

## 2. File map and data flow

```
step-4 correct_path / step-7 TrackingController / step-10 demo
          │   SI + named frames only (q [rad], Pose T_base_tool)
          ▼
robots/interface.py      Robot (ABC), Capabilities (data), StreamReport, RobotStopped,
                         shared checks: check_joints (limits/NaN/shape), check_stream_step (jump),
                         status property + wait(), run_lockstep (sim loop)
   ├── robots/sim_robot.py    SimRobot: sim/scene.py UR5eScene, qpos write, 8 ms lockstep, clock = PC
   ├── robots/brand_mock.py   FakeABBController + ABBLikeRobot      (mm, q1=w, deg; messages; keeps last target)
   │                          FakeKUKAController + KUKARSILikeRobot (4 ms robot clock, IPOC, RKorr mm/ABC,
   │                                                                 late replies → stop, 5/6 mm clamp [A])
   └── robots/ursim_rtde.py   RTDEClient (RTDE v2, ~100 lines) + URScript over port 30002
                              URSimRobot: movej (robot mode checked, arrival verified), servoj loop
                              on input registers (newest package, ≤ 5 missed cycles in a row),
                              RTDE watchdog, tcp_offset strip, protective-stop unlock (test only)
                 │ only here: core/brand_formats.py (from_abb/to_abb, from_kuka/to_kuka, from_ur)
                 ▼
             the robot (MuJoCo / fake controller / URSim 5.26 in Docker)

tests/test_robot_contract.py   the same tests, parametrized over ["sim", "abb", "kuka", "ursim"]
steps/09_cross_brand/ursim.sh  start | power | status | stop   (Docker, linux/amd64 emulation)
steps/09_cross_brand/make_results.py → results/numbers.txt, capabilities.md, sim_step4.png
```

Data flow of one streamed cycle on URSim:
`RTDE package (timestamp, actual_q, actual_TCP_pose, tcp_offset, runtime_state, safety_mode)` → `receive()`
unblocks → `policy(t_robot, q)` returns a joint vector or a `Pose` → IK if it is a Pose (closest to the last command)
→ `check_stream_step` → write `input_double_register_24..29` plus a heartbeat in `int_24` → the URScript `servoj`
reads the registers in the controller's next cycle.

On the KUKA mock it is the other way round. The fake controller calls our callback with
`{IPOC, RIst (mm/ABC), AIPos (deg)}`. The adapter decodes that to SI, calls the policy, encodes the correction with
`to_kuka`, and echoes the IPOC.

## 3. The 5 lines that matter (and the bug each prevents)

1. `T_base_flange = from_abb(msg["pose"], "base", "flange")` (and `to_abb`, `from_kuka`, `from_ur` in the
   adapters).
   Brand values become SI **only** through the tested step-1c functions, and they get frame names on the way in.
   **Prevents:** the quaternion-order bug (ABB q1 = w versus SciPy x,y,z,w), mm read as m (a 1000× move), and the
   KUKA A/C swap. What the tests check on the wire: the ABB robtarget against the hand-written known-pose table
   (`KNOWN_POSES`), the KUKA RKorr against hand-written values (A about z, B about y, C about x). The UR wire is
   SI and is checked only indirectly: the controller's own reported pose agrees with our FK to 6e-11 m.
2. `return T_base_ctcp @ T_flange_ctcp.inv()` (URSim `_get_base_flange`).
   The controller's own TCP is removed before ours is applied. **Prevents:** the double TCP. URSim's default
   installation has a TCP 400 mm out. PolyScope showed Z = −160 mm while the flange was at +240 mm. A driver that
   trusts `actual_TCP_pose` and then adds its own tool is 400 mm off, and only on some cells.
3. `st = self.rtde.receive(latest=True)` + `missed = round((ts − ts_prev) / RTDE_PERIOD) − 1`.
   The loop waits for the robot (it does not run on a PC timer), takes the **newest** package, and counts the
   controller cycles it missed from the timestamp gaps; more than 5 in a row stop the stream. **Prevents:** drift
   between two clocks, and, worse, a slow policy reading old buffered packages: the first version did exactly that
   (found live on URSim): a 6 ms policy on the 2 ms clock saw 0.60 s of robot time in 2.24 s of wall time, more than a
   second stale by the end, and never stopped. Now it stops after 6 missed cycles with a reason. The controller timestamps
   are exactly 2.000 ms apart. Our wall clock saw 3.0 ± 0.36 ms, because the emulated controller runs at about
   0.67× real time. A PC-timed loop would have been wrong by 50 %.
4. `self._write_target(q_cmd, run=1)  # registers hold "stay here" BEFORE the program starts`.
   The input registers start at 0.0. **Prevents:** the servo program's first `servoj` reading six zeros and
   driving the robot to the all-zero joint pose, a violent move at full gain.
5. `if dt > TICK_S or reply.get("IPOC") != ipoc: late += 1 ... keep the previous correction` (and stop after
   `max_late` in a row).
   A late or mismatched reply is never applied. **Prevents:** acting on a stale target, or the opposite mistake,
   letting the robot wait for us. Together with the per-axis clamp (`np.clip(raw, ±5)`), the 6 mm stop and
   `check_stream_step`, a bug upstream (an IK branch flip, a unit error) becomes a clean stop with a reason
   instead of a motion.

## 4. How production systems do it (and what we simplified)

Sources: vendor manuals and public pose-format pages (tags: S public source, S-3p third-party copy of one,
[A] our assumption):
- **Per-brand interfaces.** FANUC has User Socket Messaging (static) and Stream Motion J519 (8 ms, 1 kHz on
  R-50iA) (S, FANUC article and fanuc_driver docs). ABB has Socket Messaging and EGM (4 ms) (S, ABB EGM manual).
  UR has RTDE (2 ms on e-Series), usually with a URCap on the controller (S, RTDE guide). KUKA has EKI for static
  work (asynchronous, not real-time) and RSI for per-cycle corrections (S, KUKA EKI page; S-3p, RSI manual copy).
  Yaskawa has MotoPlus, Comau has PDL2 sockets (S). The streaming interfaces sourced here (FANUC Stream Motion,
  ABB EGM, UR RTDE) send **absolute targets**, and the **robot owns the clock** (S).
- **Units and rotations differ only at the boundary**: FANUC WPR, KUKA ABC, Yaskawa Rx Ry Rz (all Z·Y·X, deg),
  ABB quaternion q1 = w (mm), UR rotation vector (m, rad) (S-3p, Basler pose-format pages).
- **Brand rules we modelled.** ABB EGM keeps the last target when a message is late and does not supervise lost
  messages (S, ABB EGM manual). KUKA RSI needs the reply within the cycle, stops after too many late replies, and
  limits corrections to ±5 mm / 5° per object and ±6 mm overall (S-3p, RSI 3.2 manual copy). The UR RTDE watchdog
  pauses or stops the program on missing input (S, RTDE guide).
- **The guidance computer is a separate box** next to the robot controller. It talks to the robot over Ethernet,
  and the camera connects to that box. The vendor safety layer (DCS, SafeMove, the RSI limits) has the final
  say [A].

**What we simplified.**
- Everything runs in one Python process. The mocks are in-process objects, not UDP/XML (RSI) or protobuf (EGM)
  on a real network.
- The mock controllers use UR5e kinematics. Only their **boundary** is brand-like. A real ABB or KUKA has its own
  kinematics and calibration, and those come from the controller.
- The ABB mock models the **message** path (socket messaging, what every brand has for static guidance), plus
  EGM's "keep the last target". It does not stream. A real EGM adapter would be a 4 ms streaming adapter like the
  KUKA one.
- The RSI mock's 4 ms clock is simulated, but our reply time is measured on the real wall clock. A `realtime=True`
  mode spins to absolute 4 ms ticks and measured 4.000 ± 0.018 ms on macOS.
- URSim runs as x86 under emulation at about 0.67× real time. Timing numbers from it are honest but not those of a
  real controller. We wrote a ~100-line RTDE client, because `ur_rtde`'s control interface timed out on
  PolyScope 5.26 under emulation (its receive side worked). Production would use a URCap plus a C++ RTDE client
  on a real-time kernel (step 8).
- `reset(unlock_protective_stop=True)` on URSim unlocks a **controller** protective stop through the dashboard.
  That is for tests and the simulator only. On a real cell it is an operator action at the pendant, after someone
  has looked at why the robot stopped.
- The TCP lives on the PC side (`T_flange_tool`), and the controller tool is the flange. Many real cells set the
  tool on the controller instead. Either way is fine, as long as the TCP is applied **once**, which test (2) checks.
- RSI corrections are limited to ±6 mm, so conveyor tracking (step 7) cannot run as an RSI correction. On the KUKA
  mock we demonstrate small corrections and step 4.

## 5. Key questions

**Q1. How would you build one software layer for FANUC, ABB, KUKA and UR?**
One internal representation: SI units, quaternions (w,x,y,z), poses with named frames. One adapter per brand with
the same small interface: read joints, read the TCP pose, point-to-point move, and a per-cycle stream. Each adapter
declares its capabilities as data (period, clock owner, target kind, limits), so the caller adapts without
`if brand == ...`. Conversions live in one tested module per format. On top of that, one contract-test suite runs
against every adapter, including a simulator of the real controller when one exists (URSim, RobotStudio, KUKA
OfficeLite, ROBOGUIDE).

**Q2. What does "the robot owns the clock" change in your loop?**
The robot sends its state every period (2 ms UR, 4 ms ABB/KUKA, 8 ms FANUC) and expects the answer within that
cycle. So the loop blocks on the robot's packet, computes, replies, and never sleeps on its own timer, which would
drift against the controller's. The cycle has a hard deadline: no allocation, no I/O, no logging in it (step 8).
Vision runs at 80 Hz, slower than the robot, so between images we re-send or predict (step 7). Each brand reacts
differently to a late reply: ABB keeps the last target, KUKA counts late replies and stops, the UR watchdog stops the
program. The adapter must know that, and the contract tests pin it. If our policy itself is too slow (say 6 ms
on a 2 ms clock), the loop must always read the **newest** package (never a backlog of old ones), count the
skipped controller timestamps as missed deadlines, and stop after N in a row (5 on our UR adapter). In the field
you see it from the controller timestamp gaps logged next to the wall clock.

**Q3. Which cross-brand bugs did you guard against, and how did you test them?**
The quaternion order (ABB q1 = w versus SciPy x,y,z,w), mm versus m, the KUKA ABC versus FANUC WPR letter order, the
sign of the rotation vector, and a doubled TCP. The tests write one physical pose by hand in every brand format and
check what our adapter puts on the wire: the ABB robtarget against that table, the KUKA RKorr against hand-written
values (the UR wire is SI, checked through the round trip only). Then a round trip (send, read back) passes
through the robot's own reporting, and for URSim through its own kinematics, agreeing with our FK to 6e-11 m.

**Q4. A customer's UR cell is 400 mm off after a software update. Where do you look?**
At frames, in order: base, flange, TCP, user frame. 400 mm is not noise. It is a whole transform applied twice or
not at all. In URSim, the default installation has a 400 mm TCP, and `actual_TCP_pose` reports that TCP. A driver
that adds its own tool on top is 400 mm off. The fix is to read `tcp_offset` and strip it (or always command with an
explicit zero TCP), and to add a test that sets a non-zero controller TCP and checks the pose is unchanged.

**Q5. How do you test a robot driver without the robot?**
In three layers. (1) Mocks written from the vendor manuals: these encode the rules (units, deadlines, clamps,
late-reply behaviour) and run in milliseconds in CI. (2) The vendor's own controller simulator (URSim in Docker
here): the real protocol, real error codes (we hit the real C207A0 protective stop from the watchdog). These tests
skip cleanly when it is not running. (3) The same contract tests on the real cell at commissioning, plus replay of
recorded runs. One test file for all three is what makes "works on brand X" mean the same thing everywhere.
