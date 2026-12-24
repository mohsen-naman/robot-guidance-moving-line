# Step 10 — The capstone: a guided robot, end to end (simulation)

## 1. The idea in plain language
A part rides on a moving belt. The robot must put its tool on one exact spot of that part.

1. **First, the robot learns where its camera sits** (hand-eye calibration, step 3). It looks at a fixed target from 12 positions and solves AX = XB. We do this once, like on the day the cell is set up.
2. **A part arrives**, a bit shifted and turned each time.
3. **The camera takes pictures.** Each picture is a little noisy and arrives 80 ms late. So each picture tells us where the part *was*, not where it *is*.
4. **We stamp each picture with where the robot was when the picture was taken** (step 4/7). Then a small filter (Kalman) works out where the part is and how fast it moves, and predicts where it will be.
5. **We plan a move to meet the part** at the predicted spot. The move is checked for crashes (step 6) and made smooth (step 5).
6. **Then we follow the part** every robot cycle (step 7), and slowly lower the tool onto the touch point.
7. **All of it goes through one robot door** (`make_robot`, step 9). Before anything moves, that door is asked: "can this robot do this job?" If the answer is no, we stop and say why.

**Key math (all from earlier steps, nothing new):**
- Part in base, at capture time: `T_base_part = T_base_flange(t_capture) · X · T_camera_part`.
- Prediction (constant velocity): `p(t) = p(t_c) + v · (t − t_c)`; the Kalman filter estimates `p` and `v`.
- Target: `T_base_tool = T_base_part(t) · T_part_tool`. `T_part_tool` slides from "10 cm above" to "on the surface" with a smoothstep `s² (3 − 2s)`.
- Meeting point: the approach takes `D` seconds, so aim at `p(t_now + D)` and recompute `D` (3 rounds is enough).
- Route rule: a setpoint period is served only if our loop fits in it: the p99 tick for robots that tolerate a few misses, the **worst** tick for robots that stop on one late reply. Our tick cost depends on the period (the brake check simulates a 2 s stop = 2 s / period ticks): about 2.2 ms p99 at 8 ms, 3.1 ms at 4 ms, 5.5 ms at 2 ms. So COMAU-like 0.4 ms is refused, and UR, whose controller accepts servoj setpoints at 2, 4 or 8 ms, is driven at 4 ms.
- Servo lookahead: the UR's servoj smooths the setpoints over ~50 ms, i.e. the robot arrives ~48 ms after the command. We predict that much further: `t_meet = t + D + lag`, and the tracker's `command_latency = lag`.

## 2. File map and data flow
```
sim/demo.py   (the only new logic: wiring)
  run_trials(brand)
   ├─ make_cell_robot ─► robots/factory.make_robot  (scene DH + joint limits, cell TCP)
   ├─ select_route(caps, "tracking", travel_m, DEMO_LOOP_BUDGET_S) ── refused? print reason, stop
   ├─ calibrate ─► calib/hand_eye.plan_calibration_joints → move_to (planning/motion) → robot.move_joints
   │              → sim/camera.SimCamera.observe → calibrate_eye_in_hand  ⇒ X_cal
   └─ per trial: move_to(Q_LOOK) → GuidedCycle.run()
        GuidedCycle.policy(t, q)   ← called by robot.stream() every robot cycle
          look:     sim/conveyor.DelayedCamera.poll → measure_part_pose → ConstantVelocityKF
          [plan]:   (between streams) kf.predict → correct_path (step 4) → plan_motion (step 6)
                    → trajectories.joint.waypoints + sample_fixed_rate (step 5) → TrackingController
          approach: replay the sampled S-curve
          track:    control/tracking.TrackingController.step (KF at capture time, IK, feedforward,
                    braking path checked vs fixture + floor) with a sliding T_part_tool
sim/playground.py   Playground.step() = the same GuidedCycle in 33 ms chunks; viewer + keys + panel
steps/10_full_sim_demo/make_results.py   20 trials per route, table, plot, GIF, replay JSON
```

## 3. The 5 lines that matter (and the bug each prevents)
1. `select_route(robot.capabilities, "tracking", travel_m(speed), loop_budget(robot.capabilities), margin=1.0)`
   **Prevents:** starting a moving-line job on a robot that cannot do it (static-only, ±5 mm corrections, or a setpoint period faster than our loop). The refusal comes *before* calibration or any motion. The budget is **this** loop's measured time at **that** period (p99, or the worst tick for a 0-miss robot), not the 1.1 ms of step 9b (no collision checks). With 1.1 ms the UR-like 2 ms route was "OK" and then failed with "brake does not converge": the brake horizon was 250 *steps*, i.e. only 0.5 s at 2 ms. The horizon is now a time (2 s), and the route picks UR's 4 ms servoj period.
2. `T_bp = measure_part_pose(m.T_base_flange, self.X_cal, m.T_camera_part)`
   **Prevents:** using the flange pose *now* with a picture from 80 ms ago. That is about 16 mm of error at 0.2 m/s while the robot moves (step 7).
3. `if self.q_sent is not None and r.last_cycle_missed: return self.q_sent` (and the same rule in `Replay`)
   **Prevents:** a missed cycle turning into a speed stop. On a "hold" robot (ABB EGM-like, 4 ms) a late reply means the robot keeps its last target. If our side just sends the *next* sample, the robot is asked for 2 or 3 steps in one cycle. In a fast approach that is above the joint-speed check, and the controller stops ("target needs a joint step above the speed limit"). It happened in 1 of 20 ABB trials, only when two misses came in a row. Now a miss costs one cycle of delay, never a jump (`test_hold_brand_survives_missed_cycles_during_fast_moves` injects double misses; without the rule it stops). The miss is the **adapter's** verdict (deadline or controller stamps). The first version guessed it from "measured joints ≠ last command", which only works on a kinematic mock: a real robot's measured joints trail the command every cycle. Hold-then-resend is a velocity step 0 → v in one cycle (no position jump); the robot's own filter must absorb it.
4. `T_ref = T_BASE_CONVEYOR @ shift(x) @ T_CONVEYOR_PART0` → `correct_path(T_pred, TaughtPath(T_ref, ...))`
   **Prevents:** two opposite bugs. Comparing a moving part with the *fixed* step-4 reference would refuse every part, because the belt moved it 40 cm. Switching the check off would accept a wrong detection. Comparing it with the nominal part *at the same belt position* checks only what should be small: the side shift and the yaw on the belt (`test_implausible_detection_is_refused_before_moving`).
5. `if cm.clearance(q).distance < cm.margin:` lift first, then `plan_motion`
   **Prevents:** a robot that is stuck. A start inside the safety margin makes every planned path "in collision", so the robot could never leave (step-7 carry-over). We lift 5 cm straight up first; that is the only move that is not checked.

Also important, not in the top 5: `self.history.add(t, T_bt @ r.T_flange_tool.inv())` with `T_bt = r.fk_tool(q)` from the joints the robot *reports*. The history stores the FLANGE (the camera bracket is on the flange), so the TCP is not applied twice.

Also: `self.ctrl.ingest(self.pending)` in `plan()`, between two streams. The first version fused every image since t = 0 (~25) in the first tracking tick: 5–7 ms in an 8 ms cycle, a deterministic spike on every trial, not "machine load". Now no tick fuses more than the image that just arrived (tested).

Bonus line (playground): `v.set_texts(...)` must be called **outside** `with v.lock()`. Inside, the viewer froze at 100 % CPU: `set_texts` takes the same lock. And the viewer's 33 ms chunks are one stream for the robot (`resume=True`): otherwise the misses-in-a-row count and the KUKA RSI correction reference were reset every frame.

## 4. How production systems do it (and what we simplified)
- **Calibration:** on a real line, hand-eye calibration is done once at commissioning and checked again after a crash or a bracket change. We also do it once per run, with 12 PTP views. Real views come from a 3D camera and a calibration plate, not from a noise model.
- **Vision:** real images are point clouds matched to a CAD model. That takes tens of ms, and sometimes the match fails. Our camera returns a pose with Gaussian noise; there are no missed detections in the demo runs (step 7 tests dropouts).
- **Loop:** production runs the cycle in a real-time process (C++, no allocation, step 8), on the robot's own clock. Our Python loop has a median of about 1.5–2.2 ms and is not hard real-time. That is why 2 ms setpoints are out of reach here (UR runs at 4 ms instead), and why we turn the garbage collector off during a stream.
- **Brands:** real drivers (Stream Motion, EGM, RSI, RTDE, …) behind one interface. Ours are mocks with brand units and miss rules (step 9b). The arm is always the UR5e.
- **Plausibility on a moving line:** we reuse the step-4 clamp against a belt-referenced pose, once, before the approach. Production also checks every tick: a travel envelope, part speed close to the belt encoder, and vision confidence. Our tracking has only the step-7 goal-jump check (carry-over, still open).
- **The part is not an obstacle.** The tool may touch it. Production models the part (and the gripper) as a moving obstacle for the arm.
- **No grasp, no physics:** "reached" means the tool is within 3 mm and 1° of the touch point. A real cell checks the result with a sensor (force, vacuum, a vision check).
- **Hybrid route not built:** for KUKA with default RSI limits (±5 mm), the usual answer is the controller's conveyor tracking plus a small correction (step 9b). We refuse that route.

### What this looks like on a real line
You arrive at a plant where a new guided cell must go live on a moving line. First you check the cell can do the job at all: which controller, which streaming option, which cycle time, which correction limits. If the answer is no, you tell the customer now, before anyone builds around it. Then you mount the camera, calibrate it, and check the result on a part you can measure by hand. You teach the touch points once on a stopped belt. Then you run the line slowly, watch the tracking error and the miss counters, raise the speed step by step, and log every stop with its reason. You hand over only when a long run (hundreds of parts) stays within tolerance, and every stop it had was a safe, explained one.

## 5. Key questions
1. **What is the pipeline from image to robot motion?**
   The camera gives `T_camera_part` at capture time. We stamp it with the flange pose at that time, from the robot's pose history, and compose with the calibrated X: `T_base_part`. A constant-velocity Kalman filter fuses it at the capture time and predicts to the command time. Then `T_base_tool = T_base_part · T_part_tool`, IK closest to the current joints, velocity feedforward from the part speed, and a jerk-limited smoother. Every setpoint is accepted only if braking from it stays inside the joint limits and is collision-free. The approach before that is a collision-checked S-curve to the predicted meeting point. Caveat: the setpoints are checked, the step *between* two setpoints (4–8 ms of motion, < 1 mm here) is not collision-checked; the margin covers it.
2. **Your loop cannot do 2 ms. How do you still drive a UR?**
   The UR's controller clock is 2 ms, but servoj accepts a new setpoint every 2, 4 or 8 ms and interpolates in between. So the capabilities list the accepted setpoint periods separately from the clock, and the route picks the fastest one our loop can serve: 4 ms (our p99 there is ~3 ms; at 2 ms it is ~5.5 ms, because the brake check is 2 s / period ticks). servoj's lookahead delays the motion by ~50 ms, so we predict that much further. A first version that accepted 2 ms with the 1.1 ms step-9b budget failed with "brake does not converge" (a 250-step brake horizon was only 0.5 s at 2 ms), which is why the horizon is now a time.
3. **How do you plan an approach to a moving part?**
   Predict where the part will be when the move ends. The move duration depends on the target, so iterate: guess a time, predict, plan, take the duration, predict again. Two or three rounds converge. Then hand over to tracking, which absorbs the small error that is left.
4. **What limits the final accuracy here, and how would you improve it?**
   About 1 mm in total. The biggest parts are the hand-eye error (about 1 mm at the part, from a 12-view calibration) and the PD lag on a goal that keeps moving. More calibration views or a better spread reduce the first part. Longer settling, or feedforward of the descent velocity, reduce the second. The camera noise (0.5 mm) is averaged by the filter.
5. **What happens if the robot starts inside the safety margin?**
   The planner refuses every path, because the start itself is "in collision". So we first do one short, slow, unchecked lift (5 cm up), then plan from there. In production that retreat move is part of the recovery procedure, and an operator confirms it.
