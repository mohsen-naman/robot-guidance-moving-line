# Routes: brand x need (step 9b)

`select_route(capabilities, need, travel_m=0.6, loop_period_min_s=1.1 ms)` on the adapter of each mode. Tracking travel = the step-7 demo belt, 0.2 m/s for 3 s. Loop budget = our Python step-7 cycle, p99 (the step-8 C++ loop: 0.1 ms).

| Brand | static (static adapter) | tracking (static adapter) | tracking (stream adapter) |
|---|---|---|---|
| fanuc | OK: static: measure once, correct the path, move_pose/move_joints over socket messaging (R648-like), one position register per message | REFUSED: FANUC-messaging-like mock static-only (socket messaging (R648-like), one position register per message): moving-line tracking needs a streaming interface | OK: tracking: stream joints every 8 ms (robot clock); on a miss the robot stops after > 0 misses |
| abb | OK: static: measure once, correct the path, move_pose/move_joints over socket messages, one target per message | REFUSED: ABB-like mock static-only (socket messages, one target per message): moving-line tracking needs a streaming interface | OK: tracking: stream pose every 4 ms (robot clock); on a miss the robot holds, our adapter stops after > 25 misses |
| ur | OK: static: measure once, correct the path, move_pose/move_joints over RTDE-like 2 ms servoj + movej | OK: tracking: stream joints every 2 ms (robot clock); on a miss the robot holds, our adapter stops after > 5 misses | OK: tracking: stream joints every 2 ms (robot clock); on a miss the robot holds, our adapter stops after > 5 misses |
| kuka | OK: static: measure once, correct the path, move_pose/move_joints over EKI-like XML messages (asynchronous, not real-time) | REFUSED: KUKA-EKI-like mock static-only (EKI-like XML messages (asynchronous, not real-time)): moving-line tracking needs a streaming interface | REFUSED: KUKA-RSI-like mock: corrections limited to ±5 mm per axis (configured default limits, RSI-like 4 ms correction loop, default object limits (+ PTP messages) [A] candidate); the part travels 600 mm: tracking needs absolute targets |
| kuka, RSI **engineered** limits [A] | (as above) | (as above) | OK: tracking: stream pose_correction every 4 ms (robot clock); on a miss the robot stops after > 3 misses — warning: not a validated moving-line route: candidate [A]: RSI-like corrections, not a validated moving-line route; engineered RSI limits [A] = the K2-ABS case of an earlier (unpublished) study (offset from the start pose = the full travel): not validated, not shown configurable on a real KUKA; needs a risk assessment, the vendor safety layer stays active; our tracking side has only the step-7 goal-jump check, no travel envelope. That study's validated-in-sim option is K2-WIDE (programmed nominal-speed path + ±100 mm correction, the hybrid route) |
| yaskawa | OK: static: measure once, correct the path, move_pose/move_joints over MotoPlus/Ethernet-like messages (MOVJ / MOVL) | REFUSED: Yaskawa-MotoPlus-like mock static-only (MotoPlus/Ethernet-like messages (MOVJ / MOVL)): moving-line tracking needs a streaming interface | OK: tracking: stream pose_increment every 4 ms (robot clock); on a miss the robot holds, our adapter stops after > 25 misses — warning: not a validated moving-line route: candidate [A]: remote-motion API not public (S: Yaskawa KB), not a validated moving-line route |
| comau | OK: static: measure once, correct the path, move_pose/move_joints over PDL2 socket messages (POS / JNTP) | REFUSED: COMAU-PDL2-like mock static-only (PDL2 socket messages (POS / JNTP)): moving-line tracking needs a streaming interface | REFUSED: COMAU-Open-Controller-like mock: 0.4 ms cycle is shorter than 1.5 x our loop budget (1.1 ms): cycles would miss; needs a faster loop (the step-8 C++ loop: 0.1 ms) |
| comau, with the step-8 C++ loop | (as above) | (as above) | OK: tracking: stream joints every 0.4 ms (robot clock); on a miss the robot holds, our adapter stops after > 250 misses — warning: not a validated moving-line route: candidate [A]: Open Controller-like stream, not a validated moving-line route |
| sim | OK: static: measure once, correct the path, move_pose/move_joints over kinematic qpos write, lockstep | OK: tracking: stream joints every 8 ms (pc clock); on a miss the robot waits | OK: tracking: stream joints every 8 ms (pc clock); on a miss the robot waits |

Notes
- KUKA RSI limits are parameters of the configured RSI object. Default profile: ±5 mm / 5° per axis, stop
  beyond 6 mm (S-3p, RSI 3.2 manual copy).
- Engineered profile [A]: ±1000 mm / 30°. This is the **K2-ABS** case of an earlier study of mine (not published here). We stream
  "target − start pose", so the correction equals the full 600 mm of travel. That study flagged it as
  **not validated, and not shown to be configurable on a real KUKA**. It needs a risk assessment, and the
  vendor safety layer stays active. Our tracking side has no travel envelope: step 7 has only the IK
  goal-jump check, and the offset-plausibility clamp is step-4 static guidance only.
- That study's validated-in-sim FAIL -> PASS was **K2-WIDE** [A]: a programmed path at nominal line speed,
  plus an RSI correction widened to ±100 mm that absorbs only the speed mismatch (about 20-60 mm p95).
- **Hybrid route [A] (not implemented):** the usual way to use a small-correction interface on a moving
  line. The big motion comes from the controller, and RSI / streaming adds only the small correction on
  top. Two versions:
  (a) with an encoder: the controller's own conveyor tracking follows the belt. No public source we used names a
      conveyor-encoder option for this route;
  (b) without an encoder (K2-WIDE): a programmed path at nominal line speed plus a ±100 mm correction.
- Loop budget rule: refuse when the period is < 1.5 x our loop budget (the budget is a compute p99,
  without OS wake-up jitter).
- The route reads capabilities only. Static-only adapters are refused for tracking. Correction-only
  interfaces are refused when the travel exceeds the per-axis clamp. Periods shorter than 1.5 x our loop budget
  are refused (COMAU 0.4 ms with Python). Candidate [A] moving-line routes (not validated) get a warning.

